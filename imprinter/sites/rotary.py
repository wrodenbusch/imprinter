"""Rotation on fixed plane ranges, one range per coordinate component.

``apply_rotary`` is copied verbatim from topos-release/rope_pos.py:1204-1230 (rotate-half RoPE,
3-D shared-angle and 4-D per-head paths, no float32 promotion -- its docstring records why).
The angle arithmetic per coordinate is topos's per-level rule, ``rank * step + present * theta``
(rope_pos.py:1131-1133), generalised: every coordinate component gets its own ``step`` and
``theta`` rows and its own contiguous plane range, assigned by ``PlaneAllocator``.

What is deliberately NOT copied: GraphRoPE's mode enumeration. ``angles()`` there returns a
different plane layout per mode (rope_pos.py:1088-1189, six early returns), and adding an arm
meant adding a flag, an allocation check and a layout branch. Here the layout is a list.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from imprinter import api
from imprinter.spec import ABSENT, Coordinate, Geometry, Kind, RotaryAllocation


@dataclass(frozen=True)
class PlaneRange:
    coordinate: str
    component: int
    lo: int
    hi: int
    layers: tuple[int, ...]
    heads: tuple[int, int]


class PlaneAllocator:
    """Assign each (coordinate, component) a contiguous plane range, in spec order.

    Milestone 1: every coordinate rotates in every layer and head, so ranges are simply
    consecutive -- seq on 0..15 and depth on 16..17 is exactly rope_depth's layout
    (rope_pos.py:1148-1166: sequence, then the depth group, then the remainder unrotated).
    Layer plans, head ranges and offset_on are later milestones.
    """

    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        self.geometry = geometry
        self.ranges: list[PlaneRange] = []
        nxt = 0
        for c in coords:
            a = c.allocation
            if a.layers is not None or a.heads is not None or a.offset_on is not None:
                raise NotImplementedError(f"{c.name}: layer/head placement and offset_on are "
                                          "out of scope for milestone 1")
            for comp in range(c.width):
                self.ranges.append(PlaneRange(c.name, comp, nxt, nxt + a.planes,
                                              tuple(range(geometry.n_layer)), (0, geometry.n_head)))
                nxt += a.planes
        if nxt > geometry.n_planes:
            raise ValueError(f"rotary allocation needs {nxt} planes; head_dim/2 is {geometry.n_planes}")
        self.used = nxt

    def report(self) -> dict:
        per: dict[str, int] = {}
        for r in self.ranges:
            per[r.coordinate] = per.get(r.coordinate, 0) + (r.hi - r.lo)
        return {"rotated_planes_max": self.used, "per_coordinate": per,
                "idle_planes_min": self.geometry.n_planes - self.used}


_PROBE = nn.ParameterDict()


def _attr(key: str) -> str:
    """The attribute a coordinate's parameter is stored under: one-to-one with ``key``. A name
    that collides with an ``nn.ParameterDict`` attribute (``half``, ``keys``) is prefixed, and a
    name already starting ``coord_`` is prefixed too, so no two names share an attribute."""
    return f"coord_{key}" if (hasattr(_PROBE, key) or key.startswith("coord_")) else key


class _SafeParameterDict(nn.ParameterDict):
    """A ParameterDict whose keys may be any coordinate name (see ``_attr``). Every other key,
    and so every milestone-1 state_dict name, is unchanged."""

    def _key_to_attr(self, key: str) -> str:
        return _attr(key)


@api.injection(api=1, version=1, hook="rotate", kinds=list(Kind))
class RotaryImprint(nn.Module):
    """``(cos, sin)`` for one forward, from ``pos[name]`` for every rotary coordinate.

    ``ladder``: ``step`` (width, planes) at ``base_step / ratio**p``, plus ``theta`` at exactly
    zero if ``presence`` (rope_pos.py:794-799, 920-939). ``geometric``: a fixed, non-persistent
    buffer ``base ** (-p / planes)`` (rope_pos.py:794), computed by the same expression so the
    float32 values are bit-identical. ABSENT (pads) clamps to 0, so it contributes angle 0 when
    there is no presence term, exactly as a topos pad's all-ABSENT path gives depth 0.
    Initialisation draws no random numbers, so the block stack is bit-identical across arms.
    """

    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        super().__init__()
        self.geometry = geometry
        self.coords = list(coords)
        self.alloc = PlaneAllocator(geometry, self.coords)
        seen: dict[str, str] = {}
        for c in self.coords:
            if seen.setdefault(_attr(c.name), c.name) != c.name:
                raise ValueError(f"coordinates {seen[_attr(c.name)]!r} and {c.name!r} would share "
                                 "one stored parameter")
        self.step = _SafeParameterDict()
        self.theta = _SafeParameterDict()
        for c in self.coords:
            a = c.allocation
            if a.spectrum == "geometric":
                inv = a.base ** (-torch.arange(a.planes, dtype=torch.float32) / a.planes)
                self.register_buffer(f"inv_freq_{c.name}", inv, persistent=False)
            else:
                if a.spectrum == "harmonic":      # morphe CoordSpec.angular: integer harmonics
                    lad = [h * (2 * math.pi / a.period) for h in a.harmonics]
                elif a.spectrum == "period":
                    lad = [2 * math.pi / a.period]
                else:
                    lad = ladder(a.base_step, a.ladder_ratio, a.planes)
                self.step[c.name] = nn.Parameter(torch.tensor([lad] * c.width, dtype=torch.float32),
                                                 requires_grad=a.learned)
                if a.presence:
                    self.theta[c.name] = nn.Parameter(torch.zeros(c.width, a.planes),
                                                      requires_grad=a.learned)

    def angles(self, t: int, pos: dict[str, torch.Tensor], device) -> torch.Tensor:
        """``(B, t, n_planes)`` float32."""
        parts = []
        b = None
        for c in self.coords:
            a = c.allocation
            v = pos[c.name][:, :t]
            b = v.shape[0]
            if c.width == 1 and v.dim() == 2:
                v = v[..., None]
            if v.is_floating_point():
                present = torch.isfinite(v)               # NaN and +-inf are absent
                val = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float32)[..., None]
            else:
                present = v >= 0
                val = v.clamp(min=0).to(torch.float32)[..., None]            # (b, t, w, 1)
            if a.spectrum == "geometric":
                ang = val * getattr(self, f"inv_freq_{c.name}")            # (b, t, w, P)
            else:
                ang = val * self.step[c.name]
                if a.presence:
                    ang = ang + present.to(torch.float32)[..., None] * self.theta[c.name]
            if v.is_floating_point():
                # an absent float contributes exactly zero, presence term included (morphe
                # coord_rope.py: torch.where(present, ang, 0))
                ang = ang * present.to(torch.float32)[..., None]
            parts.append(ang.reshape(b, t, c.width * a.planes))
        pad = self.geometry.n_planes - self.alloc.used
        if pad:
            parts.append(torch.zeros(b, t, pad, device=device, dtype=torch.float32))
        return torch.cat(parts, dim=-1)

    def forward(self, t: int, pos: dict[str, torch.Tensor], device):
        """``(cos, sin)``, each ``(B, t, n_planes)``, shared by every layer in milestone 1."""
        a = self.angles(t, pos, device)
        return a.cos(), a.sin()

    def rotate(self, t: int, pos: dict[str, torch.Tensor], device):
        """The ``rotate`` hook: ``(cos, sin)`` shared by every layer."""
        return self.forward(t, pos, device)

    def decayed_parameters(self) -> list[nn.Parameter]:
        """Only allocations with ``decay=True`` (model.py:186, the early cell-2 runs)."""
        out = []
        for c in self.coords:
            if c.allocation.decay:
                if c.name in self.step:
                    out.append(self.step[c.name])
                if c.name in self.theta:
                    out.append(self.theta[c.name])
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE. ``x`` (B, nh, T, hd); ``cos``/``sin`` (B, T, hd/2), shared by
    every head -- or (B, nh, T, hd/2) to give each head its own angles.

    Plane ``i`` pairs dims ``(i, i + hd/2)``. Copied from topos-release/rope_pos.py:1204-1230.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    if cos.dim() == 4:
        c, s = cos.to(x.dtype), sin.to(x.dtype)
    else:
        c, s = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)  # (B,1,T,hd/2)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def ladder(base_step: float, ratio: float, planes: int) -> list[float]:
    """``base_step / ratio**p`` for p in 0..planes-1 (rope_pos.py:795, 804, 812)."""
    return [base_step / (ratio ** p) for p in range(planes)]


__all__ = ["ABSENT", "PlaneAllocator", "PlaneRange", "RotaryImprint", "apply_rotary", "ladder",
           "RotaryAllocation"]
