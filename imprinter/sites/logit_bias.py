"""LOGIT_BIAS: a per-head scalar added to attention logits, indexed by a bucket. Zero-
initialised; one table shared across layers (T5; topos working-repo model.py:296-326). Forms:

  rel   round((v_i - v_j) / bucket_width), halves away from zero, clamped to +-buckets: the
        RELATIVE difference of a scalar -- the arm morphe's paper says is missing (§3, §9.3),
        the one that tests whether rotation merely hard-codes difference-taking;
  abs   floor(v_j / bucket_width) over ``buckets`` (or ``range + 1``) values: the key's own
        value (morphe's absolute per-key bias, which cannot express a relation by construction);
  dist  floor(|x_i - x_j| / bucket_width) of a 3-vector coordinate: the pairwise distance
        between token i's and token j's positions, a pairwise channel no per-token coordinate
        can express (e.g. residue positions in the cath extension; morphe paper §5).

``key_offset`` makes the key side read the coordinate that many positions earlier: with a
shift-1 field coordinate, key_offset=1 compares the token being predicted (x_{i+1}) with the
token whose identity sits at key j (x_j).

A pair with either value absent (-1 for integers; NaN or any non-finite component for floats)
reads one extra learned bucket ("unknown"; for abs, only the key matters). Every index is in
range and every table entry finite, so the bias is finite everywhere and the causal -inf is the
only non-finite value softmax sees. Costs the flash kernel: sdpa takes a float mask or
is_causal, not both (SLOW_KERNEL; topos measured 6.6x slower per step for ``rel``)."""
from __future__ import annotations

import torch
import torch.nn as nn

from imprinter import api
from imprinter.spec import Coordinate, Geometry, Kind, LogitBiasAllocation


@api.injection(api=1, version=1, hook="attn_bias", kinds=list(Kind))
class LogitBiasImprint(nn.Module):
    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        super().__init__()
        self.n_head = geometry.n_head
        self.coords = list(coords)
        self.tables = nn.ParameterDict()
        for c in self.coords:
            a = c.allocation
            if not a.shared_across_layers:
                raise NotImplementedError(f"{c.name}: per-layer bias tables are not built yet")
            k = self._k(c)
            n = {"rel": 2 * k + 1, "abs": k, "dist": k}[a.form] + 1      # + the unknown bucket
            self.tables[c.name] = nn.Parameter(torch.zeros(self.n_head, n))

    @staticmethod
    def _k(c: Coordinate) -> int:
        """``rel``: the clamp radius; ``abs`` and ``dist``: the number of value buckets. From a
        declared range, ``abs`` takes ``range + 1`` so values 0..range each get their own."""
        a = c.allocation
        if a.buckets is not None:
            return int(a.buckets)
        if c.range is None:
            raise ValueError(f"{c.name}: a logit bias needs buckets or a declared range")
        return int(c.range) + (1 if a.form == "abs" else 0)

    @staticmethod
    def _keys(v: torch.Tensor, off: int) -> torch.Tensor:
        """The key side of the pair: the coordinate ``off`` positions earlier, absent before it."""
        if off == 0:
            return v
        pad = torch.full_like(v[:, :off], float("nan") if v.is_floating_point() else -1)
        return torch.cat([pad, v[:, :-off]], dim=1)[:, :v.shape[1]]

    @staticmethod
    def _scalar(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(absent mask, value with absent set to 0) of a scalar coordinate, both ``(B, t)``."""
        vv = v if v.dim() == 2 else v[..., 0]
        if vv.is_floating_point():
            bad = ~torch.isfinite(vv)
            return bad, vv.float().masked_fill(bad, 0.0)
        return vv < 0, vv.clamp(min=0).float()

    def _index(self, c: Coordinate, v: torch.Tensor) -> torch.Tensor:
        """``(B, t, t)`` bucket per (query i, key j)."""
        a, k = c.allocation, self._k(c)
        vk = self._keys(v, a.key_offset)
        if a.form == "dist":
            mq, mk = ~torch.isfinite(v).all(-1), ~torch.isfinite(vk).all(-1)
            xq = v.float().masked_fill(mq[..., None], 0.0)
            xk = vk.float().masked_fill(mk[..., None], 0.0)
            # Exact differences, not the matmul expansion (whose rounding can move a pair
            # across a bucket edge, or put a token a nonzero distance from itself).
            d = torch.cdist(xq, xk, compute_mode="donot_use_mm_for_euclid_dist")
            idx = torch.floor(d / a.bucket_width).long().clamp(0, k - 1)
            return idx.masked_fill(mq[:, :, None] | mk[:, None, :], k)
        mq, xq = self._scalar(v)
        mk, xk = self._scalar(vk)
        if a.form == "rel":
            d = xq[:, :, None] - xk[:, None, :]                     # query minus key
            # Halves away from zero (torch.round goes to even, which makes buckets uneven).
            r = torch.sign(d) * torch.floor(d.abs() / a.bucket_width + 0.5)
            idx = r.long().clamp(-k, k) + k
            return idx.masked_fill(mq[:, :, None] | mk[:, None, :], 2 * k + 1)
        idx = torch.floor(xk / a.bucket_width).long().clamp(0, k - 1)[:, None, :]
        idx = idx.expand(-1, xq.shape[1], -1)
        return idx.masked_fill(mk[:, None, :].expand_as(idx), k)

    def attn_bias(self, pos: dict[str, torch.Tensor], t: int) -> torch.Tensor:
        """``(B, n_head, t, t)`` additive logit bias, NOT causally masked (attention does that)."""
        out = None
        for c in self.coords:
            idx = self._index(c, pos[c.name][:, :t])
            b = self.tables[c.name][:, idx].permute(1, 0, 2, 3)     # (B, nh, t, t)
            out = b if out is None else out + b
        return out

    def decayed_parameters(self) -> list[nn.Parameter]:
        return [self.tables[c.name] for c in self.coords if c.allocation.decay]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


__all__ = ["LogitBiasImprint", "LogitBiasAllocation"]
