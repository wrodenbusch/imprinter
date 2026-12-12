"""Cell indices for a binned coordinate. Shared by the EMBED site and the lookup baseline so
both read one quantisation with one absence rule -- morphe's route comparison enforced the same
by test (paper §3). Equal cells on [lo, hi) per component, clamped at the edges; computed in
float32 in both versions so a value on a cell edge lands in the same cell. NaN and +-inf are
absent, as everywhere else a float coordinate is read (sites/rotary.py)."""
from __future__ import annotations

from typing import Any


def cells_np(v: Any, *, bins: int, lo: float, hi: float) -> tuple[Any, Any]:
    """``v`` (n,) or (n, w) float -> joint cell index (n,) in [0, bins**w) and present (n,)."""
    import numpy as np
    v = np.asarray(v, np.float32)
    if v.ndim == 1:
        v = v[:, None]
    ok = np.isfinite(v)
    present = ok.all(axis=1)
    z = np.floor((np.where(ok, v, np.float32(0)) - np.float32(lo)) / np.float32(hi - lo)
                 * np.float32(bins))
    z = z.astype(np.int64).clip(0, bins - 1)
    idx = np.zeros(len(v), np.int64)
    for k in range(v.shape[1]):
        idx = idx * bins + z[:, k]
    return idx, present


def cells_torch(v: Any, *, bins: int, lo: float, hi: float, factored: bool = False):
    """``v`` (B, t) or (B, t, w) float. Joint: idx (B, t) and present (B, t). Factored: per
    component idx (B, t, w) and present (B, t, w)."""
    import torch
    if v.dim() == 2:
        v = v[..., None]
    v = v.float()
    ok = torch.isfinite(v)
    z = torch.floor((torch.where(ok, v, torch.zeros_like(v)) - lo) / (hi - lo) * bins)
    z = z.long().clamp(0, bins - 1)
    if factored:
        return z, ok
    idx = torch.zeros(v.shape[:-1], dtype=torch.long, device=v.device)
    for k in range(v.shape[-1]):
        idx = idx * bins + z[..., k]
    return idx, ok.all(-1)
