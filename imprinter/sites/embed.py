"""EMBED: an additive table per coordinate -- the absolute-value route (topos depth_emb,
tree_pos.TreeAddEmbedding; morphe's per-cell lookup arm). Zero-initialised, so an arm is
identical to its baseline at step 0 (model.py:262-268). ABSENT/NaN adds a zero vector, not
row 0 (tree_pos.py:40-43). Tables are plain Parameters, not nn.Embedding, so the model's
nanoGPT init never touches them.

Shapes: an integer coordinate gets ``(width, rows, n_embd)`` (one table per component, summed);
a binned float gets one joint table ``(bins**width, n_embd)``, or ``(width, bins, n_embd)``
summed per component when ``factored``. Binning is ``sites.binning``, the same quantisation the
lookup baseline reads."""
from __future__ import annotations

import torch
import torch.nn as nn

from imprinter import api
from imprinter.sites.binning import cells_torch
from imprinter.sites.rotary import _SafeParameterDict
from imprinter.spec import Coordinate, Geometry, Kind


def _seed(name: str) -> int:
    """A table's private seed: stable across runs and machines, distinct per coordinate, so two
    same-shape tables do not start with identical rows."""
    import hashlib
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") & (2 ** 63 - 1)


@api.injection(api=1, version=1, hook="embed", kinds=list(Kind))
class EmbedImprint(nn.Module):
    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        super().__init__()
        self.n_embd = geometry.n_embd
        self.coords = list(coords)
        self.tables = _SafeParameterDict()          # names one-to-one, as in rotary
        for c in self.coords:
            a = c.allocation
            if a.share_table_with:
                raise NotImplementedError(f"{c.name}: share_table_with is not built yet")
            if a.bins is not None:
                if a.lo is None or a.hi is None or not a.hi > a.lo:
                    raise ValueError(f"{c.name}: a binned EMBED coordinate needs lo < hi")
                shape = (c.width, a.bins, self.n_embd) if a.factored else (a.bins ** c.width, self.n_embd)
            else:
                rows = a.rows if a.rows is not None else (c.range + 1 if c.range is not None else None)
                if rows is None:
                    raise ValueError(f"{c.name}: an integer EMBED coordinate needs rows or a range")
                shape = (c.width, rows, self.n_embd)
            t = torch.zeros(shape)
            if a.init == "normal":           # a private generator: the global RNG is not touched
                t.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(_seed(c.name)))
            self.tables[c.name] = nn.Parameter(t)

    def embed(self, pos: dict[str, torch.Tensor], t: int) -> torch.Tensor:
        """The ``embed`` hook: ``(B, t, n_embd)``, zero wherever a coordinate is absent."""
        out = None
        for c in self.coords:
            a, tab = c.allocation, self.tables[c.name]
            v = pos[c.name][:, :t]
            if a.bins is not None and not a.factored:
                idx, present = cells_torch(v, bins=a.bins, lo=a.lo, hi=a.hi)
                e = tab[idx] * present[..., None].to(tab.dtype)
            else:
                if a.bins is not None:
                    idx, present = cells_torch(v, bins=a.bins, lo=a.lo, hi=a.hi, factored=True)
                else:
                    vv = v if v.dim() == 3 else v[..., None]
                    # NaN is how a float field says ABSENT, and `present` already masks it out --
                    # but the index is computed before the mask is applied, and long(NaN) is
                    # INT64_MIN, which indexes the table out of bounds. On CPU that is an
                    # IndexError; on CUDA a device-side assert whose stack trace points somewhere
                    # else entirely. Zero the absent positions first: they contribute nothing
                    # either way, since `present` multiplies them by 0.
                    present = vv >= 0                   # False for NaN, by IEEE comparison
                    idx = torch.where(present, vv, torch.zeros_like(vv)).clamp(min=0).long()
                e = sum(tab[k][idx[..., k]] * present[..., k, None].to(tab.dtype)
                        for k in range(c.width))
            out = e if out is None else out + e
        return out

    def decayed_parameters(self) -> list[nn.Parameter]:
        return [self.tables[c.name] for c in self.coords if c.allocation.decay]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
