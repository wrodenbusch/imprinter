"""QK_SUM: a learned vector added to the query and/or key, per head, after the rotation.

The fourth route, and the first one added after the original three. Its argument is in
docs/{RULES,MEASURED}.md under site=qk_sum; the short version is that expanding the attention logit

    (q + a_i) . (k + a_j)  =  q.k  +  q.a_j  +  a_i.k  +  a_i.a_j

gives four terms rather than one. ``q.k`` is the content term we already have. ``a_i.a_j`` is a
scalar determined by the two positions' coordinates alone, which is exactly what ``LOGIT_BIAS``
computes -- so this route *contains* that one. And ``q.a_j`` is content-DEPENDENT: the query
decides how much it cares about the key's coordinate. A scalar added after ``q.k`` provably
cannot express that, which is the boundary docs/COMMON.md warns agents about;
here it falls out of the algebra.

Two properties worth holding onto, because they are the reasons to prefer and to distrust it.

**It keeps the fast attention kernel.** The coordinate folds into q and k, so ``sdpa`` is called
with ``is_causal=True`` and no float mask. Measured on the bias route, which cannot do this:
703 ms a step against 61.

**It is not norm-preserving.** A rotation cannot change how much attention a position attracts
in total, only where that attention goes; an additive term can. New capacity -- an attention sink
as a learned function of a coordinate -- and new failure mode, since a table with large rows
swamps the content term. Zero init means an arm starts bit-identical to its baseline, so any
such drift is something the optimiser chose.

Shapes follow ``sites.embed`` exactly, with ``n_embd`` replaced by the head dimension and a head
axis added: ``(width, rows, H, hs)`` for an integer coordinate, ``(bins**width, H, hs)`` for a
joint-binned float, ``(width, bins, H, hs)`` when factored. ``H`` is 1 when
``shared_across_heads``. Binning is ``sites.binning``, the same quantisation the lookup baseline
and the embed route read, so the three routes see the identical discretisation of a float.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from imprinter import api
from imprinter.sites.binning import cells_torch
from imprinter.sites.rotary import _SafeParameterDict
from imprinter.spec import Coordinate, Geometry, Kind


@api.injection(api=1, version=1, hook="qk_sum", kinds=list(Kind))
class QkSumImprint(nn.Module):
    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        super().__init__()
        self.n_head = geometry.n_head
        self.head_dim = geometry.n_embd // geometry.n_head
        self.coords = list(coords)
        self.tables = _SafeParameterDict()
        for c in self.coords:
            a = c.allocation
            if not (a.to_q or a.to_k):
                raise ValueError(f"{c.name}: a QK_SUM coordinate with to_q and to_k both false "
                                 "enters nothing; use Site.NONE if that is what you meant")
            h = 1 if a.shared_across_heads else self.n_head
            if a.bins is not None:
                if a.lo is None or a.hi is None or not a.hi > a.lo:
                    raise ValueError(f"{c.name}: a binned QK_SUM coordinate needs lo < hi")
                shape = ((c.width, a.bins, h, self.head_dim) if a.factored
                         else (a.bins ** c.width, h, self.head_dim))
            else:
                rows = a.rows if a.rows is not None else (
                    c.range + 1 if c.range is not None else None)
                if rows is None:
                    raise ValueError(f"{c.name}: an integer QK_SUM coordinate needs rows or a range")
                shape = (c.width, rows, h, self.head_dim)
            # Zero, always. "normal" is deliberately not offered: a random table on q and k is a
            # random perturbation of every attention logit at step 0, which is not a contrast
            # against a baseline, it is a different model.
            self.tables[c.name] = nn.Parameter(torch.zeros(shape))

    def _vectors(self, pos: dict[str, torch.Tensor], t: int, c: Coordinate) -> torch.Tensor:
        """``(B, 1 or H, t, hs)`` for one coordinate: zero wherever its value is absent."""
        a, tab = c.allocation, self.tables[c.name]
        v = pos[c.name][:, :t]
        if a.bins is not None and not a.factored:
            idx, present = cells_torch(v, bins=a.bins, lo=a.lo, hi=a.hi)
            e = tab[idx] * present[..., None, None].to(tab.dtype)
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
            e = sum(tab[k][idx[..., k]] * present[..., k, None, None].to(tab.dtype)
                    for k in range(c.width))
        # (B, t, H, hs) -> (B, H, t, hs), the layout attention wants
        return e.permute(0, 2, 1, 3)

    def qk_sum(self, pos: dict[str, torch.Tensor], t: int):
        """The ``qk_sum`` hook: ``(aq, ak)``, either side None when nothing writes it."""
        aq = ak = None
        for c in self.coords:
            e = self._vectors(pos, t, c)
            if c.allocation.to_q:
                aq = e if aq is None else aq + e
            if c.allocation.to_k:
                ak = e if ak is None else ak + e
        return aq, ak

    def decayed_parameters(self) -> list[nn.Parameter]:
        return [self.tables[c.name] for c in self.coords if c.allocation.decay]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
