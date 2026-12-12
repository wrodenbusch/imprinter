"""One table lookup, shared by the routes added in round four.

``sites/embed.py`` and ``sites/qk_sum.py`` each carry their own copy of this logic, and three
more routes landed at once; a fourth and fifth copy is how the absent-value handling drifts
apart between routes. They are deliberately left alone -- every result in the project rests on
them -- and the new routes share this instead.

The shape contract. A table is indexed by the coordinate's value and carries ``trailing`` dims
per entry:

    integer coordinate      (width, rows, *trailing)      summed over components
    float, joint bins       (bins**width, *trailing)      one entry per cell
    float, factored bins    (width, bins, *trailing)      summed over components

and the lookup returns ``(B, t, *trailing)``, **zero wherever the coordinate is absent**. Zero
is the identity for an additive route; a multiplicative route writes ``1 + s`` so that zero is
its identity too, which is why all three new routes can share one lookup.

Absence follows the DTYPE's convention, not the sign: the pack pads an integer coordinate with
ABSENT (-1) and a float one with NaN. Conflating them discards legitimately negative floats --
a signed metric, or one centred by subtracting its mean, silently loses half its range and
looks like it simply did not help. That trap cost a day in round four on another route.
"""
from __future__ import annotations

from typing import Any

import torch

from imprinter.sites.binning import cells_torch
from imprinter.spec import Coordinate


def lookup(coord: Coordinate, pos: dict[str, Any], t: int, table: Any, n_trailing: int) -> Any:
    """``(B, t, *trailing)`` from ``table`` for this coordinate, zero where it is absent."""
    a = coord.allocation
    v = pos[coord.name][:, :t]
    if a.bins is not None and not a.factored:
        idx, present = cells_torch(v, bins=a.bins, lo=a.lo, hi=a.hi)
        mask = present[(...,) + (None,) * n_trailing].to(table.dtype)
        return table[idx] * mask
    if a.bins is not None:
        idx, present = cells_torch(v, bins=a.bins, lo=a.lo, hi=a.hi, factored=True)
    else:
        vv = v if v.dim() == 3 else v[..., None]
        # The index is formed before the mask is applied, and long(NaN) is INT64_MIN, which
        # indexes out of bounds -- an IndexError on CPU, a device-side assert on CUDA whose
        # traceback points somewhere else entirely. Zero the absent positions first; `present`
        # multiplies them away regardless.
        present = ~torch.isnan(vv) if vv.dtype.is_floating_point else (vv >= 0)
        idx = torch.where(present, vv, torch.zeros_like(vv)).clamp(min=0).long()
    return sum(table[c][idx[..., c]] * present[(..., c) + (None,) * n_trailing].to(table.dtype)
               for c in range(coord.width))


def shape_for(coord: Coordinate, trailing: tuple[int, ...]) -> tuple[int, ...]:
    """The table shape this coordinate's allocation calls for, with ``trailing`` per entry."""
    a = coord.allocation
    if a.bins is not None:
        if a.lo is None or a.hi is None or not a.hi > a.lo:
            raise ValueError(f"{coord.name}: a binned coordinate needs lo < hi")
        return ((coord.width, a.bins) + trailing if a.factored
                else (a.bins ** coord.width,) + trailing)
    rows = a.rows if a.rows is not None else (
        coord.range + 1 if coord.range is not None else None)
    if rows is None:
        raise ValueError(f"{coord.name}: an integer coordinate needs rows or a range")
    return (coord.width, rows) + trailing
