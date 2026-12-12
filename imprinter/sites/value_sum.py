"""VALUE_SUM: a learned vector added to the VALUES, per head, before attention.

**The only route that changes what is retrieved rather than who attends.** ROTARY, QK_SUM,
QK_SCALE and LOGIT_BIAS all act on the query-key product, so every one of them decides *where a
head looks*. This one leaves the attention weights untouched and changes *what the head brings
back* from wherever it was already looking.

That makes its failure mode sharp and worth predicting before any arm runs. A coordinate here
cannot redirect a head, so if a corpus's gains come from the model needing to attend somewhere
different, this route will be null however good the coordinate is. It should pay only where the
useful information is about the token being retrieved rather than about which token to retrieve
-- the same distinction as "tell me which residue to look at" versus "tell me something extra
about the residue I am already looking at".

A note on where it lands. ``y = sum_j p_ij v_j``, so adding ``b_j`` to every value contributes
``sum_j p_ij b_j`` to the output: an attention-weighted average of the coordinate's vectors.
Where attention is diffuse that is close to a constant, and where it is peaked it approaches
``b`` of the attended token. So the route's expressiveness depends on how sharp the attention
already is, which is not true of any other route here and is worth saying in a write-up.

Zero-initialised, so an arm starts bit-identical to its baseline. No ``normal`` option: a random
table on the values perturbs every retrieved vector at step 0, which is a different model rather
than a contrast. Keeps the fast kernel, because ``v`` is simply another input to it.

Standard library plus torch.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from imprinter import api
from imprinter.sites._tables import lookup, shape_for
from imprinter.sites.rotary import _SafeParameterDict
from imprinter.spec import Coordinate, Geometry, Kind


@api.injection(api=1, version=1, hook="v_sum", kinds=list(Kind))
class ValueSumImprint(nn.Module):
    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        super().__init__()
        self.n_head = geometry.n_head
        self.head_dim = geometry.n_embd // geometry.n_head
        self.coords = list(coords)
        self.tables = _SafeParameterDict()
        for c in self.coords:
            h = 1 if c.allocation.shared_across_heads else self.n_head
            self.tables[c.name] = nn.Parameter(
                torch.zeros(shape_for(c, (h, self.head_dim))))

    def v_sum(self, pos: dict[str, torch.Tensor], t: int):
        """The ``v_sum`` hook: ``(B, 1 or H, t, head_dim)`` to add to the values, or None."""
        out = None
        for c in self.coords:
            e = lookup(c, pos, t, self.tables[c.name], 2).permute(0, 2, 1, 3)
            out = e if out is None else out + e
        return out

    def decayed_parameters(self) -> list[nn.Parameter]:
        return [self.tables[c.name] for c in self.coords if c.allocation.decay]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
