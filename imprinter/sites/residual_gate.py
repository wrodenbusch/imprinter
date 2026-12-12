"""RESIDUAL_GATE: a learned per-token factor on a block's contribution to the residual stream.

How loudly a token **speaks**, rather than who hears it. Written ``1 + g`` with ``g``
zero-initialised, so the identity is the starting point.

**Why the contribution and not the normalised input.** Scaling the block's input would scale
what the token READS as well -- its query, key and value all derive from it -- so an arm would
be testing two mechanisms at once and could not attribute a result to either. Scaling the
contribution leaves the read side exactly as it was, which is what makes the arm interpretable.
That is the one real design choice in this route, and the alternative is a different route
rather than a variation on this one.

**One scalar per token, not per head**: the residual stream is not head-split, so a per-head
gate has nowhere to apply. Unlike QK_SCALE, this route is therefore blind to which head did the
work; it can only turn a whole block's update for a token up or down.

**What it is.** A per-token, coordinate-driven LayerScale: the same shape of intervention as the
learned per-channel constant in CaiT, but keyed by a coordinate and applied per token rather
than per channel. The two model forms differ -- the bundled model adds attention and MLP
sequentially, ProGen2 adds them in parallel from one normalisation -- and the same factor is
applied to each contribution in both, so "the block wrote less for this token" means the same
thing in each.

``clamp`` defaults to 1.0, which lets the write be silenced (factor 0) or doubled and forbids a
sign flip. A negative factor would make the block subtract what it would otherwise add, which is
a different and much stranger mechanism; if an arm wants it, it should say so by raising the
clamp deliberately.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from imprinter import api
from imprinter.sites._tables import lookup, shape_for
from imprinter.sites.rotary import _SafeParameterDict
from imprinter.spec import Coordinate, Geometry, Kind


@api.injection(api=1, version=1, hook="residual_gate", kinds=list(Kind))
class ResidualGateImprint(nn.Module):
    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        super().__init__()
        self.coords = list(coords)
        self.tables = _SafeParameterDict()
        for c in self.coords:
            self.tables[c.name] = nn.Parameter(torch.zeros(shape_for(c, (1,))))

    def residual_gate(self, pos: dict[str, torch.Tensor], t: int):
        """``(B, t, 1)`` to multiply each of a block's contributions by, or None.

        ``1 + g`` with the summed ``g`` of every contributing coordinate, so an absent value
        leaves the factor at exactly 1.
        """
        g = None
        for c in self.coords:
            s = lookup(c, pos, t, self.tables[c.name], 1)
            if c.allocation.clamp is not None:
                s = s.clamp(-float(c.allocation.clamp), float(c.allocation.clamp))
            g = s if g is None else g + s
        return None if g is None else 1.0 + g

    def decayed_parameters(self) -> list[nn.Parameter]:
        return [self.tables[c.name] for c in self.coords if c.allocation.decay]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
