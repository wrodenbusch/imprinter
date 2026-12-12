"""QK_SCALE: a learned per-token scalar multiplying the query and/or key, as ``1 + s``.

The multiplicative sibling of QK_SUM, and the three things it is worth knowing about it were
verified numerically before this module was written rather than argued for afterwards.

**Query only is a per-token attention TEMPERATURE.** Scaling ``q_i`` by ``(1+s_i)`` multiplies
every logit in token ``i``'s row by the same factor, so after the softmax it sharpens or
flattens how much that token attends at all -- and it provably leaves the ORDER of what ``i``
attends to unchanged. It changes the entropy of a token's attention, never its preference. No
other route in this harness can do that.

**Query and key together give an exact rank-1 multiplicative gate on the logits**,
``m_ij = (1+s_i)(1+s_j)``, and it stays on the fast kernel: checked against a directly computed
``u_i w_j`` gate to 1.2e-07.

**It is not expressible through LOGIT_BIAS, and that is the point.** Reproducing a temperature
additively would need ``s_i * q_i.k_j``, which depends on the content; a content-independent
bias table cannot do it at any width. Measured: the bias that would be needed differs by up to
3.8 in logits between two draws of the same coordinate with different content.

**What it still cannot do**, so nobody records this route as retiring more than it does. Rank-1
cannot mask a single pair: zeroing ``m_ij`` requires zeroing a whole row or column. So "gate one
relation off and leave the others" remains out of reach, and the multiplicative entry in
docs/GUESSES.md's unbuilt-routes claims are only PARTLY addressed here. The general case needs the
attention probabilities, which the fast kernel never materialises, at the bias route's cost.

``clamp`` bounds ``s``. A factor of 0 makes a token's attention uniform and a large factor makes
it argmax-hard; both are reachable and neither is likely to be wanted by accident. Zero-init, so
the factor starts at exactly 1.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from imprinter import api
from imprinter.sites._tables import lookup, shape_for
from imprinter.sites.rotary import _SafeParameterDict
from imprinter.spec import Coordinate, Geometry, Kind


@api.injection(api=1, version=1, hook="qk_scale", kinds=list(Kind))
class QkScaleImprint(nn.Module):
    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        super().__init__()
        self.n_head = geometry.n_head
        self.coords = list(coords)
        self.tables = _SafeParameterDict()
        for c in self.coords:
            a = c.allocation
            if not (a.to_q or a.to_k):
                raise ValueError(f"{c.name}: a QK_SCALE coordinate with to_q and to_k both "
                                 "false multiplies nothing; use Site.NONE if that was meant")
            h = 1 if a.shared_across_heads else self.n_head
            self.tables[c.name] = nn.Parameter(torch.zeros(shape_for(c, (h, 1))))

    def qk_scale(self, pos: dict[str, torch.Tensor], t: int):
        """``(fq, fk)``, each ``(B, 1 or H, t, 1)`` to MULTIPLY q and k by, or None per side.

        Both are ``1 + s`` with the sum of every contributing coordinate's ``s``, so an absent
        value leaves the factor at exactly 1 and two coordinates compose additively in ``s``
        (multiplicatively in the factor would make each one's effect depend on the others').
        """
        sq = sk = None
        for c in self.coords:
            a = c.allocation
            s = lookup(c, pos, t, self.tables[c.name], 2).permute(0, 2, 1, 3)
            if a.clamp is not None:
                s = s.clamp(-float(a.clamp), float(a.clamp))
            if a.to_q:
                sq = s if sq is None else sq + s
            if a.to_k:
                sk = s if sk is None else sk + s
        if sq is None and sk is None:
            return None
        return (None if sq is None else 1.0 + sq, None if sk is None else 1.0 + sk)

    def decayed_parameters(self) -> list[nn.Parameter]:
        return [self.tables[c.name] for c in self.coords if c.allocation.decay]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
