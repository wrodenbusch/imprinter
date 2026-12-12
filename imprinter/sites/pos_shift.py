"""POS_SHIFT: move a token along the backbone's own position line.

The fifth route, and the only one aimed at a **frozen** pretrained model.

The other four hand the model something it was never trained to read. A frozen stack therefore
barely responds to any of them -- measured on ProGen2 with torsions through the embedding, a
frozen base came out at 2.559 against 2.551 for no coordinate at all, which is *worse than
nothing*. The model has to learn a reading, and learning a reading needs weight updates.

This route changes an input the model is already fluent in. Its attention heads were trained to
use position-induced angle differences in ``q.k``; "closer in angle, attend more" is machinery
the pretrained weights already implement. So instead of adding a novel vector, add to the
**position index** before the backbone computes its angles:

    angle_p(t)  =  (t + lambda * c_t) * inv_freq_p

Because every position plane scales the same index by its own frequency, the relative angle
between two tokens becomes

    (t_i - t_j)  +  lambda * (c_i - c_j)

so the model perceives the pair as **nearer or further than their sequence separation**, in the
units it understands. Nothing new has to be read. At ``lambda = 0`` the arm is the unmodified
model, exactly.

**It trains one scalar, or none.** With ``learned=True`` the only parameter is lambda; with
``learned=False`` the arm trains nothing whatsoever, and any gain is a pretrained model using
information it was never given. One scalar cannot overfit, which is what makes a frozen result
here interpretable rather than an adapter in disguise.

**What it cannot do.** A per-token shift is one number per token, so it can express one
dimension of structure -- a depth, a burial, a coordinate along an axis -- and not an arbitrary
pairwise closeness. Two residues get the same effective separation as any other pair with the
same shift difference. Genuine pairwise structure wants ``LOGIT_BIAS`` or ``QK_SUM``. Do not
reach for this route for a quantity that is irreducibly pairwise.

**Only for backbones with built-in position.** The bundled nanoGPT has none: its position
arrives as an ordinary rotary coordinate, where shifting the index is identical to changing the
coordinate's values, so there is nothing to shift and the model refuses rather than silently
ignoring the coordinate. ``imprinter_extensions.progen`` honours it.

Standard library plus torch.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from imprinter import api
from imprinter.spec import Coordinate, Geometry, Kind


@api.injection(api=1, version=1, hook="pos_shift", kinds=list(Kind))
class PosShiftImprint(nn.Module):
    def __init__(self, geometry: Geometry, coords: list[Coordinate]) -> None:
        super().__init__()
        self.coords = list(coords)
        self.scales = nn.ParameterDict()
        for c in self.coords:
            if c.width != 1:
                raise ValueError(f"{c.name}: POS_SHIFT takes one scalar per token, so width must "
                                 f"be 1, not {c.width}; a wide coordinate has no single position "
                                 "to move a token to -- use EMBED, or reduce it first")
            a = c.allocation
            if a.learned:
                self.scales[c.name] = nn.Parameter(torch.tensor(float(a.scale)))

    def pos_shift(self, pos: dict[str, torch.Tensor], t: int) -> torch.Tensor:
        """The ``pos_shift`` hook: ``(B, t)`` positions to add to the token index."""
        out = None
        for c in self.coords:
            a = c.allocation
            v = pos[c.name][:, :t]
            if v.dim() == 3:
                v = v[..., 0]
            # NaN (or a negative integer) means absent, and a single NaN here would poison every
            # angle in that row -- the same class of trap as the out-of-bounds index in
            # sites/embed. Absent tokens are dropped from the scaled term and then given
            # ``absent`` directly, because ``absent`` is declared as a shift IN POSITIONS: it
            # says where an unknown token should sit, so multiplying it by a scale in
            # positions-per-coordinate-unit would be a unit error. 0.0 leaves them put.
            # **Absence follows the dtype's convention, and conflating them is a trap I set.**
            # The pack pads an integer coordinate with ABSENT (-1) and a float one with NaN
            # (pack.py's get_batch_records says so). Treating `v < 0` as absent for a FLOAT
            # coordinate would silently discard every legitimately negative value -- so a signed
            # metric, or a coordinate someone centred by subtracting its mean, would lose half
            # its range and look like it simply did not help. A round-four campaign found this
            # by auditing the source rather than by being bitten, which is luckier than it
            # sounds: centring before masking changes the experiment with no error.
            was_float = v.dtype.is_floating_point
            v = v.to(torch.float32)
            gone = torch.isnan(v) if was_float else (v < 0)
            lam = self.scales[c.name] if a.learned else torch.tensor(
                float(a.scale), device=v.device, dtype=torch.float32)
            s = torch.where(gone, torch.zeros_like(v), v) * lam
            if a.clamp is not None:
                s = s.clamp(-float(a.clamp), float(a.clamp))
            s = torch.where(gone, torch.full_like(s, float(a.absent)), s)
            out = s if out is None else out + s
        return out

    def decayed_parameters(self) -> list[nn.Parameter]:
        return [self.scales[c.name] for c in self.coords
                if c.allocation.decay and c.name in self.scales]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
