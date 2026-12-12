"""Outside injection methods used by tests (named by import path, never registered)."""
import torch.nn as nn

from imprinter import api
from imprinter.spec import Kind


@api.injection(api=1, version=1, hook="embed", kinds=list(Kind))
class LinearEmbed(nn.Module):
    """Holds an nn.Linear, whose reset_parameters draws from the global RNG."""

    def __init__(self, g, coords):
        super().__init__()
        self.names = [c.name for c in coords]
        self.lin = nn.Linear(1, g.n_embd)

    def embed(self, pos, t):
        return self.lin(pos[self.names[0]][:, :t].clamp(min=0).float()[..., None])
