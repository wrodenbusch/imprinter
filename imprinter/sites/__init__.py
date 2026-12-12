"""The three injection sites, each a module that consumes ``pos[name]`` for the coordinates
assigned to it. Imports torch.

A site module is built from the spec's coordinates that name it, in order, and is the ONLY
place a coordinate's value touches the model. The GPT skeleton (imprinter.model) calls:

    rot   = sites.rotary(t, pos, device)      -> per-layer (cos, sin) or None
    x     = x + sites.embed(pos)              -> (B, t, n_embd) or 0
    bias  = sites.logit_bias(pos)             -> (B, nh, t, t) additive mask or None

so the model's forward has no coordinate names in it. This is what replaces model.py:297-330
(a branch per pos_mode plus special cases for depth_emb and depth_bias) and the sixteen
``is_*``/``use_*`` flags of GraphRoPE.__init__ (rope_pos.py:582-793).
"""
from imprinter.sites.rotary import RotaryImprint, PlaneAllocator, apply_rotary  # noqa: F401
from imprinter.sites.embed import EmbedImprint  # noqa: F401
from imprinter.sites.logit_bias import LogitBiasImprint  # noqa: F401
