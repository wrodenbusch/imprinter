"""A GPT whose only positional input is an imprinter built from a Spec.

The block stack is nanoGPT's as topos ships it (model.py:21-112: LayerNorm, CausalSelfAttention
with the optional ``rot`` argument, MLP, Block) and is copied unchanged when this is built. What
changes is ``GPT.__init__`` and ``forward``:

    topos model.py:195-250   if pos_mode == 'learned': wpe; == 'tree': TreeAddEmbedding;
                             in ROPE_MODES: GraphRoPE(...12 kwargs...); depth_emb; depth_bias
    here                     self.imprint = imprint   # Imprint(spec): three site modules, or fewer

    topos model.py:297-330   a branch per pos_mode, then rope_plan / rope_layer_split /
                             default loops over blocks (331-347)
    here                     x = wte(idx) + imprint.embed_sum(pos, t);
                             rot = imprint.rotate(t, pos, device); for block: x = block(x, rot)
                             (three hooks -- rotate, embed, attn_bias -- never a site name)

``configure_optimizers`` keeps nanoGPT's rule (2-D tensors decay) with one change: every
parameter owned by an imprinter site is in the no-decay group unless its allocation says
``decay=True``. This is model.py:428-449's ``rope_ids`` exclusion made structural -- there it
is opt-in via ``rope_decay=False`` and had to be extended by hand for depth_emb (445-447) and
depth_bias (working repo 526-528).

Checkpoints carry the spec JSON, not ``model_args``: resuming rebuilds the imprinter from the
spec (train.py:251-276 copies 17 named keys by hand), and ``imprint score`` reads the spec back
to know what it is scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from imprinter import api
from imprinter.spec import Spec


@dataclass
class ImprintReport:
    """What the arm costs, for disclosure beside every comparison."""
    rotated_planes_max: int
    idle_planes_min: int
    embed_params: int
    rotary_params: int
    logit_bias_params: int
    slow_kernel: bool
    #: QK_SUM route parameters. Last and defaulted, so a stored report from before round four
    #: still loads. Deliberately NOT counted in ``slow_kernel``: this route keeps the fast
    #: kernel, which is most of the reason it exists.
    qk_sum_params: int = 0
    #: The three routes added later in round four. Defaulted for the same reason: a report
    #: stored before they existed must still load. None of them costs the fast kernel either --
    #: VALUE_SUM adds to an input sdpa already takes, and the two scaling routes multiply
    #: tensors rather than materialising an N x N matrix.
    value_sum_params: int = 0
    qk_scale_params: int = 0
    residual_gate_params: int = 0


class Imprint(nn.Module):
    """The coordinates' injection methods, built from a spec, called through three hooks.

    Built-ins sit at fixed attributes (``rotary``, ``embed``, ``logit_bias``) so milestone-1
    parameter names (``imprint.rotary.step.depth``) and checkpoints are unchanged; outside
    injections (``Coordinate.inject``) sit in ``custom``. The model calls ``rotate``,
    ``embed_sum`` and ``attn_bias``; no coordinate or site name appears in its forward."""

    def __init__(self, spec: Spec) -> None:
        super().__init__()
        from imprinter import resolve
        from imprinter.sites.embed import EmbedImprint
        from imprinter.sites.logit_bias import LogitBiasImprint
        from imprinter.sites.pos_shift import PosShiftImprint
        from imprinter.sites.qk_scale import QkScaleImprint
        from imprinter.sites.qk_sum import QkSumImprint
        from imprinter.sites.residual_gate import ResidualGateImprint
        from imprinter.sites.value_sum import ValueSumImprint
        from imprinter.sites.rotary import RotaryImprint
        from imprinter.spec import Site
        self.spec = spec
        built = {Site.ROTARY: [], Site.EMBED: [], Site.LOGIT_BIAS: [], Site.QK_SUM: [],
                 Site.POS_SHIFT: [], Site.VALUE_SUM: [], Site.QK_SCALE: [],
                 Site.RESIDUAL_GATE: []}
        custom: dict[str, tuple] = {}
        for c in spec.coordinates:
            if c.site is Site.NONE:
                continue
            if c.inject:
                custom.setdefault(c.inject, (resolve.injection_of(c), []))[1].append(c)
            else:
                built[c.site].append(c)
        g = spec.geometry
        self.rotary = RotaryImprint(g, built[Site.ROTARY]) if built[Site.ROTARY] else None
        self.embed = EmbedImprint(g, built[Site.EMBED]) if built[Site.EMBED] else None
        self.logit_bias = (LogitBiasImprint(g, built[Site.LOGIT_BIAS])
                           if built[Site.LOGIT_BIAS] else None)
        self.qk = QkSumImprint(g, built[Site.QK_SUM]) if built[Site.QK_SUM] else None
        self.posshift = (PosShiftImprint(g, built[Site.POS_SHIFT])
                         if built[Site.POS_SHIFT] else None)
        self.vsum = ValueSumImprint(g, built[Site.VALUE_SUM]) if built[Site.VALUE_SUM] else None
        self.qkscale = (QkScaleImprint(g, built[Site.QK_SCALE])
                        if built[Site.QK_SCALE] else None)
        self.resgate = (ResidualGateImprint(g, built[Site.RESIDUAL_GATE])
                        if built[Site.RESIDUAL_GATE] else None)
        self._hooks = [r.meta["hook"] for r, _ in custom.values()]
        self.custom = nn.ModuleList([r.obj(g, cs) for r, cs in custom.values()]) if custom else None
        if int(self.rotary is not None) + self._hooks.count("rotate") > 1:
            raise ValueError("one rotate provider per arm: rotary planes cannot be shared between methods")

    def _providers(self, hook: str) -> list[nn.Module]:
        own = {"rotate": self.rotary, "embed": self.embed, "attn_bias": self.logit_bias,
               "qk_sum": self.qk, "pos_shift": self.posshift, "v_sum": self.vsum,
               "qk_scale": self.qkscale, "residual_gate": self.resgate}[hook]
        out = [own] if own is not None else []
        if self.custom is not None:
            out += [m for m, h in zip(self.custom, self._hooks) if h == hook]
        return out

    def rotate(self, t: int, pos, device):
        p = self._providers("rotate")
        return p[0].rotate(t, pos, device) if p else None

    def embed_sum(self, pos, t: int):
        out = None
        for m in self._providers("embed"):
            e = m.embed(pos, t)
            out = e if out is None else out + e
        return out

    def attn_bias(self, pos, t: int):
        out = None
        for m in self._providers("attn_bias"):
            b = m.attn_bias(pos, t)
            out = b if out is None else out + b
        return out

    def qk_sum(self, pos, t: int):
        """``(aq, ak)`` to add to the query and key, or None when no coordinate takes this
        route. Each side sums independently, so one coordinate may write the key only (Shaw's
        content-dependent term) while another writes both."""
        aq = ak = None
        for m in self._providers("qk_sum"):
            q, k = m.qk_sum(pos, t)
            if q is not None:
                aq = q if aq is None else aq + q
            if k is not None:
                ak = k if ak is None else ak + k
        return None if aq is None and ak is None else (aq, ak)

    def pos_shift(self, pos, t: int):
        """``(B, t)`` to add to the backbone's own position index, or None. Only a backbone with
        built-in position can honour it; the bundled model refuses rather than ignoring it."""
        out = None
        for m in self._providers("pos_shift"):
            s = m.pos_shift(pos, t)
            out = s if out is None else out + s
        return out

    def v_sum(self, pos, t: int):
        """``(B, 1 or H, t, head_dim)`` to add to the values, or None. Additive, so providers
        simply sum."""
        out = None
        for m in self._providers("v_sum"):
            e = m.v_sum(pos, t)
            if e is not None:
                out = e if out is None else out + e
        return out

    def qk_scale(self, pos, t: int):
        """``(fq, fk)`` factors for q and k, or None. Each provider returns ``1 + s``, so they
        compose by multiplication here -- two providers each asking for half the scaling give
        the product, which is the only composition that keeps a factor a factor."""
        fq = fk = None
        for m in self._providers("qk_scale"):
            got = m.qk_scale(pos, t)
            if got is None:
                continue
            a, b = got
            if a is not None:
                fq = a if fq is None else fq * a
            if b is not None:
                fk = b if fk is None else fk * b
        return None if fq is None and fk is None else (fq, fk)

    def residual_gate(self, pos, t: int):
        """``(B, t, 1)`` factor on each block contribution, or None. Composed by multiplication,
        as factors must be."""
        out = None
        for m in self._providers("residual_gate"):
            g = m.residual_gate(pos, t)
            if g is not None:
                out = g if out is None else out * g
        return out

    def decayed_parameters(self) -> list[nn.Parameter]:
        out = []
        for m in ([self.rotary, self.embed, self.logit_bias, self.qk, self.posshift,
                   self.vsum, self.qkscale, self.resgate] + list(self.custom or [])):
            if m is not None and hasattr(m, "decayed_parameters"):
                out += list(m.decayed_parameters())
        return out

    def report(self) -> ImprintReport:
        g = self.spec.geometry
        r = self.rotary.alloc.report() if self.rotary is not None else {
            "rotated_planes_max": 0, "idle_planes_min": g.n_planes}

        def n(m):
            return 0 if m is None else sum(p.numel() for p in m.parameters() if p.requires_grad)
        extra = {h: sum(n(m) for m, hh in zip(self.custom or [], self._hooks) if hh == h)
                 for h in ("rotate", "embed", "attn_bias", "qk_sum", "pos_shift",
                           "v_sum", "qk_scale", "residual_gate")}
        return ImprintReport(r["rotated_planes_max"], r["idle_planes_min"],
                             n(self.embed) + extra["embed"], n(self.rotary) + extra["rotate"],
                             n(self.logit_bias) + extra["attn_bias"],
                             bool(self._providers("attn_bias")),
                             n(self.qk) + extra["qk_sum"],
                             n(self.vsum) + extra["v_sum"],
                             n(self.qkscale) + extra["qk_scale"],
                             n(self.resgate) + extra["residual_gate"])

    def imprinter_parameters(self) -> list[nn.Parameter]:
        return list(self.parameters())


class ImprintedGPT(nn.Module):
    """The bundled backbone (``gpt`` below). ``imprint`` is built here when not given, with the
    global RNG saved and restored, as ``build`` does for every backbone.

    Since the backbone became a component (2026-10-14), ``build`` constructs the imprint before
    the model rather than after the block stack. One consequence: an outside injection that drew
    from the global RNG at construction would now draw from the state at the start of model
    construction rather than after the block stack. The draw is inside ``fork_rng`` either way,
    so nanoGPT's init is unaffected; the built-ins draw nothing, so A2 parity and every built-in
    arm are unchanged. No outside-injection arm had run before the change."""

    def __init__(self, spec: Spec, imprint: "Imprint | None" = None) -> None:
        if imprint is None:
            # The imprinter is built with the global RNG saved and restored: an outside method's
            # nn.Linear draws in reset_parameters and would shift every later nanoGPT init draw
            # (morphe linear_routes.py:66-71). A no-op for the built-ins, which draw nothing.
            with torch.random.fork_rng(devices=[]):
                imprint = Imprint(spec)
        super().__init__()
        import math
        from imprinter.nanogpt import Block, BlockConfig, LayerNorm
        g, c = spec.geometry, spec.corpus
        self.spec = spec
        cfg = BlockConfig(c.block_size, g.n_embd, g.n_head, g.bias, g.dropout)
        # Construction order matches topos GPT.__init__ (model.py:195-226) so the RNG draws do:
        # wte, blocks, ln_f, [the imprinter: no draws], lm_head.
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(c.vocab_size, g.n_embd),
            drop=nn.Dropout(g.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(g.n_layer)]),
            ln_f=LayerNorm(g.n_embd, bias=g.bias)))
        # Registered here, after the block stack, so module order (state_dict order, the init
        # loop's leaf order) is unchanged.
        self.imprint = imprint
        self.lm_head = nn.Linear(g.n_embd, c.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        # Registered LAST and ONLY for a corpus that carries vectors, so a discrete corpus makes
        # no draw on its account and every number this project has already measured is untouched.
        # ``_init_weights`` gives it nanoGPT's normal(0, 0.02) like any other Linear: **this is
        # the one place the zero-init principle deliberately does not apply**, because a
        # continuous token's vector IS its identity and a zero projection would leave it with
        # none. Zero-init belongs to imprints, which perturb an identity that already exists; an
        # input has nothing to perturb.
        self.cont_proj = nn.Linear(c.continuous_dim, g.n_embd) if c.continuous else None
        # The classification head, registered last and only for ``task="classify"`` -- so a
        # language-modelling arm makes no draw on its account and every id and number already
        # measured is untouched. It reads the LAST REAL POSITION's state, not a mean over
        # positions: attention here is causal, so only the final position has seen the whole
        # record, and a mean would average one full view with many partial ones. This is the
        # same choice a causal classifier normally makes, and it is the reason the batch carries
        # record lengths.
        self.cls_head = nn.Linear(g.n_embd, c.n_classes) if spec.task == "classify" else None
        # nanoGPT's init, in apply()'s leaf order, on everything but the imprinter: injection
        # methods initialise themselves (zeros or a private generator), and an outside
        # method's Linear must not shift the draws that make the block stack identical across
        # arms. Leaf order is the same in pre- and post-order, so topos parity (A2) holds.
        for name, m in self.named_modules():
            if name == "imprint" or name.startswith("imprint."):
                continue
            self._init_weights(m)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * g.n_layer))

    @staticmethod
    def _init_weights(module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _continuous(self, idx: torch.Tensor, x: torch.Tensor,
                    cont: torch.Tensor | None) -> torch.Tensor:
        """REPLACE the discrete embedding at continuous positions, never add to it.

        A position is either a symbol or a vector, never both: at a continuous position there is
        no discrete identity to perturb, so the projected vector *is* the embedding. "Add" was
        ruled out at design time because it is nearly indistinguishable from the existing EMBED
        route -- which also adds a vector per token -- and two mechanisms differing only in where
        the vector came from is a confusing contract for an outside author.

        For a corpus with no continuous positions this returns ``x`` itself, having executed one
        truthy test and no tensor operation: the discrete path must be bit-identical, not merely
        equal to within a tolerance.
        """
        if self.cont_proj is None:
            if cont is not None:
                raise ValueError(
                    f"continuous vectors were handed to a model built for corpus "
                    f"{self.spec.corpus.name!r}, whose continuous_dim is 0. Set the corpus's "
                    f"continuous_dim and continuous_id, or do not pass `cont`.")
            return x
        if cont is None:
            raise ValueError(
                f"corpus {self.spec.corpus.name!r} declares continuous_dim "
                f"{self.spec.corpus.continuous_dim} but no vectors reached the forward pass, so "
                f"every continuous position would silently train on the reserved id's embedding")
        mask = (idx == self.spec.corpus.continuous_id).unsqueeze(-1)
        return torch.where(mask, self.cont_proj(cont.to(x.dtype)), x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                pos: dict[str, torch.Tensor] | None = None,
                kv: dict | None = None, rec: dict | None = None,
                cont: torch.Tensor | None = None,
                lengths: torch.Tensor | None = None):
        from torch.nn import functional as F
        b, t = idx.size()
        x = self.transformer.wte(idx)
        x = self._continuous(idx, x, cont)
        e = self.imprint.embed_sum(pos, t)
        if e is not None:
            x = x + e.to(x.dtype)
        rot = self.imprint.rotate(t, pos, idx.device)
        bias = self.imprint.attn_bias(pos, t)        # None unless something provides attn_bias
        qk = self.imprint.qk_sum(pos, t)             # (aq, ak), or None: the QK_SUM route
        vs = self.imprint.v_sum(pos, t)              # added to the values
        qks = self.imprint.qk_scale(pos, t)          # (fq, fk) multiplicative factors
        gate = self.imprint.residual_gate(pos, t)    # per-token factor on each block's write
        if self.imprint.pos_shift(pos, t) is not None:
            raise ValueError(
                "this backbone has no built-in position to shift, so a Site.POS_SHIFT "
                "coordinate would silently do nothing here. Its position arrives as an ordinary "
                "rotary coordinate, where shifting the index IS changing the coordinate's "
                "values -- so put the shift into that coordinate instead. The route exists for "
                "a pretrained backbone whose position is baked into its own forward pass; a "
                "backbone that honours this hook says so in its documentation.")
        x = self.transformer.drop(x)
        # ``rec`` collects each layer's PRE-ROTATION keys and values; ``kv`` substitutes a
        # span's. That cut is the point of the exercise: a cache taken before the rotation can
        # be re-indexed to any offset exactly, one taken after cannot. docs/SPLICE-DESIGN.md.
        for i, block in enumerate(self.transformer.h):
            x = block(x, rot, bias, kv, rec, i, qk, vs, qks, gate)
        x = self.transformer.ln_f(x)
        if self.cls_head is not None:
            return self._classify(x, targets, lengths)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            logits, loss = self.lm_head(x[:, [-1], :]), None
        return logits, loss

    def _classify(self, x: torch.Tensor, targets: torch.Tensor | None,
                  lengths: torch.Tensor | None):
        """One logit vector per RECORD, read at its last real position.

        ``(B, n_classes)`` rather than ``(B, t, vocab)``: the shape difference is deliberate, so
        a classifier's output cannot be fed to anything expecting per-token logits without
        failing loudly. ``targets`` is ``(B,)`` class indices for the same reason.
        """
        from torch.nn import functional as F
        b, t, _ = x.shape
        if lengths is None:
            # Without lengths the last real position is unknowable, and guessing ``t - 1`` would
            # read padding for every record shorter than the batch's longest -- a silent,
            # length-dependent corruption of exactly the records a bucketed batch mixes.
            raise ValueError("a classify forward pass needs the batch's record lengths; "
                             "ImprintedPack.get_batch_records returns them as its fifth element")
        last = (lengths.clamp(min=1) - 1).to(x.device)
        pooled = x[torch.arange(b, device=x.device), last]        # (B, n_embd)
        logits = self.cls_head(pooled)
        if targets is None:
            return logits, None
        if targets.dim() != 1:
            raise ValueError(f"classify targets must be (B,) class indices, got "
                             f"{tuple(targets.shape)}; this is what a per-token target tensor "
                             f"looks like when a read spec has been pointed at a classify model")
        return logits, F.cross_entropy(logits, targets)

    def configure_optimizers(self, weight_decay: float, learning_rate: float,
                             betas: tuple[float, float], device_type: str):
        """nanoGPT's rule (2-D decays) with every imprinter parameter in the no-decay group
        unless its allocation says ``decay=True`` (model.py:428-449, made structural)."""
        import inspect
        params = {n: p for n, p in self.named_parameters() if p.requires_grad}
        imp = {id(p) for p in self.imprint.imprinter_parameters()}
        imp -= {id(p) for p in self.imprint.decayed_parameters()}
        decay = [p for p in params.values() if p.dim() >= 2 and id(p) not in imp]
        nodecay = [p for p in params.values() if p.dim() < 2 or id(p) in imp]
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": nodecay, "weight_decay": 0.0}]
        fused = "fused" in inspect.signature(torch.optim.AdamW).parameters and device_type == "cuda"
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas,
                                 **(dict(fused=True) if fused else {}))


@api.backbone(api=1, version=1)
def gpt(spec: Spec, imprint: "Imprint", **_: Any) -> "ImprintedGPT":
    """The bundled backbone: nanoGPT as topos ran it (model.py), with the imprint's three hooks."""
    return ImprintedGPT(spec, imprint)


def build(spec: Spec) -> nn.Module:
    """The model for an arm: its imprint (built with the global RNG saved and restored) inside the
    spec's backbone. One path for every backbone, the bundled one included."""
    from imprinter import resolve
    from imprinter.api import ComponentError
    with torch.random.fork_rng(devices=[]):
        imprint = Imprint(spec)
    r = resolve.backbone_of(spec)
    m = r.obj(spec, imprint)
    if not isinstance(m, nn.Module) or getattr(m, "imprint", None) is not imprint:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{r.ref}: build(spec, imprint) must return "
                             "an nn.Module that holds the imprint as .imprint, so its parameters train")
    if not callable(getattr(m, "configure_optimizers", None)):
        raise ComponentError("COMPONENT_UNRESOLVED", f"{r.ref}: the module has no "
                             "configure_optimizers(weight_decay, learning_rate, betas, device_type)")
    return m
