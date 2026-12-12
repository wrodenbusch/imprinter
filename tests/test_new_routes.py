"""VALUE_SUM, QK_SCALE and RESIDUAL_GATE: the three routes added to retire the untested list.

The first test in this file is the one that earns its place. Every result this project has rests
on the attention and block paths these routes thread through, and the way the ProGen2
position-angle bug surfaced this week was an arm that should have changed nothing changing
something -- bfloat16 had been corrupting position angles by up to 1.64 radians, and only a
bit-identity check caught it. So: an arm without a route must take exactly the path it took
before the route existed, and a zero-valued coordinate must be indistinguishable from absence.
"""
import math

import pytest
import torch

from imprinter.model import Imprint
from imprinter.nanogpt import Block, BlockConfig, CausalSelfAttention
from imprinter.spec import (Coordinate, ExtractorRef, Geometry, InferenceMode, InferenceRule,
                            Kind, Provenance, QkScaleAllocation, ResidualGateAllocation, Site,
                            Spec, ValueSumAllocation)
from tests.refs import M1

GEOM = Geometry(n_layer=2, n_head=4, n_embd=32)
CFG = BlockConfig(block_size=16, n_embd=32, n_head=4, bias=False, dropout=0.0)
HD = GEOM.n_embd // GEOM.n_head


def _spec(coords):
    base = Spec.from_json(open(f"{M1}/depth.json").read())
    return Spec(base.corpus, GEOM, base.schedule, coords)


def coord(site, alloc, name="beat", width=1, kind=Kind.METRIC):
    return Coordinate(name, ExtractorRef("field", params={"name": name}), kind, site, alloc,
                      Provenance.DERIVED, InferenceRule(InferenceMode.FROM_SOURCE), width=width,
                      range=15)


VS = lambda **kw: coord(Site.VALUE_SUM, ValueSumAllocation(rows=16, **kw))          # noqa: E731
QS = lambda **kw: coord(Site.QK_SCALE, QkScaleAllocation(rows=16, **kw))            # noqa: E731
RG = lambda **kw: coord(Site.RESIDUAL_GATE, ResidualGateAllocation(rows=16, **kw))  # noqa: E731


# -- the contract -----------------------------------------------------------------------------

def test_absent_routes_are_bit_identical():
    """The non-negotiable one. Not passing a route, and passing it as None, and passing its
    identity value, must all be the same bits -- not merely close."""
    torch.manual_seed(0)
    attn = CausalSelfAttention(CFG).eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        base = attn(x)
        assert torch.equal(base, attn(x, vs=None, qks=None))
        # identity values: zero added to the values, factor exactly one on q and k
        assert torch.equal(base, attn(x, vs=torch.zeros(2, 1, 6, HD)))
        ones = torch.ones(2, 1, 6, 1)
        assert torch.equal(base, attn(x, qks=(ones, ones)))
        assert torch.equal(base, attn(x, qks=(ones, None)))
        assert torch.equal(base, attn(x, qks=(None, ones)))

    torch.manual_seed(0)
    blk = Block(CFG).eval()
    with torch.no_grad():
        b0 = blk(x)
        assert torch.equal(b0, blk(x, gate=None))
        assert torch.equal(b0, blk(x, gate=torch.ones(2, 6, 1)))


def test_each_route_actually_reaches_the_model():
    """The mirror of the test above: a non-identity value must change the output. A route that
    is plumbed but never applied would pass every identity test and measure nothing."""
    torch.manual_seed(0)
    attn, x = CausalSelfAttention(CFG).eval(), torch.randn(2, 6, 32)
    with torch.no_grad():
        base = attn(x)
        assert not torch.allclose(base, attn(x, vs=torch.full((2, 1, 6, HD), 0.3)))
        f = torch.full((2, 1, 6, 1), 1.7)
        assert not torch.allclose(base, attn(x, qks=(f, None)))
        assert not torch.allclose(base, attn(x, qks=(None, f)))
    torch.manual_seed(0)
    blk = Block(CFG).eval()
    with torch.no_grad():
        assert not torch.allclose(blk(x), blk(x, gate=torch.full((2, 6, 1), 0.4)))


def test_zero_initialised_tables_are_the_identity():
    """Additive routes start at zero, multiplicative ones at exactly one, so an arm begins as
    its own baseline and any later difference is something the optimiser chose."""
    pos = {"beat": torch.arange(6).repeat(2, 1) % 16}
    vs = Imprint(_spec((VS(),))).v_sum(pos, 6)
    assert vs is not None and not vs.abs().any()
    fq, fk = Imprint(_spec((QS(to_q=True, to_k=True),))).qk_scale(pos, 6)
    assert torch.equal(fq, torch.ones_like(fq)) and torch.equal(fk, torch.ones_like(fk))
    g = Imprint(_spec((RG(),))).residual_gate(pos, 6)
    assert torch.equal(g, torch.ones_like(g))


def test_shapes_and_sides():
    pos = {"beat": torch.arange(6).repeat(2, 1) % 16}
    assert Imprint(_spec((VS(),))).v_sum(pos, 6).shape == (2, 1, 6, HD)
    assert Imprint(_spec((VS(shared_across_heads=False),))).v_sum(pos, 6).shape \
        == (2, GEOM.n_head, 6, HD)
    fq, fk = Imprint(_spec((QS(to_q=True, to_k=False),))).qk_scale(pos, 6)
    assert fq.shape == (2, 1, 6, 1) and fk is None       # query only, as the default
    fq, fk = Imprint(_spec((QS(to_q=False, to_k=True),))).qk_scale(pos, 6)
    assert fq is None and fk is not None
    assert Imprint(_spec((RG(),))).residual_gate(pos, 6).shape == (2, 6, 1)
    with pytest.raises(ValueError, match="multiplies nothing"):
        Imprint(_spec((QS(to_q=False, to_k=False),)))


def test_absence_follows_the_dtype_not_the_sign():
    """The pack pads integer coordinates with -1 and float ones with NaN. Treating `v < 0` as
    absent for a float silently discards legitimately negative values, so a signed metric loses
    half its range and looks like it simply did not help. That trap cost a day on POS_SHIFT."""
    imp = Imprint(_spec((VS(),)))
    with torch.no_grad():
        imp.vsum.tables["beat"].normal_(0, 0.1)
    out = imp.v_sum({"beat": torch.tensor([[0, -1, 5, -1]])}, 4)
    assert not out[0, :, 1].abs().any() and not out[0, :, 3].abs().any()   # -1 is ABSENT
    assert out[0, :, 0].abs().sum() > 0

    # a float coordinate: only NaN is absent, and a negative value is a real lookup
    fc = coord(Site.VALUE_SUM, ValueSumAllocation(bins=8, lo=-4.0, hi=4.0))
    fi = Imprint(_spec((fc,)))
    with torch.no_grad():
        fi.vsum.tables["beat"].normal_(0, 0.1)
    fo = fi.v_sum({"beat": torch.tensor([[-2.5, 1.5, float("nan")]])}, 3)
    assert fo[0, :, 0].abs().sum() > 0, "a negative float is a real value, not an absence"
    assert not fo[0, :, 2].abs().any(), "NaN is the absence"
    assert torch.isfinite(fo).all()


@pytest.mark.parametrize("make,attr", [(VS, "vsum"), (QS, "qkscale"), (RG, "resgate")])
def test_gradient_reaches_every_new_table(make, attr):
    from imprinter.model import build
    spec = _spec((make(),))
    m = build(spec)
    tab = getattr(m.imprint, attr).tables["beat"]
    with torch.no_grad():
        tab.normal_(0, 0.05)            # a zero table has zero gradient by construction
    idx = torch.randint(0, 8, (2, 6))
    _, loss = m(idx, idx, {"beat": torch.arange(6).repeat(2, 1) % 16})
    loss.backward()
    assert tab.grad is not None and tab.grad.abs().sum() > 0
    assert math.isfinite(float(loss.detach()))


def test_the_report_counts_each_route_and_none_costs_the_fast_kernel():
    for make, field in ((VS, "value_sum_params"), (QS, "qk_scale_params"),
                        (RG, "residual_gate_params")):
        r = Imprint(_spec((make(),))).report()
        assert getattr(r, field) > 0, field
        assert r.slow_kernel is False, "none of these three loses the fast kernel"
        assert r.logit_bias_params == 0 and r.embed_params == 0


# -- the algebra these routes were built on ---------------------------------------------------

def test_query_scaling_is_a_temperature_not_a_preference():
    """Scaling a query multiplies that token's whole logit row, so it changes the ENTROPY of its
    attention and provably not the ORDER. This is what distinguishes QK_SCALE from every
    additive route, and what makes query-only a different claim from both-sides."""
    torch.manual_seed(0)
    T, D = 6, 8
    q, k = torch.randn(1, 1, T, D), torch.randn(1, 1, T, D)
    causal = torch.ones(T, T).tril().bool()

    def probs(logits):
        return torch.softmax(logits.masked_fill(~causal, -torch.inf), -1)

    base = (q @ k.transpose(-2, -1)) / math.sqrt(D)
    s = torch.tensor([0.0, 0.5, 1.0, 2.0, -0.5, -0.9]).view(1, 1, T, 1)
    hot = (((1 + s) * q) @ k.transpose(-2, -1)) / math.sqrt(D)
    p0, p1 = probs(base), probs(hot)
    for i in range(T):
        assert torch.equal(p0[0, 0, i].argsort(), p1[0, 0, i].argsort()), f"row {i} reordered"
    ent = lambda p: -(p * torch.log(p + 1e-12)).sum(-1)      # noqa: E731
    assert not torch.allclose(ent(p0), ent(p1)), "entropy must change, or it does nothing"


def test_both_sides_give_an_exact_rank_one_multiplicative_gate():
    """`(1+s_i)(1+s_j)` on the logits, which is why to_k exists: query-only is the degenerate
    row-constant case. It is still rank 1, so it cannot mask a single pair -- that needs a whole
    row or column zeroed, and the general case is out of this route's reach."""
    torch.manual_seed(0)
    T, D = 5, 8
    q, k = torch.randn(1, 1, T, D), torch.randn(1, 1, T, D)
    u, w = torch.rand(1, 1, T, 1) + 0.5, torch.rand(1, 1, T, 1) + 0.5
    want = (u * w.transpose(-2, -1)) * (q @ k.transpose(-2, -1))
    got = (u * q) @ (w * k).transpose(-2, -1)
    assert (want - got).abs().max() < 1e-5


def test_a_content_independent_bias_cannot_express_a_temperature():
    """Why QK_SCALE is not subsumed by LOGIT_BIAS: matching it additively needs `s_i * q_i.k_j`,
    which depends on the content, so no fixed bias table serves two different contents."""
    torch.manual_seed(0)
    T, D = 5, 8
    k = torch.randn(1, 1, T, D)
    s = torch.full((1, 1, T, 1), 0.5)
    need = []
    for _ in range(2):
        q = torch.randn(1, 1, T, D)
        need.append(((1 + s) * q) @ k.transpose(-2, -1) - q @ k.transpose(-2, -1))
    assert (need[0] - need[1]).abs().max() > 0.5, "if these agreed, a bias table would suffice"


# -- what the routes still cannot express -----------------------------------------------------

def test_no_hook_receives_the_hidden_state():
    """**A hypernetwork is NOT expressible, and the reason is structural rather than incidental.**

    Every injection hook has the signature ``(pos, t)`` -- the coordinate and the length, never
    the activations. So a component can compute any function OF THE COORDINATE, and the model
    then combines that with the hidden state; a component can never compute a function of the
    hidden state itself. "The coordinate generates per-token weights applied to the
    representation" therefore has no route, and adding one would mean a hook that takes ``x``.

    What IS expressible, through any route, is an arbitrary learned ENCODER of the coordinate --
    and that is already proven in production, not merely possible: the confirmed protein result
    (-0.071 nats, fine-tuned, test split) was carried by an MLP component on the embed hook.
    ``tests/outside_injections.py::HyperEmbed`` is the minimal version.
    """
    import inspect

    from imprinter.sites import (embed, logit_bias, pos_shift, qk_scale, qk_sum, residual_gate,
                                 rotary, value_sum)
    hooks = [(embed.EmbedImprint, "embed"), (rotary.RotaryImprint, "rotate"),
             (logit_bias.LogitBiasImprint, "attn_bias"), (qk_sum.QkSumImprint, "qk_sum"),
             (pos_shift.PosShiftImprint, "pos_shift"), (value_sum.ValueSumImprint, "v_sum"),
             (qk_scale.QkScaleImprint, "qk_scale"),
             (residual_gate.ResidualGateImprint, "residual_gate")]
    for cls, hook in hooks:
        params = set(inspect.signature(getattr(cls, hook)).parameters) - {"self"}
        assert params <= {"pos", "t", "device"}, f"{hook} takes {params}"
        assert "x" not in params and "hidden" not in params, f"{hook} sees the hidden state"


HYPER = '''
import torch
import torch.nn as nn
from imprinter import api


@api.injection(api=1, version=1, hook="embed", kinds=list(api.Kind))
class HyperEmbed(nn.Module):
    """A coordinate pushed through an arbitrary network to make its per-token vector."""

    def __init__(self, g, coords):
        super().__init__()
        self.names = [c.name for c in coords]
        self.net = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, g.n_embd))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def embed(self, pos, t):
        v = pos[self.names[0]][:, :t].clamp(min=0).float()[..., None]
        return self.net(v)
'''


def test_an_arbitrary_encoder_of_the_coordinate_builds_and_trains(tmp_path, monkeypatch):
    """The expressible form of the idea: any network on the coordinate, through the embed hook,
    with no harness change at all. Zero-initialised output so it starts as its own baseline.

    This is not merely possible -- it is how the confirmed protein result was carried: an MLP
    component on this same hook, worth -0.071 nats fine-tuned on the test split.
    """
    from imprinter import resolve
    from imprinter.model import build
    from imprinter.spec import ComponentAllocation

    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "h.py").write_text(HYPER)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    ref = resolve.canonical("file:components/h.py:HyperEmbed", str(tmp_path))

    c = Coordinate("beat", ExtractorRef("field", params={"name": "beat"}), Kind.METRIC,
                   Site.EMBED, ComponentAllocation(), Provenance.DERIVED,
                   InferenceRule(InferenceMode.FROM_SOURCE), width=1, range=15, inject=ref)
    base = Spec.from_json(open(f"{M1}/depth.json").read())
    spec = Spec(base.corpus, GEOM, base.schedule, (c,))
    m = build(spec)
    pos = {"beat": torch.arange(6).repeat(2, 1) % 16}
    idx = torch.randint(0, 8, (2, 6))
    with torch.no_grad():                       # zero output layer => identity at step 0
        assert not m.imprint.embed_sum(pos, 6).abs().any()
        for p in m.imprint.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)
    _, loss = m(idx, idx, pos)
    loss.backward()
    grads = [p.grad for p in m.imprint.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads), "no gradient reached the encoder"
    assert math.isfinite(float(loss.detach()))
