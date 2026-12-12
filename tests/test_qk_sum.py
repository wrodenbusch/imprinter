"""QK_SUM: the fourth route, a learned vector added to the query and/or key.

The first test is the one that matters. Every result this project has rests on the attention
path, and this change edits it; the contract is that an arm with no QK_SUM coordinate is
**bit-identical** to the same arm before the route existed. That is asserted against a zero
`qk` rather than assumed.

The rest check the algebra the route exists for: writing the key side only gives the
content-dependent term a scalar logit bias cannot express, writing both sides gives all four
terms, and a zero-initialised table leaves step 0 exactly where the baseline is.
"""
import dataclasses
import math

import pytest
import torch

from imprinter.model import Imprint
from imprinter.nanogpt import BlockConfig, CausalSelfAttention
from imprinter.spec import (Coordinate, ExtractorRef, Geometry, InferenceMode, InferenceRule,
                            Kind, Provenance, QkSumAllocation, Schedule, Site, Spec)
from tests.refs import M1

GEOM = Geometry(n_layer=2, n_head=4, n_embd=32)
CFG = BlockConfig(block_size=16, n_embd=32, n_head=4, bias=False, dropout=0.0)


def coord(name="beat", *, to_q=True, to_k=True, rows=8, heads_shared=True, width=1):
    return Coordinate(name, ExtractorRef("field", params={"name": name}), Kind.METRIC,
                      Site.QK_SUM,
                      QkSumAllocation(rows=rows, to_q=to_q, to_k=to_k,
                                      shared_across_heads=heads_shared),
                      Provenance.DERIVED, InferenceRule(InferenceMode.FROM_PREFIX), width=width)


def test_absent_route_is_bit_identical():
    """The contract. ``qk=None`` must take exactly the path it took before the route existed,
    and passing a zero term must be indistinguishable from passing none -- otherwise the change
    has perturbed every arm already measured."""
    torch.manual_seed(0)
    attn = CausalSelfAttention(CFG).eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        base = attn(x)
        same = attn(x, qk=None)
        zero = attn(x, qk=(torch.zeros(2, 1, 6, 8), torch.zeros(2, 1, 6, 8)))
    assert torch.equal(base, same)
    assert torch.allclose(base, zero, atol=0, rtol=0), (base - zero).abs().max()


def test_the_four_terms_are_what_the_algebra_says():
    """(q + a_i).(k + a_j) = q.k + q.a_j + a_i.k + a_i.a_j, and which terms exist is decided by
    to_q/to_k. Checked on the logits directly, by hand, with no model in the way."""
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    aq, ak = torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    content = q @ k.transpose(-2, -1)

    both = (q + aq) @ (k + ak).transpose(-2, -1)
    expect = (content + q @ ak.transpose(-2, -1) + aq @ k.transpose(-2, -1)
              + aq @ ak.transpose(-2, -1))
    assert torch.allclose(both, expect, atol=1e-5)

    # key side only: content plus q.a_j, the CONTENT-DEPENDENT term. A scalar added after q.k
    # cannot produce it, which is the whole reason this route exists.
    key_only = q @ (k + ak).transpose(-2, -1)
    assert torch.allclose(key_only, content + q @ ak.transpose(-2, -1), atol=1e-5)
    # and it genuinely depends on the content of q: change q, the positional term changes too
    q2 = torch.randn(1, 2, 5, 8)
    assert not torch.allclose(q @ ak.transpose(-2, -1), q2 @ ak.transpose(-2, -1), atol=1e-3)


def test_hook_writes_only_the_requested_side():
    g = GEOM
    pos = {"beat": torch.arange(6).repeat(2, 1) % 8}
    for to_q, to_k in ((True, True), (True, False), (False, True)):
        imp = Imprint(Spec(_corpus(), g, _sched(), (coord(to_q=to_q, to_k=to_k),)))
        with torch.no_grad():                       # zero init: both sides are zero but present
            imp.qk.tables["beat"].normal_(0, 0.1)
            aq, ak = imp.qk_sum(pos, 6)
        assert (aq is not None) == to_q
        assert (ak is not None) == to_k
        side = aq if aq is not None else ak
        assert side.shape == (2, 1, 6, g.n_embd // g.n_head)

    with pytest.raises(ValueError, match="enters nothing"):
        Imprint(Spec(_corpus(), g, _sched(), (coord(to_q=False, to_k=False),)))


def test_per_head_tables_and_absent_values():
    g = GEOM
    imp = Imprint(Spec(_corpus(), g, _sched(), (coord(heads_shared=False),)))
    assert imp.qk.tables["beat"].shape == (1, 8, g.n_head, g.n_embd // g.n_head)
    with torch.no_grad():
        imp.qk.tables["beat"].normal_(0, 0.1)
        # -1 is absent (the integer convention): it must contribute zero, not row 0
        aq, _ = imp.qk_sum({"beat": torch.tensor([[0, -1, 2, -1]])}, 4)
    assert torch.equal(aq[0, :, 1], torch.zeros(g.n_head, g.n_embd // g.n_head))
    assert torch.equal(aq[0, :, 3], torch.zeros(g.n_head, g.n_embd // g.n_head))
    assert aq[0, :, 0].abs().sum() > 0


def test_zero_init_means_step_zero_equals_the_baseline():
    """The property that makes a contrast a contrast: at initialisation the arm and its baseline
    are the same model, so a difference later is the coordinate and not the init."""
    g = GEOM
    spec = Spec(_corpus(), g, _sched(), (coord(),))
    imp = Imprint(spec)
    assert torch.equal(imp.qk.tables["beat"], torch.zeros_like(imp.qk.tables["beat"]))
    aq, ak = imp.qk_sum({"beat": torch.arange(6)[None] % 8}, 6)
    assert not aq.abs().any() and not ak.abs().any()


def test_the_route_keeps_the_fast_kernel():
    """The practical argument for this route over LOGIT_BIAS: the coordinate folds into q and k,
    so attention is still called with is_causal and no float mask. The bias route cannot, and
    pays 703 ms a step against 61. ``slow_kernel`` must stay false."""
    spec = Spec(_corpus(), GEOM, _sched(), (coord(),))
    r = Imprint(spec).report()
    assert r.slow_kernel is False
    assert r.qk_sum_params == 8 * 1 * (GEOM.n_embd // GEOM.n_head)
    assert r.logit_bias_params == 0 and r.embed_params == 0


def test_a_model_trains_a_step_through_the_new_route():
    """End to end: the table receives gradient, which the hook plumbing could silently fail to
    deliver if the term were added to a detached copy."""
    from imprinter.model import build
    spec = Spec(_corpus(), GEOM, _sched(), (coord(),))
    m = build(spec)
    idx = torch.randint(0, 8, (2, 6))
    pos = {"beat": torch.arange(6).repeat(2, 1) % 8}
    with torch.no_grad():                        # a zero table has zero gradient; perturb first
        m.imprint.qk.tables["beat"].normal_(0, 0.1)
    _, loss = m(idx, idx, pos)
    loss.backward()
    gr = m.imprint.qk.tables["beat"].grad
    assert gr is not None and gr.abs().sum() > 0, "no gradient reached the QK_SUM table"
    assert math.isfinite(float(loss.detach()))


# -- fixtures as plain functions: the corpus and schedule are scaffolding, not the subject -----
def _corpus():
    from imprinter.spec import Spec as _S
    return _S.from_json(open(f"{M1}/depth.json").read()).corpus


def _sched() -> Schedule:
    from imprinter.spec import Spec as _S
    return _S.from_json(open(f"{M1}/depth.json").read()).schedule


def test_a_float_field_with_nan_does_not_index_out_of_bounds():
    """NaN is how a float field says ABSENT. ``present`` masks it, but the index is computed
    before the mask, and ``long(NaN)`` is INT64_MIN -- which indexed the table out of bounds.
    Found by the first real run of this route; the same bug was latent in ``sites/embed.py``,
    where a chorale agent had worked around it by binning without saying why.
    """
    from imprinter.sites.embed import EmbedImprint
    from imprinter.spec import EmbedAllocation
    g = GEOM
    v = torch.tensor([[0.0, float("nan"), 15.0, float("nan")]])
    c = coord(rows=16)
    imp = Imprint(Spec(_corpus(), g, _sched(), (c,)))
    with torch.no_grad():
        imp.qk.tables["beat"].normal_(0, 0.1)
        aq, ak = imp.qk_sum({"beat": v}, 4)
    hs = g.n_embd // g.n_head
    assert torch.equal(aq[0, :, 1], torch.zeros(1, hs))      # absent contributes nothing
    assert torch.equal(aq[0, :, 3], torch.zeros(1, hs))
    assert aq[0, :, 0].abs().sum() > 0 and aq[0, :, 2].abs().sum() > 0
    assert torch.isfinite(aq).all() and torch.isfinite(ak).all()

    # the same, through the embed route, which had the bug first
    e = EmbedImprint(g, [dataclasses.replace(c, site=Site.EMBED,
                                             allocation=EmbedAllocation(rows=16, init="normal"))])
    out = e.embed({"beat": v}, 4)
    assert torch.equal(out[0, 1], torch.zeros(g.n_embd))
    assert torch.isfinite(out).all()
