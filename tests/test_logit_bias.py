"""LOGIT_BIAS: zero tables leave the output unchanged; the bias stays causal; the three forms
bucket as documented and send pairs with an absent value to their own bucket."""
import dataclasses

import pytest
import torch

from imprinter.model import ImprintedGPT
from imprinter.pack import ImprintedPack
from imprinter.sites.logit_bias import LogitBiasImprint
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            LogitBiasAllocation, Provenance, Site)
from imprinter.verbs.build import build
from tests.refs import GEOM, depth_coord, make_fields, make_synthetic, seq_coord, synth_spec


def depth_bias(form="rel"):
    return dataclasses.replace(depth_coord(), site=Site.LOGIT_BIAS,
                               allocation=LogitBiasAllocation(form=form, buckets=4))


def test_zero_bias_is_the_baseline(tmp_path, cache_dir):
    corpus = make_synthetic(tmp_path)
    base, bia = synth_spec(corpus, seq_coord()), synth_spec(corpus, seq_coord(), depth_bias())
    build(base)
    build(bia)
    torch.manual_seed(0)
    m0 = ImprintedGPT(base)
    torch.manual_seed(0)
    m1 = ImprintedGPT(bia)
    x, y, pos, _, _ = ImprintedPack.for_spec(bia).get_batch_records([0, 1], torch.device("cpu"))
    l0, _ = m0(x, y, pos={"seq": pos["seq"]})
    l1, loss = m1(x, y, pos=pos)
    assert torch.allclose(l0, l1, atol=1e-5)
    loss.backward()
    assert m1.imprint.logit_bias.tables["depth"].grad.abs().sum() > 0
    assert m1.imprint.report().slow_kernel


def _xyz_bias(**kw):
    return Coordinate("xyz", ExtractorRef("field", params={"name": "coords"}), Kind.METRIC,
                      Site.LOGIT_BIAS, LogitBiasAllocation(form="dist", **kw),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=3)


@pytest.mark.parametrize("form", ["rel", "dist"])
def test_bias_is_causal(form, tmp_path, cache_dir):
    """Changing tokens and coordinates at positions >= 4 leaves outputs < 4 identical."""
    if form == "rel":
        spec, name = synth_spec(make_synthetic(tmp_path), seq_coord(), depth_bias()), "depth"
    else:
        spec = synth_spec(make_fields(tmp_path), seq_coord(),
                          _xyz_bias(buckets=8, bucket_width=2.0, key_offset=1))
        name = "xyz"
    assert not [f for f in build(spec) if f.level == "error"]
    torch.manual_seed(0)
    m = ImprintedGPT(spec)
    with torch.no_grad():
        m.imprint.logit_bias.tables[name].normal_()
    x, y, pos, _, _ = ImprintedPack.for_spec(spec).get_batch_records([0], torch.device("cpu"))
    l1, _ = m(x, y, pos=pos)
    x2, pos2 = x.clone(), {k: v.clone() for k, v in pos.items()}
    x2[0, 4:] = (x2[0, 4:] + 1) % spec.corpus.vocab_size
    pos2[name][0, 4:] = 0 if form == "rel" else 37.0
    l2, _ = m(x2, y, pos=pos2)
    assert not torch.allclose(l1[0, 4:], l2[0, 4:], atol=1e-6)    # the change did reach the model
    assert torch.allclose(l1[0, :4], l2[0, :4], atol=1e-6)


def test_distance_buckets_and_unknown():
    c = Coordinate("xyz", ExtractorRef("field", params={"name": "coords"}), Kind.METRIC,
                   Site.LOGIT_BIAS, LogitBiasAllocation(form="dist", buckets=4, bucket_width=2.0),
                   Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=3)
    lb = LogitBiasImprint(GEOM, [c])
    v = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [100.0, 0.0, 0.0], [float("nan")] * 3]])
    idx = lb._index(c, v)
    assert idx[0, 0, 0] == 0 and idx[0, 1, 0] == 1 and idx[0, 2, 0] == 3   # 3 A -> bucket 1; far clamps
    assert (idx[0, 3, :] == 4).all() and (idx[0, :, 3] == 4).all()        # absent: the unknown bucket
    with torch.no_grad():
        lb.tables["xyz"][:, 1] = 5.0
    b = lb.attn_bias({"xyz": v}, 4)
    assert b.shape == (1, GEOM.n_head, 4, 4) and b[0, 0, 1, 0] == 5.0 and b[0, 0, 0, 0] == 0.0


def test_key_offset_compares_with_the_residue_already_read():
    c = Coordinate("xyz", ExtractorRef("field", params={"name": "coords"}), Kind.METRIC,
                   Site.LOGIT_BIAS, LogitBiasAllocation(form="dist", buckets=8, bucket_width=1.0,
                                                        key_offset=1),
                   Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=3)
    lb = LogitBiasImprint(GEOM, [c])
    v = torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    idx = lb._index(c, v)
    assert (idx[0, :, 0] == 8).all()                    # key 0 has no earlier value: unknown
    assert idx[0, 2, 1] == 2 and idx[0, 2, 2] == 3 and idx[0, 1, 1] == 5


def test_relative_and_absolute_forms():
    def mk(form):
        return Coordinate("d", ExtractorRef("depth"), Kind.METRIC, Site.LOGIT_BIAS,
                          LogitBiasAllocation(form=form, buckets=2), Provenance.DERIVED,
                          InferenceRule(InferenceMode.FROM_SOURCE))
    v = torch.tensor([[0, 1, 5, -1]])
    rel = LogitBiasImprint(GEOM, [mk("rel")])._index(mk("rel"), v)
    assert rel[0, 1, 0] == 3 and rel[0, 0, 1] == 1 and rel[0, 2, 0] == 4 and (rel[0, 3] == 5).all()
    ab = LogitBiasImprint(GEOM, [mk("abs")])._index(mk("abs"), v)
    assert ab[0, 0, 1] == 1 and ab[0, 0, 2] == 1 and (ab[0, :, 3] == 2).all() and ab[0, 3, 0] == 0


def test_manual_attention_path_matches_the_masked_sdpa_path():
    """Both branches of the IMPRINTER edit add the bias and keep the causal mask."""
    from imprinter.nanogpt import BlockConfig, CausalSelfAttention
    torch.manual_seed(0)
    att = CausalSelfAttention(BlockConfig(8, 32, 2, False, 0.0)).eval()
    x, bias = torch.randn(2, 8, 32), torch.randn(2, 2, 8, 8)
    y_flash = att(x, None, bias)
    att.flash = False
    att.register_buffer("bias", torch.tril(torch.ones(8, 8)).view(1, 1, 8, 8))
    assert torch.allclose(y_flash, att(x, None, bias), atol=1e-5)
    x2 = x.clone()
    x2[:, 5:] += 1.0                                   # the future changes; the past does not
    assert torch.allclose(att(x, None, bias)[:, :5], att(x2, None, bias)[:, :5], atol=1e-6)


def test_no_bias_takes_the_unchanged_sdpa_call():
    from imprinter.nanogpt import BlockConfig, CausalSelfAttention
    torch.manual_seed(0)
    att = CausalSelfAttention(BlockConfig(8, 32, 2, False, 0.0)).eval()
    x = torch.randn(2, 8, 32)
    q, k, v = att.c_attn(x).split(32, dim=2)
    q, k, v = (t.view(2, 8, 2, 16).transpose(1, 2) for t in (q, k, v))
    y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    want = att.c_proj(y.transpose(1, 2).contiguous().view(2, 8, 32))
    assert torch.equal(att(x), want) and torch.equal(att(x, None, None), want)


def test_non_finite_is_absent_and_the_bias_is_finite():
    c = Coordinate("xyz", ExtractorRef("field", params={"name": "coords"}), Kind.METRIC,
                   Site.LOGIT_BIAS, LogitBiasAllocation(form="dist", buckets=4),
                   Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=3)
    lb = LogitBiasImprint(GEOM, [c])
    with torch.no_grad():
        lb.tables["xyz"].normal_()
    v = torch.tensor([[[0.0, 0.0, 0.0], [float("inf"), 0.0, 0.0], [1.0, float("nan"), 0.0],
                       [1.5, 0.0, 0.0]]])
    idx = lb._index(c, v)
    assert (idx[0, 1] == 4).all() and (idx[0, :, 2] == 4).all() and idx[0, 3, 0] == 1
    assert torch.isfinite(lb.attn_bias({"xyz": v}, 4)).all()
    s = Coordinate("f", ExtractorRef("field", params={"name": "f"}), Kind.METRIC, Site.LOGIT_BIAS,
                   LogitBiasAllocation(form="rel", buckets=3), Provenance.DECLARED,
                   InferenceRule(InferenceMode.FROM_SOURCE))
    f = torch.tensor([[0.0, float("-inf"), 2.0, float("nan")]])
    ri = LogitBiasImprint(GEOM, [s])._index(s, f)
    assert (ri[0, 1] == 7).all() and (ri[0, :, 3] == 7).all() and ri[0, 2, 0] == 5


def _scalar_bias(form, **kw):
    return Coordinate("f", ExtractorRef("field", params={"name": "f"}), Kind.METRIC,
                      Site.LOGIT_BIAS, LogitBiasAllocation(form=form, **kw), Provenance.DECLARED,
                      InferenceRule(InferenceMode.FROM_SOURCE))


def test_relative_buckets_are_even_at_width_two():
    """Halves round away from zero, so every bucket but the centre spans one full width."""
    c = _scalar_bias("rel", buckets=4, bucket_width=2.0)
    q = torch.tensor([[0.0, 0.9, 1.0, 2.9, 3.0, 5.0, -1.0, -3.0, -5.0]])
    idx = LogitBiasImprint(GEOM, [c])._index(c, q)[0, :, 0] - 4      # query minus key 0
    assert idx.tolist() == [0, 0, 1, 1, 2, 3, -1, -2, -3]


def test_absolute_sized_from_range_gives_the_top_value_its_own_bucket():
    c = dataclasses.replace(_scalar_bias("abs"), range=3)
    lb = LogitBiasImprint(GEOM, [c])
    assert lb.tables["f"].shape == (GEOM.n_head, 3 + 1 + 1)              # values 0..3 + unknown
    idx = lb._index(c, torch.tensor([[0, 1, 2, 3, 9, -1]]))[0, 0]
    assert idx.tolist() == [0, 1, 2, 3, 3, 4]
