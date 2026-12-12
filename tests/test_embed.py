"""EMBED: a zero table adds exactly nothing at step 0 and leaves the block stack untouched;
absent adds zero; binned floats use one quantisation shared with the lookup baseline."""
import dataclasses

import numpy as np
import torch

from imprinter.model import ImprintedGPT
from imprinter.pack import ImprintedPack
from imprinter.sites.binning import cells_np, cells_torch
from imprinter.sites.embed import EmbedImprint
from imprinter.spec import (Coordinate, EmbedAllocation, ExtractorRef, InferenceMode,
                            InferenceRule, Kind, Provenance, Site, Spec)
from imprinter.verbs.build import build
from tests.refs import GEOM, SCHED, depth_coord, make_fields, make_synthetic, seq_coord, synth_spec


def depth_embed(**kw):
    return dataclasses.replace(depth_coord(), site=Site.EMBED, allocation=EmbedAllocation(**kw))


def test_zero_init_embed_changes_nothing_at_step_0(tmp_path, cache_dir):
    corpus = make_synthetic(tmp_path)
    base, emb = synth_spec(corpus, seq_coord()), synth_spec(corpus, seq_coord(), depth_embed())
    build(base)
    build(emb)
    torch.manual_seed(0)
    m0 = ImprintedGPT(base)
    torch.manual_seed(0)
    m1 = ImprintedGPT(emb)
    s0, s1 = m0.state_dict(), m1.state_dict()
    assert all(torch.equal(s0[k], s1[k]) for k in s0)            # the block stack is untouched
    assert not s1["imprint.embed.tables.depth"].any()
    x, y, pos, _, _ = ImprintedPack.for_spec(emb).get_batch_records([0, 1], torch.device("cpu"))
    l0, _ = m0(x, y, pos={"seq": pos["seq"]})
    l1, loss = m1(x, y, pos=pos)
    assert torch.equal(l0, l1)
    loss.backward()
    assert m1.imprint.embed.tables["depth"].grad.abs().sum() > 0


def test_absent_adds_zero_joint_and_factored():
    c = Coordinate("xyz", ExtractorRef("field", params={"name": "coords"}), Kind.METRIC, Site.EMBED,
                   EmbedAllocation(bins=4, lo=-10.0, hi=10.0, init="normal"), Provenance.DECLARED,
                   InferenceRule(InferenceMode.FROM_SOURCE), width=3)
    e = EmbedImprint(GEOM, [c])
    v = torch.tensor([[[1.0, 2.0, 3.0], [float("nan"), 0.0, 0.0]]])
    out = e.embed({"xyz": v}, 2)
    assert out.shape == (1, 2, GEOM.n_embd) and e.tables["xyz"].shape == (64, GEOM.n_embd)
    assert not out[0, 1].any() and out[0, 0].abs().sum() > 0
    f = EmbedImprint(GEOM, [dataclasses.replace(c, allocation=EmbedAllocation(
        bins=4, lo=-10.0, hi=10.0, factored=True, init="normal"))])
    assert f.tables["xyz"].shape == (3, 4, GEOM.n_embd)
    assert f.embed({"xyz": v}, 2)[0, 1].abs().sum() > 0          # two present components still add


def test_binning_is_one_quantisation():
    rng = np.random.default_rng(0)
    vals = rng.uniform(-12, 12, (500, 3)).astype(np.float32)
    vals[::7, 1] = np.nan
    i_np, p_np = cells_np(vals, bins=4, lo=-10.0, hi=10.0)
    i_t, p_t = cells_torch(torch.from_numpy(vals)[None], bins=4, lo=-10.0, hi=10.0)
    assert np.array_equal(p_np, p_t[0].numpy()) and np.array_equal(i_np[p_np], i_t[0].numpy()[p_np])
    assert i_np.max() < 64 and i_np.min() >= 0


def test_float_embed_needs_bins(tmp_path, cache_dir):
    c = Coordinate("bur", ExtractorRef("field", params={"name": "burial"}), Kind.METRIC, Site.EMBED,
                   EmbedAllocation(rows=30), Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE))
    spec = Spec(make_fields(tmp_path), GEOM, SCHED, (seq_coord(), c), name="x")
    assert "EMBED_NEEDS_BINS" in {f.code for f in build(spec) if f.level == "error"}


def test_infinite_is_absent_like_nan():
    v = np.array([[1.0, np.inf], [-np.inf, 0.0], [1.0, 2.0]], np.float32)
    _, p_np = cells_np(v, bins=4, lo=-10.0, hi=10.0)
    _, p_t = cells_torch(torch.from_numpy(v)[None], bins=4, lo=-10.0, hi=10.0)
    assert p_np.tolist() == [False, False, True] and p_t[0].tolist() == p_np.tolist()


def test_outside_linear_leaves_block_stack_identical(tmp_path, cache_dir, monkeypatch):
    """An outside module's nn.Linear draws from the global RNG; it must not shift the block
    stack's init (morphe linear_routes.py:66-71 hit exactly this)."""
    from imprinter import resolve
    from imprinter.spec import ComponentAllocation
    # the repo's tests package is not an installed distribution; pretend it is
    monkeypatch.setattr(resolve, "distribution_of", lambda m: ("tests", "0"))
    monkeypatch.setattr(resolve, "_in_distribution", lambda mod, dist: True)
    corpus = make_synthetic(tmp_path)
    oc = dataclasses.replace(depth_coord(), site=Site.EMBED, allocation=ComponentAllocation(),
                             inject="tests.outside_injections:LinearEmbed")
    base, arm = synth_spec(corpus, seq_coord()), synth_spec(corpus, seq_coord(), oc)
    build(base)
    assert not [f for f in build(arm) if f.level == "error"]
    torch.manual_seed(0)
    s0 = ImprintedGPT(base).state_dict()
    r0 = torch.get_rng_state()
    torch.manual_seed(0)
    s1 = ImprintedGPT(arm).state_dict()
    assert any(k.startswith("imprint.custom.") for k in s1)
    assert all(torch.equal(s0[k], s1[k]) for k in s0)          # the block stack is untouched
    assert torch.equal(torch.get_rng_state(), r0)               # and so is every later draw


def test_normal_init_differs_per_coordinate_and_is_reproducible():
    def coord(name):
        return Coordinate(name, ExtractorRef("field", params={"name": "coords"}), Kind.METRIC,
                          Site.EMBED, EmbedAllocation(bins=4, lo=-10.0, hi=10.0, init="normal"),
                          Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2)
    e = EmbedImprint(GEOM, [coord("a"), coord("b")])
    assert not torch.equal(e.tables["a"], e.tables["b"])
    assert torch.equal(e.tables["a"], EmbedImprint(GEOM, [coord("a")]).tables["a"])


def test_integer_embed_rows_too_small_is_refused(tmp_path, cache_dir):
    corpus = make_synthetic(tmp_path)          # depth reaches 2
    spec = synth_spec(corpus, seq_coord(), depth_embed(rows=2))
    assert "EMBED_ROWS" in {f.code for f in build(spec) if f.level == "error"}
    assert "EMBED_ROWS" not in {f.code for f in build(synth_spec(corpus, seq_coord(), depth_embed(rows=3)))}
