"""The cache: keyed by structure + extractor, never by site; stats; causality audit."""
import dataclasses
import os

import numpy as np
import pytest

from imprinter import cache
from imprinter.extract import extractor
from imprinter.spec import (ABSENT, Coordinate, EmbedAllocation, ExtractorRef, InferenceMode,
                            InferenceRule, Kind, Lookahead, Provenance, Site)
from tests.refs import depth_coord, make_synthetic, seq_coord


@extractor("test_future_peek", version=1, kind=Kind.METRIC, lookahead=Lookahead.UNBOUNDED,
           provenance=Provenance.DERIVED)
def _future_peek(rec):
    """Every token takes the record's final length: depends on the future by construction."""
    return np.full(rec.n_tokens, rec.n_tokens, dtype=np.int64)


def test_build_stats_and_reuse(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    e = cache.build(c, depth_coord())
    v = cache.open_values(e)
    assert len(v) == int(np.load(f"{c.pack}/tok_off.npy")[-1])
    assert e.stats.max == 2 and e.stats.absent_frac == 0.0 and e.stats.lookahead_frac == 0.0
    assert abs(e.stats.frac_above(1.5) - float((v >= 2).mean())) < 1e-12
    assert cache.lookup(c, depth_coord()).path == e.path


def test_key_ignores_site_and_allocation(tmp_path):
    c = make_synthetic(tmp_path)
    d = depth_coord()
    d_embed = dataclasses.replace(d, site=Site.EMBED, allocation=EmbedAllocation())
    assert cache.key_for(c, d) == cache.key_for(c, d_embed)
    assert cache.key_for(c, d) != cache.key_for(c, seq_coord())


def test_causality_audit_counts_lookahead(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    peek = Coordinate("peek", ExtractorRef("test_future_peek"), Kind.METRIC, Site.EMBED,
                      EmbedAllocation(), Provenance.DERIVED,
                      InferenceRule(InferenceMode.FROM_SOURCE))
    assert cache.build(c, peek, verify_sample=40).stats.lookahead_frac > 0.5



@extractor("test_first_absent", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
           provenance=Provenance.DERIVED)
def _first_absent(rec):
    """ABSENT on each record's first token, 3 elsewhere."""
    v = np.full(rec.n_tokens, 3, dtype=np.int64)
    v[0] = ABSENT
    return v


def _ref_coord(**kw):
    return dataclasses.replace(depth_coord(), extract=ExtractorRef(**kw))


def test_tail_excludes_absent_tokens(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    coord = _ref_coord(name="test_first_absent")
    e = cache.build(c, coord)
    n = e.stats.n_tokens
    n_present = n - int((np.asarray(cache.open_values(e)) == ABSENT).sum())
    assert 0 < e.stats.absent_frac < 1 and e.stats.max == 3
    assert dict(e.stats.tail) == {1: n_present / n, 2: n_present / n, 3: n_present / n}
    assert e.stats.frac_above(3) == n_present / n < 1.0


def test_second_build_reuses_entry(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    e1 = cache.build(c, depth_coord())
    m1 = os.stat(e1.values_path).st_mtime_ns
    e2 = cache.build(c, depth_coord())
    assert e2.path == e1.path and os.stat(e2.values_path).st_mtime_ns == m1


def test_key_changes_with_version_and_params(tmp_path):
    c = make_synthetic(tmp_path)
    base = cache.key_for(c, _ref_coord(name="depth"))
    assert cache.key_for(c, _ref_coord(name="depth", version=2)) != base
    assert cache.key_for(c, _ref_coord(name="depth", params={"a": 1})) != base


def test_cache_root_reads_env_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setenv("IMPRINTER_CACHE", str(tmp_path / "one"))
    assert cache.cache_root() == str(tmp_path / "one")
    monkeypatch.setenv("IMPRINTER_CACHE", str(tmp_path / "two"))
    assert cache.cache_root() == str(tmp_path / "two")


def test_read_stats_round_trip(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    for coord in (depth_coord(), _ref_coord(name="test_first_absent")):
        e = cache.build(c, coord)
        assert cache._read_stats(e.path) == e.stats
        assert isinstance(e.stats.tail[0], tuple)


def test_key_includes_fn_and_format_only_when_set(tmp_path):
    """Two coordinates with the same label but different outside ``fn`` never share an entry;
    a built-in (fn None) keeps its milestone-1 key parts exactly."""
    c = make_synthetic(tmp_path)
    base = depth_coord()
    assert "fn" not in cache._key_parts(c, base) and "format" not in cache._key_parts(c, base)
    f1 = dataclasses.replace(base, extract=dataclasses.replace(base.extract, fn="pkg.a:depth"))
    f2 = dataclasses.replace(base, extract=dataclasses.replace(base.extract, fn="pkg.b:depth"))
    keys = {cache.key_for(c, base), cache.key_for(c, f1), cache.key_for(c, f2)}
    assert len(keys) == 3
    fmt = dataclasses.replace(c, format="imprinter.formats.fields:fields_pack")
    assert cache.key_for(fmt, base) != cache.key_for(c, base)


def test_a_coordinate_whose_extractor_returns_one_column_is_refused(tmp_path, cache_dir):
    """Found in review. ``vals[a:b]`` is (tokens, width) and numpy broadcasts a (tokens, 1)
    right-hand side across every column, so a coordinate declaring width 3 whose extractor
    returned one value per token was cached as three identical columns -- read by every arm and
    seed, and rebuilt identically by ``reproduce``, which called it a match. Nothing downstream
    compares an extractor's output with ``Coordinate.width``."""
    import dataclasses
    import numpy as np
    import pytest
    from imprinter import cache
    from tests.refs import depth_coord, make_synthetic
    corpus = make_synthetic(tmp_path / "data")
    narrow = dataclasses.replace(depth_coord(), width=3)
    with pytest.raises(ValueError) as e:
        cache.build(corpus, narrow)
    assert "expected" in str(e.value) and "width 3" in str(e.value), e.value
    # the honest width still builds, and keeps its one column
    ok = cache.build(corpus, depth_coord())
    assert ok is not None


# -- domains: what a cached row is indexed BY (imprinter.api.DOMAINS) ------------------------
#
# The 22-level tree path is 157 GB stored per token and 4.7 GB per node, because 7.8 tokens
# share a node on the corpus this exists for. Storing per element and gathering at batch time
# is what makes it buildable; these tests pin the two claims that makes safe -- the gather
# reproduces per-token storage exactly, and the statistics still mean what they meant.

@extractor("test_node_path", version=1, kind=Kind.ORDINAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED, width=4, params={"levels": 4}, domain="node")
def _node_path(rec, levels=4):
    """The record's node paths, straight out: one row per NODE."""
    return np.asarray(rec.node_path)[:, :levels]


@extractor("test_token_path", version=1, kind=Kind.ORDINAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED, width=4, params={"levels": 4})
def _token_path(rec, levels=4):
    """The same values expanded to tokens the old way -- the oracle for the per-node build."""
    return rec.per_token(np.asarray(rec.node_path)[:, :levels])


@extractor("test_record_id", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED, domain="record")
def _record_id(rec):
    """One value for the whole record: the shape a corpus label has."""
    return np.array([rec.r % 3], dtype=np.int64)


def _path_coord(alias, width=4):
    return Coordinate("p", ExtractorRef(alias, params={"levels": 4}), Kind.ORDINAL, Site.EMBED,
                      EmbedAllocation(), Provenance.DECLARED,
                      InferenceRule(InferenceMode.FROM_SOURCE), width=width)


def test_a_node_coordinate_stores_one_row_per_node(tmp_path, cache_dir):
    from imprinter.structure import Structure
    c = make_synthetic(tmp_path)
    e = cache.build(c, _path_coord("test_node_path"))
    st = Structure.open(c.structure, c.pack)
    assert e.domain == "node"
    assert cache.open_values(e).shape == (int(st.node_off[-1]), 4)
    assert int(st.node_off[-1]) < int(st.tok_off[-1])      # fewer rows than tokens: the point


def test_the_gather_equals_a_per_token_build(tmp_path, cache_dir):
    """The correctness claim: per-node storage plus the batch-time gather is token-for-token
    what per-token storage was. ``ImprintedPack.record`` is where the gather happens."""
    from imprinter.pack import ImprintedPack
    c = make_synthetic(tmp_path)
    node_e = cache.build(c, _path_coord("test_node_path"))
    tok_e = cache.build(c, _path_coord("test_token_path"))
    pn = ImprintedPack(c, {"p": node_e}, micro_batch=2)
    pt = ImprintedPack(c, {"p": tok_e}, micro_batch=2)
    for r in range(pn.n_records):
        assert np.array_equal(pn.record(r)[1]["p"], pt.record(r)[1]["p"]), f"record {r}"


def test_weighted_statistics_equal_the_per_token_ones(tmp_path, cache_dir):
    """**The test that matters most.** Every CoordinateStats field is defined over tokens and
    several gate refusals, so a per-node build must report what its per-token twin reports --
    a node spanning fifty tokens counting fifty times. Includes the term that is easy to miss:
    a token outside the tree maps to no node, and is absent."""
    import dataclasses
    c = make_synthetic(tmp_path)
    node = cache.build(c, _path_coord("test_node_path")).stats
    tok = cache.build(c, _path_coord("test_token_path")).stats
    dn, dt = dataclasses.asdict(node), dataclasses.asdict(tok)
    assert dn == dt, {k: (dn[k], dt[k]) for k in dn if dn[k] != dt[k]}
    assert node.absent_frac > 0          # the synthetic corpus opens each record outside the tree


def test_a_record_coordinate_broadcasts_to_every_token(tmp_path, cache_dir):
    from imprinter.pack import ImprintedPack
    c = make_synthetic(tmp_path)
    e = cache.build(c, Coordinate("cid", ExtractorRef("test_record_id"), Kind.CATEGORICAL,
                                  Site.EMBED, EmbedAllocation(), Provenance.DECLARED,
                                  InferenceRule(InferenceMode.FROM_SOURCE)))
    assert e.domain == "record"
    assert len(cache.open_values(e)) == 40            # one row per record, not per token
    p = ImprintedPack(c, {"cid": e}, micro_batch=2)
    toks, vals, _ = p.record(7)
    assert vals["cid"].shape == (len(toks),)
    assert set(np.unique(vals["cid"]).tolist()) == {7 % 3}      # one value, every token


def test_the_domain_is_part_of_the_key_only_when_it_is_not_token(tmp_path):
    """Two builds of the same extractor in different domains must not share a directory: the
    rows mean different things. But adding the field must not move an existing per-token key,
    because campaigns were training against those entries when this landed."""
    c = make_synthetic(tmp_path)
    assert cache.key_for(c, _path_coord("test_node_path")) != \
        cache.key_for(c, _path_coord("test_token_path"))
    parts = cache._key_parts(c, _path_coord("test_token_path"))
    assert "domain" not in parts                       # unchanged for every pre-existing entry
    assert cache._key_parts(c, _path_coord("test_node_path"))["domain"] == "node"


def test_the_size_guard_charges_elements_not_tokens():
    """The guard refuses a build this machine cannot hold. It must size the coordinate's own
    domain, or it would refuse the very arrangement that makes a big coordinate fit."""
    from imprinter.api import ComponentError
    wide = _path_coord("test_node_path", width=22)
    with pytest.raises(ComponentError) as ex:
        cache._refuse_if_too_big(wide, 896_000_000, False, domain="token", unit="tokens")
    assert ex.value.code == "CACHE_TOO_LARGE" and "tokens" in ex.value.message
    cache._refuse_if_too_big(wide, 115_000_000, False, domain="node", unit="nodes")


def test_whole_corpus_readers_refuse_a_non_token_coordinate(tmp_path, cache_dir):
    """The lookup baseline and the prefix audit compare against the token stream. Expanding a
    per-node array for them would cost what the domain exists to save, and a silent comparison
    of misaligned rows would still report a plausible number."""
    from imprinter.api import ComponentError
    from imprinter.stats import lookup as lk
    c = make_synthetic(tmp_path)
    cache.build(c, _path_coord("test_node_path"))
    with pytest.raises(ComponentError) as ex:
        lk.lookup_baseline(c, _path_coord("test_node_path"), bins=4)
    assert "stored per node" in ex.value.message
