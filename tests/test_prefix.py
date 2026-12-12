"""verify_prefix: a streaming parser against the cached training values, stored, and gated."""
import dataclasses

import pytest

from imprinter import cache
from imprinter.contract import prefix_report, streaming_parser, verify_prefix
from imprinter.spec import (Coordinate, CoordinateStats, Corpus, ExtractorRef, InferenceMode,
                            InferenceRule, Kind, Provenance, RotaryAllocation, Site)
from tests.refs import PY_PACK, PY_STRUCT, make_synthetic, seq_coord, synth_spec


class _OffByOne:
    def reset(self):
        self.n = 0

    def feed(self, t):
        self.n += 1
        return self.n                 # identity + 1: wrong on every token

    def describe(self, i):
        return "test"


@streaming_parser("test_off_by_one")
def _off(corpus):
    s = _OffByOne()
    s.reset()
    return s


def codes(fs, level):
    return [f.code for f in fs if f.level == level]


def test_identity_agrees_and_is_stored(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    seq = seq_coord()
    cache.build(c, seq)
    rep = prefix_report(c, seq)
    assert rep["agreement"] == 1.0 and rep["records"] == 6 and rep["causes"] == {}
    entry = cache.lookup(c, seq)
    assert entry.stats.prefix_agreement == 1.0
    assert cache.read_prefix_report(entry, "identity")["tokens"] == rep["tokens"]


def test_disagreement_is_broken_down_and_gated(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    bad = dataclasses.replace(seq_coord(), at_inference=InferenceRule(InferenceMode.FROM_PREFIX,
                                                                      parser="test_off_by_one"))
    cache.build(c, bad)
    rep = verify_prefix(c, bad)
    assert rep.agreement == 0.0 and rep.causes == {"test": rep.tokens}
    stats = {"seq": dataclasses.replace(cache.lookup(c, bad).stats, prefix_agreement=rep.agreement)}
    gen = dataclasses.replace(synth_spec(c, bad), task="generate")
    assert "PREFIX_AGREEMENT" in codes(gen.validate(stats), "error")
    assert "PREFIX_AGREEMENT" in codes(synth_spec(c, bad).validate(stats), "warn")


def test_generate_needs_a_measured_agreement(tmp_path):
    spec = dataclasses.replace(synth_spec(make_synthetic(tmp_path), seq_coord()), task="generate")
    st = {"seq": CoordinateStats(n_tokens=100, absent_frac=0.0, max=31, p50=10, p99=30,
                                 distinct_per_record_p99=31)}
    assert "PREFIX_UNVERIFIED" in codes(spec.validate(st), "error")
    ok = {"seq": dataclasses.replace(st["seq"], prefix_agreement=1.0)}
    assert codes(spec.validate(ok), "error") == []


@pytest.mark.topos
def test_A5_A6_py_depth_from_prefix(py_cache):
    """A5: ast_stream on every val record of the py pack, against the cached training depth.
    A6: the causality audit of the depth extractor itself."""
    corpus = Corpus("py", PY_PACK, PY_STRUCT, "astcompact", 1024, 32768, 0)
    depth = Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, Site.ROTARY,
                       RotaryAllocation(2, presence=False), Provenance.DERIVED,
                       InferenceRule(InferenceMode.FROM_PREFIX, parser="ast_stream"), range=23)
    entry = cache.build(corpus, depth)          # the session tmp cache, seeded by copy from live
    print(f"A6 lookahead_frac {entry.stats.lookahead_frac:.6f}")
    rep = prefix_report(corpus, depth)
    print(f"A5 ast_stream agreement {rep['agreement']:.6f} on {rep['tokens']:,} tokens / "
          f"{rep['records']:,} val records; causes {rep['causes']}")
    assert entry.stats.lookahead_frac <= 0.01
    assert rep["records"] == 42311 and rep["agreement"] >= 0.99


class _Partly:
    """Identity on most tokens, wrong on every third."""
    def reset(self):
        self.n = 0

    def feed(self, t):
        self.n += 1
        return self.n if self.n % 3 == 0 else self.n - 1

    def describe(self, i):
        return "test"


@streaming_parser("test_partly")
def _partly(corpus):
    s = _Partly()
    s.reset()
    return s


def _stored_agreement(entry_path):
    import json
    import os
    with open(os.path.join(entry_path, "stats.json")) as f:
        return json.load(f)["prefix_agreement"]


def test_two_parsers_one_entry_stats_follow_the_named_parser(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    seq = seq_coord()
    cache.build(c, seq)
    part = dataclasses.replace(seq, at_inference=InferenceRule(InferenceMode.FROM_PREFIX,
                                                               parser="test_partly"))
    path = cache.lookup(c, seq).path
    assert cache.lookup(c, part).path == path           # one entry, two parsers
    ident = prefix_report(c, seq)["agreement"]
    partly = prefix_report(c, part)["agreement"]
    assert ident == 1.0 and 0.0 < partly < 1.0
    for _ in range(2):                                  # interleave; second round hits the files
        assert prefix_report(c, seq)["agreement"] == ident
        assert _stored_agreement(path) == ident
        assert prefix_report(c, part)["agreement"] == partly
        assert _stored_agreement(path) == partly


def test_stale_fingerprint_forces_recompute(tmp_path, cache_dir, monkeypatch):
    from imprinter import contract
    c = make_synthetic(tmp_path)
    seq = seq_coord()
    cache.build(c, seq)
    prefix_report(c, seq)
    entry = cache.lookup(c, seq)
    assert cache.read_prefix_report(entry, "identity") is not None
    monkeypatch.setattr(cache, "parser_fingerprint", lambda name: "changed")
    assert cache.read_prefix_report(entry, "identity") is None
    calls = []
    real = contract.verify_prefix
    monkeypatch.setattr(contract, "verify_prefix", lambda *a, **k: calls.append(1) or real(*a, **k))
    prefix_report(c, seq)
    assert calls == [1]
    prefix_report(c, seq)                               # rewritten with the new fingerprint
    assert calls == [1]


def test_limited_call_is_neither_stored_nor_read(tmp_path, cache_dir):
    c = make_synthetic(tmp_path)
    seq = seq_coord()
    cache.build(c, seq)
    rep = prefix_report(c, seq, records=2)
    assert rep["records"] == 2
    assert cache.read_prefix_report(cache.lookup(c, seq), "identity") is None
    prefix_report(c, seq)                               # full report stored
    assert prefix_report(c, seq, records=2)["records"] == 2


FPFMT = ("from imprinter import api\n"
         "@api.format(api=1, version=1, render='any', layout='dompath')\n"
         "def fmt(corpus):\n"
         "    return None\n"
         "fmt.stream = lambda corpus: None\n")


def test_fingerprint_tracks_the_parser_package(tmp_path, monkeypatch):
    core = tmp_path / "core" / "imprinter"
    (core / "formats").mkdir(parents=True)
    (core / "contract.py").write_text("a = 1\n")
    (core / "formats" / "__init__.py").write_text("")
    pkg = tmp_path / "ext" / "fpfmt"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(FPFMT)
    (pkg / "helper.py").write_text("x = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path / "ext"))
    monkeypatch.setattr(cache, "_PKG_ROOT", str(core))
    assert [label for label, _ in cache._parser_sources("fpfmt:fmt")] == [
        "fpfmt/__init__.py", "fpfmt/helper.py", "imprinter/contract.py", "imprinter/formats/__init__.py"]
    f0, i0 = cache.parser_fingerprint("fpfmt:fmt"), cache.parser_fingerprint("identity")
    (pkg / "helper.py").write_text("x = 2\n")
    f1 = cache.parser_fingerprint("fpfmt:fmt")
    assert f1 != f0 and cache.parser_fingerprint("identity") == i0   # only that format's parsers
    (pkg / "helper.py").rename(pkg / "renamed.py")
    assert cache.parser_fingerprint("fpfmt:fmt") != f1                # a rename counts
    (core / "contract.py").write_text("a = 2\n")
    assert cache.parser_fingerprint("identity") != i0                 # core files move every parser
