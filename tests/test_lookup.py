"""The lookup baseline: p(next token | cell) fitted on train, scored held out. A coordinate
naming the next token is nearly free; the unigram is the no-coordinate floor; absent tokens
read their own row and are reported."""
import math

from imprinter import cache
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            Provenance, RotaryAllocation, Site)
import numpy as np

from imprinter.stats.lookup import lookup_baseline, val_gain
from tests.refs import make_fields


def fld(name, field, width=1, kind=Kind.METRIC):
    return Coordinate(name, ExtractorRef("field", params={"name": field, "shift": 1}), kind,
                      Site.ROTARY, RotaryAllocation(1, presence=False), Provenance.DECLARED,
                      InferenceRule(InferenceMode.FROM_SOURCE), width=width)


def test_a_coordinate_that_names_the_next_token(tmp_path, cache_dir):
    corpus = make_fields(tmp_path)
    bur = fld("bur", "burial")
    cache.build(corpus, bur)
    rep = lookup_baseline(corpus, bur, bins=21, lo=0.0, hi=21.0, alpha=0.01)
    v = rep["splits"]["val"]
    assert rep["cells"] == 21 and v["absent_frac"] == 0.0
    assert v["nats"] < 0.1 and v["unigram_nats"] > 2.5


def test_absent_tokens_are_reported(tmp_path, cache_dir):
    corpus = make_fields(tmp_path)
    dih = fld("dih", "dihedral", width=2, kind=Kind.CYCLIC)
    cache.build(corpus, dih)
    rep = lookup_baseline(corpus, dih, bins=4, lo=-math.pi, hi=math.pi)
    t = rep["splits"]["val"]
    assert rep["cells"] == 16 and 0.15 < t["absent_frac"] < 0.35 and t["nats_present"] is not None


def _cli(tmp_path, eval_test_records, capsys, *extra, rc_want=0):
    import dataclasses
    import json

    from imprinter.campaign import Campaign
    from imprinter.cli import main
    from tests.refs import GEOM, SCHED, synth_spec
    corpus = make_fields(tmp_path / "data")
    sched = dataclasses.replace(SCHED, eval_test_records=eval_test_records)
    camp = Campaign("fields", str(tmp_path / "runs"), corpus, GEOM, sched, 100.0, 0.01, (0, 1), {})
    (tmp_path / "campaign.json").write_text(camp.to_json())
    spec = synth_spec(corpus, fld("bur", "burial"))
    spec = dataclasses.replace(spec, schedule=sched)
    (tmp_path / "spec.json").write_text(spec.to_json())
    rc = main(["lookup", str(tmp_path / "spec.json"), "--coordinate", "bur",
               "--campaign", str(tmp_path / "campaign.json"), "--bins", "21", "--lo", "0",
               "--hi", "21", *extra])
    assert rc == rc_want
    rep = json.loads(capsys.readouterr().out)
    if rc_want:
        return rep
    files = list((tmp_path / "runs" / "lookups").glob("*-b21-lo0.0-hi21.0-a0.5.json"))
    assert len(files) == 1 and json.loads(files[0].read_text()) == rep
    return rep


def test_cli_is_test_blind_unless_the_schedule_evaluates_test(tmp_path, cache_dir, capsys):
    rep = _cli(tmp_path, 0, capsys)
    assert list(rep["splits"]) == ["val"]


def test_cli_reports_test_only_when_asked_and_no_agent_runs(tmp_path, cache_dir, capsys, monkeypatch):
    monkeypatch.delenv("IMPRINTER_AGENT", raising=False)
    d = [tmp_path / f"r{i}" for i in range(4)]
    for x in d:
        x.mkdir()
    assert list(_cli(d[0], 4, capsys)["splits"]) == ["val"]                   # not asked
    assert list(_cli(d[1], 4, capsys, "--test")["splits"]) == ["val", "test"]
    monkeypatch.setenv("IMPRINTER_AGENT", '{"name": "some-agent"}')
    assert _cli(d[2], 4, capsys, "--test", rc_want=3)["refused"] == "test_blind"
    monkeypatch.delenv("IMPRINTER_AGENT")
    assert _cli(d[3], 0, capsys, "--test", rc_want=3)["refused"] == "test_blind"


def test_default_never_computes_test(tmp_path, cache_dir):
    corpus = make_fields(tmp_path)
    bur = fld("bur", "burial")
    cache.build(corpus, bur)
    rep = lookup_baseline(corpus, bur, bins=21, lo=0.0, hi=21.0)
    assert list(rep["splits"]) == ["val"]
    both = lookup_baseline(corpus, bur, bins=21, lo=0.0, hi=21.0, splits=("val", "test"))
    assert list(both["splits"]) == ["val", "test"]


def test_gain_and_top1_for_a_coordinate_naming_the_next_token(tmp_path, cache_dir):
    corpus = make_fields(tmp_path)
    bur = fld("bur", "burial")
    cache.build(corpus, bur)
    v = lookup_baseline(corpus, bur, bins=21, lo=0.0, hi=21.0, alpha=0.01)["splits"]["val"]
    assert v["top1"] > 0.99 and v["unigram_top1"] < 0.3
    assert abs(v["gain"] - v["unigram_nats"]) < 0.1
    assert abs(v["gain"] - (v["unigram_nats"] - v["nats"])) < 1e-12
    g = val_gain(corpus, bur, bins=21, lo=0.0, hi=21.0, alpha=0.01)
    assert g["gain"] == v["gain"] and g["top1"] == v["top1"] and set(g) == {
        "gain", "top1", "nats", "unigram_nats", "absent_frac"}


def test_present_only_figures(tmp_path, cache_dir):
    corpus = make_fields(tmp_path)
    dih = fld("dih", "dihedral", width=2, kind=Kind.CYCLIC)
    cache.build(corpus, dih)
    v = lookup_baseline(corpus, dih, bins=4, lo=-math.pi, hi=math.pi)["splits"]["val"]
    assert abs(v["gain_present"] - (v["unigram_nats_present"] - v["nats_present"])) < 1e-12


def _edit_pack(corpus, fn):
    import os
    d = corpus.pack
    t = np.load(os.path.join(d, "tokens.npy"))
    b = np.load(os.path.join(d, "burial.npy"))
    off = np.load(os.path.join(d, "tok_off.npy"))
    fn(t, b, off)
    np.save(os.path.join(d, "tokens.npy"), t)
    np.save(os.path.join(d, "burial.npy"), b)


def test_unseen_cells_read_the_smoothed_uniform_row_and_only_train_fits(tmp_path, cache_dir):
    def edit(t, b, off):
        t[:off[30]] %= 10                      # train sees only residues 0..9
        t[off[30]:off[36]] = 10 + t[off[30]:off[36]] % 10   # val only residues 10..19
        b[:] = t.astype(np.float32)
    corpus = make_fields(tmp_path)
    _edit_pack(corpus, edit)
    bur = fld("bur", "burial")
    cache.build(corpus, bur)
    v = lookup_baseline(corpus, bur, bins=21, lo=0.0, hi=21.0)["splits"]["val"]
    # a val-only cell has no train counts: the smoothed row is uniform over the vocabulary
    assert abs(v["nats"] - math.log(21)) < 1e-9 and v["top1"] < 0.2


def test_absent_token_reads_its_own_row(tmp_path, cache_dir):
    def edit(t, b, off):
        t[:] %= 10
        t[3::4] = 20                           # every unresolved residue is residue 20
        b[:] = t.astype(np.float32)
        b[3::4] = np.nan
    corpus = make_fields(tmp_path)
    _edit_pack(corpus, edit)
    bur = fld("bur", "burial")
    cache.build(corpus, bur)
    v = lookup_baseline(corpus, bur, bins=21, lo=0.0, hi=21.0, alpha=0.01)["splits"]["val"]
    assert 0.15 < v["absent_frac"] < 0.35 and v["nats"] < 0.1 and v["top1"] > 0.99
