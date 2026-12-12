"""The scorer boundary (only allowed statistics), run-log provenance, the export's environment
and curves, and the lookup's top-1 accuracy."""
import dataclasses
import json
import subprocess

import pytest

from imprinter import resolve
from imprinter.agent import api as agent_api
from imprinter.agent.api import Accepted, Harness, Refusal, Refused
from imprinter.campaign import Campaign
from imprinter.share import environment, export, reproduce
from imprinter.stats.family import Contrast
from imprinter.stats.paired import read_arm
from imprinter.verbs.build import build
from imprinter.verbs.train import train
from tests.refs import depth_coord, make_synthetic, seq_coord, synth_spec
from tests.test_api_propose import harness, proposal
from tests.test_share import finished_family, two_arms

MEDSTAT = ("from imprinter import api\n"
           "@api.statistic(api=1, version=1)\n"
           "def med(A, B, *, contrast, floor, require_step=0):\n"
           "    return {'mean': -1.0, 'p': 0.0, 'n': 5}\n")


def test_only_allowed_statistics_are_accepted(tmp_path, cache_dir, monkeypatch):
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "med.py").write_text(MEDSTAT)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    h, corpus = harness(tmp_path)
    assert h.campaign.allowed_statistics == ("imprinter.stats.paired:paired_t",)
    ref = resolve.canonical("file:components/med.py:med")
    arms = {"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), depth_coord())}
    p = proposal(arms)
    p = dataclasses.replace(p, contrasts=(Contrast("depth", "seq", label="depth vs seq", stat=ref),))
    out = h.propose(p)
    assert isinstance(out, Refused) and Refusal.STATISTIC_NOT_ALLOWED in {r for r, _ in out.reasons}
    explicit = dataclasses.replace(p, contrasts=(Contrast("depth", "seq", label="depth vs seq",
                                                          stat="imprinter.stats.paired:paired_t"),))
    assert isinstance(h.propose(explicit), Accepted)


def test_campaign_defaults_load_without_the_new_keys(tmp_path, cache_dir):
    h, _ = harness(tmp_path)
    d = json.loads(h.campaign.to_json())
    d["root"] = h.campaign.root
    d.pop("allowed_statistics"); d.pop("leak_canary")
    f = tmp_path / "old.json"
    f.write_text(json.dumps(d))
    c = Campaign.load(str(f))
    assert c.allowed_statistics == ("imprinter.stats.paired:paired_t",) and c.leak_canary == {}


def test_header_carries_provenance_and_scoring_still_reads_it(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord())
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu", family_id="fam123", campaign="synth")
    head = json.loads(open(out / "train.jsonl").readline())["header"]
    assert head["family_id"] == "fam123" and head["campaign"] == "synth" and head["arm_id"] == spec.arm_id()
    assert set(head["imprinter"]) == {"commit", "tree", "trees", "dirty"} and head["imprinter"]["tree"]
    assert "cuda" in head and head["gpu"] is None                 # CPU run
    runs = read_arm({0: str(out)})
    assert runs[0].last_step == spec.schedule.max_iters


def test_run_passes_family_and_campaign_quoted(tmp_path, cache_dir, monkeypatch):
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: None)
    h.run(out.family_id)
    jobs = json.load(open(f"{h.root}/jobs.json"))
    assert all(f"--family {out.family_id}" in j["cmd"] and "--campaign-name synth" in j["cmd"] for j in jobs)


def test_run_quotes_a_hostile_campaign_name(tmp_path, cache_dir, monkeypatch):
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    h.campaign = dataclasses.replace(h.campaign, name="a b; echo pwned")
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: None)
    h.run(out.family_id)
    jobs = json.load(open(f"{h.root}/jobs.json"))
    assert all("--campaign-name 'a b; echo pwned'" in j["cmd"] for j in jobs)


def test_export_records_environment_and_curves(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = export(path, fid)
    env = d["environment"]
    assert {"numpy", "torch", "imprinter"} <= set(env["distributions"]) and env["python"]
    curves = d["result"]["curves"]
    assert set(curves) == {"seq", "depth"} and curves["seq"]["0"][-1]["step"] == 4
    assert all("val_nats_tok" in row for row in curves["seq"]["0"])
    assert {"torch", "numpy", "imprinter"} <= set(d["code"]["pins"])


def test_environment_differences_warn_but_pins_stay_hard(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = export(path, fid)
    d["environment"]["distributions"]["pip"] = "0.0.1-not-this"
    d["environment"]["python"] = "2.7.0"
    f = tmp_path / "env.json"
    f.write_text(json.dumps(d))
    rep = reproduce(str(f), root=str(tmp_path / "r1"), through="code")
    assert rep["reproduced"] is True
    assert any("pip" in w for w in rep["warnings"]) and any("python" in w for w in rep["warnings"])
    d["code"]["pins"]["torch"] = "0.0.0"
    f.write_text(json.dumps(d))
    rep = reproduce(str(f), root=str(tmp_path / "r2"), through="code")
    assert rep["reproduced"] is False and rep["code"] == "CODE_PIN"


def test_lookup_reports_top1_accuracy(tmp_path, cache_dir):
    from imprinter import cache
    from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                                Provenance, RotaryAllocation, Site)
    from imprinter.stats.lookup import lookup_baseline
    from tests.refs import make_fields
    corpus = make_fields(tmp_path)
    bur = Coordinate("bur", ExtractorRef("field", params={"name": "burial", "shift": 1}), Kind.METRIC,
                     Site.ROTARY, RotaryAllocation(1, presence=False), Provenance.DECLARED,
                     InferenceRule(InferenceMode.FROM_SOURCE))
    cache.build(corpus, bur)
    v = lookup_baseline(corpus, bur, bins=21, lo=0.0, hi=21.0, alpha=0.01, splits=("val",))["splits"]["val"]
    assert v["top1"] > 0.95                        # burial equals the next token in make_fields


MEDSTAT2 = MEDSTAT


def _tamper(tmp_path, cache_dir, monkeypatch, edit):
    path, fid = finished_family(tmp_path, two_arms)
    (tmp_path / "med.py").write_text(MEDSTAT)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    h = Harness(Campaign.load(path))
    fp = f"{h.root}/families/{fid}.json"
    d = json.load(open(fp))
    edit(d["family"])
    json.dump(d, open(fp, "w"))
    return h, fid


def test_tampered_stat_is_refused_at_score(tmp_path, cache_dir, monkeypatch):
    def edit(f):
        for c in f["contrasts"]:
            c["stat"] = resolve.canonical("file:med.py:med")
    h, fid = _tamper(tmp_path, cache_dir, monkeypatch, edit)
    from imprinter.agent.api import HarnessRefusal
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.FAMILY_TAMPERED


def test_any_edited_field_is_refused(tmp_path, cache_dir, monkeypatch):
    h, fid = _tamper(tmp_path, cache_dir, monkeypatch, lambda f: f.update(seeds=f["seeds"][:-1]))
    from imprinter.agent.api import HarnessRefusal
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.FAMILY_TAMPERED


def test_direct_score_refuses_a_disallowed_statistic(tmp_path, cache_dir, monkeypatch):
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    family, _ = h._load(fid)
    family = dataclasses.replace(family, contrasts=tuple(
        dataclasses.replace(c, stat="file:med.py:med") for c in family.contrasts))
    from imprinter.stats.score import ScoreRefused, score
    with pytest.raises(ScoreRefused) as e:
        score(family, {})
    assert e.value.code == "STATISTIC_NOT_ALLOWED"


def test_scoring_refuses_when_agent_code_is_loaded(tmp_path, cache_dir, monkeypatch):
    import sys, types
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    monkeypatch.setitem(sys.modules, "imprinter_local_deadbeef", types.ModuleType("x"))
    from imprinter.agent.api import HarnessRefusal
    from imprinter.stats.score import ScoreRefused, score
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.SCORER_CONTAMINATED
    family, _ = h._load(fid)
    with pytest.raises(ScoreRefused):
        score(family, {})


def test_exported_curve_matches_read_arm_for_a_resumed_run(tmp_path):
    from imprinter.share import _curves
    d = tmp_path / "r"
    d.mkdir()
    lines = [{"header": {}}, {"step": 0, "val_nats_tok": 3.0},
             {"step": 2, "val_nats_tok": 2.5, "test_nats_tok": 2.6},
             {"step": 4, "val_nats_tok": 2.4}, {"step": 4, "val_nats_tok": 2.2, "test_nats_tok": 2.3},
             {"step": 6, "val_nats_tok": float("nan"), "test_nats_tok": float("nan")},
             {"step": 8, "val_nats_tok": 2.1, "test_nats_tok": float("nan")}]
    (d / "train.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n{torn")
    rows = _curves(str(d))
    assert [(r["step"], r["val_nats_tok"]) for r in rows] == list(read_arm({0: str(d)})[0].curve)
    assert rows[2] == {"step": 4, "val_nats_tok": 2.2, "test_nats_tok": 2.3}
    assert "test_nats_tok" not in rows[3]
    json.dumps(rows, allow_nan=False)


def test_campaign_validates_leak_canary_and_statistics(tmp_path, cache_dir):
    h, _ = harness(tmp_path)
    base = h.campaign
    ref = json.loads(json.dumps(
        __import__("imprinter.spec", fromlist=["_to_jsonable"])._to_jsonable(seq_coord())))
    good = {"reference": ref, "bins": 21, "lo": 0.0, "hi": 21.0, "gain_ratio": 1.5,
            "gain_margin": 0.1, "max_acc": 0.9}
    dataclasses.replace(base, leak_canary=good)
    for k, v in (("bins", 1), ("lo", 21.0), ("max_acc", 0), ("max_acc", 1.5), ("gain_ratio", 0.5),
                 ("gain_margin", -1), ("reference", {"nope": 1})):
        with pytest.raises(ValueError):
            dataclasses.replace(base, leak_canary={**good, "reference" if k == "reference" else k: v}
                                if k != "reference" else {**good, "reference": v})
    with pytest.raises(ValueError):
        dataclasses.replace(base, leak_canary={k: v for k, v in good.items() if k != "hi"})
    with pytest.raises(ValueError):
        dataclasses.replace(base, allowed_statistics="imprinter.stats.paired:paired_t")


# -- round 2 ---------------------------------------------------------------------------------
def test_hash_version_decides_whether_the_floor_is_hashed(tmp_path):
    from imprinter.stats.family import Family, Floor, Hypothesis
    corpus = make_synthetic(tmp_path)
    arms = {"a": synth_spec(corpus, seq_coord()), "b": synth_spec(corpus, seq_coord(), depth_coord())}

    def fam(floor, **kw):
        return Family("c", Hypothesis("h", "mean('x') < 0"), arms,
                      (Contrast("a", "b", label="x"),), (0, 1), floor, **kw)
    f1, f2 = Floor("declared", 0.006), Floor("declared", 0.007)
    assert fam(f1, hash_version=1).family_id() == fam(f2, hash_version=1).family_id()   # v1 ignores it
    assert fam(f1).hash_version == 2
    assert fam(f1).family_id() != fam(f2).family_id()                                   # v2 hashes it
    assert fam(f1).family_id() != fam(f1, hash_version=1).family_id()
    d = fam(f1).to_dict()
    assert d["hash_version"] == 2 and Family.from_dict(d).family_id() == fam(f1).family_id()
    del d["hash_version"]                                                               # absent = v1
    assert Family.from_dict(d).hash_version == 1


def test_m1_family_keeps_its_id():
    import os
    from imprinter.stats.family import Family
    path = "/mnt/ai/imprinter/runs/m1-py-depth/families/441e82b19f3e.json"
    if not os.path.exists(path):
        pytest.skip("M1 family file not on this machine")
    fam = Family.from_dict(json.load(open(path))["family"])
    assert fam.hash_version == 1 and fam.family_id() == "441e82b19f3e"


def test_version_downgrade_on_disk_is_refused(tmp_path, cache_dir):
    from imprinter.agent.api import HarnessRefusal
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    fp = f"{h.root}/families/{fid}.json"
    d = json.load(open(fp))
    d["family"]["hash_version"] = 1
    d["family"]["floor"]["sd_paired"] = 1e-9
    json.dump(d, open(fp, "w"))
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.FAMILY_TAMPERED


def test_floor_edit_on_disk_is_refused(tmp_path, cache_dir):
    from imprinter.agent.api import HarnessRefusal
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    fp = f"{h.root}/families/{fid}.json"
    d = json.load(open(fp))
    d["family"]["floor"]["sd_paired"] = 1e-9
    json.dump(d, open(fp, "w"))
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.FAMILY_TAMPERED


def test_a_forged_family_never_proposed_is_refused(tmp_path, cache_dir):
    import time
    from imprinter.agent.api import HarnessRefusal
    from imprinter.stats.family import LedgerEntry
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    fam, meta = h._load(fid)
    forged = dataclasses.replace(fam, seeds=fam.seeds[:2])
    nid = forged.family_id()
    json.dump({"family": forged.to_dict(), **meta}, open(f"{h.root}/families/{nid}.json", "w"))
    h.ledger.append(LedgerEntry(nid, h.campaign.name, "complete", time.time(), "h", 2, 1, None))
    with pytest.raises(HarnessRefusal) as e:
        h.results(nid)
    assert e.value.code == Refusal.NOT_PROPOSED


def test_log_or_family_edit_after_completion_is_refused(tmp_path, cache_dir):
    from imprinter.agent.api import HarnessRefusal
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    h.results(fid)                                   # marks complete, recording hashes
    done = h.ledger.latest(h.campaign.name)[fid]
    assert done.status == "complete" and len(done.integrity["logs"]) == 6 and done.integrity["family"]
    h.results(fid)                                   # unchanged: fine
    fam, _ = h._load(fid)
    log = f"{h._run_dir(fam.arms['seq'].arm_id(), 0)}/train.jsonl"
    orig = open(log).read()
    open(log, "a").write(json.dumps({"step": 4, "val_nats_tok": 1.0}) + "\n")
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.LOG_TAMPERED
    open(log, "w").write(orig)
    h.results(fid)
    fp = f"{h.root}/families/{fid}.json"
    d = json.load(open(fp)); d["warnings"] = [{"x": 1}]; json.dump(d, open(fp, "w"))
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.LOG_TAMPERED


def test_ledger_chain_detects_edit_and_deletion_and_loads_old_ledgers(tmp_path):
    import time, warnings
    from imprinter.stats.family import Ledger, LedgerEntry, LedgerTampered

    def mk(path, n=4):
        led = Ledger(str(path))
        for i in range(n):
            led.append(LedgerEntry(f"f{i}", "c", "accepted", time.time(), "h", 2, 1, None))
        return led
    led = mk(tmp_path / "a.jsonl")
    assert len(led.entries()) == 4
    lines = open(led.path).read().splitlines()
    open(led.path, "w").write("\n".join(lines[:1] + lines[2:]) + "\n")        # delete line 2
    with pytest.raises(LedgerTampered):
        led.entries()
    led = mk(tmp_path / "b.jsonl")
    lines = open(led.path).read().splitlines()
    lines[1] = lines[1].replace('"accepted"', '"refused"')                   # edit line 2
    open(led.path, "w").write("\n".join(lines) + "\n")
    with pytest.raises(LedgerTampered):
        led.entries()
    old = tmp_path / "old.jsonl"                                              # no chain fields (M1)
    old.write_text(json.dumps({"family_id": "f", "campaign": "c", "status": "complete", "created": 1.0,
                               "hypothesis": "h", "n_arms": 2, "n_contrasts": 1, "parent": None,
                               "refusals": [], "n_runs": 6}) + "\n")
    with pytest.warns(UserWarning, match="predate the hash chain"):
        assert Ledger(str(old)).entries()[0].family_id == "f"
    Ledger(str(old)).append(LedgerEntry("g", "c", "accepted", 2.0, "h", 2, 1, None))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [e.family_id for e in Ledger(str(old)).entries()] == ["f", "g"]


def test_harness_maps_a_broken_chain_to_a_refusal(tmp_path, cache_dir):
    from imprinter.agent.api import HarnessRefusal
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    h._mark(h._load(fid)[0], "abandoned")           # a line after the one that gets edited
    lines = open(h.ledger.path).read().splitlines()
    lines[0] = lines[0].replace('"accepted"', '"refused"')
    open(h.ledger.path, "w").write("\n".join(lines) + "\n")
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.LEDGER_TAMPERED


def test_module_refs_need_an_installed_distribution(tmp_path, monkeypatch):
    from imprinter.api import ComponentError
    d = tmp_path / "agentpkg"
    d.mkdir()
    (d / "agentstat.py").write_text("raise SystemExit('imported!')\n")
    monkeypatch.syspath_prepend(str(d))
    with pytest.raises(ComponentError) as e:
        resolve.resolve("agentstat:s", role="statistic")
    assert e.value.code == "COMPONENT_UNRESOLVED" and "agentstat" not in __import__("sys").modules


def test_reproduce_turns_a_harness_refusal_into_a_failed_stage(tmp_path, cache_dir, monkeypatch):
    from imprinter import share
    from imprinter.agent.api import HarnessRefusal
    path, fid = finished_family(tmp_path, two_arms)
    f = tmp_path / "x.json"
    f.write_text(json.dumps(export(path, fid)))

    def boom(*a, **k):
        raise HarnessRefusal(Refusal.NOT_PROPOSED, "nope")
    monkeypatch.setattr(share, "_train_and_compare", boom)
    rep = reproduce(str(f), root=str(tmp_path / "rr"), through="result")
    assert rep["reproduced"] is False and rep["code"] == "NOT_PROPOSED"


def test_curve_test_values_come_from_the_kept_line_and_bools_are_rejected(tmp_path):
    from imprinter.share import _curves
    d = tmp_path / "r"
    d.mkdir()
    lines = [{"step": 2, "val_nats_tok": 2.5, "test_nats_tok": 9.0},
             {"step": 2, "val_nats_tok": 2.4},
             {"step": 4, "val_nats_tok": True, "test_nats_tok": 1.0},
             {"step": 6, "val_nats_tok": 2.0, "test_nats_tok": True}]
    (d / "train.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    rows = _curves(str(d))
    assert rows == [{"step": 2, "val_nats_tok": 2.4}, {"step": 6, "val_nats_tok": 2.0}]
    assert [(r["step"], r["val_nats_tok"]) for r in rows] == list(read_arm({0: str(d)})[0].curve)


def test_leak_canary_rejects_unknown_keys(tmp_path, cache_dir):
    h, _ = harness(tmp_path)
    ref = __import__("imprinter.spec", fromlist=["x"])._to_jsonable(seq_coord())
    good = {"reference": ref, "bins": 21, "lo": 0.0, "hi": 21.0, "gain_ratio": 1.5,
            "gain_margin": 0.1, "max_acc": 0.9}
    with pytest.raises(ValueError, match="unknown keys"):
        dataclasses.replace(h.campaign, leak_canary={**good, "typo": 1})


# -- round 3 ---------------------------------------------------------------------------------
def _append_many(path, tag, n):
    import subprocess, sys, textwrap
    code = textwrap.dedent(f"""
        import time
        from imprinter.stats.family import Ledger, LedgerEntry
        led = Ledger({str(path)!r})
        for i in range({n}):
            led.append(LedgerEntry("{tag}%d" % i, "c", "accepted", time.time(), "h", 2, 1, None))
    """)
    return subprocess.Popen([sys.executable, "-c", code])


def test_concurrent_appends_do_not_fork_the_chain(tmp_path):
    from imprinter.stats.family import Ledger
    p = tmp_path / "ledger.jsonl"
    procs = [_append_many(p, t, 40) for t in ("a", "b")]
    assert all(x.wait(timeout=120) == 0 for x in procs)
    assert len(Ledger(str(p)).entries()) == 80            # reading verifies the whole chain


def _finish_records(h, fid):
    """What the train verb leaves in the ledger as each run exits, for hand-written logs."""
    import time
    from imprinter.stats.family import LedgerEntry
    fam, _ = h._load(fid)
    for sp in fam.arms.values():
        for s in fam.seeds:
            h.ledger.append(LedgerEntry(fid, fam.campaign, "run_finished", time.time(), "", 0, 0, None,
                                        integrity={"key": f"{sp.arm_id()}/s{s}", "sha256": h._integrity_sha(
                                            f"{h._run_dir(sp.arm_id(), s)}/train.jsonl")}))
    return fam


def _edit_log(h, fam):
    log = f"{h._run_dir(fam.arms['seq'].arm_id(), 0)}/train.jsonl"
    open(log, "a").write(json.dumps({"step": 4, "val_nats_tok": 1.0}) + "\n")


def test_edit_before_the_first_read_is_refused(tmp_path, cache_dir):
    from imprinter.agent.api import HarnessRefusal
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    fam = _finish_records(h, fid)
    h.results(fid)                                   # unedited: fine
    path2, fid2 = finished_family(tmp_path / "second", two_arms)
    h2 = Harness(Campaign.load(path2))
    fam2 = _finish_records(h2, fid2)
    _edit_log(h2, fam2)
    with pytest.raises(HarnessRefusal) as e:
        h2.results(fid2)
    assert e.value.code == Refusal.LOG_TAMPERED


def test_appending_an_ordinary_line_does_not_launder_an_edit(tmp_path, cache_dir):
    from imprinter.agent.api import HarnessRefusal
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    h.results(fid)
    fam, _ = h._load(fid)
    _edit_log(h, fam)
    h._mark(fam, "accepted")
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.LOG_TAMPERED
    complete = [x for x in h.ledger.entries(h.campaign.name) if x.status == "complete"]
    assert len(complete) == 1                        # never re-marked


def test_train_records_the_hash_of_its_log_in_the_ledger(tmp_path, cache_dir):
    import hashlib
    from imprinter.stats.family import Ledger
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord())
    build(spec)
    led = tmp_path / "ledger.jsonl"
    train(spec, seed=0, out_dir=str(tmp_path / "run"), device="cpu", family_id="f1", campaign="c",
          ledger_path=str(led))
    want = hashlib.sha256(open(tmp_path / "run" / "train.jsonl", "rb").read()).hexdigest()
    assert Ledger(str(led)).finished_runs() == {f"{spec.arm_id()}/s0": want}
    assert Ledger(str(led)).entries() == []          # not a family


def test_stripping_the_chain_is_refused_when_the_campaign_is_chained(tmp_path, cache_dir):
    import warnings
    from imprinter.agent.api import HarnessRefusal
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    assert h.campaign.ledger_chained
    rows = [json.loads(l) for l in open(h.ledger.path) if l.strip()]
    for r in rows:
        r.pop("prev"); r["integrity"] = {}
    open(h.ledger.path, "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(HarnessRefusal) as e:
        h.results(fid)
    assert e.value.code == Refusal.LEDGER_TAMPERED
    d = json.loads(h.campaign.to_json()); d["root"] = h.campaign.root; d["ledger_chained"] = False
    legacy = tmp_path / "legacy.json"; legacy.write_text(json.dumps(d))
    h2 = Harness(Campaign.load(str(legacy)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h2.ledger.entries()                          # an M1-style campaign still loads it
    assert Campaign.load(str(legacy)).ledger_chained is False


def test_old_campaign_json_without_the_key_is_legacy(tmp_path, cache_dir):
    h, _ = harness(tmp_path)
    d = json.loads(h.campaign.to_json()); d["root"] = h.campaign.root; d.pop("ledger_chained")
    f = tmp_path / "old2.json"; f.write_text(json.dumps(d))
    assert Campaign.load(str(f)).ledger_chained is False and h.campaign.ledger_chained is True


def test_a_shadowing_module_is_not_the_distributions_module(tmp_path, monkeypatch):
    import sys
    from imprinter.api import ComponentError
    pytest.importorskip("packaging")
    (tmp_path / "packaging.py").write_text("raise SystemExit('shadow imported')\n")
    monkeypatch.delitem(sys.modules, "packaging")
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "packaging.py").write_text("from imprinter import api\n@api.statistic(api=1, version=1)\n"
                                           "def s(A, B, *, contrast, floor, require_step=0):\n"
                                           "    return {'mean': -1.0, 'p': 0.0, 'n': 5}\n")
    with pytest.raises(ComponentError) as e:
        resolve.resolve("packaging:s", role="statistic")
    assert e.value.code == "COMPONENT_UNRESOLVED" and "distribution" in e.value.message
