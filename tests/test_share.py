"""export -> reproduce on a synthetic campaign: every stage passes on this machine, and each
kind of difference stops at its own stage with its own code."""
import hashlib
import json
import os

import pytest

from imprinter import resolve, share
from imprinter.agent.api import Accepted
from imprinter.campaign import Campaign
from imprinter.spec import ExtractorRef
from tests.refs import GEOM, SCHED, depth_coord, make_synthetic, seq_coord, synth_spec
from tests.test_api_propose import proposal
from tests.test_score_run import fake_logs
from imprinter.agent.api import Harness

RND = '''
import numpy as np
from imprinter import api

@api.coordinate(api=1, version=1, kind=api.Kind.METRIC)
def rnd(rec):
    return np.random.default_rng().integers(0, 4, rec.n_tokens)
'''


def campaign_file(tmp_path):
    corpus = make_synthetic(tmp_path / "data")
    c = Campaign("synth", str(tmp_path / "runs"), corpus, GEOM, SCHED, 100.0, 0.01, (0, 1, 2),
                 {"declared": 0.01})
    p = tmp_path / "campaign.json"
    p.write_text(c.to_json())
    return str(p), corpus


def finished_family(tmp_path, arms):
    path, corpus = campaign_file(tmp_path)
    h = Harness(Campaign.load(path))
    out = h.propose(proposal(arms(corpus), seeds=(0, 1, 2)))
    assert isinstance(out, Accepted), out
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    from tests.conftest import purge_local_modules
    purge_local_modules()      # exporting happens in a clean process, not the proposing one
    return path, out.family_id


def two_arms(corpus):
    return {"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), depth_coord())}


def test_export_then_reproduce_through_builds(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    assert set(d) == {"imprinter", "experiment", "code", "data", "builds", "environment", "result"}
    assert "imprinter" in d["code"]["pins"] and d["result"]["verdict"] is True
    assert d["data"]["source"] == "private" and any(k.startswith("pack/") for k in d["data"]["files"])
    f = tmp_path / "run.json"
    f.write_text(json.dumps(d))
    rep = share.reproduce(str(f), root=str(tmp_path / "repro"), through="builds")
    assert rep["reproduced"] is True and list(rep["stages"]) == ["code", "data", "builds"], rep


def test_each_difference_stops_at_its_stage(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    for i, (stage, mutate, code) in enumerate((
            ("code", lambda x: x["code"]["pins"].update(imprinter="0.0.0.dev-not"), "CODE_PIN"),
            ("data", lambda x: x["data"]["files"].update({next(iter(x["data"]["files"])): "sha256:00"}), "DATA_MISMATCH"),
            ("data", lambda x: x["data"].update(source="hf://datasets/a/b@r"), "DATA_SOURCE"))):
        bad = json.loads(json.dumps(d))
        mutate(bad)
        f = tmp_path / f"bad_{i}.json"
        f.write_text(json.dumps(bad))
        rep = share.reproduce(str(f), root=str(tmp_path / f"r_{i}"), through="builds")
        assert rep["reproduced"] is False and rep["stage"] == stage and rep["code"] == code, rep


def test_nondeterministic_local_coordinate_is_caught(tmp_path, cache_dir, monkeypatch):
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "rnd.py").write_text(RND)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    ref = resolve.canonical("file:components/rnd.py:rnd")

    def arms(corpus):
        import dataclasses
        rnd = dataclasses.replace(depth_coord(), name="rnd", extract=ExtractorRef("rnd", fn=ref))
        return {"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), rnd)}
    path, fid = finished_family(tmp_path, arms)
    d = share.export(path, fid)
    assert "components/rnd.py" in d["code"]["local"]
    f = tmp_path / "run.json"
    f.write_text(json.dumps(d))
    rep = share.reproduce(str(f), root=str(tmp_path / "repro"), through="builds")
    assert rep["stage"] == "builds" and rep["code"] == "BUILD_NONDETERMINISTIC", rep


def test_compare_functions():
    assert share.compare_start({"a": {"0": 3.0}}, {"a": {"0": 3.00005}}) == []
    assert share.compare_start({"a": {"0": 3.0}}, {"a": {"0": 3.01}})
    orig = {"verdict": True, "rows": [{"contrast": "d", "result": {"mean": -0.30, "n": 5}}]}
    near = [{"contrast": "d", "result": {"mean": -0.301, "n": 5}}]
    far = [{"contrast": "d", "result": {"mean": -0.25, "n": 5}}]
    assert share.compare_result(orig, near, True, floor_sd=0.002)[0] == []
    assert share.compare_result(orig, far, True, floor_sd=0.002)[0]
    assert share.compare_result(orig, near, False, floor_sd=0.002)[0]


def test_pins_are_checked_before_anything_is_resolved_or_built(tmp_path, cache_dir, monkeypatch):
    """The carried ruling: a mismatched pin refuses with CODE_PIN and the install line having
    imported nothing -- no resolve, no problems, no build, and a local file whose import would
    raise is never executed."""
    import sys
    from imprinter import cache
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "boom.py").write_text(RND + "\nraise RuntimeError('imported')\n")
    d = {"imprinter": {}, "experiment": {}, "data": {"source": "private", "files": {}},
         "builds": {}, "result": {},
         # a version string that would be shell syntax if the install line pasted it raw: the
         # pins come out of a file an outsider wrote, and the line is printed to be pasted
         "code": {"pins": {"imprinter": "0.0.0.dev-not; rm -rf ~/x"},
                  "local": {"components/boom.py": {"sha256": "0" * 64,
                                                   "source": RND + "\nraise RuntimeError('imported')\n"}}}}
    f = tmp_path / "run.json"
    f.write_text(json.dumps(d))
    events = []
    real_check = resolve.check_pins

    def spy_check(pins):
        events.append("check_pins")
        return real_check(pins)

    def forbidden(name):
        def fail(*a, **k):
            events.append(name)
            raise AssertionError(f"{name} called before the pins passed")
        return fail
    monkeypatch.setattr(resolve, "check_pins", spy_check)
    for name in ("resolve", "problems", "coordinate_fn", "format_of", "injection_of", "statistic_of"):
        monkeypatch.setattr(resolve, name, forbidden(name))
    monkeypatch.setattr(cache, "build", forbidden("cache.build"))
    before = {k for k in sys.modules if k.startswith("imprinter_local_")}
    root = tmp_path / "repro"
    rep = share.reproduce(str(f), root=str(root), through="result")
    assert events == ["check_pins"], events
    assert rep["reproduced"] is False and rep["stage"] == "code" and rep["code"] == "CODE_PIN"
    assert "pip install 'imprinter==0.0.0.dev-not; rm -rf ~/x'" in rep["error"]
    assert {k for k in sys.modules if k.startswith("imprinter_local_")} == before
    assert not (root / "components").exists()          # not even written


def test_local_source_cannot_escape_the_root(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    src = "x = 1\n"
    import hashlib
    d["code"]["local"]["../escape.py"] = {"sha256": hashlib.sha256(src.encode()).hexdigest(),
                                          "source": src}
    f = tmp_path / "run.json"
    f.write_text(json.dumps(d))
    rep = share.reproduce(str(f), root=str(tmp_path / "repro"), through="builds")
    assert rep["reproduced"] is False and rep["stage"] == "code" and rep["code"] == "CODE_PIN"
    assert not (tmp_path / "escape.py").exists()



# ---------------------------------------------------------------- review fixes
def rnd_export(tmp_path, monkeypatch):
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "rnd.py").write_text(RND)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    ref = resolve.canonical("file:components/rnd.py:rnd")

    def arms(corpus):
        import dataclasses
        rnd = dataclasses.replace(depth_coord(), name="rnd", extract=ExtractorRef("rnd", fn=ref))
        return {"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), rnd)}
    path, fid = finished_family(tmp_path, arms)
    return share.export(path, fid)


def run(tmp_path, d, name, through="builds", root=None):
    f = tmp_path / f"{name}.json"
    f.write_text(json.dumps(d))
    return share.reproduce(str(f), root=str(root or tmp_path / f"root_{name}"), through=through)


@pytest.mark.parametrize("key", ["runs/jobs.json.state.json", "runs/x/s0/train.jsonl",
                                 "runs/x/s0/ckpt.pt", "cache/synth/k/stats.json", "", ".",
                                 "../escape.py", "components/other.py", "components/rnd.pyc"])
def test_planted_files_are_refused(tmp_path, cache_dir, monkeypatch, key):
    d = rnd_export(tmp_path, monkeypatch)
    d["code"]["local"][key] = {"sha256": hashlib.sha256(b"x").hexdigest(), "source": "x"}
    root = tmp_path / "root"
    rep = run(tmp_path, d, "plant", root=root)
    assert rep["reproduced"] is False and rep["stage"] == "code" and rep["code"] == "CODE_PIN", rep
    assert not (root / "runs").exists() and not (root / "cache").exists()
    assert not (tmp_path / "escape.py").exists()


def test_shipped_code_goes_only_under_root_code(tmp_path, cache_dir, monkeypatch):
    d = rnd_export(tmp_path, monkeypatch)
    rep = run(tmp_path, d, "ok", through="code")
    assert rep["reproduced"] is True
    root = tmp_path / "root_ok"
    assert sorted(os.listdir(root)) == ["code"] and (root / "code/components/rnd.py").is_file()


def test_nonempty_root_is_refused(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    root = tmp_path / "root"
    (root / ".git").mkdir(parents=True)
    rep = run(tmp_path, d, "ne", through="code", root=root)
    assert rep["reproduced"] is False and rep["code"] == "REPRODUCE_ROOT", rep
    assert os.listdir(root) == [".git"]


def test_every_file_ref_needs_a_source_matching_its_pin(tmp_path, cache_dir, monkeypatch):
    d = rnd_export(tmp_path, monkeypatch)
    gone = json.loads(json.dumps(d))
    gone["code"]["local"].clear()
    rep = run(tmp_path, gone, "gone", through="code")
    assert rep["code"] == "CODE_PIN" and rep["stage"] == "code", rep
    swapped = json.loads(json.dumps(d))
    src = RND + "\n# different\n"                       # consistent with its OWN hash, not the pin
    swapped["code"]["local"]["components/rnd.py"] = {"sha256": hashlib.sha256(src.encode()).hexdigest(),
                                                     "source": src}
    rep = run(tmp_path, swapped, "swapped", through="code")
    assert rep["code"] == "CODE_PIN" and rep["stage"] == "code" and "pinned" in rep["error"], rep


def test_imprinter_source_is_pinned_by_tree(tmp_path, cache_dir, monkeypatch):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    assert {"commit", "tree", "dirty"} <= set(d["imprinter"]) and {"torch", "numpy"} <= set(d["code"]["pins"])
    real = share.source_identity()
    monkeypatch.setattr(share, "source_identity", lambda: dict(real, tree="f" * 40, commit="e" * 40))
    rep = run(tmp_path, d, "other", through="code")
    assert rep["code"] == "CODE_PIN" and "e" * 40 in rep["error"] and d["imprinter"]["commit"] in rep["error"], rep
    monkeypatch.setattr(share, "source_identity", lambda: dict(real, dirty=False))
    dirty = json.loads(json.dumps(d))
    dirty["imprinter"]["dirty"] = True
    rep = run(tmp_path, dirty, "dirty", through="code")
    assert rep["reproduced"] is True and any("uncommitted" in w for w in rep["warnings"]), rep
    monkeypatch.setattr(share, "source_identity", lambda: {"commit": None, "tree": None, "dirty": None})
    rep = run(tmp_path, d, "nogit", through="code")
    assert rep["reproduced"] is True and any("cannot compare" in w for w in rep["warnings"]), rep


def test_pinned_runtime_versions_are_checked(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    d["code"]["pins"]["numpy"] = "0.0.1"
    rep = run(tmp_path, d, "np", through="code")
    assert rep["code"] == "CODE_PIN" and "numpy" in rep["error"], rep


def test_build_fingerprints_and_codes(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    assert all("stats_sha256" in v for v in d["builds"].values())
    nokey = json.loads(json.dumps(d))
    nokey["builds"].pop(next(iter(nokey["builds"])))
    rep = run(tmp_path, nokey, "nokey")
    assert rep["stage"] == "builds" and rep["code"] == "BUILD_KEY_MISMATCH", rep
    badstats = json.loads(json.dumps(d))
    for v in badstats["builds"].values():
        v["stats_sha256"] = "sha256:00"
    rep = run(tmp_path, badstats, "badstats")
    assert rep["stage"] == "builds" and rep["code"] == "BUILD_NONDETERMINISTIC", rep


def test_malformed_files_refuse_cleanly(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    for i, mutate in enumerate((lambda x: x.pop("code"), lambda x: x["experiment"].update(family={}),
                                lambda x: x.pop("imprinter"), lambda x: x["code"].update(pins=[1]),
                                lambda x: x.update(data=5))):
        bad = json.loads(json.dumps(d))
        mutate(bad)
        rep = run(tmp_path, bad, f"m{i}")
        assert rep["reproduced"] is False and rep["code"] in ("FILE_MALFORMED", "CODE_PIN"), rep
        assert rep["code"] == "FILE_MALFORMED" or i == 99, rep
    f = tmp_path / "junk.json"
    f.write_text("{not json")
    rep = share.reproduce(str(f), root=str(tmp_path / "rj"))
    assert rep["code"] == "FILE_MALFORMED"


def test_compare_rejects_empty_and_nan_claims():
    nan = float("nan")
    assert share.compare_start({}, {})
    assert share.compare_start({"a": {"0": 3.0}}, {"a": {"0": nan}})
    assert share.compare_start({"a": {"0": 3.0}}, {}, arms=("a",), seed=0) != []
    assert share.compare_start({"a": {"1": 3.0}}, {"a": {"1": 3.0}}, arms=("a",), seed=0)   # seed 0 absent
    assert share.compare_start({"a": {"0": 3.0}}, {"a": {"0": 3.0}}, arms=("a",), seed=0) == []
    orig = {"verdict": True, "rows": [{"contrast": "d", "result": {"mean": -0.30, "n": 5}}]}
    assert share.compare_result(orig, [{"contrast": "d", "result": {"mean": nan, "n": 5}}], True, floor_sd=0.002)[0]
    assert share.compare_result({"verdict": True, "rows": []}, [], True, floor_sd=0.002)[0]
    near = [{"contrast": "d", "result": {"mean": -0.301, "n": 5}}]
    assert share.compare_result(orig, near, True, floor_sd=0.002, declared=("d",))[0] == []
    assert share.compare_result(orig, near, True, floor_sd=0.002, declared=("d", "e"))[0]   # e undeclared in file
    assert share.compare_result(orig, [], True, floor_sd=0.002, declared=("d",))[0]


def test_compare_result_checks_each_arms_level():
    orig = {"verdict": True, "rows": [{"contrast": "d", "result": {"mean": -0.30, "n": 5}}],
            "per_seed": {"a": {str(s): 3.0 for s in range(5)}, "b": {str(s): 2.7 for s in range(5)}}}
    row = [{"contrast": "d", "result": {"mean": -0.30, "n": 5}}]
    same = {"a": {str(s): 3.0005 for s in range(5)}, "b": {str(s): 2.7 for s in range(5)}}
    probs, warns = share.compare_result(orig, row, True, floor_sd=0.002, arms=("a", "b"),
                                        per_seed=same)
    assert (probs, warns) == ([], [])
    # Both arms shifted by the same amount: the contrast is untouched, so this is the
    # non-deterministic-retrain signature, and each arm's level is a warning, not a failure.
    shifted = {"a": {str(s): 3.2 for s in range(5)}, "b": {str(s): 2.9 for s in range(5)}}
    probs, warns = share.compare_result(orig, row, True, floor_sd=0.002, arms=("a", "b"),
                                        per_seed=shifted)
    assert probs == [] and len(warns) == 2 and all("mean final level" in w for w in warns)
    # A level that cannot be read at all is still a failure: it means the runs are not there.
    nan = {"a": {str(s): float("nan") for s in range(5)}, "b": same["b"]}
    assert share.compare_result(orig, row, True, floor_sd=0.002, arms=("a", "b"), per_seed=nan)[0]


def test_cli_prints_the_verdict_line(tmp_path, cache_dir, capsys, monkeypatch):
    from imprinter import cli
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    f = tmp_path / "run.json"
    f.write_text(json.dumps(d))
    d["imprinter"]["dirty"] = False
    f.write_text(json.dumps(d))
    monkeypatch.setattr(share, "source_identity", lambda: dict(d["imprinter"]))
    assert cli.main(["reproduce", str(f), "--root", str(tmp_path / "r1"), "--through", "code"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("REPRODUCED through code")
    monkeypatch.setattr(share, "source_identity", lambda: dict(d["imprinter"], dirty=True))
    assert cli.main(["reproduce", str(f), "--root", str(tmp_path / "r0"), "--through", "code"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("REPRODUCED through code (1 warning)")
    d["code"]["pins"]["imprinter"] = "9.9.9"
    f.write_text(json.dumps(d))
    assert cli.main(["reproduce", str(f), "--root", str(tmp_path / "r2")]) == 1
    assert capsys.readouterr().out.rstrip().splitlines()[-1].startswith("NOT REPRODUCED: code: CODE_PIN")


# ---------------------------------------------------------------- review fixes, round 2
def test_seeds_must_be_real_ints_at_load(tmp_path, cache_dir):
    evil = "1;touch${IFS}/tmp/PWNED;#"
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    d["experiment"]["family"]["seeds"] = [0, evil]
    rep = run(tmp_path, d, "inj", through="code")
    assert rep["reproduced"] is False and rep["code"] == "FILE_MALFORMED" and "seeds" in rep["error"], rep
    d = share.export(path, fid)
    d["experiment"]["campaign"]["seeds_available"] = [0, evil]
    with pytest.raises(ValueError):
        Campaign.load(write_json(tmp_path, d["experiment"]["campaign"] | {"root": "/x"}))
    from imprinter.stats.family import Family
    fam = Family.from_dict(d["experiment"]["family"])
    import dataclasses
    for bad in ((0, "1"), (0, True), (0, -1), (0, 1.0)):
        assert any("seeds" in p for p in dataclasses.replace(fam, seeds=bad).validate())
    sched = dict(d["experiment"]["family"]["arms"]["seq"]["schedule"], max_iters="4;x")
    from imprinter.spec import Schedule
    with pytest.raises(ValueError):
        Schedule(**dict(sched, betas=(0.9, 0.95)))


def write_json(tmp_path, obj):
    p = tmp_path / "camp.json"
    p.write_text(json.dumps(obj))
    return str(p)


def test_job_commands_are_quoted(tmp_path, cache_dir, monkeypatch):
    import shlex
    from imprinter.agent import api as agent_api
    path, fid = finished_family(tmp_path, two_arms)
    c = Campaign.load(path)
    odd = tmp_path / "a b;touch PWNED"
    import dataclasses
    c2 = dataclasses.replace(c, root=str(odd))
    h = Harness(c2)
    os.makedirs(odd / "families")
    os.replace(tmp_path / "runs" / "families" / f"{fid}.json", odd / "families" / f"{fid}.json")
    monkeypatch.setattr(h, "_ensure_queue", lambda: None)
    h.run(fid)
    jobs = json.load(open(odd / "jobs.json"))
    assert jobs
    for j in jobs:
        argv = shlex.split(j["cmd"])
        assert argv[4] == str(odd / "specs" / os.path.basename(argv[4])) and argv[5] == "--seed"
        assert argv[argv.index("--out") + 1].startswith(str(odd)) and argv[6].isdigit()
        assert len(argv) == 20 and argv[-2] == "--components"   # nothing split or smuggled
        from imprinter import machine
        assert argv[argv.index("--device") + 1] == machine.device_kind()   # resolved, never "auto"
        assert argv[argv.index("--family") + 1] == fid
        assert argv[argv.index("--campaign-name") + 1] == c2.name
        assert argv[-1] == c2.dir
    assert not (tmp_path / "PWNED").exists()


class FakeHarness:
    """Stands in for Harness in the start stage: step-0 lines appear a few at a time as the
    reproducer sleeps, the way a 4-card queue starts jobs."""
    log = {"order": [], "stop_after": None, "calls": 0}

    def __init__(self, campaign):
        self.root = campaign.root

    def propose(self, proposal):
        self.family = proposal
        return Accepted("fam", (), {}, None)

    def run(self, fid):
        pass

    def _run_dir(self, arm_id, seed):
        return os.path.join(self.root, "runs", arm_id, f"s{seed}")

    def status(self, fid):
        n = self.log["calls"]
        done = n >= self.log["stop_after"] if self.log["stop_after"] is not None else False
        return type("S", (), {"status": "complete" if done else "running"})()


def staggered(tmp_path, d, cache_dir, monkeypatch, *, drop=None, per_wave=4):
    from imprinter.agent import api as agent_api
    FakeHarness.log = {"calls": 0, "stop_after": None}
    monkeypatch.setattr(agent_api, "Harness", FakeHarness)
    from imprinter.stats.family import Family
    fam = Family.from_dict(d["experiment"]["family"])
    todo = [(sp.arm_id(), s) for sp in fam.arms.values() for s in fam.seeds]
    if drop:
        todo = [t for t in todo if t != todo[drop]]
    waves = []
    sleeps = []

    def write_wave(root):
        for aid, s in todo[:per_wave]:
            out = os.path.join(root, "runs", "runs", aid, f"s{s}")
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "train.jsonl"), "w") as f:
                f.write(json.dumps({"step": 0, "val_nats_tok": 4.0}) + "\n")
        del todo[:per_wave]

    root = str(tmp_path / "rs")

    def sleep(_):
        sleeps.append(1)
        FakeHarness.log["calls"] += 1
        write_wave(root)
        if not todo:
            FakeHarness.log["stop_after"] = FakeHarness.log["calls"]
    rep = run(tmp_path, d, "stag", through="start", root=root)
    return rep, sleeps


def test_start_waits_for_every_recorded_seed(tmp_path, cache_dir, monkeypatch):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    f = tmp_path / "stag.json"
    f.write_text(json.dumps(d))
    from imprinter.agent import api as agent_api
    FakeHarness.log = {"calls": 0, "stop_after": None}
    monkeypatch.setattr(agent_api, "Harness", FakeHarness)
    from imprinter.stats.family import Family
    fam = Family.from_dict(d["experiment"]["family"])
    todo = [(sp.arm_id(), s) for sp in fam.arms.values() for s in fam.seeds]
    root = str(tmp_path / "rs")
    state = {"todo": list(todo), "sleeps": 0}

    def sleep(_):
        state["sleeps"] += 1
        FakeHarness.log["calls"] += 1
        for aid, s in state["todo"][:2]:                      # two start per wave
            out = os.path.join(root, "runs", "runs", aid, f"s{s}")
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "train.jsonl"), "w") as fh:
                fh.write(json.dumps({"step": 0, "val_nats_tok": 4.0}) + "\n")
        del state["todo"][:2]
        if not state["todo"]:
            FakeHarness.log["stop_after"] = FakeHarness.log["calls"] + 5
    rep = share.reproduce(str(f), root=root, through="start", sleep=sleep)
    assert rep["reproduced"] is True and state["sleeps"] == 3, (rep, state)       # 6 runs, 2 a wave

    # a family that completes with one seed's step 0 never logged must fail, not hang
    d2 = json.loads(json.dumps(d))
    FakeHarness.log = {"calls": 0, "stop_after": None}
    state2 = {"todo": list(todo)[:-1], "sleeps": 0}                  # the last (arm, seed) never logs

    def sleep2(_):
        state2["sleeps"] += 1
        FakeHarness.log["calls"] += 1
        for aid, s in state2["todo"][:2]:
            out = os.path.join(str(tmp_path / "rs2"), "runs", "runs", aid, f"s{s}")
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "train.jsonl"), "w") as fh:
                fh.write(json.dumps({"step": 0, "val_nats_tok": 4.0}) + "\n")
        del state2["todo"][:2]
        if not state2["todo"]:
            FakeHarness.log["stop_after"] = FakeHarness.log["calls"]
    f.write_text(json.dumps(d2))
    rep = share.reproduce(str(f), root=str(tmp_path / "rs2"), through="start", sleep=sleep2)
    assert rep["reproduced"] is False and rep["stage"] == "start" and rep["code"] == "REPRODUCE_START", rep
    assert "no step-0" in rep["error"]


def test_oserrors_are_refused_not_raised(tmp_path, cache_dir, monkeypatch):
    d = rnd_export(tmp_path, monkeypatch)
    long = "a" * 300 + ".py"
    bad = json.loads(json.dumps(d).replace("components/rnd.py", long))
    assert list(bad["code"]["local"]) == [long]
    rep = run(tmp_path, bad, "long", through="code")
    assert rep["reproduced"] is False and rep["stage"] == "code" and rep["code"] == "FILE_MALFORMED", rep
    clash = json.loads(json.dumps(d).replace("components/rnd.py", "a.py"))
    loc = clash["code"]["local"]["a.py"]
    # a second reference makes the same name a directory
    other = json.loads(json.dumps(loc))
    clash["code"]["local"]["a.py/b.py"] = other
    rep = run(tmp_path, clash, "clash", through="code")
    assert rep["reproduced"] is False and rep["code"] in ("CODE_PIN", "FILE_MALFORMED"), rep


def test_stripped_pins_are_refused(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    d["code"]["pins"] = {}
    for k in ("commit", "tree", "dirty"):
        d["imprinter"].pop(k)
    rep = run(tmp_path, d, "strip", through="code")
    assert rep["reproduced"] is False and rep["code"] == "FILE_MALFORMED", rep
    d = share.export(path, fid)
    del d["code"]["pins"]["torch"]
    assert run(tmp_path, d, "notorch", through="code")["code"] == "FILE_MALFORMED"
    d = share.export(path, fid)
    for k in ("commit", "tree"):
        d["imprinter"].pop(k)
    assert run(tmp_path, d, "notree", through="code")["code"] == "FILE_MALFORMED"


def test_export_records_the_devices_the_runs_used(tmp_path, cache_dir):
    """The environment's GPU comes from the runs' own headers, not from whatever device this
    process sees first."""
    path, fid = finished_family(tmp_path, two_arms)
    h = Harness(Campaign.load(path))
    fam, _ = h._load(fid)
    for name, spec in fam.arms.items():
        for s in fam.seeds:
            p = f"{h._run_dir(spec.arm_id(), s)}/train.jsonl"
            body = open(p).read()
            open(p, "w").write(json.dumps({"header": {"device": "cuda", "precision": "bf16",
                                                      "gpu": "Some GPU", "cuda": "13.0"}}) + "\n" + body)
    env = share.export(path, fid)["environment"]
    assert env["devices"] == [{"device": "cuda", "precision": "bf16", "gpu": "Some GPU", "cuda": "13.0"}]
    assert env["gpu"] == "Some GPU"


def test_file_versions_one_and_two_are_read_and_three_is_refused(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    d = share.export(path, fid)
    assert d["imprinter"]["file_version"] == 2
    for i, (v, ok) in enumerate(((1, True), (2, True), (3, False))):
        bad = json.loads(json.dumps(d))
        bad["imprinter"]["file_version"] = v
        f = tmp_path / f"v{v}.json"
        f.write_text(json.dumps(bad))
        rep = share.reproduce(str(f), root=str(tmp_path / f"rv_{i}"), through="code")
        assert rep["reproduced"] is ok, rep
        if not ok:
            assert rep["code"] == "FILE_MALFORMED" and "file_version 3" in rep["error"], rep


PAR = '''
import numpy as np
from imprinter import api


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC)
def par(rec):
    return (np.arange(rec.n_tokens) % 2).astype(np.int64)
'''


def test_reproduce_rebuilds_agent_code_outside_the_scoring_process(tmp_path, cache_dir, monkeypatch):
    """The builds stage rebuilds a file: coordinate in a child, so the result stage, which scores
    in this process, never runs where agent modules were loaded."""
    import sys
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "par.py").write_text(PAR)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    ref = resolve.canonical("file:components/par.py:par")

    def arms(corpus):
        import dataclasses
        p = dataclasses.replace(depth_coord(), name="par", extract=ExtractorRef("par", fn=ref))
        return {"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), p)}
    path, fid = finished_family(tmp_path, arms)
    d = share.export(path, fid)
    f = tmp_path / "run.json"
    f.write_text(json.dumps(d))
    for m in [m for m in sys.modules if m.startswith("imprinter_local_")]:
        monkeypatch.delitem(sys.modules, m)                 # as a fresh reproduce process
    rep = share.reproduce(str(f), root=str(tmp_path / "repro"), through="builds")
    assert rep["reproduced"] is True and rep["stages"].get("builds") == "ok", rep
    assert not [m for m in sys.modules if m.startswith("imprinter_local_")]


def test_reproduce_retrains_a_family_that_uses_agent_components(tmp_path, cache_dir, monkeypatch):
    """Through the start stage, not just builds: the rerun's campaign must resolve the local
    components reproduce restored, or no family with a file: coordinate can ever be retrained
    independently -- which is the only real check on an agent's result."""
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "par.py").write_text(PAR)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    ref = resolve.canonical("file:components/par.py:par")

    def arms(corpus):
        import dataclasses
        p = dataclasses.replace(depth_coord(), name="par", extract=ExtractorRef("par", fn=ref))
        return {"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), p)}
    path, fid = finished_family(tmp_path, arms)
    f = tmp_path / "run.json"
    f.write_text(json.dumps(share.export(path, fid)))
    rep = share.reproduce(str(f), root=str(tmp_path / "repro"), through="start", poll_s=1)
    # The fixture's logs are fabricated, so the step-0 comparison cannot match real training;
    # what this guards is everything before it. The bug refused the rerun outright, with
    # COMPONENT_UNRESOLVED on every file: coordinate.
    assert rep["stages"]["builds"] == "ok", rep
    assert os.path.exists(tmp_path / "repro" / "code" / "components" / "par.py")
    err = str(rep.get("error", ""))
    assert "component_unresolved" not in err and "the rerun was refused" not in err, err
    assert rep["reproduced"] or "step-0" in err, err      # it got as far as comparing numbers


def test_reproduce_retrains_a_content_addressed_family_with_a_leak_canary(tmp_path, cache_dir,
                                                                          monkeypatch):
    """The shape the protein campaigns actually have: data fetched by content, agent components,
    and a leak canary. The campaign's own corpus travels with blank paths, so a rerun that hands
    the canary that corpus refuses on an empty path and no result can ever be retrained."""
    import dataclasses
    from imprinter import data
    from imprinter.agent.api import Accepted, ArmProposal, Harness, Proposal
    from imprinter.campaign import Campaign
    from imprinter.spec import _to_jsonable
    from imprinter.stats.family import Contrast, Floor, Hypothesis
    from tests.fakehub import FakeHub
    from tests.refs import GEOM, SCHED
    from tests.test_data_hub import hub_repo
    from tests.test_score_run import fake_logs
    hub = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(data, "_snapshot_download", hub.snapshot_download)
    corpus = hub_repo(tmp_path, hub)
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "par.py").write_text(PAR)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    ref = resolve.canonical("file:components/par.py:par")
    canary = {"reference": _to_jsonable(depth_coord()), "bins": 8, "lo": 0.0, "hi": 64.0,
              "gain_ratio": 1.5, "gain_margin": 0.01, "max_acc": 0.9}
    c = Campaign("synth", str(tmp_path / "runs"), corpus, GEOM, SCHED, 100.0, 0.01, (0, 1),
                 {"declared": 0.01}, data_source=corpus.source, leak_canary=canary,
                 dir=str(tmp_path), home=str(tmp_path))
    (tmp_path / "campaign.json").write_text(c.to_json())
    h = Harness(Campaign.load(str(tmp_path / "campaign.json")))
    par = dataclasses.replace(depth_coord(), name="par", extract=ExtractorRef("par", fn=ref))
    arms = {"seq": synth_spec(corpus, seq_coord()), "par": synth_spec(corpus, seq_coord(), par)}
    out = h.propose(Proposal("synth", Hypothesis("par helps", "mean('par vs seq') < 0"),
                             tuple(ArmProposal(k, v) for k, v in arms.items()),
                             (Contrast("par", "seq", label="par vs seq"),), (0, 1),
                             Floor("declared", 0.01)))
    assert isinstance(out, Accepted), out
    fake_logs(h, out.family_id, {"seq": 3.0, "par": 2.9})
    h.results(out.family_id)
    f = tmp_path / "run.json"
    f.write_text(json.dumps(share.export(str(tmp_path / "campaign.json"), out.family_id)))
    rep = share.reproduce(str(f), root=str(tmp_path / "repro"), through="start", poll_s=1)
    err = str(rep.get("error", ""))
    assert rep["stages"]["builds"] == "ok", rep
    assert "leak canary" not in err and "component_unresolved" not in err, err
    assert rep["reproduced"] or "step-0" in err, err


def test_a_retrain_that_reproduces_is_not_failed_by_gpu_drift():
    """The real numbers from the first independent retrain (Claude's confirmation, 2026-10-17).
    The contrasts reproduced to 0.0005-0.0065 and the verdict matched, but absolute levels
    drifted up to 0.0177 because training is not bit-deterministic on a GPU. The old rule --
    one floor-derived bound of 0.00272 for both -- called that a failed reproduction, which
    would condemn almost every honest retrain."""
    def rows(pairs):
        return [{"contrast": k, "result": {"mean": m, "sd": sd, "n": 5}} for k, m, sd in pairs]
    orig = {"verdict": True, "rows": rows([
        ("avail20_wide vs dihedral [test]", -0.2256, 0.0019),
        ("dih_hse vs dihedral [test]", -0.0650, 0.0055),
        ("avail20_wide vs avail20_wide_shuf [test]", -0.2754, 0.0112)]),
        "per_seed": {"seq": {"5": 2.8150, "6": 2.8160, "7": 2.8140, "8": 2.8155, "9": 2.8145}}}
    new = rows([("avail20_wide vs dihedral [test]", -0.2251, 0.0019),
                ("dih_hse vs dihedral [test]", -0.0667, 0.0055),
                ("avail20_wide vs avail20_wide_shuf [test]", -0.2689, 0.0112)])
    # every level 0.0177 higher: the whole run drifted, as a non-deterministic retrain does
    drifted = {"seq": {k: v + 0.0177 for k, v in orig["per_seed"]["seq"].items()}}
    probs, warns = share.compare_result(orig, new, True, floor_sd=0.001868, arms=("seq",),
                                        per_seed=drifted)
    assert probs == [], probs                       # reproduced: contrasts and verdict agree
    assert len(warns) == 1 and "seq" in warns[0] and "0.01770" in warns[0]
    assert "not\n    bit-deterministic" in share.compare_result.__doc__.replace("  ", " ") or \
        "bit-deterministic" in share.compare_result.__doc__
    # a contrast that genuinely moved is still a difference, not a warning
    moved = rows([("avail20_wide vs dihedral [test]", -0.1000, 0.0019),
                  ("dih_hse vs dihedral [test]", -0.0667, 0.0055),
                  ("avail20_wide vs avail20_wide_shuf [test]", -0.2689, 0.0112)])
    probs2, _ = share.compare_result(orig, moved, True, floor_sd=0.001868)
    assert probs2 and "avail20_wide vs dihedral" in probs2[0]
    # and a flipped verdict is always a difference
    assert share.compare_result(orig, new, False, floor_sd=0.001868)[0]


def test_rescore_compares_a_retrain_already_on_disk(tmp_path, cache_dir):
    """A retrain costs hours of GPU; the comparison is arithmetic. When the comparison changes
    -- as the contrast bound did on 2026-10-18, after Claude's confirmation had already been
    retrained -- rescore answers the same question from the runs that are already there.

    Rescoring an export against the very runs it came from must reproduce; the stages before
    the result are carried forward from the earlier retrain rather than re-checked, and a
    result that genuinely differs still fails."""
    path, fid = finished_family(tmp_path, two_arms)
    f = tmp_path / "run.json"
    f.write_text(json.dumps(share.export(path, fid)))
    earlier = {"stages": {"code": "ok", "data": "ok", "builds": "ok"}, "warnings": ["w"]}
    rep = share.rescore(str(f), root=str(tmp_path), earlier=earlier)
    assert rep["reproduced"] is True, rep
    assert rep["stages"] == {"code": "ok", "data": "ok", "builds": "ok", "start": "ok",
                             "result": "ok"}
    assert rep["warnings"] == ["w"] and rep["rescored"] == str(tmp_path)
    assert rep["family_id"] == fid
    # a verdict or contrast that moved is still a failure: the export's claim is edited here,
    # which is the same arithmetic as runs that came out differently
    d = json.loads(f.read_text())
    d["result"]["rows"][0]["result"]["mean"] += 1.0
    f.write_text(json.dumps(d))
    bad = share.rescore(str(f), root=str(tmp_path))
    assert bad["reproduced"] is False and bad["stage"] == "result", bad
    assert bad["code"] == "REPRODUCE_RESULT" and "gap" in bad["error"], bad


def test_rescore_refuses_a_root_that_holds_no_single_finished_retrain(tmp_path, cache_dir):
    path, fid = finished_family(tmp_path, two_arms)
    f = tmp_path / "run.json"
    f.write_text(json.dumps(share.export(path, fid)))
    empty = tmp_path / "empty"
    (empty / "runs").mkdir(parents=True)
    d = json.loads(open(path).read())
    d["root"] = str(empty / "runs")
    (empty / "campaign.json").write_text(json.dumps(d))
    rep = share.rescore(str(f), root=str(empty))
    assert rep["reproduced"] is False and "found 0" in rep["error"], rep
    # a campaign that merely happens to be lying at the root, whose runs are somewhere else
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "campaign.json").write_text(open(path).read())
    other = share.rescore(str(f), root=str(elsewhere))
    assert other["reproduced"] is False and other["code"] == "REPRODUCE_ROOT", other
    gone = share.rescore(str(f), root=str(tmp_path / "nope"))
    assert gone["reproduced"] is False and gone["stage"] == "result", gone


def test_rescore_refuses_a_retrain_of_a_different_experiment(tmp_path, cache_dir):
    """Found in review, with a working exploit. Every comparison a rescore makes keys on arm
    NAMES and contrast LABELS -- agent-chosen strings, not identities -- so an export describing
    a different experiment rescored against an unrelated retrain and reported REPRODUCED.

    ``reproduce`` cannot have this hole: it builds the family from the file and re-proposes it,
    so what it trains is the file's experiment by construction. A rescore reads what is already
    on disk, so it has to check that what is there IS the file's experiment."""
    path, fid = finished_family(tmp_path, two_arms)
    f = tmp_path / "run.json"
    d = share.export(path, fid)
    f.write_text(json.dumps(d))
    assert share.rescore(str(f), root=str(tmp_path))["reproduced"] is True
    # the same numbers, a different experiment: one coordinate's width changed, which changes
    # the arm's id and so the family's id, while every result figure stays put
    for arm in d["experiment"]["family"]["arms"].values():
        for c in arm["coordinates"]:
            if c["name"] != "seq":
                c["width"] = 7
    f.write_text(json.dumps(d))
    bad = share.rescore(str(f), root=str(tmp_path))
    assert bad["reproduced"] is False and bad["code"] == "REPRODUCE_RESULT", bad
    assert "the file describes family" in bad["error"] and fid in bad["error"], bad
