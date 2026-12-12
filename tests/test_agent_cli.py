# tests/test_agent_cli.py
"""The agent's surface: proposal files (spec paths, pinned local components, named floors), the
JSON CLI verbs, and reuse of already-queued runs by later families."""
import json
import subprocess

import pytest

from imprinter import cli
from imprinter.agent import api as agent_api
from imprinter.agent.api import Harness
from imprinter.agent.proposal_io import load_proposal
from imprinter.campaign import Campaign
from tests.refs import GEOM, SCHED, depth_coord, make_synthetic, seq_coord, synth_spec
from tests.test_score_run import fake_logs

COORD = '''
import numpy as np
from imprinter import api


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC)
def parity(rec):
    return (np.arange(rec.n_tokens) % 2).astype(np.int64)
'''


def setup(tmp_path):
    corpus = make_synthetic(tmp_path / "data")
    camp = Campaign("synth", str(tmp_path / "runs"), corpus, GEOM, SCHED, 100.0, 0.01, (0, 1, 2),
                    {"declared": 0.01})
    (tmp_path / "campaign.json").write_text(camp.to_json())
    (tmp_path / "specs").mkdir()
    (tmp_path / "specs" / "seq.json").write_text(synth_spec(corpus, seq_coord()).to_json())
    d = json.loads(synth_spec(corpus, seq_coord(), depth_coord()).to_json())
    d["coordinates"][1]["extract"] = {"name": "parity", "version": 1, "params": {},
                                      "fn": "file:components/par.py:parity"}
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "par.py").write_text(COORD)
    (tmp_path / "proposals").mkdir()
    p = {"hypothesis": {"text": "parity helps", "predicate": "mean('par vs seq') < 0"},
         "arms": {"seq": "../specs/seq.json", "par": d},
         "contrasts": [{"a": "par", "b": "seq", "label": "par vs seq"}],
         "seeds": [0, 1], "floor": "declared"}
    (tmp_path / "proposals" / "p1.json").write_text(json.dumps(p))
    return str(tmp_path / "campaign.json"), str(tmp_path / "proposals" / "p1.json")


def test_load_proposal_pins_local_components(tmp_path):
    cpath, ppath = setup(tmp_path)
    p = load_proposal(ppath, Campaign.load(cpath))
    fn = [a for a in p.arms if a.name == "par"][0].spec.coordinates[1].extract.fn
    assert fn.startswith("file:components/par.py:parity#sha256=") and p.floor.sd_paired == 0.01
    bad = json.loads(open(ppath).read())
    bad["floor"] = "nope"
    (tmp_path / "proposals" / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="floor"):
        load_proposal(str(tmp_path / "proposals" / "bad.json"), Campaign.load(cpath))


def test_cli_verbs_print_json(tmp_path, cache_dir, capsys, monkeypatch):
    cpath, ppath = setup(tmp_path)
    assert cli.main(["propose", ppath, "--campaign", cpath]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["accepted"] is True and out["new_runs"] == 4
    fid = out["family_id"]
    assert cli.main(["propose", ppath, "--campaign", cpath]) == 1          # already accepted
    assert json.loads(capsys.readouterr().out)["accepted"] is False
    monkeypatch.setattr(agent_api.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, b"", b""))
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: None)
    assert cli.main(["run", fid, "--campaign", cpath]) == 0
    assert json.loads(capsys.readouterr().out)["status"] in ("running", "accepted")
    assert cli.main(["results", fid, "--campaign", cpath]) == 3             # not finished: refused
    assert json.loads(capsys.readouterr().out)["refused"] == "partial_read"
    h = Harness(Campaign.load(cpath))
    fake_logs(h, fid, {"seq": 3.0, "par": 2.9})
    assert cli.main(["results", fid, "--campaign", cpath]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] is True
    assert cli.main(["space", "--campaign", cpath]) == 0
    sp = json.loads(capsys.readouterr().out)
    assert sp["gpu_hours_remaining"] == pytest.approx(100.0 - 4 * 0.01)
    assert any("par.py:parity" in c["ref"] for c in sp["components"])
    assert sum(len(v["seeds"]) for v in sp["arms_done"].values()) == 4


def test_run_queues_only_missing_pairs(tmp_path, cache_dir, monkeypatch):
    cpath, ppath = setup(tmp_path)
    h = Harness(Campaign.load(cpath))
    monkeypatch.setattr(agent_api.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, b"", b""))
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: None)
    a = h.propose(load_proposal(ppath, h.campaign))
    h.run(a.family_id)
    p2 = json.loads(open(ppath).read())
    p2["seeds"] = [0, 1, 2]
    (tmp_path / "proposals" / "p2.json").write_text(json.dumps(p2))
    b = h.propose(load_proposal(str(tmp_path / "proposals" / "p2.json"), h.campaign))
    assert b.new_runs == 2 and b.reused_runs == 4
    h.run(b.family_id)
    assert len(json.load(open(f"{h.root}/jobs.json"))) == 6
    fam, _ = h._load(b.family_id)
    h._mark(fam, "complete")                              # a status change keeps the family's cost
    assert h.ledger.latest("synth")[b.family_id].n_runs == 2
    assert h._committed_hours() == pytest.approx(6 * 0.01)


def test_single_family_campaign_closes_after_one(tmp_path, cache_dir):
    import dataclasses
    cpath, ppath = setup(tmp_path)
    h = Harness(dataclasses.replace(Campaign.load(cpath), single_family=True))
    assert h.propose(load_proposal(ppath, h.campaign)).__class__.__name__ == "Accepted"
    p2 = json.loads(open(ppath).read())
    p2["seeds"] = [0, 1, 2]
    (tmp_path / "proposals" / "p2.json").write_text(json.dumps(p2))
    out = h.propose(load_proposal(str(tmp_path / "proposals" / "p2.json"), h.campaign))
    assert agent_api.Refusal.CAMPAIGN_CLOSED in {r for r, _ in out.reasons}


def test_adopt_schedule_and_hours_by_site(tmp_path, cache_dir):
    import dataclasses
    from imprinter.spec import LogitBiasAllocation, Site
    cpath, ppath = setup(tmp_path)
    c = Campaign.load(cpath)
    sched = dataclasses.replace(c.schedule, eval_test_records=3)
    h = Harness(dataclasses.replace(c, schedule=sched, adopt_schedule=True,
                                    hours_by_site={"logit_bias": 0.05}))
    p = load_proposal(ppath, h.campaign)                  # the spec files carry the old schedule
    assert all(a.spec.schedule == sched for a in p.arms)
    corpus = p.arms[0].spec.corpus
    bias = dataclasses.replace(depth_coord(), site=Site.LOGIT_BIAS,
                               allocation=LogitBiasAllocation(form="rel", buckets=4))
    slow = dataclasses.replace(synth_spec(corpus, seq_coord(), bias), schedule=sched)
    assert h.arm_hours(slow) == 0.05 and h.arm_hours(p.arms[0].spec) == 0.01


def test_agent_code_never_runs_in_the_harness_process(tmp_path, cache_dir):
    """A family with a file: component is built (and canaried) in a subprocess, so the
    long-lived harness or driver process never imports agent code (Task 15's carry)."""
    import sys
    cpath, ppath = setup(tmp_path)
    before = {m for m in sys.modules if m.startswith("imprinter_local_")}
    h = Harness(Campaign.load(cpath))
    out = h.propose(load_proposal(ppath, h.campaign))
    assert out.__class__.__name__ == "Accepted", out
    h.space()
    assert {m for m in sys.modules if m.startswith("imprinter_local_")} == before


def test_an_unpinned_file_reference_is_refused(tmp_path, cache_dir):
    import dataclasses
    cpath, ppath = setup(tmp_path)
    h = Harness(Campaign.load(cpath))
    p = load_proposal(ppath, h.campaign)
    arms = []
    for a in p.arms:
        cs = tuple(dataclasses.replace(c, extract=dataclasses.replace(
            c.extract, fn=c.extract.fn.split("#")[0])) if (c.extract.fn or "").startswith("file:")
                   else c for c in a.spec.coordinates)
        arms.append(dataclasses.replace(a, spec=dataclasses.replace(a.spec, coordinates=cs)))
    out = h.propose(dataclasses.replace(p, arms=tuple(arms)))
    assert out.__class__.__name__ == "Refused"
    assert agent_api.Refusal.CODE_PIN in {r for r, _ in out.reasons}


def test_a_component_edited_after_propose_cannot_change_a_run(tmp_path, cache_dir, monkeypatch):
    """Training reads the values extracted from the pinned bytes (the cache key holds the
    sha256), so an edit after propose cannot change what trains; rebuilding the arm from the
    edited file is refused CODE_PIN, and so is reproduce's re-extraction."""
    import os
    from imprinter.verbs.build import build
    from imprinter.verbs.train import train
    cpath, ppath = setup(tmp_path)
    h = Harness(Campaign.load(cpath))
    out = h.propose(load_proposal(ppath, h.campaign))
    fam, _ = h._load(out.family_id)
    (tmp_path / "components" / "par.py").write_text(COORD + "\n# edited after propose\n")
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    findings = build(fam.arms["par"])
    assert [f for f in findings if f.code == "CODE_PIN" and f.level == "error"], findings
    train(fam.arms["par"], seed=0, out_dir=str(tmp_path / "r"), device="cpu")   # cached values


def test_a_file_parser_or_statistic_never_loads_in_the_harness(tmp_path, cache_dir):
    """Every reference kind -- a streaming parser and a statistic included -- goes to the child."""
    import dataclasses
    import sys
    from imprinter import resolve
    from imprinter.agent import isolate
    from imprinter.spec import InferenceMode, InferenceRule
    cpath, ppath = setup(tmp_path)
    (tmp_path / "components" / "fmt.py").write_text("from imprinter import api\nX = 1\n")
    c = Campaign.load(cpath)
    p = load_proposal(ppath, c)
    arm = [a for a in p.arms if a.name == "par"][0]
    cs = list(arm.spec.coordinates)
    cs[1] = dataclasses.replace(cs[1], at_inference=InferenceRule(InferenceMode.FROM_PREFIX,
                                                                  parser="file:components/fmt.py:X"))
    spec = dataclasses.replace(arm.spec, coordinates=tuple(cs))
    assert isolate.names_agent_code(dataclasses.replace(p, arms=(arm,)).to_family()) is True
    assert "file:components/fmt.py:X" in agent_api._file_refs(spec)
    from imprinter.agent.proposal_io import pin_spec
    assert "#sha256=" in pin_spec(spec, str(tmp_path)).coordinates[1].at_inference.parser
    before = {m for m in sys.modules if m.startswith("imprinter_local_")}
    unpinned = dataclasses.replace(p, arms=tuple(dataclasses.replace(a, spec=spec) if a.name == "par"
                                                 else a for a in p.arms))
    out = Harness(c).propose(unpinned)
    assert agent_api.Refusal.CODE_PIN in {r for r, _ in out.reasons}
    stat = resolve.canonical("file:components/fmt.py:X", str(tmp_path))
    # Its own run root. Swapping a campaign's allowed_statistics is exactly what the terms pin
    # refuses -- the scorer boundary means an agent must not supply the statistic that judges
    # it -- so a campaign that permits a different statistic is a different campaign, not an
    # edit of this one, and sharing the root here would (rightly) be refused.
    h = Harness(dataclasses.replace(c, allowed_statistics=(stat,),
                                    root=str(tmp_path / "runs-stat")))
    q = dataclasses.replace(p, contrasts=tuple(dataclasses.replace(x, stat=stat) for x in p.contrasts))
    h.propose(q)                                    # refused in the child (X is no statistic)
    assert {m for m in sys.modules if m.startswith("imprinter_local_")} == before


def test_the_queue_is_no_descendant_of_the_command_that_starts_it(tmp_path):
    """An agent's shell tool may kill a timed-out command's whole process tree; the queue (and
    its training jobs) must survive that, so it is started detached and adopted by init."""
    import os
    import time
    from imprinter.agent.api import Harness
    from imprinter.campaign import Campaign
    from tests.refs import GEOM, SCHED, make_synthetic
    corpus = make_synthetic(tmp_path / "data")
    c = Campaign("synth", str(tmp_path / "runs"), corpus, GEOM, SCHED, 100.0, 0.01, (0, 1), {"declared": 0.01},
                 device="cpu")
    os.makedirs(c.root)
    import json as _json
    with open(os.path.join(c.root, "jobs.json"), "w") as f:
        _json.dump([{"name": "j", "cmd": "sleep 5", "log": str(tmp_path / "j.log")}], f)
    h = Harness(c)
    h._device_kind = "cpu"
    h._ensure_queue()
    pid = int(open(os.path.join(c.root, "queue.pid")).read())
    try:
        time.sleep(1)
        ppid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])   # still running
        assert ppid != os.getpid()                     # not a child of the starting process
        assert open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[3] == str(pid)   # own session
    finally:
        try:
            os.kill(pid, 15)
        except ProcessLookupError:
            pass
