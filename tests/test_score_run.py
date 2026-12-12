"""score() over real topos logs (C4), and run/status/results over a faked queue."""
import json
import os

import pytest

from imprinter.agent.api import Accepted, Harness, HarnessRefusal, Refusal
from imprinter.spec import Spec
from imprinter.stats.family import Contrast, Family, Floor, Hypothesis
from imprinter.stats.paired import read_arm
from imprinter.stats.score import PartialRead, score
from tests.refs import M1, TOPOS_RUNS
from tests.test_api_propose import harness, proposal
from tests.refs import depth_coord, seq_coord, synth_spec

PRED = "mean('depth vs seq') < 0 and q('depth vs seq') < 0.05"


def m1_family():
    arms = {a: Spec.from_json(open(f"{M1}/{a}.json").read()) for a in ("seq", "depth")}
    return Family("m1-py-depth", Hypothesis("depth helps on Python", PRED), arms,
                  (Contrast("depth", "seq", label="depth vs seq"),), (0, 1, 2, 3, 4),
                  Floor("pooled:py", 0.002035))


@pytest.mark.topos
def test_C4_topos_logs_rescored():
    fam = m1_family()
    dirs = {"depth": {s: f"{TOPOS_RUNS}/depth_s{s}" for s in fam.seeds},
            "seq": {s: f"{TOPOS_RUNS}/rope_seq_s{s}" for s in fam.seeds}}
    rep = score(fam, dirs)
    r = rep.rows[0]
    assert abs(r.result.mean + 0.0076304) < 1e-6 and r.result.n == 5 and r.result.won == 5
    assert abs(r.result.p - 0.0011) < 1e-4 and abs(r.mde - 0.002527) < 1e-5
    assert not r.below_resolution and rep.verdict is True and rep.flags == []


def fake_logs(h, fid, finals):
    """Write what a finished queue leaves behind: train.jsonl per run and a done state."""
    fam, _ = h._load(fid)
    state = {}
    for name, spec in fam.arms.items():
        for s in fam.seeds:
            out = h._run_dir(spec.arm_id(), s)
            os.makedirs(out, exist_ok=True)
            v = finals[name] + 0.001 * s
            with open(f"{out}/train.jsonl", "w") as f:
                f.write(json.dumps({"step": 0, "val_nats_tok": 4.0}) + "\n")
                f.write(json.dumps({"step": spec.schedule.max_iters, "val_nats_tok": v}) + "\n")
            state[f"{spec.arm_id()}_s{s}"] = {"status": "done"}
    json.dump(state, open(f"{h.root}/jobs.json.state.json", "w"))


def test_status_and_results_over_a_finished_queue(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}, seeds=(0, 1, 2)))
    assert isinstance(out, Accepted)
    with pytest.raises(HarnessRefusal) as e:
        h.results(out.family_id)
    assert e.value.code is Refusal.PARTIAL_READ
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    assert h.status(out.family_id).status == "complete"
    rep = h.results(out.family_id)
    assert rep.verdict is True and rep.ledger_position["k"] == 1
    assert h.ledger.latest("synth")[out.family_id].status == "complete"


def test_partial_read_is_non_reportable(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}, seeds=(0, 1, 2)))
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    fam, _ = h._load(out.family_id)
    d = h._run_dir(fam.arms["seq"].arm_id(), 2)
    os.remove(f"{d}/train.jsonl")                      # seed 2 of seq never landed
    json.dump({}, open(f"{h.root}/jobs.json.state.json", "w"))
    with pytest.raises(PartialRead):
        score(fam, {n: {s: h._run_dir(sp.arm_id(), s) for s in fam.seeds}
                    for n, sp in fam.arms.items()})
    rep = h.results(out.family_id, partial=True)
    assert rep.verdict is None and rep.partial and "PARTIAL" in rep.flags
    assert rep.rows[0].result.n == 2


def test_resume_duplicates_do_not_count(tmp_path):
    p = tmp_path / "train.jsonl"
    rows = [{"header": {"x": 1}}, {"step": 0, "val_nats_tok": 5.0},
            {"step": 100, "val_nats_tok": 4.0}, {"step": 100, "val_nats_tok": 4.0},
            {"step": 150, "loss": 3.9}, {"step": 200, "val_nats_tok": 3.0}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    run = read_arm({0: str(tmp_path)})[0]
    assert run.n_milestones == 3 and run.final == 3.0 and run.last_step == 200
    assert run.curve == ((0, 5.0), (100, 4.0), (200, 3.0))


def test_run_enqueues_jobs_without_launching(tmp_path, cache_dir, monkeypatch):
    import subprocess
    from imprinter.agent import api
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}, seeds=(0, 1)))
    started = []
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: started.append(1))
    st = h.run(out.family_id)
    jobs = json.load(open(f"{h.root}/jobs.json"))
    assert len(jobs) == 4 and started and st.status in ("running", "accepted")
    assert all("--max_iters=" in j["cmd"] for j in jobs)
    assert h.ledger.latest("synth")[out.family_id].status == "running"
    with pytest.raises(ValueError):                     # the same names cannot be queued twice
        from imprinter.queue.add_jobs import append
        append(f"{h.root}/jobs.json", jobs[:1])


def test_run_refuses_without_the_device(tmp_path, cache_dir, monkeypatch):
    import dataclasses
    from imprinter import machine
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    h.campaign = dataclasses.replace(h.campaign, device="cuda")
    monkeypatch.setattr(machine, "available", lambda k: k == "cpu")
    with pytest.raises(HarnessRefusal) as e:
        h.run(out.family_id)
    assert e.value.code is Refusal.DEVICE_UNAVAILABLE
    assert not os.path.exists(f"{h.root}/jobs.json")


def test_job_env_pins_card_and_pci_order():
    from imprinter.queue.env import job_env
    e = job_env(4, base={"PATH": "/x"}, kind="cuda")
    assert e["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and e["CUDA_VISIBLE_DEVICES"] == "4"
    assert e["OMP_NUM_THREADS"] == "8" and e["PATH"] == "/x"
    import inspect
    from imprinter.queue import runqueue
    assert "job_env(card, kind=kind)" in inspect.getsource(runqueue)      # the launch path uses it


def test_partial_read_with_nothing_finished_is_a_refusal(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}, seeds=(0, 1)))
    fam, _ = h._load(out.family_id)
    for spec in fam.arms.values():
        for s in fam.seeds:
            d = h._run_dir(spec.arm_id(), s)
            os.makedirs(d)
            open(f"{d}/train.jsonl", "w").write(json.dumps({"step": 0, "val_nats_tok": 4.0}) + "\n")
    with pytest.raises(HarnessRefusal) as e:
        h.results(out.family_id, partial=True)
    assert e.value.code is Refusal.PARTIAL_READ and "has reached step" in e.value.message


def test_job_command_parses_with_the_cli(tmp_path, cache_dir, monkeypatch):
    """The command run() queues, and the retry suffix runqueue appends, must parse under cli.py:
    cli.main is driven with train() replaced by a recorder, so argparse is the real one."""
    import shlex
    import subprocess
    from imprinter import cli
    from imprinter.agent import api
    from imprinter.verbs import train as train_mod
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}, seeds=(0, 1)))
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: None)
    h.run(out.family_id)
    calls = []
    monkeypatch.setattr(train_mod, "train", lambda spec, **kw: calls.append(kw))
    jobs = json.load(open(f"{h.root}/jobs.json"))
    assert len(jobs) == 4
    for j in jobs:
        for suffix, resume in (("", False), (" --init_from=resume", True)):
            toks = shlex.split(j["cmd"] + suffix)
            assert toks[1:4] == ["-m", "imprinter.cli", "train"]
            assert cli.main(toks[3:]) == 0
            kw = calls[-1]
            assert kw["resume"] is resume and kw["out_dir"] == j["out"] and kw["max_iters_guard"] is not None
    assert len(calls) == 8


def test_run_resolves_auto_once_for_the_jobs_and_the_queue(tmp_path, cache_dir, monkeypatch):
    """"auto" becomes a concrete kind in the harness, so a job that later finds no such device
    fails loudly rather than quietly training on the CPU."""
    from imprinter import machine
    from imprinter.agent import api
    h, corpus = harness(tmp_path)
    assert h.campaign.device == "auto"
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    monkeypatch.setattr(machine, "available", lambda k: k == "cpu")
    real_queue = Harness._ensure_queue
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: None)
    h.run(out.family_id)
    cmds = [j["cmd"] for j in json.load(open(f"{h.root}/jobs.json"))]
    assert cmds and all("--device cpu " in c and "--device auto" not in c for c in cmds)
    argv = []

    class P:
        pid, returncode = 0, 0

        def __init__(self, a, **_):
            argv.extend(a)

        def communicate(self, timeout=None):      # the detached launcher prints the queue's pid
            return "4242\n", ""
    monkeypatch.setattr(api.subprocess, "Popen", P)
    real_queue(h)                                     # the queue is started with the same kind
    assert argv[argv.index("--device") + 1] == "cpu"


def _with_headers(h, fid, env_of):
    fam, _ = h._load(fid)
    for name, spec in fam.arms.items():
        for s in fam.seeds:
            p = f"{h._run_dir(spec.arm_id(), s)}/train.jsonl"
            body = open(p).read()
            device, prec = env_of(name, s)
            open(p, "w").write(json.dumps({"header": {"device": device, "precision": prec}}) + "\n" + body)


def test_a_family_trained_in_mixed_precision_is_refused(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}, seeds=(0, 1, 2)))
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    _with_headers(h, out.family_id, lambda n, s: ("cuda", "fp32" if (n, s) == ("depth", 2) else "bf16"))
    with pytest.raises(HarnessRefusal) as e:
        h.results(out.family_id)
    assert e.value.code is Refusal.FAMILY_MIXED_ENV and "depth/s2" in e.value.message


def test_a_family_trained_alike_scores(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}, seeds=(0, 1, 2)))
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    _with_headers(h, out.family_id, lambda n, s: ("cuda", "bf16"))
    assert h.results(out.family_id).rows
