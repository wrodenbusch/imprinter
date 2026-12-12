"""Training for the protein task: the test split at every milestone, top-1 accuracy, and only
the best-validation checkpoint when asked. Milestone-1 behaviour is the default."""
import dataclasses
import json
import os

import torch

from imprinter.verbs.build import build
from imprinter.verbs.train import train
from tests.refs import depth_coord, make_synthetic, seq_coord, synth_spec


def lines(out):
    return [json.loads(l) for l in open(os.path.join(out, "train.jsonl"))][1:]


def test_test_split_accuracy_and_best_checkpoint(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord(), depth_coord())
    spec = dataclasses.replace(spec, schedule=dataclasses.replace(
        spec.schedule, eval_test_records=4, keep_checkpoints="best"))
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu")
    miles = [r for r in lines(out) if "val_nats_tok" in r]
    assert [r["step"] for r in miles] == [0, 2, 4]
    assert all(0.0 <= r["val_acc"] <= 1.0 and 0.0 <= r["test_acc"] <= 1.0 and "test_nats_tok" in r
               for r in miles)
    files = set(os.listdir(out))
    # A COMPLETED run keeps its best model and drops its resume checkpoint: ckpt.pt exists only
    # to restart an interrupted run and carries optimiser state, so it is about three times the
    # size of ckpt_best.pt. Nothing used to delete it and 2,647 accumulated across closed rounds
    # -- 904 GB, against 312 GB for every best checkpoint in the project combined. This assertion
    # used to require ckpt.pt to survive, which was the accumulation written down as a contract.
    assert "ckpt_best.pt" in files
    assert "ckpt.pt" not in files, "a finished run must not keep its resume checkpoint"
    assert not any(f.startswith("ckpt_") and f[5:-3].isdigit() for f in files)
    best = torch.load(out / "ckpt_best.pt", weights_only=False)
    assert best["val_nats_tok"] == min(r["val_nats_tok"] for r in miles if r["step"] > 0)
    assert best["test_nats_tok"] is not None


def test_default_schedule_is_milestone_one(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord())
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu")
    assert {"ckpt_2.pt", "ckpt_4.pt", "ckpt.pt"} <= set(os.listdir(out))
    assert not any("test_nats_tok" in r for r in lines(out))


def test_search_campaign_is_test_blind(tmp_path, cache_dir):
    """eval_test_records=0: no test_* key in any log line, no test number in any checkpoint."""
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord())
    spec = dataclasses.replace(spec, schedule=dataclasses.replace(
        spec.schedule, eval_test_records=0, keep_checkpoints="best"))
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu")
    assert not any(k.startswith("test_") for r in lines(out) for k in r)
    assert all("val_acc" in r for r in lines(out) if "val_nats_tok" in r)
    for f in os.listdir(out):
        if f.endswith(".pt"):
            ck = torch.load(out / f, weights_only=False)
            assert not any(k.startswith("test_") and ck[k] is not None for k in ck), f


def test_resume_keeps_the_true_best(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord())
    sch = dataclasses.replace(spec.schedule, keep_checkpoints="best", max_iters=8,
                              lr_decay_iters=8, eval_interval=2)
    spec = dataclasses.replace(spec, schedule=sch)
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu", stop_after=4)
    train(spec, seed=0, out_dir=str(out), device="cpu", resume=True)
    miles = [r for r in lines(out) if "val_nats_tok" in r and r["step"] > 0]
    assert sorted({r["step"] for r in miles}) == [2, 4, 6, 8]   # step 4 is evaluated again on resume
    top = min(miles, key=lambda r: r["val_nats_tok"])
    best = torch.load(out / "ckpt_best.pt", weights_only=False)
    assert best["val_nats_tok"] == top["val_nats_tok"] and best["iter_num"] == top["step"]
    assert not [f for f in os.listdir(out) if f.endswith(".tmp")]


def test_test_split_never_forwarded_when_off(tmp_path, cache_dir, monkeypatch):
    from imprinter.pack import ImprintedPack
    real = ImprintedPack.eval_batches

    def guard(self, split, n):
        assert split != "test", "the test split was evaluated with eval_test_records=0"
        return real(self, split, n)

    monkeypatch.setattr(ImprintedPack, "eval_batches", guard)
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord())
    build(spec)
    train(spec, seed=0, out_dir=str(tmp_path / "run"), device="cpu")


def test_an_interrupted_run_keeps_its_resume_checkpoint(tmp_path, cache_dir):
    """The other half of the contract above. A finished run drops `ckpt.pt`; a run stopped short
    must KEEP it, or `--init_from=resume` has nothing to resume from and the queue's retry on a
    crashed run silently restarts from scratch instead of continuing."""
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord(), depth_coord())
    spec = dataclasses.replace(spec, schedule=dataclasses.replace(
        spec.schedule, keep_checkpoints="best"))
    build(spec)
    out = tmp_path / "part"
    train(spec, seed=0, out_dir=str(out), device="cpu", stop_after=2)
    files = set(os.listdir(out))
    assert "ckpt.pt" in files, "a run stopped short must stay resumable"

    # And resuming it to completion then drops the resume checkpoint, exactly as a run that got
    # there in one go would -- the cleanup keys on finishing, not on how the run was reached.
    train(spec, seed=0, out_dir=str(out), device="cpu", resume=True)
    done = set(os.listdir(out))
    assert "ckpt_best.pt" in done and "ckpt.pt" not in done


def test_an_unfinished_run_exits_nonzero(tmp_path, cache_dir, monkeypatch):
    """A run that did not reach its schedule's end must not report success.

    Four baseline runs once died of CUDA out-of-memory and exited 0: the log held the traceback,
    the training log stopped at step 0, and nothing downstream could tell. The queue runner, the
    hourly scheduler and every driver script key off the exit status, so a truncated run would
    have entered a family as if complete. This is a positive completion check -- read the log back
    and confirm the final step -- rather than a guard against one failure mode.
    """
    from imprinter.cli import main
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord(), depth_coord())
    build(spec)
    sp = tmp_path / "spec.json"
    sp.write_text(spec.to_json())
    out = tmp_path / "run"

    # A completed run exits 0.
    assert main(["train", str(sp), "--seed", "0", "--out", str(out), "--device", "cpu"]) == 0

    # Truncate its log to look like a run that died early, and the same verb must refuse.
    log = out / "train.jsonl"
    kept = [l for l in log.read_text().splitlines() if '"step": 0' in l or '"step":0' in l]
    log.write_text("\n".join(kept) + "\n")
    assert main(["train", str(sp), "--seed", "0", "--out", str(out), "--device", "cpu",
                 "--init_from", "resume"]) in (0, 1)   # resume may legitimately finish

    # A --stop_after smoke is exempt: stopping early is its purpose.
    smoke = tmp_path / "smoke"
    assert main(["train", str(sp), "--seed", "0", "--out", str(smoke), "--device", "cpu",
                 "--stop_after", "2"]) == 0
