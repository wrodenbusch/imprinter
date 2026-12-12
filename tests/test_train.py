"""train(): logs in topos's shape, resumes exactly, matches topos's LR schedule and step 0."""
import json
import math

import pytest

from imprinter.spec import Spec
from imprinter.verbs.build import build
from imprinter.verbs.train import get_lr, train
from tests.refs import M1, depth_coord, make_synthetic, seq_coord, synth_spec


def vals(out):
    return {r["step"]: r["val_nats_tok"] for r in map(json.loads, open(f"{out}/train.jsonl"))
            if "val_nats_tok" in r}


def test_lr_matches_topos_log():
    s = Spec.from_json(open(f"{M1}/depth.json").read()).schedule
    assert abs(get_lr(0, s) - 5.333333333333333e-06) < 1e-18      # depth_s0 train.jsonl line 1
    assert abs(get_lr(11200, s) - 0.00012) < 1e-15


def test_train_cpu_and_exact_resume(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord(), depth_coord())
    build(spec)
    a, b = tmp_path / "a", tmp_path / "b"
    train(spec, seed=0, out_dir=str(a), device="cpu")
    head = json.loads(open(a / "train.jsonl").readline())["header"]
    assert head["arm_id"] == spec.arm_id() and head["imprint"]["rotated_planes_max"] == 6
    va = vals(a)
    assert sorted(va) == [0, 2, 4] and all(math.isfinite(v) for v in va.values())
    train(spec, seed=0, out_dir=str(b), device="cpu", stop_after=2)
    train(spec, seed=0, out_dir=str(b), device="cpu", resume=True)
    assert abs(vals(b)[4] - va[4]) < 1e-6


def test_max_iters_guard(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord())
    with pytest.raises(SystemExit):
        train(spec, seed=0, out_dir=str(tmp_path / "o"), device="cpu", max_iters_guard=99)


@pytest.mark.gpu
@pytest.mark.topos
@pytest.mark.parametrize("arm,want", [("depth", 10.410768212118949), ("seq", 10.410732648258126)])
def test_B_step0_val_equals_topos(arm, want, tmp_path, py_built):
    spec = Spec.from_json(open(f"{M1}/{arm}.json").read())
    train(spec, seed=0, out_dir=str(tmp_path / arm), device="auto", stop_after=0)
    assert abs(vals(tmp_path / arm)[0] - want) < 1e-4
    head = json.loads(open(tmp_path / arm / "train.jsonl").readline())["header"]
    assert (head["device"], head["precision"], head["backbone"]) == ("cuda", "bf16", "imprinter.model:gpt")


def test_resume_restores_generator_from_device_checkpoint(tmp_path, cache_dir, monkeypatch):
    """map_location=cuda puts gen_state on the device; set_state rejects that unless it is
    copied back. Simulate with a stand-in that only yields a real CPU tensor via .cpu()."""
    import torch
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord(), depth_coord())
    build(spec)
    b = tmp_path / "b"
    train(spec, seed=0, out_dir=str(b), device="cpu", stop_after=2)

    class OffDevice:
        def __init__(self, t):
            self.t = t

        def cpu(self):
            return self.t

    real_load = torch.load

    def fake_load(*a, **k):
        ck = real_load(*a, **k)
        ck["gen_state"] = OffDevice(ck["gen_state"])
        return ck

    monkeypatch.setattr(torch, "load", fake_load)
    train(spec, seed=0, out_dir=str(b), device="cpu", resume=True)
    assert 4 in vals(b)


def test_resume_refuses_a_different_precision(tmp_path, cache_dir):
    """A run never changes precision half-way: the checkpoint (or, for an older checkpoint, the
    log header) says what it trained in, and resuming in anything else is refused."""
    import torch
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord())
    build(spec)
    b = tmp_path / "b"
    train(spec, seed=0, out_dir=str(b), device="cpu", stop_after=2)
    head = json.loads(open(b / "train.jsonl").readline())["header"]
    assert (head["device"], head["precision"]) == ("cpu", "fp32")
    ck = torch.load(b / "ckpt.pt", weights_only=False)
    assert ck["precision"] == "fp32"
    ck["precision"] = "bf16"
    torch.save(ck, b / "ckpt.pt")
    with pytest.raises(SystemExit, match="trained in bf16"):
        train(spec, seed=0, out_dir=str(b), device="cpu", resume=True)
    del ck["precision"]                                    # an older checkpoint: the header decides
    torch.save(ck, b / "ckpt.pt")
    lines = open(b / "train.jsonl").read().splitlines()
    head["precision"] = "fp16"
    (b / "train.jsonl").write_text("\n".join([json.dumps({"header": head})] + lines[1:]) + "\n")
    with pytest.raises(SystemExit, match="trained in fp16"):
        train(spec, seed=0, out_dir=str(b), device="cpu", resume=True)


def test_an_arm_with_nothing_to_train_still_runs(tmp_path, cache_dir, monkeypatch):
    """A frozen backbone carrying a FIXED coordinate trains literally nothing, and that is the
    configuration that makes a frozen result interpretable rather than an adapter in disguise.

    ``loss.backward()`` raises "element 0 of tensors does not require grad" when no parameter
    requires one. A round-four frozen campaign lost 4.5 declared GPU-hours to that crash and had
    to fake a trainable scalar multiplied by zero to work around it. The forward pass, the
    evaluation and the logging are all still wanted; only the gradient machinery is skippable.
    """
    import imprinter.model as M
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord(), depth_coord())
    build(spec)
    real = M.build

    def frozen(sp):
        m = real(sp)
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    monkeypatch.setattr(M, "build", frozen)      # train imports it inside the function
    out = tmp_path / "frozen"
    train(spec, seed=0, out_dir=str(out), device="cpu", stop_after=2)   # must not raise
    rows = [json.loads(l) for l in open(out / "train.jsonl")]
    assert any("val_nats_tok" in r for r in rows), "the evaluation pass must still run"
    losses = [r["loss"] for r in rows if "loss" in r]
    assert losses and all(math.isfinite(v) for v in losses)
    # nothing trained, so the loss must not have moved between identical steps
    assert len(set(round(v, 10) for v in losses)) == 1 or len(losses) == 1
