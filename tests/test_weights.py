# tests/test_weights.py
"""A run's best checkpoint exported as safetensors plus config.json: no pickle in the file, loaded
back without torch.load, and the same logits as the checkpointed model."""
import json
import os
import struct
import zipfile

import pytest
import torch

pytest.importorskip("safetensors")
from imprinter import weights
from imprinter.model import build
from imprinter.pack import ImprintedPack
from imprinter.verbs.build import build as build_arm
from imprinter.verbs.train import train
from tests.refs import make_synthetic, seq_coord, depth_coord, synth_spec


def test_export_is_weights_only_and_loads_without_pickle(tmp_path, monkeypatch):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord(), depth_coord())
    assert not [f for f in build_arm(spec) if f.level == "error"]
    run = tmp_path / "run"
    train(spec, seed=0, out_dir=str(run), device="cpu")
    out = weights.export_weights(str(run), str(tmp_path / "w"))
    st = out["safetensors"]
    assert not zipfile.is_zipfile(st)                                   # torch pickles are zips
    with open(st, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    assert header["__metadata__"]["format"] == weights.FORMAT
    assert json.loads(header["__metadata__"]["spec"]) == json.loads(spec.to_json())
    cfg = json.load(open(out["config"]))
    assert cfg["arm_id"] == spec.arm_id() and cfg["backbone"] == "imprinter.model:gpt"
    assert cfg["checkpoint"] in ("ckpt_best.pt", f"ckpt_{cfg['step']}.pt") and set(os.listdir(tmp_path / "w")) == \
        {"model.safetensors", "config.json"}

    ck = torch.load(run / cfg["checkpoint"], map_location="cpu", weights_only=False)
    ref = build(spec)
    ref.load_state_dict(ck["model"])
    monkeypatch.setattr(torch, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("pickle")))
    spec2, m = weights.load_weights(st)
    assert spec2 == spec
    X, Y, P, _, _ = ImprintedPack.for_spec(spec).get_batch_records([0, 1], torch.device("cpu"))
    ref.eval(), m.eval()
    with torch.no_grad():
        assert torch.equal(ref(X, Y, pos=P)[0], m(X, Y, pos=P)[0])


def test_cli_weights_prints_the_export(tmp_path, capsys):
    from imprinter.cli import main
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    assert not [f for f in build_arm(spec) if f.level == "error"]
    run = tmp_path / "run"
    train(spec, seed=0, out_dir=str(run), device="cpu")
    assert main(["weights", str(run), "--out", str(tmp_path / "w")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sha256"].startswith("sha256:") and os.path.exists(out["safetensors"])


def test_load_refuses_a_foreign_safetensors(tmp_path):
    from safetensors.torch import save_file
    p = tmp_path / "x.safetensors"
    save_file({"w": torch.zeros(2)}, str(p), metadata={"format": "other"})
    with pytest.raises(ValueError, match="not an imprinter weights file"):
        weights.load_weights(str(p))


def _run(tmp_path, keep, sub="run"):
    import dataclasses
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    spec = dataclasses.replace(spec, schedule=dataclasses.replace(
        spec.schedule, keep_checkpoints=keep, eval_interval=1))
    assert not [f for f in build_arm(spec) if f.level == "error"]
    run = tmp_path / sub
    train(spec, seed=0, out_dir=str(run), device="cpu")
    vals = [(json.loads(l)["val_nats_tok"], json.loads(l)["step"]) for l in open(run / "train.jsonl")
            if '"val_nats_tok"' in l and json.loads(l)["step"] != 0]
    return spec, run, min(vals)[1]


@pytest.mark.parametrize("keep,name", [("best", "ckpt_best.pt"), ("all", None)])
def test_the_export_is_the_best_validation_step(tmp_path, keep, name):
    spec, run, best = _run(tmp_path, keep)
    out = weights.export_weights(str(run), str(tmp_path / "w"))
    assert out["step"] == best and out["checkpoint"] == (name or f"ckpt_{best}.pt")
    assert json.load(open(out["config"]))["step"] == best


def test_an_output_directory_in_use_is_refused(tmp_path):
    spec, run, _ = _run(tmp_path, "best")
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "stale.json").write_text("{}")
    with pytest.raises(FileExistsError):
        weights.export_weights(str(run), str(tmp_path / "w"))


def test_a_sourced_corpus_travels_without_local_paths(tmp_path, monkeypatch):
    import dataclasses
    from imprinter import share
    spec, run, _ = _run(tmp_path, "best")
    files = share.data_files(spec.corpus)
    hub = dataclasses.replace(spec.corpus, source="hf://datasets/o/n@" + "0" * 40,
                              source_files=dict(files), files=dict(files))
    sourced = dataclasses.replace(spec, corpus=hub)
    ck = torch.load(run / "ckpt_best.pt", map_location="cpu", weights_only=False)
    ck["spec"] = sourced.to_json()
    torch.save(ck, run / "ckpt_best.pt")
    out = weights.export_weights(str(run), str(tmp_path / "w"))
    from imprinter.publish import scan
    assert scan(str(tmp_path / "w")) == []
    assert str(tmp_path) not in open(out["config"]).read()
    spec2, _ = weights.load_weights(out["safetensors"])
    assert spec2.arm_id() == sourced.arm_id() and spec2.corpus.pack == ""


def test_a_moved_arm_id_is_refused(tmp_path):
    from safetensors.torch import save_file
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    p = tmp_path / "x.safetensors"
    save_file({"w": torch.zeros(2)}, str(p), metadata={"format": weights.FORMAT,
                                                        "spec": spec.to_json(), "arm_id": "0" * 16})
    with pytest.raises(ValueError, match="ids differ"):
        weights.load_weights(str(p))


def test_selection_follows_the_scores_reader(tmp_path):
    """A tie, a step-0 minimum and a non-consecutive re-log of a step (a resume): the same step
    stats.paired selects."""
    run = tmp_path / "r"
    run.mkdir()
    lines = [(0, 1.0), (2, 2.0), (4, 2.0), (6, 3.0), (2, 2.5), (8, 2.2)]   # step 2 re-logged at 2.5
    (run / "train.jsonl").write_text("".join(json.dumps({"step": s, "val_nats_tok": v}) + "\n"
                                             for s, v in lines))
    for n in (2, 4, 8):
        (run / f"ckpt_{n}.pt").write_bytes(b"")
    assert weights.selected_checkpoint(str(run)) == ("ckpt_4.pt", 4)
