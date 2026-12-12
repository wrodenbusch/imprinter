# tests/test_decode.py
"""Greedy free-running recovery over a trained checkpoint; refuses a coordinate that would have
to be recomputed from generated tokens."""
import dataclasses
import json

import pytest

from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            Provenance, RotaryAllocation, Site, Spec)
from imprinter.verbs.build import build
from imprinter.verbs.decode import greedy_recovery
from imprinter.verbs.train import train
from tests.refs import GEOM, SCHED, depth_coord, make_fields, make_synthetic, seq_coord, synth_spec


def test_greedy_recovery_runs(tmp_path, cache_dir):
    dih = Coordinate("dih", ExtractorRef("field", params={"name": "dihedral", "shift": 1}),
                     Kind.CYCLIC, Site.ROTARY,
                     RotaryAllocation(2, spectrum="harmonic", harmonics=(1, 2), presence=False),
                     Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2)
    spec = Spec(make_fields(tmp_path), GEOM, dataclasses.replace(SCHED, keep_checkpoints="best",
                                                                 eval_test_records=4),
                (seq_coord(), dih), name="p")
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu")
    rep = greedy_recovery(spec, str(out), split="test", device="cpu")
    assert rep["records"] == 4 and 0.0 <= rep["mean"] <= 1.0 and 0.0 <= rep["median"] <= 1.0
    assert rep["first_step_agreement"] == 1.0 and rep["checkpoint"] == "ckpt_best.pt"
    assert json.load(open(out / "decode_test.json"))["mean"] == rep["mean"]


def test_refuses_a_coordinate_recomputed_from_generated_tokens(tmp_path):
    d = dataclasses.replace(depth_coord(), at_inference=InferenceRule(InferenceMode.FROM_PREFIX, parser="ast_stream"))
    spec = synth_spec(make_synthetic(tmp_path), seq_coord(), d)
    with pytest.raises(ValueError, match="recomputed"):
        greedy_recovery(spec, str(tmp_path), device="cpu")


def test_decodes_the_best_validation_step_when_every_checkpoint_is_kept(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    spec = dataclasses.replace(spec, schedule=dataclasses.replace(spec.schedule, eval_interval=1))
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu")
    vals = [(r["val_nats_tok"], r["step"]) for r in map(json.loads, open(out / "train.jsonl"))
            if "val_nats_tok" in r and r["step"] != 0]
    rep = greedy_recovery(spec, str(out), split="val", device="cpu", limit=3)
    assert rep["step"] == min(vals)[1] and rep["checkpoint"] == f"ckpt_{min(vals)[1]}.pt"
    assert rep["first_step_agreement"] == 1.0


def test_a_test_blind_run_is_never_decoded_on_test(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    spec = dataclasses.replace(spec, schedule=dataclasses.replace(spec.schedule, eval_test_records=0))
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu")
    with pytest.raises(ValueError, match="test-blind"):
        greedy_recovery(spec, str(out), split="test", device="cpu")
    rep = greedy_recovery(None, str(out), split="val", device="cpu", limit=3)   # spec from the run
    assert rep["slicing_agreement"] == 1.0 and rep["first_step_agreement"] == 1.0
