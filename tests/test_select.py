"""Validation chooses the step; the reported metric is read there (morphe paired_select.py)."""
import dataclasses
import json
import os

import pytest

from imprinter.stats.family import Contrast, Family, Floor, Hypothesis
from imprinter.stats.paired import MissingMetric, read_arm, read_arm_selected
from imprinter.stats.score import PartialRead, score
from tests.refs import SCHED, depth_coord, make_synthetic, seq_coord, synth_spec


def write(d, rows):
    d.mkdir(parents=True)
    (d / "train.jsonl").write_text("\n".join(json.dumps(r) for r in [{"header": {}}] + rows) + "\n")


def curve(val, test):
    return [{"step": s, "val_nats_tok": v, "test_nats_tok": t} for s, v, t in zip((0, 2, 4), val, test)]


def test_selected_step_and_value(tmp_path):
    write(tmp_path / "a", curve((5.0, 3.0, 3.5), (5.1, 2.9, 3.4)))
    run = read_arm_selected({0: str(tmp_path / "a")}, "test_nats_tok")[0]
    assert (run.selected_step, run.final, run.best, run.last_step) == (2, 2.9, 2.9, 4)
    assert read_arm_selected({0: str(tmp_path / "a")}, "val_nats_tok")[0].final == 3.0


def test_ties_and_milestones_without_the_metric(tmp_path):
    write(tmp_path / "t", curve((5.0, 3.0, 3.0), (5.0, 2.5, 2.0)))
    assert read_arm_selected({0: str(tmp_path / "t")}, "test_nats_tok")[0].selected_step == 2
    write(tmp_path / "m", [{"step": 0, "val_nats_tok": 5.0, "test_nats_tok": 5.0},
                           {"step": 2, "val_nats_tok": 2.0},
                           {"step": 4, "val_nats_tok": 3.0, "test_nats_tok": 2.4}])
    run = read_arm_selected({0: str(tmp_path / "m")}, "test_nats_tok")[0]
    assert run.selected_step == 4 and run.final == 2.4 and run.last_step == 4


def test_selection_never_consults_the_reported_metric(tmp_path):
    # test is lowest at step 4, but validation is lowest at step 2: step 2 is reported.
    write(tmp_path / "a", curve((5.0, 3.0, 3.1), (5.0, 2.9, 1.0)))
    run = read_arm_selected({0: str(tmp_path / "a")}, "test_nats_tok")[0]
    assert run.selected_step == 2 and run.final == 2.9


def test_step_zero_is_never_selected(tmp_path):
    # The untrained model has the lowest validation here; it is excluded from selection.
    write(tmp_path / "a", curve((1.0, 3.0, 3.5), (1.0, 2.9, 3.4)))
    run = read_arm_selected({0: str(tmp_path / "a")}, "test_nats_tok")[0]
    assert run.selected_step == 2 and run.final == 2.9
    assert all(s != 0 for s, _ in run.curve)
    # A live run that has logged only step 0 has nothing to select yet: it is absent, not an error.
    write(tmp_path / "z", curve((5.0,), (5.0,)))
    assert read_arm_selected({0: str(tmp_path / "z")}, "test_nats_tok") == {}


def test_resume_relogged_step_keeps_the_last_value(tmp_path):
    write(tmp_path / "r", curve((5.0, 3.0, 3.5), (5.0, 2.9, 3.4))
          + [{"step": 4, "val_nats_tok": 2.0, "test_nats_tok": 2.2}])
    run = read_arm_selected({0: str(tmp_path / "r")}, "test_nats_tok")[0]
    assert run.selected_step == 4 and run.final == 2.2 and run.n_milestones == 2


def test_missing_test_metric_raises_never_falls_back_to_validation(tmp_path):
    write(tmp_path / "v", [{"step": s, "val_nats_tok": v} for s, v in ((0, 5.0), (2, 3.0), (4, 2.9))])
    with pytest.raises(MissingMetric, match="test_nats_tok"):
        read_arm_selected({0: str(tmp_path / "v")}, "test_nats_tok")


def _family(corpus, at, max_iters=4, metric="test_nats_tok"):
    sched = dataclasses.replace(SCHED, max_iters=max_iters, lr_decay_iters=max_iters)
    arms = {"seq": dataclasses.replace(synth_spec(corpus, seq_coord()), schedule=sched),
            "depth": dataclasses.replace(synth_spec(corpus, seq_coord(), depth_coord()), schedule=sched)}
    return Family("x", Hypothesis("h", "mean('d') < 0"), arms,
                  (Contrast("depth", "seq", metric=metric, split="test" if "test" in metric else "val",
                            at=at, label="d"),),
                  (0, 1), Floor("declared", 0.01))


def test_score_reads_test_at_the_best_validation_step(tmp_path):
    corpus = make_synthetic(tmp_path / "data")
    fam = Family("x", Hypothesis("h", "mean('d') < 0"),
                 {"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), depth_coord())},
                 (Contrast("depth", "seq", metric="test_nats_tok", split="test", at="best_val", label="d"),),
                 (0, 1), Floor("declared", 0.01))
    dirs = {"seq": {}, "depth": {}}
    for s in (0, 1):
        write(tmp_path / f"seq{s}", curve((5.0, 3.0, 3.2), (5.0, 2.9 + 0.01 * s, 3.1)))
        write(tmp_path / f"dep{s}", curve((5.0, 3.1, 2.8), (5.0, 3.0, 2.7 + 0.01 * s)))
        dirs["seq"][s], dirs["depth"][s] = str(tmp_path / f"seq{s}"), str(tmp_path / f"dep{s}")
    r = score(fam, dirs).rows[0]
    assert r.result.mean == pytest.approx(-0.2) and r.result.won == 2
    assert any("selected steps" in f for f in r.flags)


def test_final_scoring_is_unchanged_and_the_default(tmp_path):
    assert Contrast("a", "b").at == "final"
    corpus = make_synthetic(tmp_path / "data")
    dirs = {"seq": {}, "depth": {}}
    for s in (0, 1):
        write(tmp_path / f"seq{s}", curve((5.0, 3.0, 3.2), (5.0, 2.9, 3.1 + 0.01 * s)))
        write(tmp_path / f"dep{s}", curve((5.0, 3.1, 2.8), (5.0, 3.0, 2.7)))
        dirs["seq"][s], dirs["depth"][s] = str(tmp_path / f"seq{s}"), str(tmp_path / f"dep{s}")
    r = score(_family(corpus, "final"), dirs).rows[0]
    assert r.result.mean == pytest.approx(2.7 - 3.105)          # last milestone, step 4
    assert not any("selected steps" in f for f in r.flags)
    assert read_arm({0: dirs["seq"][0]}, "test_nats_tok")[0].selected_step is None


def test_score_best_val_refuses_runs_without_test_keys(tmp_path):
    corpus = make_synthetic(tmp_path / "data")
    dirs = {"seq": {}, "depth": {}}
    for s in (0, 1):
        for arm in ("seq", "depth"):
            write(tmp_path / f"{arm}{s}", [{"step": st, "val_nats_tok": 3.0 - st / 10} for st in (0, 2, 4)])
            dirs[arm][s] = str(tmp_path / f"{arm}{s}")
    with pytest.raises(MissingMetric):
        score(_family(corpus, "best_val"), dirs)


MORPHE = "/mnt/ai/morphe-runs/protein_v3"


@pytest.mark.skipif(not os.path.isdir(MORPHE), reason=f"{MORPHE} (read-only morphe runs) absent")
@pytest.mark.parametrize("metric,target,sd", [("val_nats_tok", -0.31910, 0.00156),
                                              ("test_nats_tok", -0.35666, 0.00222)])
def test_reproduces_morphe_calibration_targets(tmp_path, metric, target, sd):
    """morphe protein_v3 dihedral - seq_only, step chosen on validation, through the harness."""
    dirs = {"depth": {s: f"{MORPHE}/prot_dihedral_s{s}" for s in range(5)},
            "seq": {s: f"{MORPHE}/prot_seq_only_s{s}" for s in range(5)}}
    sel = {arm: read_arm_selected(d, metric) for arm, d in dirs.items()}
    assert all(r.selected_step and r.last_step == 7000 for R in sel.values() for r in R.values())
    corpus = make_synthetic(tmp_path / "data")
    fam = dataclasses.replace(_family(corpus, "best_val", max_iters=7000, metric=metric),
                              seeds=(0, 1, 2, 3, 4))
    row = score(fam, dirs).rows[0]
    r = row.result
    assert r.n == 5 and r.won == 5
    assert row.still_moving is False and r.still_moving is False   # selected ~1200-1900 of 7000
    assert r.mean == pytest.approx(target, abs=1e-5)
    assert r.sd == pytest.approx(sd, abs=1e-5)


def test_test_logged_only_at_step_zero_raises(tmp_path):
    write(tmp_path / "v", [{"step": 0, "val_nats_tok": 5.0, "test_nats_tok": 5.0},
                           {"step": 2, "val_nats_tok": 3.0}, {"step": 4, "val_nats_tok": 2.9}])
    with pytest.raises(MissingMetric, match="test_nats_tok"):
        read_arm_selected({0: str(tmp_path / "v")}, "test_nats_tok")


def _two_seed_dirs(tmp_path, seq_val, dep_val):
    dirs = {"seq": {}, "depth": {}}
    for s in (0, 1):
        write(tmp_path / f"seq{s}", curve(seq_val, (5.0, 2.9 + 0.01 * s, 3.1)))
        write(tmp_path / f"dep{s}", curve(dep_val, (5.0, 3.0, 2.7 + 0.01 * s)))
        dirs["seq"][s], dirs["depth"][s] = str(tmp_path / f"seq{s}"), str(tmp_path / f"dep{s}")
    return dirs


def test_best_val_still_moving_iff_selected_late(tmp_path):
    corpus = make_synthetic(tmp_path / "data")
    # Six milestones; depth's validation minimum is the final one: still improving at the budget.
    steps = (0, 1, 2, 3, 4, 5, 6)
    late = {"seq": (5, 3.0, 2.9, 3.0, 3.1, 3.2, 3.3), "depth": (5, 4.0, 3.5, 3.2, 3.0, 2.9, 2.8)}
    early = {"seq": late["seq"], "depth": (5, 2.0, 2.5, 3.0, 3.2, 3.4, 3.6)}
    for name, vals in (("late", late), ("early", early)):
        dirs = {"seq": {}, "depth": {}}
        for arm, v in vals.items():
            for s in (0, 1):
                d = tmp_path / name / f"{arm}{s}"
                write(d, [{"step": st, "val_nats_tok": x + 0.01 * s, "test_nats_tok": x + 0.02 * s}
                          for st, x in zip(steps, v)])
                dirs[arm][s] = str(d)
        row = score(_family(corpus, "best_val", max_iters=6), dirs).rows[0]
        assert row.still_moving is (name == "late"), name


def test_crash_after_best_step_is_partial(tmp_path):
    corpus = make_synthetic(tmp_path / "data")
    dirs = _two_seed_dirs(tmp_path, (5.0, 3.0, 3.2), (5.0, 3.1, 2.8))
    write(tmp_path / "seq2", curve((5.0, 3.0), (5.0, 2.95)))       # crashed at step 2, its best
    write(tmp_path / "dep2", curve((5.0, 3.1, 2.8), (5.0, 3.0, 2.72)))
    dirs["seq"][2], dirs["depth"][2] = str(tmp_path / "seq2"), str(tmp_path / "dep2")
    fam = dataclasses.replace(_family(corpus, "best_val"), seeds=(0, 1, 2))
    with pytest.raises(PartialRead, match="seq"):
        score(fam, dirs)
    rep = score(fam, dirs, partial=True)
    r = rep.rows[0].result
    assert rep.verdict is None and "PARTIAL" in rep.flags
    assert r.seeds == (0, 1) and r.mean == pytest.approx(-0.2)
    assert any("excluded seeds not yet at step 4: [2]" in f for f in r.flags)
