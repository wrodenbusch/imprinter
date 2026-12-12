"""The spec dataclasses: round trip, hashing, and the checks that encode the four findings."""
import json

import pytest

from imprinter.spec import (
    Coordinate, Corpus, EmbedAllocation, ExtractorRef, Geometry, InferenceMode, InferenceRule,
    Kind, LogitBiasAllocation, NoAllocation, Provenance, RotaryAllocation, Schedule, Site, Spec,
    CoordinateStats,
)

CORPUS = Corpus("py", "/mnt/ai/packs/py_ast_423k", "/mnt/ai/packs/py_ast_423k_dompath",
                "astcompact", 1024, 32768, 0)
GEOM = Geometry(6, 2, 256)
SCHED = Schedule(records_per_step=256, token_budget=8192, max_iters=11200, learning_rate=1.2e-3,
                 min_lr=1.2e-4, warmup_iters=224, lr_decay_iters=11200, eval_interval=560,
                 lr_smoked=True)
PREFIX = InferenceRule(InferenceMode.FROM_PREFIX, parser="ast_stream")


def seq():
    return Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(16, spectrum="geometric", presence=False, learned=False),
                      Provenance.DECLARED, PREFIX)


def depth(site=Site.ROTARY):
    alloc = {Site.ROTARY: RotaryAllocation(2), Site.EMBED: EmbedAllocation(),
             Site.LOGIT_BIAS: LogitBiasAllocation("rel")}[site]
    return Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, site, alloc,
                      Provenance.DERIVED, PREFIX, range=23)


def spec(*coords, task="read"):
    return Spec(CORPUS, GEOM, SCHED, tuple(coords), task=task, name="t")


def errors(findings):
    return [f.code for f in findings if f.level == "error"]


def test_round_trip_and_hash_ignore_notes():
    s = spec(seq(), depth())
    s2 = Spec.from_json(s.to_json())
    assert s2 == s
    assert s2.arm_id() == s.arm_id()
    s3 = Spec(s.corpus, s.geometry, s.schedule, s.coordinates, name="other", notes="n")
    assert s3.arm_id() == s.arm_id()
    assert json.loads(s.to_json())["coordinates"][1]["allocation"]["_type"] == "RotaryAllocation"


def test_clean_spec_has_no_errors():
    assert errors(spec(seq(), depth()).validate()) == []


def test_planes_exceeding_head_refused():
    big = Coordinate("path", ExtractorRef("path"), Kind.ORDINAL, Site.ROTARY, RotaryAllocation(2),
                     Provenance.DECLARED, PREFIX, width=30)   # 16 + 60 > 64
    assert "PLANES_EXCEED_HEAD" in errors(spec(seq(), big).validate())


def test_layer_plans_do_not_collide():
    """rope_layer_plan 'ssttnn': sequence on layers 0-1 at full width, tree on 2-3."""
    s = Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                   RotaryAllocation(64, spectrum="geometric", presence=False, learned=False,
                                    layers="110000"), Provenance.DECLARED, PREFIX)
    t = Coordinate("path", ExtractorRef("path"), Kind.ORDINAL, Site.ROTARY,
                   RotaryAllocation(2, layers="001100"), Provenance.DECLARED, PREFIX, width=22)
    assert errors(spec(s, t).validate()) == []


def test_generate_task_refuses_coordinate_absent_at_inference():
    d = Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, Site.ROTARY, RotaryAllocation(2),
                   Provenance.DERIVED, InferenceRule(InferenceMode.NONE), range=23)
    assert "INFERENCE_CONTRACT" in errors(spec(seq(), d, task="generate").validate())
    assert "INFERENCE_CONTRACT" not in errors(spec(seq(), d, task="read").validate())
    withheld = Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, Site.ROTARY,
                          RotaryAllocation(2), Provenance.DERIVED,
                          InferenceRule(InferenceMode.WITHHELD, withhold_frac=0.3), range=23)
    assert errors(spec(seq(), withheld, task="generate").validate()) == []


def test_estimated_coordinate_needs_measured_accuracy():
    e = Coordinate("depth", ExtractorRef("estimated", params={"of": "depth"}), Kind.METRIC,
                   Site.ROTARY, RotaryAllocation(2), Provenance.ESTIMATED,
                   InferenceRule(InferenceMode.ESTIMATED, estimator="head"), range=23)
    assert "ESTIMATOR_UNMEASURED" in errors(spec(seq(), e).validate())
    ok = Coordinate("depth", ExtractorRef("estimated", params={"of": "depth"}), Kind.METRIC,
                    Site.ROTARY, RotaryAllocation(2), Provenance.ESTIMATED,
                    InferenceRule(InferenceMode.ESTIMATED, estimator="head", estimator_accuracy=0.17),
                    range=23)
    assert "ESTIMATOR_UNMEASURED" not in errors(spec(seq(), ok).validate())


def test_categorical_on_rotary_warns_and_absent_class_refuses():
    slot = Coordinate("slot", ExtractorRef("slot"), Kind.CATEGORICAL, Site.ROTARY,
                      RotaryAllocation(2), Provenance.DERIVED, PREFIX)
    f = spec(seq(), slot).validate()
    assert "COINCIDENCE_ONLY" in [x.code for x in f if x.level == "warn"]
    stats = {"slot": CoordinateStats(n_tokens=1000, absent_frac=0.57, max=75, p50=8, p99=35,
                                     distinct_per_record_p99=35)}
    assert "ABSENT_CLASS" in errors(spec(seq(), slot).validate(stats))
    assert "ABSENT_CLASS" not in errors(spec(seq(), depth(Site.EMBED)).validate(
        {"depth": CoordinateStats(1000, 0.57, 22, 4, 10, 10)}))


def test_aliasing_uses_the_slowest_plane():
    a = RotaryAllocation(2)
    assert 317 < a.slowest_period() < 319                       # topos's "~318"
    assert 1271 < RotaryAllocation(4, ladder_ratio=4.0).slowest_period() < 1273   # "1,272"
    ids = Coordinate("parity", ExtractorRef("parity_id"), Kind.CATEGORICAL, Site.ROTARY,
                     RotaryAllocation(2), Provenance.DERIVED, PREFIX, width=2)
    stats = {"parity": CoordinateStats(1000, 0.0, 602, 79, 318, 318, tail=((318, 0.02), (602, 0.0)))}
    assert "ALIASING" in errors(spec(seq(), ids).validate(stats))
    ids3 = Coordinate("parity", ExtractorRef("parity_id"), Kind.CATEGORICAL, Site.ROTARY,
                      RotaryAllocation(3), Provenance.DERIVED, PREFIX, width=2)
    assert "ALIASING" not in errors(spec(seq(), ids3).validate(stats))


def test_relative_logit_bias_warns_slow_kernel_and_offset_mask_must_be_boolean():
    f = spec(seq(), depth(Site.LOGIT_BIAS)).validate()
    assert "SLOW_KERNEL" in [x.code for x in f]
    anchored = Coordinate("path", ExtractorRef("anchored"), Kind.ORDINAL, Site.ROTARY,
                          RotaryAllocation(2, offset_on="is_ref"), Provenance.DECLARED, PREFIX,
                          width=22)
    assert "OFFSET_MASK_MISSING" in errors(spec(seq(), anchored).validate())
    is_ref = Coordinate("is_ref", ExtractorRef("is_ref"), Kind.CATEGORICAL, Site.NONE,
                        NoAllocation(), Provenance.DECLARED, PREFIX, range=2)
    assert errors(spec(seq(), anchored, is_ref).validate()) == []
    assert Spec.from_json(spec(seq(), anchored, is_ref).to_json()) == spec(seq(), anchored, is_ref)


def test_none_site_must_be_referenced():
    orphan = Coordinate("is_ref", ExtractorRef("is_ref"), Kind.CATEGORICAL, Site.NONE,
                        NoAllocation(), Provenance.DECLARED, PREFIX, range=2)
    assert "NONE_SITE_UNREFERENCED" in errors(spec(seq(), orphan).validate())


def test_acknowledged_refusal_becomes_a_recorded_warning_and_is_not_hashed():
    slot = Coordinate("slot", ExtractorRef("slot"), Kind.CATEGORICAL, Site.ROTARY,
                      RotaryAllocation(2), Provenance.DERIVED, PREFIX)
    acked = Coordinate("slot", ExtractorRef("slot"), Kind.CATEGORICAL, Site.ROTARY,
                       RotaryAllocation(2), Provenance.DERIVED, PREFIX, acknowledge=("ABSENT_CLASS",))
    stats = {"slot": CoordinateStats(1000, 0.57, 75, 8, 35, 35)}
    assert "ABSENT_CLASS" in errors(spec(seq(), slot).validate(stats))
    f = spec(seq(), acked).validate(stats)
    assert errors(f) == []
    ack = [x for x in f if x.code == "ABSENT_CLASS_ACKNOWLEDGED"]
    assert ack and "57%" in ack[0].message and "threshold 25%" in ack[0].message
    assert spec(seq(), slot).arm_id() == spec(seq(), acked).arm_id()


def test_unsmoked_lr_is_a_warning_not_an_error():
    sched = Schedule(**{**SCHED.__dict__, "lr_smoked": False})
    s = Spec(CORPUS, GEOM, sched, (seq(), depth()))
    codes = [f.code for f in s.validate()]
    assert "LR_UNSMOKED" in codes and errors(s.validate()) == []
