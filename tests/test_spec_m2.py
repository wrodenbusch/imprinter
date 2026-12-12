"""M2 spec fields: milestone 1's ids do not move; new fields hash only when set; validation."""
import dataclasses
import json
import os

import pytest

from imprinter.spec import (ComponentAllocation, Coordinate, EmbedAllocation, ExtractorRef,
                            InferenceMode, InferenceRule, Kind, LogitBiasAllocation, Provenance,
                            RotaryAllocation, Site, Spec)
from imprinter.stats.family import Contrast, Family
from tests.refs import M1, make_synthetic, seq_coord, synth_spec

M1_FAMILY = "/mnt/ai/imprinter/runs/m1-py-depth/families/441e82b19f3e.json"


def errors(spec):
    return {f.code for f in spec.validate() if f.level == "error"}


def test_m1_arm_ids_unchanged():
    seq = Spec.from_json(open(f"{M1}/seq.json").read())
    depth = Spec.from_json(open(f"{M1}/depth.json").read())
    assert (seq.arm_id(), depth.arm_id()) == ("0c7b0b196cbf162d", "6396982bb5de7bb6")


@pytest.mark.skipif(not os.path.exists(M1_FAMILY), reason="milestone-1 family file absent")
def test_m1_family_id_unchanged():
    d = json.load(open(M1_FAMILY))
    assert Family.from_dict(d["family"]).family_id() == "441e82b19f3e"


def test_new_fields_change_the_hash_only_when_set(tmp_path):
    c = make_synthetic(tmp_path)
    base = synth_spec(c, seq_coord())
    moved = dataclasses.replace(base, corpus=dataclasses.replace(c, format="imprinter.formats.dompath:dompath"))
    assert moved.arm_id() != base.arm_id()
    assert Spec.from_json(moved.to_json()) == moved
    plain = Contrast("a", "b", label="x")
    assert Contrast("a", "b", label="x", stat="pkg.m:s") != plain


def _dih(**kw):
    a = dict(planes=2, spectrum="harmonic", harmonics=(1, 2), presence=False)
    a.update(kw.pop("alloc", {}))
    return Coordinate("dih", ExtractorRef("field", params={"name": "dihedral", "shift": 1}),
                      kw.pop("kind", Kind.CYCLIC), Site.ROTARY, RotaryAllocation(**a),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2)


def test_harmonic_spectrum(tmp_path):
    c = make_synthetic(tmp_path)
    assert not errors(synth_spec(c, seq_coord(), _dih()))
    assert "HARMONIC_NEEDS_CYCLIC" in errors(synth_spec(c, seq_coord(), _dih(kind=Kind.METRIC)))
    assert "HARMONIC_PLANES" in errors(synth_spec(c, seq_coord(), _dih(alloc={"harmonics": (1,)})))
    s = synth_spec(c, seq_coord(), _dih())
    assert Spec.from_json(s.to_json()) == s


def test_embed_bias_and_component_allocations_validate(tmp_path):
    c = make_synthetic(tmp_path)
    xyz = lambda alloc, site=Site.LOGIT_BIAS, width=3: Coordinate(  # noqa: E731
        "xyz", ExtractorRef("field", params={"name": "coords"}), Kind.METRIC, site, alloc,
        Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=width)
    ok = synth_spec(c, seq_coord(), xyz(LogitBiasAllocation(form="dist", buckets=16, bucket_width=2.0)))
    assert not errors(ok)
    assert "DIST_NEEDS_XYZ" in errors(synth_spec(c, seq_coord(), xyz(
        LogitBiasAllocation(form="dist", buckets=16), width=2)))
    assert "BIAS_BUCKETS" in errors(synth_spec(c, seq_coord(), xyz(LogitBiasAllocation(form="dist"))))
    emb = xyz(EmbedAllocation(bins=12, lo=-100.0, hi=100.0), site=Site.EMBED)
    assert not errors(synth_spec(c, seq_coord(), emb))
    assert "EMBED_BINS" in errors(synth_spec(c, seq_coord(), xyz(
        EmbedAllocation(bins=12, lo=1.0, hi=1.0), site=Site.EMBED)))
    comp = dataclasses.replace(xyz(ComponentAllocation({"gain": 2.0}), site=Site.EMBED), inject=None)
    assert "COMPONENT_ALLOCATION" in errors(synth_spec(c, seq_coord(), comp))
    good = dataclasses.replace(comp, inject="pkg.mod:Thing")
    s = synth_spec(c, seq_coord(), good)
    assert "COMPONENT_ALLOCATION" not in errors(s) and Spec.from_json(s.to_json()) == s


def test_schedule_fields_validate(tmp_path):
    s = synth_spec(make_synthetic(tmp_path), seq_coord())
    bad = dataclasses.replace(s, schedule=dataclasses.replace(s.schedule, keep_checkpoints="some"))
    assert "SCHEDULE_FIELD" in errors(bad)


def _xyz(alloc, width=3):
    return Coordinate("xyz", ExtractorRef("field", params={"name": "coords"}), Kind.METRIC,
                      Site.LOGIT_BIAS, alloc, Provenance.DECLARED,
                      InferenceRule(InferenceMode.FROM_SOURCE), width=width)


def test_every_bias_form_and_integer_embed_must_declare_a_size(tmp_path):
    """Stats never reach model construction, so the size is refused statically."""
    from imprinter.spec import CoordinateStats
    c = make_synthetic(tmp_path)
    ok = CoordinateStats(n_tokens=10, absent_frac=0.0, max=9, p50=4, p99=9,
                         distinct_per_record_p99=5)
    for form, width in (("rel", 1), ("abs", 1), ("dist", 3)):
        s = synth_spec(c, seq_coord(), _xyz(LogitBiasAllocation(form=form), width=width))
        assert "BIAS_BUCKETS" in errors(s), form
        assert "BIAS_BUCKETS" in {f.code for f in s.validate({"xyz": ok}) if f.level == "error"}
        sized = synth_spec(c, seq_coord(), dataclasses.replace(
            _xyz(LogitBiasAllocation(form=form), width=width), range=9))
        assert "BIAS_BUCKETS" not in errors(sized), form
    emb = dataclasses.replace(_xyz(EmbedAllocation(), width=1), site=Site.EMBED)
    assert "EMBED_ROWS" in errors(synth_spec(c, seq_coord(), emb))
    for fixed in (dataclasses.replace(emb, range=9),
                  dataclasses.replace(emb, allocation=EmbedAllocation(rows=10)),
                  dataclasses.replace(emb, allocation=EmbedAllocation(bins=8, lo=0.0, hi=1.0))):
        assert "EMBED_ROWS" not in errors(synth_spec(c, seq_coord(), fixed))


def test_rel_and_abs_bias_refuse_a_vector_coordinate(tmp_path):
    c = make_synthetic(tmp_path)
    for form in ("rel", "abs"):
        s = synth_spec(c, seq_coord(), _xyz(LogitBiasAllocation(form=form, buckets=4), width=3))
        assert "BIAS_NEEDS_SCALAR" in errors(s), form
        one = synth_spec(c, seq_coord(), _xyz(LogitBiasAllocation(form=form, buckets=4), width=1))
        assert "BIAS_NEEDS_SCALAR" not in errors(one), form


def test_each_new_field_moves_arm_id_only_when_set(tmp_path):
    c = make_synthetic(tmp_path)
    base = synth_spec(c, seq_coord())
    # explicit defaults leave the id alone
    sch = dataclasses.replace(base.schedule, eval_test_records=0, keep_checkpoints="all")
    explicit = dataclasses.replace(base, schedule=sch,
                                   corpus=dataclasses.replace(c, format=None),
                                   coordinates=(dataclasses.replace(
                                       seq_coord(), inject=None,
                                       extract=ExtractorRef("seq", fn=None)),))
    assert explicit.arm_id() == base.arm_id()
    rot = dataclasses.replace(seq_coord().allocation, harmonics=(), period=2 * 3.141592653589793)
    assert dataclasses.replace(base, coordinates=(dataclasses.replace(
        seq_coord(), allocation=rot),)).arm_id() == base.arm_id()

    def with_coord(**kw):
        return dataclasses.replace(base, coordinates=(dataclasses.replace(seq_coord(), **kw),))

    ids = {
        "fn": with_coord(extract=ExtractorRef("seq", fn="pkg.m:f")).arm_id(),
        "inject": with_coord(inject="pkg.m:C").arm_id(),
        "harmonics": with_coord(allocation=dataclasses.replace(
            seq_coord().allocation, harmonics=(1, 2))).arm_id(),
        "eval_test": dataclasses.replace(base, schedule=dataclasses.replace(
            base.schedule, eval_test_records=8)).arm_id(),
    }
    emb = _xyz(EmbedAllocation(), width=1)
    emb = dataclasses.replace(emb, site=Site.EMBED)
    b0 = dataclasses.replace(base, coordinates=(seq_coord(), emb))
    b1 = dataclasses.replace(base, coordinates=(seq_coord(), dataclasses.replace(
        emb, allocation=EmbedAllocation(bins=8, lo=0.0, hi=1.0))))
    assert b0.arm_id() != b1.arm_id()
    assert len(set(ids.values()) | {base.arm_id()}) == 5, ids


def test_contrast_stat_moves_family_id(tmp_path):
    from imprinter.stats.family import Floor, Hypothesis
    c = make_synthetic(tmp_path)
    arms = {"a": synth_spec(c, seq_coord()), "b": synth_spec(c, seq_coord(), _dih())}

    def fid(**kw):
        return Family("c", Hypothesis("h", "mean('x') < 0"), arms,
                      (Contrast("a", "b", label="x", **kw),), (0, 1),
                      Floor("declared", 0.006)).family_id()

    assert fid(stat="pkg.m:s") != fid()
    assert fid(stat=None, stat_args={}) == fid()
    assert fid(stat="pkg.m:s", stat_args={"k": 1}) != fid(stat="pkg.m:s")


def test_a_record_constant_rotary_coordinate_is_refused():
    """A rotation carries its value in the DIFFERENCE of two angles, so a value that is constant
    within a record contributes the same angle to query and key and cancels exactly:

        (R(c) q) . (R(c) k) = q^T R(c)^T R(c) k = q^T k

    Species, metre, task id, document class: all algebraically incapable of doing anything through
    a symmetric rotation, at every layer and head. The harness used to accept such an arm, and its
    null would have read as "rotation cannot carry this quantity" -- an identity reported as a
    measurement. EMBED is the route for a record-level value.
    """
    import dataclasses
    from imprinter.spec import CoordinateStats, Spec
    from tests.refs import M1
    s = Spec.from_json(open(f"{M1}/depth.json").read())
    st = CoordinateStats(n_tokens=10_000, max=2, p50=1.0, p99=2.0, absent_frac=0.0,
                         distinct_per_record_p99=1.0, lookahead_frac=0.0, prefix_agreement=None)

    def codes(stats):
        return {f.code for f in s.validate(stats={c.name: stats for c in s.coordinates})}

    assert "RECORD_ROTATION_CANCELS" in codes(st)
    # With absences the angle difference still cancels, but the presence term does not -- that is a
    # presence flag rather than the coordinate, so it warns instead of refusing.
    warned = codes(dataclasses.replace(st, absent_frac=0.3))
    assert "RECORD_ROTATION_MOSTLY_CANCELS" in warned and "RECORD_ROTATION_CANCELS" not in warned
    # A coordinate that varies within a record is exactly the normal case and must pass.
    assert not {c for c in codes(dataclasses.replace(st, distinct_per_record_p99=3.0))
                if c.startswith("RECORD_ROTATION")}
