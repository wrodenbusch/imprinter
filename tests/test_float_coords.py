"""Float coordinates: cached as float32 with NaN absent, served as NaN-padded tensors, rotated by
exactly zero where absent; integer paths unchanged; the harmonic spectrum closes over 2*pi."""
import math

import numpy as np
import pytest
import torch

from imprinter import cache
from imprinter.extract import extractor
from imprinter.pack import ImprintedPack
from imprinter.sites.rotary import RotaryImprint
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            Lookahead, Provenance, RotaryAllocation, Site)
from imprinter.verbs.build import build
from tests.refs import GEOM, make_synthetic, seq_coord, synth_spec


@extractor("test_half", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
           provenance=Provenance.DERIVED, dtype="float")
def _half(rec):
    v = np.arange(rec.n_tokens, dtype=np.float32) * 0.5
    v[0] = np.nan                      # the framing token has no value
    return v


def half_coord(planes=2):
    return Coordinate("half", ExtractorRef("test_half"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes, presence=False), Provenance.DERIVED,
                      InferenceRule(InferenceMode.FROM_SOURCE))


def test_float_values_and_stats(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord(), half_coord())
    assert not [f for f in build(spec) if f.level == "error"]
    e = cache.lookup(spec.corpus, spec.coordinate("half"))
    v = cache.open_values(e)
    assert v.dtype == np.float32 and np.isnan(v[0])
    s = e.stats
    assert s.dtype == "float" and 0 < s.absent_frac < 0.2 and s.min == 0.5 and s.max >= 1
    assert s.lookahead_frac == 0.0
    assert cache.lookup(spec.corpus, spec.coordinate("seq")).stats.dtype == "int"


def test_pack_serves_nan_padded_floats(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord(), half_coord())
    build(spec)
    pack = ImprintedPack.for_spec(spec)
    x, y, pos, _, _ = pack.get_batch_records([0, 1, 2], torch.device("cpu"))
    assert pos["half"].dtype == torch.float32 and pos["seq"].dtype == torch.long
    for i, r in enumerate((0, 1, 2)):
        t = int(pack.tok_off[r + 1] - pack.tok_off[r]) - 1
        assert torch.isnan(pos["half"][i, 0]) and torch.isnan(pos["half"][i, t:]).all()
        assert (pos["seq"][i, t:] == -1).all() and pos["half"][i, 1] == 0.5


def test_absent_float_rotates_by_exactly_zero():
    rot = RotaryImprint(GEOM, [half_coord()])
    ang = rot.angles(3, {"half": torch.tensor([[float("nan"), 1.0, 2.0]])}, "cpu")
    assert torch.equal(ang[0, 0], torch.zeros(GEOM.n_planes))
    assert ang[0, 2, 0].item() == pytest.approx(2.0 * rot.step["half"][0, 0].item())


def test_harmonic_steps_close_over_the_period():
    c = Coordinate("dih", ExtractorRef("test_half"), Kind.CYCLIC, Site.ROTARY,
                   RotaryAllocation(2, spectrum="harmonic", harmonics=(1, 2), presence=False),
                   Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2)
    rot = RotaryImprint(GEOM, [c])
    assert torch.equal(rot.step["dih"].detach(), torch.tensor([[1.0, 2.0], [1.0, 2.0]]))
    a = rot.angles(2, {"dih": torch.tensor([[[math.pi, -math.pi], [0.5, float("nan")]]])}, "cpu")
    # +pi and -pi are the same torsion: the same rotation on every harmonic
    assert torch.allclose(a[0, 0, 0:2].cos(), a[0, 0, 2:4].cos(), atol=1e-6)
    assert torch.allclose(a[0, 0, 0:2].sin(), a[0, 0, 2:4].sin(), atol=1e-6)
    assert torch.equal(a[0, 1, 2:4], torch.zeros(2)) and a[0, 1, 0] != 0   # only the absent channel


def test_fixed_period_step_and_absence():
    c = Coordinate("helix", ExtractorRef("test_half"), Kind.CYCLIC, Site.ROTARY,
                   RotaryAllocation(1, spectrum="period", period=3.6, presence=False,
                                    learned=False), Provenance.DECLARED,
                   InferenceRule(InferenceMode.FROM_SOURCE), range=3.6)
    rot = RotaryImprint(GEOM, [c])
    assert rot.step["helix"][0, 0].item() == pytest.approx(2 * math.pi / 3.6)
    ang = rot.angles(3, {"helix": torch.tensor([[0.0, 3.6, float("nan")]])}, "cpu")
    assert torch.equal(ang[0, 2], torch.zeros(GEOM.n_planes))
    assert ang[0, 1, 0].cos().item() == pytest.approx(1.0, abs=1e-6)
    assert ang[0, 1, 0].sin().item() == pytest.approx(0.0, abs=1e-6)


def _rot_coord(name, kind=Kind.METRIC, planes=1):
    return Coordinate(name, ExtractorRef("test_half"), kind, Site.ROTARY,
                      RotaryAllocation(planes, presence=False), Provenance.DERIVED,
                      InferenceRule(InferenceMode.FROM_SOURCE))


def test_colliding_names_stay_distinct():
    rot = RotaryImprint(GEOM, [_rot_coord("half"), _rot_coord("coord_half"),
                               _rot_coord("keys"), _rot_coord("items"), _rot_coord("seq")])
    keys = [k for k in rot.state_dict() if k.startswith("step.")]
    assert len(keys) == 5 and len(set(keys)) == 5
    assert rot.step["half"] is not rot.step["coord_half"]
    assert "step.seq" in keys
    assert len(list(rot.step.keys())) == 5 and len(list(rot.step.items())) == 5


def test_harmonic_and_period_validation(tmp_path):
    from tests.test_spec_m2 import _dih, errors
    c = make_synthetic(tmp_path)
    for bad in [(True, 2), (1, float("nan")), (0, 1), (1.5, 2)]:
        assert "HARMONIC_PLANES" in errors(synth_spec(c, seq_coord(), _dih(alloc={"harmonics": bad})))
    for p in (0.0, -1.0, float("inf"), float("nan")):
        assert "HARMONIC_PERIOD" in errors(synth_spec(c, seq_coord(), _dih(alloc={"period": p})))
    assert "HARMONIC_PERIOD" not in errors(synth_spec(c, seq_coord(), _dih()))


def test_inf_is_absent_like_nan():
    rot = RotaryImprint(GEOM, [half_coord()])
    nan = rot.angles(3, {"half": torch.tensor([[float("nan"), 1.0, float("nan")]])}, "cpu")
    inf = rot.angles(3, {"half": torch.tensor([[float("inf"), 1.0, float("-inf")]])}, "cpu")
    assert torch.equal(nan, inf)
