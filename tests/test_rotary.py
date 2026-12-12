"""Rotary angles: plane layout, ABSENT -> 0, and equality with topos GraphRoPE."""
import math

import pytest
import torch

from imprinter.pack import ImprintedPack
from imprinter.sites.rotary import PlaneAllocator, RotaryImprint
from tests.refs import GEOM, PY_PACK, depth_coord, seq_coord, topos_modules

CPU = torch.device("cpu")


def test_layout_and_absent():
    coords = [seq_coord(4), depth_coord(2)]
    al = PlaneAllocator(GEOM, coords)
    assert [(r.coordinate, r.lo, r.hi) for r in al.ranges] == [("seq", 0, 4), ("depth", 4, 6)]
    assert al.report() == {"rotated_planes_max": 6, "per_coordinate": {"seq": 4, "depth": 2},
                           "idle_planes_min": 2}
    rot = RotaryImprint(GEOM, coords)
    pos = {"seq": torch.tensor([[0, 1, 2, -1]]), "depth": torch.tensor([[0, 1, 2, -1]])}
    a = rot.angles(4, pos, CPU)
    assert a.shape == (1, 4, 8) and (a[0, 3] == 0).all() and (a[..., 6:] == 0).all()
    assert torch.allclose(a[0, 1, 4], torch.tensor(math.sqrt(0.1)))     # depth 1 x BASE_STEP
    assert rot.n_params() == 2 and list(rot.decayed_parameters()) == []


@pytest.mark.topos
def test_angles_equal_topos_graphrope(py_built):
    _, rope_pos, topos_data = topos_modules()
    pw = topos_data.PackedWindows(PY_PACK, need_tree=False, sidecar="path")
    pk = ImprintedPack.for_spec(py_built)
    lo = pk.splits["val"][0]
    ix = list(range(lo, lo + 4))
    _, y, ph, _, _ = pk.get_batch_records(ix, CPU)
    _, _, pt = pw.get_batch_records(ix, CPU)  # topos returns 3; it is read-only
    t = y.shape[1]
    g = rope_pos.GraphRoPE(128, "rope_depth", seq_planes=16, levels=22, planes_per_level=2,
                           token_planes=0, n_head=2, layer_plan="", n_layer=6, slot_planes=0,
                           rel_planes=2, ref_planes=0)
    rot = RotaryImprint(py_built.geometry, list(py_built.coordinates))
    real = y != -1
    assert torch.equal(rot.angles(t, ph, CPU)[real], g.angles(t, pt["path"], CPU)[real])
