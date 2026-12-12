"""seq and depth, on synthetic data and against topos's own loader (acceptance A1)."""
import numpy as np
import pytest

from imprinter import extract
from imprinter.structure import Structure
from tests.refs import PY_PACK, PY_STRUCT, make_synthetic, topos_modules


def test_seq_and_depth_synthetic(tmp_path):
    c = make_synthetic(tmp_path)
    rec = Structure.open(c.structure, c.pack).record(0)
    assert (extract.get("seq").fn(rec) == np.arange(rec.n_tokens)).all()
    d = extract.get("depth").fn(rec)
    assert d[0] == 0                                    # outside the tree: 0, a real value
    want = np.array([1, 2, 1, 2])[rec.tok_node[1:]]
    assert (d[1:] == want).all()


@pytest.mark.topos
def test_A1_depth_matches_topos_path_on_2000_records():
    _, _, topos_data = topos_modules()
    pw = topos_data.PackedWindows(PY_PACK, need_tree=False, sidecar="path")
    st = Structure.open(PY_STRUCT, PY_PACK)
    rng = np.random.default_rng(0)
    for r in rng.choice(st.n_records, 2000, replace=False):
        _, pos = pw.record(int(r))      # topos returns 2; it is read-only and did not change
        want = (pos["path"][:, :22] >= 0).sum(-1)       # rope_pos._rel_angles, line 937
        rec = st.record(int(r))
        assert (extract.get("depth").fn(rec) == want).all(), r
        assert (extract.get("seq").fn(rec) == np.arange(len(want))).all(), r
