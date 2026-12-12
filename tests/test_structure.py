"""Structure.open on the _dompath layout, its invariants, and record-level views."""
import numpy as np
import pytest

from imprinter.spec import ABSENT
from imprinter.structure import Structure
from tests.refs import PY_PACK, PY_STRUCT, make_synthetic


def test_open_and_record(tmp_path):
    c = make_synthetic(tmp_path)
    st = Structure.open(c.structure, c.pack)
    assert st.n_records == 40 and st.levels == 4
    rec = st.record(0)
    assert rec.tok_node[0] == ABSENT and rec.n_nodes == 4
    d = rec.per_token((np.asarray(rec.node_path) >= 0).sum(1))
    assert d[0] == ABSENT and set(d[1:]) <= {1, 2}
    assert st.check() == []


def test_prefix(tmp_path):
    c = make_synthetic(tmp_path)
    rec = Structure.open(c.structure, c.pack).record(3)
    p = rec.prefix(2)
    assert p.n_tokens == 2 and p.n_nodes == int(rec.tok_node[:2].max()) + 1


def test_check_catches_rebased_ids(tmp_path):
    c = make_synthetic(tmp_path)
    tn = np.load(f"{c.structure}/tok_node.npy")
    np.save(f"{c.structure}/tok_node.npy", np.where(tn >= 0, tn - 1, tn).astype(np.int32))
    probs = Structure.open(c.structure, c.pack).check(sample=40)
    assert any("record-local" in p for p in probs)


@pytest.mark.topos
def test_real_py_sidecar_is_clean():
    st = Structure.open(PY_STRUCT, PY_PACK)
    assert st.levels == 22 and st.n_records == 423111
    assert st.check(sample=300) == []
