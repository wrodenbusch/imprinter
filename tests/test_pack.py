"""The loader replicates topos's record order and batch tensors (acceptance A4)."""
import numpy as np
import pytest
import torch

from imprinter.pack import CacheMissing, ImprintedPack
from imprinter.spec import ABSENT
from imprinter.verbs.build import build
from tests.refs import PY_PACK, depth_coord, make_synthetic, seq_coord, synth_spec, topos_modules

CPU = torch.device("cpu")


def test_batches_and_padding(tmp_path, cache_dir):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord(), depth_coord())
    with pytest.raises(CacheMissing):
        ImprintedPack.for_spec(spec)
    build(spec)
    pk = ImprintedPack.for_spec(spec)
    g = torch.Generator().manual_seed(0)
    pk.prime(g)
    groups, n_tok = pk.step_batches("train", 8, 256, generator=g)
    assert sum(len(x) for x in groups) == 8 and all(r < 30 for x in groups for r in x)
    x, y, pos, _, _ = pk.get_batch_records(groups[0], CPU)
    pad = y == -1
    assert (pos["seq"][pad] == ABSENT).all() and (pos["seq"][~pad] >= 0).all()
    assert list(pk.eval_batches("val", 5)) == [[30, 31], [32, 33], [34]]


@pytest.mark.topos
def test_A4_record_order_and_tensors_match_topos(py_built):
    _, _, topos_data = topos_modules()
    pw = topos_data.PackedWindows(PY_PACK, need_tree=False, sidecar="path")
    pk = ImprintedPack.for_spec(py_built)
    for seed in (0, 3):
        gt, gh = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
        pw.get_batch("train", 2, CPU, generator=gt)      # train.py's unused first draw
        pk.prime(gh)
        for _ in range(3):
            a = pw.step_batches("train", 256, 8192, generator=gt)
            b = pk.step_batches("train", 256, 8192, generator=gh)
            assert a == b
    grp = b[0][0]
    xt, yt, pt = pw.get_batch_records(grp, CPU)  # topos returns 3; it is read-only
    xh, yh, ph, _, _ = pk.get_batch_records(grp, CPU)
    assert torch.equal(xt, xh) and torch.equal(yt, yh)
    real = yt != -1
    assert torch.equal((pt["path"][..., :22] >= 0).sum(-1)[real], ph["depth"][real])
