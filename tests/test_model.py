"""ImprintedGPT against topos GPT: same init at a seed, same loss on real data."""
import pytest
import torch

from imprinter.model import ImprintedGPT
from imprinter.pack import ImprintedPack
from imprinter.spec import Spec
from tests.refs import M1, PY_PACK, depth_coord, make_synthetic, seq_coord, synth_spec, topos_modules

CPU = torch.device("cpu")


def topos_gpt(model_mod, arm: str):
    kw = dict(block_size=1024, vocab_size=32768, n_layer=6, n_head=2, n_embd=256, dropout=0.0,
              bias=False, rope_seq_planes=16, rope_levels=22, rope_planes_per_level=2,
              rope_decay=False)
    if arm == "depth":
        kw.update(pos_mode="rope_depth", rope_token_planes=0, rope_rel_planes=2)
    else:
        kw.update(pos_mode="rope_seq", rope_token_planes=4)
    return model_mod.GPT(model_mod.GPTConfig(**kw))


def test_no_decay_for_imprinter_parameters(tmp_path):
    m = ImprintedGPT(synth_spec(make_synthetic(tmp_path), seq_coord(), depth_coord()))
    opt = m.configure_optimizers(0.1, 1e-3, (0.9, 0.95), "cpu")
    nodecay = {id(p) for p in opt.param_groups[1]["params"]}
    assert id(m.imprint.rotary.step["depth"]) in nodecay
    assert m.imprint.report().rotary_params == 2


@pytest.mark.topos
@pytest.mark.parametrize("arm", ["seq", "depth"])
def test_A2_init_bit_identical(arm):
    model_mod, _, _ = topos_modules()
    spec = Spec.from_json(open(f"{M1}/{arm}.json").read())
    for seed in range(5):
        torch.manual_seed(seed)
        t = topos_gpt(model_mod, arm).state_dict()
        torch.manual_seed(seed)
        h = ImprintedGPT(spec).state_dict()
        for k, v in t.items():
            if k.startswith("rope."):
                continue
            assert torch.equal(v, h[k]), (seed, k)
        if arm == "depth":
            assert torch.equal(t["rope.step_rel"], h["imprint.rotary.step.depth"].view(-1))
        assert {k for k in h if not k.startswith("imprint.")} == {k for k in t if not k.startswith("rope.")}


@pytest.mark.topos
@pytest.mark.parametrize("arm", ["seq", "depth"])
def test_A3_loss_equal_on_real_batch(arm, py_built):
    model_mod, _, topos_data = topos_modules()
    spec = Spec.from_json(open(f"{M1}/{arm}.json").read())
    torch.manual_seed(0)
    tm = topos_gpt(model_mod, arm).eval()
    torch.manual_seed(0)
    hm = ImprintedGPT(spec).eval()
    pw = topos_data.PackedWindows(PY_PACK, need_tree=False, sidecar="path" if arm == "depth" else None)
    pk = ImprintedPack.for_spec(spec)
    lo = pk.splits["val"][0]
    ix = list(range(lo, lo + 4))
    xt, yt, pt = pw.get_batch_records(ix, CPU)  # topos returns 3; it is read-only
    xh, yh, ph, _, _ = pk.get_batch_records(ix, CPU)
    assert torch.equal(xt, xh) and torch.equal(yt, yh)
    with torch.no_grad():
        _, lt = tm(xt, yt, pos=pt)
        _, lh = hm(xh, yh, pos=ph)
    print(f"A3 {arm} topos={float(lt)!r} imprinter={float(lh)!r} gap={abs(float(lt)-float(lh)):.3e}")
    assert abs(float(lt) - float(lh)) < 1e-6, (float(lt), float(lh))
