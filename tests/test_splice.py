"""Whether a chunk's cache survives reuse at a different offset.

The measurement's own validity check comes first: with an empty prefix, causal attention makes
a chunk computed alone identical to the same chunk computed in context, so the splice must be
EXACT. If that is not zero the instrument is broken and every later number is noise.
"""
import pytest

torch = pytest.importorskip("torch")

from imprinter import splice
from tests.refs import GEOM, SCHED, depth_coord, make_synthetic, seq_coord, synth_spec


def _ready(spec):
    """Build the coordinate cache, then the model. ImprintedGPT takes the spec and builds its
    own imprint, which is how the other model tests do it."""
    from imprinter.model import ImprintedGPT
    from imprinter.verbs.build import build
    build(spec)
    torch.manual_seed(0)
    m = ImprintedGPT(spec)
    m.eval()
    return m


def _batch(spec, want=96):
    """The longest synthetic record, so there is room for a prefix, a chunk and a tail. Records
    are 6 to `block` tokens, and a short one leaves nothing to read loss on."""
    from imprinter.pack import ImprintedPack
    pack = ImprintedPack.for_spec(spec)
    best, bt = None, 0
    for r in range(24):
        try:
            x, y, pos, _, _ = pack.get_batch_records([r], torch.device("cpu"))
        except (IndexError, ValueError):
            continue
        t = int((y[0] >= 0).sum())
        if t > bt:
            best, bt = (x, y, pos), t
    assert best is not None, "no usable record in the synthetic corpus"
    x, y, pos = best
    t = min(bt, want)
    return x[:, :t], y[:, :t], {k: v[:, :t] for k, v in (pos or {}).items()}


def test_an_empty_prefix_splices_exactly(tmp_path, cache_dir):
    """The instrument check. A chunk at the very start of the context cannot depend on anything
    to its left, so computing it alone gives the same keys and values -- to the bit. A non-zero
    answer here means the splice is wired wrong, not that caching is lossy."""
    corpus = make_synthetic(tmp_path / "data", n_records=40, block=160)
    spec = synth_spec(corpus, seq_coord(), depth_coord())
    m = _ready(spec)
    idx, targets, pos = _batch(spec)
    out = splice.splice_once(m, idx, targets, pos, prefix=0, chunk=32)
    assert out["reference"] == pytest.approx(out["spliced"], abs=1e-6), out
    assert abs(out["damage"]) < 1e-6


def test_layer_zero_is_exact_and_everything_above_it_is_not(tmp_path, cache_dir):
    """Where cache reuse is and is not lossy, measured rather than assumed.

    Layer 0's keys are a per-token linear map of the token embedding, so a chunk computed alone
    gives bit-identical keys -- position enters afterwards, through the rotation, which the full
    pass applies at the chunk's true offset. Every layer above reads a representation built by
    attending over the prefix, which a chunk computed in isolation never saw, and no positional
    adjustment recovers that. This is the "misses cross-attention dependencies between chunks"
    the literature reports, as a number per layer.

    An earlier version of this project's design note predicted the whole splice would be exact
    for a rotary coordinate. It is not, and this test is why that claim was withdrawn."""
    corpus = make_synthetic(tmp_path / "data", n_records=40, block=160)
    spec = synth_spec(corpus, seq_coord(), depth_coord())
    m = _ready(spec)
    idx, targets, pos = _batch(spec)
    lo, hi = 24, 56
    with torch.no_grad():
        full = {}
        m(idx, targets, pos, None, full)
        iso = {}
        m(idx[:, lo:hi], None, {k: v[:, lo:hi] for k, v in pos.items()}, None, iso)
    assert len(full) >= 2, "need more than one layer for this to mean anything"
    d0 = (full[0][0][:, :, lo:hi] - iso[0][0]).abs().max().item()
    assert d0 == 0.0, f"layer 0 keys must be identical, got {d0}"
    deeper = [(full[L][0][:, :, lo:hi] - iso[L][0]).abs().max().item()
              for L in sorted(full) if L > 0]
    assert all(d > 1e-4 for d in deeper), deeper


def test_substituting_an_isolated_cache_changes_the_output(tmp_path, cache_dir):
    """The splice must actually do something. On an untrained model the LOSS barely moves --
    it is near uniform whatever the keys are -- so this asserts on the logits, which is where
    the difference is visible regardless of training."""
    corpus = make_synthetic(tmp_path / "data", n_records=40, block=160)
    spec = synth_spec(corpus, seq_coord(), depth_coord())
    m = _ready(spec)
    idx, targets, pos = _batch(spec)
    lo, hi = 24, 56
    with torch.no_grad():
        ref, _ = m(idx, targets, pos)
        rec = {}
        m(idx[:, lo:hi], None, {k: v[:, lo:hi] for k, v in pos.items()}, None, rec)
        kv = {L: (lo, hi, k, v) for L, (k, v) in rec.items()}
        spliced, _ = m(idx, targets, pos, kv)
    assert not torch.equal(ref, spliced)
    # and the tail is where it shows: tokens before the chunk cannot be affected at all
    assert torch.equal(ref[:, :lo], spliced[:, :lo])


def test_recording_and_substituting_do_not_disturb_the_normal_path(tmp_path, cache_dir):
    """Every result this project has rests on the training forward pass, so the new arguments
    must be inert when absent."""
    corpus = make_synthetic(tmp_path / "data", n_records=40, block=160)
    spec = synth_spec(corpus, seq_coord(), depth_coord())
    m = _ready(spec)
    idx, targets, pos = _batch(spec)
    with torch.no_grad():
        a, la = m(idx, targets, pos)
        b, lb = m(idx, targets, pos, None, None)
        rec = {}
        c, lc = m(idx, targets, pos, None, rec)       # recording only
    assert torch.equal(a, b) and torch.equal(a, c)
    assert float(la) == float(lb) == float(lc)
    assert len(rec) == GEOM.n_layer and all(k.dim() == 4 for k, _ in rec.values())


def test_measure_actually_loads_records(tmp_path, cache_dir):
    """`measure` is the only caller of the pack loader in this module, and for its whole life it
    called `get_batch_records(split, 1, i, device=dev)` -- four arguments to a two-argument
    method -- so it would have raised TypeError on its first record. Nothing caught it because
    every other test here builds its own batch and calls `splice_once` directly. This one goes
    through `measure`, which is what a round would actually run."""
    corpus = make_synthetic(tmp_path / "data", n_records=40, block=160)
    spec = synth_spec(corpus, seq_coord(), depth_coord())
    m = _ready(spec)
    run = tmp_path / "run"
    run.mkdir()
    torch.save({"model": m.state_dict()}, run / "ckpt_best.pt")

    out = splice.measure(spec, str(run), records=4, device="cpu")
    assert out["records"] > 0, out
    assert set(out) >= {"records", "sites", "damage"}
    # `records` is a ceiling, not a demand: a split smaller than the ask must not over-read.
    big = splice.measure(spec, str(run), records=10_000, device="cpu")
    from imprinter.pack import ImprintedPack
    lo, hi = ImprintedPack.for_spec(spec).splits["val"]
    assert big["records"] <= hi - lo
