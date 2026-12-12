"""``Spec.task == "classify"``: predict the RECORD's label, not its next token.

Why this exists. Almost every published benchmark in every domain this tool might touch is a
classification task, so a coordinate's worth measured only as next-token loss is measured in units
nobody else reports. The round-six DNA result is the case that forced it: a period-3 rotation is
worth 2.2 millinats of language-modelling loss (0.22% perplexity), while on the same corpus's
published classification benchmark the same signal is worth about 2.4 accuracy points -- most of
the published distance between a CNN baseline and HyenaDNA. Those are the same mechanism measured
in two units, and only one of them is comparable with the literature.

**What this deliberately does NOT change.** The imprint. Every route, extractor, statistic, floor
and predicate. A coordinate means the same thing whatever is predicted from it, which is exactly
the property that makes a classification result and a language-modelling result on one coordinate
comparable with each other. The statistics layer needed no change at all: a contrast names
whichever metric it wants and the scorer reads that key out of the log.
"""
import json
import os

import numpy as np
import pytest
import torch

from imprinter.model import ImprintedGPT
from imprinter.pack import ImprintedPack
from imprinter.spec import Spec
from imprinter.verbs.build import build
from tests.refs import GEOM, SCHED, make_fields, make_labelled, seq_coord

CPU = torch.device("cpu")


def _ready(corpus, task="classify", coords=None):
    spec = Spec(corpus, GEOM, SCHED, coords if coords is not None else (seq_coord(),),
                task=task, name="cls")
    assert not [f for f in build(spec) if f.level == "error"]
    return spec, ImprintedPack.for_spec(spec)


# ------------------------------------------------------------------ the batch and the targets

def test_a_classify_batch_targets_the_label_and_keeps_the_whole_record(tmp_path, cache_dir):
    """Two differences from a language-modelling batch and only two: ``y`` is one label per
    record, and ``x`` keeps the record's last token because there is no next-token target to
    shift against and the final base is as informative as any other."""
    corpus = make_labelled(tmp_path)
    spec, pack = _ready(corpus)
    ix = [0, 1, 2, 3]
    x, y, pos, cont, lengths = pack.get_batch_records(ix, CPU)
    assert y.shape == (len(ix),) and y.dtype == torch.long
    assert [int(v) for v in y] == [int(pack.labels[r]) for r in ix]
    toks = np.asarray(pack.tokens)
    for i, r in enumerate(ix):
        a, b = int(pack.tok_off[r]), int(pack.tok_off[r + 1])
        assert int(lengths[i]) == b - a, "a classify batch keeps the whole record"
        assert np.array_equal(x[i, :b - a].numpy(), toks[a:b].astype(np.int64))
    assert pos["seq"].shape == x.shape
    assert cont is None


def test_lengths_find_the_last_real_position_in_a_ragged_batch(tmp_path, cache_dir):
    """The records differ in length, so the batch pads -- and a classifier that pooled at
    ``t - 1`` would read padding for every record but the longest. This is the test that would
    fail if the pooling position were guessed instead of carried."""
    corpus = make_labelled(tmp_path)
    spec, pack = _ready(corpus)
    ix = list(range(8))
    x, y, pos, cont, lengths = pack.get_batch_records(ix, CPU)
    lens = [int(pack.tok_off[r + 1]) - int(pack.tok_off[r]) for r in ix]
    assert len(set(lens)) > 1, "the fixture must produce a ragged batch"
    assert [int(v) for v in lengths] == lens
    assert int(lengths.max()) == x.shape[1]
    for i, n in enumerate(lens):
        assert (x[i, n:] == corpus.eot).all(), "past the record, x is padding"


def test_a_language_model_batch_is_unchanged(tmp_path, cache_dir):
    """The same corpus read as a language model: ``y`` is per-token next tokens again and ``x``
    drops the last token, exactly as before this task existed."""
    corpus = make_labelled(tmp_path)
    spec, pack = _ready(corpus, task="read")
    x, y, pos, cont, lengths = pack.get_batch_records([0, 1], CPU)
    assert y.shape == x.shape
    toks = np.asarray(pack.tokens)
    a, b = int(pack.tok_off[0]), int(pack.tok_off[1])
    assert int(lengths[0]) == b - a - 1
    assert np.array_equal(y[0, :b - a - 1].numpy(), toks[a + 1:b].astype(np.int64))


# ------------------------------------------------------------------------------- the model

def test_the_head_produces_one_logit_vector_per_record(tmp_path, cache_dir):
    """``(B, n_classes)``, not ``(B, t, vocab)``. The shape difference is deliberate: a
    classifier's output cannot be fed to anything expecting per-token logits without failing
    loudly."""
    corpus = make_labelled(tmp_path)
    spec, pack = _ready(corpus)
    x, y, pos, cont, lengths = pack.get_batch_records([0, 1, 2], CPU)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    assert model.cls_head is not None and model.cls_head.out_features == corpus.n_classes
    logits, loss = model(x, y, pos=pos, lengths=lengths)
    assert logits.shape == (3, corpus.n_classes)
    assert loss.shape == () and torch.isfinite(loss)
    # Chance for a balanced two-class problem, to three places: an untrained head must not
    # already know anything.
    assert abs(float(loss.detach()) - np.log(corpus.n_classes)) < 0.35


def test_the_head_pools_the_last_real_position(tmp_path, cache_dir):
    """Attention here is CAUSAL, so only the final position has seen the whole record and a mean
    over positions would average one full view with many partial ones. This pins that the pooled
    state is the last real position's, not the last padded one's."""
    corpus = make_labelled(tmp_path)
    spec, pack = _ready(corpus)
    x, y, pos, cont, lengths = pack.get_batch_records(list(range(8)), CPU)
    torch.manual_seed(0)
    model = ImprintedGPT(spec).eval()
    with torch.no_grad():
        got, _ = model(x, y, pos=pos, lengths=lengths)
        # The same records one at a time, each trimmed to its own length: no padding exists, so
        # the last position is unambiguous. A model pooling padding would disagree here.
        for i in range(x.shape[0]):
            n = int(lengths[i])
            one, _ = model(x[i:i + 1, :n], y[i:i + 1],
                           pos={k: v[i:i + 1, :n] for k, v in pos.items()},
                           lengths=lengths[i:i + 1])
            assert torch.allclose(got[i], one[0], atol=1e-5), i


def test_a_classify_forward_without_lengths_is_refused(tmp_path, cache_dir):
    """Guessing ``t - 1`` would read padding for every record shorter than the batch's longest --
    a silent, length-dependent corruption of exactly the records a bucketed batch mixes."""
    corpus = make_labelled(tmp_path)
    spec, pack = _ready(corpus)
    x, y, pos, cont, lengths = pack.get_batch_records([0, 1], CPU)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    with pytest.raises(ValueError, match="needs the batch's record lengths"):
        model(x, y, pos=pos)


def test_per_token_targets_handed_to_a_classifier_are_refused(tmp_path, cache_dir):
    corpus = make_labelled(tmp_path)
    spec, pack = _ready(corpus)
    x, y, pos, cont, lengths = pack.get_batch_records([0, 1], CPU)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    with pytest.raises(ValueError, match="must be \\(B,\\) class indices"):
        model(x, torch.zeros_like(x), pos=pos, lengths=lengths)


def test_a_language_model_grows_no_classification_head(tmp_path, cache_dir):
    """Registered last and only for ``task="classify"``, so a language-modelling arm makes no RNG
    draw on its account and every arm id and number already measured is untouched."""
    corpus = make_fields(tmp_path)
    spec, pack = _ready(corpus, task="read")
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    assert model.cls_head is None
    assert not [n for n in model.state_dict() if "cls_head" in n]


def test_the_head_receives_gradient_and_the_loss_falls(tmp_path, cache_dir):
    """The fixture's label is learnable from the tokens, so a few steps must reduce the loss. If
    they did not, the head would be reading something that does not depend on the record."""
    corpus = make_labelled(tmp_path)
    spec, pack = _ready(corpus)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ix = list(range(0, 40))
    x, y, pos, cont, lengths = pack.get_batch_records(ix, CPU)
    first = None
    for _ in range(25):
        logits, loss = model(x, y, pos=pos, lengths=lengths)
        opt.zero_grad(); loss.backward()
        assert model.cls_head.weight.grad.abs().sum() > 0
        opt.step()
        first = float(loss) if first is None else first
    assert float(loss) < first - 0.05, (first, float(loss))


# --------------------------------------------------------------------------------- refusals

def test_classify_on_an_unlabelled_corpus_is_refused(tmp_path, cache_dir):
    corpus = make_fields(tmp_path)
    spec = Spec(corpus, GEOM, SCHED, (seq_coord(),), task="classify", name="cls")
    codes = {f.code for f in spec.validate() if f.level == "error"}
    assert "CLASSIFY_NEEDS_LABELS" in codes
    with pytest.raises(ValueError, match="nothing to predict"):
        ImprintedPack(corpus, {}, task="classify")


def test_labels_present_but_unused_is_a_warning_not_a_silent_pass(tmp_path, cache_dir):
    """A labelled corpus trained as a language model is a legitimate thing to do -- it is how the
    specificity control is measured -- but the result is next-token loss and must not be reported
    against a classification benchmark. Hence a warning that says so."""
    corpus = make_labelled(tmp_path)
    spec = Spec(corpus, GEOM, SCHED, (seq_coord(),), task="read", name="lm")
    f = [f for f in spec.validate() if f.code == "LABELS_UNUSED"]
    assert len(f) == 1 and f[0].level == "warn"
    assert "classification benchmark" in f[0].message


def test_a_label_count_disagreement_between_spec_and_pack_is_refused(tmp_path, cache_dir):
    corpus = make_labelled(tmp_path)
    p = os.path.join(corpus.pack, "meta.json")
    m = json.load(open(p)); m["n_classes"] = 3; json.dump(m, open(p, "w"))
    with pytest.raises(ValueError, match="n_classes 3 != corpus n_classes 2"):
        ImprintedPack(corpus, {}, task="classify")


def test_a_missing_labels_file_is_refused_at_open(tmp_path, cache_dir):
    corpus = make_labelled(tmp_path)
    os.remove(os.path.join(corpus.pack, "labels.npy"))
    with pytest.raises(ValueError, match="no labels.npy"):
        ImprintedPack(corpus, {}, task="classify")


def test_a_label_outside_the_class_range_is_refused(tmp_path, cache_dir):
    """A label out of range would index the head's rows out of bounds, or worse, silently train
    one class as another."""
    corpus = make_labelled(tmp_path)
    p = os.path.join(corpus.pack, "labels.npy")
    a = np.load(p); a[3] = 7; np.save(p, a)
    with pytest.raises(ValueError, match="labels run 0..7"):
        ImprintedPack(corpus, {}, task="classify")


# ------------------------------------------------------------- the statistics layer, unchanged

def test_the_statistics_layer_reads_a_classification_metric_unchanged(tmp_path, cache_dir):
    """The reason this feature is small: a contrast names whichever metric it wants and the
    scorer reads that key out of the training log. So a classification family is scored by
    exactly the machinery a language-modelling family is -- **provided the metric is
    lower-is-better**, which is why the log carries ``cls_err`` and not only ``cls_acc``.
    """
    from imprinter.stats.family import Contrast
    from imprinter.stats.paired import read_curve
    log = tmp_path / "train.jsonl"
    rows = [{"step": 0, "val_cls_err": 0.50, "val_cls_acc": 0.50},
            {"step": 1, "val_cls_err": 0.31, "val_cls_acc": 0.69},
            {"step": 2, "val_cls_err": 0.24, "val_cls_acc": 0.76}]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    curve = read_curve(str(log), metric="val_cls_err")
    assert curve == [(0, 0.50), (1, 0.31), (2, 0.24)]
    # The split guard still applies: a test-split contrast must read a test_ metric.
    c = Contrast("a", "b", metric="val_cls_err", split="test")
    assert "val_cls_err" in c.key()


def test_error_not_accuracy_is_what_selection_reads(tmp_path, cache_dir):
    """Every predicate, selection rule and floor here assumes lower is better: ``at="best"`` is
    the arm's LOWEST value of the metric and a hypothesis reads ``mean(...) < 0``. Logging error
    keeps that true. Accuracy is logged because it is what a benchmark quotes, and nothing
    selects on it -- so these two must always be complements."""
    from imprinter.stats.paired import read_curve
    log = tmp_path / "t.jsonl"
    rows = [{"step": s, "val_cls_err": e, "val_cls_acc": 1.0 - e}
            for s, e in ((0, 0.5), (1, 0.4), (2, 0.45))]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    err = dict(read_curve(str(log), metric="val_cls_err"))
    acc = dict(read_curve(str(log), metric="val_cls_acc"))
    assert set(err) == set(acc)
    for step in err:
        assert abs(err[step] + acc[step] - 1.0) < 1e-12
    assert min(err, key=lambda k: err[k]) == max(acc, key=lambda k: acc[k])
