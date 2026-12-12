"""Opening and closing a round: the record that makes a result readable six months later.

What these tests are really defending is a set of refusals. A round record is only worth having if
it cannot be written in a misleading shape, and the three shapes that matter are: a question
written after the fact, an unstated verdict, and an improvement with no size. Each is refused, and
each refusal is tested here rather than trusted.
"""
import json
import os

import pytest

from imprinter import rounds as R
from imprinter.spec import Spec
from tests.refs import GEOM, SCHED, make_fields, seq_coord

def _campaign(tmp_path, corpus, name="t"):
    """A campaign.json plus one spec beside it, which is the shape ``open`` resolves from."""
    d = tmp_path / name
    (d / "specs").mkdir(parents=True)
    spec = Spec(corpus, GEOM, SCHED, (seq_coord(),), name="arm_one",
                notes="the only arm")
    (d / "specs" / "a.json").write_text(spec.to_json() + "\n")
    from imprinter.campaign import Campaign
    c = Campaign(name=name, root=str(tmp_path / f"runs-{name}"), corpus=corpus, geometry=GEOM,
                 schedule=SCHED, budget_gpu_hours=1.0, hours_per_run=0.01,
                 seeds_available=(0, 1), device="cpu",
                 notes="a campaign for the round tests")
    (d / "campaign.json").write_text(c.to_json())
    return str(d / "campaign.json")


# --------------------------------------------------------------------------------- refusals

def test_a_round_without_a_question_is_refused(tmp_path, cache_dir):
    """**The refusal this whole module exists for.** A round that states its question at the end
    states whichever question the results happened to answer, so the question is required before
    anything runs and is never defaulted."""
    p = _campaign(tmp_path, make_fields(tmp_path))
    with pytest.raises(R.RoundError, match="needs a --question"):
        R.open_round("r9", "Round 9", "", [p], root=str(tmp_path / "rounds"))
    with pytest.raises(R.RoundError, match="needs a --question"):
        R.open_round("r9", "Round 9", "   ", [p], root=str(tmp_path / "rounds"))


def test_a_round_without_a_label_or_a_campaign_is_refused(tmp_path, cache_dir):
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    with pytest.raises(R.RoundError, match="needs a --label"):
        R.open_round("r9", "", "does it?", [p], root=rr)
    with pytest.raises(R.RoundError, match="at least one --campaign"):
        R.open_round("r9", "Round 9", "does it?", [], root=rr)
    with pytest.raises(R.RoundError, match="no campaign file"):
        R.open_round("r9", "Round 9", "does it?", [str(tmp_path / "nope.json")], root=rr)


def test_reopening_a_round_needs_overwrite(tmp_path, cache_dir):
    """The original question is the thing most worth not losing, so replacing it is deliberate."""
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    R.open_round("r9", "Round 9", "does it?", [p], root=rr)
    with pytest.raises(R.RoundError, match="already exists"):
        R.open_round("r9", "Round 9", "a different question", [p], root=rr)
    card, _ = R.open_round("r9", "Round 9", "a different question", [p], root=rr, overwrite=True)
    assert card.question == "a different question"


def test_closing_needs_an_open_round(tmp_path, cache_dir):
    with pytest.raises(R.RoundError, match="no open.json"):
        R.close_round("never-opened", {"improved": False, "conclusion": "x"},
                      root=str(tmp_path / "rounds"))


def test_improved_must_be_stated_explicitly(tmp_path, cache_dir):
    """Not defaulted to false, and not omittable. It is the one thing a reader looks for, and a
    round that leaves it out reads as a success to anyone skimming."""
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    R.open_round("r9", "Round 9", "does it?", [p], root=rr)
    with pytest.raises(R.RoundError, match="must be stated explicitly"):
        R.close_round("r9", {"conclusion": "it did not"}, root=rr)
    with pytest.raises(R.RoundError, match="must be stated explicitly"):
        R.close_round("r9", {"improved": None, "conclusion": "it did not"}, root=rr)


def test_a_conclusion_in_the_researchers_own_words_is_required(tmp_path, cache_dir):
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    R.open_round("r9", "Round 9", "does it?", [p], root=rr)
    with pytest.raises(R.RoundError, match="`conclusion` is required"):
        R.close_round("r9", {"improved": False}, root=rr)


def test_an_improvement_needs_a_size_and_a_predicate(tmp_path, cache_dir):
    """An improvement with no size is not a result, and a predicate quoted after the fact is not
    a pre-registration. Both are required only when ``improved`` is true, because a null round
    has no headline to state."""
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    R.open_round("r9", "Round 9", "does it?", [p], root=rr)
    with pytest.raises(R.RoundError, match="headline.nats` is required"):
        R.close_round("r9", {"improved": True, "conclusion": "it did"}, root=rr)
    with pytest.raises(R.RoundError, match="predicate.text` is required"):
        R.close_round("r9", {"improved": True, "conclusion": "it did",
                             "headline": {"nats": -0.01}}, root=rr)
    # A null round needs neither.
    out, _ = R.close_round("r9", {"improved": False, "conclusion": "nothing moved"}, root=rr)
    assert out.improved is False and out.headline == {}


# ------------------------------------------------------------------------ the resolved facts

def test_open_resolves_the_dataset_rather_than_asking_for_it(tmp_path, cache_dir):
    """Every fact a human retypes can drift from the thing it describes, so the size, the licence,
    the split and the fingerprint state are read from the pack and the corpus."""
    corpus = make_fields(tmp_path)
    p = _campaign(tmp_path, corpus)
    card, path = R.open_round("r9", "Round 9", "does it?", [p],
                              root=str(tmp_path / "rounds"))
    d = card.campaigns[0]["dataset"]
    assert d["name"] == corpus.name and d["pack"] == corpus.pack
    assert d["block_size"] == corpus.block_size and d["vocab_size"] == corpus.vocab_size
    assert d["split"]["train"] == 30 and d["split"]["val"] == 6
    # Not content-addressed, so there is nothing to verify and the record says so rather than
    # claiming a verification it did not do.
    assert d["content_addressed"] is False and d["bytes_verified"] is None
    assert json.loads(open(path).read())["question"] == "does it?"


def test_open_records_the_arm_configuration_in_full(tmp_path, cache_dir):
    """"The config details of each experiment" -- so a reader can see what was actually run
    without opening a spec file."""
    p = _campaign(tmp_path, make_fields(tmp_path))
    card, _ = R.open_round("r9", "Round 9", "does it?", [p], root=str(tmp_path / "rounds"))
    arms = card.campaigns[0]["arms"]
    assert len(arms) == 1 and arms[0]["name"] == "arm_one"
    assert arms[0]["arm_id"] and arms[0]["task"] == "read"
    assert arms[0]["schedule"]["max_iters"] == SCHED.max_iters
    c = arms[0]["coordinates"][0]
    assert c["name"] == "seq" and c["site"] == "rotary" and "RotaryAllocation" in c["allocation"]


def test_open_states_the_training_regime_because_it_decides_the_scale(tmp_path, cache_dir):
    """This project's own result is ~20% perplexity from a coordinate when a model is trained from
    scratch, ~7% fine-tuned and 0.04% frozen. Which regime a number came from is therefore the
    first thing a reader needs, so the record says it outright."""
    p = _campaign(tmp_path, make_fields(tmp_path))
    card, _ = R.open_round("r9", "Round 9", "does it?", [p], root=str(tmp_path / "rounds"))
    m = card.campaigns[0]["model"]
    assert m["pretrained"] is False and m["trained"] == "from scratch"
    assert m["geometry"] == {"n_layer": GEOM.n_layer, "n_head": GEOM.n_head,
                             "n_embd": GEOM.n_embd}


def test_a_doi_and_a_hub_locator_both_become_links(tmp_path, cache_dir):
    """The user-facing requirement was a link to the dataset. A DOI is how science cites data and
    an ``hf://`` locator is how this harness pins it; neither is clickable as written."""
    assert R._source_link("", "10.5281/zenodo.16605299") == \
        "https://doi.org/10.5281/zenodo.16605299"
    assert R._source_link("hf://datasets/org/name@abc123") == \
        "https://huggingface.co/datasets/org/name/tree/abc123"
    assert R._source_link("https://example.org/data") == "https://example.org/data"
    assert R._source_link("some-local-path") == ""


# -------------------------------------------------------------------------------- the units

def test_the_perplexity_percent_is_computed_and_positive_means_better(tmp_path, cache_dir):
    """Nats is what the harness measures; perplexity percent is what the field reports, and a
    round whose headline exists only in nats is one nobody outside this project can size. It is
    computed from the nats rather than supplied, so the two can never disagree -- and the sign
    convention is the one that cannot be misread."""
    import math
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    R.open_round("r9", "Round 9", "does it?", [p], root=rr)
    out, _ = R.close_round("r9", {"improved": True, "conclusion": "it did",
                                  "headline": {"nats": -0.0392},
                                  "predicate": {"text": "mean(x) < 0", "verdict": True}},
                           root=rr)
    want = round((1.0 - math.exp(-0.0392)) * 100.0, 4)
    assert out.headline["perplexity_pct"] == want
    assert want > 0, "an improvement must read as a POSITIVE perplexity reduction"
    assert "positive is better" in out.headline["perplexity_pct_means"]
    # And a regression reads negative.
    out2, _ = R.close_round("r9", {"improved": True, "conclusion": "worse",
                                   "headline": {"nats": +0.05},
                                   "predicate": {"text": "mean(x) < 0", "verdict": False}},
                            root=rr, overwrite=True)
    assert out2.headline["perplexity_pct"] < 0


# ------------------------------------------------------------------------------- the ordering

def test_rounds_are_ordered_by_round_number_not_by_when_the_record_was_written(tmp_path,
                                                                              cache_dir):
    """The opened timestamp is the obvious key and the wrong one: these records can be backfilled,
    and eight rounds of history written in the same minute would come out arbitrarily."""
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    for rid in ("r3", "m1", "r10", "r1-2", "r8-libero"):
        R.open_round(rid, f"label {rid}", "q", [p], root=rr)
    got = [r["round"] for r in R.discover(rr)]
    assert got == ["r10", "r8-libero", "r3", "r1-2", "m1"], got


def test_an_explicit_sequence_overrides_the_heuristic(tmp_path, cache_dir):
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    R.open_round("alpha", "Alpha", "q", [p], root=rr)
    R.open_round("r2", "Round 2", "q", [p], root=rr)
    d = os.path.join(rr, "alpha", "open.json")
    j = json.load(open(d))
    j["sequence"] = 99
    json.dump(j, open(d, "w"))
    assert [r["round"] for r in R.discover(rr)] == ["alpha", "r2"]


# ------------------------------------------------------------------------------ the dashboard

def test_the_dashboard_degrades_to_a_note_when_no_round_is_opened(tmp_path, cache_dir, monkeypatch):
    """Adding the section took nothing away: thirty-one campaigns predate these records and still
    appear in full below it."""
    from imprinter import dashboard
    monkeypatch.setenv(R.ENV_ROUNDS, str(tmp_path / "empty"))
    s = dashboard.rounds_section()
    assert "No round has been opened yet" in s and "imprint open" in s


def test_the_dashboard_card_leads_with_the_verdict(tmp_path, cache_dir, monkeypatch):
    from imprinter import dashboard
    p = _campaign(tmp_path, make_fields(tmp_path))
    rr = str(tmp_path / "rounds")
    monkeypatch.setenv(R.ENV_ROUNDS, rr)
    R.open_round("r9", "Round 9 - a test", "does the coordinate help?", [p], root=rr)
    s = dashboard.rounds_section()
    assert "still open" in s, "a round with no close-out has not concluded anything"
    assert "does the coordinate help?" in s
    R.close_round("r9", {"improved": True, "conclusion": "yes it did",
                         "headline": {"nats": -0.02, "contrast": "a vs b"},
                         "predicate": {"text": "mean('a vs b') < 0", "verdict": True}}, root=rr)
    s = dashboard.rounds_section()
    assert "improved the model" in s and "perplexity reduction" in s
    assert "1 opened, 1 closed" in s and "<b>1</b> improved" in s


def test_the_round_page_carries_the_question_the_data_and_the_arms(tmp_path, cache_dir,
                                                                  monkeypatch):
    from imprinter import dashboard
    corpus = make_fields(tmp_path)
    p = _campaign(tmp_path, corpus)
    rr = str(tmp_path / "rounds")
    monkeypatch.setenv(R.ENV_ROUNDS, rr)
    R.open_round("r9", "Round 9", "a question nobody should have to reconstruct", [p],
                 guidance=[str(tmp_path / "program.md")], root=rr)
    R.close_round("r9", {"improved": False, "conclusion": "nothing moved, and here is why",
                         "lessons": ["one lesson"], "refutations": ["one withdrawal"]}, root=rr)
    code, page = dashboard.round_page("r9", root=rr)
    assert code == 200
    for want in ("a question nobody should have to reconstruct", "nothing moved, and here is why",
                 "one lesson", "one withdrawal", "Datasets", "Every experiment, as configured",
                 "arm_one", corpus.name, "from scratch", "no improvement"):
        assert want in page, want
    # The guidance file does not exist, and the page says so rather than offering a dead link.
    assert "missing" in page
    assert dashboard.round_page("nope", root=rr)[0] == 404


# ------------------------------------------------- comparing two token streams (scored_span)

def test_scored_span_masks_the_same_positions_in_every_record(tmp_path, cache_dir):
    """The only honest way to compare a base-level model with a codon-level one.

    A base model over a 200-base record predicts bases 2..200; a codon model predicts codons
    2..66, which is bases 4..198, and never sees the two-base remainder. Their total
    log-likelihoods are over DIFFERENT bases -- about 2% of the record -- and the effects this
    project measures on that corpus are 0.2%, so the confound is ten times the signal. Scoring
    exactly the shared positions is what makes the contrast mean anything.
    """
    import dataclasses
    import numpy as np
    import torch
    from imprinter.pack import ImprintedPack
    from imprinter.verbs.build import build
    from tests.refs import GEOM, SCHED, make_fields, seq_coord
    from imprinter.spec import Spec
    corpus = dataclasses.replace(make_fields(tmp_path), scored_span=(3, 20))
    spec = Spec(corpus, GEOM, SCHED, (seq_coord(),), name="span")
    assert not [f for f in spec.validate() if f.level == "error"]
    assert not [f for f in build(spec) if f.level == "error"]
    pack = ImprintedPack.for_spec(spec)
    x, y, pos, cont, lengths = pack.get_batch_records([0, 1, 2, 3], torch.device("cpu"))
    toks = np.asarray(pack.tokens)
    for i in range(x.shape[0]):
        t = int(lengths[i])
        for p in range(t):
            scored = 3 <= p < 19          # a span of [3, 20) over positions scores y at 3..18
            assert (int(y[i, p]) != -1) == scored, (i, p, t, int(y[i, p]))
        assert (y[i, t:] == -1).all(), "padding stays unscored"


def test_an_out_of_range_span_is_refused(tmp_path, cache_dir):
    import dataclasses
    from imprinter.spec import Spec
    from tests.refs import GEOM, SCHED, make_fields, seq_coord
    c = make_fields(tmp_path)
    for bad in ((0, 0), (5, 3), (0, 999), (-1, 10)):
        s = Spec(dataclasses.replace(c, scored_span=bad), GEOM, SCHED, (seq_coord(),), name="b")
        assert "SCORED_SPAN_RANGE" in {f.code for f in s.validate() if f.level == "error"}, bad


def test_no_span_scores_every_position_exactly_as_before(tmp_path, cache_dir):
    """The feature must cost an unset corpus nothing."""
    import numpy as np
    import torch
    from imprinter.pack import ImprintedPack
    from imprinter.verbs.build import build
    from tests.refs import GEOM, SCHED, make_fields, seq_coord
    from imprinter.spec import Spec
    corpus = make_fields(tmp_path)
    assert corpus.scored_span is None
    spec = Spec(corpus, GEOM, SCHED, (seq_coord(),), name="nospan")
    assert not [f for f in build(spec) if f.level == "error"]
    pack = ImprintedPack.for_spec(spec)
    x, y, pos, cont, lengths = pack.get_batch_records([0, 1], torch.device("cpu"))
    for i in range(x.shape[0]):
        t = int(lengths[i])
        assert not (y[i, :t] == -1).any(), "every real position stays scored"
