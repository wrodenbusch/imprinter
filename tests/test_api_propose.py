"""propose(): every refusal, including the stats-dependent ones, is decided before acceptance."""
import numpy as np

from imprinter.agent.api import Accepted, ArmProposal, Harness, Proposal, Refusal, Refused
from imprinter.campaign import Campaign
from imprinter.extract import extractor
from imprinter.spec import (ABSENT, Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            Lookahead, NoAllocation, Provenance, RotaryAllocation, Site)
from imprinter.stats.family import Contrast, Floor, Hypothesis
from tests.refs import GEOM, SCHED, depth_coord, make_synthetic, seq_coord, synth_spec


@extractor("test_mostly_absent", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DERIVED)
def _mostly_absent(rec):
    out = np.where(rec.tok_node == 3, 1, ABSENT)       # ABSENT on most tokens
    return out.astype(np.int64)


def harness(tmp_path, budget=100.0):
    corpus = make_synthetic(tmp_path / "data")
    c = Campaign("synth", str(tmp_path / "runs"), corpus, GEOM, SCHED, budget, 0.01, (0, 1, 2),
                 {"declared": 0.01}, home=str(tmp_path))
    (tmp_path / "campaign.json").write_text(c.to_json())   # results.tsv and the CLI find it here
    return Harness(c), corpus


def proposal(arms, seeds=(0, 1)):
    return Proposal("synth", Hypothesis("depth helps", "mean('depth vs seq') < 0"),
                    tuple(ArmProposal(k, v) for k, v in arms.items()),
                    (Contrast("depth", "seq", label="depth vs seq"),), seeds,
                    Floor("declared", 0.01))


def codes(out):
    return {r for r, _ in out.reasons}


def test_accept_persists_and_ledgers(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    assert isinstance(out, Accepted), out
    fam, meta = h._load(out.family_id)
    assert set(fam.arms) == {"seq", "depth"} and meta["arm_costs"]["depth"]["rotated_planes"] == 6
    assert h.ledger.latest("synth")[out.family_id].status == "accepted"


def test_stats_refusal_happens_before_acceptance(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    cat = Coordinate("slot", ExtractorRef("test_mostly_absent"), Kind.CATEGORICAL, Site.ROTARY,
                     RotaryAllocation(2), Provenance.DERIVED, InferenceRule(InferenceMode.FROM_SOURCE))
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord(), cat)}))
    assert isinstance(out, Refused) and Refusal.ABSENT_CLASS in codes(out)
    assert h.ledger.latest("synth")[out.family_id].status == "refused"


def test_a_shared_arm_is_reused_not_rerun(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    seq = synth_spec(corpus, seq_coord())
    first = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    assert isinstance(first, Accepted) and first.new_runs == 4 and first.reused_runs == 0
    out = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord(planes=4))}))
    assert isinstance(out, Accepted) and out.new_runs == 2 and out.reused_runs == 2
    assert out.estimated_gpu_hours == 2 * 0.01
    assert h.ledger.latest("synth")[out.family_id].n_runs == 2


def test_a_failed_run_is_not_reused(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    seq = synth_spec(corpus, seq_coord())
    first = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    fam, _ = h._load(first.family_id)
    import json
    from imprinter.agent.api import _job_name
    json.dump({_job_name(seq.arm_id(), s): {"status": "failed"} for s in (0, 1)},
              open(f"{h.root}/jobs.json.state.json", "w"))           # the queue says it failed
    h._mark(fam, "abandoned")
    out = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord(planes=4))}))
    assert isinstance(out, Refused) and Refusal.DUPLICATE_ARM in codes(out)
    assert any("abandoned" in m for r, m in out.reasons if r is Refusal.DUPLICATE_ARM)


def test_none_site_unreferenced_has_its_own_code(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    mask = Coordinate("is_ref", ExtractorRef("test_mostly_absent"), Kind.CATEGORICAL, Site.NONE,
                      NoAllocation(), Provenance.DERIVED, InferenceRule(InferenceMode.FROM_SOURCE), range=2)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord(), mask)}))
    assert isinstance(out, Refused) and Refusal.NONE_SITE_UNREFERENCED in codes(out)


def test_budget(tmp_path, cache_dir):
    h, corpus = harness(tmp_path, budget=0.03)          # 2 arms x 2 seeds x 0.01 h = 0.04
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    assert Refusal.BUDGET in codes(out)


def _two_arms(h, corpus):
    return proposal({"seq": synth_spec(corpus, seq_coord()),
                     "depth": synth_spec(corpus, seq_coord(), depth_coord())})


def test_build_missing_file_refuses_cache_missing(tmp_path, cache_dir, monkeypatch):
    import imprinter.cache as cache
    h, corpus = harness(tmp_path)

    def boom(*a, **k):
        raise FileNotFoundError("no pack")
    monkeypatch.setattr(cache, "build", boom)
    out = h.propose(_two_arms(h, corpus))
    assert isinstance(out, Refused) and Refusal.CACHE_MISSING in codes(out)
    assert any("build failed: FileNotFoundError: no pack" in m for _, m in out.reasons)
    assert h.ledger.latest("synth")[out.family_id].status == "refused"


def test_build_other_error_refuses_spec_invalid(tmp_path, cache_dir, monkeypatch):
    import imprinter.cache as cache
    h, corpus = harness(tmp_path)

    def boom(*a, **k):
        raise ValueError("bad corpus")
    monkeypatch.setattr(cache, "build", boom)
    out = h.propose(_two_arms(h, corpus))
    assert isinstance(out, Refused) and Refusal.SPEC_INVALID in codes(out)
    assert h.ledger.latest("synth")[out.family_id].status == "refused"


def test_persist_failure_leaves_no_accepted_entry(tmp_path, cache_dir, monkeypatch):
    import pytest
    h, corpus = harness(tmp_path)

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(h, "_persist", boom)
    with pytest.raises(OSError):
        h.propose(_two_arms(h, corpus))
    assert not any(e.status == "accepted" for e in h.ledger.entries("synth"))


def test_a_shared_pair_belongs_to_the_family_that_queued_it_first(tmp_path, cache_dir):
    """Ruling 7's abandoned-pair refusal follows the first family to queue a pair, in ledger
    order, never the order family ids happen to sort."""
    h, corpus = harness(tmp_path)
    seq = synth_spec(corpus, seq_coord())
    first = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    second = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord(planes=4))}))
    assert isinstance(first, Accepted) and isinstance(second, Accepted)
    h._mark(h._load(second.family_id)[0], "abandoned")      # the later family failed
    pairs = h._queued_pairs()
    assert pairs[(seq.arm_id(), 0)] == (first.family_id, "accepted")
    third = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord(planes=3))}))
    assert isinstance(third, Accepted) and third.reused_runs == 2


def test_pairs_still_in_flight_in_an_abandoned_family_stay_reusable(tmp_path, cache_dir):
    """Abandoning a family does not cancel its queued jobs: its pending or running baselines
    are reused; only a failed or orphaned pair is refused."""
    import json
    from imprinter.agent.api import _job_name
    h, corpus = harness(tmp_path)
    seq = synth_spec(corpus, seq_coord())
    first = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    fam, _ = h._load(first.family_id)
    state = {_job_name(seq.arm_id(), 0): {"status": "running"}, _job_name(seq.arm_id(), 1): {"status": "pending"}}
    json.dump(state, open(f"{h.root}/jobs.json.state.json", "w"))
    h._mark(fam, "abandoned")
    ok = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord(planes=4))}))
    assert isinstance(ok, Accepted) and ok.reused_runs == 2, ok
    state[_job_name(seq.arm_id(), 0)] = {"status": "orphaned"}
    json.dump(state, open(f"{h.root}/jobs.json.state.json", "w"))
    bad = h.propose(proposal({"seq": seq, "depth": synth_spec(corpus, seq_coord(), depth_coord(planes=3))}))
    assert isinstance(bad, Refused) and any("orphaned" in m for _, m in bad.reasons)


def two(corpus):
    return {"seq": synth_spec(corpus, seq_coord()),
            "depth": synth_spec(corpus, seq_coord(), depth_coord())}


def test_a_predicate_must_read_a_contrast_this_family_measures(tmp_path, cache_dir):
    """Found in review, with a working exploit: a family with no contrasts and the predicate
    "1 == 1" scored zero rows, evaluated the constant, and returned a reportable verdict True --
    a favourable verdict for nothing at all, publishable as "the pre-registered predicate is
    True over paired seeds"."""
    h, corpus = harness(tmp_path)
    arms = tuple(ArmProposal(k, v) for k, v in two(corpus).items())
    out = h.propose(Proposal("synth", Hypothesis("the coordinate helps", "1 == 1"), arms,
                             (), (0, 1), Floor("declared", 0.01)))
    assert isinstance(out, Refused), out
    joined = " ".join(m for _, m in out.reasons)
    assert "at least one contrast" in joined, joined
    # a contrast, but a predicate that still reads none of them
    out = h.propose(Proposal("synth", Hypothesis("the coordinate helps", "1 == 1"), arms,
                             (Contrast("depth", "seq", label="depth vs seq"),), (0, 1),
                             Floor("declared", 0.01)))
    assert isinstance(out, Refused), out
    assert "names none of this family's contrasts" in " ".join(m for _, m in out.reasons)


def test_a_contrast_cannot_be_labelled_test_while_reading_validation(tmp_path, cache_dir):
    """Found in review. A contrast's split is part of its printed label and the scorer chooses
    data by metric alone, so split="test" with metric="val_nats_tok" is scored on validation and
    reported as test evidence -- the one substitution this design exists to prevent."""
    h, corpus = harness(tmp_path)
    arms = tuple(ArmProposal(k, v) for k, v in two(corpus).items())
    c = Contrast("depth", "seq", label="depth vs seq", metric="val_nats_tok", split="test")
    out = h.propose(Proposal("synth", Hypothesis("helps", f"mean({c.key()!r}) < 0"), arms,
                             (c,), (0, 1), Floor("declared", 0.01)))
    assert isinstance(out, Refused), out
    assert "the split is part of the label" in " ".join(m for _, m in out.reasons)


def test_the_campaigns_floor_and_seeds_are_not_the_agents_to_choose(tmp_path, cache_dir):
    """Found in review. The JSON loader takes a floor from campaign.floors and seeds from
    seeds_available, but Proposal carries both as plain fields: an agent calling propose()
    directly supplied seeds (10, 11) against an advertised 0-4 and a declared floor of 1e100,
    and both validated clean. The floor sets the MDE and the retrain's contrast bound."""
    h, corpus = harness(tmp_path)
    arms = tuple(ArmProposal(k, v) for k, v in two(corpus).items())
    hyp = Hypothesis("depth helps", "mean('depth vs seq') < 0")
    con = (Contrast("depth", "seq", label="depth vs seq"),)
    huge = h.propose(Proposal("synth", hyp, arms, con, (0, 1), Floor("declared", 1e100)))
    assert isinstance(huge, Refused) and "this campaign declares" in \
        " ".join(m for _, m in huge.reasons), huge
    gone = h.propose(Proposal("synth", hyp, arms, con, (0, 1), Floor("declared", 0.0)))
    assert isinstance(gone, Refused), gone
    made_up = h.propose(Proposal("synth", hyp, arms, con, (0, 1), Floor("pooled:synth", 0.01)))
    assert isinstance(made_up, Refused) and "not one this campaign offers" in \
        " ".join(m for _, m in made_up.reasons), made_up
    seeds = h.propose(Proposal("synth", hyp, arms, con, (10, 11), Floor("declared", 0.01)))
    assert isinstance(seeds, Refused) and "seeds_available" in \
        " ".join(m for _, m in seeds.reasons), seeds
    # and the honest proposal still goes through
    ok = h.propose(Proposal("synth", hyp, arms, con, (0, 1), Floor("declared", 0.01)))
    assert isinstance(ok, Accepted), ok
