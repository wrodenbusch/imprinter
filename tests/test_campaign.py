import dataclasses

from imprinter.campaign import Campaign
from imprinter.spec import Spec
from tests.refs import M1


def test_load_and_check_arm():
    c = Campaign.load(f"{M1}/campaign.json")
    assert c.budget_gpu_hours == 16.0 and c.hours_per_run == 1.1
    assert c.floors["pooled:py"] == 0.002035
    spec = Spec.from_json(open(f"{M1}/depth.json").read())
    assert c.check_arm(spec) == []
    other = dataclasses.replace(spec, schedule=dataclasses.replace(spec.schedule, learning_rate=6e-4))
    assert any("schedule" in p for p in c.check_arm(other))


def test_round_trip(tmp_path):
    c = Campaign.load(f"{M1}/campaign.json")
    p = tmp_path / "c.json"
    p.write_text(c.to_json())
    assert Campaign.load(str(p)) == c
    assert Campaign.load(str(p)).dir == str(tmp_path) and '"dir"' not in c.to_json()
    assert c.dir == M1 and c.data_source == "private"


def test_terms_pin_detects_the_changes_agents_actually_made(tmp_path):
    """Two round-3 agents edited their own campaign.json: one cut budget_gpu_hours 20 -> 5, one
    repointed corpus.structure and dropped max_iters. The pin names both."""
    from imprinter import campaign as cm
    root = tmp_path / "runs"
    c = dataclasses.replace(Campaign.load(f"{M1}/campaign.json"), root=str(root))
    tid = cm.pin(c)
    assert cm.changed_terms(c) == []
    assert cm.pin(c) == tid                             # pinning twice is not re-pinning

    cut = dataclasses.replace(c, budget_gpu_hours=5.0)
    changed = cm.changed_terms(cut)
    assert len(changed) == 1 and "budget_gpu_hours" in changed[0]
    assert "16.0" in changed[0] and "5.0" in changed[0]   # pinned AND current, both named
    assert cm.terms_id(cut) != tid

    slower = dataclasses.replace(c, schedule=dataclasses.replace(c.schedule, max_iters=1200))
    assert any("schedule" in p for p in cm.changed_terms(slower))

    # notes are prose for a human; amending them changes no measurement
    assert cm.changed_terms(dataclasses.replace(c, notes="amended by the operator")) == []

    # re-pinning is allowed, recorded, and makes the new terms the terms
    assert cm.pin(cut, overwrite=True) == cm.terms_id(cut)
    assert cm.changed_terms(cut) == [] and cm.changed_terms(c) != []
    assert len(open(str(root / "campaign.pin.log")).read().strip().splitlines()) == 2


def test_unpinned_is_not_changed(tmp_path):
    """Every campaign predating this control has no pin. That must read as 'nobody pinned it',
    not as 'the terms changed' -- otherwise the control retroactively refuses live work."""
    from imprinter import campaign as cm
    c = dataclasses.replace(Campaign.load(f"{M1}/campaign.json"), root=str(tmp_path / "empty"))
    assert cm.changed_terms(c) == []


def test_a_confirmation_campaign_that_reads_no_test_records_cannot_be_pinned():
    """Three confirm campaigns shipped with eval_test_records=0 -- copied from a search
    campaign's JSON, with adopt_schedule added and the test split forgotten. Each would have
    produced a 'confirmation' measured on the validation split it had already searched on."""
    c = Campaign.load(f"{M1}/campaign.json")
    sched = dataclasses.replace(c.schedule, eval_test_records=0)

    blind = dataclasses.replace(c, name="r-confirm", single_family=True,
                                adopt_schedule=True, schedule=sched)
    assert any("eval_test_records=0" in p for p in blind.problems())
    # single_family alone is enough; so is the -confirm suffix alone.
    assert dataclasses.replace(blind, name="r-x").problems()
    assert dataclasses.replace(blind, single_family=False).problems()

    seeing = dataclasses.replace(blind, schedule=dataclasses.replace(sched, eval_test_records=512))
    assert seeing.problems() == []
    # A SEARCH campaign is meant to read no test records, so the same terms are fine there.
    assert dataclasses.replace(c, name="r", single_family=False, schedule=sched).problems() == []
