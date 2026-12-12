# tests/test_canary.py
"""The propose-time leak canary: an agent-written (file:) coordinate whose held-out val lookup
gain exceeds 1.5x the built-in dihedral reference's (+0.01 nats), or whose lookup top-1 accuracy
exceeds 0.90, is refused COORDINATE_LEAK, with the measured numbers in the ledger."""
import dataclasses

from imprinter import resolve
from imprinter.agent.api import Accepted, ArmProposal, Harness, Proposal, Refusal, Refused
from imprinter.campaign import Campaign
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            Provenance, RotaryAllocation, Site, Spec, _to_jsonable)
from imprinter.stats.family import Contrast, Floor, Hypothesis
from tests.refs import GEOM, SCHED, make_fields, seq_coord

COMP = '''
import numpy as np
from imprinter import api


def _shift(v):
    v = np.asarray(v, np.float32)
    out = np.full_like(v, np.nan)
    out[:-1] = v[1:]
    return out


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float")
def next_token(rec):
    return _shift(rec.fields["burial"])          # burial == the token in make_fields: a leak


@api.coordinate(api=1, version=1, kind=api.Kind.CYCLIC, dtype="float", width=2)
def torsions(rec):
    return _shift(rec.fields["dihedral"])        # the same information as the reference
'''


def coord(name, fn, kind, width):
    return Coordinate(name, ExtractorRef(name, fn=fn), kind, Site.ROTARY,
                      RotaryAllocation(1, presence=False), Provenance.DECLARED,
                      InferenceRule(InferenceMode.FROM_SOURCE), width=width)


def setup(tmp_path, monkeypatch):
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "c.py").write_text(COMP)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    corpus = make_fields(tmp_path / "d")
    ref = Coordinate("dihedral", ExtractorRef("field", params={"name": "dihedral", "shift": 1}),
                     Kind.CYCLIC, Site.ROTARY, RotaryAllocation(1, presence=False),
                     Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2)
    canary = {"reference": _to_jsonable(ref), "bins": 24, "lo": -3.141592653589793,
              "hi": 3.141592653589793, "gain_ratio": 1.5, "gain_margin": 0.01, "max_acc": 0.90}
    c = Campaign("f", str(tmp_path / "runs"), corpus, GEOM, SCHED, 100.0, 0.01, (0, 1),
                 {"declared": 0.01}, leak_canary=canary, dir=str(tmp_path))
    return Harness(c), corpus


def propose(h, corpus, name, kind, width):
    fn = resolve.canonical(f"file:components/c.py:{name}")
    arms = {"seq": Spec(corpus, GEOM, SCHED, (seq_coord(),), name="s"),
            "x": Spec(corpus, GEOM, SCHED, (seq_coord(), coord(name, fn, kind, width)), name="x")}
    return h.propose(Proposal("f", Hypothesis("x helps", "mean('x vs seq') < 0"),
                              tuple(ArmProposal(k, v) for k, v in arms.items()),
                              (Contrast("x", "seq", label="x vs seq"),), (0, 1), Floor("declared", 0.01)))


def test_a_coordinate_equal_to_the_next_token_is_refused(tmp_path, cache_dir, monkeypatch):
    h, corpus = setup(tmp_path, monkeypatch)
    out = propose(h, corpus, "next_token", Kind.METRIC, 1)
    assert isinstance(out, Refused) and Refusal.COORDINATE_LEAK in {r for r, _ in out.reasons}
    e = h.ledger.latest("f")[out.family_id]
    m = e.canary["next_token"]
    assert m["acc"] > 0.90 and m["gain"] > m["threshold"] and "reference_gain" in m


def test_the_dihedral_passes(tmp_path, cache_dir, monkeypatch):
    h, corpus = setup(tmp_path, monkeypatch)
    out = propose(h, corpus, "torsions", Kind.CYCLIC, 2)
    assert isinstance(out, Accepted), out
    m = h.ledger.latest("f")[out.family_id].canary["torsions"]
    assert m["gain"] <= m["threshold"] and m["acc"] <= 0.90


def test_canary_off_without_config_and_for_builtins(tmp_path, cache_dir, monkeypatch):
    h, corpus = setup(tmp_path, monkeypatch)
    # its own root: a campaign with the canary off is a different campaign from one with it on,
    # and the terms pin in a shared root would (rightly) refuse the second as an edit of the first
    h2 = Harness(dataclasses.replace(h.campaign, leak_canary={}, root=str(tmp_path / "off")))
    assert isinstance(propose(h2, corpus, "next_token", Kind.METRIC, 1), Accepted)


def test_the_ledger_says_when_the_canary_is_off(tmp_path, cache_dir, monkeypatch):
    h, corpus = setup(tmp_path, monkeypatch)
    h2 = Harness(dataclasses.replace(h.campaign, leak_canary={}, root=str(tmp_path / "off")))
    out = propose(h2, corpus, "torsions", Kind.CYCLIC, 2)
    assert h2.ledger.latest("f")[out.family_id].canary == {"off": "the campaign sets no leak_canary"}


COMP_EVASIVE = '''
import numpy as np
from imprinter import api


def _shift(v):
    v = np.asarray(v, np.float32)
    out = np.full_like(v, np.nan)
    out[:-1] = v[1:]
    return out


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=2)
def wide_second(rec):
    nxt = _shift(rec.fields["burial"])
    return np.stack([nxt, np.arange(len(nxt), dtype=np.float32) * 100.0], 1)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float")
def outlier(rec):
    v = _shift(rec.fields["burial"])
    v[0] = 1e6
    return v
'''


def test_a_leak_hidden_by_a_wide_channel_or_an_outlier_is_refused(tmp_path, cache_dir, monkeypatch):
    h, corpus = setup(tmp_path, monkeypatch)
    (tmp_path / "components" / "c.py").write_text(COMP_EVASIVE)
    for name, width in (("wide_second", 2), ("outlier", 1)):
        out = propose(h, corpus, name, Kind.METRIC, width)
        assert isinstance(out, Refused) and Refusal.COORDINATE_LEAK in {r for r, _ in out.reasons}, name


def test_changed_campaign_refuses_propose_and_run(tmp_path, monkeypatch):
    """The terms pin: a campaign.json edited after the root was pinned stops the search.

    This is the control for what two round-3 agents did -- one cut its own GPU-hour budget, one
    repointed its corpus at a directory it had built itself. Reading verbs must still work, so
    the refusal does not hide results already measured under the real terms."""
    import os
    import pytest
    from imprinter import campaign as cm
    from imprinter.agent.api import HarnessRefusal, Refusal
    h, corpus = setup(tmp_path, monkeypatch)
    assert h.changed_terms == []                            # first Harness pinned the root
    assert os.path.exists(cm.pin_path(h.root))

    cut = Harness(dataclasses.replace(h.campaign, budget_gpu_hours=5.0))
    assert any("budget_gpu_hours" in p for p in cut.changed_terms)
    for verb in (lambda: cut.propose(object()), lambda: cut.run("deadbeef")):
        with pytest.raises(HarnessRefusal) as e:
            verb()
        assert e.value.code is Refusal.CAMPAIGN_CHANGED
        assert "budget_gpu_hours" in e.value.message     # says WHAT changed, not just that it did
    cut.space()                                          # a reading verb is not refused
