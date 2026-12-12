# tests/test_results_tsv.py
"""results.tsv is the ledger as a table, rewritten after every terminal event; imprint wait blocks
until a family is complete or failed; the agent's identity comes from IMPRINTER_AGENT."""
import csv
import dataclasses
import json
import os

import pytest

from imprinter.agent import results_tsv
from imprinter.agent.api import Accepted, Refused
from tests.test_api_propose import harness, proposal
from tests.test_score_run import fake_logs
from tests.refs import depth_coord, seq_coord, synth_spec

COLS = ["family_id", "commit", "verdict", "mean", "q", "status", "description"]


def rows(h):
    with open(os.path.join(h.campaign.home, "results.tsv")) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_complete_and_refused_families_are_rows(tmp_path, cache_dir, monkeypatch):
    monkeypatch.setenv("IMPRINTER_AGENT", json.dumps({"name": "some-agent", "version": "1", "model": "m"}))
    h, corpus = harness(tmp_path)
    ok = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                             "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    assert isinstance(ok, Accepted)
    assert not os.path.exists(os.path.join(h.campaign.home, "results.tsv")) or rows(h) == []
    fake_logs(h, ok.family_id, {"seq": 3.0, "depth": 2.9})
    h.results(ok.family_id)                                  # marks it complete, writes scored/<fid>.json
    p = proposal({"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), depth_coord(planes=4))})
    p = dataclasses.replace(p, contrasts=tuple(dataclasses.replace(c, stat="pkg.mod:obj") for c in p.contrasts))
    bad = h.propose(p)                                       # STATISTIC_NOT_ALLOWED (Task 15)
    assert isinstance(bad, Refused)
    r = rows(h)
    assert list(r[0]) == COLS and [x["status"] for x in r] == ["complete", "refused"]
    assert r[0]["family_id"] == ok.family_id and r[0]["verdict"] == "True" and float(r[0]["mean"]) < 0
    assert r[1]["verdict"] == "" and r[1]["mean"] == "" and "\t" not in r[0]["description"]
    led = h.ledger.latest(h.campaign.name)
    assert led[ok.family_id].agent["name"] == "some-agent"    # recorded by the CLI path below too
    before = open(os.path.join(h.campaign.home, "results.tsv")).read()
    results_tsv.write(h)
    assert open(os.path.join(h.campaign.home, "results.tsv")).read() == before   # idempotent


def test_wait_returns_on_complete_and_on_failed(tmp_path, cache_dir, monkeypatch):
    from imprinter.agent import api as agent_api
    launched = []
    monkeypatch.setattr(agent_api.Harness, "_ensure_queue", lambda self: None)   # no real queue
    monkeypatch.setattr(agent_api.Harness, "run",
                        lambda self, fid: launched.append(fid) or self.status(fid))
    h, corpus = harness(tmp_path)
    ok = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                             "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) == 2:
            fake_logs(h, ok.family_id, {"seq": 3.0, "depth": 2.9})
    st = h.wait(ok.family_id, poll_s=7, sleep=sleep)
    assert st.status == "complete" and calls == [7, 7] and launched == [ok.family_id]  # it ran it
    assert rows(h)[0]["status"] == "complete"                # wait scored and marked it
    other = h.propose(proposal({"seq": synth_spec(corpus, seq_coord(6)),
                                "depth": synth_spec(corpus, seq_coord(6), depth_coord())}))
    with pytest.raises(TimeoutError):
        h.wait(other.family_id, poll_s=1, timeout_h=1 / 3600, sleep=lambda s: None,
               clock=iter(range(0, 10_000, 5)).__next__)


def test_the_cli_wait_exit_codes(tmp_path, cache_dir, monkeypatch, capsys):
    from imprinter import cli
    from imprinter.agent import api as agent_api
    monkeypatch.setattr(agent_api.Harness, "wait", lambda self, fid, **k: agent_api.Status(fid, "failed", {}, {}, 0.0))
    h, corpus = harness(tmp_path)
    assert cli.main(["wait", "abc", "--campaign", os.path.join(h.campaign.home, "campaign.json")]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_a_campaign_closed_to_agents_refuses_every_verb(tmp_path, cache_dir, monkeypatch, capsys):
    from imprinter import cli
    h, corpus = harness(tmp_path)
    path = os.path.join(h.campaign.home, "campaign.json")
    closed = dataclasses.replace(h.campaign, agent_readable=False)
    open(path, "w").write(closed.to_json())
    monkeypatch.setenv("IMPRINTER_AGENT", json.dumps({"name": "some-agent"}))
    for argv in (["ledger", "--campaign", path], ["space", "--campaign", path],
                 ["results", "abc", "--campaign", path], ["status", "abc", "--campaign", path]):
        assert cli.main(argv) == 3, argv
        assert json.loads(capsys.readouterr().out)["refused"] == "agent_unreadable"
    monkeypatch.delenv("IMPRINTER_AGENT")
    assert cli.main(["ledger", "--campaign", path]) == 0                     # the controller may
    monkeypatch.setenv("IMPRINTER_AGENT", json.dumps({"name": "some-agent"}))
    open(path, "w").write(h.campaign.to_json())                               # readable again
    assert cli.main(["search", "x.py", "--campaign", path]) == 3              # never for an agent


def test_wait_queues_an_accepted_family_that_shares_runs(tmp_path, cache_dir, monkeypatch):
    from imprinter.agent import api as agent_api
    ran = []
    monkeypatch.setattr(agent_api.Harness, "_ensure_queue", lambda self: None)
    monkeypatch.setattr(agent_api.Harness, "run", lambda self, fid: ran.append(fid) or self.status(fid))
    monkeypatch.setattr(agent_api.Harness, "_launched", lambda self, fid: True)   # shares baselines
    h, corpus = harness(tmp_path)
    b = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                            "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    with pytest.raises(TimeoutError):
        h.wait(b.family_id, poll_s=1, timeout_h=1 / 3600, sleep=lambda s: None,
               clock=iter(range(0, 10_000, 5)).__next__)
    assert ran == [b.family_id]
