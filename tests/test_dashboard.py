"""The dashboard reads what the harness wrote and never scores anything, discovers campaigns
without being told where they are, and refuses to run inside an agent session."""
import json
import os

import pytest

from imprinter import dashboard


def test_it_discovers_run_roots_without_configuration(tmp_path, monkeypatch):
    """Discovery reads the run roots, not a checkout's campaigns directory. A campaign is
    launched from whichever worktree its agent lives in, so globbing one checkout silently
    misses every campaign running in another -- the kind of quiet incompleteness a dashboard
    must not have."""
    for name in ("alpha", "beta"):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / "ledger.jsonl").write_text(
            json.dumps({"campaign": name, "family_id": "f" * 12, "status": "complete"}) + "\n")
    (tmp_path / "runs" / "nothing-here").mkdir()          # no ledger: not a campaign
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(tmp_path / "runs"))
    found = {os.path.basename(p) for p in dashboard.discover()}
    assert found == {"alpha", "beta"}


def test_a_campaign_with_no_campaign_file_still_appears(tmp_path, monkeypatch):
    """Enrichment, not a requirement. A run root identifies itself, so a missing campaign file
    marks the metadata unknown rather than dropping the campaign from the page."""
    d = tmp_path / "runs" / "orphan"
    d.mkdir(parents=True)
    (d / "ledger.jsonl").write_text(json.dumps(
        {"campaign": "orphan", "family_id": "a" * 12, "status": "complete",
         "hypothesis": "something was measured"}) + "\n")
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(tmp_path / "runs"))
    monkeypatch.setattr(dashboard, "SEARCH_DIRS", str(tmp_path / "nowhere"))
    data = dashboard.collect()
    assert [c["name"] for c in data] == ["orphan"]
    assert data[0]["known"] is False and data[0]["evaluates_test"] is False
    page = dashboard.render(data)
    assert "orphan" in page and "split unknown" in page


def test_a_family_whose_runs_all_finished_is_not_called_training(tmp_path, monkeypatch):
    """The distinction that matters: a family still marked accepted whose runs have all reached
    max_iters is waiting to be scored, not training. Mixing the two hides an agent that
    proposed and never came back for its result."""
    d = tmp_path / "runs" / "camp"
    (d / "families").mkdir(parents=True)
    (d / "runs" / "arm0" / "s0").mkdir(parents=True)
    (d / "runs" / "arm0" / "s0" / "train.jsonl").write_text(
        json.dumps({"step": 500, "val_nats_tok": 2.0}) + "\n")
    (d / "ledger.jsonl").write_text(json.dumps(
        {"campaign": "camp", "family_id": "b" * 12, "status": "accepted"}) + "\n")
    (d / "families" / ("b" * 12 + ".json")).write_text(json.dumps(
        {"family": {"hypothesis": {"text": "t", "predicate": "p"}, "seeds": [0],
                    "arms": {"a": {"arm_id": "arm0"}}}}))
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(tmp_path / "runs"))
    monkeypatch.setattr(dashboard, "SEARCH_DIRS", str(tmp_path / "nowhere"))
    data = dashboard.collect()
    live = data[0]["families"][0]["live"]
    assert live and live[0]["step"] == 500
    # of == 0 with no campaign file, so it cannot be judged finished and stays under training
    assert "Running now" in dashboard.render(data)


def test_it_refuses_inside_an_agent_session(monkeypatch, capsys):
    """A page aggregating every campaign is exactly what would let one running agent read
    another's results, and two agents converging because they could see each other is a
    confound this project has already paid for."""
    from imprinter.cli import main
    monkeypatch.setenv("IMPRINTER_AGENT", '{"name": "codex"}')
    assert main(["dashboard"]) == 2
    assert "refusing to run inside an agent session" in capsys.readouterr().err


def test_render_escapes_what_an_agent_wrote(tmp_path, monkeypatch):
    """Hypotheses and refusal text are written by an agent, so they are untrusted input to this
    page."""
    d = tmp_path / "runs" / "camp"
    d.mkdir(parents=True)
    (d / "ledger.jsonl").write_text(json.dumps(
        {"campaign": "camp", "family_id": "c" * 12, "status": "complete",
         "hypothesis": "<script>alert(1)</script> & done"}) + "\n")
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(tmp_path / "runs"))
    monkeypatch.setattr(dashboard, "SEARCH_DIRS", str(tmp_path / "nowhere"))
    page = dashboard.render(dashboard.collect())
    assert "<script>alert" not in page and "&lt;script&gt;" in page and "&amp;" in page


def test_documents_are_served_only_from_the_allowed_list(tmp_path, monkeypatch):
    """The campaign name and the filename both arrive from a URL, so an open-ended path join
    would be a traversal waiting to happen: the campaign must be one discovery found and the
    filename one of DOCS."""
    runs, camp = tmp_path / "runs" / "camp", tmp_path / "home" / "campaigns" / "camp"
    runs.mkdir(parents=True)
    camp.mkdir(parents=True)
    (runs / "ledger.jsonl").write_text(json.dumps(
        {"campaign": "camp", "family_id": "d" * 12, "status": "complete"}) + "\n")
    (camp / "campaign.json").write_text(json.dumps({"name": "camp"}))
    (camp / "notes.md").write_text("# Notes\n\n## Conclusion\n\nThe **bias** helped a little.\n")
    (tmp_path / "home" / "secret.txt").write_text("not yours")
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(tmp_path / "runs"))
    monkeypatch.setattr(dashboard, "SEARCH_DIRS", str(tmp_path / "home"))
    code, page = dashboard.doc_page("camp", "notes.md")
    assert code == 200 and "<strong>bias</strong>" in page
    for bad in ("../secret.txt", "/etc/passwd", "secret.txt", "campaign.json"):
        assert dashboard.doc_page("camp", bad)[0] == 404, bad
    assert dashboard.doc_page("no-such-campaign", "notes.md")[0] == 404


def test_the_researchers_own_conclusion_reaches_the_page(tmp_path, monkeypatch):
    """The numbers are on the page already; the reasoning exists only in the agent's notes, so
    an empty Conclusion heading must not render as if it said something."""
    runs, camp = tmp_path / "runs" / "c2", tmp_path / "home" / "campaigns" / "c2"
    runs.mkdir(parents=True)
    camp.mkdir(parents=True)
    (runs / "ledger.jsonl").write_text(json.dumps(
        {"campaign": "c2", "family_id": "e" * 12, "status": "complete"}) + "\n")
    (camp / "campaign.json").write_text(json.dumps({"name": "c2"}))
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(tmp_path / "runs"))
    monkeypatch.setattr(dashboard, "SEARCH_DIRS", str(tmp_path / "home"))
    (camp / "notes.md").write_text("# n\n\n## Conclusion\n")          # heading, nothing under it
    assert dashboard.collect()[0]["conclusion"] == ""
    assert "researcher's own conclusion" not in dashboard.render(dashboard.collect())
    (camp / "notes.md").write_text("# n\n\n## Conclusion\n\nIt did not transfer.\n")
    assert "It did not transfer." in dashboard.collect()[0]["conclusion"]
    assert "researcher's own conclusion" in dashboard.render(dashboard.collect())


def test_markdown_renderer_handles_what_we_write(tmp_path):
    out = dashboard.md("## H\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- one\n- two\n\n"
                       "`code` and **bold** and a [link](https://example.com).\n"
                       "```\nraw <b>text</b>\n```\n")
    assert "<h3>H</h3>" in out and "<th>a</th>" in out and "<td>1</td>" in out
    assert "<li>one</li>" in out and "<code>code</code>" in out and "<strong>bold</strong>" in out
    assert '<a href="https://example.com">link</a>' in out
    assert "raw &lt;b&gt;text&lt;/b&gt;" in out      # fenced content is escaped, not rendered


def test_the_page_collapses_and_a_shut_campaign_can_still_be_judged(tmp_path, monkeypatch):
    """Nineteen campaigns of full family tables is a page nobody reads. Each collapses, the
    ones with something training are open, and the summary carries a held/unclear/no tally so
    a closed campaign is still informative."""
    runs = tmp_path / "runs"
    for name, q in (("busy", "0.01"), ("dormant", "0.40")):
        d = runs / name
        (d / "families").mkdir(parents=True)
        (d / "scored").mkdir()
        (d / "runs" / "a0" / "s0").mkdir(parents=True)
        (d / "ledger.jsonl").write_text(json.dumps(
            {"campaign": name, "family_id": "f" * 12,
             "status": "accepted" if name == "busy" else "complete", "at": 1}) + "\n")
        (d / "families" / ("f" * 12 + ".json")).write_text(json.dumps(
            {"family": {"hypothesis": {"text": "t", "predicate": "mean('x') < 0"}, "seeds": [0],
                        "arms": {"a": {"arm_id": "a0"}}}}))
        (d / "scored" / ("f" * 12 + ".json")).write_text(
            json.dumps({"verdict": name == "dormant", "mean": "-0.01", "q": q}))
        (d / "runs" / "a0" / "s0" / "train.jsonl").write_text(
            json.dumps({"step": 10, "val_nats_tok": 1.0}) + "\n")
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(runs))
    monkeypatch.setattr(dashboard, "SEARCH_DIRS", str(tmp_path / "nowhere"))
    page = dashboard.render(dashboard.collect())
    assert page.count("<details class=card") == 2
    # the one with a running family is open; the other is shut
    assert page.count("<details class=card open") == 1
    # the open one is the busy campaign, not the dormant one
    open_at = page.index("<details class=card open")
    assert "busy" in page[open_at:open_at + 300] and "dormant" not in page[open_at:open_at + 300]
    # and with no campaign file the step target is unknown, so nothing is called finished
    assert "finished every run" not in page
    assert "1 held" in page          # the dormant campaign's verdict shows in its summary


def _camp(tmp_path, coords_by_arm, contrasts):
    runs = tmp_path / "runs" / "c"
    (runs / "families").mkdir(parents=True)
    (runs / "runs" / "a0" / "s0").mkdir(parents=True)
    (runs / "ledger.jsonl").write_text(json.dumps(
        {"campaign": "c", "family_id": "f" * 12, "status": "complete", "at": 1}) + "\n")
    arms = {a: {"coordinates": cs, "arm_id": "a0"} for a, cs in coords_by_arm.items()}
    (runs / "families" / ("f" * 12 + ".json")).write_text(json.dumps(
        {"family": {"hypothesis": {"text": "does it help", "predicate": "mean('x') < 0"},
                    "seeds": [0, 1], "arms": arms, "contrasts": contrasts}}))
    return runs


def test_the_page_says_what_each_arm_actually_is(tmp_path, monkeypatch):
    """An arm called `vb_step64` says nothing. What the reader needs is that it is the baseline
    plus a relative step-distance bias over 64 buckets, which is the whole experiment."""
    bias = {"name": "axis_step", "site": "logit_bias", "why": "step distance to the key token",
            "allocation": {"_type": "LogitBiasAllocation", "form": "rel", "buckets": 64,
                           "bucket_width": 1.0, "key_offset": 1, "shared_across_layers": True},
            "extract": {"name": "field", "params": {"name": "step", "shift": 1}}}
    voice = {"name": "voice", "site": "embed",
             "allocation": {"_type": "EmbedAllocation", "rows": 4},
             "extract": {"name": "field", "params": {"name": "voice", "shift": 1}}}
    runs = _camp(tmp_path, {"base": [voice], "withbias": [voice, bias]},
                 [{"a": "withbias", "b": "base", "label": "bias on voice",
                   "metric": "val_nats_tok", "split": "val", "at": "best_val"}])
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(tmp_path / "runs"))
    monkeypatch.setattr(dashboard, "SEARCH_DIRS", str(tmp_path / "nowhere"))
    code, page = dashboard.family_page("c", "f" * 12)
    assert code == 200
    assert "bias rel, 64 buckets, key-1" in page      # the route and the shape it was given
    assert "field:step shift=1" in page               # where the values came from
    assert "baseline" in page and "+axis_step" in page  # what this arm changes
    assert "step distance to the key token" in page   # the agent's own reason, as a tooltip
    assert "bias on voice" in page and "val_nats_tok/val/best_val" in page


def test_the_main_page_does_not_carry_every_design(tmp_path, monkeypatch):
    """Ninety-five families produced half a megabyte of markup for the four tables anyone was
    looking at. The design is inline for what is training and a link for the rest."""
    runs = _camp(tmp_path, {"base": [], "other": []}, [])
    monkeypatch.setattr(dashboard, "RUN_ROOTS", str(tmp_path / "runs"))
    monkeypatch.setattr(dashboard, "SEARCH_DIRS", str(tmp_path / "nowhere"))
    page = dashboard.render(dashboard.collect())
    assert "table class=design" not in page           # nothing is training here
    assert "/family?c=c&f=" + "f" * 12 in page        # but it is one click away
