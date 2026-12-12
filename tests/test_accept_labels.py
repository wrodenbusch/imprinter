"""accept.py's A5/A6 label distinguishes a stale parser report from an absent one."""
import importlib.util
import os
from types import SimpleNamespace as NS

import pytest

ACCEPT = os.path.join(os.path.dirname(__file__), "..", "campaigns", "m1-py-depth", "accept.py")


def run_accept(tmp_path, monkeypatch, capsys, entry_dir, report):
    spec = importlib.util.spec_from_file_location("accept_under_test", ACCEPT)
    acc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acc)
    monkeypatch.setattr(acc, "RESULT", str(tmp_path / "RESULT.md"))
    # accept.main setdefaults IMPRINTER_CACHE to the live cache in os.environ; pin it here so
    # that does not leak into later tests (which would then build into /mnt/ai/imprinter).
    monkeypatch.setenv("IMPRINTER_CACHE", str(tmp_path / "cache"))
    dep = NS(corpus=None, coordinate=lambda n: None)
    fam = NS(arms={"depth": dep, "seq": dep}, seeds=(0,))
    monkeypatch.setattr(acc.Campaign, "load", staticmethod(lambda p: None))
    monkeypatch.setattr(acc, "Harness", lambda c: NS(_load=lambda fid: (fam, None)))
    from imprinter import cache
    entry = NS(path=str(entry_dir), stats=NS(lookahead_frac=0.0)) if entry_dir else None
    monkeypatch.setattr(cache, "lookup", lambda *a: entry)
    monkeypatch.setattr(cache, "read_prefix_report", lambda e, p: report)
    monkeypatch.setattr(acc, "score", lambda *a: (_ for _ in ()).throw(RuntimeError("no logs")))
    assert acc.main("fid") == 1
    return capsys.readouterr().out


def test_stale_report_is_labelled_stale(tmp_path, monkeypatch, capsys):
    (tmp_path / "prefix_ast_stream.json").write_text("{}")
    out = run_accept(tmp_path, monkeypatch, capsys, tmp_path, None)
    assert "FAIL A5/A6" in out and "stale: parser source changed since it was measured; re-run imprint build" in out


def test_missing_report_is_labelled_absent(tmp_path, monkeypatch, capsys):
    out = run_accept(tmp_path, monkeypatch, capsys, tmp_path, None)
    assert "absent" in out and "stale" not in out


def test_missing_entry_is_labelled_absent(tmp_path, monkeypatch, capsys):
    out = run_accept(tmp_path, monkeypatch, capsys, None, None)
    assert "absent" in out and "stale" not in out
