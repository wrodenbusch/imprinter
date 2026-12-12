"""``imprint publish-library``: a finished campaign as prior work for later agents.

The rule (design: docs/superpowers/specs/2026-10-16-campaign-library-design.md). Agents that
are *running* do not see each other, so they cannot converge mid-search. Every agent sees all
*finished* work, so later campaigns build on what earlier ones learned instead of rediscovering
it. The morphe paper and the validation-only calibration summary already work this way; the
library generalises it.

An entry is ``<library>/<campaign>/``:

    MANIFEST.json      what this is: campaign, agent, verdicts, the components and their sha256
    notes.md           the agent's own notes, as it left them
    results.tsv        the ledger as a table (validation only; see below)
    families/<id>.json one scored report per complete family, validation contrasts only
    components/        the kept components, byte-identical, each named <sha12>-<file>.py

**Validation only.** No held-out test number enters an entry: not a confirmation's test
contrasts, not test lookups, not decode on test. A confirmation appears as its verdict and its
validation figures. Every campaign confirms on the same test split, so if later agents could
read earlier test scores, finalists would be chosen partly by the test set and it would stop
being held out. The full report, with test numbers, stays outside the library for the human.

**Read-only.** Entries are written once and chmod'ed read-only; publishing over an existing
entry refuses unless ``replace=True``.

An agent reads the library and **copies** a component it wants into its own campaign, where
the copy keeps its sha256 and so is the same component by content. It cannot reference one by
its library path: ``resolve._locate`` refuses an absolute path and confines ``file:``
references to the campaign directory, which is deliberate -- a campaign that reaches outside
itself for code is not self-contained and cannot be exported. (An earlier version of this
docstring said a library path could be referenced. It could not, and the one campaign that
tried found out in minutes; commit 890e7e4 copies instead, with provenance.) A ``library:``
reference kind would be the real fix and is not built.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import time
from typing import Any

from imprinter.api import ComponentError

#: Keys a contrast row may keep: a test contrast is dropped whole, by its metric and split.
VALIDATION_METRICS = ("val_nats_tok", "val_nats_page", "val_acc")


def library_root(root: str | None = None) -> str:
    """``$IMPRINTER_LIBRARY``, else ``<IMPRINTER_CACHE>/../library``, else a local default."""
    if root:
        return root
    env = os.environ.get("IMPRINTER_LIBRARY")
    if env:
        return env
    from imprinter.cache import cache_root
    return os.path.join(os.path.dirname(os.path.abspath(cache_root())), "library")


def _is_validation(row: dict) -> bool:
    """A contrast is kept only if the metric it scored is a validation metric. A Row carries its
    metric inside ``result``; a test contrast scores ``test_nats_tok`` and is dropped whole."""
    return ((row.get("result") or {}).get("metric") in VALIDATION_METRICS)


#: What a test contrast's label becomes in the free text a library entry keeps. A confirmation
#: family's PREDICATE names its contrasts, and those labels carry ``[test]``, so a real
#: confirmation could not be published at all: its rows were dropped correctly and then the
#: predicate string tripped the leak scan -- the scan firing on a name rather than a number.
#: A label is not a figure, but it is not worth arguing about: redact it, keep the scan
#: strict, and record in the entry that it happened.
REDACTED_LABEL = "(held out)"


def _redact_test_labels(x):
    """``(value, whether anything was redacted)``: every ``[test]`` in a string, recursively."""
    if isinstance(x, str):
        return x.replace("[test]", REDACTED_LABEL), "[test]" in x
    if isinstance(x, dict):
        done = {k: _redact_test_labels(v) for k, v in x.items()}
        return {k: v for k, (v, _) in done.items()}, any(r for _, r in done.values())
    if isinstance(x, list):
        done = [_redact_test_labels(v) for v in x]
        return [v for v, _ in done], any(r for _, r in done)
    return x, False


def _validation_only(rep: dict) -> dict:
    """A scored report with every test contrast removed, and no test field left behind."""
    out = {k: v for k, v in rep.items() if k not in ("rows", "per_seed", "curves", "step0")}
    out, redacted = _redact_test_labels(out)
    if redacted:
        out["test_labels_redacted"] = (
            f"a contrast label naming the test split was replaced with {REDACTED_LABEL!r}. The "
            "test contrasts themselves are not in this entry.")
    out["rows"] = [r for r in rep.get("rows", []) if _is_validation(r)]
    out["dropped_test_contrasts"] = len(rep.get("rows", [])) - len(out["rows"])
    curves = {}
    for arm, seeds in (rep.get("curves") or {}).items():
        curves[arm] = {s: [{k: v for k, v in m.items() if not k.startswith("test_")} for m in c]
                       for s, c in seeds.items()}
    if curves:
        out["curves"] = curves
    return out


#: Tokens that mean a held-out test number is present in free text.
TEST_MARKERS = ("test_nats_tok", "test_nats_page", "test_acc", "[test]", "test split result")


def notes_for_library(text: str) -> str:
    """The agent's notes up to its conclusion. Search is test-blind by construction, so the
    notes written during it carry validation figures only; the conclusion is the confirmation
    write-up, which is where test numbers live. It is cut, not sanitised: trying to scrub free
    text is how a leak survives."""
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("#") and "conclusion" in line.lower():
            out.append("<!-- The agent's conclusion is omitted here: it reports held-out test "
                       "figures, which the library does not carry. See the campaign's full "
                       "report. -->")
            break
        out.append(line)
    return "\n".join(out) + "\n"


def _refuse_test_leak(path: str) -> None:
    """Nothing published may name a test metric. Checked over the whole entry, because the rule
    is only worth having if it is enforced."""
    for root, _, files in os.walk(path):
        for n in sorted(files):
            f = os.path.join(root, n)
            try:
                text = open(f, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                for m in TEST_MARKERS:
                    if m in line:
                        raise ComponentError("FILE_MALFORMED",
                                             f"{os.path.relpath(f, path)}:{i} names {m!r}; the "
                                             "library carries validation figures only")


def _readonly(path: str) -> None:
    for root, dirs, files in os.walk(path):
        for n in files:
            p = os.path.join(root, n)
            os.chmod(p, os.stat(p).st_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
        for n in dirs:
            os.chmod(os.path.join(root, n), 0o555)
    os.chmod(path, 0o555)


def _writable(path: str) -> None:
    """Restore write permission so a published entry can be replaced on purpose."""
    os.chmod(path, 0o755)
    for root, dirs, files in os.walk(path):
        for n in dirs:
            os.chmod(os.path.join(root, n), 0o755)
        for n in files:
            p = os.path.join(root, n)
            os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)


def publish(campaign_path: str, *, root: str | None = None, replace: bool = False) -> dict:
    """Publish a finished campaign. ``campaign_path`` is the campaign file in the agent's own
    checkout, beside its notes and components. Returns the manifest."""
    from imprinter.agent.api import Harness
    from imprinter.campaign import Campaign
    c = Campaign.load(campaign_path)
    h = Harness(c)
    out = os.path.join(library_root(root), c.name)
    if os.path.exists(out):
        if not replace:
            raise ComponentError("FILE_MALFORMED", f"{out} already exists; pass replace=True to "
                                 "overwrite a library entry")
        _writable(out)
        shutil.rmtree(out)
    latest = h.ledger.latest(c.name)
    terminal = {f: e for f, e in latest.items() if e.status in ("complete", "refused", "abandoned")}
    if not any(e.status == "complete" for e in terminal.values()):
        raise ComponentError("FILE_MALFORMED", f"{c.name}: no complete family; a campaign is "
                             "published when its work is finished")
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "families"))
    os.makedirs(os.path.join(tmp, "components"))
    camp_dir = os.path.dirname(os.path.abspath(campaign_path))
    src = os.path.join(camp_dir, "notes.md")
    if os.path.exists(src):
        with open(src, encoding="utf-8") as f:
            with open(os.path.join(tmp, "notes.md"), "w") as g:
                g.write(notes_for_library(f.read()))
    src = os.path.join(camp_dir, "results.tsv")
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(tmp, "results.tsv"))
    # the kept components, by content: a later agent references these exact bytes
    from imprinter.resolve import file_sha256
    comps = {}
    cdir = os.path.join(camp_dir, "components")
    for fn in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
        if not fn.endswith(".py"):
            continue
        src = os.path.join(cdir, fn)
        sha = file_sha256(src)
        dst = f"{sha[:12]}-{fn}"
        shutil.copyfile(src, os.path.join(tmp, "components", dst))
        comps[dst] = {"from": fn, "sha256": f"sha256:{sha}"}
    verdicts, fams = {}, []
    for fid, e in terminal.items():
        row = {"family_id": fid, "status": e.status, "hypothesis": e.hypothesis,
               "commit": e.commit, "agent": e.agent}
        p = os.path.join(c.root, "scored", f"{fid}.json")
        if e.status == "complete" and os.path.exists(p):
            with open(p) as f:
                s = json.load(f)
            row["verdict"] = s.get("verdict")
            verdicts[fid] = s.get("verdict")
            try:
                rep = _validation_only(h.results(fid).to_dict())
                with open(os.path.join(tmp, "families", f"{fid}.json"), "w") as f:
                    json.dump(rep, f, indent=1)
            except Exception as ex:          # a family the scorer will not re-read: say so
                row["report_error"] = f"{type(ex).__name__}: {ex}"
        fams.append(row)
    agents = sorted({json.dumps(e.agent, sort_keys=True) for e in terminal.values() if e.agent})
    man = {"campaign": c.name, "published": time.time(), "root": c.root,
           "agents": [json.loads(a) for a in agents], "families": fams, "verdicts": verdicts,
           "components": comps, "validation_only": True,
           "note": "Validation figures only. Held-out test numbers are deliberately absent: "
                   "every campaign confirms on the same test split, so published test scores "
                   "would turn it into a selection set."}
    with open(os.path.join(tmp, "MANIFEST.json"), "w") as f:
        json.dump(man, f, indent=1)
    _refuse_test_leak(tmp)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.replace(tmp, out)
    _readonly(out)
    return man


def entries(root: str | None = None) -> list[dict]:
    """Every published campaign's manifest, for an agent's prior-work step."""
    base = library_root(root)
    out = []
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        p = os.path.join(base, name, "MANIFEST.json")
        if os.path.exists(p):
            with open(p) as f:
                out.append(json.load(f))
    return out
