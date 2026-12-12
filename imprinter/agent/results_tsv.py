"""results.tsv: the campaign ledger as a table, autoresearch-style (karpathy/autoresearch keeps one
per run). One row per family in a terminal state, in ledger order; rewritten in full after every
terminal event, so it can never disagree with the ledger it renders. The ledger stays the record:
this file is for reading."""
from __future__ import annotations

import json
import os
from typing import Any

COLS = ("family_id", "commit", "verdict", "mean", "q", "status", "description")
TERMINAL = ("complete", "refused", "abandoned")


def _flat(s: str) -> str:
    return " ".join(str(s or "").split())


def write(h: Any) -> str:
    path = os.path.join(h.campaign.home or h.root, "results.tsv")
    lines = ["\t".join(COLS)]
    for fid, e in h.ledger.latest(h.campaign.name).items():       # ledger order
        if e.status not in TERMINAL:
            continue
        verdict = mean = q = ""
        if e.status == "complete":
            p = os.path.join(h.root, "scored", f"{fid}.json")
            if os.path.exists(p):
                with open(p) as f:
                    s = json.load(f)
                verdict, mean, q = str(s["verdict"]), s["mean"], s["q"]
        status = {"abandoned": "failed"}.get(e.status, e.status)
        lines.append("\t".join((fid, e.commit or "-", verdict, mean, q, status, _flat(e.hypothesis))))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)
    return path
