"""Read a proposal file -- what a research agent writes -- into a Proposal.

    {"hypothesis": {"text": ..., "predicate": ...},
     "arms": {"<name>": "<spec.json relative to this file>" | {<inline spec>}},
     "contrasts": [{"a", "b", "metric", "split", "at", "label", "stat", "stat_args"}],
     "seeds": [...], "floor": "<a campaign floor source>", "parent": null, "notes": ""}

Local component references (``file:``) are pinned here with their sha256, relative to the
campaign directory, so the family hash covers the exact bytes of every component it uses.
Standard library only."""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

from imprinter.agent.api import ArmProposal, Proposal
from imprinter.spec import Spec
from imprinter.stats.family import Contrast, Floor, Hypothesis


def pin_spec(spec: Spec, root: str) -> Spec:
    from imprinter import resolve
    coords = []
    for c in spec.coordinates:
        ext = (dataclasses.replace(c.extract, fn=resolve.canonical(c.extract.fn, root))
               if c.extract.fn else c.extract)
        inj = resolve.canonical(c.inject, root) if c.inject else None
        rule = c.at_inference
        if (rule.parser or "").startswith("file:"):
            rule = dataclasses.replace(rule, parser=resolve.canonical(rule.parser, root))
        coords.append(dataclasses.replace(c, extract=ext, inject=inj, at_inference=rule))
    corpus = (dataclasses.replace(spec.corpus, format=resolve.canonical(spec.corpus.format, root))
              if spec.corpus.format else spec.corpus)
    backbone = resolve.canonical(spec.backbone, root) if spec.backbone else spec.backbone
    return dataclasses.replace(spec, corpus=corpus, coordinates=tuple(coords), backbone=backbone)


def load_proposal(path: str, campaign: Any) -> Proposal:
    from imprinter import resolve
    with open(path) as f:
        d = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    root = campaign.dir or base
    arms = []
    for name, a in d["arms"].items():
        if isinstance(a, str):
            with open(os.path.join(base, a)) as f:
                a = json.load(f)
        spec = Spec.from_dict(a)
        if campaign.adopt_schedule:
            # a confirmation campaign retrains search arm specs under its own schedule
            spec = dataclasses.replace(spec, schedule=campaign.schedule)
        arms.append(ArmProposal(name, pin_spec(spec, root)))
    contrasts = []
    for c in d["contrasts"]:
        c = Contrast(**c)
        if c.stat:
            c = dataclasses.replace(c, stat=resolve.canonical(c.stat, root))
        contrasts.append(c)
    src = d["floor"]
    if src not in campaign.floors:
        raise ValueError(f"floor {src!r} is not one of the campaign's {sorted(campaign.floors)}")
    return Proposal(campaign.name, Hypothesis(**d["hypothesis"]), tuple(arms), tuple(contrasts),
                    tuple(d["seeds"]), Floor(src, campaign.floors[src]), d.get("parent"),
                    d.get("notes", ""))
