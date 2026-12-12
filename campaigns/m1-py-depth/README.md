# Milestone 1 — the worked example, and the test suite's fixture

This directory serves two purposes, and it is worth knowing which is which.

**As an example**, it is one complete campaign: a pinned `campaign.json`, two arm specs (`seq.json`
and `depth.json`), the generator that wrote them (`make_specs.py`), the proposer that an agent
loop would drive (`proposer.py`), the acceptance check (`accept.py`), and `m1-export.json` — the
shareable experiment file that `imprint reproduce` re-checks. Reading those seven files in that
order is the shortest path to understanding what a campaign *is*.

**As a fixture**, ten test modules load these specs to pin behaviour that must not drift, most
importantly `test_spec_m2.py::test_m1_arm_ids_unchanged`.

## The absolute paths are deliberate

`campaign.json` names `/home/will/packs/py_ast_423k` and `/mnt/ai/imprinter/runs/m1-py-depth`.
Those are the paths on the machine where this actually ran, and they are left alone on purpose:
**an arm's id is content-addressed over its spec**, so rewriting a corpus path to a placeholder
would change every id here and break the test that exists to catch exactly that kind of drift.

To run it against your own copies, override the campaign's `dir` and `home` — those two keys are
excluded from the pin hash precisely so a campaign can move machines without becoming a different
campaign. The corpus path is not excluded, because a different corpus *is* a different experiment.

## What this milestone measured

A from-scratch reproduction, through this harness, of a result first measured in the sibling
project *topos*: that AST depth delivered as a rotary coordinate beats the sequence index alone on
Python source. It reproduced at −0.00691 against topos's −0.00763, 5 of 5 seeds, within seed
noise.

The write-up, the remeasurement and the per-seed values are not here — they are findings, and they
live with the rest of the record in the
[imprinter-research](https://github.com/wrodenbusch/imprinter-research) repository under
`campaigns/m1-py-depth/`.
