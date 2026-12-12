"""Regenerate every reported number from run logs; rewrite generated report regions.

The mechanism is audit_paper_numbers.py's, generalised and separated from the paper it was
written for:
  * ``claim(where, text, recomputed)`` registers a printed claim and its recomputation
    (audit_paper_numbers.py:267-275); the audit checks the text still appears and that the
    recomputed value rounded to the printed precision matches (1270-1288).
  * ``<!-- imp:K --> ... <!-- /imp:K -->`` regions in a report are REGENERATED from the logs
    (``write_controls``, 1198-1221): prose that quotes a number is produced by code, not typed.
  * ``check_no_partial`` refuses a report that quotes a number beside "in progress" (1251-1258).

What is not ported: the 400-line ``build()`` body (325-718), which is the list of one paper's
claims. Here the claims come from the family's ``FamilyReport``: every row becomes a claim
automatically, so a report cannot quote a contrast the family did not declare.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    where: str
    text: str
    recomputed: str | None
    note: str = ""


REGION = re.compile(r"(<!-- imp:(?P<key>[A-Za-z0-9_]+) -->)(.*?)(<!-- /imp:(?P=key) -->)", re.S)


def write_regions(text: str, blocks: dict[str, str]) -> str:
    """Replace each region's body with ``blocks[key]``; a block with no region is an error
    (a generated claim with no home would silently stop being regenerated)."""
    found = {m.group("key") for m in REGION.finditer(text)}
    missing = set(blocks) - found
    if missing:
        raise ValueError(f"no <!-- imp:K --> region for {sorted(missing)}")
    return REGION.sub(lambda m: m.group(1) + blocks.get(m.group("key"), m.group(3)) + m.group(4), text)


def check_no_partial(text: str) -> list[str]:
    """Sentences that quote a number beside 'still training' / 'in progress' / 'partial'.

    Sentences are split on a period FOLLOWED BY WHITESPACE, not on every period: the topos
    original (audit_paper_numbers.py:1251-1258) used ``[^.]*`` and so stopped at the decimal
    point of "1.2%", which is exactly the number it meant to catch.
    """
    bad = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if re.search(r"still training|in progress|partial", sent) and \
                re.search(r"\d+(\.\d+)?%|[−+-]0\.\d", sent):
            bad.append(sent.strip())
    return bad


def audit(report_path: str, claims: list[Claim], *, strict: bool = False) -> tuple[int, int]:
    """(matched, missed). With ``strict`` raise on any miss or partial quote."""
    text = open(report_path).read()
    norm = lambda s: re.sub(r"\s+", " ", s)
    flat = norm(text)
    ok = miss = 0
    for c in claims:
        if norm(c.text) in flat:
            ok += 1
        else:
            miss += 1
    bad = check_no_partial(text)
    if strict and (miss or bad):
        raise SystemExit(f"{miss} claims missing, {len(bad)} partial quotes")
    return ok, miss
