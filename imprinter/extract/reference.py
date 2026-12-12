"""Reference coordinates: what a token refers to, not where it is.

The lesson of topos's four reference arms, in one line: a reference is a SUBSTITUTION in the
extractor, not a new plane group in the model. ``rope_ref_anchor`` (the arm that won) overwrites
a reference token's own coordinate with its target's and changes nothing else (rope_pos.py:941
``_anchor_path``); ``py_anchor`` does the same by substituting ``tok_node`` at pack build time
and runs as plain ``rope_both`` (config/py_anchor.py:10-14). ``rope_ref_path`` (a private group,
lost: rope_pos.py docstring 'THE ANCHOR ... and why R7 lost') and ``rope_ref_slot`` (a
categorical slot with 57% absent, lost) are the two shapes to avoid, and both are expressible
here so they can be re-run as controls.
"""
from __future__ import annotations

from typing import Any

from imprinter.extract import extractor
from imprinter.spec import Kind, Lookahead, Provenance
from imprinter.structure import RecordView


@extractor("anchored", version=1, kind=Kind.ORDINAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED, width=22,
           params={"base": "path", "levels": 22, "mode": "splice", "prefix_levels": None})
def anchored(rec: RecordView, base: str = "path", levels: int = 22, mode: str = "splice",
             prefix_levels: int | None = None) -> Any:
    """``base`` with each referencing token's value replaced by its target's.

    ``mode='prefix'`` overwrites the first ``prefix_levels`` levels and keeps the token's own
    deeper levels; e.g. with ``prefix_levels=3`` it is topos's sheets anchor (sheet/row/col:
    rope_pos.py:941-1010). ``mode='splice'`` puts the
    target's path as a prefix and keeps the token's own levels from that depth on; e.g. it is
    the corrected anchor of topos's Python experiments (config/py_splice.py:13-17).
    ``mode='whole'`` replaces the whole path; e.g. it was topos's first Python attempt, which
    truncated 92% of paths and lost (config/py_splice.py:3-11) -- kept so it can be run as a
    control.
    A pointer applies only when EVERY axis is present (rope_pos.py ``_ref_selector``)."""
    raise NotImplementedError


@extractor("is_ref", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED)
def is_ref(rec: RecordView) -> Any:
    """1 where the token carries a usable reference, else 0. The boolean a
    ``RotaryAllocation.offset_on`` names to reproduce rope_ref_delta. Declare it at
    ``Site.NONE`` with ``NoAllocation()``: it enters the model only through the offset."""
    raise NotImplementedError


@extractor("ref_target", version=1, kind=Kind.ORDINAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED, width=2, params={"axes": (1, 2), "own_if_absent": True})
def ref_target(rec: RecordView, axes=(1, 2), own_if_absent: bool = True) -> Any:
    """The target's coordinate on ``axes`` (path levels; e.g. the default (1, 2) is row and
    column on topos's sheets spine) for a referencing token, else the token's own. This is
    rope_ref_path's 'one group written by both sides' (rope_pos.py:1036-1086) as a plain
    extractor; put it on its own planes to reproduce that arm."""
    raise NotImplementedError


@extractor("slot", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DERIVED, params={"gate": "carry"})
def slot(rec: RecordView, gate: str = "carry") -> Any:
    """Rank, in first-mention order, of the symbol the token belongs to; ABSENT where none or
    where the prefix cannot yet know it. Ports convert_treepos.build_tok_slot
    (convert_treepos.py:68-...) including its three gates (strict / complete / carry) and the
    measured leak of 'complete' (one character of lookahead, convert_treepos.py:123-127)."""
    raise NotImplementedError
