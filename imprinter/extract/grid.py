"""Coordinates over a structure's levels and over mixed packs: one path level as a scalar, the
record's corpus, and a coordinate masked to one corpus. Signatures only."""
from __future__ import annotations

from typing import Any

from imprinter.extract import extractor
from imprinter.spec import Kind, Lookahead, Provenance
from imprinter.structure import RecordView


@extractor("path_level", version=1, kind=Kind.ORDINAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED, params={"level": 0})
def path_level(rec: RecordView, level: int = 0) -> Any:
    """One level of the root path as a scalar coordinate, so two levels of one path can be
    separate coordinates with separate kinds and sites, which a vector path coordinate cannot
    express. E.g. on topos's sheets spine (root -> sheet -> row -> cell, rope_pos.py:489-494)
    level 1 is the row and level 2 the column; on its chat pack level 0 is the turn.

    What it is for: a grid is a tree whose levels mean different things, and routing them
    together is a category error. Row and column want separate planes with separate learned
    steps -- and possibly separate SITES, row on rotary where differences matter and column on
    embed where identity does -- which a single width-22 ``path`` coordinate cannot say. This is
    how topos's 6-plane ``grid`` arm beat its 44-plane full path on spreadsheets.

    ABSENT where the node is shallower than ``level``, preserved rather than zeroed, exactly as
    ``path`` does: rank 0 at a level is a real position, so "no ancestor that deep" has to read
    differently from "the first child". Refuses a level the pack does not store, rather than
    silently returning an all-absent coordinate that would look like a measurement.
    """
    import numpy as np

    p = np.asarray(rec.node_path)
    if level < 0:
        raise ValueError(f"path_level: level must be >= 0, got {level}")
    if level >= p.shape[1]:
        raise ValueError(f"path_level: the structure carries {p.shape[1]} levels, so level "
                         f"{level} does not exist; a coordinate cannot ask for a level the pack "
                         "does not store")
    return rec.per_token(np.asarray(p[:, level], np.int64))


@extractor("corpus_id", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED)
def corpus_id(rec: RecordView) -> Any:
    """The record's corpus in a mixed pack (``record_corpus``), broadcast to every token. With
    ``mask_corpus`` on another coordinate this expresses mix4's per-corpus private planes."""
    raise NotImplementedError


@extractor("masked", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
           provenance=Provenance.DERIVED, params={"of": "depth", "corpus": 0})
def masked(rec: RecordView, of: str = "depth", corpus: int = 0) -> Any:
    """``of`` for records of corpus ``corpus``, ABSENT for every other record. Four of these,
    each on its own planes with its own learned step, are mix4's per-corpus private planes
    (ruled, PORTING.md §3C): the fourfold plane cost stays visible in the allocation report
    rather than folded into a flag. A METRIC coordinate that is ABSENT on 75% of tokens is
    legitimate here -- the token is not in that corpus -- and ABSENT_CLASS applies to
    CATEGORICAL coordinates only."""
    raise NotImplementedError
