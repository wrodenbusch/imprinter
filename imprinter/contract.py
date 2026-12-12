"""The train/inference contract, checked rather than assumed.

Finding 3: a coordinate the model saw in training and does not get at generation is worse
than never having had it -- measured as 3.30% worse than sequence-only when depth was withheld
from a model trained with it always present (topos appendix.md:90). The spec declares, per
coordinate, how the value will exist at inference (``InferenceRule``); this module verifies
the declarations that can be verified and records the residual that cannot.

FROM_PREFIX. A registered streaming parser recomputes the coordinate from the generated text
prefix. ``verify_prefix`` runs it over held-out documents and reports the fraction of tokens
whose prefix value equals the training value, which becomes ``CoordinateStats.prefix_agreement``.
This is stream_depth_eval.py (its docstring lists what a streaming HTML tag-stack and a
prefix Markdown parse get wrong) made a harness surface. What it cannot verify: that a
deployment parser repeats the training parser's fix-ups for implicitly closed elements
(paper depth-perception.md:396-397). The report says so in words, every time.

WITHHELD. Training withholds the coordinate on ``withhold_frac`` of TRAIN records, chosen by a
fixed hash of (seed, record) so every arm at one seed withholds the same documents and val/test
never are (working-repo topos_data.py:236-256). "Withheld" means every value ABSENT, i.e. the
state framing tokens already carry, not a new sentinel (topos_data.py:230-235). The scorer then
evaluates both with and without the coordinate (stripped_eval.py, experiment 1).

ESTIMATED. The estimator is run under this module on held-out data and its accuracy recorded
in the spec before training is allowed. gen_depth_eval.py is the reference implementation of
"train a head on the frozen model, feed its predictions back causally by fixed-point
iteration" and is the shape ``run_estimator`` will take.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from imprinter.spec import Coordinate, Corpus, InferenceMode, Spec


class Stream(Protocol):
    """An incremental parser: ``feed`` one token id, get that token's coordinate value from
    the tokens fed since ``reset`` and nothing later."""

    def reset(self) -> None: ...

    def feed(self, token: int) -> int: ...

    def describe(self, i: int) -> str: ...


#: Built-in parsers by short name (aliases). An outside parser is a format's ``.stream``, named
#: by the format's component reference. name -> factory(corpus) -> Stream. A factory, because a
#: parser may need the corpus's own tokenizer (e.g. the pyast extension's reads the pack's
#: tokenizer.json) and structure conventions.
_PARSERS: dict[str, Callable[[Corpus], Stream]] = {}


def streaming_parser(name: str) -> Callable[[Any], Any]:
    def deco(factory):
        _PARSERS[name] = factory
        return factory
    return deco


def stream_factory(parser: str) -> Callable[[Corpus], Stream]:
    """A built-in parser by name, or the ``.stream`` of a format named by reference; a legacy
    short name (``resolve.LEGACY_ALIASES``) resolves to a format's reference."""
    if parser in _PARSERS:
        return _PARSERS[parser]
    from imprinter import resolve
    from imprinter.api import ComponentError
    ref = resolve.LEGACY_ALIASES.get(parser, parser)
    s = getattr(resolve.resolve(ref, role="format").obj, "stream", None)
    if s is None:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{parser}: this format has no .stream")
    return s


def recompute(parser: str, corpus: Corpus, tokens: Any) -> list[int]:
    """Feed ``tokens`` through a fresh stream; one value per token."""
    s = stream_factory(parser)(corpus)
    s.reset()
    return [s.feed(int(t)) for t in tokens]


class _Identity:
    def reset(self) -> None:
        self.n = 0

    def feed(self, token: int) -> int:
        self.n += 1
        return self.n - 1

    def describe(self, i: int) -> str:
        return "seq"


@streaming_parser("identity")
def identity(corpus: Corpus) -> Stream:
    """The sequence index: exact by construction."""
    s = _Identity()
    s.reset()
    return s


@dataclass(frozen=True)
class PrefixReport:
    coordinate: str
    parser: str
    records: int
    tokens: int
    agreement: float
    #: Disagreements by cause, when the parser reports one (e.g. 'implicit_close', 'setext').
    causes: dict[str, int]
    residual: str = ("agreement is measured against the training parser's output on held-out "
                     "text; a deployment parser must reproduce the training parser's fix-ups")


def verify_prefix(corpus: Corpus, coord: Coordinate, *, records: int | None = None) -> PrefixReport:
    """Feed every held-out (validation) record through the coordinate's streaming parser, one
    token at a time from a fresh state, and count tokens whose recomputed value equals the
    CACHED training value. ``records`` limits the count (tests); None means the whole split.
    Disagreements are counted by the parser's own description of the token (e.g. for the pyast
    parser, the recovered node type), so a failure says where it fails."""
    import json
    import os
    from collections import Counter

    import numpy as np

    from imprinter import cache
    r = coord.at_inference
    if r.mode is not InferenceMode.FROM_PREFIX or coord.width != 1:
        raise ValueError(f"{coord.name}: verify_prefix takes a scalar from_prefix coordinate")
    entry = cache.lookup(corpus, coord)
    if entry is None:
        raise ValueError(f"{coord.name}: no cache entry; build the coordinate first")
    if entry.domain != "token":
        # The audit compares a streaming parser's per-token output against the stored values
        # token for token, so a per-node array would have to be expanded -- the cost the domain
        # exists to avoid. An explicit refusal beats a comparison that silently lines up the
        # wrong rows and reports an agreement figure anyway.
        from imprinter.api import ComponentError
        raise ComponentError("COMPONENT_ARGS",
                             f"{coord.name}: the prefix-agreement audit compares per-token "
                             f"values and this coordinate is stored per {entry.domain}. It needs "
                             "a chunked implementation that gathers one record at a time.")
    vals = cache.open_values(entry)
    meta = json.load(open(os.path.join(corpus.pack, "meta.json")))
    tokens = np.load(os.path.join(corpus.pack, "tokens.npy"), mmap_mode="r")
    tok_off = np.load(os.path.join(corpus.pack, "tok_off.npy"), mmap_mode="r")
    lo = int(meta["n_train"])
    hi = lo + int(meta["n_val"])
    if records is not None:
        hi = min(hi, lo + records)
    stream = stream_factory(r.parser)(corpus)
    agree = total = 0
    causes: Counter = Counter()
    for rec in range(lo, hi):
        a, b = int(tok_off[rec]), int(tok_off[rec + 1])
        stream.reset()
        got = np.fromiter((stream.feed(int(t)) for t in tokens[a:b]), dtype=np.int64, count=b - a)
        bad = np.flatnonzero(got != np.asarray(vals[a:b], dtype=np.int64))
        agree += (b - a) - len(bad)
        total += b - a
        for i in bad:
            causes[stream.describe(int(i))] += 1
    return PrefixReport(coord.name, r.parser, hi - lo, total, agree / total if total else 0.0,
                        dict(causes.most_common()))


def prefix_report(corpus: Corpus, coord: Coordinate, *, records: int | None = None) -> dict:
    """``verify_prefix`` as a dict, run once per (cache entry, parser) over the whole
    validation split and stored beside the entry (``cache.write_prefix_report``)."""
    import dataclasses
    from imprinter import cache
    entry = cache.lookup(corpus, coord)
    if entry is None:
        raise ValueError(f"{coord.name}: no cache entry; build the coordinate first")
    parser = coord.at_inference.parser
    if records is None:
        got = cache.read_prefix_report(entry, parser)
        if got is not None:
            # stats.json holds one agreement for the entry; point it at this parser's.
            cache.set_prefix_agreement(entry, got["agreement"])
            return got
    rep = dataclasses.asdict(verify_prefix(corpus, coord, records=records))
    if records is None:
        cache.write_prefix_report(entry, parser, rep)
    return rep


def withhold_mask(n_train: int, frac: float, seed: int) -> Any:
    """Boolean per TRAIN record: withheld or not. Deterministic in (seed, record). Copies the
    hash of working-repo topos_data.py:244-256 so a ported arm withholds the same records."""
    raise NotImplementedError("skeleton")


def run_estimator(spec: Spec, coord: Coordinate, *, seed: int) -> float:
    """Train/evaluate the named estimator; return held-out accuracy. Refuses to be skipped."""
    raise NotImplementedError("skeleton")


def check(spec: Spec, *, strict: bool = True) -> list[str]:
    """Every coordinate's contract, verified where possible. Returns problems; with ``strict``
    a non-empty list blocks ``imprint train``."""
    problems: list[str] = []
    for c in spec.coordinates:
        r = c.at_inference
        if r.mode is InferenceMode.FROM_PREFIX:
            try:
                stream_factory(r.parser)
            except Exception as e:                       # ComponentError, or a bad alias
                problems.append(f"{c.name}: streaming parser {r.parser!r}: {e}")
    return problems
