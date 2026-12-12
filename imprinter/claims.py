"""Labelled claims in the two primers, and which of them bear on a given round.

Every substantive statement in the primers carries a ``**RULE**``, ``**MEASURED**`` or
``**GUESS**`` label. They live in ``docs/RULES.md``, ``docs/MEASURED.md`` and
``docs/GUESSES.md`` — the complete record, partitioned by kind, each claim in exactly one file and
grouped by scope within it — plus ``docs/COMMON.md``, the universal subset every round must read.
``tools/build_primers.py`` generates all four from the claims' own markers.

This module is what makes that possible: it parses the labelled claims, says which apply to a
given round, and cross-checks a round's declared scope against what its specs actually use.

**The scope syntax.** An HTML comment anywhere inside a claim's block::

    <!--scope corpus=dna site=rotary-->
    <!--scope site=embed backbone=pretrained-->
    <!--scope legend-->

Four reasons for this shape rather than a visible ``{corpus: dna}`` marker or a side index:

* **Invisible when rendered.** These documents are read as prose; scope metadata is for the
  selector, not the reader.
* **It does not touch the claim.** Selection must reproduce a claim verbatim, so the scope cannot
  live inside the sentence. Stripping one comment from a line leaves the claim byte-identical,
  which ``tests/test_claims.py`` asserts.
* **Inline rather than on its own line.** A comment line between two list items terminates the
  list in some markdown parsers, and roughly half the claims here are list items.
* **In the document, not beside it.** A side index drifts the moment someone edits a claim, and
  there is no way to notice. Here a claim and its scope move together or not at all.

**Absent means universal, and that is the safe default.** A claim shown to a round it does not
concern costs a paragraph; a claim withheld from a round it does concern costs the round. Where a
claim's scope is genuinely unclear it stays universal.

**A round declares its own scope; nothing here infers it.** ``RoundScope`` is written by the
operator. ``check_declaration`` then compares it against what the round's specs actually use and
warns in both directions — a declared dimension the specs never touch, and a site the specs use
that the declaration omits. The declaration is authoritative; the check is what stops it rotting.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

#: Concrete corpus names, and the families a claim may name instead. A claim about "chorales"
#: should not have to know that the pack is called ``jsb16``, and a claim about DNA applies to all
#: three DNA packs. A round declares a CONCRETE corpus; families expand to concrete names before
#: matching. Adding a corpus is a one-line change here, and an untagged corpus is refused rather
#: than silently matching nothing.
CORPUS_FAMILIES: dict[str, tuple[str, ...]] = {
    # ``dna_coding_codon`` is the codon-tokenised rendering of ``dna_coding`` — the second stream
    # round 12 compares against. A rendering is still the DNA corpus for the purpose of which
    # findings bear on it.
    "dna": ("dna_coding", "dna_coding_codon", "dna_intergenomic", "dna_both"),
    "chorales": ("jsb16",),
    "proteins": ("cath42",),
    "robot": ("libero_spatial",),
    "code": ("py", "web"),
}
CORPORA: tuple[str, ...] = tuple(sorted({c for cs in CORPUS_FAMILIES.values() for c in cs}))

#: What a coordinate's delivery site may be called. The authority is ``imprinter.spec.Site``;
#: resolved lazily so this module stays importable without torch.
def _sites() -> tuple[str, ...]:
    from imprinter.spec import Site
    return tuple(s.value for s in Site)

#: ``Spec.task``.
TASKS: tuple[str, ...] = ("read", "classify")

#: Whether the arm starts from a pretrained backbone. Several round-4 findings are specifically
#: about overwriting or reaching pretrained capacity and cannot bear on a from-scratch round;
#: round 10 is the first round where they are the point.
BACKBONES: tuple[str, ...] = ("scratch", "pretrained")

KINDS: tuple[str, ...] = ("RULE", "MEASURED", "GUESS")

_LABEL = re.compile(r"\*\*(RULE|MEASURED|GUESS)\b")
_SCOPE = re.compile(r"<!--\s*scope\s+([^>]*?)\s*-->")
#: Where a claim came from: ``<doc-key>:<line> § <section heading>``. Written when the four
#: standing files are generated and read back when they are regenerated, so the protocol's stage
#: sequence survives being partitioned by kind. Without it a regenerated file would take its
#: ordering from its own scope-group headings and the stage walkthrough would dissolve.
_ORIGIN = re.compile(r"<!--\s*origin\s+([^>]*?)\s*-->")
_LIST_ITEM = re.compile(r"^\s*(?:[-*]\s|\d+\.\s)")
_FENCE = re.compile(r"^\s*```")
_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


class ClaimError(Exception):
    """A scope that names something no round could ever declare — a typo, not a narrow claim."""


def _parse_scope_body(body: str, *, where: str) -> dict[str, frozenset[str]]:
    """``corpus=dna,chorales site=rotary`` -> {"corpus": {...}, "site": {...}}."""
    out: dict[str, frozenset[str]] = {}
    for token in body.split():
        if token == "legend":
            out["legend"] = frozenset({"legend"})
            continue
        if "=" not in token:
            raise ClaimError(f"{where}: scope token {token!r} is not key=value "
                             f"(or the bare word 'legend')")
        key, _, values = token.partition("=")
        if key not in ("corpus", "site", "task", "backbone"):
            raise ClaimError(f"{where}: unknown scope key {key!r}; "
                             f"expected corpus, site, task or backbone")
        vs = frozenset(v for v in values.split(",") if v)
        if not vs:
            raise ClaimError(f"{where}: scope key {key!r} has no values")
        allowed = {"corpus": set(CORPORA) | set(CORPUS_FAMILIES),
                   "site": set(_sites()), "task": set(TASKS),
                   "backbone": set(BACKBONES)}[key]
        bad = sorted(vs - allowed)
        if bad:
            raise ClaimError(f"{where}: {key}={','.join(bad)} is not recognised; "
                             f"allowed: {sorted(allowed)}")
        out[key] = vs
    return out


def _expand_corpora(values: Iterable[str]) -> frozenset[str]:
    """Family names become the concrete corpora they cover; concrete names pass through."""
    out: set[str] = set()
    for v in values:
        out.update(CORPUS_FAMILIES.get(v, (v,)))
    return frozenset(out)


@dataclass(frozen=True)
class Scope:
    """Which rounds a claim bears on. An empty dimension means "every value of it"."""
    corpus: frozenset[str] = frozenset()
    site: frozenset[str] = frozenset()
    task: frozenset[str] = frozenset()
    backbone: frozenset[str] = frozenset()

    @property
    def universal(self) -> bool:
        return not (self.corpus or self.site or self.task or self.backbone)

    def describe(self) -> str:
        if self.universal:
            return "universal"
        parts = [f"{k}={','.join(sorted(v))}"
                 for k, v in (("corpus", self.corpus), ("site", self.site),
                              ("task", self.task), ("backbone", self.backbone)) if v]
        return " ".join(parts)


@dataclass(frozen=True)
class Block:
    """A markdown block: a paragraph, a list item, a table or a fenced example.

    ``text`` is the block exactly as it appears with any scope comment removed, so a selected
    claim reproduces the source. ``kinds`` is the labels it carries, in order.
    """
    doc: str
    line: int                      # 1-indexed line of the block's first line
    text: str
    kinds: tuple[str, ...]
    scope: Scope
    legend: bool = False
    scope_raw: str = ""            # the marker's body verbatim, so re-emitting round-trips
    origin: str = ""               # "<doc-key>:<line> § <section>", or "" to derive it
    section: str = ""              # nearest preceding heading

    @property
    def is_claim(self) -> bool:
        return bool(self.kinds) and not self.legend


def _split_blocks(src: str) -> list[tuple[int, list[str]]]:
    """Blocks break at a blank line, a heading, a list-item start, or a fence toggle.

    List items have to break even without a blank line between them, because consecutive items
    routinely carry separate claims with separate scopes — the four "Bad at:" bullets under
    ``Site.ROTARY``, for instance, are four claims about four different failure modes.
    """
    blocks: list[tuple[int, list[str]]] = []
    cur: list[str] = []
    start = 1
    in_fence = False
    for i, line in enumerate(src.splitlines(), 1):
        if _FENCE.match(line):
            in_fence = not in_fence
            if not cur:
                start = i
            cur.append(line)
            continue
        if in_fence:
            cur.append(line)
            continue
        breaks = (not line.strip()) or line.startswith("#") or _LIST_ITEM.match(line)
        if breaks and cur:
            blocks.append((start, cur))
            cur = []
        if not line.strip():
            continue
        if not cur:
            start = i
        cur.append(line)
    if cur:
        blocks.append((start, cur))
    return blocks


def _sections(src: str) -> dict[int, str]:
    """Line number -> the nearest heading at or above it."""
    out, cur = {}, ""
    for i, line in enumerate(src.splitlines(), 1):
        m = _HEADING.match(line)
        if m:
            cur = m.group(1).strip()
        out[i] = cur
    return out


def parse(path: str) -> list[Block]:
    """Every block of a primer, with its labels, its scope and where it came from."""
    src = open(path).read()
    sections = _sections(src)
    out = []
    for start, lines in _split_blocks(src):
        raw = "\n".join(lines)
        scopes = _SCOPE.findall(raw)
        if len(scopes) > 1:
            raise ClaimError(f"{path}:{start}: {len(scopes)} scope comments in one block; "
                             f"a block carries at most one")
        body = _parse_scope_body(scopes[0], where=f"{path}:{start}") if scopes else {}
        origins = _ORIGIN.findall(raw)
        if len(origins) > 1:
            raise ClaimError(f"{path}:{start}: {len(origins)} origin comments in one block")
        text = _ORIGIN.sub("", _SCOPE.sub("", raw))
        # The comments are written at the end of a line, so removing one leaves trailing space.
        text = "\n".join(ln.rstrip() for ln in text.splitlines())
        out.append(Block(
            doc=path, line=start, text=text,
            kinds=tuple(_LABEL.findall(raw)),
            scope=Scope(corpus=_expand_corpora(body.get("corpus", ())),
                        site=body.get("site", frozenset()),
                        task=body.get("task", frozenset()),
                        backbone=body.get("backbone", frozenset())),
            legend="legend" in body,
            scope_raw=scopes[0].strip() if scopes else "",
            origin=origins[0].strip() if origins else "",
            section=sections.get(start, ""),
        ))
    return out


@dataclass(frozen=True)
class Claim:
    """One labelled statement: the unit the four standing files partition by kind.

    A block can carry two labels — "**GUESS** The cross terms may be noise. **RULE** Keep the four
    terms separable" is one paragraph and two claims, one refutable and one binding. Partitioning
    by kind therefore has to split at the label boundaries. That is cutting, not rewriting: the
    pieces concatenate back to the block exactly, which ``tests/test_claims.py`` asserts, so no
    claim is paraphrased and none is lost.

    Text before the first label (a bullet's struck-through heading, say) belongs to the first
    claim, because it is that claim's subject.
    """
    kind: str
    text: str
    scope: Scope
    scope_raw: str
    origin: str
    section: str
    doc: str
    line: int
    seq: int                       # position within its source block, for stable ordering

    @property
    def sort_key(self) -> tuple:
        """Document order, recovered from the origin so it survives regeneration."""
        doc, _, _ = self.origin.partition(" § ")
        key, _, line = doc.partition(":")
        return (0 if key.startswith("protocol") else 1, int(line or 0), self.seq)


def claims_of(block: Block) -> list[Claim]:
    """Split a claim block into one Claim per label, preserving text exactly."""
    if not block.is_claim:
        return []
    doc_key = "protocol" if "AUTORESEARCH-PROTOCOL" in block.doc else "routes"
    origin = block.origin or f"{doc_key}:{block.line} § {block.section}"
    cuts = [m.start() for m in _LABEL.finditer(block.text)]
    out = []
    for n, start in enumerate(cuts):
        end = cuts[n + 1] if n + 1 < len(cuts) else len(block.text)
        # Leading text before the first label is that claim's subject, so keep it.
        piece = block.text[(0 if n == 0 else start):end].rstrip()
        out.append(Claim(kind=_LABEL.match(block.text, start).group(1), text=piece,
                         scope=block.scope, scope_raw=block.scope_raw, origin=origin,
                         section=block.section, doc=block.doc, line=block.line, seq=n))
    return out


def all_claims(paths: Iterable[str]) -> list[Claim]:
    """Every claim in the given primers, in document order."""
    out = [c for p in paths for b in parse(p) for c in claims_of(b)]
    return sorted(out, key=lambda c: c.sort_key)


@dataclass(frozen=True)
class RoundScope:
    """What a round declares itself to touch. Written by the operator, never inferred.

    ``sites`` is every route the round's arms use, ``corpora`` its packs, ``task`` its objective,
    ``backbone`` whether it starts from pretrained weights. ``check_declaration`` cross-checks it
    against the round's specs; the declaration still wins, because a round may legitimately want
    the findings for a route it is deliberately NOT using — that is how round 11 came to test the
    relational form of coordinates whose absolute form had harmed the model.

    ``corpora`` is a set rather than one name because a round legitimately spans renderings: round
    12 compares a base-tokenised and a codon-tokenised pack of the same DNA, so a single-corpus
    field would have been wrong for the first round that used it. The cross-check against real
    specs is what surfaced that.
    """
    corpora: frozenset[str]
    task: str
    backbone: str
    sites: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        bad = sorted(self.corpora - set(CORPORA))
        if bad or not self.corpora:
            raise ClaimError(
                f"corpus/corpora {bad or '(none given)'} not known; expected from {list(CORPORA)}. "
                f"A round declaring an unknown corpus would match no corpus-scoped claim at all "
                f"and read as a round with less to know, so this refuses instead. Adding a corpus "
                f"is one line in CORPUS_FAMILIES.")
        if self.task not in TASKS:
            raise ClaimError(f"task {self.task!r} is not one of {list(TASKS)}")
        if self.backbone not in BACKBONES:
            raise ClaimError(f"backbone {self.backbone!r} is not one of {list(BACKBONES)}")
        bad_sites = sorted(self.sites - set(_sites()))
        if bad_sites:
            raise ClaimError(f"site(s) {bad_sites} are not in imprinter.spec.Site; expected "
                             f"{list(_sites())}")

    def applies(self, scope: Scope) -> bool:
        """Does a claim with this scope bear on this round?

        A dimension the claim leaves open always matches. A dimension it names matches when the
        round's own value is among them. All named dimensions must match: a claim scoped
        ``corpus=dna site=rotary`` is about the rotary route on DNA, and a DNA round using no
        rotary arm does not need it.
        """
        for named, mine in ((scope.corpus, self.corpora), (scope.task, {self.task}),
                            (scope.backbone, {self.backbone}), (scope.site, self.sites)):
            if named and not (named & mine):
                return False
        return True


def check_declaration(declared: RoundScope, specs: Sequence) -> list[str]:
    """Warn where a round's declaration and its specs disagree, in BOTH directions.

    The declaration is authoritative — this returns warnings, never a refusal — but a declaration
    nobody checks rots, and the failure is silent: a round that forgot to declare a route simply
    never sees that route's findings, and reads like a round with less to know.
    """
    w: list[str] = []
    used_sites = {c.site.value for s in specs for c in s.coordinates}
    used_corpora = {s.corpus.name for s in specs}
    used_tasks = {getattr(s, "task", "read") for s in specs}

    missing = sorted(used_sites - declared.sites)
    if missing:
        w.append(f"the specs use site(s) {missing} that the declaration omits — this round will "
                 f"not be shown the findings for routes it is actually using")
    unused = sorted(declared.sites - used_sites)
    if unused:
        w.append(f"the declaration names site(s) {unused} that no spec uses — harmless if "
                 f"deliberate (findings for a route you are arguing against), stale otherwise")
    undeclared = sorted(used_corpora - declared.corpora)
    if undeclared:
        w.append(f"the specs read corpus/corpora {undeclared} that the declaration omits "
                 f"(it says {sorted(declared.corpora)})")
    unread = sorted(declared.corpora - used_corpora)
    if unread:
        w.append(f"the declaration names corpus/corpora {unread} that no spec reads")
    if used_tasks - {declared.task}:
        w.append(f"the specs declare task(s) {sorted(used_tasks)} but the declaration says "
                 f"{declared.task!r}")
    return w


def select(blocks: Iterable[Block], round_scope: RoundScope) -> list[Block]:
    """The claims that bear on a round, in document order. Selection only — never rewriting."""
    return [b for b in blocks if b.is_claim and round_scope.applies(b.scope)]
