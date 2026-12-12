"""Declared test families, false-discovery-rate correction over them, the resolution floor,
and a ledger of every family ever proposed.

THE FAMILY IS DECLARED BEFORE ANY RUN STARTS. A ``Family`` lists its contrasts (arm pairs,
metric, split, milestone) and its hypothesis, is hashed, and is immutable: adding a contrast
after results exist creates a NEW family with ``parent`` set, and both stay in the ledger.
This is what makes the correction honest for an automated proposer. topos's correction is
over "every test the paper reports" (paper depth-perception.md:201-206) with ``T()`` refusing
a label registered twice at different p (audit_paper_numbers.py:284-289); the family here is
the same idea, pre-registered rather than post-collected.

BH is copied from audit_paper_numbers.py:292-300 (also mix4_fdr.py:28-33): step-up, with the
monotonicity pass.

THE RESOLUTION FLOOR. Seed-to-seed spread on these corpora is 0.004-0.012 nats/token, the size
of the effects (paired.py:6-11). A family therefore declares where its noise estimate comes from
(``floor``): a prior null family (same arm, two init seeds) or a pooled sd of paired differences
on the same corpus. From it and n, the minimum detectable effect at alpha=0.05 is computed and
every result below it is reported as BELOW RESOLUTION, not as null.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, ClassVar, Mapping

from imprinter.spec import Spec, Provenance, _M2, _to_jsonable
from imprinter.stats.paired import t_critical


def seed_problems(seeds: Any) -> str:
    """Seeds reach a shell command line and a directory name: real, non-negative ints only."""
    if not isinstance(seeds, (list, tuple)) or any(type(s) is not int or s < 0 for s in seeds):
        return f"seeds must be a list of non-negative ints, got {seeds!r}"
    return ""


@dataclass(frozen=True)
class Contrast:
    a: str                        # arm name within the family
    b: str
    metric: str = "val_nats_tok"
    split: str = "val"
    #: 'final' (the last milestone), 'best' (the arm's lowest value of ``metric``), or
    #: 'best_val': ``metric`` read at each seed's lowest-validation milestone after step 0
    #: (morphe paired_select.py -- validation chooses, the metric is read there). When
    #: ``metric`` is the validation metric itself (search), the value reported is the minimum
    #: over milestones by construction: optimistic, fit for ranking arms, not an unbiased
    #: estimate. Only a different metric (test, in confirm and calibration) is unconsulted.
    at: str = "final"
    #: Name of a registered token mask when the two arms' token streams differ (renders).
    mask: str | None = None
    label: str = ""
    #: The statistic (an imprinter.api.statistic reference); None is the paired t-test,
    #: imprinter.stats.paired:paired_t. ``stat_args`` are passed to it.
    stat: str | None = field(default=None, metadata=_M2)
    stat_args: Mapping[str, Any] = field(default_factory=dict, metadata=_M2)

    def key(self) -> str:
        return self.label or f"{self.a} vs {self.b} [{self.metric}/{self.split}/{self.at}]"


@dataclass(frozen=True)
class Hypothesis:
    """Free text plus a machine-checkable predicate over the family's results.

    ``predicate`` is a small expression language over contrast labels:
        "mean('depth vs seq') < 0 and won('depth vs seq') >= 4"
        "q('embed vs rotary') < 0.05"
    evaluated by ``stats.score.evaluate_predicate``. The verdict is reported against it, so
    a loop cannot re-read a null as support after the fact.
    """
    text: str
    predicate: str


@dataclass(frozen=True)
class Floor:
    """Where the noise estimate for the minimum detectable effect comes from."""
    source: str                  # 'family:<id>' | 'pooled:<corpus>' | 'declared'
    sd_paired: float             # sd of per-seed differences under the null, metric units

    def mde(self, n: int, alpha: float = 0.05) -> float:
        if n < 2:
            return float("inf")
        return t_critical(n - 1, alpha) * self.sd_paired / math.sqrt(n)


@dataclass(frozen=True)
class Family:
    campaign: str
    hypothesis: Hypothesis
    arms: Mapping[str, Spec]
    contrasts: tuple[Contrast, ...]
    seeds: tuple[int, ...]
    floor: Floor
    parent: str | None = None
    created: float = field(default_factory=time.time)
    notes: str = ""
    #: 1 = the milestone-1 rule: the floor is not part of the id. 2 = the floor and this number
    #: are hashed, so the noise estimate cannot be edited out from under a stored id. A file
    #: that lacks the field is version 1 (M1's 441e82b19f3e stays what it was); new families
    #: are 2. Lowering the number on disk changes the id and is refused as FAMILY_TAMPERED.
    hash_version: int = 2

    def family_id(self) -> str:
        d = {
            "campaign": self.campaign,
            "hypothesis": asdict(self.hypothesis),
            "arms": {k: v.arm_id() for k, v in sorted(self.arms.items())},
            "contrasts": [_to_jsonable(c, for_hash=True) for c in self.contrasts],
            "seeds": list(self.seeds),
            "parent": self.parent,
        }
        if self.hash_version >= 2:
            d["floor"] = asdict(self.floor)
            d["hash_version"] = self.hash_version
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return {"campaign": self.campaign, "hypothesis": asdict(self.hypothesis),
                "arms": {k: v.to_dict() for k, v in self.arms.items()},
                "contrasts": [asdict(c) for c in self.contrasts], "seeds": list(self.seeds),
                "floor": asdict(self.floor), "parent": self.parent, "created": self.created,
                "notes": self.notes, "hash_version": self.hash_version}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Family":
        bad = seed_problems(d["seeds"])
        if bad:
            raise ValueError(bad)
        hv = d.get("hash_version", 1)
        if hv not in (1, 2):
            raise ValueError(f"unknown family hash_version {hv!r}")
        return cls(d["campaign"], Hypothesis(**d["hypothesis"]),
                   {k: Spec.from_dict(v) for k, v in d["arms"].items()},
                   tuple(Contrast(**c) for c in d["contrasts"]), tuple(d["seeds"]),
                   Floor(**d["floor"]), d["parent"], d["created"], d.get("notes", ""), hv)

    def validate(self) -> list[str]:
        """Family-level refusals. Returns problems; any problem refuses registration."""
        p: list[str] = []
        bad = seed_problems(self.seeds)
        if bad:
            p.append(bad)
        if len(self.seeds) < 2:
            p.append("a family needs at least two seeds (paired test needs n >= 2)")
        if len(set(self.seeds)) != len(self.seeds):
            p.append("seeds repeat")
        for c in self.contrasts:
            for arm in (c.a, c.b):
                if arm not in self.arms:
                    p.append(f"contrast {c.key()!r} names unknown arm {arm!r}")
            if c.a == c.b:
                p.append(f"contrast {c.key()!r} compares an arm with itself")
        specs = list(self.arms.values())
        if specs:
            s0 = specs[0]
            for name, s in self.arms.items():
                if s.schedule != s0.schedule:
                    p.append(f"arm {name!r} has a different schedule from the first arm; "
                             "arms of one family share a schedule (what differs is the imprinter)")
                if s.geometry != s0.geometry:
                    p.append(f"arm {name!r} has a different geometry")
                if s.corpus.pack != s0.corpus.pack:
                    p.extend(self._check_cross_render(name, s, s0))
            if any(s.corpus.pack != s0.corpus.pack for s in self.arms.values()):
                p.extend(self._check_cross_render_metric())
        ids = [s.arm_id() for s in specs]
        if len(set(ids)) != len(ids):
            p.append("two arms have the same arm_id (identical specs under different names)")

        # a control must be paired with the coordinate it controls for
        for name, s in self.arms.items():
            for coord in s.coordinates:
                if coord.provenance is Provenance.CONTROL:
                    twin = coord.extract.params.get("of")
                    if not any(twin and any(cc.name == twin for cc in self.arms[o].coordinates)
                               for o in self.arms if o != name):
                        p.append(f"arm {name!r} carries control coordinate {coord.name!r} but no "
                                 f"other arm carries the coordinate it controls for ({twin!r})")
        if not self.hypothesis.predicate.strip():
            p.append("hypothesis needs a predicate; a family without one cannot return a verdict")
        # A predicate must depend on a result this family measures. Without these checks a
        # family with no contrasts and the predicate "1 == 1" scored zero rows, evaluated the
        # constant, and returned a reportable verdict True -- a favourable verdict for nothing,
        # publishable as "the pre-registered predicate is True over paired seeds".
        if not self.contrasts:
            p.append("a family needs at least one contrast: a verdict is a statement about a "
                     "difference between arms, and a predicate over no contrast measures nothing")
        labels = {c.key() for c in self.contrasts} | {c.label for c in self.contrasts if c.label}
        if self.contrasts and not any(l and l in self.hypothesis.predicate for l in labels):
            p.append(f"the predicate names none of this family's contrasts "
                     f"({sorted(l for l in labels if l)}); a predicate that reads no measured "
                     "result is a tautology, not a pre-registration")
        # A contrast's split is part of its printed label, and the scorer chooses data by METRIC
        # alone. So split="test" with metric="val_nats_tok" is scored on validation and reported
        # as test evidence -- the one substitution this whole design exists to prevent.
        for c in self.contrasts:
            want = "test_" if c.split == "test" else "val_"
            if c.metric and not c.metric.startswith(want):
                p.append(f"contrast {c.key()!r} declares split {c.split!r} but reads metric "
                         f"{c.metric!r}; the split is part of the label and the metric is what "
                         "is actually read, so they must agree")
        return p

    #: The per-RECORD metrics. The only ones a cross-render contrast may be scored on, because
    #: a record is the unit the two renderings share and a token is not.
    PAGE_METRICS: ClassVar[tuple[str, ...]] = ("val_nats_page", "test_nats_page")

    def _check_cross_render(self, name: str, s: Spec, s0: Spec) -> list[str]:
        """An arm reading a different token stream from the first arm is accepted only when the
        harness can VERIFY both score the same atomic units.

        The old rule demanded that some contrast naming the arm declare a ``mask`` -- and the
        scorer raises NotImplementedError for any contrast that has one, so the two halves of
        the harness asked for opposite things and a cross-render family could not be built at
        all. ``Corpus.scored_span`` plus ``unit_scale`` make the claim checkable instead of
        declared: see ``Corpus.scored_units``.
        """
        a, b = s0.corpus.scored_units(), s.corpus.scored_units()
        if a is None or b is None:
            missing = [n for n, sp in ((name, s), ("the first arm " + s0.name, s0))
                       if sp.corpus.scored_span is None]
            return [f"arm {name!r} reads a different token stream from the first arm "
                    f"({s.corpus.name!r} vs {s0.corpus.name!r}) and {' and '.join(missing)} "
                    f"declares no scored_span, so there is no way to tell whether the two "
                    f"losses are over the same data; losses are not comparable across renders "
                    f"without it"]
        if a != b:
            return [f"arm {name!r} scores atomic units [{b[0]}, {b[1]}) but the first arm "
                    f"{s0.name!r} scores [{a[0]}, {a[1]}); two arms of one family must cover "
                    f"the same units or their losses are over different data. "
                    f"{s.corpus.name}: scored_span={s.corpus.scored_span} "
                    f"unit_scale={s.corpus.unit_scale}; "
                    f"{s0.corpus.name}: scored_span={s0.corpus.scored_span} "
                    f"unit_scale={s0.corpus.unit_scale}"]
        return []

    def _check_cross_render_metric(self) -> list[str]:
        """A cross-render family must be scored per RECORD, never per token.

        A codon token and a base token are not the same unit, so a per-token loss is divided by
        a different denominator in each arm. On round 12's corpora the order-0 entropy alone
        differs by about 20 millinats/base (1.3824 against 1.3628), because a codon token
        carries its own within-triplet composition -- ten times the whole effect round 6
        confirmed. A per-token comparison across renders therefore reports the tokenisation,
        not the model, however carefully everything else is done.
        """
        bad = [c for c in self.contrasts if c.metric not in self.PAGE_METRICS]
        if not bad:
            return []
        return [f"this family's arms read different token streams, so contrast {c.key()!r} must "
                f"be scored per RECORD and not per token: metric is {c.metric!r}, expected one "
                f"of {list(self.PAGE_METRICS)}. A codon token and a base token are different "
                f"units, and the two streams' order-0 entropies already differ by ~20 "
                f"millinats/base -- ten times the effect being measured."
                for c in bad]


def bh_qvalues(p_by_label: Mapping[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg q-values over one family (audit_paper_numbers.py:292-300)."""
    labs = sorted(p_by_label, key=lambda k: p_by_label[k])
    m, q, prev = len(labs), {}, 1.0
    for rank in range(m, 0, -1):
        k = labs[rank - 1]
        prev = min(prev, p_by_label[k] * m / rank)
        q[k] = prev
    return q


@dataclass
class LedgerEntry:
    family_id: str
    campaign: str
    status: str               # proposed | refused | accepted | running | complete | abandoned
    created: float
    hypothesis: str
    n_arms: int
    n_contrasts: int
    parent: str | None
    refusals: list[str] = field(default_factory=list)
    n_runs: int = 0
    #: Set when a family is marked complete: sha256 of its family file and of each run's
    #: train.jsonl ("<arm_id>/s<seed>"), so results can detect an edit after the fact.
    integrity: dict = field(default_factory=dict)
    #: GPU-hours of the runs this family added (reused (arm, seed) pairs cost nothing); None on
    #: entries written before run reuse, which fall back to n_runs x hours_per_run.
    gpu_hours: float | None = None
    #: The leak canary's measured numbers per agent coordinate, or {"off": why}.
    canary: dict = field(default_factory=dict)
    #: The proposing agent (name, version, model), from IMPRINTER_AGENT.
    agent: dict = field(default_factory=dict)
    #: The campaign checkout's short HEAD when the family was proposed ("-" outside git).
    commit: str = ""


class LedgerTampered(ValueError):
    """The hash chain of the ledger is broken: a line was edited, deleted or inserted."""


class Ledger:
    """Append-only record of every family proposed in a campaign, accepted or not.

    The correction within a family is honest only if the families that were refused,
    abandoned or never read are visible beside the one being reported: a report over family F
    states "F is family k of N proposed in this campaign; j complete, i abandoned". That is
    all the harness can do about sequential testing (DESIGN.md, 'What the design cannot
    satisfy').

    Tamper evidence, and its limits. Each appended line carries ``prev``, the sha256 of the line
    before it, and reading verifies the chain: an edited, inserted or deleted line in the middle
    is LEDGER_TAMPERED. That catches accidents and naive edits. It does NOT detect an actor who
    can write the file: a forged 'accepted' line, truncating the last lines, or recomputing the
    whole chain all pass, because nothing outside the writer's reach anchors the chain. The real
    check is an independent retrain (``imprint reproduce``). A campaign with ``ledger_chained``
    (``require_chain``) refuses a ledger that has lines without ``prev``; a milestone-1 ledger
    has none, loads, and warns. Appends take an exclusive flock so concurrent CLI calls cannot
    fork the chain.

    ``run_finished`` lines are written by the train verb as a run exits, and carry the sha256 of
    that run's train.jsonl. They are not families: ``entries``/``latest``/``summary`` skip them.
    """

    def __init__(self, path: str, on_tamper=LedgerTampered, require_chain: bool = False) -> None:
        self.path = path
        self._tamper = on_tamper
        self.require_chain = require_chain
        self.chained = False

    @staticmethod
    def _h(line: str) -> str:
        return hashlib.sha256(line.strip().encode()).hexdigest()

    def _lines(self) -> list[str]:
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [ln for ln in f.read().split("\n") if ln.strip()]

    def append(self, e: LedgerEntry) -> None:
        import fcntl
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            lines = self._lines()
            d = {**asdict(e), "prev": self._h(lines[-1]) if lines else ""}
            with open(self.path, "a") as f:
                f.write(json.dumps(d) + "\n")

    def _all(self) -> list[LedgerEntry]:
        out = []
        prev, chained, legacy = "", False, 0
        for n, line in enumerate(self._lines(), 1):
            try:
                d = json.loads(line)
            except json.JSONDecodeError as ex:
                raise self._tamper(f"{self.path} line {n} is not valid JSON: {ex}")
            if "prev" in d:
                if d["prev"] != prev:
                    raise self._tamper(f"{self.path}: the hash chain breaks at line {n} "
                                       "(a line before it was edited or deleted)")
                chained = True
                d = {k: v for k, v in d.items() if k != "prev"}
            elif chained:
                raise self._tamper(f"{self.path} line {n} has no chain hash after chained lines")
            else:
                legacy += 1
            prev = self._h(line)
            out.append(LedgerEntry(**d))
        self.chained = chained
        if legacy and self.require_chain:
            raise self._tamper(f"{self.path}: {legacy} lines carry no chain hash, but this "
                               "campaign's ledger is chained (ledger_chained)")
        if legacy:
            import warnings
            warnings.warn(f"{self.path}: {legacy} ledger lines predate the hash chain and cannot "
                          "be verified", stacklevel=3)
        return out

    def entries(self, campaign: str | None = None) -> list[LedgerEntry]:
        return [e for e in self._all()
                if e.status != "run_finished" and (campaign is None or e.campaign == campaign)]

    def finished_runs(self) -> dict[str, str]:
        """``"<arm_id>/s<seed>"`` -> sha256 of that run's train.jsonl as it exited, first record
        wins (a later line cannot replace it)."""
        out: dict[str, str] = {}
        for e in self._all():
            if e.status == "run_finished":
                out.setdefault(e.integrity["key"], e.integrity["sha256"])
        return out

    def latest(self, campaign: str) -> dict[str, LedgerEntry]:
        """family_id -> its most recent entry, in order of first appearance."""
        out: dict[str, LedgerEntry] = {}
        for e in self.entries(campaign):
            out[e.family_id] = e
        return out

    def summary(self, campaign: str) -> dict[str, Any]:
        es = self.entries(campaign)
        latest: dict[str, LedgerEntry] = {}
        for e in es:
            latest[e.family_id] = e
        by = {}
        for e in latest.values():
            by[e.status] = by.get(e.status, 0) + 1
        return {"campaign": campaign, "families": len(latest), "by_status": by}
