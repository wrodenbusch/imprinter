"""The agent API: propose a family, have it validated or refused, run it, read it back.

Design rules, each tied to a measured failure:

  PRE-REGISTRATION. A proposal carries its hypothesis as text AND as a predicate, its contrasts
  and its seeds before anything runs. The family is hashed and immutable. Post-hoc contrasts
  open a child family. (The correction is over what was declared: paper
  depth-perception.md:201-206, with the garden of forking paths closed by the ledger.)

  REFUSAL IS THE DEFAULT ANSWER TO A BAD PROPOSAL. Every refusal has a code and a reason the
  loop can act on. The codes are the project's failure catalogue: ragged comparisons
  (paired.py:152-167), silently absent coordinates (topos_data.py:104-110, 130-136), plane
  overflow (rope_pos.py:755-763), estimated coordinates with unmeasured accuracy (paper:396-399),
  a coordinate the model will not have at generation (appendix:90), arms at different budgets.

  RESULTS COME BACK AS DATA WITH THE CAVEATS ATTACHED. Every row carries its q, its minimum
  detectable effect, whether the curve is still moving, the arms' plane and parameter costs,
  and the ASSUMED_LR flag. The verdict is computed against the predicate, not written by the
  loop.

  THE LEDGER IS PART OF EVERY REPORT. "Family k of N proposed; j complete; i abandoned."
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from imprinter import campaign as campaign_mod
from imprinter.campaign import Campaign
from imprinter.spec import Finding, LogitBiasAllocation, RotaryAllocation, Spec
from imprinter.stats.family import Contrast, Family, Floor, Hypothesis, Ledger, LedgerEntry
from imprinter.stats.score import FamilyReport

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Refusal(str, Enum):
    """Why a proposal, a run or a read was refused. Each maps to a documented check."""
    STATISTIC_NOT_ALLOWED = "statistic_not_allowed"   # Contrast.stat outside campaign.allowed_statistics
    NOT_PROPOSED = "not_proposed"                 # no accepted ledger entry precedes this family's runs
    LOG_TAMPERED = "log_tampered"                 # a run log or the family file changed after completion
    LEDGER_TAMPERED = "ledger_tampered"           # the ledger's hash chain is broken
    FAMILY_TAMPERED = "family_tampered"           # a stored family no longer hashes to its id
    SCORER_CONTAMINATED = "scorer_contaminated"   # agent-local code is loaded in the scoring process
    SPEC_INVALID = "spec_invalid"                 # Spec.validate returned an error
    ILLEGAL_SITE = "illegal_site"                 # legality.TABLE refuse
    PLANES_EXCEED_HEAD = "planes_exceed_head"
    NONE_SITE_UNREFERENCED = "none_site_unreferenced"   # a Site.NONE coordinate nothing names
    INFERENCE_CONTRACT = "inference_contract"     # task=generate with a NONE/FROM_SOURCE coord
    ESTIMATOR_UNMEASURED = "estimator_unmeasured"
    ALIASING = "aliasing"                         # values beyond the slowest plane's wrap
    ABSENT_CLASS = "absent_class"                 # categorical on rotary with a large absent class
    LOOKAHEAD = "lookahead"                       # from_prefix contract but values read the future
    UNPAIRED_SEEDS = "unpaired_seeds"
    SCHEDULE_MISMATCH = "schedule_mismatch"       # arms of one family must share schedule/geometry
    STREAM_MISMATCH = "stream_mismatch"           # different token streams, no mask declared
    CONTROL_UNPAIRED = "control_unpaired"
    DUPLICATE_ARM = "duplicate_arm"               # arm_id already in the ledger (same campaign)
    NO_PREDICATE = "no_predicate"
    POST_HOC_CONTRAST = "post_hoc_contrast"       # family edited after results exist
    RAGGED = "ragged"                             # runs at different steps
    PARTIAL_READ = "partial_read"                 # results requested before all seeds landed
    BUDGET = "budget"                             # exceeds the campaign's GPU-hour budget
    CARDS = "cards"                               # more devices than the machine file allows
    DEVICE_UNAVAILABLE = "device_unavailable"     # no device of the requested kind (Campaign.device)
    GPU_UNAVAILABLE = "device_unavailable"        # the pre-M2 name: an alias of DEVICE_UNAVAILABLE
    BACKBONE_NOT_ALLOWED = "backbone_not_allowed"   # Spec.backbone outside campaign.allowed_backbones
    FAMILY_MIXED_ENV = "family_mixed_env"         # a family's runs trained on different device kinds or precisions
    CACHE_MISSING = "cache_missing"               # a coordinate has no cache entry; run build
    COMPONENT_UNRESOLVED = "component_unresolved"   # import failed, not a component, wrong role
    COMPONENT_API = "component_api"               # written for an unsupported extension API
    COMPONENT_ARGS = "component_args"             # args do not fit, or kind/hook mismatch
    CODE_PIN = "code_pin"                         # installed code differs from the pin
    DATA_MISMATCH = "data_mismatch"               # a data file's fingerprint differs
    DATA_SOURCE = "data_source"                   # a corpus source is not a pinned hf:// commit
    BUILD_NONDETERMINISTIC = "build_nondeterministic"
    CAMPAIGN_CLOSED = "campaign_closed"           # a single_family campaign already holds its family
    COORDINATE_LEAK = "coordinate_leak"           # an agent coordinate predicts the next token too well (leak canary)
    CAMPAIGN_CHANGED = "campaign_changed"         # campaign.json differs from the terms pinned in the run root


class SearchStalled(Exception):
    """The proposer re-proposed a family the harness already refused. Not a cap: a loop that
    cannot change its proposal cannot make progress."""


@dataclass(frozen=True)
class ArmProposal:
    name: str
    spec: Spec


@dataclass(frozen=True)
class Proposal:
    campaign: str
    hypothesis: Hypothesis
    arms: tuple[ArmProposal, ...]
    contrasts: tuple[Contrast, ...]
    seeds: tuple[int, ...]
    floor: Floor
    parent: str | None = None
    notes: str = ""

    def to_family(self) -> Family:
        return Family(self.campaign, self.hypothesis, {a.name: a.spec for a in self.arms},
                      self.contrasts, self.seeds, self.floor, self.parent, notes=self.notes)


@dataclass(frozen=True)
class Accepted:
    family_id: str
    warnings: tuple[Finding, ...]
    #: Per arm: rotated planes, idle planes, imprinter parameters, slow-kernel flag.
    arm_costs: Mapping[str, Mapping[str, Any]]
    #: Estimated GPU-hours from the campaign's throughput table, if any.
    estimated_gpu_hours: float | None
    #: (arm, seed) pairs this family adds to the queue, and pairs an earlier family already
    #: queued (arm ids are content hashes: the same model on the same data, run once).
    new_runs: int = 0
    reused_runs: int = 0


@dataclass(frozen=True)
class Refused:
    family_id: str | None
    reasons: tuple[tuple[Refusal, str], ...]
    warnings: tuple[Finding, ...] = ()


class HarnessRefusal(Exception):
    """A run/read the harness will not do. Carries the code the loop can act on."""

    def __init__(self, code: Refusal, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code, self.message = code, message


def _job_name(arm_id: str, seed: int) -> str:
    return f"{arm_id}_s{seed}"


def _write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _arm_costs(spec: Spec) -> dict:
    """Rotated/idle planes and imprinter parameters, from the spec alone (no torch)."""
    rot = [c for c in spec.coordinates if isinstance(c.allocation, RotaryAllocation)]
    planes = sum(c.allocation.planes * c.width for c in rot)
    params = sum(c.allocation.planes * c.width * (1 + int(c.allocation.presence)) for c in rot
                 if c.allocation.spectrum == "ladder" and c.allocation.learned)
    slow = any(isinstance(c.allocation, LogitBiasAllocation) and c.allocation.form == "rel"
               for c in spec.coordinates)
    return {"rotated_planes": planes, "idle_planes": spec.geometry.n_planes - planes,
            "imprinter_params": params, "slow_kernel": slow}


def _last_val_step(out: str) -> int | None:
    p = os.path.join(out, "train.jsonl")
    last = None
    if os.path.exists(p):
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("val_nats_tok") is not None:
                last = r.get("step", last)
    return last


@dataclass(frozen=True)
class Status:
    family_id: str
    status: str                     # accepted | running | complete | failed
    per_arm: Mapping[str, Mapping[int, str]]   # arm -> seed -> pending|running|done|failed
    last_step: Mapping[str, Mapping[int, int]]
    eta_hours: float | None


@dataclass(frozen=True)
class SearchSpace:
    """What a loop may propose from. Produced by ``Harness.space``; everything in it is
    something the harness can build and validate without human intervention."""
    corpora: tuple[str, ...]
    extractors: Mapping[str, Mapping[str, Any]]   # name -> {kind, lookahead, provenance, params, width}
    sites: tuple[str, ...]
    kinds: tuple[str, ...]
    inference_modes: tuple[str, ...]
    streaming_parsers: tuple[str, ...]
    geometry: Mapping[str, Any]                   # the campaign's fixed geometry
    schedule: Mapping[str, Any]                   # the campaign's fixed schedule
    seeds_available: tuple[int, ...]
    floor_sources: tuple[str, ...]
    cards: int
    gpu_hours_remaining: float | None
    #: Prior families in this campaign with their status, so the loop proposes against
    #: what has been tried rather than re-running it.
    prior: tuple[LedgerEntry, ...]
    #: arm_id -> {name, coordinates, seeds} for every finished (arm, seed) in this campaign.
    arms_done: Mapping[str, Any] = field(default_factory=dict)
    #: The decorated objects in the campaign's components/*.py (listed in a child process).
    components: tuple = ()
    #: Lookup-baseline reports already computed for this campaign.
    lookups: tuple = ()
    #: The operator's idea inbox (campaigns/<name>/IDEAS.md) and which ideas have no verdict in
    #: notes.md yet: "" when the campaign has no inbox. See imprinter/ideas.py for why it is
    #: reported rather than enforced.
    ideas: str = ""


def _agent_from_env() -> dict:
    try:
        a = json.loads(os.environ.get("IMPRINTER_AGENT", ""))
    except ValueError:
        return {}
    return a if isinstance(a, dict) else {}


def _git_head(path: str) -> str:
    if not path:
        return "-"
    try:
        r = subprocess.Popen(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        out, _ = r.communicate(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "-"
    return out.strip() if r.returncode == 0 and out.strip() else "-"


def _tsv(h: Any) -> None:
    """Rewrite results.tsv; the table is a view of the ledger, so a failure is logged, never raised."""
    try:
        from imprinter.agent import results_tsv
        results_tsv.write(h)
    except Exception as e:
        print(f"imprinter: results.tsv not written: {type(e).__name__}: {e}", file=sys.stderr)


def _file_refs(spec: Spec) -> list[str]:
    from imprinter.agent.isolate import spec_refs
    return [r for r in spec_refs(spec) if r.startswith("file:")]


class Harness:
    """One campaign's harness. Methods are the four verbs plus the ledger."""

    def __init__(self, campaign: Campaign) -> None:
        self.campaign = campaign
        self.root = campaign.root
        self.ledger = Ledger(os.path.join(self.root, "ledger.jsonl"),
                             on_tamper=lambda m: HarnessRefusal(Refusal.LEDGER_TAMPERED, m),
                             require_chain=campaign.ledger_chained)
        #: The proposing agent (name, version, model): recorded on every ledger entry. Set
        #: from IMPRINTER_AGENT (a JSON object) by whoever launches the agent; provenance, not
        #: a security control.
        self.agent: dict = _agent_from_env()
        #: How the loaded campaign.json differs from the terms pinned in the run root ([] =
        #: agrees, or nothing is pinned yet). Reading verbs carry the list; ``propose`` and
        #: ``run`` refuse on it, so a changed campaign stops the search without hiding results
        #: already in the ledger. See campaign.py's "the terms pin" for why it lives in the root.
        self.changed_terms: list[str] = campaign_mod.changed_terms(campaign)
        if not self.changed_terms and not os.path.exists(campaign_mod.pin_path(self.root)):
            campaign_mod.pin(campaign)          # first touch of an unpinned root pins it

    def _check_terms(self) -> None:
        if self.changed_terms:
            raise HarnessRefusal(
                Refusal.CAMPAIGN_CHANGED,
                f"campaign {self.campaign.name!r} no longer matches the terms pinned in "
                f"{campaign_mod.pin_path(self.root)}, so its ledger would record results under "
                "settings that are not the ones they were measured with. Changed:\n  "
                + "\n  ".join(self.changed_terms)
                + "\nRestore campaign.json, or -- if the change is deliberate and yours -- "
                  "re-pin with `imprint campaign pin --overwrite`, which keeps the old pin in "
                  "campaign.pin.log. An agent running a campaign does not get to do this: the "
                  "terms are the operator's.")

    # -- describe ---------------------------------------------------------------------
    def space(self) -> SearchSpace:
        from imprinter import contract, extract, ideas
        from imprinter import machine
        from imprinter.spec import InferenceMode, Kind, Site, _to_jsonable
        ex = {}
        for n in extract.names():
            if n.startswith("test_"):
                continue
            r = extract.get(n)
            ex[n] = {"kind": r.kind.value, "lookahead": r.lookahead.value,
                     "provenance": r.provenance.value, "params": dict(r.params), "width": r.width}
        c = self.campaign
        return SearchSpace(
            corpora=(c.corpus.name,), extractors=ex, sites=tuple(s.value for s in Site),
            kinds=tuple(k.value for k in Kind), inference_modes=tuple(m.value for m in InferenceMode),
            streaming_parsers=tuple(sorted(contract._PARSERS)),
            geometry=_to_jsonable(c.geometry), schedule=_to_jsonable(c.schedule),
            seeds_available=c.seeds_available, floor_sources=tuple(c.floors), cards=machine.load().cap(),
            gpu_hours_remaining=c.budget_gpu_hours - self._committed_hours(),
            prior=tuple(self.ledger.latest(c.name).values()),
            arms_done=self._arms_done(), components=tuple(self._components()),
            lookups=tuple(sorted(os.listdir(os.path.join(self.root, "lookups"))))
            if os.path.isdir(os.path.join(self.root, "lookups")) else (),
            ideas=ideas.brief(c.home or c.dir))

    def _arms_done(self) -> dict[str, dict]:
        done: dict[str, dict] = {}
        sp_path = os.path.join(self.root, "jobs.json.state.json")
        state = json.load(open(sp_path)) if os.path.exists(sp_path) else {}
        d = os.path.join(self.root, "families")
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if fn.endswith(".json"):
                fam, _ = self._load(fn[:-5])
                for sp in fam.arms.values():
                    for s in fam.seeds:
                        if state.get(_job_name(sp.arm_id(), s), {}).get("status") == "done":
                            e = done.setdefault(sp.arm_id(), {"name": sp.name, "coordinates":
                                                [c.name for c in sp.coordinates], "seeds": []})
                            if s not in e["seeds"]:
                                e["seeds"].append(s)
        return done

    def _components(self) -> list[dict]:
        """The campaign's local components, listed by a child process: listing imports them,
        and agent code never runs in the harness process (agent/isolate.py)."""
        c = self.campaign
        cdir = os.path.join(c.dir, "components") if c.dir else ""
        rels = [f"components/{fn}" for fn in sorted(os.listdir(cdir))
                if fn.endswith(".py")] if cdir and os.path.isdir(cdir) else []
        if not rels:
            return []
        from imprinter.agent import isolate
        return isolate.components(rels, c.dir)

    def arm_hours(self, spec: Spec) -> float:
        """GPU-hours for one run of ``spec``: the slowest rate among its coordinates' sites in
        ``campaign.hours_by_site``, else ``hours_per_run`` (Task 28 measures both)."""
        rates = [self.campaign.hours_by_site[c.site.value] for c in spec.coordinates
                 if c.site.value in self.campaign.hours_by_site]
        return max(rates, default=self.campaign.hours_per_run)

    # -- propose ----------------------------------------------------------------------
    def propose(self, proposal: Proposal) -> Accepted | Refused:
        """Campaign fit, family validity, the ledger (DUPLICATE_ARM per arm), the budget, the
        static spec checks, and -- only if all of those pass -- the CPU build (extract, cache,
        stats) and the stats-dependent checks. Ruled 2026-10-13: every refusal is decided
        before a family is accepted. The outcome is in the ledger either way."""
        from imprinter.verbs.build import build as build_arm   # numpy, lazily
        self._check_terms()         # before the ledger: a changed campaign proposes nothing
        family = proposal.to_family()
        fid = family.family_id()
        prev = self.ledger.latest(self.campaign.name).get(fid)
        if prev is not None and prev.status != "refused":
            # No ledger entry: a refused row here would overwrite the family's real status
            # (and refund its budget) in Ledger.latest.
            return Refused(fid, ((Refusal.DUPLICATE_ARM,
                                  f"family {fid} is already {prev.status}"),))
        reasons: list[tuple[Refusal, str]] = []
        if proposal.campaign != self.campaign.name:
            reasons.append((Refusal.SPEC_INVALID, f"proposal is for campaign "
                            f"{proposal.campaign!r}; this harness runs {self.campaign.name!r}"))
        for name, spec in family.arms.items():
            for prob in self.campaign.check_arm(spec):
                reasons.append((Refusal.SCHEDULE_MISMATCH, f"{name}: {prob}"))
        for p in family.validate():
            reasons.append((_refusal_for_family(p), p))
        # The campaign's floor and seed set are not suggestions. The JSON proposal loader picks
        # a floor from campaign.floors and seeds from seeds_available, but Proposal carries both
        # as plain fields, so an agent calling propose() directly can put anything there --
        # measured in review: seeds (10, 11) against an advertised 0-4, and a declared floor of
        # 1e100, both validating clean. The floor sets the MDE and the retrain's contrast bound,
        # so an agent-chosen one can make any disagreement "within noise", or make the
        # resolution floor vanish; undisclosed seeds spend budget on runs never offered.
        offered = dict(self.campaign.floors or {})
        want = offered.get(family.floor.source)
        if want is None:
            reasons.append((Refusal.SPEC_INVALID,
                            f"floor source {family.floor.source!r} is not one this campaign "
                            f"offers ({sorted(offered)}); the floor is the campaign's to set"))
        elif not (math.isfinite(family.floor.sd_paired) and family.floor.sd_paired > 0
                  and abs(family.floor.sd_paired - float(want)) <= 1e-12):
            reasons.append((Refusal.SPEC_INVALID,
                            f"floor {family.floor.source!r} is {family.floor.sd_paired!r}; this "
                            f"campaign declares {want!r}"))
        extra = [s for s in family.seeds if s not in tuple(self.campaign.seeds_available)]
        if extra:
            reasons.append((Refusal.SPEC_INVALID,
                            f"seeds {extra} are not in this campaign's seeds_available "
                            f"{list(self.campaign.seeds_available)}"))
        queued = self._queued_pairs()
        pairs = [(name, spec.arm_id(), s) for name, spec in family.arms.items() for s in family.seeds]
        by_id = {spec.arm_id(): spec for spec in family.arms.values()}
        for name, aid, s in pairs:
            owner, st_ = queued.get((aid, s), ("", ""))
            # A pair of an abandoned family is refused only if that pair itself did not finish:
            # the family may have been abandoned for another arm's failure, and its finished
            # baseline runs stay reusable.
            why = self._pair_unusable(aid, s, by_id[aid]) if st_ == "abandoned" else None
            if why:
                reasons.append((Refusal.DUPLICATE_ARM, f"{name}: arm {aid} seed {s} {why} in "
                                f"family {owner} (abandoned); such a run is neither reused nor "
                                "re-run under a new family"))
        new = [(aid, s) for _, aid, s in pairs if (aid, s) not in queued]
        reused = len(pairs) - len(new)
        hours = sum(self.arm_hours(by_id[aid]) for aid, _ in new)
        if self.campaign.single_family:
            others = [e.family_id for e in self.ledger.latest(self.campaign.name).values()
                      if e.status != "refused" and e.family_id != fid]
            if others:
                reasons.append((Refusal.CAMPAIGN_CLOSED, f"campaign {self.campaign.name} accepts one "
                                f"family and already holds {others[0]}"))
        for name, spec in family.arms.items():
            for ref in _file_refs(spec):
                if "#sha256=" not in ref:          # every path in, not just proposal files
                    reasons.append((Refusal.CODE_PIN, f"{name}: {ref} is not pinned; a local "
                                    "component must carry #sha256= (load_proposal pins it)"))
        remaining = self.campaign.budget_gpu_hours - self._committed_hours()
        if hours > remaining:
            reasons.append((Refusal.BUDGET, f"needs {hours:.2f} GPU-hours; {remaining:.2f} of "
                            f"{self.campaign.budget_gpu_hours:.2f} remain"))
        findings = {name: spec.validate() for name, spec in family.arms.items()}
        for name, fs in findings.items():
            reasons += [(_refusal_for(f.code), f"{name}: {f.message}") for f in fs if f.level == "error"]
        from imprinter import resolve
        from imprinter.api import ComponentError
        for name, spec in family.arms.items():
            ref = spec.backbone or resolve.DEFAULT_BACKBONE
            if ref not in self.campaign.allowed_backbones:   # refused before anything is imported
                reasons.append((Refusal.BACKBONE_NOT_ALLOWED, f"{name}: backbone {ref} is not "
                                f"allowed in campaign {self.campaign.name} (allowed: "
                                f"{list(self.campaign.allowed_backbones)})"))
        for c in family.contrasts:
            ref = c.stat or resolve.DEFAULT_STATISTIC
            if ref not in self.campaign.allowed_statistics:
                reasons.append((Refusal.STATISTIC_NOT_ALLOWED, f"{c.key()}: statistic {ref} is not "
                                f"allowed in campaign {self.campaign.name} (allowed: "
                                f"{list(self.campaign.allowed_statistics)})"))
                continue
            if ref.startswith("file:"):
                if "#sha256=" not in ref:
                    reasons.append((Refusal.CODE_PIN, f"{c.key()}: {ref} is not pinned"))
                continue                     # agent code: resolved in the child (agent/isolate.py)
            try:
                resolve.statistic_of(c)
            except ComponentError as e:
                reasons.append((Refusal(e.code.lower()), f"{c.key()}: {e.message}"))
        canary_record: dict = {} if self.campaign.leak_canary else {
            "off": "the campaign sets no leak_canary"}
        from imprinter.agent import isolate
        if not reasons and isolate.names_agent_code(family):
            # Agent code is built, and canaried, in a child process (agent/isolate.py).
            try:
                got = isolate.build_family(self.campaign, family,
                                           canary=bool(self.campaign.leak_canary))
            except RuntimeError as e:
                got = {"findings": {}, "errors": [["spec_invalid", "*", str(e)]], "canary": None}
            findings = {n: [Finding(**f) for f in fs] for n, fs in got["findings"].items()}
            reasons += [(Refusal(code), f"{name}: {msg}") for code, name, msg in got["errors"]]
            for name, fs in findings.items():
                reasons += [(_refusal_for(f.code), f"{name}: {f.message}") for f in fs
                            if f.level == "error"]
            if got["canary"] is not None:
                canary_record = got["canary"]["record"]
                reasons += [(Refusal.COORDINATE_LEAK, m) for m in got["canary"]["leaks"]]
        elif not reasons:
            findings = {}
            for name, spec in family.arms.items():
                try:
                    findings[name] = build_arm(spec)
                except ComponentError as e:
                    findings[name] = []
                    reasons.append((Refusal(e.code.lower()), f"{name}: {e.message}"))
                except FileNotFoundError as e:
                    findings[name] = []
                    reasons.append((Refusal.CACHE_MISSING,
                                    f"{name}: build failed: {type(e).__name__}: {e}"))
                except Exception as e:
                    findings[name] = []
                    reasons.append((Refusal.SPEC_INVALID,
                                    f"{name}: build failed: {type(e).__name__}: {e}"))
            for name, fs in findings.items():
                reasons += [(_refusal_for(f.code), f"{name}: {f.message}") for f in fs
                            if f.level == "error"]
        warnings = [(name, f) for name, fs in findings.items() for f in fs if f.level == "warn"]
        status = "refused" if reasons else "accepted"
        costs = {name: _arm_costs(spec) for name, spec in family.arms.items()}
        if not reasons:
            # Persist first: an "accepted" ledger entry must never exist without its family file.
            self._persist(family, warnings, costs)
        self.ledger.append(LedgerEntry(fid, self.campaign.name, status, time.time(),
                                       family.hypothesis.text, len(family.arms),
                                       len(family.contrasts), family.parent,
                                       [f"{r.value}: {m}" for r, m in reasons],
                                       n_runs=len(new), gpu_hours=hours, canary=canary_record,
                                       agent=dict(self.agent) or {"name": "unknown"},
                                       commit=_git_head(self.campaign.home)))
        if reasons:
            _tsv(self)
            return Refused(fid, tuple(reasons), tuple(f for _, f in warnings))
        return Accepted(fid, tuple(f for _, f in warnings), costs, hours, len(new), reused)

    # -- run --------------------------------------------------------------------------
    def run(self, family_id: str) -> Status:
        """Enqueue one job per (arm, seed) through imprinter.queue and make sure a queue is
        running. Caches were built at propose time; a missing one refuses CACHE_MISSING."""
        from imprinter import cache
        from imprinter.queue.add_jobs import append
        from imprinter.queue.env import job
        self._check_terms()         # a family proposed under the old terms is not run under new ones
        family, _ = self._load(family_id)
        latest = self.ledger.latest(self.campaign.name).get(family_id)
        if latest is not None and latest.status in ("complete", "abandoned"):
            return self.status(family_id)       # finished: nothing to queue, nothing to re-mark
        missing = [f"{n}.{c.name}" for n, s in family.arms.items() for c in s.coordinates
                   if cache.lookup(s.corpus, c) is None]
        if missing:
            raise HarnessRefusal(Refusal.CACHE_MISSING, f"no cache entry for {missing}")
        from imprinter import machine
        try:
            kind = machine.device_kind(self.campaign.device)
        except machine.DeviceUnavailable as e:
            raise HarnessRefusal(Refusal.DEVICE_UNAVAILABLE,
                                 f"{e}; the campaign asks for {self.campaign.device!r}") from None
        m = machine.load()
        if kind != "cpu" and not m.usable(kind):
            raise HarnessRefusal(Refusal.DEVICE_UNAVAILABLE,
                                 f"the machine file ({m.source}) leaves no {kind} device usable")
        # "auto" is resolved once, here: every job and the queue get the concrete kind, so a job
        # that finds no such device fails loudly instead of training somewhere else.
        self._device_kind = kind
        jp = os.path.join(self.root, "jobs.json")
        have = {j["name"] for j in json.load(open(jp))} if os.path.exists(jp) else set()
        jobs = []
        for name, spec in sorted(family.arms.items()):
            aid = spec.arm_id()
            sp = os.path.join(self.root, "specs", f"{aid}.json")
            _write_atomic(sp, spec.to_json())
            for s in family.seeds:
                if _job_name(aid, s) in have:      # queued by an earlier family: reused
                    continue
                out = self._run_dir(aid, s)
                # runqueue runs the command through a shell: every value is quoted.
                q = shlex.quote
                comp = f" --components {q(self.campaign.dir)}" if self.campaign.dir else ""
                jobs.append(job(_job_name(aid, s),
                                f"{q(sys.executable)} -m imprinter.cli train {q(sp)} "
                                f"--seed {q(str(s))} --out {q(out)} --device {q(kind)} "
                                f"--max_iters={q(str(spec.schedule.max_iters))} "
                                f"--family {q(family_id)} --campaign-name {q(self.campaign.name)} "
                                f"--ledger {q(self.ledger.path)}{comp}", out))
        if jobs:
            append(jp, jobs)
        self._ensure_queue()
        self._mark(family, "running")
        return self.status(family_id)

    def _ensure_queue(self) -> None:
        from imprinter.queue.runqueue import _alive
        pid_path = os.path.join(self.root, "queue.pid")
        if os.path.exists(pid_path) and _alive(int(open(pid_path).read())):
            return
        from imprinter import machine
        kind = getattr(self, "_device_kind", None) or machine.device_kind(self.campaign.device)
        # Detached: a short-lived launcher starts the queue in a session of its own, prints its
        # pid and exits, so the queue is adopted by init and is no descendant of this process.
        # A caller that kills this command's process tree (an agent's shell tool on a timeout)
        # must never take the queue and its training jobs with it.
        launcher = ("import subprocess, sys; log = open(sys.argv[1], 'a'); "
                    "p = subprocess.Popen(sys.argv[2:], stdout=log, stderr=subprocess.STDOUT, "
                    "stdin=subprocess.DEVNULL, start_new_session=True); print(p.pid)")
        p = subprocess.Popen([sys.executable, "-c", launcher, os.path.join(self.root, "queue.log"),
                              sys.executable, "-m", "imprinter.queue.runqueue",
                              os.path.join(self.root, "jobs.json"), "--device", kind],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             cwd=REPO_ROOT)
        out, err = p.communicate(timeout=60)
        if p.returncode != 0 or not out.strip().isdigit():
            raise RuntimeError(f"the job queue did not start: {err.strip()[-300:]}")
        _write_atomic(pid_path, out.strip())

    def status(self, family_id: str, *, sleep=time.sleep) -> Status:
        from imprinter import machine
        family, _ = self._load(family_id)
        sp = os.path.join(self.root, "jobs.json.state.json")
        state = {}
        for attempt in range(3):          # runqueue writes this file non-atomically
            try:
                state = json.load(open(sp)) if os.path.exists(sp) else {}
                break
            except json.JSONDecodeError:
                if attempt == 2:
                    raise
                sleep(1)
        final = next(iter(family.arms.values())).schedule.max_iters
        per_arm: dict[str, dict[int, str]] = {}
        last: dict[str, dict[int, int]] = {}
        for name, spec in family.arms.items():
            per_arm[name], last[name] = {}, {}
            for s in family.seeds:
                st = state.get(_job_name(spec.arm_id(), s), {}).get("status", "pending")
                step = _last_val_step(self._run_dir(spec.arm_id(), s))
                if st == "done" and (step is None or step < final):
                    st = "failed"            # exited 0 short of its last step: not a success
                per_arm[name][s] = "failed" if st == "orphaned" else st
                last[name][s] = -1 if step is None else step
        flat = [v for d in per_arm.values() for v in d.values()]
        if all(v == "done" for v in flat):
            status = "complete"
        elif any(v == "failed" for v in flat):
            status = "failed"
        elif any(v in ("running", "done") for v in flat):
            status = "running"
        else:
            status = "accepted"
        left = sum(v != "done" for v in flat)
        return Status(family_id, status, per_arm, last,
                      left * self.campaign.hours_per_run / machine.load().cap())

    def results(self, family_id: str, *, partial: bool = False) -> FamilyReport:
        """The scored family. Refuses PARTIAL_READ unless ``partial``, in which case the report
        is marked non-reportable and its rows carry the finished n only."""
        from imprinter.stats.paired import Ragged
        from imprinter.stats.score import PartialRead, ScoreRefused, score
        family, meta = self._load(family_id)
        seen = [e.status for e in self.ledger.entries(self.campaign.name) if e.family_id == family_id]
        if "accepted" not in seen or ("running" in seen and seen.index("running") < seen.index("accepted")):
            raise HarnessRefusal(Refusal.NOT_PROPOSED, f"family {family_id}: the ledger holds no "
                                 "'accepted' entry written before its runs started; propose it first")
        st = self.status(family_id)
        if st.status != "complete" and not partial:
            raise HarnessRefusal(Refusal.PARTIAL_READ, f"family {family_id} is {st.status}; "
                                 "pass partial=True for a non-reportable read")
        if st.status == "complete":
            self._check_finished(family)
            # Verify against the FIRST complete entry that carries hashes; never re-mark a family
            # that has been marked complete (a later ordinary line must not launder an edit).
            completes = [e for e in self.ledger.entries(self.campaign.name)
                         if e.family_id == family_id and e.status == "complete"]
            if not completes:
                self._mark(family, "complete", self._integrity(family))
            else:
                self._check_integrity(family, next((e for e in completes if e.integrity), completes[0]))
        latest = self.ledger.latest(self.campaign.name)
        position = {"k": list(latest).index(family_id) + 1, **self.ledger.summary(self.campaign.name)}
        overrides: dict[str, list[str]] = {}
        for w in meta["warnings"]:
            if w["code"].endswith("_ACKNOWLEDGED"):
                overrides.setdefault(w["arm"], []).append(w["message"])
        run_dirs = {n: {s: self._run_dir(sp.arm_id(), s) for s in family.seeds}
                    for n, sp in family.arms.items()}
        try:
            rep = score(family, run_dirs, partial=partial, ledger_position=position,
                        overrides=overrides, arm_costs=meta["arm_costs"],
                        allowed_statistics=self.campaign.allowed_statistics)
            if st.status == "complete":
                self._record_scored(family_id, rep)
            return rep
        except ScoreRefused as e:
            raise HarnessRefusal(Refusal(e.code.lower()), e.message)
        except Ragged as e:
            raise HarnessRefusal(Refusal.RAGGED, str(e))
        except PartialRead as e:
            raise HarnessRefusal(Refusal.PARTIAL_READ, str(e))

    def _record_scored(self, family_id: str, rep: FamilyReport) -> None:
        """The first scoring of a complete family: ``scored/<fid>.json`` (what results.tsv
        reads, so writing the table never scores anything), then the table."""
        p = os.path.join(self.root, "scored", f"{family_id}.json")
        if os.path.exists(p):
            return
        r = rep.rows[0] if rep.rows else None
        _write_atomic(p, json.dumps({"verdict": rep.verdict,
                                     "mean": f"{r.result.mean:+.5f}" if r else "",
                                     "q": f"{r.q:.3g}" if r else ""}))
        _tsv(self)

    def wait(self, family_id: str, *, poll_s: float = 60, timeout_h: float | None = None,
             sleep=time.sleep, clock=time.time) -> Status:
        """Block until the family is complete or failed (the agent's loop: run, wait, read).
        Polls status() every poll_s seconds; TimeoutError after timeout_h hours."""
        t0 = clock()
        latest = self.ledger.latest(self.campaign.name).get(family_id)
        if latest is None or latest.status == "refused":
            raise HarnessRefusal(Refusal.NOT_PROPOSED, f"family {family_id} was never accepted")
        if latest.status == "accepted":
            # run() queues only this family's missing pairs: a family that shares runs with an
            # earlier one may look launched while its own runs were never queued.
            self.run(family_id)
        while True:
            st = self.status(family_id)
            if st.status in ("accepted", "running"):
                self._ensure_queue()            # a reboot or a killed queue leaves nothing running
            if st.status == "complete":
                self.results(family_id)            # marks it complete (integrity), writes the table
                return st
            if st.status == "failed":
                self._mark(self._load(family_id)[0], "abandoned")   # as _await does
                return st
            if timeout_h is not None and clock() - t0 > timeout_h * 3600:
                raise TimeoutError(f"{family_id}: still {st.status} after {timeout_h} h")
            sleep(poll_s)

    # -- search -----------------------------------------------------------------------
    def search(self, proposer, *, poll_s: float = 300, sleep=time.sleep) -> list[FamilyReport]:
        """Drive a proposer callable ``(SearchSpace, list[FamilyReport]) -> Proposal | None``
        through propose/run/results until it returns None or the campaign's GPU-hour budget is
        spent. There is no family-count cap (ruled: DESIGN.md §11). The harness, not the
        proposer, decides when a family is complete and what its verdict is."""
        reports: list[FamilyReport] = []
        # Resume: families a crashed or killed search left accepted/running.
        for e in list(self.ledger.latest(self.campaign.name).values()):
            if e.status in ("accepted", "running"):
                if e.status == "accepted" and not self._launched(e.family_id):
                    self.run(e.family_id)
                else:
                    self._ensure_queue()    # a reboot or a died run() leaves no queue process
                r = self._await(e.family_id, poll_s, sleep)
                if r is not None:
                    reports.append(r)
        while True:
            space = self.space()
            if space.gpu_hours_remaining is not None and space.gpu_hours_remaining <= 0:
                break
            p = proposer(space, reports)
            if p is None:
                break
            refused_before = {e.family_id for e in space.prior if e.status == "refused"}
            out = self.propose(p)
            if isinstance(out, Refused):
                if any(r is Refusal.BUDGET for r, _ in out.reasons):
                    break
                if out.family_id in refused_before or any(
                        r is Refusal.DUPLICATE_ARM for r, _ in out.reasons):
                    raise SearchStalled(f"family {out.family_id} was refused before: "
                                        f"{[m for _, m in out.reasons]}")
                continue
            self.run(out.family_id)
            r = self._await(out.family_id, poll_s, sleep)
            if r is not None:
                reports.append(r)
        return reports

    def _pair_unusable(self, arm_id: str, seed: int, spec: Spec) -> str | None:
        """Why a pair of an abandoned family cannot be reused, or None. Abandoning a family does
        not cancel its queued jobs, so a pending or running pair is still in flight (and a later
        family's wait restarts the queue); only a failed or orphaned job, or one that ended
        short of the schedule's last step, is refused."""
        sp = os.path.join(self.root, "jobs.json.state.json")
        try:
            state = json.load(open(sp)) if os.path.exists(sp) else {}
        except ValueError:
            state = {}
        st = state.get(_job_name(arm_id, seed), {}).get("status")
        if st in ("failed", "orphaned"):
            return f"is {st}"
        if st != "done":
            return None                       # pending, running, or never queued: in flight
        from imprinter.stats.paired import read_curve
        log = os.path.join(self._run_dir(arm_id, seed), "train.jsonl")
        steps = [s for s, _ in read_curve(log)] if os.path.exists(log) else []
        if not steps or max(steps) < spec.schedule.max_iters:
            return "ended short of its last step"
        return None

    def _launched(self, family_id: str) -> bool:
        family, _ = self._load(family_id)
        jp = os.path.join(self.root, "jobs.json")
        names = {j["name"] for j in json.load(open(jp))} if os.path.exists(jp) else set()
        return any(_job_name(sp.arm_id(), sd) in names
                   for sp in family.arms.values() for sd in family.seeds)

    def _await(self, family_id: str, poll_s: float, sleep) -> FamilyReport | None:
        while (st := self.status(family_id, sleep=sleep)).status not in ("complete", "failed"):
            sleep(poll_s)
        if st.status == "failed":
            self._mark(self._load(family_id)[0], "abandoned")
            return None
        return self.results(family_id)

    # -- internals --------------------------------------------------------------------
    def _persist(self, family: Family, warnings: list[tuple[str, Finding]], costs: dict) -> None:
        meta = {"warnings": [{"arm": a, **dataclasses.asdict(f)} for a, f in warnings],
                "arm_costs": costs}
        _write_atomic(os.path.join(self.root, "families", f"{family.family_id()}.json"),
                      json.dumps({"family": family.to_dict(), **meta}, indent=1))

    def _load(self, family_id: str) -> tuple[Family, dict]:
        with open(os.path.join(self.root, "families", f"{family_id}.json")) as f:
            d = json.load(f)
        family = Family.from_dict(d.pop("family"))
        if family.family_id() != family_id:
            raise HarnessRefusal(Refusal.FAMILY_TAMPERED, f"{family_id}.json holds a family whose "
                                 f"id is {family.family_id()}; the file was edited")
        return family, d

    def _integrity(self, family: Family) -> dict:
        def sha(path: str) -> str:
            try:
                with open(path, "rb") as f:
                    return hashlib.sha256(f.read()).hexdigest()
            except OSError:
                return ""
        return {"family": sha(os.path.join(self.root, "families", f"{family.family_id()}.json")),
                "logs": {f"{sp.arm_id()}/s{s}": sha(os.path.join(self._run_dir(sp.arm_id(), s),
                                                                  "train.jsonl"))
                         for sp in family.arms.values() for s in family.seeds}}

    def _check_finished(self, family: Family) -> None:
        """Each run's log against the hash its train process recorded as it exited. A run with no
        record (written by hand, or before the record existed) is not checked here."""
        rec = self.ledger.finished_runs()
        bad = []
        for sp in family.arms.values():
            for s in family.seeds:
                key = f"{sp.arm_id()}/s{s}"
                if key in rec and self._integrity_sha(os.path.join(self._run_dir(sp.arm_id(), s),
                                                                    "train.jsonl")) != rec[key]:
                    bad.append(key)
        if bad:
            raise HarnessRefusal(Refusal.LOG_TAMPERED, f"these logs changed after their run "
                                 f"finished: {bad}")

    @staticmethod
    def _integrity_sha(path: str) -> str:
        try:
            with open(path, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
        except OSError:
            return ""

    def _check_integrity(self, family: Family, entry: LedgerEntry) -> None:
        """Compare the family file and logs with the hashes taken when the family was first
        marked complete. Detects an edit after that moment by anyone who does not also rewrite
        the (chained) ledger; it is tamper-evidence, not a security boundary. The real check
        is an independent retrain."""
        if not entry.integrity:
            if self.ledger.chained:       # a chained ledger's completions always carry hashes
                raise HarnessRefusal(Refusal.LOG_TAMPERED, f"family {entry.family_id} is marked "
                                     "complete with no integrity record")
            return                        # a milestone-1 ledger predates them
        now, was = self._integrity(family), entry.integrity
        bad = ([] if now["family"] == was.get("family") else ["the family file"]) + \
            sorted(k for k in set(now["logs"]) | set(was.get("logs", {}))
                   if now["logs"].get(k) != was.get("logs", {}).get(k))
        if bad:
            raise HarnessRefusal(Refusal.LOG_TAMPERED, f"changed since the family completed: {bad}")

    def _mark(self, family: Family, status: str, integrity: dict | None = None) -> None:
        # The family's cost is carried forward from its latest entry, so a status change never
        # re-counts the (arm, seed) pairs it reused.
        prev = self.ledger.latest(self.campaign.name).get(family.family_id())
        n = prev.n_runs if prev is not None else len(family.arms) * len(family.seeds)
        self.ledger.append(LedgerEntry(family.family_id(), self.campaign.name, status, time.time(),
                                       family.hypothesis.text, len(family.arms),
                                       len(family.contrasts), family.parent, n_runs=n,
                                       integrity=integrity or {},
                                       gpu_hours=None if prev is None else prev.gpu_hours,
                                       agent={} if prev is None else dict(prev.agent),
                                       commit="" if prev is None else prev.commit))
        if status in ("refused", "abandoned"):
            _tsv(self)

    def _run_dir(self, arm_id: str, seed: int) -> str:
        return os.path.join(self.root, "runs", arm_id, f"s{seed}")

    def _queued_pairs(self) -> dict[tuple[str, int], tuple[str, str]]:
        """(arm_id, seed) -> (family_id, that family's latest status), for every persisted
        family. Arm ids are content hashes, so a pair is the same model on the same data
        wherever it is queued (plan ruling 7)."""
        latest = self.ledger.latest(self.campaign.name)
        d = os.path.join(self.root, "families")
        files = {fn[:-5] for fn in os.listdir(d) if fn.endswith(".json")} if os.path.isdir(d) else set()
        # A pair belongs to the family that first queued it: families in ledger accept order
        # (then any file the ledger does not name, by id), so which family's status rules a
        # shared pair never depends on how the ids happen to sort.
        order: list[str] = []
        for e in self.ledger.entries(self.campaign.name):
            if e.status == "accepted" and e.family_id in files and e.family_id not in order:
                order.append(e.family_id)
        order += sorted(files - set(order))
        out: dict[tuple[str, int], tuple[str, str]] = {}
        for fid in order:
            fam, _ = self._load(fid)
            st = latest[fid].status if fid in latest else "accepted"
            for sp in fam.arms.values():
                for s in fam.seeds:
                    out.setdefault((sp.arm_id(), s), (fid, st))
        return out

    def _committed_hours(self) -> float:
        spent = ("accepted", "running", "complete", "abandoned")
        return sum(e.gpu_hours if e.gpu_hours is not None else e.n_runs * self.campaign.hours_per_run
                   for e in self.ledger.latest(self.campaign.name).values() if e.status in spent)


_CODE_TO_REFUSAL = {
    "PLANES_EXCEED_HEAD": Refusal.PLANES_EXCEED_HEAD,
    "INFERENCE_CONTRACT": Refusal.INFERENCE_CONTRACT,
    "ESTIMATOR_UNMEASURED": Refusal.ESTIMATOR_UNMEASURED,
    "ALIASING": Refusal.ALIASING,
    "ABSENT_CLASS": Refusal.ABSENT_CLASS,
    "LOOKAHEAD": Refusal.LOOKAHEAD,
    "NONE_SITE_UNREFERENCED": Refusal.NONE_SITE_UNREFERENCED,
    "PREFIX_AGREEMENT": Refusal.INFERENCE_CONTRACT,
    "PREFIX_UNVERIFIED": Refusal.INFERENCE_CONTRACT,
    **{c: Refusal(c.lower()) for c in ("COMPONENT_UNRESOLVED", "COMPONENT_API", "COMPONENT_ARGS",
                                       "CODE_PIN", "DATA_MISMATCH", "DATA_SOURCE",
                                       "BUILD_NONDETERMINISTIC")},
}


def _refusal_for(code: str) -> Refusal:
    return _CODE_TO_REFUSAL.get(code, Refusal.SPEC_INVALID)


def _refusal_for_family(problem: str) -> Refusal:
    if "seed" in problem:
        return Refusal.UNPAIRED_SEEDS
    if "schedule" in problem or "geometry" in problem:
        return Refusal.SCHEDULE_MISMATCH
    if "token stream" in problem:
        return Refusal.STREAM_MISMATCH
    if "control" in problem:
        return Refusal.CONTROL_UNPAIRED
    if "predicate" in problem:
        return Refusal.NO_PREDICATE
    if "arm_id" in problem:
        return Refusal.DUPLICATE_ARM
    return Refusal.SPEC_INVALID
