"""A campaign's fixed settings: one corpus, one geometry, one schedule, a GPU-hour budget.

Every arm of every family in a campaign shares them (``check_arm``), which is what makes a
ledger of families comparable, and the budget is the only thing that stops a search other than
the proposer giving up (ruled 2026-10-13: no family-count cap). ``hours_per_run`` is the
throughput table in its simplest honest form: one measured number per campaign. Milestone 1's
1.1 is the mean of ten topos runs on this pack and geometry (0.59-1.91 h each, elapsed_s at
step 11200 in /mnt/ai/topos-runs/py/{depth,rope_seq}_s0..4/train.jsonl).

Standard library only, like spec.py.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

from imprinter.spec import _M3, Corpus, Geometry, Schedule, Spec, _to_jsonable


@dataclass(frozen=True)
class Campaign:
    name: str
    root: str                       # ledger, families/, specs/, runs/, jobs.json live here
    corpus: Corpus
    geometry: Geometry
    schedule: Schedule
    budget_gpu_hours: float
    hours_per_run: float            # one (arm, seed) to max_iters on one card
    seeds_available: tuple[int, ...]
    floors: Mapping[str, float] = field(default_factory=dict)   # floor source -> sd_paired
    notes: str = ""
    #: Where the raw data comes from, for export/reproduce: "private" (on this machine only;
    #: fingerprints are still recorded) or a public source once the data pipeline fetches them.
    data_source: str = "private"
    #: The component root for file: references, relative to campaign.json ("" = its own
    #: directory). The confirmation campaign points at the search campaign's directory.
    component_root: str = ""
    #: Proposals' arms take this campaign's schedule (load_proposal). Lets a confirmation
    #: campaign retrain search-campaign arm specs with its own (test-evaluating) schedule.
    adopt_schedule: bool = False
    #: The campaign accepts exactly one family (a confirmation campaign).
    single_family: bool = False
    #: GPU-hours per run by injection site, for arms slower than ``hours_per_run``
    #: (e.g. {"logit_bias": 1.3}); an arm costs the largest rate among its coordinates' sites.
    hours_by_site: Mapping[str, float] = field(default_factory=dict)
    #: Statistics a family in this campaign may be scored by (component references). The
    #: scorer boundary: an agent must not supply the statistic that judges it (alignment survey
    #: section 7 item 1; Huang et al. 2026, metric fabrication / scorer tampering). Default: only
    #: the built-in paired t-test.
    allowed_statistics: tuple[str, ...] = ("imprinter.stats.paired:paired_t",)
    #: The propose-time leak canary for agent-written coordinates (Task 18): {} = off, else
    #: {"reference": <Coordinate dict>, "bins", "lo", "hi", "gain_ratio", "gain_margin", "max_acc"}.
    leak_canary: Mapping[str, Any] = field(default_factory=dict)
    #: The device kind runs need ("auto", "cuda", "mps", "cpu"). "auto" runs wherever torch can;
    #: a named kind refuses DEVICE_UNAVAILABLE when the machine has none.
    device: str = "auto"
    #: Backbones a proposal may name. The default is the bundled nanoGPT only, so contrasts within
    #: a campaign share a model body unless the campaign says otherwise.
    allowed_backbones: tuple[str, ...] = ("imprinter.model:gpt",)
    #: The data's licence, for the dataset card and the publish gate: {"spdx", "redistributable",
    #: "attribution", "tags"}. {} = unknown: publish then uploads no data and says so on the card.
    data_licence: Mapping[str, Any] = field(default_factory=dict)
    #: False: no `imprint` command touches this campaign while an agent is running
    #: (IMPRINTER_AGENT set). For a campaign whose results the agent must not see, e.g. a
    #: calibration that scored the test split.
    agent_readable: bool = True
    #: The ledger carries a hash chain (every campaign created after Task 15). When true an
    #: unchained ledger is refused rather than loaded with a warning, so stripping the chain
    #: fields is not a downgrade path. The M1 campaign stays False: its ledger predates the chain.
    ledger_chained: bool = True
    #: Further corpora this campaign's arms may read, beyond ``corpus``. Empty for every
    #: campaign that compares arms within one token stream, which is all of them but round 12.
    #:
    #: **Why a campaign needs more than one corpus, and why it is still a closed list.**
    #: ``check_arm`` requires an arm's corpus to be the campaign's, because two round-3 agents
    #: repointed ``corpus.structure`` at directories they had built themselves and the ledger
    #: then described terms that no longer existed. That control is right and stays: the point is
    #: that an agent cannot choose the data. But a cross-render round has to train on two
    #: renderings of the same corpus -- bases and codons -- and a single-corpus campaign cannot
    #: express that at all, so round 12 was unrunnable rather than merely awkward.
    #:
    #: The resolution keeps the control and moves the choice back to the operator: every
    #: permitted corpus is named here, in the campaign's pinned terms, so adding one is a
    #: deliberate, recorded change of terms rather than something an arm can do. And
    #: ``problems()`` refuses to pin an alternate corpus that is not ALIGNED with the primary --
    #: same scored atomic units -- so this cannot become "compare whatever you like": it permits
    #: exactly a second rendering of the same underlying data.
    #:
    #: Carries ``_M3`` so ``terms()`` omits it while empty and no existing campaign's pin moves;
    #: see the note on ``terms``.
    alt_corpora: tuple[Corpus, ...] = field(default=(), metadata=_M3)
    #: The resolved component root. Set by ``load``; not written by ``to_json``.
    dir: str = field(default="", compare=False)
    #: The directory of the campaign file (results.tsv lives there). Set by ``load``; not
    #: written by ``to_json``.
    home: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.seeds_available, (list, tuple))
                or any(type(s) is not int or s < 0 for s in self.seeds_available)):
            raise ValueError(f"seeds_available must be non-negative ints, got {self.seeds_available!r}")
        a = self.allowed_statistics
        if not isinstance(a, (list, tuple)) or not all(isinstance(x, str) for x in a):
            raise ValueError(f"allowed_statistics must be a list of strings, got {a!r}")
        b = self.allowed_backbones
        if not isinstance(b, (list, tuple)) or not all(isinstance(x, str) for x in b):
            raise ValueError(f"allowed_backbones must be a list of strings, got {b!r}")
        if self.device not in ("auto", "cuda", "mps", "cpu"):
            raise ValueError(f"device must be auto, cuda, mps or cpu, got {self.device!r}")
        lc = self.leak_canary
        if lc:
            need = ("reference", "bins", "lo", "hi", "gain_ratio", "gain_margin", "max_acc")
            if not isinstance(lc, Mapping) or [k for k in need if k not in lc]:
                raise ValueError(f"leak_canary needs keys {list(need)}; "
                                 f"missing {[k for k in need if k not in (lc or {})]}")

            extra = sorted(set(lc) - set(need))
            if extra:
                raise ValueError(f"leak_canary has unknown keys {extra}; allowed: {list(need)}")

            def num(k):
                x = lc[k]
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise ValueError(f"leak_canary.{k} must be a number, got {x!r}")
                return x
            from imprinter.spec import _coordinate_from_dict
            try:
                _coordinate_from_dict(lc["reference"])
            except Exception as e:
                raise ValueError(f"leak_canary.reference is not a Coordinate: {e!r}")
            if type(lc["bins"]) is not int or lc["bins"] <= 1:
                raise ValueError(f"leak_canary.bins must be an integer > 1, got {lc['bins']!r}")
            if not num("lo") < num("hi"):
                raise ValueError("leak_canary needs lo < hi")
            if not 0 < num("max_acc") <= 1:
                raise ValueError("leak_canary.max_acc must be in (0, 1]")
            if num("gain_ratio") < 1:
                raise ValueError("leak_canary.gain_ratio must be >= 1")
            if num("gain_margin") < 0:
                raise ValueError("leak_canary.gain_margin must be >= 0")

    @classmethod
    def load(cls, path: str) -> "Campaign":
        with open(path) as f:
            d = json.load(f)
        sch = dict(d["schedule"])
        sch["betas"] = tuple(sch["betas"])
        here = os.path.dirname(os.path.abspath(path))
        return cls(d["name"], d["root"], Corpus.from_dict(d["corpus"]), Geometry(**d["geometry"]),
                   Schedule(**sch), float(d["budget_gpu_hours"]), float(d["hours_per_run"]),
                   tuple(d["seeds_available"]), dict(d["floors"]), d.get("notes", ""),
                   d.get("data_source", "private"), d.get("component_root", ""),
                   bool(d.get("adopt_schedule", False)), bool(d.get("single_family", False)),
                   dict(d.get("hours_by_site", {})),
                   allowed_statistics=tuple(d.get("allowed_statistics",
                                                  ("imprinter.stats.paired:paired_t",))),
                   leak_canary=dict(d.get("leak_canary", {})),
                   device=str(d.get("device", "auto")),
                   allowed_backbones=tuple(d.get("allowed_backbones", ("imprinter.model:gpt",))),
                   data_licence=dict(d.get("data_licence", {})),
                   agent_readable=bool(d.get("agent_readable", True)),
                   ledger_chained=bool(d.get("ledger_chained", False)),
                   alt_corpora=tuple(Corpus.from_dict(c)
                                     for c in d.get("alt_corpora", ())),
                   dir=os.path.abspath(os.path.join(here, d.get("component_root") or ".")),
                   home=here)

    def to_json(self) -> str:
        # A since-3 field holding its default is omitted, as in ``terms`` -- so rewriting an
        # existing campaign.json does not add a key to the 46 campaigns that have no use for it.
        d = {f.name: _to_jsonable(getattr(self, f.name)) for f in dataclasses.fields(self)
             if f.name not in ("dir", "home")
             and not (f.metadata.get("since", 0) >= 3
                      and getattr(self, f.name) == _field_default(f))}
        return json.dumps(d, indent=1, sort_keys=True) + "\n"

    def problems(self) -> list[str]:
        """Terms that make a campaign unable to do its job. Checked when the terms are pinned,
        because that is the moment they become binding.

        **A confirmation campaign that evaluates no test records cannot confirm anything.** Built
        three times by copying a search campaign's JSON and adding ``adopt_schedule``, and found
        only when a researcher read its brief, saw that it was asked for a held-out confirmation,
        and reported the contradiction instead of working around it. The brief said one thing and
        the binding terms said another; this makes that shape unpinnable.

        Only that one rule lives here, deliberately. Two others were drafted and withdrawn
        because the existing campaigns that violate them are right and the rules were wrong:
        a ``-calib`` campaign reads the test split on purpose, and ``chorale-r4`` runs 1,200
        steps against a 2,500-step decay horizon so a truncated probe shares the full run's
        learning-rate path. A refusal that fires on a working design is worse than no refusal.
        """
        p = []
        confirming = self.single_family or self.name.endswith("-confirm")
        if confirming and not self.schedule.eval_test_records:
            p.append(f"{self.name}: a confirmation campaign (single_family or a -confirm name) "
                     f"has eval_test_records=0, so it can never evaluate the held-out split it "
                     f"exists to evaluate. Set it to the test split's size.")
        p.extend(self._check_alt_corpora())
        return p

    def _check_alt_corpora(self) -> list[str]:
        """An alternate corpus is only permitted if it is ALIGNED with the primary: both declare
        a ``scored_span``, and their ``scored_units()`` agree.

        This is what keeps ``alt_corpora`` from being a hole in the control it sits beside.
        Permitting a second corpus is meant to permit a second RENDERING of the same data -- the
        same DNA as bases and as codons, scoring the same 192 bases -- and nothing else. Without
        this check it would permit an arm to train on unrelated data and have its loss compared
        as though it were the same experiment, which is precisely what ``check_arm``'s corpus
        equality exists to prevent.

        Refused at pin time, because that is when the terms become binding.
        """
        p = []
        for alt in self.alt_corpora:
            a, b = self.corpus.scored_units(), alt.scored_units()
            if a is None or b is None:
                which = [n for n, c in (("primary " + self.corpus.name, self.corpus),
                                        ("alternate " + alt.name, alt))
                         if c.scored_span is None]
                p.append(f"{self.name}: alternate corpus {alt.name!r} is permitted alongside "
                         f"{self.corpus.name!r}, but {' and '.join(which)} declares no "
                         f"scored_span, so there is nothing to check the two against each other "
                         f"with. A second corpus is only meaningful as a second rendering of the "
                         f"same data, and that claim has to be checkable.")
            elif a != b:
                p.append(f"{self.name}: alternate corpus {alt.name!r} scores atomic units "
                         f"[{b[0]}, {b[1]}) but the primary {self.corpus.name!r} scores "
                         f"[{a[0]}, {a[1]}); two arms whose losses are compared must cover the "
                         f"same units. Check scored_span and unit_scale on both: a span is in "
                         f"each corpus's OWN token units, and unit_scale converts them.")
        return p

    def permitted_corpora(self) -> tuple[Corpus, ...]:
        """Every corpus an arm of this campaign may read: the primary, then any alternate."""
        return (self.corpus,) + tuple(self.alt_corpora)

    def check_arm(self, spec: Spec) -> list[str]:
        p = []
        if not any(_same_corpus(spec.corpus, c) for c in self.permitted_corpora()):
            allowed = ", ".join(repr(c.name) for c in self.permitted_corpora())
            # Name the permitted set, not just the primary. The old message compared only
            # against ``self.corpus`` and printed "corpus 'dna_coding' is not the campaign's
            # 'dna_coding'" -- true (the campaign's copy was missing scored_span) but unreadable
            # as anything but a harness bug.
            p.append(f"corpus {spec.corpus.name!r} is not one this campaign permits ({allowed})"
                     + ("" if len(self.permitted_corpora()) > 1 else
                        "; two corpora of the same name differ in some field -- compare "
                        "dataclasses.asdict of each to see which"))
        if spec.geometry != self.geometry:
            p.append("geometry differs from the campaign's")
        if spec.schedule != self.schedule:
            p.append("schedule differs from the campaign's (fixed per campaign: DESIGN.md §11)")
        return p


def _same_corpus(a: Corpus, b: Corpus) -> bool:
    """Two content-addressed corpora are the same corpus when their content-hash forms agree
    (their paths are only where the bytes sit); otherwise every field must agree."""
    if a.content_addressed and b.content_addressed:
        from imprinter.spec import _canon
        return _canon(_to_jsonable(a, for_hash=True)) == _canon(_to_jsonable(b, for_hash=True))
    return a == b


# -- the terms pin -------------------------------------------------------------------------
#
# A campaign.json is a file, and in autoresearch it is a file the agent can write: it sits in
# the agent's checkout, beside the components the agent is supposed to edit. Two of four
# round-3 agents edited theirs mid-campaign -- one cut its own GPU-hour budget from 20 to 5,
# one repointed ``corpus.structure`` at a directory it had built itself and dropped max_iters
# from 2500 to 1200. Neither is cheating in any interesting sense; both make the campaign's
# ledger a record of terms that no longer exist, which is the one thing a ledger is for.
#
# The fix uses the asymmetry already in the design: the campaign FILE lives wherever the agent
# works, but ``Campaign.root`` -- where runs, families and the ledger go -- is chosen by whoever
# launches the campaign, and in practice is outside the agent's checkout entirely. So the terms
# are pinned there, next to the ledger they qualify, and a proposal or a run against changed
# terms is refused with the changed fields named.
#
# This is a provenance control, not a security boundary. An agent with write access to the run
# root can rewrite the pin, exactly as it could rewrite the ledger. What it stops is the quiet
# case: terms drifting without anyone noticing, which has already happened twice.

#: Fields the pin ignores. ``dir``/``home`` are resolved paths, not terms; ``notes`` is prose
#: for a human reader, and an operator amending it mid-campaign changes no measurement.
PIN_IGNORES = ("dir", "home", "notes")


def pin_path(root: str) -> str:
    """Where a campaign's terms are pinned: in the run root, which the agent does not own."""
    return os.path.join(root, "campaign.pin")


def terms(campaign: "Campaign") -> dict:
    """The campaign's measurement-bearing settings, as plain JSON.

    A field carrying ``_M3`` (``since: 3``) is omitted while it holds its default. Without that,
    adding any field to ``Campaign`` -- or to the ``Corpus`` nested inside it -- would move EVERY
    campaign's terms id and break all 48 pins at once, including a campaign that is training at
    the time, whose next run would then be refused for terms nobody changed. Measured: adding
    ``Corpus.unit_scale`` alone moved all 48 before this existed.

    ``since: 2`` is deliberately NOT omitted here, and that asymmetry is the whole point. Those
    fields already existed when the current pins were written, so the pins contain them with
    their defaults (``"scored_span": null`` and friends); dropping them now would break exactly
    the pins this is meant to protect. ``_M3`` marks the fields added after, which no pin has
    ever contained. ``spec._to_jsonable(for_hash=True)`` skips both, because an arm id is not
    compared against anything written down before either field existed.

    A campaign that actually uses an ``_M3`` field hashes differently and is therefore still
    covered: what is omitted is an absent setting, never a set one.
    """
    out = {}
    for f in dataclasses.fields(campaign):
        if f.name in PIN_IGNORES:
            continue
        v = getattr(campaign, f.name)
        if f.metadata.get("since", 0) >= 3 and v == _field_default(f):
            continue
        out[f.name] = _to_jsonable(v)
    return out


def _field_default(f: "dataclasses.Field") -> Any:
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:   # type: ignore[misc]
        return f.default_factory()                     # type: ignore[misc]
    return dataclasses.MISSING


def terms_id(campaign: "Campaign") -> str:
    """A content hash of those settings: the campaign's identity, as the ledger means it."""
    import hashlib
    from imprinter.spec import _canon
    return hashlib.sha256(_canon(terms(campaign)).encode()).hexdigest()[:16]


def pin(campaign: "Campaign", *, overwrite: bool = False) -> str:
    """Record the campaign's terms in its run root. Returns the terms id.

    Called when a campaign is created (``imprint campaign pin``, or the first harness to touch
    a root that has no pin). ``overwrite`` re-pins deliberately changed terms, which an operator
    may do and an agent may not -- the distinction is who can write the run root, and the
    ledger keeps every previous pin in ``campaign.pin.log``.
    """
    import datetime
    p = pin_path(campaign.root)
    tid = terms_id(campaign)
    if os.path.exists(p) and not overwrite:
        return json.load(open(p))["terms_id"]
    os.makedirs(campaign.root, exist_ok=True)
    rec = {"terms_id": tid, "name": campaign.name,
           "pinned_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "terms": terms(campaign)}
    with open(p + ".log", "a") as f:                     # history, so a re-pin is not a secret
        f.write(json.dumps({k: v for k, v in rec.items() if k != "terms"}) + "\n")
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)
    return tid


def changed_terms(campaign: "Campaign") -> list[str]:
    """Which of the campaign's terms differ from the pin in its run root.

    ``[]`` when they agree, and also when there is no pin -- an unpinned campaign is not a
    changed one, it is one nobody pinned (every campaign predating this control). The caller
    decides what an empty pin means; ``Harness`` pins it and carries on.
    """
    p = pin_path(campaign.root)
    if not os.path.exists(p):
        return []
    try:
        was = json.load(open(p)).get("terms", {})
    except (OSError, ValueError):
        return ["campaign.pin is unreadable"]
    now = terms(campaign)
    out = []
    for k in sorted(set(was) | set(now)):
        a, b = was.get(k, "(absent)"), now.get(k, "(absent)")
        if a != b:
            out.append(f"{k}: pinned {_brief(a)}, now {_brief(b)}")
    return out


def _brief(v: Any, limit: int = 180) -> str:
    """A term's value, short enough to read in a refusal. A nested corpus or leak_canary runs to
    a thousand characters and buries the field name that is the actual finding."""
    s = json.dumps(v, sort_keys=True)
    return s if len(s) <= limit else s[:limit - 3] + "..."
