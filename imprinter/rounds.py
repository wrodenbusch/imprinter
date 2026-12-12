"""Opening and closing a round: the record that makes a result readable six months later.

A **round** is the human-level unit of work -- "does codon phase help a DNA model" -- and it spans
several campaigns: a calibration that measures the floor, a search, a control on a second corpus,
a confirmation on fresh seeds. The harness already records everything about a *family*. Nothing
recorded what a *round* was for, what data it ran on, or what it concluded, so a finished round
left behind thirty JSON files and no answer to "did this improve the model".

Two records fix that, and the split between them is the point:

``open.json``   written at the start, by ``imprint open``. **The question, in advance.** Plus
                every fact the harness can resolve by itself -- the datasets with their links,
                licences, sizes and whether their bytes verify; the pretrained model with its
                repository, revision and licence; every arm's coordinates and configuration; the
                guidance documents the researcher was given; the commit it all started from.
``close.json``  written at the end, by ``imprint close``. **Did anything improve the model, by
                the confirmation standard.** The researcher supplies the judgement -- yes or no,
                the conclusion, the lessons, what they withdrew -- and the harness fills in the
                facts again: which families ran, what the scored verdicts were, which commits.

**Why the question must be written down first.** A round that states its question at the end
states whichever question the results happen to answer. ``open`` therefore refuses without a
label and a question; everything else it can work out for itself.

**Why the harness resolves the facts rather than asking for them.** Every fact a human retypes is
a fact that can drift from the thing it describes. The dataset size, the licence, the model
revision, the arm configurations and the commit are all already on disk or in the specs, so they
are read, not requested -- and ``open`` records whether a content-addressed corpus's bytes
actually verified at the moment the round began, which is the one fact that cannot be
reconstructed afterwards.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any

#: Where round records live: a sibling of the per-campaign run roots, because a round spans
#: campaigns and belongs to none of them.
ENV_ROUNDS = "IMPRINTER_ROUNDS"


def rounds_root() -> str:
    """Read at call time, so a test or a shell can point it elsewhere."""
    from imprinter.cache import cache_root
    return os.environ.get(ENV_ROUNDS) or os.path.join(os.path.dirname(cache_root()), "rounds")


def round_dir(round_id: str, root: str | None = None) -> str:
    return os.path.join(root or rounds_root(), _slug(round_id))


class RoundError(Exception):
    """A record that would be misleading is refused rather than written."""


def _slug(s: str) -> str:
    out = "".join(c if (c.isalnum() or c in "-_") else "-" for c in (s or "").strip().lower())
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _git(args: list[str], cwd: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# ----------------------------------------------------------------------------- resolving facts

def _hub_link(repo: str, revision: str = "") -> str:
    if not repo:
        return ""
    return f"https://huggingface.co/{repo}" + (f"/tree/{revision}" if revision else "")


def _source_link(source: str, doi: str = "") -> str:
    """A clickable link for whatever locator a corpus carries. ``hf://datasets/org/name@sha``
    becomes a Hub URL; a DOI becomes a doi.org URL; an http locator is already one."""
    if doi:
        return f"https://doi.org/{doi}"
    if not source:
        return ""
    if source.startswith("hf://datasets/"):
        rest = source[len("hf://datasets/"):]
        repo, _, rev = rest.partition("@")
        rev = rev.split("/")[0]
        return f"https://huggingface.co/datasets/{repo}" + (f"/tree/{rev}" if rev else "")
    if source.startswith(("http://", "https://")):
        return source
    return ""


def dataset_facts(corpus: Any) -> dict:
    """Everything about a corpus that a reader needs and nobody should have to retype.

    ``bytes_verified`` is the one entry that cannot be reconstructed later: it records whether a
    content-addressed corpus's files actually hashed to its ``files`` map **at the moment the
    round opened**. A pack that was later rebuilt, or a locally-built pack that was never
    content-addressed at all, reads differently afterwards, and the difference matters to anyone
    deciding how much to trust the number.
    """
    meta = {}
    p = os.path.join(corpus.pack, "meta.json")
    if os.path.isfile(p):
        try:
            with open(p) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            meta = {}
    lic = dict(meta.get("licence") or {})
    doi = str(meta.get("doi") or "")
    verified: bool | None = None
    if getattr(corpus, "content_addressed", False):
        try:
            from imprinter import data
            verified = bool(data.matches(corpus))
        except Exception:                                  # noqa: BLE001 -- a report, not a gate
            verified = None
    n_tok = meta.get("n_tokens")
    return {
        "name": corpus.name,
        "render": corpus.render,
        "pack": corpus.pack,
        "block_size": corpus.block_size,
        "vocab_size": corpus.vocab_size,
        "n_records": meta.get("n_records"),
        "n_tokens": n_tok,
        "split": {k: meta.get(f"n_{k}") for k in ("train", "val", "test")},
        "continuous_dim": getattr(corpus, "continuous_dim", 0) or 0,
        "n_classes": getattr(corpus, "n_classes", 0) or 0,
        "scored_ids": list(getattr(corpus, "scored_ids", None) or ()) or None,
        "source": corpus.source or meta.get("source") or "",
        "doi": doi,
        "link": _source_link(corpus.source or str(meta.get("source") or ""), doi),
        "licence": lic.get("spdx") or "",
        "redistributable": lic.get("redistributable"),
        "attribution": lic.get("attribution") or "",
        "content_addressed": bool(getattr(corpus, "content_addressed", False)),
        "n_files_pinned": len(getattr(corpus, "files", {}) or {}),
        "bytes_verified": verified,
        "dataset": meta.get("dataset") or meta.get("suite") or "",
    }


def model_facts(spec: Any) -> dict:
    """What model the arms ran on. For the bundled from-scratch backbone that is the geometry and
    nothing else, and saying so explicitly matters: this project's own result is that a
    coordinate is worth about twenty percent from scratch and a twentieth of a percent frozen, so
    *which regime a number came from* is the first thing a reader needs.

    For an outside backbone the repository, revision and licence are read from the module that
    declares them (``REPO``, ``REVISION``, ``LICENCE`` by convention, as
    ``imprinter_extensions.progen`` does). A revision cannot be inferred from a reference, so a
    backbone that does not declare one is recorded as not declaring one rather than guessed at.
    """
    g = spec.geometry
    out = {
        "backbone": spec.backbone or "imprinter.model:gpt",
        "pretrained": bool(spec.backbone),
        "geometry": {"n_layer": g.n_layer, "n_head": g.n_head, "n_embd": g.n_embd},
        "repo": "", "revision": "", "link": "", "licence": "", "attribution": "",
        "params": None, "trained": "from scratch",
    }
    if not spec.backbone:
        return out
    mod = spec.backbone.split(":")[0]
    try:
        import importlib
        m = importlib.import_module(mod.rsplit(".", 1)[0] if ":" not in mod else mod)
    except Exception:                                      # noqa: BLE001 -- a report, not a gate
        m = None
    for attr, key in (("REPO", "repo"), ("REVISION", "revision")):
        v = getattr(m, attr, "") if m else ""
        if v:
            out[key] = str(v)
    lic = getattr(m, "LICENCE", None) if m else None
    if isinstance(lic, dict):
        out["licence"] = lic.get("spdx") or ""
        out["attribution"] = lic.get("attribution") or ""
    out["link"] = _hub_link(out["repo"], out["revision"])
    for attr in ("N_LAYER", "N_HEAD", "N_EMBD"):
        v = getattr(m, attr, None) if m else None
        if v is not None:
            out.setdefault("declared", {})[attr.lower()] = int(v)
    out["trained"] = "fine-tuned or frozen (see the arms)"
    return out


def _alloc_summary(a: Any) -> str:
    from dataclasses import fields as dc_fields
    from dataclasses import is_dataclass
    if not is_dataclass(a):
        return str(a)
    parts = []
    for f in dc_fields(a):
        v = getattr(a, f.name)
        d = f.default if f.default is not None else None
        if v == d or v in (None, (), {}, ""):
            continue
        parts.append(f"{f.name}={v}")
    return f"{type(a).__name__}({', '.join(parts)})"


def arm_facts(spec: Any) -> dict:
    """One arm's configuration, in the detail a reader needs to know what was actually run."""
    s = spec.schedule
    return {
        "name": spec.name,
        "arm_id": spec.arm_id(),
        "task": spec.task,
        "notes": spec.notes,
        "schedule": {"max_iters": s.max_iters, "records_per_step": s.records_per_step,
                     "token_budget": s.token_budget, "learning_rate": s.learning_rate,
                     "eval_records": s.eval_records,
                     "eval_test_records": s.eval_test_records},
        "coordinates": [{
            "name": c.name, "site": c.site.value, "kind": c.kind.value,
            "extractor": c.extract.name + (f" {dict(c.extract.params)}" if c.extract.params
                                           else ""),
            "allocation": _alloc_summary(c.allocation),
            "provenance": c.provenance.value,
            "at_inference": c.at_inference.mode.value,
            "why": c.why,
        } for c in spec.coordinates],
    }


def campaign_facts(path: str) -> dict:
    """One campaign as opened: its terms, its arms, its dataset and its model."""
    from imprinter.campaign import Campaign
    from imprinter.spec import Spec
    c = Campaign.load(path)
    d = os.path.dirname(os.path.abspath(path))
    arms, model = [], None
    for sp in sorted(_glob_specs(d)):
        try:
            spec = Spec.from_json(open(sp).read())
        except (OSError, ValueError, KeyError, TypeError):
            continue
        arms.append(arm_facts(spec))
        if model is None:
            model = model_facts(spec)
    return {
        "name": c.name,
        "campaign_json": os.path.abspath(path),
        "root": c.root,
        "dir": d,
        "evaluates_test": bool(c.schedule.eval_test_records),
        "seeds_available": list(c.seeds_available),
        "budget_gpu_hours": c.budget_gpu_hours,
        "floors": dict(c.floors or {}),
        "notes": c.notes,
        "dataset": dataset_facts(c.corpus) if getattr(c, "corpus", None) else None,
        "model": model,
        "arms": arms,
        "n_arms": len(arms),
    }


def _glob_specs(campaign_dir: str) -> list[str]:
    import glob
    return glob.glob(os.path.join(campaign_dir, "specs", "*.json"))


# ------------------------------------------------------------------------------- the records

@dataclass
class RoundCard:
    """``open.json``: what the round is for, and every fact the harness could resolve."""
    round: str
    label: str
    question: str
    opened: str = ""
    #: Free text: what would count as an answer. Optional, but the one field most worth filling.
    success_looks_like: str = ""
    #: **What would be new IF the round confirms something** -- a claim about the question,
    #: written in advance so it cannot be retrofitted to whatever the results support. This is
    #: not the novelty that goes on a finished card: see ``CloseOut.novelty``, which is about the
    #: improvement actually measured.
    novelty: str = ""
    campaigns: list[dict] = field(default_factory=list)
    guidance: list[dict] = field(default_factory=list)
    commit: dict = field(default_factory=dict)
    notes: str = ""
    kind: str = "round-open/1"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"


@dataclass
class CloseOut:
    """``close.json``: did anything improve the model, by the confirmation standard."""
    round: str
    #: **The headline, and the only required judgement.** True only if something improved the
    #: model by the confirmation standard this project holds to: fresh seeds AND the held-out
    #: test split. A separable effect on a search split is a reason to run a confirmation, not a
    #: result, and recording it as one is the single easiest way to mislead a later reader.
    improved: bool = False
    closed: str = ""
    #: What "confirmation" meant for this round, in words, because it has varied: five fresh
    #: seeds and the test split is the norm, but a calibration round gates on nothing and a
    #: screen deliberately never touches test.
    standard: str = ""
    #: The effect, in both units. Nats is what the harness measures; perplexity percent is what
    #: the field reports, and a round whose headline exists only in nats is a round nobody
    #: outside this project can size.
    headline: dict = field(default_factory=dict)
    #: The pre-registered predicate VERBATIM, with its verdict. Quoted rather than paraphrased so
    #: a predicate cannot be softened after the fact.
    predicate: dict = field(default_factory=dict)
    #: Claims withdrawn, including the round's own. A round that refuted one of its own earlier
    #: numbers is more trustworthy than one that did not, and the withdrawal is the record.
    refutations: list[str] = field(default_factory=list)
    #: The researcher's own words. Not summarised by the harness.
    conclusion: str = ""
    #: General lessons about imprinting, for the primer (protocol stage 8).
    lessons: list[str] = field(default_factory=list)
    #: **The novelty of what the round actually FOUND** -- the improvement it measured, and any
    #: finding that is not an improvement. A string, or a list of entries, one per finding.
    #:
    #: A round with ``improved=false`` can still have produced something new: round seven
    #: established that a structurally meaningless rotary period helps a DNA classifier exactly as
    #: much as the codon period, which is a real result and is not an improvement. Negative
    #: results, refutations of prior art, and method findings all belong here on the same footing
    #: as a gain, each saying which kind it is.
    #:
    #: Three things belong in each entry, in order:
    #:
    #:   1. the improvement, restated in one line, with its size;
    #:   2. whether that improvement has been reported before, and against what prior art;
    #:   3. if it has not, *why not* -- because the field solves the problem another way, because
    #:      nobody measures that contrast, because the mechanism did not exist.
    #:
    #: What must not happen is a negative result dressed up as a gain. Label the kind.
    #:
    #: Scope the claim to what was measured. "A period-3 rotary coordinate improves a 14M-parameter
    #: from-scratch nucleotide language model by 0.235% perplexity on held-out test data" is a
    #: novelty statement; "codon phase helps DNA models" is not.
    novelty: Any = ""
    families: list[dict] = field(default_factory=list)
    commits: list[dict] = field(default_factory=list)
    #: True when more than one commit carried the round, which means the code moved underneath it
    #: and no single revision reproduces every number.
    multi_commit: bool = False
    notes: str = ""
    kind: str = "round-close/1"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------------- opening

def open_round(round_id: str, label: str, question: str, campaigns: list[str],
               *, guidance: list[str] | None = None, success_looks_like: str = "",
               novelty: str = "", notes: str = "", root: str | None = None, repo: str = "",
               overwrite: bool = False) -> tuple[RoundCard, str]:
    """Write ``open.json`` for a round. Refuses without a label and a question.

    The refusal is the feature. Everything else here is resolved from the campaigns, so the only
    thing a human must supply is the thing only a human knows: what the round is trying to find
    out. A round that states its question afterwards states whichever question the numbers
    happened to answer.
    """
    rid = _slug(round_id)
    if not rid:
        raise RoundError("a round needs an id, e.g. --round r6-dna")
    if not (label or "").strip():
        raise RoundError(f"{rid}: a round needs a --label, e.g. "
                         "'Round 6 - codon phase on coding DNA'")
    if not (question or "").strip():
        raise RoundError(
            f"{rid}: a round needs a --question, written BEFORE it runs. This is refused rather "
            "than defaulted because a question recorded afterwards is whichever question the "
            "results happened to answer.")
    if not campaigns:
        raise RoundError(f"{rid}: name at least one --campaign campaign.json")
    d = round_dir(rid, root)
    path = os.path.join(d, "open.json")
    if os.path.exists(path) and not overwrite:
        raise RoundError(f"{path} already exists; pass --overwrite to replace it (the original "
                         "question is the thing most worth not losing)")
    facts, missing = [], []
    for p in campaigns:
        if not os.path.isfile(p):
            missing.append(p)
            continue
        facts.append(campaign_facts(p))
    if missing:
        raise RoundError(f"{rid}: no campaign file at {missing}")
    gid = []
    for g in guidance or []:
        gid.append({"path": os.path.abspath(g), "name": os.path.basename(g),
                    "exists": os.path.isfile(g)})
    repo = repo or os.getcwd()
    card = RoundCard(round=rid, label=label.strip(), question=question.strip(), opened=_now(),
                     success_looks_like=success_looks_like.strip(),
                     novelty=novelty.strip(), campaigns=facts,
                     guidance=gid, notes=notes,
                     commit={"sha": _git(["rev-parse", "HEAD"], repo),
                             "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo),
                             "subject": _git(["log", "-1", "--pretty=%s"], repo),
                             "dirty": bool(_git(["status", "--porcelain"], repo)),
                             "repo": os.path.abspath(repo)})
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(card.to_json())
    os.replace(tmp, path)
    return card, path


# ---------------------------------------------------------------------------------- closing

def _scored_families(card: RoundCard) -> list[dict]:
    """Every family the round's campaigns scored, with its cached verdict. Read from what the
    harness already wrote; nothing is re-scored, because scoring reads every run's log."""
    import glob
    out = []
    for c in card.campaigns:
        for p in sorted(glob.glob(os.path.join(c["root"], "scored", "*.json"))):
            try:
                with open(p) as f:
                    s = json.load(f)
            except (OSError, ValueError):
                continue
            out.append({
                "campaign": c["name"],
                "family_id": os.path.basename(p)[:-5],
                "evaluates_test": c["evaluates_test"],
                "verdict": s.get("verdict"),
                "hypothesis": (s.get("hypothesis") or {}).get("text") or s.get("hypothesis_text")
                              or "",
                "predicate": (s.get("hypothesis") or {}).get("predicate")
                             or s.get("predicate") or "",
                "headline": s.get("headline") or {},
            })
    return out


def _novelty(v: Any) -> Any:
    """A string or a list of entries, normalised and emptied of blanks."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    return [x.strip() if isinstance(x, str) else x for x in v
            if (x.strip() if isinstance(x, str) else x)]


def close_round(round_id: str, judgement: dict, *, root: str | None = None, repo: str = "",
                overwrite: bool = False) -> tuple[CloseOut, str]:
    """Write ``close.json``. Refuses without an explicit ``improved`` and a conclusion.

    ``judgement`` is the researcher's part -- improved, the standard it was judged by, the
    headline, the predicate and its verdict, refutations, the conclusion, the lessons. Everything
    else is resolved: the families that ran and their cached verdicts, and the commits that
    carried the round.
    """
    rid = _slug(round_id)
    d = round_dir(rid, root)
    op = os.path.join(d, "open.json")
    if not os.path.isfile(op):
        raise RoundError(f"{rid}: no open.json at {op}. A round is closed against the question it "
                         "was opened with; open it first.")
    with open(op) as f:
        card = RoundCard(**json.load(f))
    path = os.path.join(d, "close.json")
    if os.path.exists(path) and not overwrite:
        raise RoundError(f"{path} already exists; pass --overwrite to replace it")

    if "improved" not in judgement or judgement["improved"] is None:
        raise RoundError(
            f"{rid}: `improved` must be stated explicitly, true or false. It is the one thing a "
            "reader looks for, and a round that leaves it out reads as a success to anyone "
            "skimming.")
    improved = bool(judgement["improved"])
    if not (judgement.get("conclusion") or "").strip():
        raise RoundError(f"{rid}: `conclusion` is required -- the researcher's own words on what "
                         "the round found. A table of numbers is not a conclusion.")
    head = dict(judgement.get("headline") or {})
    if not improved and head.get("nats") in (0, 0.0):
        # A round that improved nothing has no headline. A zero with a perplexity percent beside
        # it reads as a measurement rather than as an absence, which is the opposite of what the
        # card is for.
        head = {}
    if improved and "nats" not in head:
        raise RoundError(
            f"{rid}: improved is true, so `headline.nats` is required. An improvement with no "
            "size is not a result, and the perplexity percent is computed from it.")
    if "nats" in head and head.get("nats") is not None:
        # The field's units: PERPLEXITY REDUCTION as a percent, ``(1 - exp(dnats)) * 100``.
        # Computed here rather than supplied, so it can never disagree with the nats figure
        # beside it. The sign convention is the one that cannot be misread: an improvement
        # (negative nats) gives a POSITIVE percent, because perplexity went down. A regression
        # gives a negative one.
        import math
        head["perplexity_pct"] = round((1.0 - math.exp(float(head["nats"]))) * 100.0, 4)
        head["perplexity_pct_means"] = "perplexity reduction; positive is better"
    pred = dict(judgement.get("predicate") or {})
    if improved and not (pred.get("text") or "").strip():
        raise RoundError(f"{rid}: improved is true, so the pre-registered `predicate.text` is "
                         "required verbatim, with its verdict.")

    fams = _scored_families(card)
    repo = repo or os.getcwd()
    commits = list(judgement.get("commits") or [])
    if not commits:
        now = {"sha": _git(["rev-parse", "HEAD"], repo),
               "subject": _git(["log", "-1", "--pretty=%s"], repo),
               "when": "close"}
        opened = card.commit.get("sha") or ""
        commits = [{"sha": opened, "subject": card.commit.get("subject", ""), "when": "open"}]
        if now["sha"] and now["sha"] != opened:
            commits.append(now)
    out = CloseOut(
        round=rid, improved=improved, closed=_now(),
        standard=(judgement.get("standard") or "").strip(),
        headline=head, predicate=pred,
        refutations=list(judgement.get("refutations") or []),
        conclusion=judgement["conclusion"].strip(),
        lessons=list(judgement.get("lessons") or []),
        novelty=_novelty(judgement.get("novelty")),
        families=fams, commits=commits,
        multi_commit=len({c.get("sha") for c in commits if c.get("sha")}) > 1,
        notes=(judgement.get("notes") or "").strip())
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(out.to_json())
    os.replace(tmp, path)
    return out, path


# ---------------------------------------------------------------------------------- reading

def load(round_id: str, root: str | None = None) -> dict:
    """``{"open": ..., "close": ...}`` for one round; a missing record is None."""
    d = round_dir(round_id, root)
    out: dict[str, Any] = {"round": _slug(round_id), "dir": d, "open": None, "close": None}
    for k in ("open", "close"):
        p = os.path.join(d, f"{k}.json")
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    out[k] = json.load(f)
            except (OSError, ValueError):
                out[k] = None
    return out


def _order_key(d: dict) -> tuple:
    """Sort rounds by the number in their id, not by when the record was written.

    The opened timestamp is the obvious key and the wrong one: records can be **backfilled**, and
    eight rounds of history written in the same minute would come out in an arbitrary order. So
    the id carries the ordering -- ``m1`` before ``r1-2`` before ``r3`` -- with milestones ahead
    of rounds, the timestamp only as a tiebreak, and an explicit ``sequence`` in the record
    overriding the heuristic when it gets a name wrong.
    """
    import re
    op = d.get("open") or {}
    seq = op.get("sequence")
    rid = d.get("round") or ""
    m = re.search(r"\d+", rid)
    n = int(seq) if isinstance(seq, (int, float)) else (int(m.group()) if m else 0)
    kind = 0 if rid[:1] == "m" else 1
    return (kind, n, rid, op.get("opened") or "")


def discover(root: str | None = None) -> list[dict]:
    """Every round that has at least an ``open.json``, newest round first."""
    r = root or rounds_root()
    if not os.path.isdir(r):
        return []
    out = []
    for name in sorted(os.listdir(r)):
        if os.path.isfile(os.path.join(r, name, "open.json")):
            out.append(load(name, r))
    out.sort(key=_order_key, reverse=True)
    return out


def campaign_to_round(root: str | None = None) -> dict[str, str]:
    """campaign name -> round id, so the dashboard can show which round a campaign belongs to
    and which campaigns no round claims."""
    out = {}
    for r in discover(root):
        for c in (r["open"] or {}).get("campaigns", []):
            out[c["name"]] = r["round"]
    return out
