"""Score a family: every contrast paired, q-values over the family, resolution floor applied,
verdict against the pre-registered predicate. Signatures with the parts that are pure logic
implemented."""
from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass, field, asdict
from typing import Any

from imprinter.stats.family import Family, bh_qvalues
from imprinter.stats.paired import PairedResult, read_arm, read_arm_selected, selected_late


@dataclass
class Row:
    contrast: str
    result: PairedResult
    q: float
    mde: float
    below_resolution: bool
    still_moving: bool
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["result"] = asdict(self.result)
        return d


#: Printed on every report. The metric a family separates is a proxy: topos's own 2%
#: perplexity result has unknown downstream value, and the closest prior work on supplying
#: out-of-band information reports validation perplexity not tracking downstream performance.
#: The harness can say whether an effect is separable; it cannot say whether it matters.
PROXY_NOTE = ("The metric is a proxy. A separable effect on validation nats/token is not evidence "
              "of downstream value; the harness measures separability, not importance.")


@dataclass
class FamilyReport:
    family_id: str
    rows: list[Row]
    verdict: bool | None
    predicate: str
    hypothesis: str
    arm_costs: dict[str, dict]
    flags: list[str]
    ledger_position: dict[str, Any]
    #: What the correction family is and what it excludes, in words (see family_statement).
    family_statement: str = ""
    proxy_note: str = PROXY_NOTE
    #: Acknowledged refusals per arm (code, message), so an override is never silent.
    overrides: dict[str, list[str]] = field(default_factory=dict)
    partial: bool = False

    def to_dict(self) -> dict:
        return {"family_id": self.family_id, "rows": [r.to_dict() for r in self.rows],
                "verdict": self.verdict, "predicate": self.predicate,
                "hypothesis": self.hypothesis, "arm_costs": self.arm_costs, "flags": self.flags,
                "ledger_position": self.ledger_position,
                "family_statement": self.family_statement, "proxy_note": self.proxy_note,
                "overrides": self.overrides, "partial": self.partial}


def family_statement(family: Family, ledger_summary: dict[str, Any]) -> str:
    """What the correction family is AND what it excludes -- carried forward from the paper
    verbatim in shape (depth-perception.md:201-206: 'The family is every test the paper
    reports. Arms that produced no reported comparison ... are not in it, so the correction
    controls the false discovery rate across what is reported rather than across everything
    run')."""
    by = ledger_summary.get("by_status", {})
    return (f"The correction family is the {len(family.contrasts)} contrasts declared in family "
            f"{family.family_id()} over {len(family.seeds)} seeds, corrected by Benjamini-Hochberg "
            f"within the family. It excludes: every other family of campaign "
            f"{family.campaign!r} ({ledger_summary.get('families', 0)} proposed: "
            f"{by.get('complete', 0)} complete, {by.get('refused', 0)} refused, "
            f"{by.get('abandoned', 0)} abandoned, {by.get('running', 0)} running), learning-rate "
            f"smokes, partial reads, and any contrast not declared before the runs started. The "
            f"correction controls the false discovery rate across what this family reports, not "
            f"across everything run.")


def evaluate_predicate(predicate: str, rows: list[Row]) -> bool:
    """Evaluate the hypothesis predicate against the rows.

    The language is deliberately tiny: ``mean(label)``, ``won(label)``, ``n(label)``,
    ``p(label)``, ``q(label)``, numbers, comparisons, ``and`` / ``or`` / ``not``. No names,
    no attribute access, no calls other than the five. Parsed with ``ast`` and walked, never
    ``eval``.
    """
    import ast
    by = {r.contrast: r for r in rows}
    fns = {
        "mean": lambda l: by[l].result.mean,
        "won": lambda l: by[l].result.won,
        "n": lambda l: by[l].result.n,
        "p": lambda l: by[l].result.p,
        "q": lambda l: by[l].q,
    }
    ops = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
           ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.BoolOp):
            vals = [ev(v) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not ev(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.Compare):
            left = ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = ev(comp)
                if not ops[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in fns:
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
                raise ValueError("predicate calls take one string literal")
            return fns[node.func.id](node.args[0].value)
        raise ValueError(f"predicate: unsupported syntax {ast.dump(node)[:60]}")

    return bool(ev(ast.parse(predicate, mode="eval")))


class ScoreRefused(Exception):
    """The scorer refuses to run. ``code`` is STATISTIC_NOT_ALLOWED, SCORER_CONTAMINATED or
    FAMILY_MIXED_ENV."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def contaminated_modules() -> list[str]:
    """Agent-local component modules (resolve.py loads them as ``imprinter_local_*``) present in
    this process. A cheap tripwire for the accident of scoring in the process that built agent
    code. It is NOT a security boundary: component code running in this process can replace
    this function, the statistic, or anything else. The boundary is that the agent runs propose,
    run and results as separate CLI processes, and that a log or ledger edit is detected
    (LOG_TAMPERED, LEDGER_TAMPERED)."""
    import sys
    return sorted(m for m in sys.modules if m.startswith("imprinter_local_"))


DEFAULT_ALLOWED = ("imprinter.stats.paired:paired_t",)


def run_env(run_dir: str) -> tuple:
    """(device, precision) from a run's train.jsonl header; (None, None) for a run that has no
    log yet or predates the fields (milestone 1)."""
    import json
    p = os.path.join(run_dir, "train.jsonl")
    if not os.path.exists(p):
        return None, None
    with open(p) as f:
        try:
            head = json.loads(f.readline() or "{}").get("header") or {}
        except json.JSONDecodeError:
            head = {}
    return head.get("device"), head.get("precision")


def mixed_env(run_dirs: dict[str, dict[int, str]]) -> dict[tuple, list[str]]:
    """The family's runs grouped by (device, precision); more than one group is a mixed family."""
    groups: dict[tuple, list[str]] = {}
    for arm, seeds in run_dirs.items():
        for s, d in seeds.items():
            p = os.path.join(d, "train.jsonl") if d else None
            if p is None or not os.path.exists(p):
                continue
            groups.setdefault(run_env(d), []).append(f"{arm}/s{s}")
    return groups


class PartialRead(Exception):
    """A family read before every seed of every contrasted arm reached max_iters."""


class NothingFinished(PartialRead):
    """A partial read where no seed of both arms of a contrast has reached max_iters yet."""


def score(family: Family, run_dirs: dict[str, dict[int, str]], *, partial: bool = False,
          ledger_position: dict[str, Any] | None = None,
          overrides: dict[str, list[str]] | None = None,
          arm_costs: dict[str, dict] | None = None,
          allowed_statistics: tuple[str, ...] | list[str] = DEFAULT_ALLOWED) -> FamilyReport:
    """``run_dirs``: arm name -> seed -> run directory. Raises PartialRead when any seed of any
    contrasted arm has not reached the schedule's ``max_iters`` unless ``partial``, which
    marks the report non-reportable (verdict None, flag PARTIAL)."""
    from imprinter.resolve import DEFAULT_STATISTIC
    bad = contaminated_modules()
    if bad:
        raise ScoreRefused("SCORER_CONTAMINATED", f"agent-local modules are loaded in this "
                           f"process ({bad}); score in a clean process")
    for c in family.contrasts:
        ref = c.stat or DEFAULT_STATISTIC
        if ref not in allowed_statistics:
            raise ScoreRefused("STATISTIC_NOT_ALLOWED", f"{c.key()}: statistic {ref} is not allowed "
                               f"(allowed: {list(allowed_statistics)})")
    groups = mixed_env(run_dirs)
    if len(groups) > 1:
        # A contrast is meant to differ in the imprint only; bf16 against fp32 (or a GPU run
        # against a CPU one) is a second difference the statistic cannot separate.
        raise ScoreRefused("FAMILY_MIXED_ENV", "the family's runs trained in different "
                           "(device, precision): " + "; ".join(
                               f"{k}: {v}" for k, v in sorted(groups.items(), key=str)))
    final = next(iter(family.arms.values())).schedule.max_iters
    results: dict[str, PairedResult] = {}
    for c in family.contrasts:
        if c.mask:
            raise NotImplementedError("token masks on contrasts are out of scope for milestone 1")
        if c.at == "best_val":
            def reader(dirs):
                return read_arm_selected(dirs, c.metric)
        else:
            def reader(dirs):
                return read_arm(dirs, c.metric)
        A = {s: r for s, r in reader(run_dirs[c.a]).items() if s in family.seeds}
        B = {s: r for s, r in reader(run_dirs[c.b]).items() if s in family.seeds}
        if not partial:
            late = [(arm, s) for arm, R in ((c.a, A), (c.b, B)) for s in family.seeds
                    if s not in R or R[s].last_step < final]
            if late:
                raise PartialRead(f"{c.key()}: not at step {final}: {late}")
        if not any(s in A and s in B and A[s].last_step >= final and B[s].last_step >= final
                   for s in family.seeds):
            raise NothingFinished(f"{c.key()}: no seed of both arms has reached step {final} yet")
        from imprinter import resolve
        stat = resolve.statistic_of(c)
        out = stat.obj(A, B, contrast=c, floor=family.floor, require_step=final,
                       **dict(c.stat_args))
        results[c.key()] = _as_paired(out, c)
        if c.at == "best_val":
            steps = {arm: {s: R[s].selected_step for s in sorted(R)} for arm, R in ((c.a, A), (c.b, B))}
            res = results[c.key()]
            late = res.selected_late
            if late is None:                        # an outside statistic: judge every seed read
                late = selected_late(A, B, sorted(set(A) & set(B)))
            results[c.key()] = dataclasses.replace(
                res, flags=tuple(res.flags) + (f"selected steps (best val): {steps}",),
                selected_late=late)
    rows = apply_family_stats(family, results)
    flags: list[str] = []
    if any(not s.schedule.lr_smoked for s in family.arms.values()):
        flags.append("ASSUMED_LR")
    if partial:
        flags.append("PARTIAL")
    try:
        verdict: bool | None = evaluate_predicate(family.hypothesis.predicate, rows)
    except (KeyError, ValueError) as e:
        verdict = None
        flags.append(f"PREDICATE_ERROR: {e}")
    pos = ledger_position or {"families": 0, "by_status": {}}
    return FamilyReport(family.family_id(), rows, None if partial else verdict,
                        family.hypothesis.predicate, family.hypothesis.text, arm_costs or {},
                        flags, pos, family_statement(family, pos), overrides=overrides or {},
                        partial=partial)


def _as_paired(out: Any, c: Any) -> PairedResult:
    """A statistic's return: a PairedResult, or a dict with at least mean, p and n."""
    if isinstance(out, PairedResult):
        return out
    from imprinter.api import ComponentError
    if not isinstance(out, dict) or not {"mean", "p", "n"} <= set(out):
        raise ComponentError("COMPONENT_ARGS", f"{c.key()}: a statistic must return a "
                             "PairedResult or a dict with mean, p and n")
    nan = float("nan")
    return PairedResult(c.a, c.b, c.metric, c.at, tuple(out.get("seeds", ())),
                        tuple(out.get("diffs", ())), float(out["mean"]), float(out.get("sd", nan)),
                        float(out.get("se", nan)), float(out.get("t", nan)), float(out["p"]),
                        int(out.get("won", 0)), int(out["n"]), (nan, nan),
                        str(out.get("verdict", "from an outside statistic")),
                        float(out.get("base_mean", nan)))


def apply_family_stats(family: Family, results: dict[str, PairedResult]) -> list[Row]:
    """Pure part of ``score``: q-values, MDE, flags."""
    q = bh_qvalues({k: r.p for k, r in results.items() if not math.isnan(r.p)})
    rows = []
    for k, r in results.items():
        mde = family.floor.mde(r.n)
        rows.append(Row(k, r, q.get(k, float("nan")), mde, abs(r.mean) < mde, r.still_moving,
                        list(r.flags)))
    return rows
