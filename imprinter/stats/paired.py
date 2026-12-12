"""Paired per-seed comparison of two arms. The unit of observation is the per-seed difference.

``t_pdf``, ``t_sf``, ``p_two_sided`` and ``self_test`` are COPIED VERBATIM from
topos-release/paired.py:33-71, including the reason: an earlier hand-rolled approximation
returned p > 1 and negative p and its numbers reached a status update before anyone noticed.
``self_test`` checks the integration against published critical values; run it in CI.

``read_arm`` is copied from paired.py:74-104 with one change: it takes a run directory per
seed rather than globbing ``<root>/<arm>_s[0-9]*``, because here runs are keyed by arm_id and
seed (``runs/<arm_id>/s<seed>/train.jsonl``), not by a name prefix that ``depth`` could share
with ``depth_ext`` (paired.py:85).

``paired_compare`` is the body of paired.py's ``main`` (131-197) as a function: the ragged
refusal (152-167) is kept as an exception, not a flag, because a comparison of runs at
different steps "printed a mean of +1.03 with a spread of 3.24 where the effects being
measured are ~0.005. The numbers looked like a result, not like a bug."
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
from dataclasses import dataclass, field


def t_pdf(x: float, df: float) -> float:
    return (math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
            * (1 + x * x / df) ** (-(df + 1) / 2))


def t_sf(t: float, df: float, n: int = 20001) -> float:
    """P(T > t) by Simpson's rule out to a far tail, plus an analytic remainder bound."""
    t = float(t)
    if t < 0:
        return 1.0 - t_sf(-t, df, n)
    hi = max(t + 60.0, t * 20.0, 200.0)
    n = n if n % 2 == 1 else n + 1
    h = (hi - t) / (n - 1)
    s = 0.0
    for i in range(n):
        x = t + i * h
        w = 1 if i in (0, n - 1) else (4 if i % 2 else 2)
        s += w * t_pdf(x, df)
    area = s * h / 3
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2)) * df ** ((df + 1) / 2)
    area += c * hi ** (-df) / df                      # tail bound beyond hi
    return min(max(area, 0.0), 1.0)


def p_two_sided(t: float, df: float) -> float:
    return min(1.0, 2 * t_sf(abs(t), df))


def t_critical(df: int, alpha: float = 0.05) -> float:
    """Two-sided critical value by bisection on ``p_two_sided`` (audit_paper_numbers.py:66-82)."""
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_two_sided(mid, df) > alpha else (lo, mid)
    return hi


def self_test() -> None:
    """Published two-sided 5% critical values: p must come back 0.0500."""
    for df, tc in ((1, 12.706), (2, 4.303), (4, 2.776), (9, 2.262), (30, 2.042), (100, 1.984)):
        p = p_two_sided(tc, df)
        assert abs(p - 0.05) < 5e-4, f"df={df} t={tc} -> p={p:.5f}, expected 0.0500"


class Ragged(Exception):
    """The runs are at different steps; their final milestones are not comparable."""


@dataclass(frozen=True)
class ArmRun:
    seed: int
    final: float
    best: float
    n_milestones: int
    last_step: int
    #: (step, value) milestones, for curve scoring.
    curve: tuple[tuple[int, float], ...] = ()
    #: The milestone validation chose (read_arm_selected); None for final/best reads.
    selected_step: int | None = None


def read_curve(log: str, metric: str = "val_nats_tok", at_step: int = 0, *,
               with_records: bool = False):
    """(step, value) milestones of one train.jsonl: finite values only, a resume's re-logged
    step replaces the earlier line, a torn line is skipped. The one reader behind read_arm and
    the export's curves."""
    vals: list = []
    for line in open(log):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(r, dict):
            continue
        v = r.get(metric)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            step = r.get("step", 0)
            if not at_step or step <= at_step:
                item = (step, v, r) if with_records else (step, v)
                if vals and vals[-1][0] == step:
                    vals[-1] = item
                else:
                    vals.append(item)
    return vals


def read_arm(run_dirs: dict[int, str], metric: str = "val_nats_tok", at_step: int = 0) -> dict[int, ArmRun]:
    """seed -> ArmRun from each ``<dir>/train.jsonl``. ``at_step`` truncates to milestones at
    or below it. A torn last line on a live run is skipped (paired.py:92-95)."""
    out: dict[int, ArmRun] = {}
    for seed, d in run_dirs.items():
        log = os.path.join(d, "train.jsonl")
        if not os.path.exists(log):
            continue
        vals = read_curve(log, metric, at_step)
        if vals:
            out[seed] = ArmRun(seed, vals[-1][1], min(v for _, v in vals), len(vals), vals[-1][0],
                               tuple(vals))
    return out


class MissingMetric(Exception):
    """A run logs the selecting metric but never the one to report (e.g. no test split was
    evaluated). Raised rather than substituting validation for test (morphe paired_select.py:
    'that fallback would reintroduce exactly the leak this module exists to remove')."""


def read_arm_selected(run_dirs: dict[int, str], metric: str = "test_nats_tok",
                      select: str = "val_nats_tok") -> dict[int, ArmRun]:
    """seed -> ArmRun whose ``final`` and ``best`` are ``metric`` at the milestone where
    ``select`` is lowest, earliest on a tie. When ``metric != select`` (test, in confirm and
    calibration) ``metric`` is never consulted in choosing. When ``metric == select`` (search)
    the value is the minimum over milestones by construction: optimistic, fit for ranking
    arms, not an unbiased estimate of the arm's loss.

    Only milestones after step 0 carrying BOTH values are candidates: step 0 is the untrained
    model, and a missing ``metric`` value is never replaced by ``select`` (morphe
    paired_select.read_run). A run that logs ``select`` after step 0 but never ``metric``
    after step 0 raises MissingMetric; a run with only its step-0 milestone so far is absent. ``last_step`` is the last milestone carrying ``select``, so the ragged and
    partial checks see how far the run got. ``curve`` is ``metric`` at the candidates."""
    out: dict[int, ArmRun] = {}
    for seed, d in run_dirs.items():
        log = os.path.join(d, "train.jsonl")
        if not os.path.exists(log):
            continue
        both: dict[int, tuple[float, float]] = {}
        last = None
        trained = saw_metric = False                # both after step 0 only
        for line in open(log):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                            # a torn last line on a live run
            sv = r.get(select)
            if sv is None or not math.isfinite(sv):
                continue
            step = r.get("step", 0)
            last = step
            trained = trained or step != 0
            mv = r.get(metric)
            if mv is not None and math.isfinite(mv) and step != 0:
                saw_metric = True
                both[step] = (sv, mv)               # a resume's re-logged step overwrites
        if trained and not saw_metric:
            raise MissingMetric(f"{log}: logs {select!r} but never {metric!r}; refusing to "
                                f"substitute {select!r} for it (was the split evaluated?)")
        if both:
            step = min(both, key=lambda s: (both[s][0], s))
            v = both[step][1]
            out[seed] = ArmRun(seed, v, v, len(both), last,
                               tuple((s, both[s][1]) for s in sorted(both)), selected_step=step)
    return out


@dataclass(frozen=True)
class PairedResult:
    a: str
    b: str
    metric: str
    at: str
    seeds: tuple[int, ...]
    diffs: tuple[float, ...]
    mean: float
    sd: float
    se: float
    t: float
    p: float
    won: int
    n: int
    ci95: tuple[float, float]
    verdict: str
    base_mean: float
    #: Last-third slope of each arm's mean curve, in metric units per 1,000 steps. A gap that is
    #: still moving at the budget is reported as such (paper ctl:B: 'the 2.9x ratio is an upper
    #: bound on the converged gap rather than an estimate of it').
    slope_a: float | None = None
    slope_b: float | None = None
    flags: tuple[str, ...] = field(default_factory=tuple)
    #: at='best_val' only (selected_late): some seed's validation-chosen step is in the last
    #: third of its milestones or is its final one. Replaces the slope test there, which
    #: would measure the overfitting tail long after every selected step.
    selected_late: bool | None = None

    @property
    def still_moving(self) -> bool:
        if self.selected_late is not None:
            return self.selected_late
        if self.slope_a is None or self.slope_b is None:
            return False
        return abs(self.slope_a - self.slope_b) * 1.0 > abs(self.se)   # crude; see DESIGN.md


def paired_compare(A: dict[int, ArmRun], B: dict[int, ArmRun], *, a: str, b: str,
                   metric: str = "val_nats_tok", at: str = "final", require_step: int = 0,
                   allow_ragged: bool = False) -> PairedResult:
    """The paired test, refusing ragged comparisons.

    Seeds present in only one arm are excluded and reported in ``flags``. Seeds that have not
    reached ``require_step`` are excluded, so a partial read reports the finished n rather
    than mixing finished and partial runs (paired.py:117-120).
    """
    flags: list[str] = []
    if require_step:
        drop = {s for s, r in list(A.items()) + list(B.items()) if r.last_step < require_step}
        if drop:
            flags.append(f"excluded seeds not yet at step {require_step}: {sorted(drop)}")
        A = {s: r for s, r in A.items() if s not in drop}
        B = {s: r for s, r in B.items() if s not in drop}
    shared = sorted(set(A) & set(B))
    if not shared:
        raise ValueError(f"no shared seeds: {a} has {sorted(A)}, {b} has {sorted(B)}")
    only = set(A) ^ set(B)
    if only:
        flags.append(f"seeds present in only one arm are excluded: {sorted(only)}")
    last = {A[s].last_step for s in shared} | {B[s].last_step for s in shared}
    if len(last) > 1 and not allow_ragged:
        raise Ragged(f"{a} vs {b}: runs are at steps {sorted(last)}; pass require_step or at_step")
    idx = 0 if at == "final" else 1
    diffs = [(A[s].final if idx == 0 else A[s].best) - (B[s].final if idx == 0 else B[s].best)
             for s in shared]
    n = len(diffs)
    mean = st.mean(diffs)
    won = sum(1 for d in diffs if d < 0)
    if n < 2:
        return PairedResult(a, b, metric, at, tuple(shared), tuple(diffs), mean, 0.0, float("nan"),
                            float("nan"), float("nan"), won, n, (float("nan"), float("nan")),
                            "n=1: no spread, no t", st.mean(B[s].final for s in shared),
                            flags=tuple(flags + ["n=1"]))
    sd = st.stdev(diffs)
    se = sd / math.sqrt(n)
    if se:
        t = mean / se
        p = p_two_sided(t, n - 1)
        tc = t_critical(n - 1)
        ci = (mean - tc * se, mean + tc * se)
    else:
        # **Zero spread is not certainty.** This read `t = inf, p = 0.0` -- maximum confidence --
        # and a frozen-backbone campaign found what that costs: its fixed arms had no trainable
        # parameter, so every seed reran the same deterministic computation and produced a
        # bit-identical difference. The scorer then reported q = 0.0 for an effect of +0.0002,
        # twenty times below that campaign's own resolution floor. Identical reruns are not
        # independent samples of anything; they bound no uncertainty at all, so no p-value, no
        # t and no interval are defined. nan is the honest answer and the machinery already
        # handles it: score.py excludes a nan p from the Benjamini-Hochberg correction, and
        # `p < 0.05` is False for nan, so the verdict falls to "not separable" on its own.
        # The mean is still reported, and `below_resolution` still judges it against the floor,
        # which is the right comparison when the data cannot supply a spread.
        t = p = float("nan")
        ci = (float("nan"), float("nan"))
        flags.append(
            "zero spread: every seed produced an identical difference, so these are "
            "deterministic reruns rather than independent samples -- no p-value, t or interval "
            "is defined. Read the mean against the resolution floor. If the arms were meant to "
            "differ by seed, something is not actually varying with the seed.")
    verdict = ("SEPARATED" if p < 0.05 and won in (0, n) else
               "separated on the mean but MIXED SIGN" if p < 0.05 else
               "not separable")
    return PairedResult(a, b, metric, at, tuple(shared), tuple(diffs), mean, sd, se, t, p, won, n,
                        ci, verdict,
                        st.mean(B[s].final for s in shared),
                        slope_a=_last_third_slope(A, shared), slope_b=_last_third_slope(B, shared),
                        flags=tuple(flags),
                        selected_late=selected_late(A, B, shared) if at == "best_val" else None)


def selected_late(A: dict[int, ArmRun], B: dict[int, ArmRun], seeds) -> bool:
    """True iff, in either arm, some seed's selected step falls in the last third of that
    run's milestones (``curve[len*2//3:]``, the tail ``_last_third_slope`` uses) or is its
    final milestone: the run was still improving on validation at the budget."""
    for R in (A, B):
        for s in seeds:
            r = R[s]
            if r.selected_step is None:
                continue
            steps = [st_ for st_, _ in r.curve]
            if r.selected_step == r.last_step or r.selected_step in steps[len(steps) * 2 // 3:]:
                return True
    return False


def _last_third_slope(R: dict[int, ArmRun], seeds: list[int]) -> float | None:
    """Least-squares slope of the seed-mean curve over its last third, per 1,000 steps."""
    curves = [R[s].curve for s in seeds if R[s].curve]
    if not curves:
        return None
    steps = sorted(set(step for c in curves for step, _ in c))
    if len(steps) < 3:
        return None
    tail = steps[len(steps) * 2 // 3:]
    pts = []
    for step in tail:
        vals = [dict(c).get(step) for c in curves]
        vals = [v for v in vals if v is not None]
        if vals:
            pts.append((step / 1000.0, st.mean(vals)))
    if len(pts) < 2:
        return None
    mx = st.mean(x for x, _ in pts)
    my = st.mean(y for _, y in pts)
    num = sum((x - mx) * (y - my) for x, y in pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return num / den if den else None


from imprinter.api import statistic  # noqa: E402  (stdlib-only; after the engine it wraps)


@statistic(api=1, version=1)
def paired_t(A: dict[int, ArmRun], B: dict[int, ArmRun], *, contrast, floor,
             require_step: int = 0) -> PairedResult:
    """The default statistic: the paired t-test over per-seed differences (paired_compare)."""
    return paired_compare(A, B, a=contrast.a, b=contrast.b, metric=contrast.metric,
                          at=contrast.at, require_step=require_step)
