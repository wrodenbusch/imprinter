"""Which sites a kind may enter, and with what caveat. Finding 1 as a table.

The three sites are not interchangeable and have no stable ordering:

  * ROTARY exposes only the DIFFERENCE of two tokens' values, but hard-codes that comparison
    at two parameters per plane. Right for a payload whose meaning lives in differences
    (sequence distance, depth difference, "same cell").
  * EMBED carries the ABSOLUTE value and lets attention learn any comparison. Strictly more
    expressive; slower to learn. Measured in topos: on Web-S depth, rotary led by 1.32% at
    the budget with the embedding still improving (paper, ctl:B); on two other corpora (e.g.
    source code) the two tie. A direct reversal -- embedding winning 5/5 on an absolute-valued coordinate,
    rotation winning 5/5 on a relational one -- was REPORTED BY A SIBLING PROJECT over a
    message and is UNVERIFIED HERE; it is not in either topos tree. NO RULE IN THIS TABLE
    DEPENDS ON IT: every verdict below follows from what rotation can express (differences
    only) and from topos's own measured arms (rope_ref_slot, rope_ref_anchor, ctl:B).
  * LOGIT_BIAS is a per-head scalar by bucketed difference (rel) or key value (abs): a
    T5/ALiBi-style channel, content-independent, and (rel) off the fast attention kernel.

So the harness does not choose a site. It refuses the combinations that cannot carry the
payload, warns on the ones that carry it only partly, and makes the site a first-class axis
of the search space so the agent can measure the rest.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from imprinter.spec import Coordinate, Finding, Kind, RotaryAllocation, Site


@dataclass(frozen=True)
class Rule:
    verdict: Literal["ok", "warn", "refuse"]
    code: str
    why: str


#: (kind, site) -> rule. Every pair is listed so a missing one is a bug, not a default.
TABLE: dict[tuple[Kind, Site], Rule] = {
    (Kind.METRIC, Site.ROTARY): Rule("ok", "DIFFERENCE_ONLY",
        "rotation exposes v_i - v_j only; the absolute value is not available to attention"),
    (Kind.METRIC, Site.EMBED): Rule("ok", "", ""),
    (Kind.METRIC, Site.LOGIT_BIAS): Rule("ok", "", ""),
    (Kind.METRIC, Site.QK_SUM): Rule("ok", "UNMEASURED_ROUTE",
        "QK_SUM is new in round four and nothing has measured it; a metric value gets one "
        "learned vector per row, so it generalises across values no better than EMBED does -- "
        "a sinusoidal or otherwise smooth coordinate is what makes this route relational"),

    (Kind.ORDINAL, Site.ROTARY): Rule("warn", "EQUAL_SPACING",
        "a ladder step treats every consecutive pair of ranks as the same distance; the learned "
        "step can rescale but not reorder"),
    (Kind.ORDINAL, Site.EMBED): Rule("ok", "", ""),
    (Kind.ORDINAL, Site.LOGIT_BIAS): Rule("ok", "", ""),
    (Kind.ORDINAL, Site.QK_SUM): Rule("ok", "UNMEASURED_ROUTE",
        "as METRIC: one learned vector per rank, and nothing measured yet"),

    (Kind.CATEGORICAL, Site.ROTARY): Rule("warn", "COINCIDENCE_ONLY",
        "rotation can express 'same code' as zero angle difference, but it also assigns a "
        "meaningless distance between codes and needs a value for every token (see ABSENT_CLASS); "
        "topos rope_ref_slot is the measured failure, rope_ref_anchor the measured success"),
    (Kind.CATEGORICAL, Site.EMBED): Rule("ok", "", ""),
    (Kind.CATEGORICAL, Site.LOGIT_BIAS): Rule("warn", "REL_IS_EQUALITY",
        "a 'rel' bias over categorical codes is only 'same / different'; 'abs' is one scalar per "
        "code per head"),
    (Kind.CATEGORICAL, Site.QK_SUM): Rule("ok", "UNMEASURED_ROUTE",
        "one learned vector per code, which is the natural fit (no false distance between "
        "codes, unlike ROTARY); but the route is new in round four and unmeasured"),

    (Kind.CYCLIC, Site.ROTARY): Rule("ok", "NATURAL",
        "a plane at 2*pi/period encodes the cycle exactly; the wrap is the point"),
    (Kind.CYCLIC, Site.EMBED): Rule("ok", "", ""),
    (Kind.CYCLIC, Site.LOGIT_BIAS): Rule("ok", "", ""),
    (Kind.CYCLIC, Site.QK_SUM): Rule("ok", "UNMEASURED_ROUTE",
        "a cyclic coordinate binned onto rows loses the wrap that ROTARY gets for free, unless "
        "the rows are seeded or constrained to a sinusoid; the route is new and unmeasured"),

    (Kind.METRIC, Site.POS_SHIFT): Rule("ok", "UNMEASURED_ROUTE",
        "a metric quantity is the natural fit: the shift is linear in its value, so equal differences in the coordinate become equal differences in effective position. New in round four and unmeasured; check the scale, because the coordinate's units are not positions"),
    (Kind.ORDINAL, Site.POS_SHIFT): Rule("ok", "UNMEASURED_ROUTE",
        "ranks shift by equal steps, which is the EQUAL_SPACING caveat again; new and unmeasured"),
    (Kind.CATEGORICAL, Site.POS_SHIFT): Rule("warn", "MEANINGLESS_SHIFT",
        "shifting a token's position by a category code asserts that code 7 sits five positions further along than code 2, which is not what a category means. Use EMBED, or map the category to a quantity first"),
    (Kind.CYCLIC, Site.POS_SHIFT): Rule("warn", "WRAP_LOST",
        "a cyclic value added to the position index does not wrap -- the backbone's angles wrap at their own periods, not at the coordinate's -- so the cycle is flattened into a sawtooth. ROTARY with a period spectrum keeps the wrap; this route does not"),

    (Kind.METRIC, Site.VALUE_SUM): Rule("ok", "UNMEASURED_ROUTE",
        "one learned vector per value, added to what a head retrieves; generalises across values no better than EMBED does, since each row is independent. New in round four and unmeasured"),
    (Kind.ORDINAL, Site.VALUE_SUM): Rule("ok", "UNMEASURED_ROUTE",
        "as METRIC: one vector per rank, with the EQUAL_SPACING caveat absent because nothing here treats the values as distances. New and unmeasured"),
    (Kind.CATEGORICAL, Site.VALUE_SUM): Rule("ok", "UNMEASURED_ROUTE",
        "the natural fit for this route: one vector per code, no false distance between codes, and what a head retrieves is exactly the kind of thing a category can colour. New and unmeasured"),
    (Kind.CYCLIC, Site.VALUE_SUM): Rule("warn", "WRAP_LOST",
        "a cyclic value binned onto independent rows loses the wrap that ROTARY gets for free: the row for the last bin is no nearer the first than any other. Seed or constrain the rows, or accept that the cycle is being treated as a set of unrelated states"),
    (Kind.METRIC, Site.QK_SCALE): Rule("ok", "UNMEASURED_ROUTE",
        "a metric value sets a per-token temperature monotonically, which is the reading this route suits best: more of the quantity means attend more sharply, or less. New and unmeasured"),
    (Kind.ORDINAL, Site.QK_SCALE): Rule("ok", "UNMEASURED_ROUTE",
        "as METRIC, with ranks spaced evenly in the factor. New and unmeasured"),
    (Kind.CATEGORICAL, Site.QK_SCALE): Rule("warn", "SCALE_PER_CODE",
        "a per-code factor says 'tokens of this kind attend more sharply than tokens of that kind', which is meaningful but is a claim about SALIENCE rather than about the category's identity; if the identity is what matters, EMBED or VALUE_SUM carries it and this route cannot"),
    (Kind.CYCLIC, Site.QK_SCALE): Rule("warn", "WRAP_LOST",
        "the factor does not wrap, so a cyclic coordinate becomes a sawtooth in attention sharpness with a discontinuity at the period boundary. ROTARY keeps the wrap; this route does not"),
    (Kind.METRIC, Site.RESIDUAL_GATE): Rule("ok", "UNMEASURED_ROUTE",
        "a metric value scales how much a block writes for this token, monotonically. The route is blind to which head did the work, so it can turn a whole block's update up or down and nothing finer. New in round four and unmeasured"),
    (Kind.ORDINAL, Site.RESIDUAL_GATE): Rule("ok", "UNMEASURED_ROUTE",
        "as METRIC, ranks spaced evenly in the factor. New and unmeasured"),
    (Kind.CATEGORICAL, Site.RESIDUAL_GATE): Rule("warn", "SCALE_PER_CODE",
        "a per-code factor says some kinds of token contribute more than others, which is a claim about how much they MATTER and not about what they are. A category's identity needs EMBED or VALUE_SUM; this route can only make it louder or quieter"),
    (Kind.CYCLIC, Site.RESIDUAL_GATE): Rule("warn", "WRAP_LOST",
        "no wrap in the factor, so the cycle becomes a sawtooth in contribution strength. ROTARY is the route that keeps a period"),

    # NONE: the coordinate enters nothing; Spec._check_none_site requires a reference to it.
    (Kind.METRIC, Site.NONE): Rule("ok", "", ""),
    (Kind.ORDINAL, Site.NONE): Rule("ok", "", ""),
    (Kind.CATEGORICAL, Site.NONE): Rule("ok", "", ""),
    (Kind.CYCLIC, Site.NONE): Rule("ok", "", ""),
}


def rule_for(kind: Kind, site: Site) -> Rule:
    return TABLE[(kind, site)]


def check_kind_site(c: Coordinate) -> list[Finding]:
    r = rule_for(c.kind, c.site)
    out: list[Finding] = []
    if r.verdict == "refuse":
        out.append(Finding("error", r.code, f"{c.name}: {c.kind.value} at {c.site.value}: {r.why}",
                           c.name))
    elif r.verdict == "warn":
        out.append(Finding("warn", r.code, f"{c.name}: {c.kind.value} at {c.site.value}: {r.why}",
                           c.name))
    if c.kind is Kind.CYCLIC and isinstance(c.allocation, RotaryAllocation) \
            and c.allocation.spectrum not in ("period", "harmonic"):
        out.append(Finding("warn", "CYCLIC_LADDER",
                           f"{c.name}: a CYCLIC coordinate on a ladder spectrum wraps at the "
                           "ladder's period, not the coordinate's; use spectrum='period'", c.name))
    return out
