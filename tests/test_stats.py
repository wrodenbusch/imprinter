import math

import pytest

from imprinter.stats.paired import ArmRun, Ragged, paired_compare, self_test, p_two_sided
from imprinter.stats.family import bh_qvalues, Floor, Family, Hypothesis, Contrast
from imprinter.stats.score import family_statement, PROXY_NOTE, FamilyReport
from imprinter.stats.score import Row, evaluate_predicate
from imprinter.stats.audit import write_regions, check_no_partial


def test_t_distribution_against_published_critical_values():
    self_test()


def runs(vals, step=100):
    return {s: ArmRun(s, v, v, 2, step, ((50, v + 0.1), (step, v))) for s, v in enumerate(vals)}


def test_paired_separated_and_sign_counted():
    A = runs([2.00, 2.01, 1.99, 2.02, 2.00])
    B = runs([2.02, 2.03, 2.01, 2.04, 2.02])
    r = paired_compare(A, B, a="a", b="b")
    assert r.n == 5 and r.won == 5 and r.verdict == "SEPARATED"
    assert abs(r.mean + 0.02) < 1e-9 and r.ci95[0] < r.mean < r.ci95[1]


def test_ragged_refused_unless_required_step():
    A = runs([2.0, 2.0, 2.0])
    B = runs([2.1, 2.1, 2.1], step=50)
    with pytest.raises(Ragged):
        paired_compare(A, B, a="a", b="b")
    with pytest.raises(ValueError):
        paired_compare(A, B, a="a", b="b", require_step=100)   # no seed of B reached 100


def test_bh_is_step_up_and_monotone():
    q = bh_qvalues({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert q["a"] == pytest.approx(0.04) and q["b"] == pytest.approx(0.0533, abs=1e-3)
    assert q["c"] == pytest.approx(0.0533, abs=1e-3) and q["d"] == 0.5


def test_floor_gives_minimum_detectable_effect():
    f = Floor("declared", sd_paired=0.008)
    assert f.mde(5) == pytest.approx(2.776 * 0.008 / math.sqrt(5), rel=1e-3)
    assert math.isinf(f.mde(1))


def test_predicate_language():
    A = runs([2.00, 2.01, 1.99, 2.02, 2.00]); B = runs([2.02, 2.03, 2.01, 2.04, 2.02])
    r = paired_compare(A, B, a="depth", b="seq")
    rows = [Row("depth vs seq", r, 0.01, 0.005, False, False)]
    assert evaluate_predicate("mean('depth vs seq') < 0 and won('depth vs seq') >= 4", rows)
    assert not evaluate_predicate("q('depth vs seq') > 0.05", rows)
    with pytest.raises(ValueError):
        evaluate_predicate("__import__('os')", rows)
    with pytest.raises(ValueError):
        evaluate_predicate("mean(x)", rows)


def test_regions_and_partial_quotes():
    t = "a <!-- imp:K -->old<!-- /imp:K --> b"
    assert write_regions(t, {"K": "new"}) == "a <!-- imp:K -->new<!-- /imp:K --> b"
    with pytest.raises(ValueError):
        write_regions(t, {"Z": "x"})
    assert check_no_partial("The run is still training and is 1.2% better.")
    assert not check_no_partial("The run is still training.")


def test_family_statement_names_what_is_excluded():
    from tests.test_spec import spec, seq, depth
    fam = Family("c", Hypothesis("h", "mean('d vs s') < 0"), {"s": spec(seq()), "d": spec(seq(), depth())},
                 (Contrast("d", "s", label="d vs s"),), (0, 1, 2), Floor("declared", 0.006))
    assert fam.validate() == []
    st = family_statement(fam, {"families": 4, "by_status": {"complete": 2, "refused": 1, "abandoned": 1}})
    assert "1 contrasts" in st and "4 proposed" in st and "1 refused" in st and "excludes" in st
    assert FamilyReport("x", [], None, "", "", {}, [], {}).proxy_note == PROXY_NOTE


def test_identical_reruns_are_not_certainty():
    """Zero spread used to read as t=inf, p=0.0 -- maximum confidence.

    A frozen-backbone campaign found what that costs. Its fixed arms had no trainable
    parameter, so every seed reran the same deterministic computation and produced a
    bit-identical difference; the scorer then reported q=0.0 for an effect of +0.0002, twenty
    times below that campaign's own resolution floor. Identical reruns bound no uncertainty, so
    no p-value, t or interval is defined, and the verdict must not claim separation.
    """
    import math
    from imprinter.stats.paired import ArmRun, paired_compare

    def arm(seed, v):
        return ArmRun(seed=seed, final=v, best=v, n_milestones=3, last_step=100,
                      curve=((100, v),), selected_step=100)

    A = {s: arm(s, 2.0000) for s in (0, 1, 2)}
    B = {s: arm(s, 2.0002) for s in (0, 1, 2)}
    r = paired_compare(A, B, a="treat", b="base")
    assert math.isnan(r.p) and math.isnan(r.t), "zero spread defines no p-value"
    assert all(math.isnan(x) for x in r.ci95), "a zero-width interval claims false precision"
    assert r.verdict == "not separable"
    assert abs(r.mean + 0.0002) < 1e-9, "the mean is still reported"
    assert any("zero spread" in f for f in r.flags)
    assert r.won == 3 and r.n == 3     # every seed 'wins', which is exactly the trap

    # a genuinely varying set is untouched
    A2 = {0: arm(0, 2.00), 1: arm(1, 2.02), 2: arm(2, 1.99)}
    B2 = {0: arm(0, 2.10), 1: arm(1, 2.11), 2: arm(2, 2.09)}
    r2 = paired_compare(A2, B2, a="treat", b="base")
    assert r2.p < 0.05 and r2.verdict == "SEPARATED" and not math.isnan(r2.ci95[0])
