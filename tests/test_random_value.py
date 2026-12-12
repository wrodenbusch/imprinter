"""``random_value``: the capacity-only control. A table of the right width with nothing in it.

The property that makes it usable at all is prefix stability — the causality audit compares an
extractor's output on a record's prefix with its output on the whole record, and a control that
failed that check would be refused as lookahead. Everything else here is about the two things the
existing controls cannot express: a matched table width, and a key uncorrelated with the record.
"""
from __future__ import annotations

import numpy as np
import pytest

from imprinter.extract import get
from imprinter.spec import ABSENT, Kind, Lookahead, Provenance
from imprinter.structure import RecordView


def fields_rec(r: int = 0, n: int = 24) -> RecordView:
    """A record in the fields layout: no node table. DNA and the chorales look like this."""
    return RecordView(r=r, tok_node=None, node_path=None, n=n, fields={})


def tree_rec(r: int = 0) -> RecordView:
    """Six tokens over three nodes, with two tokens outside the tree."""
    return RecordView(r=r,
                      tok_node=np.array([0, 0, 1, -1, 2, -1]),
                      node_path=np.array([[0, -1], [0, 0], [0, 1]]))


def call(rec: RecordView, **kw):
    return np.asarray(get("random_value").fn(rec, **kw))


def test_registered_as_a_control_with_no_lookahead():
    reg = get("random_value")
    assert reg.provenance is Provenance.CONTROL
    assert reg.lookahead is Lookahead.NONE
    assert reg.kind is Kind.CATEGORICAL


def test_values_stay_inside_the_table():
    for rows in (1, 2, 3, 16):
        v = call(fields_rec(n=200), rows=rows)
        assert v.min() >= 0 and v.max() < rows


def test_uses_the_whole_table_so_the_capacity_is_matched():
    """A 16-row table whose key only ever took three values would not match a 16-row coordinate.
    With 200 tokens every row should appear."""
    v = call(fields_rec(n=200), rows=16)
    assert len(np.unique(v)) == 16


def test_prefix_stable_the_property_the_causality_audit_checks():
    rec = fields_rec(n=50)
    full = call(rec, rows=5)
    for k in (1, 7, 49):
        assert np.array_equal(call(rec.prefix(k), rows=5), full[:k])


def test_prefix_stable_per_node_too():
    rec = tree_rec()
    full = call(rec, rows=4, per="node")
    cut = call(rec.prefix(3), rows=4, per="node")
    assert np.array_equal(cut, full[:3])


def test_deterministic_in_seed_and_record_and_nothing_else():
    assert np.array_equal(call(fields_rec(r=7), rows=5), call(fields_rec(r=7), rows=5))
    assert not np.array_equal(call(fields_rec(r=7), rows=5), call(fields_rec(r=8), rows=5))
    assert not np.array_equal(call(fields_rec(r=7), rows=5, seed=1),
                              call(fields_rec(r=7), rows=5))


def test_per_node_keeps_tokens_of_one_node_in_agreement():
    """This is the difference from per="token", and the whole reason the option exists: a real
    node-derived coordinate has it, so a control that destroys it differs in two ways at once."""
    v = call(tree_rec(), rows=4, per="node")
    assert v[0] == v[1]                      # both tokens of node 0
    assert v[3] == ABSENT and v[5] == ABSENT  # outside the tree


def test_per_token_marks_absence_the_same_way_constant_does():
    v = call(tree_rec(), rows=4, per="token")
    assert v[3] == ABSENT and v[5] == ABSENT
    assert all(0 <= v[i] < 4 for i in (0, 1, 2, 4))


def test_per_node_falls_back_where_there_is_no_node_table():
    """The fields layout has nothing to be constant over, so asking for per="node" there must
    still produce a usable control rather than an empty array or a crash."""
    v = call(fields_rec(n=12), rows=3, per="node")
    assert v.shape == (12,) and v.min() >= 0 and v.max() < 3


def test_refuses_a_table_with_no_rows_and_an_unknown_per():
    with pytest.raises(ValueError):
        call(fields_rec(), rows=0)
    with pytest.raises(ValueError):
        call(fields_rec(), rows=3, per="record")


def test_both_capacity_controls_can_actually_be_in_a_family():
    """The guard that made `constant` unusable for this project's whole history.

    `Family.validate` (stats/family.py:177-185) refuses any CONTROL coordinate whose
    `extract.params["of"]` does not name a coordinate another arm of the family carries. Neither
    `constant` nor `random_value` had an `of` parameter, so `params.get("of")` was None, the
    guard's `twin and ...` was falsy, and the refusal fired unconditionally -- `constant` is
    documented in COMMON.md as the floor of the control ladder and could never be used. Nothing
    caught it because no spec in the project had ever used either one.

    Extractors are called `fn(rec, **params)`, so the parameter has to be in BOTH the registered
    params dict and the function signature or it is a TypeError at extraction time. Assert both.
    """
    import inspect

    for name in ("constant", "random_value"):
        reg = get(name)
        assert "of" in reg.params, f"{name} must declare an 'of' param or no family can hold it"
        sig = inspect.signature(reg.fn).parameters
        assert "of" in sig, f"{name}'s function must accept 'of' or fn(rec, **params) raises"
        # And it must not change the values: `of` is bookkeeping for the family check only.
        rec = fields_rec(n=20)
        bare = np.asarray(reg.fn(rec))
        tagged = np.asarray(reg.fn(rec, of="beat_emb"))
        assert np.array_equal(bare, tagged), f"{name}: 'of' must not affect the values"
