# tests/test_api.py
"""imprinter.api: the decorators attach metadata, refuse bad declarations, import no numpy."""
import subprocess
import sys

import pytest

from imprinter import api
from imprinter.spec import Kind, Lookahead


def test_decorators_attach_meta():
    @api.coordinate(api=1, version=3, kind=Kind.METRIC, dtype="float")
    def f(rec):
        return rec
    m = api.meta(f)
    assert m["role"] == "coordinate" and m["version"] == 3 and m["dtype"] == "float"
    assert m["lookahead"] is Lookahead.NONE and f(7) == 7

    @api.injection(api=1, version=1, hook="embed", kinds=[Kind.METRIC])
    class E:
        pass
    assert api.meta(E)["hook"] == "embed" and api.meta(E)["kinds"] == frozenset({Kind.METRIC})

    @api.statistic(api=1, version=2)
    def s(A, B, *, contrast, floor, require_step=0):
        return {}
    assert api.meta(s) == {"api": 1, "role": "statistic", "version": 2}

    @api.format(api=1, version=1, render="residues", layout="fields")
    def fmt(corpus):
        return None
    assert api.meta(fmt)["layout"] == "fields"


def test_bad_declarations_refused():
    with pytest.raises(ValueError):
        api.coordinate(api=1, version=1, kind=Kind.CATEGORICAL, dtype="float")
    with pytest.raises(ValueError):
        api.coordinate(api=1, version=1, kind=Kind.METRIC, dtype="complex")
    with pytest.raises(ValueError):
        api.injection(api=1, version=1, hook="mlp", kinds=[Kind.METRIC])
    with pytest.raises(ValueError):
        api.format(api=1, version=1, render="x", layout="graph")
    with pytest.raises(ValueError):
        api.ComponentError("NOT_A_CODE", "x")
    e = api.ComponentError("CODE_PIN", "numpy 2.0 installed")
    assert e.code == "CODE_PIN" and "numpy" in str(e)


def test_meta_is_none_for_plain_objects():
    assert api.meta(len) is None and api.meta(object()) is None


def test_api_imports_no_numpy_or_torch():
    code = ("import sys, imprinter.api; bad = [m for m in ('numpy', 'torch') if m in sys.modules];"
            " sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
