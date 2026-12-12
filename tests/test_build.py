"""imprint build: stats-aware validation and the contract check."""
import dataclasses
import os

import pytest

from imprinter.spec import InferenceMode, InferenceRule, Spec
from imprinter.verbs.build import build
from tests.refs import M1, depth_coord, make_synthetic, seq_coord, synth_spec


def errors(fs):
    return [f.code for f in fs if f.level == "error"]


def test_build_clean_synthetic(tmp_path, cache_dir):
    s = synth_spec(make_synthetic(tmp_path), seq_coord(), depth_coord())
    assert errors(build(s)) == []


def test_build_refuses_unregistered_parser(tmp_path, cache_dir):
    d = dataclasses.replace(depth_coord(), at_inference=InferenceRule(InferenceMode.FROM_PREFIX,
                                                                      parser="no_such_parser"))
    s = synth_spec(make_synthetic(tmp_path), seq_coord(), d)
    assert "CONTRACT" in errors(build(s))


def test_milestone_specs_are_what_topos_ran():
    seq = Spec.from_json(open(os.path.join(M1, "seq.json")).read())
    dep = Spec.from_json(open(os.path.join(M1, "depth.json")).read())
    assert [c.name for c in seq.coordinates] == ["seq"]
    assert [c.name for c in dep.coordinates] == ["seq", "depth"]
    assert seq.schedule == dep.schedule and seq.schedule.max_iters == 11200
    assert dep.coordinate("depth").allocation.planes == 2
    assert seq.task == dep.task == "generate"
    assert dep.coordinate("depth").at_inference == InferenceRule(InferenceMode.FROM_PREFIX,
                                                                 parser="ast_stream")


@pytest.mark.topos
def test_build_real_py_depth(py_built):
    from imprinter import cache
    rep = cache.read_prefix_report(cache.lookup(py_built.corpus, py_built.coordinate("depth")),
                                   "ast_stream")
    assert rep["agreement"] >= 0.99 and rep["records"] == 42311
