"""The generic "fields" format and the per-token field coordinates: shift semantics, absence,
controls, and a fields structure that declares its own fields. Needs no bundled extension."""
import json
import os

import numpy as np
import pytest
import torch

from imprinter import cache
from imprinter.formats import open_structure
from imprinter.pack import ImprintedPack
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            Provenance, RotaryAllocation, Site, Spec)
from imprinter.verbs.build import build
from tests.refs import GEOM, SCHED, make_fields, seq_coord


def coord(name, field_name, width, **params):
    return Coordinate(name, ExtractorRef("field", params={"name": field_name, **params}),
                      Kind.METRIC, Site.ROTARY, RotaryAllocation(1, presence=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=width)


def test_field_shift_and_absence(tmp_path):
    from imprinter.extract.fields import field, fields, shuffled_field
    st = open_structure(make_fields(tmp_path))
    rec = st.record(0)
    raw = rec.fields["burial"]
    v = field(rec, "burial", shift=1)
    assert v.dtype == np.float32 and v.shape == (rec.n_tokens,)
    assert np.array_equal(v[:-1], raw[1:].astype(np.float32)) and np.isnan(v[-1])
    assert np.array_equal(field(rec, "burial", shift=0), raw.astype(np.float32))
    d = field(rec, "dihedral", shift=1)
    assert d.shape == (rec.n_tokens, 2)
    assert field(rec, "dihedral", shift=1, channels=[1]).shape == (rec.n_tokens,)
    g = fields(rec, ["sse_elem", "sse_off"], shift=1)
    unresolved_next = np.append(rec.fields["sse_elem"][1:] < 0, True)    # the last row has no next
    assert g.shape == (rec.n_tokens, 2) and np.isnan(g[unresolved_next, 0]).all()
    s1 = shuffled_field(rec, "burial", "burial", shift=1, seed=3)
    assert np.array_equal(np.sort(s1[~np.isnan(s1)]), np.sort(v[~np.isnan(v)]))
    assert np.array_equal(s1, shuffled_field(rec, "burial", "burial", shift=1, seed=3),
                          equal_nan=True)
    assert np.array_equal(np.isnan(s1), np.isnan(v))


def test_fields_corpus_builds_and_serves(tmp_path, cache_dir):
    corpus = make_fields(tmp_path)
    spec = Spec(corpus, GEOM, SCHED, (seq_coord(), coord("xyz", "coords", 3)), name="f")
    assert open_structure(corpus).check() == []
    assert not [f for f in build(spec) if f.level == "error"]
    e = cache.lookup(corpus, spec.coordinate("xyz"))
    assert e.stats.dtype == "float" and 0.2 < e.stats.absent_frac < 0.35
    x, y, pos, _, _ = ImprintedPack.for_spec(spec).get_batch_records([0, 1], torch.device("cpu"))
    assert pos["xyz"].shape[-1] == 3 and pos["xyz"].dtype == torch.float32


def test_fields_pack_reads_the_declared_fields(tmp_path):
    corpus = make_fields(tmp_path)
    st = open_structure(corpus)
    assert st.widths == {"coords": 3, "dihedral": 2, "burial": 1, "sse_class": 1, "sse_elem": 1,
                         "sse_off": 1, "resolved": 1}
    assert st.check() == []


def test_fields_pack_refuses_a_structure_that_declares_no_fields(tmp_path):
    from imprinter.formats.fields import fields_pack
    corpus = make_fields(tmp_path)
    p = os.path.join(corpus.structure, "meta.json")
    meta = json.load(open(p))
    del meta["fields"]
    json.dump(meta, open(p, "w"))
    with pytest.raises(FileNotFoundError, match='no "fields" mapping'):
        fields_pack(corpus)
