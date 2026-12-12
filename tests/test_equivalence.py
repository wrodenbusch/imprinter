"""Acceptance A2/A4: milestone 1 through the contracts -- same cache keys, same values, same score."""
import json
import os

import numpy as np
import pytest

from imprinter.spec import Spec
from imprinter.stats.family import Family
from imprinter.stats.score import score
from tests.refs import M1

LIVE = "/mnt/ai/imprinter/cache"
RUNS = "/mnt/ai/imprinter/runs/m1-py-depth"


@pytest.mark.topos
@pytest.mark.live_cache_readonly
@pytest.mark.skipif(not os.path.isdir(LIVE), reason="the live milestone-1 cache is absent")
def test_m1_coordinates_bit_identical_through_the_resolver(monkeypatch):
    from imprinter import cache, resolve
    from imprinter.formats import open_structure
    monkeypatch.setenv("IMPRINTER_CACHE", LIVE)          # read-only use: lookup and open only
    spec = Spec.from_json(open(f"{M1}/depth.json").read())
    st = open_structure(spec.corpus)
    rng = np.random.default_rng(0)
    for c in spec.coordinates:
        e = cache.lookup(spec.corpus, c)
        assert e is not None, f"{c.name}: the milestone-1 cache key moved"
        vals = cache.open_values(e)
        fn = resolve.coordinate_fn(c.extract).obj
        for r in rng.choice(st.n_records, 2000, replace=False):
            a, b = int(st.tok_off[r]), int(st.tok_off[r + 1])
            assert (np.asarray(fn(st.record(int(r)), **c.extract.params)) == vals[a:b]).all(), (c.name, r)


@pytest.mark.skipif(not os.path.exists(f"{RUNS}/families/441e82b19f3e.json"),
                    reason="milestone-1 runs absent")
def test_m1_rescored_through_the_statistic():
    d = json.load(open(f"{RUNS}/families/441e82b19f3e.json"))
    fam = Family.from_dict(d["family"])
    dirs = {n: {s: f"{RUNS}/runs/{sp.arm_id()}/s{s}" for s in fam.seeds} for n, sp in fam.arms.items()}
    rep = score(fam, dirs)
    r = rep.rows[0].result
    assert rep.verdict is True and r.n == 5 and r.won == 5 and abs(r.mean + 0.00691) < 5e-6
