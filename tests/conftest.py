"""Skip markers: ``topos`` tests need the topos release tree and the Python pack; ``gpu`` tests
need CUDA and one free device the machine file allows. Both are read-only consumers of data this repo must never write to."""
import os

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"   # no test touches the network; tests/fakehub.py stands in

from tests.refs import PY_PACK, PY_STRUCT, TOPOS


def purge_local_modules():
    """Forget loaded agent-local modules, as a fresh scoring process would not have them."""
    import sys
    for m in [m for m in sys.modules if m.startswith("imprinter_local_")]:
        del sys.modules[m]


def gpu_card_allowed(env_value, m=None):
    """Compute policy: a gpu test needs CUDA_VISIBLE_DEVICES set to exactly one device this
    machine's file allows (``m``, default ``machine.load()``), and that device must be free."""
    from imprinter import machine
    m = m or machine.load()
    allowed = set(m.usable("cuda"))
    rule = (f"compute rule ({m.source}): set CUDA_VISIBLE_DEVICES to exactly one idle device in "
            f"{sorted(allowed)} (with CUDA_DEVICE_ORDER=PCI_BUS_ID)")
    v = (env_value or "").strip()
    if not v.isdigit() or int(v) not in allowed:
        return False, f"{rule}; got {env_value!r}"
    if not m.is_free(int(v), "cuda"):
        return False, (f"device {v} is busy (a compute process is running on it, or it is "
                       f"excluded); pick an idle device in {sorted(allowed)}")
    return True, ""


def pytest_collection_modifyitems(config, items):
    have_topos = all(os.path.exists(p) for p in (TOPOS, PY_PACK, PY_STRUCT))
    try:
        import torch
        have_gpu = torch.cuda.is_available()
    except ImportError:
        have_gpu = False
    for it in items:
        if "topos" in it.keywords and not have_topos:
            it.add_marker(pytest.mark.skip(reason="topos-release or the py pack is absent"))
        if "gpu" in it.keywords and not have_gpu:
            it.add_marker(pytest.mark.skip(reason="no CUDA"))
        if "gpu" in it.keywords:
            ok, why = gpu_card_allowed(os.environ.get("CUDA_VISIBLE_DEVICES"))
            if not ok:
                it.add_marker(pytest.mark.skip(reason=why))


#: The live harness cache. Tests never write here (global constraints); only tests marked
#: ``live_cache_readonly`` see it, and the guard below fails them if any file in it changes.
LIVE_CACHE = "/mnt/ai/imprinter/cache"


@pytest.fixture(scope="session")
def session_cache(tmp_path_factory):
    """The cache every test uses unless it asks for its own (``cache_dir``). One per session."""
    return str(tmp_path_factory.mktemp("imprinter-cache"))


def _snapshot(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            st = os.stat(p)
            out[p] = (st.st_mtime_ns, st.st_size)
    return out


@pytest.fixture(autouse=True)
def _cache_guard(request, monkeypatch, session_cache):
    """Point IMPRINTER_CACHE at the session tmp cache for every test, whatever the shell
    exported -- so running the suite with the documented IMPRINTER_CACHE=/mnt/ai/imprinter/cache
    cannot write into it. ``live_cache_readonly`` tests are exempt and checked instead: every
    file under the live cache must have the same mtime and size after the test."""
    if request.node.get_closest_marker("live_cache_readonly") is None:
        monkeypatch.setenv("IMPRINTER_CACHE", session_cache)
        yield
        return
    before = _snapshot(LIVE_CACHE)
    yield
    after = _snapshot(LIVE_CACHE)
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    assert not changed, f"a live_cache_readonly test changed the live cache: {changed[:5]}"


def _seed_from_live(dest, spec):
    """Copy the live entries ``spec``'s coordinates use into ``dest`` (copy only; nothing is
    ever written back). A missing live entry is simply built in ``dest`` later."""
    import shutil
    from imprinter import cache
    with pytest.MonkeyPatch.context() as mp:
        for c in spec.coordinates:
            mp.setenv("IMPRINTER_CACHE", LIVE_CACHE)
            src = cache._entry_dir(spec.corpus, c)
            mp.setenv("IMPRINTER_CACHE", dest)
            dst = cache._entry_dir(spec.corpus, c)
            if os.path.isdir(src) and not os.path.exists(dst):
                shutil.copytree(src, dst)


@pytest.fixture(scope="session")
def py_cache(session_cache):
    """The session cache seeded with copies of the milestone-1 py entries from the live cache,
    so py-pack tests need not re-extract (minutes) and never touch the live files."""
    from tests.refs import M1
    from imprinter.spec import Spec
    spec = Spec.from_json(open(os.path.join(M1, "depth.json")).read())
    _seed_from_live(session_cache, spec)
    return session_cache


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv("IMPRINTER_CACHE", str(d))
    return d


@pytest.fixture(scope="session")
def py_built(py_cache):
    """Build (or reuse) the cache entries for the milestone's depth spec on the real pack, in
    the session tmp cache (seeded from the live one by copy). Session-scoped, so it sets
    IMPRINTER_CACHE itself: it is set up before the per-test guard runs."""
    from tests.refs import M1
    from imprinter.spec import Spec
    from imprinter.verbs.build import build
    spec = Spec.from_json(open(os.path.join(M1, "depth.json")).read())
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("IMPRINTER_CACHE", py_cache)
        errs = [f for f in build(spec) if f.level == "error"]
    assert not errs, errs
    return spec


@pytest.fixture(autouse=True)
def _default_machine(tmp_path_factory, monkeypatch):
    """Every test sees the default machine policy (an empty machine file). The gpu guard above
    decides at collection time, before fixtures, from this machine's real file."""
    p = tmp_path_factory.getbasetemp() / "machine.toml"
    if not p.exists():
        p.write_text("")
    monkeypatch.setenv("IMPRINTER_MACHINE", str(p))


@pytest.fixture(autouse=True)
def _no_leaked_agent_modules():
    """Agent-local component modules (imprinter_local_*) make the scorer refuse
    (SCORER_CONTAMINATED); a test that loads one must not poison the tests after it."""
    yield
    purge_local_modules()
