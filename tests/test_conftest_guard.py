"""The gpu-device guard in conftest decides from the environment value and the machine policy
(Machine.is_free is pinned in tests)."""
import pytest

from imprinter import machine
from tests.conftest import gpu_card_allowed

BOX = machine.Machine(devices=(3, 4, 5, 6), max_concurrent=4, exclude=frozenset({7}),
                      foreign_process_check=True)


@pytest.fixture(autouse=True)
def _eight_gpus(monkeypatch):
    """The box the rules were written for: eight GPUs visible, whatever this machine has."""
    monkeypatch.setattr(machine.Machine, "visible", lambda self, kind=None: list(range(8)))


@pytest.mark.parametrize("v", [None, "", "0", "7", "3,4"])
def test_disallowed(v):
    ok, why = gpu_card_allowed(v, BOX)
    assert not ok and "compute rule" in why


def test_allowed(monkeypatch):
    monkeypatch.setattr(machine.Machine, "is_free", lambda self, n, kind=None: True)
    assert gpu_card_allowed("3", BOX) == (True, "")


def test_ordinary_test_sees_the_tmp_cache(session_cache):
    """Whatever the shell exported, an unmarked test's cache is the session tmp dir."""
    import os
    from imprinter import cache
    from tests.conftest import LIVE_CACHE
    assert os.environ["IMPRINTER_CACHE"] == session_cache == cache.cache_root()
    assert os.path.realpath(cache.cache_root()) != os.path.realpath(LIVE_CACHE)


def test_guard_overrides_an_exported_live_cache():
    """Run the probe above in a child pytest with IMPRINTER_CACHE exported to the live cache."""
    import os
    import subprocess
    import sys
    from tests.conftest import LIVE_CACHE
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, IMPRINTER_CACHE=LIVE_CACHE)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "tests/test_conftest_guard.py::test_ordinary_test_sees_the_tmp_cache"],
                       cwd=repo, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "1 passed" in r.stdout
