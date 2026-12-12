"""The gpu marker's device policy: one device the machine file allows, and it must be idle."""
import pytest

from imprinter import machine
from tests import conftest as c

BOX = machine.Machine(devices=(3, 4, 5, 6), max_concurrent=4, exclude=frozenset({7}),
                      foreign_process_check=True)


@pytest.fixture(autouse=True)
def _eight_gpus(monkeypatch):
    """The box the rules were written for: eight GPUs visible, whatever this machine has."""
    monkeypatch.setattr(machine.Machine, "visible", lambda self, kind=None: list(range(8)))


def test_gpu_guard_busy_card_skips(monkeypatch):
    monkeypatch.setattr(machine.Machine, "is_free", lambda self, n, kind=None: False)
    ok, why = c.gpu_card_allowed("3", BOX)
    assert not ok and "busy" in why


def test_gpu_guard_free_card_runs(monkeypatch):
    monkeypatch.setattr(machine.Machine, "is_free", lambda self, n, kind=None: True)
    assert c.gpu_card_allowed("3", BOX) == (True, "")


def test_gpu_guard_unset_skips_without_probing(monkeypatch):
    monkeypatch.setattr(machine.Machine, "is_free", lambda self, n, kind=None: 1 / 0)
    assert c.gpu_card_allowed(None, BOX)[0] is False
