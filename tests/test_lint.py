# tests/test_lint.py
"""The component lint: role-based import allowlists, banned names, banned file-I/O attributes
and module names anywhere in an attribute chain, no dunder access. Refused with
COMPONENT_UNRESOLVED and the reason; enforced at propose."""
import pytest

from imprinter.agent.api import Harness, Refusal, Refused
from imprinter.agent.proposal_io import load_proposal
from imprinter.api import ComponentError
from imprinter.campaign import Campaign
from imprinter.resolve import guard_imports
from tests.test_agent_cli import setup

INJ = '''
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from typing import Any
from dataclasses import dataclass
from functools import lru_cache
from imprinter import api


class M(nn.Module):
    def __init__(self):
        super().__init__()

    def __call__(self, x):
        return F.relu(x) * math.pi + np.float32(1)
'''

COORD = '''
import math
import numpy as np
from imprinter import api


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC)
def f(rec):
    return np.arange(rec.n_tokens) % int(math.e)
'''


def lint(tmp_path, src, role=None):
    p = tmp_path / "c.py"
    p.write_text(src)
    guard_imports(str(p), role)


def refused(tmp_path, src, role=None):
    with pytest.raises(ComponentError) as e:
        lint(tmp_path, src, role)
    assert e.value.code == "COMPONENT_UNRESOLVED" and "c.py:" in e.value.message
    return e.value.message


def test_allowed_files_pass(tmp_path):
    lint(tmp_path, INJ, "injection")
    lint(tmp_path, COORD, "coordinate")
    lint(tmp_path, INJ)                                # role None: the union


def test_coordinates_may_not_use_torch(tmp_path):
    assert "torch" in refused(tmp_path, "import torch\n", "coordinate")
    assert "torch.nn" in refused(tmp_path, "from torch.nn import functional\n", "coordinate")


@pytest.mark.parametrize("src, why", [
    ("import os\n", "os"),
    ("import subprocess\n", "subprocess"),
    ("from imprinter import cache\n", "imprinter.cache"),
    ("from imprinter.agent import api\n", "imprinter.agent"),
    ("from . import x\n", "relative"),
    ("import numpy.ctypeslib\n", "numpy.ctypeslib"),
    ("x = open('f')\n", "open"),
    ("eval('1')\n", "eval"),
    ("exec('1')\n", "exec"),
    ("compile('1', 'f', 'exec')\n", "compile"),
    ("m = __import__('os')\n", "__import__"),
    ("g = globals()\n", "globals"),
    ("v = vars()\n", "vars"),
    ("b = __builtins__\n", "__builtins__"),
    ("c = (1).__class__\n", "__class__"),
    ("s = object.__subclasses__()\n", "__subclasses__"),
    ("getattr(int, '__subclasses__')\n", "getattr"),
    ("setattr(int, '__x__', 1)\n", "setattr"),
    # file I/O and escape hatches through allowed modules
    ("import numpy as np\nx = np.load('p.npy')\n", "load"),
    ("import numpy as np\nx = np.fromfile('p')\n", "fromfile"),
    ("import numpy as np\nx = np.memmap('p')\n", "memmap"),
    ("import numpy as np\nx = np.loadtxt('p')\n", "loadtxt"),
    ("import numpy as np\nx = np.genfromtxt('p')\n", "genfromtxt"),
    ("import numpy as np\nx = np.lib.npyio\n", "lib"),
    ("import numpy as np\nnp.save('p', 1)\n", "save"),
    ("import numpy as np\nnp.savez('p', a=1)\n", "savez"),
    ("import numpy as np\nnp.savetxt('p', [1])\n", "savetxt"),
    ("import numpy as np\nnp.zeros(1).tofile('p')\n", "tofile"),
    ("from numpy import load\n", "load"),
    ("import torch\nx = torch.load('p')\n", "load"),
    ("import torch\nx = torch.from_file('p')\n", "from_file"),
    ("import torch\ntorch.save({}, 'p')\n", "save"),
    ("import torch\nx = torch.serialization\n", "serialization"),
    ("import numpy as np\nx = np.os\n", "os"),
    ("import torch\nx = torch.sys.modules\n", "sys"),
    ("import numpy as np\nx = getattr(np, 'load')\n", "getattr"),
])
def test_violations_are_refused_with_the_reason(tmp_path, src, why):
    assert why in refused(tmp_path, src, "injection")


@pytest.mark.parametrize("name", ["os", "pathlib", "io", "sys", "builtins", "importlib", "ctypes",
                                  "pickle", "shutil", "socket", "subprocess", "mmap"])
def test_every_banned_module_name(tmp_path, name):
    assert name in refused(tmp_path, f"import numpy as np\nx = np.{name}\n", "injection")
    assert name in refused(tmp_path, f"y = {name}\n", "injection")


def test_plain_getattr_is_allowed(tmp_path):
    lint(tmp_path, "import torch\ny = getattr(torch, 'float32')\n", "injection")


def test_enforced_at_propose(tmp_path, cache_dir):
    cpath, ppath = setup(tmp_path)
    (tmp_path / "components" / "par.py").write_text(
        open(tmp_path / "components" / "par.py").read() + "\nX = np.load('/tmp/x.npy')\n")
    h = Harness(Campaign.load(cpath))
    out = h.propose(load_proposal(ppath, h.campaign))
    assert isinstance(out, Refused)
    assert any(r is Refusal.COMPONENT_UNRESOLVED and "load" in m for r, m in out.reasons), out.reasons


@pytest.mark.parametrize("src, why", [
    ("import torch\nm = torch.hub.load_state_dict_from_url('u')\n", "hub"),
    ("import torch\ntorch.utils.cpp_extension.load_inline('x', 'y')\n", "not allowed"),
    ("import torch\ntorch.ops.load_library('x.so')\n", "not allowed"),
    ("import torch\nx = torch._C\n", "_C"),
    ("import torch\nx = torch.package\n", "package"),
    ("import numpy as np\nf = np.DataSource().open('p')\n", "DataSource"),
    ("import numpy as np\nnp.fromregex('p', 'r', int)\n", "fromregex"),
    ("import numpy as np\nnp.zeros(1).dump('p')\n", "dump"),
    ("import numpy as np\nx = getattr(np, 'lo' + 'ad')\n", "string literal"),
    ("import functools\nimport numpy as np\nx = functools.reduce(getattr, ['load'], np)\n", "called directly"),
    ("from numpy import *\n", "import *"),
])
def test_back_doors_found_before_launch_are_refused(tmp_path, src, why):
    assert why in refused(tmp_path, src, "injection")
