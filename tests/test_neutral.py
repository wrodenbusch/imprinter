"""The core is data-neutral: it never imports the extensions, holds no domain-named module, and
passes its generic tests with ``imprinter_extensions`` hidden.

**These tests live with the CORE on purpose.** They assert properties of the files under
``imprinter/``, and they do it by walking that directory -- so in a checkout that does not contain
the core they would walk nothing and pass vacuously. A green run must mean the core was examined,
which it can only mean here.

Tests needing the extensions call ``pytest.importorskip("imprinter_extensions")`` and therefore
skip in a core-only environment, which is the ordinary one for this repository. The extension side
of these invariants is asserted in the imprinter-research repository.
"""
import ast
import json
import os
import re
import subprocess
import sys
import tomllib

import pytest

from imprinter import cache, resolve, share
from imprinter.spec import (Coordinate, Corpus, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            Provenance, RotaryAllocation, Site, Spec)
from tests.refs import CATH_PACK, GEOM, M1, SCHED, cath_corpus, seq_coord

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.join(REPO, "imprinter")
DOMAIN = re.compile(r"cath|protein|residue|py_?ast|asdl|ast_stream", re.I)
HIDDEN = os.environ.get("IMPRINTER_HIDE_EXTENSIONS") == "1"
outer_only = pytest.mark.skipif(HIDDEN, reason="already inside the hidden-extensions run")

#: A pytest plugin, and a prelude for ``python -c``: imprinter_extensions cannot be imported.
HIDE = '''
import importlib.abc, sys
class _Hide(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "imprinter_extensions" or name.startswith("imprinter_extensions."):
            raise ModuleNotFoundError(f"No module named {name!r} (hidden by tests/test_neutral.py)",
                                      name=name)
        return None
sys.meta_path.insert(0, _Hide())
'''


def _core_tree():
    for d, dirs, files in os.walk(CORE):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        yield d, dirs, files


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                   check=True, capture_output=True)


def _field(name, ref):
    return Coordinate(name, ref, Kind.METRIC, Site.ROTARY, RotaryAllocation(2, presence=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE))


def test_legacy_aliases_are_frozen():
    """Back-compat for existing experiment files; no new entries."""
    assert set(resolve.LEGACY_ALIASES) == {"ast_stream"}
    assert dict(resolve.LEGACY_ALIASES) == {"ast_stream": "imprinter_extensions.pyast:py_ast"}
    with pytest.raises(TypeError):
        resolve.LEGACY_ALIASES["another"] = "pkg.mod:obj"


def test_core_never_imports_the_extensions():
    bad = []
    for d, _, files in _core_tree():
        for f in (x for x in files if x.endswith(".py")):
            p = os.path.join(d, f)
            for node in ast.walk(ast.parse(open(p).read(), p)):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
                      and getattr(node.func, "attr", getattr(node.func, "id", None))
                      in ("import_module", "__import__")):
                    names = [str(node.args[0].value)]
                bad += [f"{os.path.relpath(p, REPO)}:{node.lineno}: {n}" for n in names
                        if n.split(".")[0] == "imprinter_extensions"]
    assert bad == []


def test_no_domain_named_module_in_core():
    hits = [os.path.relpath(os.path.join(d, n), REPO) for d, dirs, files in _core_tree()
            for n in dirs + files if DOMAIN.search(n)]
    assert hits == []


@outer_only
def test_core_imports_with_the_extensions_hidden():
    code = HIDE + '''
import importlib, pkgutil, imprinter
mods = [m.name for m in pkgutil.walk_packages(imprinter.__path__, "imprinter.")]
for m in mods:
    importlib.import_module(m)
from imprinter import extract, resolve
from imprinter.api import ComponentError
assert {"field", "fields", "shuffled_field", "depth"} <= set(extract.names())
from imprinter import contract
try:
    contract.stream_factory("ast_stream")
except ComponentError as e:
    assert e.code == "COMPONENT_UNRESOLVED", e.code
else:
    raise AssertionError("a legacy alias resolved with the extensions hidden")
print("imported", len(mods))
'''
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    assert r.stdout.startswith("imported ")


@outer_only
def test_generic_suite_passes_with_the_extensions_hidden(tmp_path):
    """Every test that is not about a bundled extension passes without it. A test that needs one
    calls ``pytest.importorskip("imprinter_extensions")`` first. Anything else that fails here is
    core code that depends on an extension."""
    (tmp_path / "hide_extensions.py").write_text(HIDE)
    pp = os.pathsep.join([str(tmp_path)] + [p for p in [os.environ.get("PYTHONPATH")] if p])
    env = dict(os.environ, PYTHONPATH=pp, IMPRINTER_HIDE_EXTENSIONS="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "hide_extensions",
                        "-p", "no:cacheprovider", "-m", "not topos and not gpu and not live_cache_readonly",
                        "tests"], cwd=REPO, env=env, capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-2000:]
    assert " passed" in r.stdout.strip().splitlines()[-1]


def test_the_distribution_ships_the_core_and_nothing_else():
    """This distribution ships the core. It must NOT ship the extensions -- they are their own
    distribution now -- and it must not ship tests/ or campaigns/.

    ``share.PACKAGES`` is deliberately wider than what this distribution ships: it names every
    package the SOURCE PIN covers, which spans both distributions, because an extension decides
    what a coordinate is and so belongs in an arm's identity. The two sets being different is the
    point, not a bug."""
    from setuptools import find_packages
    cfg = tomllib.load(open(os.path.join(REPO, "pyproject.toml"), "rb"))
    include = cfg["tool"]["setuptools"]["packages"]["find"]["include"]
    found = set(find_packages(REPO, include=include))
    assert {"imprinter", "imprinter.formats", "imprinter.extract"} <= found
    assert {p.split(".")[0] for p in found} == {"imprinter"}            # no tests/, campaigns/
    assert {p.split(".")[0] for p in include} == {"imprinter"}
    assert "imprinter_extensions" in share.PACKAGES                    # covered by the pin
    assert "imprinter_extensions" not in found                         # but not shipped here



def test_the_parser_fingerprint_covers_the_extension_package():
    pytest.importorskip("imprinter_extensions")
    labels = [label for label, _ in cache._parser_sources("ast_stream")]
    assert labels == ["imprinter/contract.py", "imprinter/formats/__init__.py",
                      "imprinter_extensions/pyast/__init__.py",
                      "imprinter_extensions/pyast/ast_stream.py",
                      "imprinter_extensions/pyast/py_asdl.py"]
    assert [label for label, _ in cache._parser_sources("identity")] == labels[:2]


@pytest.mark.skipif(not os.path.isdir(CATH_PACK), reason="the CATH pack is absent")
def test_field_coordinate_ids_did_not_move():
    """Measured on the code at the end of Task 15 (Task 16 Step 1)."""
    from imprinter import extract
    meta = json.load(open(os.path.join(CATH_PACK, "meta.json")))
    c = Corpus("cath42", CATH_PACK, CATH_PACK, "residues", int(meta["block_size"]),
               int(meta["vocab_size"]), int(meta["eot"]), format="imprinter_extensions.cath:cath_pack")
    assert cath_corpus() == c
    coords = (seq_coord(),
              _field("dihedral", ExtractorRef("field", params={"name": "dihedral", "shift": 1})),
              _field("sse_grid", ExtractorRef("fields", params={"names": ["sse_elem", "sse_off"],
                                                                  "shift": 1})),
              _field("dihedral_shuf", ExtractorRef("shuffled_field", params={
                  "of": "dihedral", "name": "dihedral", "shift": 1})))
    assert Spec(c, GEOM, SCHED, coords, name="cath").arm_id() == "49c53fb19f083125"
    assert {x.name: cache.key_for(c, x) for x in coords[1:]} == {
        "dihedral": "3cc3cb0c537d8e4c", "sse_grid": "830eac4937f8bbc7",
        "dihedral_shuf": "08b9db7927975ced"}
    for n in ("field", "fields", "shuffled_field"):
        reg = extract.get(n)
        assert reg.version == 1 and reg.fn.__module__ == "imprinter.extract.fields"


@pytest.mark.skipif(not os.path.exists(f"{M1}/depth.json"), reason="milestone-1 specs absent")
def test_m1_ids_and_cache_key_did_not_move():
    depth = Spec.from_json(open(f"{M1}/depth.json").read())
    assert depth.arm_id() == "6396982bb5de7bb6"
    assert depth.coordinate("depth").at_inference.parser == "ast_stream"     # the alias, verbatim
    if not os.path.isdir(depth.corpus.structure):
        pytest.skip("the py pack is absent")
    assert cache.key_for(depth.corpus, depth.coordinate("depth")) == "0290baac3e99a3aa"


def test_the_source_pin_covers_the_bundled_extensions(tmp_path):
    def git(*a):
        _git(tmp_path, *a)
    for p in share.PACKAGES:
        (tmp_path / p).mkdir()
        (tmp_path / p / "__init__.py").write_text("")
    (tmp_path / "README.md").write_text("a\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "a")
    a = share.source_identity(str(tmp_path))
    assert set(a["trees"]) == set(share.PACKAGES) and a["dirty"] is False and len(a["tree"]) == 64
    (tmp_path / "imprinter_extensions" / "x.py").write_text("y = 1\n")
    assert share.source_identity(str(tmp_path))["dirty"] is True
    git("add", ".")
    git("commit", "-qm", "b")
    b = share.source_identity(str(tmp_path))
    assert b["tree"] != a["tree"] and b["trees"]["imprinter"] == a["trees"]["imprinter"]
    (tmp_path / "README.md").write_text("b\n")
    git("add", ".")
    git("commit", "-qm", "c")
    assert share.source_identity(str(tmp_path))["tree"] == b["tree"]   # elsewhere: does not move


def test_an_uncommitted_bundled_package_keeps_the_commit_and_is_dirty(tmp_path):
    def git(*a):
        _git(tmp_path, *a)
    (tmp_path / "imprinter").mkdir()
    (tmp_path / "imprinter" / "__init__.py").write_text("")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "a")
    (tmp_path / "imprinter_extensions").mkdir()
    (tmp_path / "imprinter_extensions" / "__init__.py").write_text("")
    got = share.source_identity(str(tmp_path))
    assert got["commit"] and got["tree"] is None and got["dirty"] is True
    assert got["trees"]["imprinter_extensions"] is None


def _docstring_nodes(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = n.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant):
                out.add(id(b[0].value))
    return out


def test_core_names_the_extensions_only_in_the_alias_table_and_the_package_list():
    """No core code path names an extension module: the only string constants (docstrings
    aside) mentioning imprinter_extensions are LEGACY_ALIASES' values and share.PACKAGES."""
    allowed = set(resolve.LEGACY_ALIASES.values()) | set(share.PACKAGES)
    bad = []
    for d, _, files in _core_tree():
        for f in (x for x in files if x.endswith(".py")):
            p = os.path.join(d, f)
            tree = ast.parse(open(p).read(), p)
            docs = _docstring_nodes(tree)
            for n in ast.walk(tree):
                if (isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
                        and "imprinter_extensions" in n.value and n.value not in allowed):
                    bad.append(f"{os.path.relpath(p, REPO)}:{n.lineno}: {n.value!r}")
    assert bad == []


def test_legacy_aliases_apply_only_to_the_parser(tmp_path):
    """A new spec cannot use a domain short name as a format (or any other reference)."""
    import dataclasses
    from imprinter.api import ComponentError
    from tests.refs import make_synthetic
    with pytest.raises(ComponentError) as e:
        resolve.resolve("ast_stream", role="format")
    assert e.value.code == "COMPONENT_UNRESOLVED"
    corpus = dataclasses.replace(make_synthetic(tmp_path), format="ast_stream")
    with pytest.raises(ComponentError) as e:
        resolve.format_of(corpus)
    assert e.value.code == "COMPONENT_UNRESOLVED"


def test_the_source_identity_has_one_shape(tmp_path, monkeypatch):
    keys = {"commit", "tree", "trees", "dirty"}
    assert set(share.source_identity()) == keys                       # this git checkout
    assert set(share.source_identity(str(tmp_path))) == keys          # not a git directory
    monkeypatch.setattr(share, "_git", lambda *a: None)
    assert set(share.source_identity()) == keys                       # the non-git fallback


def test_a_bad_parser_reference_is_a_component_error():
    from imprinter.api import ComponentError
    for ref in ("no_such_pkg_t16.mod:fmt", "imprinter.formats.dompath:no_such_attr"):
        with pytest.raises(ComponentError) as e:
            cache._parser_sources(ref)
        assert e.value.code == "COMPONENT_UNRESOLVED", ref


# `test_bundled_components_keep_their_own_versions` and
# `test_domain_coordinates_are_extensions_not_core_built_ins` used to live here. They assert which
# DISTRIBUTION owns the extensions and what versions their components carry, which needs the
# extensions installed -- so they moved to the imprinter-research repository
# (tests/test_extensions_distribution.py) where that is the normal condition. Keeping them here
# would mean a permanent skip in the ordinary core-only environment.
