"""Resolve a component reference to the object it names. Refuse rather than guess.

A reference is one string (spec §2):

    "pkg.module:name"  or  "pkg.module.name"     an importable object (a pip-installed package)
    "file:components/x.py:name#sha256=<hex>"     a local file under the component root

Resolution (spec §2.2):
  1. pinned distribution versions are compared with what is installed WITHOUT importing
     anything (``check_pins``), so reproducing a shared file never runs code from a version
     the user did not install;
  2. the object is imported and its ``__imprinter__`` dict checked -- present, the right role,
     a supported API version, the version the spec pins;
  3. ``args`` are bound to its signature, so a typo is refused at load time, not at use time.

A local file is hashed -- the hash is part of the reference, so it is part of every arm id that
uses it -- and linted before it is imported (``guard_imports``, by role): an import allowlist
(numpy, math, imprinter.api and a few standard modules; torch for injections and backbones), no
``open``/``exec``/``eval``/``__import__``, no file I/O attribute (``np.load``, ``torch.save``...),
no reaching ``os``/``sys``/``subprocess``... by any route, and no dunder access. It is a lint, not
a sandbox: it stops mistakes and obvious misuse; the leak canary backs it up by effect. The component root is the campaign directory; ``imprint train`` receives it as
``--components`` and sets ``IMPRINTER_COMPONENTS``. Standard library only at module level.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import inspect
import os
import shlex
import sys
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from imprinter.api import SUPPORTED_APIS, ComponentError
from imprinter.api import meta as _meta
#: The bundled backbone, nanoGPT around the imprint. Defined in spec.py, which normalises an
#: explicit Spec.backbone of this value to None.
from imprinter.spec import DEFAULT_BACKBONE

FILE = "file:"
ENV_ROOT = "IMPRINTER_COMPONENTS"
DEFAULT_FORMAT = "imprinter.formats.dompath:dompath"
#: Back-compat for existing experiment files; no new entries. Milestone-1 specs name the Python
#: AST parser ``ast_stream``, the short name it had while it lived in core. It now lives in the
#: bundled extensions and is named by import path like any outside component. New specs use
#: import paths. Applied ONLY to a coordinate's ``at_inference.parser`` (contract.stream_factory
#: and the parser fingerprint), never to a format, coordinate, injection or statistic
#: reference. tests/test_neutral.py pins this key set.
LEGACY_ALIASES = MappingProxyType({"ast_stream": "imprinter_extensions.pyast:py_ast"})
DEFAULT_STATISTIC = "imprinter.stats.paired:paired_t"
BUILTIN_INJECTION = {"rotary": "imprinter.sites.rotary:RotaryImprint",
                     "embed": "imprinter.sites.embed:EmbedImprint",
                     "logit_bias": "imprinter.sites.logit_bias:LogitBiasImprint",
                     "qk_sum": "imprinter.sites.qk_sum:QkSumImprint",
                     "pos_shift": "imprinter.sites.pos_shift:PosShiftImprint",
                     "value_sum": "imprinter.sites.value_sum:ValueSumImprint",
                     "qk_scale": "imprinter.sites.qk_scale:QkScaleImprint",
                     "residual_gate": "imprinter.sites.residual_gate:ResidualGateImprint"}
_HOOK_SITE = {"rotate": "rotary", "embed": "embed", "attn_bias": "logit_bias",
              "qk_sum": "qk_sum", "pos_shift": "pos_shift", "v_sum": "value_sum",
              "qk_scale": "qk_scale", "residual_gate": "residual_gate"}


@dataclass(frozen=True)
class Resolved:
    ref: str
    obj: Any
    meta: dict
    #: The installed distribution the object comes from and its version (None: a local file).
    dist: str | None = None
    dist_version: str | None = None
    #: A local file's absolute path and sha256.
    path: str | None = None
    sha256: str | None = None


def component_root() -> str:
    return os.environ.get(ENV_ROOT, os.getcwd())


def _locate(where: str, ref: str | None = None) -> str:
    """The real path of a component file, which must be a regular file inside the component
    root once symlinks and ``..`` are resolved. Absolute paths are refused outright."""
    what = ref or where
    if os.path.isabs(where):
        raise ComponentError("COMPONENT_UNRESOLVED", f"{what!r}: absolute paths are refused; "
                             "name a file under the component root")
    root = os.path.realpath(component_root())
    path = os.path.realpath(os.path.join(root, where))
    if os.path.commonpath([root, path]) != root:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{what!r}: {path} is outside the "
                             f"component root {root}")
    if not os.path.isfile(path):
        raise ComponentError("COMPONENT_UNRESOLVED", f"{what!r}: {path} is not a file")
    return path


def _read(path: str) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{path}: unreadable: {e}") from e


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse(ref: str) -> tuple[str, str, str, str | None]:
    """``(kind, where, attr, sha256)`` with kind ``"file"`` or ``"module"``."""
    if not isinstance(ref, str) or not ref.strip(":"):
        raise ComponentError("COMPONENT_UNRESOLVED", f"bad component reference {ref!r}")
    if ref.startswith(FILE):
        body, sha = ref[len(FILE):], None
        if "#sha256=" in body:
            body, sha = body.split("#sha256=", 1)
        path, sep, attr = body.rpartition(":")
        if not sep or not path or not attr:
            raise ComponentError("COMPONENT_UNRESOLVED", f"{ref!r}: expected file:<path>.py:<name>")
        return "file", path, attr, sha
    if ":" in ref:
        mod, attr = ref.split(":", 1)
    else:
        mod, _, attr = ref.rpartition(".")
    if not mod or not attr:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{ref!r}: expected package.module:name")
    return "module", mod, attr, None


def canonical(ref: str, root: str | None = None) -> str:
    """A file reference with its sha256 appended (computed under ``root``); a module reference
    unchanged. Proposal loading calls this, so a spec pins the exact bytes of every local file."""
    kind, where, attr, sha = parse(ref)
    if kind != "file":
        return ref
    if root is None:
        path = _locate(where, ref)
    else:
        old = os.environ.get(ENV_ROOT)
        os.environ[ENV_ROOT] = root
        try:
            path = _locate(where, ref)
        finally:
            if old is None:
                del os.environ[ENV_ROOT]
            else:
                os.environ[ENV_ROOT] = old
    have = file_sha256(path)
    if sha is not None and sha != have:
        raise ComponentError("CODE_PIN", f"{where}: sha256 {have[:12]} != pinned {sha[:12]}")
    return f"{FILE}{where}:{attr}#sha256={have}"


def distribution_of(module: str) -> tuple[str | None, str | None]:
    from importlib import metadata
    names = metadata.packages_distributions().get(module.split(".")[0]) or []
    if not names:
        return None, None
    return names[0], metadata.version(names[0])


def _editable_source(d: Any) -> str | None:
    """The source directory of an editable install (PEP 610 ``direct_url.json`` with
    ``dir_info.editable``), or None."""
    import json
    from urllib.parse import unquote, urlparse
    try:
        du = json.loads(d.read_text("direct_url.json") or "null") or {}
    except ValueError:
        return None
    u = urlparse(du.get("url") or "")
    if not (du.get("dir_info") or {}).get("editable") or u.scheme != "file":
        return None
    return os.path.realpath(unquote(u.path))


def _top_levels(d: Any) -> set[str]:
    """The top-level packages a distribution installs (its ``top_level.txt``)."""
    try:
        return {x.strip() for x in (d.read_text("top_level.txt") or "").splitlines() if x.strip()}
    except OSError:
        return set()


def _in_distribution(mod: Any, dist: str) -> bool:
    """Is the imported module's file one the distribution installed? Either its metadata records
    the file, or the distribution is an editable install (PEP 610) and the file lies inside the
    module's own top-level package directory in the install's source tree, that package being
    one the distribution declares (``top_level.txt``) -- an editable install records no source
    files. Anything else in the source tree (a campaign folder, a build directory, a worktree)
    does not count. Stops a same-named file elsewhere on the path from standing in for a pinned
    package. Every metadata copy found for ``dist`` is consulted, since a stale build
    directory's egg-info can precede the installed dist-info."""
    from importlib import metadata
    f = getattr(mod, "__file__", None)
    if not f:
        return False
    real = os.path.realpath(f)
    top = getattr(mod, "__name__", "").split(".")[0]
    for d in metadata.distributions(name=dist):
        try:
            if real in {os.path.realpath(d.locate_file(p)) for p in (d.files or [])}:
                return True
        except OSError:
            continue
        src = _editable_source(d)
        if src is None or not top or top not in _top_levels(d):
            continue
        pkg = os.path.join(src, top)
        if os.path.commonpath([pkg, real]) == pkg:
            return True
    return False


def check_pins(pins: Mapping[str, str]) -> None:
    """Every pinned distribution must be installed at exactly its version. Imports nothing."""
    from importlib import metadata
    bad = []
    for dist, want in sorted(pins.items()):
        try:
            have = metadata.version(dist)
        except metadata.PackageNotFoundError:
            have = None
        if have != want:
            bad.append((dist, want, have))
    if bad:
        what = "; ".join(f"{d}=={w} required, {'not installed' if h is None else h + ' installed'}"
                         for d, w, h in bad)
        # shlex.quote, not hand-written quotes: the names and versions come from a shared
        # file an outsider wrote, and this line is printed for a human to paste into a shell.
        line = "pip install " + " ".join(shlex.quote(f"{d}=={w}") for d, w, _ in bad)
        raise ComponentError("CODE_PIN", f"{what}. Install with: {line} -- installing a package "
                             "runs its authors' code; imprinter never does it for you")


#: The component lint (ruling 2026-10-14). Agent-written components run inside the harness's
#: training jobs, so a local component is checked before it is imported.
#: This is a LINT, NOT A SANDBOX: it catches mistakes and obvious misuse; it is no defence
#: against a determined author. The leak canary (imprinter.agent.canary) backs it up by
#: measuring leaks by their effect.
_BASE = frozenset({"numpy", "math", "imprinter.api", "typing", "dataclasses", "functools",
                   "__future__"})
_TORCH = frozenset({"torch", "torch.nn", "torch.nn.functional"})
#: A backbone (Task 17) is a torch module like an injection. The protein campaigns allow only the
#: bundled one (Campaign.allowed_backbones), so an agent-written backbone is refused before linting.
ALLOWED_BY_ROLE = {"coordinate": _BASE, "format": _BASE, "statistic": _BASE,
                   "injection": _BASE | _TORCH, "backbone": _BASE | _TORCH, None: _BASE | _TORCH}
BANNED_NAMES = frozenset({"open", "exec", "eval", "compile", "__import__", "globals", "vars",
                          "__builtins__"})
#: File I/O and escape hatches reachable from allowed modules (np.load, np.lib.npyio,
#: numpy.ctypeslib, torch.load / from_file / save / serialization...), refused as an attribute
#: anywhere in a chain and as a from-import name.
BANNED_ATTRS = frozenset({"load", "fromfile", "memmap", "loadtxt", "genfromtxt", "lib", "ctypeslib",
                          "save", "savez", "savez_compressed", "savetxt", "tofile", "from_file",
                          "serialization",
                          # the network, native code and pickles (pre-launch review): pretrained
                          # weights by URL, C++ / custom-op loading, packaged models
                          "hub", "cpp_extension", "ops", "package", "_C", "jit", "distributed",
                          "multiprocessing", "DataSource", "fromregex", "dump", "dumps", "f2py",
                          "load_library", "load_inline", "model_zoo", "load_url"})
#: Modules a component may not reach by any route -- a bare name, or an attribute of an allowed
#: module (np.os, torch.sys).
BANNED_MODULE_NAMES = frozenset({"os", "pathlib", "io", "sys", "builtins", "importlib", "ctypes",
                                 "pickle", "shutil", "socket", "subprocess", "mmap"})
_DUNDER_OK = frozenset({"__init__", "__call__"})
_ATTR_FNS = frozenset({"getattr", "setattr", "delattr"})


def _dunder(s: str) -> bool:
    return len(s) > 4 and s.startswith("__") and s.endswith("__")


def guard_imports(path: str, role: str | None = None, source: bytes | None = None) -> None:
    """The component lint for one file, for the role it is used in (None: any role). Raises
    COMPONENT_UNRESOLVED with ``path:line: reason`` on the first violation. ``source`` is the
    bytes already read for hashing, so what is linted is what is run."""
    allowed = ALLOWED_BY_ROLE[role]
    try:
        tree = ast.parse(_read(path) if source is None else source, path)
    except (SyntaxError, ValueError) as e:      # ValueError: null bytes; SyntaxError: bad source
        raise ComponentError("COMPONENT_UNRESOLVED", f"{path}: cannot parse: "
                             f"{type(e).__name__}: {e}") from e

    def bad(node: ast.AST, why: str) -> None:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{path}:{getattr(node, 'lineno', 0)}: {why} "
                             "(the component lint -- a lint, not a sandbox)")

    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in allowed:
                    bad(node, f"import {a.name} is not allowed for a {role or 'component'}; "
                              f"allowed: {sorted(allowed)}")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                bad(node, "relative imports are not allowed")
            if any(a.name == "*" for a in node.names):
                bad(node, f"from {node.module} import *: name what you use")
            mod = node.module or ""
            for a in node.names:
                full = f"{mod}.{a.name}"
                if mod == "imprinter" and full not in allowed:
                    bad(node, f"from imprinter import {a.name} ({full}): only imprinter.api is "
                              "allowed")
                if mod != "imprinter" and mod not in allowed:
                    bad(node, f"from {mod} import ...: {mod} is not allowed for a {role or 'component'}")
                if a.name in BANNED_ATTRS or a.name in BANNED_MODULE_NAMES:
                    bad(node, f"from {mod} import {a.name}: {a.name} is file I/O or an escape hatch")
        elif isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id in BANNED_MODULE_NAMES):
            bad(node, f"{node.id} is not allowed")
        elif isinstance(node, ast.Name) and node.id in _ATTR_FNS and id(node) not in called:
            bad(node, f"{node.id} may only be called directly, with a string literal name")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                bad(node, f"attribute {node.attr} (file I/O or an escape hatch) is not allowed")
            if node.attr in BANNED_MODULE_NAMES:
                bad(node, f"attribute {node.attr} reaches a banned module")
            if _dunder(node.attr) and node.attr not in _DUNDER_OK:
                bad(node, f"dunder attribute {node.attr} is not allowed")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in _ATTR_FNS):
            name = node.args[1] if len(node.args) >= 2 else None
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                bad(node, f"{node.func.id} needs its attribute name as a string literal")
            if (_dunder(name.value) or name.value in BANNED_ATTRS
                    or name.value in BANNED_MODULE_NAMES):
                bad(node, f"{node.func.id} with the name {name.value!r} is not allowed")


def _import_file(where: str, sha: str | None, role: str | None = None) -> tuple[Any, str, str]:
    path = _locate(where)
    src = _read(path)                      # read once: what is hashed is what is parsed and run
    have = hashlib.sha256(src).hexdigest()
    if sha is not None and sha != have:
        raise ComponentError("CODE_PIN", f"{where}: sha256 {have[:12]} != pinned {sha[:12]}")
    guard_imports(path, role, src)
    name = f"imprinter_local_{have[:16]}"
    if name not in sys.modules:
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
        mod.__file__ = path
        sys.modules[name] = mod
        try:
            exec(compile(src, path, "exec"), mod.__dict__)
        except Exception as e:
            del sys.modules[name]
            raise ComponentError("COMPONENT_UNRESOLVED",
                                 f"{where}: import failed: {type(e).__name__}: {e}") from e
    return sys.modules[name], path, have


#: Positional and keyword parameters each role's callable takes before its own ``**args``.
_POSITIONAL = {"coordinate": 1, "format": 1, "statistic": 2}
_KEYWORDS = {"statistic": ("contrast", "floor", "require_step")}


def _bind(obj: Any, role: str, args: Mapping[str, Any], ref: str) -> None:
    if role == "injection":
        return  # an injection reads its arguments from each coordinate's allocation
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return
    try:
        sig.bind(*([None] * _POSITIONAL[role]), **{k: None for k in _KEYWORDS.get(role, ())},
                 **dict(args))
    except TypeError as e:
        raise ComponentError("COMPONENT_ARGS", f"{ref}: arguments {sorted(args)} do not fit "
                             f"{getattr(obj, '__name__', obj)}{sig}: {e}") from e


def resolve(ref: str, *, role: str, args: Mapping[str, Any] | None = None,
            version: int | None = None) -> Resolved:
    kind, where, attr, sha = parse(ref)
    if kind == "file":
        mod, path, sha = _import_file(where, sha, role)
        dist = dver = None
    else:
        path = None
        top = where.split(".")[0]
        if top != "imprinter" and distribution_of(where)[0] is None:
            raise ComponentError("COMPONENT_UNRESOLVED", f"{ref}: module {top!r} belongs to no "
                                 "installed distribution; name a pip-installed package, or use "
                                 "a file: reference (module: refs are pinned by distribution)")
        try:
            mod = importlib.import_module(where)
        except Exception as e:
            raise ComponentError("COMPONENT_UNRESOLVED",
                                 f"{ref}: cannot import {where}: {type(e).__name__}: {e}") from e
        dist, dver = distribution_of(where)
        if dist is not None and top != "imprinter" and not _in_distribution(mod, dist):
            raise ComponentError("COMPONENT_UNRESOLVED", f"{ref}: {where} imported from "
                                 f"{getattr(mod, '__file__', None)!r}, which is not a file of the "
                                 f"installed distribution {dist!r} (something shadows it on the path)")
    obj = getattr(mod, attr, None)
    if obj is None:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{ref}: {where} has no attribute {attr!r}")
    m = _meta(obj)
    if m is None:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{ref}: not an imprinter component (no "
                             f"__imprinter__; decorate it with imprinter.api.{role})")
    if m.get("role") != role:
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"{ref}: is a {m.get('role')}, used where a {role} is expected")
    api_v, ver = m.get("api"), m.get("version")
    if type(api_v) is not int or api_v not in SUPPORTED_APIS:      # bool and float are refused
        raise ComponentError("COMPONENT_API", f"{ref}: written for extension API {api_v!r}; "
                             f"this imprinter loads {list(SUPPORTED_APIS)}")
    if type(ver) is not int:
        raise ComponentError("COMPONENT_UNRESOLVED", f"{ref}: its version must be an int, "
                             f"got {ver!r}")
    if version is not None and (type(version) is not int or ver != version):
        raise ComponentError("CODE_PIN", f"{ref}: the spec pins version {version!r}; the code is "
                             f"version {ver}")
    if args is not None:
        _bind(obj, role, args, ref)
    return Resolved(ref, obj, m, dist, dver, path, sha)


# ------------------------------------------------------------------ spec-level resolution
def coordinate_fn(ref: Any) -> Resolved:
    """An ExtractorRef: an outside coordinate by ``fn``, else the built-in alias ``name``."""
    if ref.fn:
        return resolve(ref.fn, role="coordinate", args=ref.params, version=ref.version)
    from imprinter import extract
    try:
        reg = extract.get(ref.name)
    except KeyError:
        raise ComponentError("COMPONENT_UNRESOLVED", f"no built-in coordinate {ref.name!r}; name "
                             "an outside one with ExtractorRef.fn") from None
    if type(ref.version) is not int or reg.version != ref.version:
        raise ComponentError("CODE_PIN", f"{ref.name}: the spec pins version {ref.version}; the "
                             f"built-in is version {reg.version}")
    _bind(reg.fn, "coordinate", ref.params, ref.name)
    m = _meta(reg.fn) or {}
    return Resolved(ref.name, reg.fn, m, "imprinter", None)


def format_of(corpus: Any) -> Resolved:
    return resolve(corpus.format or DEFAULT_FORMAT, role="format", args={})


def injection_of(coord: Any) -> Resolved:
    """The injection class for a coordinate: ``inject`` if set, else the built-in for its site.
    The class's hook must match the site, and its kinds must include the coordinate's."""
    ref = coord.inject or BUILTIN_INJECTION[coord.site.value]
    r = resolve(ref, role="injection")
    if _HOOK_SITE[r.meta["hook"]] != coord.site.value:
        raise ComponentError("COMPONENT_ARGS", f"{coord.name}: site {coord.site.value}, but {ref} "
                             f"provides the {r.meta['hook']} hook")
    if coord.kind not in r.meta["kinds"]:
        raise ComponentError("COMPONENT_ARGS", f"{coord.name}: {ref} does not accept "
                             f"{coord.kind.value} coordinates (accepts "
                             f"{sorted(k.value for k in r.meta['kinds'])})")
    return r


def statistic_of(contrast: Any) -> Resolved:
    return resolve(contrast.stat or DEFAULT_STATISTIC, role="statistic",
                   args=dict(contrast.stat_args))


def backbone_of(spec: Any) -> Resolved:
    """The spec's backbone: ``Spec.backbone``, else the bundled nanoGPT. This version trains causal
    next-token models only, so a backbone declaring another mode or no next_token head is refused
    with COMPONENT_API."""
    r = resolve(spec.backbone or DEFAULT_BACKBONE, role="backbone")
    if r.meta.get("mode") != "causal" or "next_token" not in tuple(r.meta.get("heads", ())):
        raise ComponentError("COMPONENT_API", f"{r.ref}: mode {r.meta.get('mode')!r}, heads "
                             f"{list(r.meta.get('heads', ()))}; this imprinter trains causal "
                             "next-token models only")
    return r


def problems(spec: Any) -> list[tuple[str, str]]:
    """Every component a spec names, resolved; each failure as (code, message). Imports the
    components (and so torch, for injections): call it from build, not from Spec.validate."""
    out: list[tuple[str, str]] = []

    def check(fn, *a):
        try:
            fn(*a)
        except ComponentError as e:
            out.append((e.code, e.message))

    check(format_of, spec.corpus)
    check(backbone_of, spec)
    for c in spec.coordinates:
        check(coordinate_fn, c.extract)
        if c.site.value != "none":
            check(injection_of, c)
    return out
