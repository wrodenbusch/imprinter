"""imprinter's core names no vendor, model or machine.

Three checks over every ``.py`` under ``imprinter/``:

* agent and model names (codex, claude, llama, qwen, mistral, gemini, openai, aider, ``gpt-``);
* hardware: GPU model names (A4000-style ids, RTX, GeForce, MI-series), a card number, a fixed
  ``cuda:N``, ``torch.device("cuda", N)``, ``get_device_name(N)``, a CUDA_VISIBLE_DEVICES value,
  a comma list of indices in a string, ``frozenset({N...``;
* in code (by AST): a literal list/tuple/set of ints, or an accelerator kind string ("cuda",
  "cuda:N", "mps", ...), bound to a name about devices, cards, GPUs or exclusions, by
  assignment, annotation, keyword argument or parameter default (``DEFAULT_DEVICE = "cuda"``,
  ``exclude = [7]``, ``Machine(devices=(3, 4))``).

The text patterns are matched against whole source lines. A hit is allowed only on a line that
labels it as an example ("e.g.", "example") and only where it is prose: inside a docstring, or
after the line's ``#``. Machine-specific values belong in the machine file, not here.
"""
import ast
import io
import os
import re
import shutil
import tokenize

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.join(REPO, "imprinter")
VENDOR = re.compile(r"codex|gpt-|claude|llama|qwen|mistral|gemini|openai|aider", re.I)
DEVICE = re.compile(r"\b[AHVTL]\d{2,4}\b|\bRTX\b|GeForce|\bMI\d{3}\b|\bcards? \d|\bcuda:\d"
                    r"|\"\d+(?:,\d+)+\"|frozenset\(\{\d|CUDA_VISIBLE_DEVICES\D*\d"
                    r"|device\(\"cuda\",\s*\d|get_device_name\(\d")
EXAMPLE = re.compile(r"\be\.g\.|\bexample", re.I)
NAME = re.compile(r"device|card|gpu|exclude", re.I)
KIND = re.compile(r"^(cuda(:\d+)?|mps|xpu|hip|rocm)$", re.I)


def _docstring_lines(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                out.update(range(first.lineno, first.end_lineno + 1))
    return out


def _comment_cols(src):
    """Row -> column where the row's comment starts."""
    out = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            out[tok.start[0]] = tok.start[1]
    return out


def _int_collection(v):
    if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in (
            "frozenset", "set", "tuple", "list") and len(v.args) == 1:
        v = v.args[0]
    return (isinstance(v, (ast.List, ast.Tuple, ast.Set)) and bool(v.elts)
            and all(isinstance(e, ast.Constant) and type(e.value) is int for e in v.elts))


def _kind_string(v):
    return isinstance(v, ast.Constant) and isinstance(v.value, str) and bool(KIND.match(v.value))


def _target_name(t):
    if isinstance(t, ast.Name):
        return t.id
    if isinstance(t, ast.Attribute):
        return t.attr
    return None


def _bindings(tree):
    """(name, value node, may be a kind string) for every binding the AST check looks at."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                yield _target_name(t), node.value, True
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            yield _target_name(node.target), node.value, True
        elif isinstance(node, ast.Call):
            for kw in node.keywords:       # int lists only: autocast(device_type="cuda") is fine
                yield kw.arg, kw.value, False
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            pos = a.posonlyargs + a.args
            for arg, d in zip(pos[len(pos) - len(a.defaults):], a.defaults):
                yield arg.arg, d, True
            for arg, d in zip(a.kwonlyargs, a.kw_defaults):
                if d is not None:
                    yield arg.arg, d, True


def hits(root=CORE):
    found = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in sorted(x for x in files if x.endswith(".py")):
            p = os.path.join(d, f)
            src = open(p).read()
            tree = ast.parse(src)
            doc, comments, lines = _docstring_lines(tree), _comment_cols(src), src.splitlines()
            rel = os.path.relpath(p, os.path.dirname(root))
            for row, line in enumerate(lines, 1):
                for pat in (VENDOR, DEVICE):
                    for m in pat.finditer(line):
                        prose = row in doc or (row in comments and m.start() >= comments[row])
                        if not (prose and EXAMPLE.search(line)):
                            found.append(f"{rel}:{row}: {m.group()!r}")
            for name, value, strings in _bindings(tree):
                if name and NAME.search(name) and (_int_collection(value)
                                                    or (strings and _kind_string(value))):
                    found.append(f"{rel}:{value.lineno}: {name} = {ast.unparse(value)}")
    return found


def test_core_names_no_vendor_model_or_device():
    assert hits() == []


PROBES = {
    "model name": 'AGENT = "qwen-coder"\n',
    "agent name": '# runs under aider\n',
    "gpu model": 'NOTE = "trained on H100"\n',
    "rtx": '"""Fast on an RTX card."""\n',
    "geforce": 'X = "GeForce"\n',
    "mi-series": 'X = "MI300"\n',
    "card number": '# use card 3\n',
    "cuda index": 'D = "cuda:1"\n',
    "torch.device index": 'import torch\nd = torch.device("cuda", 2)\n',
    "device name index": 'import torch\nn = torch.cuda.get_device_name(0)\n',
    "visible devices": 'import os\nos.environ["CUDA_VISIBLE_DEVICES"] = "4"\n',
    "comma list": 'CARDS = "3,4,5,6"\n',
    "frozenset": 'BAD = frozenset({7})\n',
    "device list": 'devices = [3, 4, 5, 6]\n',
    "exclude": 'exclude: tuple = (7,)\n',
    "keyword": 'def f(**k):\n    pass\nf(devices=(3, 4))\n',
    "default device": 'DEFAULT_DEVICE = "cuda"\n',
    "parameter default": 'def train(device="cuda"):\n    pass\n',
    "code beside an example comment": 'GPU = "A4000"   # e.g. this box\n',
}


def test_every_pattern_fires_on_an_injected_snippet(tmp_path):
    """Each probe, alone in a copy of core, is found; a labelled example in prose is not."""
    base = tmp_path / "imprinter"
    shutil.copytree(CORE, base, ignore=shutil.ignore_patterns("__pycache__"))
    assert hits(str(base)) == []
    probe = base / "zz_probe.py"
    for what, snippet in PROBES.items():
        probe.write_text(snippet)
        assert hits(str(base)), f"{what}: {snippet!r} was not caught"
    probe.write_text('"""Runs anywhere, e.g. on an A4000 or card 7."""\n# e.g. llama, an example\n')
    assert hits(str(base)) == []
