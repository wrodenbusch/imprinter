"""Shareable experiments (spec §3). ``export`` writes one JSON file per family -- the experiment,
the code it used (pins, local sources), its data and build fingerprints, and the result.
``reproduce`` checks such a file stage by stage -- code, data, builds, start, result -- and stops
at the first difference, naming it. Code pins are checked before anything is imported.

Limits of this version (plan ruling 6, Task 18): a data source is either "private" (this
machine's files, verified by fingerprint) or a pinned ``hf://datasets/<org>/<name>@<40-hex
commit>[/<dir>]``, which ``reproduce`` fetches and re-hashes (imprinter.data); any other source
is refused with DATA_SOURCE. A content-addressed corpus (``Corpus.files``) is relocated by its
content id: the file carries no local path for it, and its arm ids and cache keys do not depend
on where its bytes sit. Standard library at module level.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import subprocess
import time
from typing import Any, Iterator

from imprinter.api import ComponentError

FILE_VERSION = 2
#: File versions ``reproduce`` reads. Version 1 has no ``data.materialised`` and no hf:// source.
READABLE_VERSIONS = (1, 2)
STAGES = ("code", "data", "builds", "start", "result")
#: Step-0 validation loss tolerance (milestone-1 check B).
STEP0_TOL = 1e-4
#: Distributions whose versions are pinned besides imprinter and the components' own.
RUNTIME_PINS = ("torch", "numpy")


def _git(cwd: str, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


#: The top-level packages the source pin covers: the core and the domain extensions. They may
#: live in ONE repository (the original layout) or in two -- the `imprinter` tool repository and
#: the `imprinter-research` repository, which depends on it by pinned commit. Either way both are
#: pinned, because an extension decides what a coordinate *is* and so belongs in an arm's
#: identity as much as the core does.
PACKAGES = ("imprinter", "imprinter_extensions")


def _package_dir(name: str) -> str | None:
    """Where a top-level package actually is, or None if it is not importable. Resolved through
    the import system rather than by looking under one root, because the packages need not share
    a parent directory: see ``PACKAGES``."""
    from importlib import util
    try:
        spec = util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.abspath(next(iter(spec.submodule_search_locations)))


def _distribution_commit(name: str) -> str | None:
    """A PEP 610 ``direct_url.json`` commit for a package installed from a git URL, or None.
    This is what identifies `imprinter` inside `imprinter-research`, where the tool is a pinned
    dependency rather than a sibling directory."""
    from importlib import metadata
    for dist in (name, name.replace("_", "-")):
        try:
            du = json.loads(metadata.distribution(dist).read_text("direct_url.json") or "null")
        except (metadata.PackageNotFoundError, ValueError, OSError):
            continue
        cid = ((du or {}).get("vcs_info") or {}).get("commit_id")
        if cid:
            return cid
    return None


def _package_identity(name: str, root: str | None = None) -> tuple[str | None, bool | None]:
    """``(identifier, dirty)`` for one package. The identifier is its git TREE id when the
    package sits in a git checkout -- a tree, not a commit, so that committing elsewhere in the
    repository (an export, a campaign note) does not move it -- else the commit a git install
    pinned, else None.

    ``root`` forces the directory to look under, for callers that mean a specific checkout
    rather than whatever is importable."""
    d = os.path.join(root, name) if root else _package_dir(name)
    if d is None or not os.path.isdir(d):
        return None, None
    parent = os.path.dirname(d)
    if _git(parent, "rev-parse", "HEAD"):
        tree = _git(parent, "rev-parse", f"HEAD:./{name}")
        if tree:
            return tree, bool(_git(parent, "status", "--porcelain", "--", name))
        # Present on disk but not in HEAD: nothing identifies it, and it is uncommitted by
        # definition.
        return None, True
    # Not a checkout. Whether the code was committed is UNKNOWABLE here, not false: a wheel can
    # perfectly well have been built from a dirty tree, so claiming clean would be a false
    # assurance. None means "cannot tell", which is what `check_source` should see.
    return _distribution_commit(name), None


def source_identity(root: str | None = None) -> dict:
    """What identifies the imprinter code that is running.

    ``trees`` maps each package in ``PACKAGES`` that is importable to the git tree id of its own
    checkout -- **resolved per package**, so the core and the extensions are both covered whether
    they share a repository or live in two. ``tree`` is the sha256 over those pairs, ``commit``
    is the core's own repository commit (or the commit a git install pinned), and ``dirty`` is
    true if any covered package has uncommitted changes.

    A package that is importable but identified by nothing -- on disk yet absent from HEAD --
    leaves ``tree`` None and ``dirty`` True, because no value distinguishes that code. A package
    that is not installed at all is simply absent from ``trees``: an environment without the
    extensions is a legitimate one, and the core's pin still means what it says.

    **The combination is unchanged from the single-repository layout**, so a one-repo checkout
    computes exactly the value it always did. Two repositories necessarily compute a different
    one: the pin covers the same code identified in a different way, and an export written before
    the split pins to the old layout.

    ``root`` forces a specific checkout to be read instead of whatever is importable. Every
    branch returns the same four keys."""
    names = [p for p in PACKAGES
             if (os.path.isdir(os.path.join(root, p)) if root else _package_dir(p))]
    ids, dirts = {}, []
    for p in names:
        ident, dirty = _package_identity(p, root)
        ids[p] = ident
        if dirty is not None:
            dirts.append(dirty)

    core = os.path.join(root, "imprinter") if root else _package_dir("imprinter")
    commit = _git(os.path.dirname(core), "rev-parse", "HEAD") if core else None
    if commit is None:
        commit = _distribution_commit("imprinter")

    # `dirty` answers "does a covered package have uncommitted changes", which only a git
    # checkout can answer. A wheel or a local-directory install is not a checkout, so the honest
    # answer there is None -- NOT True. Saying True would report every ordinary install as
    # modified code and make the flag worthless for the case it exists to catch.
    dirty = any(dirts) if dirts else None

    if "imprinter" not in ids or not any(ids.values()):
        # Nothing identifies the code: no checkout and no git-pinned install. `commit` may still
        # carry a PEP 610 commit; `trees` is None because no per-package value was obtained.
        return {"commit": commit, "tree": None, "trees": None, "dirty": dirty}
    if not all(ids.values()):
        # Some packages identified and some not -- most often one on disk but absent from HEAD.
        # No combined value can stand for that, so `tree` is None and `trees` shows which.
        return {"commit": commit, "tree": None, "trees": ids, "dirty": dirty}
    tree = hashlib.sha256("".join(f"{p} {t}\n" for p, t in sorted(ids.items())).encode()
                          ).hexdigest()
    return {"commit": commit, "tree": tree, "trees": ids, "dirty": dirty}


def run_devices(run_dirs) -> list[dict]:
    """The distinct (device, precision, gpu, cuda) the given runs trained on, from their
    train.jsonl headers -- what the runs used, not what this process happens to see."""
    seen: list[dict] = []
    for d in run_dirs:
        p = os.path.join(d, "train.jsonl")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            try:
                head = json.loads(f.readline() or "{}").get("header") or {}
            except json.JSONDecodeError:
                continue
        rec = {k: head.get(k) for k in ("device", "precision", "gpu", "cuda")}
        if rec not in seen:
            seen.append(rec)
    return seen


def environment(run_dirs=None) -> dict:
    """The full installed environment, recorded for diagnosis (not pinned): every distribution
    with its version, the Python version, torch's CUDA version, and -- given the runs -- the
    devices they trained on (``devices``; ``gpu`` is their one GPU name, a list if several, None
    for CPU runs or when no runs are given)."""
    import sys
    from importlib import metadata
    dists = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            dists[name] = dist.version
    out = {"distributions": dict(sorted(dists.items())), "python": sys.version, "cuda": None,
           "gpu": None, "devices": []}
    try:
        import torch
        out["cuda"] = torch.version.cuda
    except Exception:
        pass
    if run_dirs is not None:
        out["devices"] = run_devices(run_dirs)
        gpus = sorted({d["gpu"] for d in out["devices"] if d["gpu"]})
        out["gpu"] = gpus[0] if len(gpus) == 1 else (gpus or None)
    return out


def _curves(run_dir: str) -> list[dict]:
    """Every validation milestone of one run (step, val_nats_tok, and finite test_* where
    present), so a recipient can re-check best-validation selection. The milestones are
    read_arm's own (stats.paired.read_curve); test_* come from the very line it kept."""
    from imprinter.stats.paired import read_curve
    p = os.path.join(run_dir, "train.jsonl")
    if not os.path.exists(p):
        return []
    return [{"step": step, "val_nats_tok": v, **{k: x for k, x in rec.items() if k.startswith("test_")
                                                  and _num(x)}}
            for step, v, rec in read_curve(p, with_records=True)]


def environment_warnings(recorded: dict | None) -> list[str]:
    """Differences between a file's recorded environment and this machine's, as warnings. The
    hard pins (imprinter, torch, numpy, components) are checked by check_pins, not here. The GPU
    is not compared: the file's ``devices`` say what the original runs trained on, and this
    process has trained nothing yet (a retrain records its own in its run headers)."""
    if not recorded:
        return ["the file records no environment"]
    now = environment()
    w = []
    for k in ("python", "cuda"):
        if recorded.get(k) != now.get(k):
            w.append(f"{k}: {recorded.get(k)!r} in the file, {now.get(k)!r} here")
    a, b = recorded.get("distributions") or {}, now["distributions"]
    for name in sorted(set(a) | set(b)):
        if a.get(name) != b.get(name):
            w.append(f"distribution {name}: {a.get(name)} in the file, {b.get(name)} here")
    return w


def _imprinter_block() -> dict:
    from importlib import metadata
    from imprinter.api import API_VERSION
    return {"file_version": FILE_VERSION, "api": API_VERSION,
            "version": metadata.version("imprinter"), **source_identity()}


def check_source(pin: dict) -> list[str]:
    """Compare the installed imprinter code with the file's pin. Raises CODE_PIN on a different
    tree (or, for installs without a tree, a different commit); returns warnings otherwise."""
    have = source_identity()
    warns = []
    if pin.get("dirty"):
        warns.append("the file was exported from imprinter code with uncommitted changes; its "
                     f"commit {pin.get('commit')} does not identify that code")
    if have["dirty"]:
        warns.append("the installed imprinter has uncommitted changes; its commit does not "
                     "identify the code that will run")
    if pin.get("tree") and have["tree"]:
        if pin["tree"] != have["tree"]:
            raise ComponentError("CODE_PIN", f"the installed imprinter differs from the one that "
                                 f"made this file: package trees (core and bundled extensions) "
                                 f"{have['tree'][:12]} (commit {have['commit']}) installed vs "
                                 f"{pin['tree'][:12]} (commit {pin.get('commit')}) in the file. "
                                 "Check out that commit")
    elif pin.get("commit") and have["commit"]:
        if pin["commit"] != have["commit"]:
            raise ComponentError("CODE_PIN", f"installed imprinter commit {have['commit']} != "
                                 f"{pin['commit']} in the file")
    else:
        warns.append("cannot compare the installed imprinter's source with the file's pin (the "
                     "install is not a git checkout and has no direct_url.json); only its "
                     "version was checked")
    return warns


def component_refs(family: Any) -> list[str]:
    """Every component reference a family uses. Built-in aliases (``depth``) and the legacy
    aliases (``resolve.LEGACY_ALIASES``) are covered by imprinter's own pin, which includes the
    bundled extensions, and are not listed; nor is the default backbone (``Spec.backbone``
    None)."""
    from imprinter import contract, resolve
    refs: set[str] = set()
    for spec in family.arms.values():
        refs.add(spec.corpus.format or resolve.DEFAULT_FORMAT)
        if spec.backbone:                 # the default backbone is covered by imprinter's own pin
            refs.add(spec.backbone)
        for c in spec.coordinates:
            if c.extract.fn:
                refs.add(c.extract.fn)
            if c.inject:
                refs.add(c.inject)
            p = c.at_inference.parser
            if p and not (p in contract._PARSERS or p in resolve.LEGACY_ALIASES):
                refs.add(p)
    for c in family.contrasts:
        refs.add(c.stat or resolve.DEFAULT_STATISTIC)
    return sorted(refs)


def _confined(root: str, rel: str) -> str:
    """``rel`` joined under ``root``, refused if absolute or if it resolves outside ``root``."""
    if os.path.isabs(rel):
        raise ComponentError("CODE_PIN", f"{rel!r}: absolute component paths are refused")
    base = os.path.realpath(root)
    path = os.path.realpath(os.path.join(base, rel))
    if os.path.commonpath([base, path]) != base:
        raise ComponentError("CODE_PIN", f"{rel!r}: resolves outside {base}")
    return path


def code_block(family: Any, campaign_dir: str) -> dict:
    from importlib import metadata
    from imprinter import resolve
    pins = {"imprinter": metadata.version("imprinter")}
    for dist in RUNTIME_PINS:
        try:
            pins[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    local = {}
    for ref in component_refs(family):
        kind, where, _, _ = resolve.parse(ref)
        if kind == "file":
            path = _confined(campaign_dir, where)
            with open(path, "rb") as f:
                raw = f.read()                     # read once: what is hashed is what is shipped
            try:
                source = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ComponentError("COMPONENT_UNRESOLVED", f"{where}: not UTF-8: {e}") from e
            local[where] = {"sha256": hashlib.sha256(raw).hexdigest(), "source": source}
        else:
            dist, ver = resolve.distribution_of(where)
            if dist is not None:
                pins[dist] = ver
    return {"pins": pins, "local": local}


def data_files(corpus: Any) -> dict[str, str]:
    """sha256 of every .npy/.json in the pack (and the structure, if it is elsewhere)."""
    from imprinter.resolve import file_sha256
    dirs = [("pack", corpus.pack)]
    if os.path.realpath(corpus.structure) != os.path.realpath(corpus.pack):
        dirs.append(("structure", corpus.structure))
    out = {}
    for label, d in dirs:
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if os.path.isfile(p) and fn.endswith((".npy", ".json")):
                out[f"{label}/{fn}"] = "sha256:" + file_sha256(p)
    return out


def build_rows(family: Any) -> list[dict]:
    """Build every coordinate of the family; one fingerprint row each (or an error row)."""
    from imprinter import cache
    from imprinter.resolve import file_sha256
    rows = []
    for spec in family.arms.values():
        for c in spec.coordinates:
            try:
                e = cache.build(spec.corpus, c)
            except ComponentError as x:
                return rows + [{"name": c.name, "error": [x.code, x.message]}]
            rows.append({"name": c.name, "corpus": spec.corpus.name, "key": e.key,
                         "sha256": "sha256:" + file_sha256(e.values_path),
                         "stats_sha256": _stats_sha(e.path)})
    return rows


def _stats_sha(entry_path: str) -> str:
    """sha256 of the entry's stats, without ``prefix_agreement`` (which is measured later, by
    ``imprint accept``, and is not a property of the build)."""
    with open(os.path.join(entry_path, "stats.json")) as f:
        st = json.load(f)
    st.pop("prefix_agreement", None)
    return "sha256:" + hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest()


def builds_block(family: Any) -> dict:
    from imprinter import cache
    from imprinter.resolve import file_sha256
    out = {}
    for spec in family.arms.values():
        for c in spec.coordinates:
            e = cache.lookup(spec.corpus, c)
            if e is None:
                raise ComponentError("DATA_MISMATCH", f"{c.name}: no cache entry to fingerprint; "
                                     "build the family first")
            out[f"{spec.corpus.name}/{e.key}"] = {"coordinate": c.name,
                                                  "sha256": "sha256:" + file_sha256(e.values_path),
                                                  "stats_sha256": _stats_sha(e.path)}
    return out


def _step0(runs: dict) -> dict:
    return {str(s): r.curve[0][1] for s, r in runs.items() if r.curve and r.curve[0][0] == 0}


def result_block(h: Any, family_id: str) -> dict:
    from imprinter.stats.paired import read_arm
    rep = h.results(family_id)
    family, _ = h._load(family_id)
    per_seed, step0, curves = {}, {}, {}
    for name, sp in family.arms.items():
        runs = read_arm({s: h._run_dir(sp.arm_id(), s) for s in family.seeds})
        per_seed[name] = {str(s): r.final for s, r in runs.items()}
        step0[name] = _step0(runs)
        curves[name] = {str(s): _curves(h._run_dir(sp.arm_id(), s)) for s in family.seeds}
    return {"verdict": rep.verdict, "rows": [r.to_dict() for r in rep.rows],
            "per_seed": per_seed, "step0": step0, "curves": curves}


def export(campaign_path: str, family_id: str) -> dict:
    from imprinter.agent.api import Harness
    from imprinter.campaign import Campaign
    c = Campaign.load(campaign_path)
    h = Harness(c)
    family, _ = h._load(family_id)
    camp = json.loads(c.to_json())
    camp.pop("root", None)
    corpus = next(iter(family.arms.values())).corpus
    if corpus.source:
        data = {"source": corpus.source, "files": dict(corpus.source_files),
                "materialised": dict(corpus.files)}
    else:
        data = {"source": c.data_source, "files": data_files(corpus)}
    fam = family.to_dict()
    for arm in fam["arms"].values():
        _unlocate(arm["corpus"])
    _unlocate(camp["corpus"])
    return {"imprinter": _imprinter_block(),
            "experiment": {"family": fam, "campaign": camp},
            "code": code_block(family, c.dir),
            "data": data,
            "builds": builds_block(family),
            "environment": environment([h._run_dir(sp.arm_id(), s) for sp in family.arms.values()
                                        for s in family.seeds]),
            "result": result_block(h, family_id)}


def _unlocate(corpus: dict) -> None:
    """A content-addressed corpus with a source travels without this machine's paths: they are
    not part of its identity (``Corpus._unhashed``), and ``reproduce`` fetches the bytes by
    content. A private one keeps them: this machine's files are the only place its bytes are."""
    if corpus.get("files") and corpus.get("source"):
        corpus["pack"] = corpus["structure"] = ""


def _materialised(d: dict, family: Any, root: str) -> Any:
    """The data stage for an hf:// source: every distinct corpus of the family fetched (or built)
    under ``<root>/data`` and verified. Returns the family rebuilt on those corpora, with every
    arm id unchanged."""
    import dataclasses
    from imprinter import data
    from imprinter.spec import _canon, _to_jsonable
    want = d["data"]["files"]
    done: dict[str, Any] = {}
    for spec in family.arms.values():
        c = spec.corpus
        if not c.content_addressed or dict(c.source_files) != want:
            raise ComponentError("FILE_MALFORMED", f"{c.name}: an hf:// export's corpora are "
                                 "content-addressed, with source_files equal to data.files")
        k = _canon(_to_jsonable(c))
        if k not in done:
            done[k] = data.materialise(c, root=os.path.join(root, "data"))
    arms = {n: dataclasses.replace(s, corpus=done[_canon(_to_jsonable(s.corpus))])
            for n, s in family.arms.items()}
    bad = [n for n, s in arms.items() if s.arm_id() != family.arms[n].arm_id()]
    if bad:
        raise ComponentError("DATA_MISMATCH", f"arms {bad}: the materialised corpus changed the "
                             "arm id (the content-hash rule is broken)")
    return dataclasses.replace(family, arms=arms)


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def compare_start(orig: dict, new: dict, tol: float = STEP0_TOL, *,
                  arms: tuple[str, ...] = (), seed: Any = None,
                  seeds: tuple[int, ...] = ()) -> list[str]:
    """Step-0 validation loss per (arm, seed) within ``tol``. An empty claim, a missing value
    or a non-finite one is a difference. ``arms`` and ``seed`` name what the original must
    cover (every arm of the family, at its first seed)."""
    probs = []
    if not orig:
        probs.append("the file records no step-0 values")
    for a in arms:
        if seed is not None and str(seed) not in (orig.get(a) or {}):
            probs.append(f"{a}: the file has no step-0 value for seed {seed}")
    # Every (arm, seed) the family declares, not merely the keys the file happens to carry.
    # Iterating the file's own keys lets an edited export drop all but one seed and still pass
    # this stage, while the retrain's other seeds -- which may have started somewhere else
    # entirely -- are never looked at.
    for a in arms:
        for s in seeds or ():
            if str(s) not in (orig.get(a) or {}):
                probs.append(f"{a}: the file has no step-0 value for seed {s}, which the "
                             "family declares")
    for arm, seeds in orig.items():
        for s, v in seeds.items():
            nv = new.get(arm, {}).get(s)
            if nv is None:
                probs.append(f"{arm} s{s}: no step-0 value")
            elif not (_num(nv) and _num(v) and abs(nv - v) <= tol):
                probs.append(f"{arm} s{s}: step-0 {nv} vs {v} (tolerance {tol})")
    return probs


def _sd(values) -> float:
    vs = [v for v in values if _num(v)]
    if len(vs) < 2:
        return 0.0
    m = sum(vs) / len(vs)
    return math.sqrt(sum((v - m) ** 2 for v in vs) / (len(vs) - 1))


def compare_result(orig: dict, rows: list[dict], verdict: Any, *, floor_sd: float,
                   declared: tuple[str, ...] = (), arms: tuple[str, ...] = (),
                   per_seed: dict | None = None) -> tuple[list[str], list[str]]:
    """``(differences, warnings)``. A difference fails the reproduction; a warning is reported
    and does not.

    **Differences**: the verdict, and each contrast's paired mean outside a two-sample bound
    ``t(0.975, 2n-2) * max(se_observed, floor * sqrt(2/n))``, where ``se_observed`` is built
    from the two runs' own spreads. The floor stays a lower bound, so an implausibly tight
    sample cannot make the test absurd; the observed spread widens it for a genuinely noisy
    contrast. (Milestone-1 check C2 used the floor alone.)

    **Warnings**: each arm's mean final level. A retrain's absolute loss drifts by much more
    than its paired contrasts do, because training is not bit-deterministic on a GPU --
    ``train`` seeds everything but leaves TensorFloat-32 on and does not ask torch for
    deterministic kernels, so arithmetic reorders between runs. Both arms of a pair absorb that
    drift and the difference cancels it, which is the point of the paired design: on the first
    real retrain (a protein confirmation family, 2026-10-17) the contrasts matched to between
    0.0005 and 0.0065 nats while absolute levels moved up to 0.0177, roughly ten times the
    seed-noise bound.
    Failing on levels would therefore report almost every honest retrain as a failure. What a
    level still catches is a run that trained something altogether different, and the start
    stage already checks that tightly at step 0, before any training."""
    from imprinter.stats.paired import t_critical
    probs: list[str] = []
    warns: list[str] = []

    def bound(n: int, sd_o: float = 0.0, sd_n: float = 0.0) -> float:
        se = max(math.sqrt((sd_o ** 2 + sd_n ** 2) / n), floor_sd * math.sqrt(2 / n))
        return t_critical(2 * n - 2) * se

    if verdict != orig.get("verdict"):
        probs.append(f"verdict {verdict} vs {orig.get('verdict')}")
    if not orig.get("rows"):
        probs.append("the file records no contrast rows")
    have = {r["contrast"] for r in orig.get("rows", [])}
    probs += [f"{k}: declared in the family but absent from the file's rows"
              for k in declared if k not in have]
    by = {r["contrast"]: r for r in rows}
    probs += [f"{k}: declared in the family but absent from the rerun" for k in declared
              if k not in by]
    for r in orig.get("rows", []):
        k, n = r["contrast"], int(r["result"]["n"])
        if k not in by:
            if k not in declared:
                probs.append(f"{k}: missing from the rerun")
            continue
        new = by[k]["result"]
        if int(new["n"]) != n:
            probs.append(f"{k}: n {new['n']} vs {n}")
        if n < 2:
            continue
        gap = abs(new["mean"] - r["result"]["mean"]) if _num(new["mean"]) else math.nan
        b = bound(n, r["result"].get("sd") or 0.0, new.get("sd") or 0.0)
        if not (gap <= b):
            probs.append(f"{k}: mean {new['mean']} vs {r['result']['mean']}, gap {gap} > "
                         f"bound {b:.5f}")
    if per_seed is not None:
        ops = orig.get("per_seed") or {}
        for a in arms:
            o, nw = ops.get(a) or {}, per_seed.get(a) or {}
            if not o or set(o) != set(nw) or not all(_num(v) for v in (*o.values(), *nw.values())):
                probs.append(f"{a}: per-seed finals missing, different seeds or non-finite")
                continue
            n = len(o)
            gap = abs(sum(nw.values()) / n - sum(o.values()) / n)
            b = bound(n, _sd(o.values()), _sd(nw.values()))
            if n >= 2 and not (gap <= b):
                warns.append(f"{a}: mean final level differs by {gap:.5f} (bound {b:.5f}); "
                             "absolute levels drift between runs because training is not "
                             "bit-deterministic on a GPU -- the contrasts, which cancel that "
                             "drift, are the reproduction check")
    return probs, warns


@contextlib.contextmanager
def _env(**kv: str) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update(kv)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _local_files(d: dict, family: Any, root: str) -> str:
    """Write the shipped local sources, and only those, into a fresh ``<root>/code``. A source
    is accepted only if the family names it by a ``file:`` reference, its name ends in .py, it
    hashes to its own sha256 AND to the sha256 pinned in the reference. Returns the directory."""
    from imprinter import resolve
    refs = {}
    for ref in component_refs(family):
        kind, where, _, sha = resolve.parse(ref)
        if kind == "file":
            if sha is None:
                raise ComponentError("CODE_PIN", f"{ref}: a local component reference carries no "
                                     "#sha256= pin")
            refs[where] = sha
    local = d["code"]["local"]
    for key in local:
        if key not in refs or not key.endswith(".py"):
            raise ComponentError("CODE_PIN", f"code.local names {key!r}, which is not a .py file "
                                 "named by a file: reference in the family; refused")
    code_dir = os.path.join(root, "code")
    os.makedirs(code_dir)
    for where, sha in sorted(refs.items()):
        if where not in local:
            raise ComponentError("CODE_PIN", f"{where}: the family uses it but the file ships no source")
        raw = local[where]["source"].encode("utf-8")
        have = hashlib.sha256(raw).hexdigest()
        if have != local[where]["sha256"] or have != sha:
            raise ComponentError("CODE_PIN", f"{where}: shipped source sha256 {have[:12]} != the "
                                 f"{sha[:12]} pinned in the family's reference")
        p = _confined(code_dir, where)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(raw)
    return code_dir


_MALFORMED = (KeyError, TypeError, ValueError, AttributeError, IndexError, OSError)
#: What an OSError means at each stage (a path the file names cannot be used, data unreadable...).
_OSERROR_CODE = {"code": "FILE_MALFORMED", "data": "DATA_MISMATCH", "builds": "DATA_MISMATCH",
                 "start": "REPRODUCE_START", "result": "REPRODUCE_RESULT"}


def reproduce(path: str, *, root: str, through: str = "result", poll_s: float = 300,
              sleep=time.sleep) -> dict:
    if through not in STAGES:
        raise ValueError(f"through must be one of {STAGES}")
    from imprinter import resolve
    out: dict = {"file": path, "through": through, "stages": {}, "warnings": []}

    def fail(stage: str, e: Exception) -> dict:
        from imprinter.agent.api import HarnessRefusal
        if isinstance(e, HarnessRefusal):
            return {**out, "reproduced": False, "stage": stage, "code": e.code.value.upper(),
                    "error": str(e)}
        if isinstance(e, OSError):
            e = ComponentError(_OSERROR_CODE[stage], f"{type(e).__name__}: {e}")
        elif isinstance(e, _MALFORMED):
            e = ComponentError("FILE_MALFORMED", f"{type(e).__name__}: {e}")
        return {**out, "reproduced": False, "stage": stage,
                "code": getattr(e, "code", type(e).__name__), "error": str(e)}

    def ok(stage: str) -> bool:
        out["stages"][stage] = "ok"
        return stage == through

    try:
        with open(path) as f:
            d = json.load(f)
        if not isinstance(d, dict):
            raise TypeError("the file is not a JSON object")
    except (OSError, ValueError, TypeError) as e:
        return fail("code", ComponentError("FILE_MALFORMED", f"cannot read {path}: {e}"))

    # 1. code: pins first (nothing resolved, imported or built before they pass), then the
    #    imprinter source, then the local sources into a fresh <root>/code.
    try:
        version = d["imprinter"].get("file_version", 1)
        if version not in READABLE_VERSIONS:
            raise ComponentError("FILE_MALFORMED", f"file_version {version!r}: this imprinter "
                                 f"reads {list(READABLE_VERSIONS)}")
        resolve.check_pins(d["code"]["pins"])
        missing = [k for k in ("imprinter", *RUNTIME_PINS) if k not in d["code"]["pins"]]
        if missing or not (d["imprinter"].get("tree") or d["imprinter"].get("commit")):
            raise ComponentError("FILE_MALFORMED", f"a version-{version} export pins imprinter "
                                 f"(with a tree or commit), torch and numpy; missing: "
                                 f"{missing or ['imprinter.tree/commit']}")
        out["warnings"] += check_source(d["imprinter"])
        out["warnings"] += environment_warnings(d.get("environment"))
        if os.path.exists(root) and (not os.path.isdir(root) or os.listdir(root)):
            raise ComponentError("REPRODUCE_ROOT", f"--root {root} exists and is not empty; "
                                 "reproduce writes only into a fresh directory")
        os.makedirs(root, exist_ok=True)
        from imprinter.stats.family import Family
        family = Family.from_dict(d["experiment"]["family"])
        corpus = next(iter(family.arms.values())).corpus
        code_dir = _local_files(d, family, root)
    except (ComponentError, *_MALFORMED) as e:
        return fail("code", e)
    if ok("code"):
        return {**out, "reproduced": True}

    # 2. data
    try:
        src = d["data"]["source"]
        if isinstance(src, str) and src.startswith("hf://"):
            from imprinter.data import parse_source
            parse_source(src)
            family = _materialised(d, family, root)
        elif src != "private":
            raise ComponentError("DATA_SOURCE", f"source {src!r}: a data source is 'private' (this "
                                 "machine's files) or a pinned hf://datasets/<org>/<name>@<commit>")
        else:
            have = data_files(corpus)
            want = d["data"]["files"]
            bad = sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))
            if bad:
                raise ComponentError("DATA_MISMATCH", f"{len(bad)} data files differ or are missing: {bad[:5]}")
    except (ComponentError, *_MALFORMED) as e:
        return fail("data", e)
    if ok("data"):
        return {**out, "reproduced": True}

    with _env(IMPRINTER_CACHE=os.path.join(root, "cache"), **{resolve.ENV_ROOT: code_dir}):
        # 3. builds: every coordinate rebuilt into a cache that did not exist before this run
        from imprinter import cache
        try:
            if os.path.exists(os.path.join(root, "cache")) or os.path.exists(os.path.join(root, "runs")):
                raise ComponentError("REPRODUCE_ROOT", "cache/ or runs/ pre-exist under the root")
            from imprinter.agent import isolate
            # A family that names agent code is rebuilt in a child process: the result stage
            # scores in this one, and scoring refuses where agent modules were loaded.
            rows = (isolate.build_coordinates(family) if isolate.names_agent_code(family)
                    else build_rows(family))
            for r in rows:
                if "error" in r:
                    raise ComponentError(r["error"][0], r["error"][1])
                want = d["builds"].get(f"{r['corpus']}/{r['key']}")
                if want is None:
                    raise ComponentError("BUILD_KEY_MISMATCH", f"{r['name']}: cache key "
                                         f"{r['key']} is not in the file; the coordinate differs")
                if r["sha256"] != want["sha256"]:
                    raise ComponentError("BUILD_NONDETERMINISTIC", f"{r['name']}: the data matched "
                                         "but the rebuilt values differ from the file's fingerprint")
                if r["stats_sha256"] != want["stats_sha256"]:
                    raise ComponentError("BUILD_NONDETERMINISTIC", f"{r['name']}: the rebuilt "
                                         "values match but their statistics differ")
        except (ComponentError, *_MALFORMED) as e:
            return fail("builds", e)
        if ok("builds"):
            return {**out, "reproduced": True}

        # 4-5. train and score under a fresh campaign at root
        from imprinter.agent.api import HarnessRefusal
        try:
            return _train_and_compare(d, family, root, out, ok, fail, poll_s, sleep)
        except (ComponentError, HarnessRefusal, *_MALFORMED) as e:
            return fail("start" if "start" not in out["stages"] else "result", e)


def rescore(path: str, *, root: str, earlier: dict | None = None) -> dict:
    """Compare an export against a retrain that has already run under ``root``.

    ``reproduce --through result`` does two things: it retrains every arm x seed, which is
    hours of GPU, and it compares, which is arithmetic over numbers both runs have written
    down. When the comparison itself changes -- as the contrast bound did on 2026-10-18 --
    rescoring the retrain already on disk answers exactly the question a fresh
    ``reproduce`` would, without spending the hours again.

    It is not a substitute for the retrain and does not pretend to be one: ``rescored`` names
    the root whose runs it read, and the ``code``, ``data`` and ``builds`` stages are whatever
    ``earlier`` (that retrain's own output) recorded, carried forward verbatim rather than
    re-checked. Only ``start`` and ``result`` are recomputed here."""
    out: dict = {"file": path, "through": "result", "rescored": root,
                 "stages": dict((earlier or {}).get("stages") or {}),
                 "warnings": list((earlier or {}).get("warnings") or [])}

    def fail(stage: str, e: Exception) -> dict:
        from imprinter.agent.api import HarnessRefusal
        if isinstance(e, HarnessRefusal):
            return {**out, "reproduced": False, "stage": stage, "code": e.code.value.upper(),
                    "error": str(e)}
        if isinstance(e, OSError):
            e = ComponentError(_OSERROR_CODE.get(stage, "REPRODUCE_RESULT"), f"{type(e).__name__}: {e}")
        elif isinstance(e, _MALFORMED):
            e = ComponentError("FILE_MALFORMED", f"{type(e).__name__}: {e}")
        return {**out, "reproduced": False, "stage": stage,
                "code": getattr(e, "code", type(e).__name__), "error": str(e)}

    try:
        from imprinter.agent.api import Harness
        from imprinter.campaign import Campaign
        from imprinter.stats.paired import read_arm
        with open(path) as f:
            d = json.load(f)
        camp = Campaign.load(os.path.join(root, "campaign.json"))
        # reproduce writes its rerun campaign at <root>/campaign.json with root=<root>/runs.
        # Anything else is a campaign that happens to be lying there, whose runs are somewhere
        # this rescore was never pointed at.
        if os.path.realpath(camp.root) != os.path.realpath(os.path.join(root, "runs")):
            raise ComponentError("REPRODUCE_ROOT", f"{root}: its campaign.json runs out of "
                                 f"{camp.root}, not <root>/runs; a rescore reads the retrain "
                                 "reproduce left under --root, not another campaign")
        h = Harness(camp)
        done = [k for k, e in h.ledger.latest(camp.name).items() if e.status == "complete"]
        if len(done) != 1:
            raise ComponentError("REPRODUCE_RESULT", f"{root}: a rescore reads the one complete "
                                 f"family the retrain left there; found {len(done)}")
        fid = done[0]
        # The retrain on disk must BE the file's experiment. ``reproduce`` gets this for free:
        # it builds the family from the file and re-proposes it, so what it trains is the
        # file's experiment by construction. A rescore reads whatever is already there, and
        # every comparison below keys on arm names and contrast labels -- agent-chosen
        # strings, not identities -- so without this check an export describing a different
        # experiment entirely (a coordinate's width changed, say) rescores against an unrelated
        # retrain and reports REPRODUCED. The family id hashes every arm's full spec.
        from imprinter.stats.family import Family
        want = Family.from_dict(d["experiment"]["family"]).family_id()
        if want != fid:
            raise ComponentError("REPRODUCE_RESULT",
                                 f"the file describes family {want} but the retrain under "
                                 f"{root} is {fid}; a rescore compares a file with a retrain OF "
                                 "that file, and family ids hash every arm's spec")
        family, _ = h._load(fid)
        rep = h.results(fid)
        runs = {n: read_arm({s: h._run_dir(sp.arm_id(), s) for s in family.seeds})
                for n, sp in family.arms.items()}
        arms = tuple(family.arms)
        probs = compare_start(d["result"]["step0"], {n: _step0(v) for n, v in runs.items()},
                              arms=arms, seed=family.seeds[0], seeds=tuple(family.seeds))
        if probs:
            return fail("start", ComponentError("REPRODUCE_START", "; ".join(probs)))
        out["stages"]["start"] = "ok"
        now = {n: {str(s): r.final for s, r in v.items()} for n, v in runs.items()}
        probs, warns = compare_result(d["result"], [r.to_dict() for r in rep.rows], rep.verdict,
                                      floor_sd=family.floor.sd_paired,
                                      declared=tuple(c.key() for c in family.contrasts),
                                      arms=arms, per_seed=now)
        out["warnings"] += warns
        if probs:
            return fail("result", ComponentError("REPRODUCE_RESULT", "; ".join(probs)))
        out["stages"]["result"] = "ok"
        return {**out, "reproduced": True, "family_id": fid}
    except (ComponentError, OSError, *_MALFORMED) as e:
        return fail("result", e)
    except Exception as e:                                  # a HarnessRefusal from results()
        from imprinter.agent.api import HarnessRefusal
        if not isinstance(e, HarnessRefusal):
            raise
        return fail("result", e)


def _train_and_compare(d, family, root, out, ok, fail, poll_s, sleep) -> dict:
    from imprinter.agent.api import Accepted, ArmProposal, Harness, Proposal
    from imprinter.campaign import Campaign
    from imprinter.stats.paired import read_arm
    # component_root="code": the local components were restored into <root>/code (the same
    # directory the builds stage resolved against), so the rerun's campaign must point there.
    # Left empty, Campaign.dir resolves to <root> and every file: component is unresolvable.
    #
    # corpus: the campaign's own copy travels unlocated (a content-addressed corpus with a
    # source has blank paths, since its identity is its bytes). The arms were materialised onto
    # real paths above; anything that reads the CAMPAIGN's corpus rather than an arm's -- the
    # leak canary, the corpus comparison -- needs the same materialised corpus, or it refuses
    # with DATA_MISMATCH on an empty path.
    from imprinter.spec import _to_jsonable
    corpus = next(iter(family.arms.values())).corpus
    camp = dict(d["experiment"]["campaign"], root=os.path.join(root, "runs"),
                component_root="code", corpus=_to_jsonable(corpus))
    cpath = os.path.join(root, "campaign.json")
    with open(cpath, "w") as fh:
        json.dump(camp, fh, indent=1)
    h = Harness(Campaign.load(cpath))
    acc = h.propose(Proposal(family.campaign, family.hypothesis,
                             tuple(ArmProposal(n, s) for n, s in family.arms.items()),
                             family.contrasts, family.seeds, family.floor, family.parent,
                             family.notes))
    if not isinstance(acc, Accepted):
        return fail("start", ComponentError("REPRODUCE_START", f"the rerun was refused: {acc.reasons}"))
    h.run(acc.family_id)
    first = family.seeds[0]

    def finals(name: str, sp: Any) -> dict:
        return read_arm({s: h._run_dir(sp.arm_id(), s) for s in family.seeds})

    def step0_now() -> dict:
        return {n: _step0(finals(n, sp)) for n, sp in family.arms.items()}
    want0 = d["result"]["step0"]
    arms = tuple(family.arms)
    # wait for everything compare_start will read: each recorded (arm, seed) and every arm's
    # first seed. A finished or failed family stops the wait; what is still missing then fails.
    need = {(a, str(first)) for a in arms} | {(a, s) for a, ss in want0.items() for s in ss}
    while any(step0_now().get(a, {}).get(s) is None for a, s in need):
        if h.status(acc.family_id).status in ("failed", "complete"):
            break
        sleep(poll_s)
    probs = compare_start(want0, step0_now(), arms=arms, seed=first, seeds=tuple(family.seeds))
    if probs:
        return fail("start", ComponentError("REPRODUCE_START", "; ".join(probs)))
    if ok("start"):
        return {**out, "reproduced": True, "family_id": acc.family_id}
    while (st := h.status(acc.family_id).status) not in ("complete", "failed"):
        sleep(poll_s)
    if st == "failed":
        return fail("result", ComponentError("REPRODUCE_RESULT", "a rerun failed"))
    rep = h.results(acc.family_id)
    now = {n: {str(s): r.final for s, r in finals(n, sp).items()} for n, sp in family.arms.items()}
    probs, warns = compare_result(d["result"], [r.to_dict() for r in rep.rows], rep.verdict,
                                  floor_sd=family.floor.sd_paired,
                                  declared=tuple(c.key() for c in family.contrasts), arms=arms,
                                  per_seed=now)
    out["warnings"] += warns
    if probs:
        return fail("result", ComponentError("REPRODUCE_RESULT", "; ".join(probs)))
    ok("result")
    return {**out, "reproduced": True, "family_id": acc.family_id}
