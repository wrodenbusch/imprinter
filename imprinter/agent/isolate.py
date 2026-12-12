"""Agent code never runs in the harness process. A family that names any ``file:`` component
(an agent-written coordinate, injection, format, backbone or statistic) is built, and its leak
canary measured, by ``python -m imprinter.agent.isolate`` in a child process; the parent gets
back plain JSON. Scoring refuses SCORER_CONTAMINATED when agent modules are loaded in its
process (stats.score), so a long-lived driver that proposed in-process could never score: this
keeps the proposing process clean. Built-in and installed-distribution components still build
in-process, as before.

The child is not a sandbox: it runs as the same user, with the same filesystem. Its job is to
keep agent modules out of the scorer's interpreter, not to contain a hostile agent (the trust
model is tamper evidence plus an independent retrain; DESIGN.md)."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from typing import Any


def spec_refs(spec: Any) -> list[str]:
    """Every component reference one spec names: format, backbone, and per coordinate its
    extractor, injection and streaming parser. The one list every check uses, so a new kind of
    reference cannot be missed by one of them."""
    refs = [spec.corpus.format, spec.backbone]
    for c in spec.coordinates:
        refs += [c.extract.fn, c.inject, c.at_inference.parser]
    return [r for r in refs if r]


def names_agent_code(family: Any) -> bool:
    """Whether any component the family names is a local ``file:`` reference."""
    refs = [c.stat for c in family.contrasts if c.stat]
    for spec in family.arms.values():
        refs += spec_refs(spec)
    return any(r.startswith("file:") for r in refs)


#: A child that has not finished in this long is killed (a component that hangs must not hang
#: propose forever). Building every coordinate of a large corpus takes minutes, not hours.
TIMEOUT_S = 2 * 3600


def _call(mode: str, payload: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
        with open(src, "w") as f:
            json.dump(payload, f)
        # Popen, not subprocess.run: callers (and tests) stub run() to fake the job queue. The
        # result comes back in a file, so whatever a component prints cannot corrupt it.
        p = subprocess.Popen([sys.executable, "-m", "imprinter.agent.isolate", mode, src, dst],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env=os.environ.copy())
        try:
            out, err = p.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            raise RuntimeError(f"the isolated {mode} process did not finish in {TIMEOUT_S} s") from None
        if p.returncode != 0 or not os.path.exists(dst):
            tail = (err or out).strip().splitlines()[-5:]
            raise RuntimeError(f"the isolated {mode} process failed (exit {p.returncode}): "
                               + " | ".join(tail))
        with open(dst) as f:
            return json.load(f)


def build_family(campaign: Any, family: Any, *, canary: bool) -> dict:
    """In a child process: build every arm, then (if asked and the build is clean) run the leak
    canary. Returns {"findings": {arm: [Finding dict]}, "errors": [[code, arm, message]],
    "canary": {"leaks": [...], "record": {...}}}."""
    return _call("build", {"campaign": json.loads(campaign.to_json()), "dir": campaign.dir,
                           "family": family.to_dict(), "canary": canary})


def build_coordinates(family: Any) -> list[dict]:
    """In a child process: build every coordinate of the family (under the caller's
    IMPRINTER_CACHE and component root) and return share.build_rows' fingerprints."""
    return _call("coordinates", {"family": family.to_dict()})["rows"]


def components(rel_paths: list[str], root: str) -> list[dict]:
    """In a child process: the decorated objects in each local component file."""
    return _call("components", {"paths": rel_paths, "root": root})["components"]


# --------------------------------------------------------------------------- the child
def _campaign(d: dict, dir_: str) -> Any:
    from imprinter.campaign import Campaign
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "campaign.json")
        with open(p, "w") as f:
            json.dump(d, f)
        c = Campaign.load(p)
    return dataclasses.replace(c, dir=dir_)


def _build(payload: dict) -> dict:
    from imprinter import resolve
    from imprinter.api import ComponentError
    from imprinter.stats.family import Family
    from imprinter.verbs.build import build as build_arm
    if payload["dir"]:
        os.environ[resolve.ENV_ROOT] = payload["dir"]
    campaign = _campaign(payload["campaign"], payload["dir"])
    family = Family.from_dict(payload["family"])
    findings, errors = {}, []
    for name, spec in family.arms.items():
        try:
            findings[name] = [dataclasses.asdict(f) for f in build_arm(spec)]
        except ComponentError as e:
            findings[name] = []
            errors.append([e.code.lower(), name, e.message])
        except FileNotFoundError as e:
            findings[name] = []
            errors.append(["cache_missing", name, f"build failed: {type(e).__name__}: {e}"])
        except Exception as e:
            findings[name] = []
            errors.append(["spec_invalid", name, f"build failed: {type(e).__name__}: {e}"])
    for c in family.contrasts:                  # a file: statistic is resolved here, not in the parent
        if (c.stat or "").startswith("file:"):
            try:
                resolve.statistic_of(c)
            except ComponentError as e:
                errors.append([e.code.lower(), c.key(), e.message])
    out: dict = {"findings": findings, "errors": errors, "canary": None}
    clean = not errors and not any(f["level"] == "error" for fs in findings.values() for f in fs)
    if payload["canary"] and clean:
        from imprinter.agent import canary
        try:
            leaks, record = canary.check(campaign, family)
        except Exception as e:                  # e.g. the reference coordinate cannot be built
            errors.append(["spec_invalid", "leak canary", f"could not be measured: "
                           f"{type(e).__name__}: {e}"])
        else:
            out["canary"] = {"leaks": leaks, "record": record}
    return out


def _coordinates(payload: dict) -> dict:
    from imprinter.share import build_rows
    from imprinter.stats.family import Family
    return {"rows": build_rows(Family.from_dict(payload["family"]))}


def _components(payload: dict) -> dict:
    from imprinter import resolve
    from imprinter.api import ComponentError
    from imprinter.api import meta as cmeta
    os.environ[resolve.ENV_ROOT] = payload["root"]
    out = []
    for rel in payload["paths"]:
        try:
            mod, _, sha = resolve._import_file(rel, None)
        except ComponentError as e:
            out.append({"ref": f"file:{rel}", "error": e.message})
            continue
        for name in sorted(vars(mod)):
            m = cmeta(getattr(mod, name))
            if m is not None:
                out.append({"ref": f"file:{rel}:{name}#sha256={sha}", "role": m["role"],
                            "version": m["version"]})
    return {"components": out}


if __name__ == "__main__":
    mode, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(src) as f:
        payload = json.load(f)
    result = {"build": _build, "components": _components, "coordinates": _coordinates}[mode](payload)
    with open(dst + ".tmp", "w") as f:
        json.dump(result, f)
    os.replace(dst + ".tmp", dst)
