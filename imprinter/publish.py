"""``imprint publish``: one family as one Hugging Face Hub **dataset** repo.

Contents of the staged folder (``stage``):

- ``experiment.json``: the ``imprint export`` file;
- ``README.md``: the dataset card (contrast table, verdict, seeds, predicate, the data's
  attribution and licence, the proxy note);
- ``results/contrasts.parquet``, ``results/per_seed.parquet``, ``results/curves.parquet``;
- with ``checkpoints``: ``checkpoints/<arm>/s<seed>/{model.safetensors, config.json}``
  (``imprinter.weights``; the pickled ``ckpt*.pt`` never leave this machine);
- with ``with_data``: the corpus files under ``data/``, only for a redistributable licence;
- ``manifest.json``: path, size and sha256 of every other staged file, as staged. ``push`` then
  makes a second commit that fills the card's reproduce line with the first commit's id, so the
  published README.md differs from its manifest entry in that line only.

Refusals (``ComponentError`` codes): ``PUBLISH_PUBLIC_EXISTS`` (an existing public repo: the Hub
ignores ``private=`` on an existing repo), ``PUBLISH_OTHER_FAMILY`` (the repo holds a different
family), ``PUBLISH_PICKLE`` (any pickle, or a binary that is not Parquet, safetensors or a numeric
.npy), ``PUBLISH_LEAK`` (a local absolute path, the hostname, or anything secret-shaped in staged
text), ``PUBLISH_LICENCE`` (data whose licence does not allow redistribution), ``PUBLISH_UNSCORED``
(no verdict, or the staged experiment fails ``reproduce --through code``) and ``PUBLISH_CONFIRM``
(a non-interactive push without ``yes``).

The repo is private unless ``public`` is asked for. ``push`` never flips a repo's visibility and
never deletes in a repo; authentication is huggingface_hub's own (its saved login or HF_TOKEN),
never read here. A real push is a human decision: nothing in imprinter's own plan pushes without
the user's go-ahead for that push. ``--dry-run`` stages and prints, with no network at all.

The Hub's Data Studio renders the Parquet tables of a private repo only for PRO or Team accounts;
the files are there either way. Standard library at module level; pyarrow and huggingface_hub are
imported inside functions (the ``hub`` extra)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import socket
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any

from imprinter.api import ComponentError

#: Licences under which the data may be uploaded with ``with_data``.
REDISTRIBUTABLE = {"CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "MIT", "Apache-2.0"}

_TEXT = (".md", ".json", ".yaml", ".yml", ".txt", ".py")
_PICKLE_EXT = (".pt", ".pkl", ".pickle", ".ckpt", ".bin")
_PATHS = re.compile(r"(?<![\w.])(/home/|/mnt/|/tmp/|/root/|/Users/|/var/folders/)")
#: ANY absolute filesystem path of two or more segments, not just the six prefixes above. The
#: prefix list was a list of the places paths had come from so far, and the docstring promised
#: "a local absolute path": a note or a licence attribution naming `/srv/imprinter/runs/x` or
#: `/data/lab/secrets` passed the scan it was supposed to fail.
#:
#: The lookbehind is what keeps URLs out: in ``https://hf.co/datasets/x/y`` the path's first
#: slash follows ``o``, a word character, so nothing matches -- while a bare ``/srv/x`` at a
#: word boundary does. A repo-relative path written with a leading slash is flagged too, which
#: is the right side to err on for a file about to leave the machine.
_ABS_PATH = re.compile(r"(?<![\w.~/])/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
_TOKENS = (re.compile(r"hf_[A-Za-z0-9]{30,}"), re.compile(r"sk-[A-Za-z0-9-]{20,}"),
           re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"), re.compile(r"AKIA[0-9A-Z]{16}"),
           re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"))
_SECRET_ENV = ("TOKEN", "KEY", "SECRET", "PASSWORD")


@dataclass
class Staged:
    dir: str
    family_id: str
    manifest: list[dict] = field(default_factory=list)
    card: str = ""
    warnings: list[str] = field(default_factory=list)
    hypothesis: str = ""
    family: dict = field(default_factory=dict)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _write_table(rows: list[dict], path: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _per_seed(h: Any, family: Any) -> list[dict]:
    """One row per (contrast, arm, seed): the step and value the score itself read, through the
    same readers (stats.paired), never by matching floats against a curve."""
    from imprinter.stats.paired import read_arm, read_arm_selected
    rows = []
    for c in family.contrasts:
        for arm in (c.a, c.b):
            sp = family.arms[arm]
            dirs = {s: h._run_dir(sp.arm_id(), s) for s in family.seeds}
            if c.at == "best_val":
                runs = read_arm_selected(dirs, c.metric)
            else:
                runs = read_arm(dirs, c.metric)
            for s in family.seeds:
                r = runs.get(s)
                if r is None:
                    continue
                if c.at == "best_val":
                    step, value = r.selected_step, r.final
                elif c.at == "best":
                    step, value = min(r.curve, key=lambda sv: (sv[1], sv[0]))[0], r.best
                else:
                    step, value = r.last_step, r.final
                rows.append({"contrast": c.label or c.key(), "arm": arm, "seed": s, "at": c.at,
                             "metric": c.metric, "step": step, "value": value})
    return rows


def _tables(result: dict, out: str, per_seed: list[dict]) -> None:
    rows = []
    for r in result["rows"]:
        res = r["result"]
        rows.append({"contrast": r["contrast"], "mean": res["mean"], "sd": res["sd"], "n": res["n"],
                     "wins": res["won"], "p": res["p"], "q": r["q"], "mde": r["mde"],
                     "below_resolution": r["below_resolution"], "still_moving": r["still_moving"],
                     "flags": list(r["flags"])})
    _write_table(rows, os.path.join(out, "results", "contrasts.parquet"))
    curves = []
    for arm, seeds in result["curves"].items():
        for seed, curve in seeds.items():
            for rec in curve:
                curves.append({"arm": arm, "seed": int(seed), **rec})
    _write_table(per_seed, os.path.join(out, "results", "per_seed.parquet"))
    keys = sorted({k for rec in curves for k in rec} - {"arm", "seed", "step"})
    _write_table([{"arm": c["arm"], "seed": c["seed"], "step": c["step"],
                   **{k: c.get(k) for k in keys}} for c in curves],
                 os.path.join(out, "results", "curves.parquet"))


def _copy_data(corpus: Any, out: str, *, fetch: bool) -> None:
    from imprinter import data
    from imprinter.share import data_files
    if corpus.content_addressed and not data.matches(corpus):
        if not fetch:
            raise ComponentError("DATA_SOURCE", f"{corpus.name}: the data is not on this machine "
                                 "and a dry run does not fetch; run `imprint fetch` first")
        corpus = data.materialise(corpus)
    for label in sorted(data_files(corpus)):
        base = corpus.pack if label.startswith("pack/") else corpus.structure
        dst = os.path.join(out, "data", label)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(base, label.split("/", 1)[1]), dst)


def stage(campaign_path: str, family_id: str, out: str, *, checkpoints: bool = False,
          with_data: bool = False, repo: str | None = None, fetch: bool = True) -> Staged:
    """Write everything one family's repo holds into ``out`` (absent or empty), run every gate,
    and return what would be uploaded."""
    from imprinter.agent.api import Harness
    from imprinter.campaign import Campaign
    from imprinter.share import export, reproduce
    if os.path.exists(out) and os.listdir(out):
        raise FileExistsError(f"{out}: the staging directory must be absent or empty")
    c = Campaign.load(campaign_path)
    h = Harness(c)
    family, _ = h._load(family_id)
    lic = dict(c.data_licence)
    if with_data and not (lic.get("spdx") in REDISTRIBUTABLE and lic.get("redistributable")):
        raise ComponentError("PUBLISH_LICENCE", f"the data's licence ({lic.get('spdx', 'unknown')}) "
                             f"does not allow redistribution; allowed: {sorted(REDISTRIBUTABLE)}")
    from imprinter.agent.api import HarnessRefusal
    try:
        e = export(campaign_path, family_id)
    except HarnessRefusal as r:                     # not finished, partial, refused, abandoned
        raise ComponentError("PUBLISH_UNSCORED", f"family {family_id} cannot be scored: {r}") from r
    if e["result"]["verdict"] is None:
        raise ComponentError("PUBLISH_UNSCORED", f"family {family_id} has no computed verdict")
    rep = h.results(family_id)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "experiment.json"), "w") as f:
        json.dump(e, f, indent=1)
    per_seed = _per_seed(h, family)
    _tables(e["result"], out, per_seed)
    warnings = []
    if checkpoints:
        from imprinter.weights import export_weights
        for arm, spec in family.arms.items():
            for s in family.seeds:
                export_weights(h._run_dir(spec.arm_id(), s),
                               os.path.join(out, "checkpoints", arm, f"s{s}"))
    if with_data:
        _copy_data(next(iter(family.arms.values())).corpus, out, fetch=fetch)
    elif not lic:
        warnings.append("the data's licence is unknown (campaign data_licence is empty); no data "
                        "is uploaded and the card says so")
    st = Staged(out, family_id, hypothesis=family.hypothesis.text, family=e["experiment"]["family"])
    st.card = card(e, rep, lic, family_id, family=family, campaign=c, repo=repo,
                   n_rows=max(len(per_seed), sum(len(v) for a in e["result"]["curves"].values()
                                                 for v in a.values())), assumed_lr=any(
        _header(h._run_dir(sp.arm_id(), s)).get("assumed_lr") for sp in family.arms.values()
        for s in family.seeds))
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(st.card)
    found = scan(out)
    pickles = [x for x in found if x.endswith(": pickle")]
    if pickles:
        raise ComponentError("PUBLISH_PICKLE", "; ".join(pickles))
    if found:
        raise ComponentError("PUBLISH_LEAK", "; ".join(found))
    with tempfile.TemporaryDirectory() as tmp:
        r = reproduce(os.path.join(out, "experiment.json"), root=tmp, through="code")
    if not r["reproduced"]:
        raise ComponentError("PUBLISH_UNSCORED", f"the staged experiment.json does not reproduce "
                             f"through code: {r.get('stage')}: {r.get('error')}")
    # reproduce reports a dirty working tree as a WARNING, which is right for a local check: the
    # controller re-running a retrain from an edited checkout wants to be told, not stopped. It
    # is not right for a publish. The code pin is built from HEAD's package trees, so a dirty
    # tree means the artefact about to leave this machine names a commit that does not identify
    # the code that produced it -- and the pin is the whole basis on which a stranger could
    # re-run it.
    dirty = [w for w in r.get("warnings", []) if "uncommitted changes" in w]
    if dirty:
        raise ComponentError("PUBLISH_UNPINNED",
                             "; ".join(dirty) + ". Commit or stash before publishing: a code pin "
                             "that does not identify the code is worse than none")
    for root, _, names in os.walk(out):
        for n in sorted(names):
            p = os.path.join(root, n)
            st.manifest.append({"path": os.path.relpath(p, out).replace(os.sep, "/"),
                                "size": os.path.getsize(p), "sha256": _sha256(p)})
    st.manifest.sort(key=lambda m: m["path"])
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(st.manifest, f, indent=1)
    st.warnings = warnings + ["the Hub's Data Studio renders a private repo's tables only for PRO "
                              "or Team accounts; the files are there either way"]
    return st


def _header(run_dir: str) -> dict:
    try:
        with open(os.path.join(run_dir, "train.jsonl")) as f:
            return json.loads(f.readline() or "{}").get("header") or {}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}


def _yaml_str(s: Any) -> str:
    return json.dumps("" if s is None else str(s))                   # a JSON string is valid YAML


#: The Hub's licence ids are lowercase SPDX-like ids (``cc-by-4.0``, ``mit``, ``apache-2.0``).
_HUB_LICENCE = {"CC-BY-4.0": "cc-by-4.0", "CC-BY-SA-4.0": "cc-by-sa-4.0", "CC0-1.0": "cc0-1.0",
                "MIT": "mit", "Apache-2.0": "apache-2.0"}
#: The placeholders a card carries until push fills them in.
REPO, COMMIT = "<repo>", "<commit>"


def _size_category(n: int) -> str:
    for lim, name in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"),
                      (1_000_000, "100K<n<1M")):
        if n < lim:
            return name
    return "1M<n<10M"


def _method(family: Any, campaign: Any) -> str:
    """The method paragraph, from what the family and its schedule actually did."""
    ats = {c.at for c in family.contrasts}
    metrics = sorted({c.metric for c in family.contrasts})
    sel = {"final": "at each run's last validation milestone",
           "best": "at each run's lowest value of the metric",
           "best_val": "at the step each run's validation loss selects (lowest after step 0, "
                       "earliest on a tie)"}
    read = "; ".join(f"{', '.join(sorted(c.label or c.key() for c in family.contrasts if c.at == a))}: "
                     f"read {sel.get(a, a)}" for a in sorted(ats))
    test = ("The test split is evaluated" if campaign.schedule.eval_test_records else
            "The test split is never evaluated in this campaign (eval_test_records = 0)")
    return (f"Each arm trains once per seed under one fixed schedule. Metrics: "
            f"{', '.join(metrics)}. {read}. {test}. Contrasts are paired across seeds, corrected "
            "by Benjamini-Hochberg within the family, and a contrast below the minimum detectable "
            "effect is flagged rather than claimed.")


def card(e: dict, rep: Any, lic: dict, family_id: str, *, family: Any = None, campaign: Any = None,
         repo: str | None = None, n_rows: int = 0, assumed_lr: bool = False) -> str:
    """The dataset card: YAML front matter, then the result. Every domain word comes from the
    family and the campaign; imprinter adds none of its own."""
    from imprinter.stats.score import PROXY_NOTE
    fam = e["experiment"]["family"]
    hyp = fam["hypothesis"]
    verdict = e["result"]["verdict"]
    src = e["data"].get("source", "private")
    hf_src = src if str(src).startswith("hf://") else None
    tags = ["imprinter", "imprinter-experiment", "paired-seeds"] + list(lic.get("tags", []))
    spdx = lic.get("spdx")
    hub_lic = _HUB_LICENCE.get(spdx, "other")
    y = ["---", f"license: {_yaml_str(hub_lic)}"]
    if hub_lic == "other":
        y.append(f"license_name: {_yaml_str((spdx or 'unknown').lower())}")
    y += [
         f"pretty_name: {_yaml_str('imprinter: ' + hyp['text'][:80])}",
         "tags:"] + [f"- {_yaml_str(t)}" for t in tags]
    if hf_src:
        y += ["source_datasets:", f"- {_yaml_str(hf_src[len('hf://datasets/'):].split('@')[0])}"]
    y += ["size_categories:", f"- {_size_category(n_rows)}", "configs:"]
    for name in ("contrasts", "per_seed", "curves"):
        y += [f"- config_name: {name}", f"  data_files: results/{name}.parquet"]
    y += ["imprinter:", f"  file_version: {e['imprinter']['file_version']}",
          f"  family_id: {_yaml_str(family_id)}", f"  verdict: {json.dumps(verdict)}",
          f"  data_source: {_yaml_str(src)}", f"  commit: {_yaml_str(e['imprinter'].get('commit'))}",
          "---", ""]
    b = [f"# {hyp['text']}", "",
         f"**Result:** the pre-registered predicate is **{verdict}** over {len(fam['seeds'])} paired "
         f"seeds.", "",
         "| contrast | mean Δ | sd | seeds won | q | flags |", "|---|---|---|---|---|---|"]
    for r in e["result"]["rows"]:
        res = r["result"]
        flags = [k for k in ("below_resolution", "still_moving") if r[k]] + list(r["flags"])
        b.append(f"| {r['contrast']} | {res['mean']:+.5f} | {res['sd']:.5f} | {res['won']} of "
                 f"{res['n']} | {r['q']:.4g} | {', '.join(flags) or '-'} |")
    b += ["", f"Pre-registered predicate: `{hyp['predicate']}` → {verdict}", "",
          f"Paired seeds: {', '.join(str(s) for s in fam['seeds'])}.", "",
          "## Method", "",
          _method(family, campaign) if family is not None else "", "",
          getattr(rep, "family_statement", "") or "", "",
          "## Reproduce", "",
          "```", f"imprint reproduce hf://datasets/{repo or REPO}@{COMMIT}/experiment.json --root DIR",
          "```", f"`{COMMIT}` is the commit that added experiment.json to this repo; "
          "`imprint publish` fills it in after the upload.",
          "", "## Data and licence", "",
          (lic.get("attribution") or "The data's licence is unknown; no data is included.")
          + (f" Licence: {spdx}." if spdx else ""),
          f"Data source: {src}.", "",
          "## Limitations", "", PROXY_NOTE]
    flags = list(getattr(rep, "flags", []) or [])
    if flags:
        b.append("Flags: " + ", ".join(flags) + ".")
    if assumed_lr:
        b.append("The learning rate was assumed, not smoked (assumed_lr in the run headers).")
    env = e["environment"]
    gpu = env.get("gpu")
    b += ["", "## Environment", "",
          f"imprinter {e['imprinter'].get('version')}, Python {(env.get('python') or '?').split()[0]}, "
          f"torch {env.get('distributions', {}).get('torch')}, CUDA {env.get('cuda')}, "
          f"devices: {gpu or 'CPU'}.", ""]
    return "\n".join(y + b)


def _secret_values() -> list[str]:
    return [v for k, v in os.environ.items()
            if any(s in k.upper() for s in _SECRET_ENV) and len(v) >= 8]


def _npy_ok(path: str) -> bool:
    """A numeric .npy: a real header (whatever its length) whose dtype holds no Python objects."""
    import numpy as np
    from numpy.lib import format as npf
    try:
        with open(path, "rb") as f:
            major, _ = npf.read_magic(f)
            reader = npf.read_array_header_1_0 if major == 1 else npf.read_array_header_2_0
            _, _, dtype = reader(f, max_header_size=1 << 20)
    except Exception:
        return False
    return not np.dtype(dtype).hasobject


def _binary_ok(path: str) -> bool:
    with open(path, "rb") as f:
        head = f.read(16)
    if head.startswith(b"PK\x03\x04") or (len(head) > 1 and head[0] == 0x80 and 2 <= head[1] <= 5):
        return False
    if path.endswith(".parquet"):
        with open(path, "rb") as f:
            f.seek(-4, os.SEEK_END)
            return head.startswith(b"PAR1") and f.read(4) == b"PAR1"
    if path.endswith(".safetensors"):
        return len(head) > 8 and head[8:9] == b"{"
    if path.endswith(".npy"):
        return _npy_ok(path)
    return False


_MAX_ST_HEADER = 100 << 20
_WINDOWS = re.compile(r"(?<![A-Za-z])[A-Za-z]:\\[^\\\s]")
#: Device and path forms written with single quotes evaded a double-quote-only scan.
_QUOTED_PATH = re.compile(r"""['"](/(home|mnt|tmp|root|Users)/[^'"]*)['"]""")


def _local_roots() -> list[str]:
    """Absolute directories of this machine that must not appear in published text."""
    import tempfile as _t
    import imprinter
    from imprinter.cache import cache_root
    roots = {os.path.expanduser("~"),
             os.path.dirname(os.path.dirname(os.path.abspath(imprinter.__file__))),
             sys.prefix, sys.base_prefix, _t.gettempdir()}
    roots -= {"/usr", "/usr/local", "/tmp", "/opt"}      # system prefixes: _PATHS covers /tmp/
    try:
        roots.add(os.path.abspath(cache_root()))
    except Exception:
        pass
    return sorted(r for r in roots if r and r != "/" and len(r) > 1)


def _hosts() -> list[re.Pattern]:
    names = {socket.gethostname(), socket.getfqdn()}
    fq = socket.getfqdn()
    if fq.count(".") >= 2:
        names.add(fq.split(".", 1)[1])          # the domain (a tailnet, a site) names the machine too
    return [re.compile(rf"(?<![\w-]){re.escape(h)}(?![\w-])") for h in sorted(names)
            if len(h) >= 3 and h not in ("localhost", "localhost.localdomain")]


def _strings(x: Any):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def scan(dir: str) -> list[str]:
    """Findings that stop a publish: ``"<relpath>:<line>: <kind>"`` for a local path, the hostname
    or a secret in staged text (JSON files are also scanned after decoding, as
    ``"<relpath>:json: <kind>"``, so escaping hides nothing), and ``"<relpath>: pickle"`` for
    anything executable on load or any binary that is not Parquet, safetensors or a numeric .npy.
    A secret's own text is never echoed."""
    roots = _local_roots()
    # a root counts only as a whole path (followed by /, a quote, whitespace or the end)
    root_res = [re.compile(rf"(?<![\w.]){re.escape(r)}(?=$|[/\s\"'`,;:)\]])") for r in roots]
    hosts = _hosts()
    secrets = _secret_values()

    def kinds_of(line: str) -> list[str]:
        k = []
        if (_PATHS.search(line) or _WINDOWS.search(line) or _QUOTED_PATH.search(line)
                or _ABS_PATH.search(line) or any(r.search(line) for r in root_res)):
            k.append("local path")
        if any(h.search(line) for h in hosts):
            k.append("hostname")
        if any(t.search(line) for t in _TOKENS) or any(v in line for v in secrets):
            k.append("secret")
        return k

    out = []
    for root, _, names in os.walk(dir):
        for n in sorted(names):
            p = os.path.join(root, n)
            rel = os.path.relpath(p, dir).replace(os.sep, "/")
            if n.endswith(_PICKLE_EXT):
                out.append(f"{rel}: pickle")
                continue
            if not n.endswith(_TEXT):
                if not _binary_ok(p):
                    out.append(f"{rel}: pickle")
                    continue
                if not n.endswith(".safetensors"):
                    continue
                try:                                    # its JSON header is text: scan it too
                    with open(p, "rb") as f:
                        size = int.from_bytes(f.read(8), "little")
                        if size > _MAX_ST_HEADER:
                            raise ValueError("header too large")
                        header = json.loads(f.read(size))
                except (ValueError, UnicodeDecodeError):
                    out.append(f"{rel}: pickle")
                    continue
                lines = [str(k) for k in header] + [
                    f"{k}: {v}" for k, v in sorted((header.get("__metadata__") or {}).items())]
                for i, line in enumerate(lines, 1):
                    out.extend(f"{rel}:{i}: {k}" for k in kinds_of(line))
                continue
            try:
                text = open(p, encoding="utf-8").read()
            except UnicodeDecodeError:
                out.append(f"{rel}: pickle")
                continue
            # JSON that parses is scanned decoded and only decoded. Every string a raw line
            # could hold is reachable from the decoded value (``_strings`` yields keys too) and
            # decoding only ever turns an escape into the character it stands for, so nothing
            # hides from the decoded pass -- while the raw pass reads JSON's own escapes as
            # content and calls Python source embedded in a string a Windows path, because
            # ``if order.shape[1] == k:\n`` is a letter, a colon and a backslash.
            decoded, is_json = None, n.endswith(".json")
            if is_json:
                try:
                    decoded = json.loads(text)
                except ValueError:
                    is_json = False
            if not is_json:
                for i, line in enumerate(text.splitlines(), 1):
                    out.extend(f"{rel}:{i}: {k}" for k in kinds_of(line))
            else:
                found = sorted({k for v in _strings(decoded) for k in kinds_of(v)})
                out.extend(f"{rel}:json: {k}" for k in found)
    return out


def _hf_api() -> Any:
    from huggingface_hub import HfApi
    return HfApi()


def _not_found() -> tuple[type, ...]:
    from huggingface_hub import errors
    return tuple(getattr(errors, n) for n in ("RepositoryNotFoundError",) if hasattr(errors, n))


def _entry_missing() -> tuple[type, ...]:
    from huggingface_hub import errors
    return (FileNotFoundError,) + tuple(getattr(errors, n) for n in
                                        ("EntryNotFoundError", "RemoteEntryNotFoundError")
                                        if hasattr(errors, n))


def push(staged: Staged, repo: str, *, public: bool = False, yes: bool = False,
         api: Any = None) -> dict:
    """Upload a staged folder to the dataset repo ``repo``: created private unless ``public``;
    never into an existing public repo or one holding another family; never deleting anything."""
    if not yes:
        if not sys.stdin.isatty():
            raise ComponentError("PUBLISH_CONFIRM", "a non-interactive publish needs --yes")
        for m in staged.manifest:
            print(f"{m['size']:>12}  {m['path']}")
        print(f"target: hf://datasets/{repo} ({'public' if public else 'private'})")
        if input("type the repo name to confirm: ").strip() != repo:
            raise ComponentError("PUBLISH_CONFIRM", "not confirmed")
    api = api or _hf_api()
    try:
        info = api.repo_info(repo, repo_type="dataset")
    except _not_found():
        info = None
    if info is not None:
        if info.private is False:
            raise ComponentError("PUBLISH_PUBLIC_EXISTS", f"{repo} exists and is public; publishing "
                                 "into a public repo, or making one public, is done on the Hub")
        try:
            p = api.hf_hub_download(repo_id=repo, filename="experiment.json", repo_type="dataset",
                                    revision=info.sha)
        except _entry_missing():
            p = None
        if p is not None:
            from imprinter.stats.family import Family
            try:
                with open(p) as f:
                    theirs = Family.from_dict(json.load(f)["experiment"]["family"]).family_id()
            except Exception:
                theirs = None
            if theirs != staged.family_id:      # the id, not the dict: notes and created are not hashed
                raise ComponentError("PUBLISH_OTHER_FAMILY", f"{repo} already holds "
                                     f"{'family ' + theirs if theirs else 'an unreadable experiment.json'}"
                                     f", not {staged.family_id}")
    else:
        api.create_repo(repo, repo_type="dataset", private=not public, exist_ok=True)
    now = api.repo_info(repo, repo_type="dataset")
    if bool(now.private) is not (not public):
        raise ComponentError("PUBLISH_PUBLIC_EXISTS", f"{repo}: visibility is "
                             f"{'private' if now.private else 'public'}, not what was asked "
                             "(publish never changes a repo's visibility); nothing uploaded")
    # An existing repo is pinned to the revision the other-family check read.
    parent = info.sha if info is not None else getattr(now, "sha", None)
    commit = api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=staged.dir,
                               commit_message=f"imprinter {staged.family_id}", parent_commit=parent)
    # The card's reproduce line names the commit that holds experiment.json: known only now.
    card_path = os.path.join(staged.dir, "README.md")
    with open(card_path) as f:
        text = f.read().replace(f"{REPO}@", f"{repo}@").replace(f"@{COMMIT}", f"@{commit.oid}")
    with open(card_path, "w") as f:
        f.write(text)
    try:
        card = api.upload_file(path_or_fileobj=text.encode(), path_in_repo="README.md", repo_id=repo,
                               repo_type="dataset", parent_commit=commit.oid,
                               commit_message=f"imprinter {staged.family_id}: card names commit "
                                              f"{commit.oid[:12]}")
    except Exception as e:
        raise RuntimeError(f"uploaded {repo}@{commit.oid}, but the card's reproduce line could not "
                           f"be filled in ({type(e).__name__}: {e}); the published README.md still "
                           f"reads @{COMMIT}") from e
    return {"commit": commit.oid, "url": commit.commit_url,
            "hf": f"hf://datasets/{repo}@{commit.oid}",
            "card_commit": getattr(card, "oid", None)}
