"""Where a corpus's bytes come from, and checking that they are the ones it names.

``hf://datasets/<org>/<name>@<40-hex commit>[/<dir>]`` is fetched from the Hugging Face Hub with
huggingface_hub, which checks only file sizes on download, so every file is re-hashed here against
its sha256 (``Corpus.source_files``). Only a full commit sha pins content: a branch, a tag or a
short sha is refused. A format with ``.build(source_root, out_dir, *, source)`` turns the fetched
files into a pack (a builder); otherwise the fetched directory holds ``pack/`` and, if separate,
``structure/``. Either way the result is checked against ``Corpus.files`` before it is used.

Authentication is huggingface_hub's own (its saved login, or HF_TOKEN); imprinter never reads,
stores or logs a token. HF_HUB_OFFLINE=1 makes a re-run offline once the snapshot is cached.
Standard library at module level."""
from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import os
import posixpath
import re
import shutil
import tempfile
from typing import Any, Mapping

from imprinter.api import ComponentError

_HF = re.compile(r"^hf://datasets/(?P<repo>[^/@\s]+/[^/@\s]+)@(?P<rev>[^/\s]+)(?:/(?P<sub>.*))?$")
_SHA = re.compile(r"[0-9a-f]{40}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _snapshot_download(*a: Any, **k: Any) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ComponentError("DATA_SOURCE", f"fetching an hf:// source needs huggingface_hub "
                             f"({e}); install imprinter[hub]") from None
    return snapshot_download(*a, **k)


def _safe_rel(k: str) -> str:
    """``k`` as a repo-relative POSIX path that cannot leave the directory it is joined to:
    not empty, not absolute, no backslash, no ``.`` or ``..`` segment (nor an empty one)."""
    if not isinstance(k, str) or not k or k.startswith("/") or "\\" in k \
            or any(seg in ("", ".", "..") for seg in k.split("/")):
        raise ComponentError("DATA_SOURCE", f"{k!r}: a data path is relative, with no '.', '..' "
                             "or empty segment and no backslash")
    return k


def parse_source(source: str) -> tuple[str, str, str]:
    m = _HF.match(source or "")
    if not m:
        raise ComponentError("DATA_SOURCE", f"{source!r}: a data source is "
                             "hf://datasets/<org>/<name>@<40-hex commit>[/<dir>]")
    bad = [seg for seg in m["repo"].split("/") if not _NAME.fullmatch(seg)]
    if bad:
        raise ComponentError("DATA_SOURCE", f"{source!r}: {bad[0]!r} is not a repo name "
                             "([A-Za-z0-9][A-Za-z0-9._-]*, and not '.' or '..')")
    if not _SHA.fullmatch(m["rev"]):
        raise ComponentError("DATA_SOURCE", f"{source!r}: {m['rev']!r} is not a full 40-hex commit; "
                             "a branch, tag or short sha does not pin content")
    sub = (m["sub"] or "").rstrip("/")
    if sub:
        _safe_rel(sub)
    return m["repo"], m["rev"], sub


def data_id(files: Mapping[str, str]) -> str:
    """The content id of a set of fingerprints: sha256 of the sorted (label, sha256) pairs."""
    return hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()


def fetch_hf(source: str, files: Mapping[str, str]) -> str:
    """Download exactly ``files`` (repo-relative paths) of ``source`` and check every sha256.
    Returns the local directory the keys are relative to (inside huggingface_hub's snapshot:
    read it, never write it)."""
    from imprinter.resolve import file_sha256
    repo, rev, sub = parse_source(source)
    if not files:
        raise ComponentError("DATA_SOURCE", f"{source}: no fingerprinted files; nothing to fetch")
    for k in files:
        _safe_rel(k)
    snap = _snapshot_download(repo, repo_type="dataset", revision=rev,
                              allow_patterns=[glob.escape(posixpath.join(sub, k) if sub else k)
                                              for k in files])
    root = os.path.join(snap, sub) if sub else snap
    bad = [k for k, want in sorted(files.items())
           if not os.path.isfile(os.path.join(root, k))
           or "sha256:" + file_sha256(os.path.join(root, k)) != want]
    if bad:
        raise ComponentError("DATA_MISMATCH", f"{source}: {len(bad)} fetched files are missing or "
                             f"differ from their sha256: {bad[:5]}")
    return root


def matches(corpus: Any) -> bool:
    """Whether the bytes at the corpus's local paths are exactly ``corpus.files``."""
    from imprinter.share import data_files
    try:
        return data_files(corpus) == dict(corpus.files)
    except OSError:
        return False


def _link_or_copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        # link the bytes, not the entry: a Hub snapshot entry is a relative symlink into
        # ../../blobs, and a hard link to the symlink itself would dangle once moved
        os.link(os.path.realpath(src), dst)
    except OSError:                                     # another filesystem (EXDEV), or no links
        shutil.copy2(src, dst)


def _install(tmp: str, out: str, located: Any) -> Any:
    """Verify the corpus ``located`` at ``tmp``, then move ``tmp`` to ``out`` -- only if ``out``
    is absent. An ``out`` that already matches (another process got there first) is kept and
    ``tmp`` discarded; a matching ``out`` is never deleted."""
    def at(d: str) -> Any:
        return dataclasses.replace(located, pack=located.pack.replace(out, d, 1),
                                   structure=located.structure.replace(out, d, 1))
    try:
        if not matches(at(tmp)):
            raise ComponentError("DATA_MISMATCH", f"{located.name}: the fetched or built bytes "
                                 f"differ from the corpus's files ({tmp})")
        try:
            os.rename(tmp, out)
        except OSError:
            if not matches(located):
                raise ComponentError("DATA_MISMATCH", f"{located.name}: {out} already exists and "
                                     "holds other bytes than the corpus's files; remove it and "
                                     "fetch again") from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return located


#: A build killed outright (SIGKILL, a reboot) cannot clean up after itself, so its staging
#: directory is left behind. Sweep stale ones when materialise next runs: they are named by us,
#: never read after the build, and an hour is far longer than any build here takes.
_STALE_S = 3600


def _sweep(root: str) -> None:
    import time
    for n in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if not (n.endswith(".tmp") or n.endswith(".src")):
            continue
        p = os.path.join(root, n)
        try:
            if time.time() - os.path.getmtime(p) > _STALE_S:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def materialise(corpus: Any, root: str | None = None) -> Any:
    """The corpus with its bytes verified on this machine: the same corpus (same ids), with
    ``pack`` and ``structure`` pointing at local copies that match ``files``. Bytes already at the
    corpus's paths are used as they are. Otherwise ``source`` is fetched into
    ``<root>/<data id>/`` (``root`` defaults to ``<IMPRINTER_CACHE>/data``): built there when the
    format has a builder, else the verified files hard-linked (or copied) out of the Hub
    snapshot, which stays read-only. Bytes are verified before they are installed."""
    from imprinter import resolve
    if not corpus.content_addressed or matches(corpus):
        return corpus
    if not corpus.source:
        raise ComponentError("DATA_MISMATCH", f"{corpus.name}: the bytes at {corpus.pack} differ "
                             "from the corpus's files and it names no source to fetch them from")
    if root is None:
        from imprinter.cache import cache_root
        root = os.path.join(cache_root(), "data")
    _sweep(root)
    out = os.path.join(root, data_id(corpus.files)[:16])
    build = getattr(resolve.format_of(corpus).obj, "build", None)
    if callable(build):
        c = dataclasses.replace(corpus, pack=out, structure=out)
    else:
        st = "structure" if any(k.startswith("structure/") for k in corpus.files) else "pack"
        c = dataclasses.replace(corpus, pack=os.path.join(out, "pack"),
                                structure=os.path.join(out, st))
    if matches(c):                                      # fetched or built here before
        return c
    src = fetch_hf(corpus.source, corpus.source_files)
    os.makedirs(root, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=os.path.basename(out) + ".", suffix=".tmp", dir=root)
    try:
        if callable(build):
            os.rmdir(tmp)                               # a builder writes a fresh directory
            # The snapshot may hold files an earlier, broader download left there; the builder
            # reads a staging tree of the verified files only.
            stage = tempfile.mkdtemp(prefix=os.path.basename(out) + ".", suffix=".src", dir=root)
            try:
                for k in sorted(corpus.source_files):
                    _link_or_copy(os.path.join(src, k), os.path.join(stage, k))
                build(stage, tmp, source=corpus.source)
            finally:
                shutil.rmtree(stage, ignore_errors=True)
        else:
            for k in sorted(corpus.source_files):
                _link_or_copy(os.path.join(src, k), os.path.join(tmp, k))
        os.chmod(tmp, 0o755)                            # mkdtemp makes it 0o700
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return _install(tmp, out, c)
