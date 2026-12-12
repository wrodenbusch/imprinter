"""The alias table of imprinter's own coordinates (the extractor registry).

An extractor is a pure function ``(RecordView, **params) -> int array`` of shape ``(n,)`` or
``(n, width)``, registered with a name, a version, a default kind, a lookahead declaration and a
provenance. It is run ONCE per corpus by ``imprinter.cache`` and never inside a training process.

``n`` is the number of elements of the extractor's ``domain`` in the record: ``rec.n_tokens`` for
``token`` (the default, and what every extractor here but ``path`` uses), ``rec.n_nodes`` for
``node``, 1 for ``record``. ``domain`` is independent of ``width``: ``path`` is node x 22
because its values genuinely live on nodes, and storing them per token costs 157 GB against
4.7 GB on the corpus that forced the distinction.

    @extractor("depth", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
               provenance=Provenance.DERIVED)
    def depth(rec: RecordView) -> np.ndarray: ...

This replaces topos's one-script-per-coordinate derived packs. Each of those scripts is a
pure function of a few lines wrapped in ~100 lines of symlink plumbing (examples from topos,
named by their topos file):
    depth_rank_pack.depth_rank        depth_rank_pack.py:35-47      (plumbing: 29-32, 60-96)
    depth_parent_pack.parent_tags     depth_parent_pack.py:48-74    (plumbing: 42-45, 77-153)
    parity_id_pack.parity_ids         parity_id_pack.py:50-73       (plumbing: 37-40, 76-130)
    shuffle_depth_pack.shuffled_depths shuffle_depth_pack.py:43-53  (plumbing: 37-40, 56-100)
    py_stmtgrid_pack.record_coords    py_stmtgrid_pack.py:68-...    (plumbing: 62-65, main)
    chat_grid_pack (inline in main)   chat_grid_pack.py:60-160
    slice_levels (a column slice)     slice_levels.py:48-55
    build_py_anchor_sidecar           (tok_node substitution by node_ref)
The ``link()`` helper is copied verbatim into seven of those files (line numbers above). The
pure functions port as extractors; the plumbing is the cache. Domain-specific ones (the
Python statement grid, the chat turn coordinates) live in the bundled ``imprinter_extensions``
and are named by import path, not registered here.

A VERSION BUMP IS A SEMANTIC CHANGE. The cache key is (corpus, name, version, params); an
extractor whose output changes without a version bump will be served stale from the cache.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from imprinter.spec import Kind, Lookahead, Provenance

ExtractFn = Callable[..., Any]


@dataclass(frozen=True)
class Registered:
    name: str
    version: int
    fn: ExtractFn
    kind: Kind
    lookahead: Lookahead
    provenance: Provenance
    width: int = 1
    #: Parameter names and defaults, for the search space the agent is shown.
    params: Mapping[str, Any] = field(default_factory=dict)
    doc: str = ""
    #: What the values are indexed by: "token" (the default), "node" or "record". See
    #: ``imprinter.api.DOMAINS``; ``width`` is the independent axis.
    domain: str = "token"


_REGISTRY: dict[str, Registered] = {}


def extractor(name: str, *, version: int, kind: Kind, lookahead: Lookahead,
              provenance: Provenance, width: int = 1,
              params: Mapping[str, Any] | None = None,
              dtype: str = "int", domain: str = "token") -> Callable[[ExtractFn], ExtractFn]:
    """Register a BUILT-IN coordinate under a short alias and mark it a version-1 component.
    Outside code is never registered: a spec names it by import path (ExtractorRef.fn).
    Re-registering a name at a different version is an error at import time.

    ``domain`` says what the returned values are indexed by -- "token" (the default), "node" or
    "record" -- and is independent of ``width``. See ``imprinter.api.coordinate``."""
    from imprinter import api

    def deco(fn: ExtractFn) -> ExtractFn:
        if name in _REGISTRY and _REGISTRY[name].version != version:
            raise ValueError(f"extractor {name!r} already registered at version "
                             f"{_REGISTRY[name].version}, now {version}")
        api.coordinate(api=1, version=version, kind=kind, lookahead=lookahead,
                       provenance=provenance, width=width, dtype=dtype, domain=domain)(fn)
        _REGISTRY[name] = Registered(name, version, fn, kind, lookahead, provenance, width,
                                     dict(params or {}), (fn.__doc__ or "").strip(), domain)
        return fn
    return deco


def get(name: str) -> Registered:
    _load_builtins()
    return _REGISTRY[name]


def names() -> list[str]:
    _load_builtins()
    return sorted(_REGISTRY)


def _load_builtins() -> None:
    # Imported lazily so that ``imprinter.spec`` users never pay for numpy.
    from imprinter.extract import controls, fields, grid, reference, tree  # noqa: F401
