"""Tree-shaped coordinates: where a token sits in a document's declared tree.

All implemented. ``parent_tag``, ``parity_id`` and ``node_ordinal(of='parent')`` need each
node's parent, which no format imprinter ships provides -- the ``dompath`` layout carries
``tok_node``, ``tok_within``, ``node_path`` and ``node_off`` and leaves ``node_parent`` None.
It is derived instead, from the path one level up, and checked against topos's own stored
``_dparent``, ``_dparentg`` and ``_parityid`` sidecars in tests/test_tree_path.py. Every
docstring names the topos function it ports."""
from __future__ import annotations

from typing import Any

import numpy as np

from imprinter.extract import extractor
from imprinter.spec import ABSENT, Kind, Lookahead, Provenance
from imprinter.structure import RecordView


@extractor("seq", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED)
def seq(rec: RecordView) -> Any:
    """The sequence index 0..n-1. The trivial imprinter every model already has."""
    return np.arange(rec.n_tokens, dtype=np.int64)


@extractor("depth", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
           provenance=Provenance.DERIVED)
def depth(rec: RecordView) -> Any:
    """Tree depth of the token's causal node; 0 outside the tree (a real value, not ABSENT --
    rope_pos.py:920-939 ``_rel_angles`` argues why). Ports the count of non-ABSENT path
    levels used by rope_depth and depth_emb (model.py:316, rope_pos.py:937). Paths are
    truncated at the structure's ``levels`` (e.g. 22 on one source-code pack), so this is min(true depth, levels),
    exactly what topos rotated."""
    per_node = (np.asarray(rec.node_path) >= 0).sum(axis=1)
    out = rec.per_token(per_node)
    out[out == ABSENT] = 0
    return out


@extractor("path", version=1, kind=Kind.ORDINAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED, width=22, params={"levels": 22}, domain="node")
def path(rec: RecordView, levels: int = 22) -> Any:
    """Per-level sibling rank down the root path, ABSENT past the node's depth. **PER NODE**:
    shape ``(n_nodes, levels)``. The 44-plane 'full tree' coordinate (rope_graph / rope_both).
    ``levels`` < the structure's levels is topos's ``slice_levels.py`` (e.g. 3 or 1 levels):
    the shallowest levels are kept.

    This is the 44-plane arm that the 2-plane ``depth`` has to beat, and the reason the
    comparison exists: ``depth`` is ``(path >= 0).sum(axis=1)``, so it is a scalar summary of
    exactly this array. Leaving it unimplemented made every "sequence + tree" row of topos's
    table unreproducible here, on every corpus.

    **Why this one is ``domain="node"`` when its node-derived neighbours are not.** The values
    already live per node -- this function is a column slice of ``node_path`` and nothing more --
    and expanding them to tokens is what made the coordinate unbuildable: 896M tokens x 22
    levels is 157 GB, against 4.7 GB for 115M nodes, because 7.8 tokens share a node. topos
    stored it per node for exactly this reason and gathered at training time. ``depth``,
    ``rank``, ``parent_tag``, ``parity_id`` and ``node_ordinal`` are equally node-derived and
    deliberately still per token: they are width 1, so they cost 7 GB rather than 157, and
    changing a declaration changes the cache key and would invalidate entries that work.

    ABSENT past the node's depth is carried through rather than zeroed. That differs from
    ``depth``, deliberately: a depth of 0 is a real value (the root), whereas "this node has no
    ancestor at level 7" is an absence, and the rotary route gives an absent level angle zero
    while a present rank of 0 gets the presence term. Zeroing here would make a shallow node
    indistinguishable from one whose level-7 ancestor happens to be the first sibling. A token
    outside the tree has no node at all, so the gather in ``ImprintedPack.record`` gives it
    ABSENT on every level -- the same values ``rec.per_token`` produced before this change.
    """
    p = np.asarray(rec.node_path)
    if levels > p.shape[1]:
        raise ValueError(f"path: the structure carries {p.shape[1]} levels, not {levels}; "
                         "a coordinate cannot ask for levels the pack does not store")
    return p[:, :levels]


@extractor("rank", version=1, kind=Kind.ORDINAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED)
def rank(rec: RecordView) -> Any:
    """The node's own sibling rank (the deepest present level of its path). Ports
    depth_rank_pack.depth_rank's second column (depth_rank_pack.py:35-47).

    The deepest PRESENT level, which is the node's own rank among its siblings: with a path of
    ``[2, 5, 1, ABSENT, ...]`` the node is the second child of the fifth child of the third
    child of the root, and its own rank is 1. A node outside the tree is ABSENT, not 0, because
    rank 0 is a real position (the first sibling)."""
    p = np.asarray(rec.node_path)
    present = p >= 0
    deepest = present.sum(axis=1) - 1                       # -1 for a node with no path at all
    rows = np.arange(p.shape[0])
    per_node = np.where(deepest >= 0, p[rows, np.clip(deepest, 0, None)], ABSENT)
    return rec.per_token(per_node)


def _row_keys(a: Any) -> Any:
    """Each row of a 2-D int array as one opaque scalar, so rows can be compared and uniqued.
    topos's own trick (parity_id_pack._keys): view the row's bytes as a void scalar."""
    a = np.ascontiguousarray(np.asarray(a).astype(np.int16))
    return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()


def _depth_and_parent_path(rec: RecordView) -> tuple[Any, Any, Any]:
    """``(depth, parent_path, node_path)`` per node. A node's parent is its own path with the
    deepest present level dropped -- what topos computes too, as
    ``np.where(arange(L) < depth - 1, P, -1)`` in both depth_parent_pack and parity_id_pack.

    **Why this is derived rather than read.** ``RecordView.node_parent`` is None for every
    format imprinter ships: the ``dompath`` layout carries ``tok_node``, ``tok_within``,
    ``node_path`` and ``node_off``, and nothing else. The path IS the parent, one level up, so
    no extra sidecar is needed -- and the derivation is checked against topos's own stored
    output in tests/test_tree_path.py.

    Rests on the pre-order guarantee: a parent row precedes its children, which
    ``Structure.check`` verifies on a sample and which every causality argument here needs. A
    parent that opened after its child would mean these coordinates read the future.
    """
    p = np.asarray(rec.node_path, np.int64)
    depth = (p >= 0).sum(axis=1)
    par = np.where(np.arange(p.shape[1])[None, :] < (depth - 1)[:, None], p, ABSENT)
    return depth, par, p


def _parent_row(rec: RecordView) -> tuple[Any, Any]:
    """``(parent_row, depth)``: for each node, the row of its parent, or ABSENT at a root.
    The first row carrying the parent's path, which pre-order makes the parent itself."""
    depth, par, p = _depth_and_parent_path(rec)
    n = len(p)
    if n == 0:
        return np.zeros(0, np.int64), depth
    own_k, par_k = _row_keys(p), _row_keys(par)
    order = np.argsort(own_k, kind="stable")        # stable: the FIRST row with that path
    sorted_own = own_k[order]
    pos = np.clip(np.searchsorted(sorted_own, par_k), 0, n - 1)
    found = (sorted_own[pos] == par_k) & (depth > 1)
    return np.where(found, order[pos], ABSENT), depth


@extractor("parent_tag", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DERIVED, params={"per_depth": False})
def parent_tag(rec: RecordView, per_depth: bool = False) -> Any:
    """Sibling-group tag: the order of first appearance of the node's parent path within the
    record, optionally counted per depth. Ports depth_parent_pack.parent_tags
    (depth_parent_pack.py:48-74). CATEGORICAL: tag 5 and tag 6 are unrelated.

    What it is for: it names the SIBLING GROUP a token sits in without naming the group's
    identity, so "these two tokens are children of the same parent" becomes one equality test
    on a small integer. ``per_depth`` restarts the numbering at each depth, which keeps the
    alphabet small -- median 10 distinct parents per record on py_ast against 37 globally -- at
    the cost of making a tag ambiguous across depths; pair it with ``depth`` if that matters.

    Verified against topos's stored output: ``per_depth=True`` reproduces its ``_dparent``
    sidecar and ``per_depth=False`` its ``_dparentg`` (the 'g' is for global), exactly.
    ABSENT, not 0, for a node outside the tree, because tag 0 is a real sibling group.

    Unlike ``parity_id`` and ``node_ordinal(of='parent')``, this one works on a leaf-only pack:
    it groups by the parent's PATH, which is well defined whether or not any row holds that
    parent. On topos's web pack (``nodes_interior: 0``) it still separates sibling groups.
    """
    depth, par, _ = _depth_and_parent_path(rec)
    n = len(depth)
    if n == 0:
        return rec.per_token(np.zeros(0, np.int64))
    grp = depth if per_depth else np.zeros(n, np.int64)
    key = _row_keys(np.concatenate([grp[:, None], par], axis=1))
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    # Order keys by (group, first row). With per_depth the groups interleave in row order, so
    # sorting by first row alone would not leave each group's keys contiguous -- topos's note.
    order = np.lexsort((first, grp[first]))
    g = grp[first[order]]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    rank_sorted = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    rank = np.empty(len(order), np.int64)
    rank[order] = rank_sorted
    return rec.per_token(np.where(depth > 0, rank[inv.ravel()], ABSENT))


@extractor("parity_id", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DERIVED, width=2)
def parity_id(rec: RecordView) -> Any:
    """[A, B]: A = own ordinal if depth even else parent's, B the reverse, so a child equals
    its parent in exactly one group. Ports parity_id_pack.parity_ids (parity_id_pack.py:50-73)
    minus its third column, which is ``depth`` and is a separate coordinate here.

    What it is for: it makes "is this token's node the parent of that one?" readable as an
    equality on one of two small integers, without handing the model a node identity it could
    memorise. A node and its parent have opposite depth parity, so whichever component carries
    the parent's ordinal for one carries its own for the other -- they agree in exactly one
    place, and which place alternates down the tree.

    Ordinals are 1-BASED, with 0 meaning "the parent is the root". That is topos's convention
    (``local + 1``) and it is load-bearing: 0 must stay distinguishable from node row 0. A node
    outside the tree is ABSENT on both components. Verified against topos's ``_parityid``
    sidecar exactly.

    **Needs a pack whose node table contains interior nodes**, and goes ABSENT rather than
    guessing where it does not. On a leaf-only pack -- topos's web pack reports
    ``nodes_interior: 0``, every node a text node -- a node's parent is simply not a row, so
    there is no ordinal to report. The first draft of this function clipped the not-found
    marker to row 0 and returned a confident ``1`` for every node on such a pack, which is the
    silent-plausible-value failure this project has already paid for twice.
    """
    par_row, depth = _parent_row(rec)
    n = len(depth)
    local = np.arange(n, dtype=np.int64)
    own = local + 1
    rooted = depth == 1                               # parent IS the root: ordinal 0 by fiat
    found = par_row >= 0
    parent = np.where(rooted, 0, local[np.clip(par_row, 0, None)] + 1)
    even = depth % 2 == 0
    per_node = np.stack([np.where(even, own, parent), np.where(even, parent, own)], axis=1)
    # outside the tree, or a parent the pack does not carry: absent, not a plausible guess
    per_node[(depth == 0) | ~(rooted | found)] = ABSENT
    return rec.per_token(per_node)


@extractor("within", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED)
def within(rec: RecordView) -> Any:
    """The token's ordinal within its node (``tok_within``). The token-leaf planes of
    rope_leaf / rope_all (rope_pos.py docstring, 'THE TOKEN-LEAF LEVEL').

    What it is for: every other tree coordinate is constant across a node's tokens, so a model
    given only those cannot tell a node's first token from its fifth. This is the one coordinate
    that varies WITHIN a node, which is why topos spent planes on it separately.

    ABSENT outside the tree, where "which token of its node" has no referent. Already
    per-token, so unlike its neighbours here it needs no gather through ``tok_node``.
    """
    if rec.tok_within is None:
        raise ValueError("within: this structure carries no tok_within array, so a token's "
                         "ordinal inside its node is not recorded. The dompath format loads it "
                         "when the sidecar has tok_within.npy; a pack without that file cannot "
                         "serve this coordinate")
    out = np.asarray(rec.tok_within, np.int64).copy()
    out[np.asarray(rec.tok_node) < 0] = ABSENT
    return out


@extractor("node_ordinal", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.DECLARED, params={"of": "self"})
def node_ordinal(rec: RecordView, of: str = "self") -> Any:
    """The DFS ordinal of the token's node (``of='self'``) or of its parent (``of='parent'``).
    The two lookups of topos's ``tree`` arm (tree_pos.py:111-118), which share one table:
    declare both as EMBED coordinates and set ``share_table_with`` on the second.

    What it is for: a bare identity for the node, with no structure in it -- ordinal 5 and
    ordinal 6 are unrelated, which is why it is CATEGORICAL. It is the arm that asks whether a
    model gains from being able to NAME a node, and its parent through one shared table, rather
    than from knowing anything about where that node sits. Expect memorisation on a small
    corpus: the alphabet is as large as the longest record's node count.

    0-based, as topos gathers it (the row index into the node table). ABSENT outside the tree,
    and ABSENT at a root for ``of='parent'``, because a root has no parent and ordinal 0 is a
    real node.

    ``of='parent'`` needs a pack whose node table contains interior nodes. On a leaf-only pack
    -- topos's web pack reports ``nodes_interior: 0`` -- every node's parent is missing from the
    table and this returns ABSENT everywhere, which is the honest answer rather than an error:
    the arm is simply not available on that corpus.
    """
    if of not in ("self", "parent"):
        raise ValueError(f"node_ordinal: of must be 'self' or 'parent', got {of!r}")
    if of == "self":
        return np.asarray(rec.tok_node, np.int64).copy()
    par_row, _ = _parent_row(rec)
    return rec.per_token(par_row)
