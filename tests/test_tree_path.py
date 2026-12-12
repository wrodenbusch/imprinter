"""``path`` and ``rank``: the tree coordinates that were signatures until round four.

``path`` is the 44-plane "full tree" arm that topos's 2-plane ``depth`` has to beat. It was a
`raise NotImplementedError`, which made **every "sequence + tree" row of topos's table
unreproducible here, on every corpus** -- a gap nobody noticed because milestone 1 only needed
the depth row.

The relationship these tests pin down is the one the whole comparison rests on: ``depth`` is
exactly ``(path >= 0).sum(axis=1)``, so depth is a scalar summary of path, and "two planes beat
forty-four" is a claim that the summary is worth more than the thing it summarises.
"""
import numpy as np
import pytest

from imprinter import extract
from imprinter.spec import ABSENT


class _Rec:
    """A RecordView's relevant fields: the per-node path table, the token->node map, and
    (for ``within``) each token's ordinal inside its node. ``r`` is the record id, which
    ``shuffled`` seeds its generator with."""

    def __init__(self, node_path, tok_node, tok_within=None, r=0):
        self.node_path = np.asarray(node_path)
        self.tok_node = np.asarray(tok_node)
        self.tok_within = None if tok_within is None else np.asarray(tok_within)
        self.n_tokens = len(self.tok_node)
        self.r = r

    @property
    def n_nodes(self):
        return len(self.node_path)

    def per_token(self, per_node):
        per_node = np.asarray(per_node)
        out = np.full((self.n_tokens,) + per_node.shape[1:], ABSENT, dtype=np.int64)
        inside = self.tok_node >= 0
        out[inside] = per_node[self.tok_node[inside]]
        return out


#: Four nodes of a 4-level tree. Node 0 is the root's first child; node 1 is deeper; node 2 is
#: deeper still; node 3 has no path at all (outside the tree).
PATHS = [[0, ABSENT, ABSENT, ABSENT],
         [0, 3, ABSENT, ABSENT],
         [0, 3, 1, ABSENT],
         [ABSENT, ABSENT, ABSENT, ABSENT]]
#: Six tokens: two on node 0, one each on 1 and 2, one on node 3, one outside the tree entirely.
TOK_NODE = [0, 0, 1, 2, 3, -1]


def test_path_is_per_level_rank_PER_NODE():
    """``path`` is ``domain="node"``: one row per node, not per token. That is what makes it
    buildable at all -- 115M nodes x 22 levels is 4.7 GB where 896M tokens x 22 is 157 GB."""
    assert extract.get("path").domain == "node"
    got = extract.get("path").fn(_Rec(PATHS, TOK_NODE), levels=4)
    assert got.shape == (4, 4)                               # four NODES, not six tokens
    assert list(got[0]) == [0, ABSENT, ABSENT, ABSENT]
    assert list(got[1]) == [0, 3, ABSENT, ABSENT]
    assert list(got[2]) == [0, 3, 1, ABSENT]
    assert list(got[3]) == [ABSENT] * 4                      # a node with no path


def test_the_gather_reproduces_what_per_token_storage_gave():
    """**The claim the whole change rests on.** Storing per node and gathering at batch time must
    give token for token what storing per token gave. ``RecordView.per_token`` is the old
    behaviour, so it is the oracle."""
    rec = _Rec(PATHS, TOK_NODE)
    per_node = extract.get("path").fn(rec, levels=4)
    want = rec.per_token(per_node)
    assert want.shape == (6, 4)
    assert list(want[0]) == list(want[1]) == [0, ABSENT, ABSENT, ABSENT]   # node 0's two tokens
    assert list(want[3]) == [0, 3, 1, ABSENT]
    assert list(want[5]) == [ABSENT] * 4                     # outside the tree: no node, no value


def test_absence_past_the_node_depth_is_kept_not_zeroed():
    """The distinction that matters on the rotary route: an absent level gets angle zero, while a
    PRESENT rank of 0 gets the presence term. Zeroing absences would make a shallow node
    indistinguishable from one whose ancestor at that level is the first sibling."""
    got = extract.get("path").fn(_Rec(PATHS, TOK_NODE), levels=4)
    assert got[0][0] == 0 and got[0][1] == ABSENT            # a real rank 0, then an absence
    assert ABSENT != 0


def test_depth_is_the_count_of_present_path_levels():
    """The identity the comparison rests on. If this drifts, 'two planes summarising
    forty-four' stops being a true description of the two arms. ``depth`` is still per token,
    so the path is gathered first to put them on the same footing."""
    rec = _Rec(PATHS, TOK_NODE)
    path = rec.per_token(extract.get("path").fn(rec, levels=4))
    depth = extract.get("depth").fn(rec)
    inside = np.asarray(TOK_NODE) >= 0
    want = (path >= 0).sum(axis=1)
    assert list(depth[inside]) == list(want[inside])
    assert depth[5] == 0          # outside the tree reads 0, a real value, not ABSENT


def test_fewer_levels_keeps_the_shallowest():
    """topos's slice_levels.py: asking for 1 or 3 levels keeps the levels nearest the root."""
    got = extract.get("path").fn(_Rec(PATHS, TOK_NODE), levels=2)
    assert got.shape == (4, 2)                               # per node
    assert list(got[2]) == [0, 3]                            # the two shallowest of [0,3,1,-]


def test_asking_for_more_levels_than_the_pack_stores_is_refused():
    with pytest.raises(ValueError, match="carries 4 levels, not 22"):
        extract.get("path").fn(_Rec(PATHS, TOK_NODE), levels=22)


def test_rank_is_the_deepest_present_level():
    """A node's own position among its siblings, which is the deepest entry of its path."""
    got = extract.get("rank").fn(_Rec(PATHS, TOK_NODE))
    assert got[0] == 0 and got[1] == 0        # node 0: path [0], own rank 0
    assert got[2] == 3                        # node 1: path [0,3], own rank 3
    assert got[3] == 1                        # node 2: path [0,3,1], own rank 1
    assert got[4] == ABSENT                   # node 3 has no path: absent, not rank 0
    assert got[5] == ABSENT                   # outside the tree


def test_the_declared_width_matches_the_default_levels():
    """``width`` is what the plane allocator multiplies by planes-per-level, so a mismatch
    between the registration and the default would mis-size every tree arm."""
    r = extract.get("path")
    assert r.width == 22 and r.params["levels"] == 22


# ---------------------------------------------------------------------------------------------
# The six further coordinates implemented in round four, and the parent derivation they share.
#
# `parent_tag`, `parity_id` and `node_ordinal(of='parent')` all need each node's parent, and no
# format imprinter ships supplies one: the dompath layout leaves `node_parent` None. It is
# derived from the path one level up, and `test_parent_derivation_matches_topos_sidecars` below
# checks that derivation against topos's own stored output rather than against my reasoning.
# ---------------------------------------------------------------------------------------------

def test_within_is_the_token_ordinal_inside_its_node():
    """The one tree coordinate that varies WITHIN a node; every other is constant across it."""
    rec = _Rec(PATHS, TOK_NODE, tok_within=[0, 1, 0, 0, 0, 0])
    got = extract.get("within").fn(rec)
    assert list(got[:5]) == [0, 1, 0, 0, 0]
    assert got[5] == ABSENT                      # outside the tree: no node to be an ordinal in


def test_within_refuses_a_pack_that_does_not_record_it():
    with pytest.raises(ValueError, match="no tok_within array"):
        extract.get("within").fn(_Rec(PATHS, TOK_NODE))


def test_constant_carries_the_shape_and_no_information():
    """The floor of the control ladder: same absence pattern as a real tree coordinate, one
    value. An arm that still wins with this attached is measuring its own machinery."""
    got = extract.get("constant").fn(_Rec(PATHS, TOK_NODE), value=7)
    assert list(got) == [7, 7, 7, 7, 7, ABSENT]


def test_node_ordinal_self_and_parent():
    rec = _Rec(PATHS, TOK_NODE)
    own = extract.get("node_ordinal").fn(rec, of="self")
    assert list(own) == [0, 0, 1, 2, 3, ABSENT]         # the node id, 0-based
    par = extract.get("node_ordinal").fn(rec, of="parent")
    # node 0 is a root (path [0]) -> ABSENT; node 1's parent is node 0; node 2's is node 1;
    # node 3 is outside the tree -> ABSENT
    assert list(par) == [ABSENT, ABSENT, 0, 1, ABSENT, ABSENT]
    with pytest.raises(ValueError, match="of must be"):
        extract.get("node_ordinal").fn(rec, of="grandparent")


def test_parity_id_makes_a_node_agree_with_its_parent_in_exactly_one_component():
    """The property the coordinate exists for. Ordinals are 1-based, 0 means 'parent is the
    root' -- topos's convention, and load-bearing because 0 must differ from node row 0."""
    rec = _Rec(PATHS, TOK_NODE)
    got = extract.get("parity_id").fn(rec)
    assert got.shape == (6, 2)
    # node 0: depth 1 (odd) -> A = parent's = 0 (root), B = own = 1
    assert list(got[0]) == [0, 1]
    # node 1: depth 2 (even) -> A = own = 2, B = parent's (node 0) = 1
    assert list(got[2]) == [2, 1]
    # node 2: depth 3 (odd) -> A = parent's (node 1) = 2, B = own = 3
    assert list(got[3]) == [2, 3]
    # node 1 and its parent node 0 agree on exactly one component
    assert sum(int(a == b) for a, b in zip(got[2], got[0])) == 1
    # node 2 and its parent node 1 likewise
    assert sum(int(a == b) for a, b in zip(got[3], got[2])) == 1
    assert list(got[4]) == [ABSENT, ABSENT]            # node 3, outside the tree
    assert list(got[5]) == [ABSENT, ABSENT]            # token outside the tree


def test_parent_tag_numbers_sibling_groups_by_first_appearance():
    """Two tokens with the same tag share a parent. Global numbering here; the per-depth
    variant restarts at each depth, which keeps the alphabet smaller."""
    rec = _Rec(PATHS, TOK_NODE)
    got = extract.get("parent_tag").fn(rec)
    assert got[0] == got[1] == 0                 # node 0's parent (the root) is the first key
    assert got[2] == 1                           # node 1's parent is node 0: a new group
    assert got[3] == 2
    assert got[4] == ABSENT and got[5] == ABSENT  # outside the tree: tag 0 is a real group


def test_parent_tag_per_depth_restarts_the_numbering():
    """Three siblings at depth 2 under two different parents, so the grouping is visible."""
    paths = [[0, ABSENT], [1, ABSENT], [0, 0], [0, 1], [1, 0]]
    rec = _Rec(paths, [0, 1, 2, 3, 4])
    glob = extract.get("parent_tag").fn(rec, per_depth=False)
    per_d = extract.get("parent_tag").fn(rec, per_depth=True)
    # globally every distinct parent gets its own number
    assert list(glob) == [0, 0, 1, 1, 2]
    # per depth, the depth-2 nodes are renumbered from 0 within their own depth
    assert list(per_d) == [0, 0, 0, 0, 1]


def test_shuffled_permutes_values_among_nodes_and_keeps_tokens_of_a_node_agreeing():
    """A control must differ from its twin in exactly ONE way. Permuting at node level keeps
    the agreement between a node's tokens; a token-level shuffle would break that too."""
    paths = [[0, ABSENT], [1, ABSENT], [2, ABSENT], [3, ABSENT], [4, ABSENT], [5, ABSENT]]
    tok_node = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    rec = _Rec(paths, tok_node, r=3)
    base = extract.get("depth").fn(rec)
    got = extract.get("shuffled").fn(rec, of="depth", seed=0)
    assert len(got) == len(tok_node)
    for i in range(0, len(tok_node), 2):          # tokens of one node still agree
        assert got[i] == got[i + 1]
    assert sorted(got.tolist()) == sorted(base.tolist())   # a permutation, same multiset
    # seeded per record, so it is deterministic and record-dependent
    assert list(got) == list(extract.get("shuffled").fn(rec, of="depth", seed=0))
    other = extract.get("shuffled").fn(_Rec(paths, tok_node, r=4), of="depth", seed=0)
    assert list(other) != list(got) or len(set(base.tolist())) == 1


def test_shuffled_leaves_out_of_tree_tokens_alone():
    rec = _Rec(PATHS, TOK_NODE, r=1)
    got = extract.get("shuffled").fn(rec, of="depth", seed=0)
    assert got[5] == ABSENT          # the token outside the tree is untouched by the permutation


def test_path_level_is_one_level_as_a_scalar():
    """A grid is a tree whose levels mean different things; this is what lets row and column
    take separate planes, separate steps and even separate sites."""
    rec = _Rec(PATHS, TOK_NODE)
    assert list(extract.get("path_level").fn(rec, level=0)) == [0, 0, 0, 0, ABSENT, ABSENT]
    assert list(extract.get("path_level").fn(rec, level=1)) == [ABSENT, ABSENT, 3, 3,
                                                                ABSENT, ABSENT]
    assert list(extract.get("path_level").fn(rec, level=2)) == [ABSENT, ABSENT, ABSENT, 1,
                                                                ABSENT, ABSENT]
    with pytest.raises(ValueError, match="does not exist"):
        extract.get("path_level").fn(rec, level=4)
    with pytest.raises(ValueError, match="must be >= 0"):
        extract.get("path_level").fn(rec, level=-1)


def test_every_tree_extractor_is_implemented_and_the_blocked_ones_are_named():
    """A register of what the platform can express. The seven that remain are blocked on
    structure fields no shipped format delivers (node_ref, node_field, record_corpus) or on an
    estimator component type -- not on anything derivable from a path."""
    import inspect
    stubs = {n for n in extract.names()
             if "raise NotImplementedError" in inspect.getsource(extract.get(n).fn)}
    assert stubs == {"anchored", "corpus_id", "estimated", "is_ref", "masked", "ref_target",
                     "slot"}, stubs


# --- the real-pack cross-check ----------------------------------------------------------------
#
# The parent derivation is the one thing here most likely to be subtly wrong, and plausible is
# not the same as correct. topos stored its own computed output beside the paths it computed
# them from, which makes exact ground truth available: each `_dparent*` / `_parityid` sidecar
# overwrites `node_path.npy` with its derived columns, aligned row-for-row with the real paths
# in `py_ast_423k_dompath`.
#
#     py_ast_423k_dompath/node_path.npy            (n, 22) the paths          -- input
#     py_ast_423k_dparent_dompath/node_path.npy    (n, 2)  (depth, tag)       -- per_depth=True
#     py_ast_423k_dparentg_dompath/node_path.npy   (n, 2)  (depth, tag)       -- per_depth=False
#     py_ast_423k_parityid_dompath/node_path.npy   (n, 3)  (A, B, depth)
#
# The suffixes are the reverse of what they look like: the manifests record `per_depth: True`
# for `_dparent` and `False` for `_dparentg`, where the 'g' is for global. Reading them the
# other way round made every record mismatch, which is how the convention got pinned down.
#
# Skipped when the packs are absent, because they are topos's local build and this repository
# does not ship them -- which is itself the gap the self-containment work exists to close.

_PACKS = "/home/will/packs"
_GROUND = {
    "paths": f"{_PACKS}/py_ast_423k_dompath/node_path.npy",
    "node_off": f"{_PACKS}/py_ast_423k_dompath/node_off.npy",
    "tag_per_depth": f"{_PACKS}/py_ast_423k_dparent_dompath/node_path.npy",
    "tag_global": f"{_PACKS}/py_ast_423k_dparentg_dompath/node_path.npy",
    "parity": f"{_PACKS}/py_ast_423k_parityid_dompath/node_path.npy",
}


def _per_node(name, paths, **kw):
    """Run an extractor so its output is per NODE: one token per node makes per_token identity."""
    n = len(paths)
    return extract.get(name).fn(_Rec(paths, np.arange(n)), **kw)


@pytest.mark.parametrize("n_records", [200])
def test_parent_derivation_matches_topos_sidecars(n_records):
    import os
    for p in _GROUND.values():
        if not os.path.exists(p):
            pytest.skip(f"topos's py_ast pack is not on this machine ({p})")
    paths_all = np.load(_GROUND["paths"], mmap_mode="r")
    node_off = np.load(_GROUND["node_off"], mmap_mode="r")
    tag_pd = np.load(_GROUND["tag_per_depth"], mmap_mode="r")
    tag_g = np.load(_GROUND["tag_global"], mmap_mode="r")
    parity = np.load(_GROUND["parity"], mmap_mode="r")

    rng = np.random.default_rng(0)
    recs = rng.choice(len(node_off) - 1, n_records, replace=False)
    nodes = 0
    for r in recs:
        a, b = int(node_off[r]), int(node_off[r + 1])
        if b <= a:
            continue
        paths = np.asarray(paths_all[a:b], np.int64)
        nodes += b - a
        assert np.array_equal(_per_node("parent_tag", paths, per_depth=True),
                              np.asarray(tag_pd[a:b, 1], np.int64)), f"record {r}: per-depth tag"
        assert np.array_equal(_per_node("parent_tag", paths, per_depth=False),
                              np.asarray(tag_g[a:b, 1], np.int64)), f"record {r}: global tag"
        assert np.array_equal(_per_node("parity_id", paths),
                              np.asarray(parity[a:b, :2], np.int64)), f"record {r}: parity"
    assert nodes > 10_000, f"only {nodes} nodes sampled; the check needs to be worth running"


def test_depth_differs_from_topos_outside_the_tree_on_purpose():
    """A documented divergence worth pinning, because it looks like a bug when first seen.

    topos stores ABSENT in its depth column for a node outside the tree; imprinter's ``depth``
    returns 0 there, and says why in its own docstring (rope_pos.py:920-939 ``_rel_angles``).
    Both are deliberate; only the sidecar comparison above has to know which is which, and it
    compares the tag and parity columns rather than depth for exactly this reason."""
    rec = _Rec(PATHS, TOK_NODE)
    depth = extract.get("depth").fn(rec)
    assert depth[4] == 0 and depth[5] == 0          # node outside the tree, token outside it
    assert ABSENT == -1 and 0 != ABSENT


def test_parent_coordinates_go_absent_on_a_leaf_only_pack_rather_than_guessing():
    """The regression that matters most here. topos's web pack has `nodes_interior: 0` -- every
    node is a text node, so no node's parent is a row in the table. The first draft of
    `parity_id` clipped the not-found marker to row 0 and returned a confident `1` for every
    node on such a pack: a plausible wrong number, which is the failure mode this project has
    already paid for twice. All three parent-derived coordinates must say ABSENT instead.

    `parent_tag` is the exception and stays useful, because it groups by the parent's PATH
    rather than by a parent row, and a path is well defined whether or not anything holds it."""
    # three leaves at depth 2 and 3, with no interior node present -- the web pack's shape
    leaves = [[0, 0, ABSENT], [0, 1, ABSENT], [1, 0, 0]]
    rec = _Rec(leaves, [0, 1, 2])

    par = extract.get("node_ordinal").fn(rec, of="parent")
    assert list(par) == [ABSENT, ABSENT, ABSENT], "no interior node is present to point at"

    pid = extract.get("parity_id").fn(rec)
    assert pid.tolist() == [[ABSENT, ABSENT]] * 3, pid.tolist()

    # and the one that still works, because a parent PATH needs no parent row
    tag = extract.get("parent_tag").fn(rec)
    assert tag[0] == tag[1] and tag[2] != tag[0], "siblings share a tag; a cousin does not"


def test_parity_id_still_reports_the_root_as_zero_when_the_parent_is_the_root():
    """depth 1 means the parent IS the root, which has no row by construction -- that is the
    one not-found case that is a real value (0) rather than an absence."""
    rec = _Rec([[0, ABSENT], [1, ABSENT]], [0, 1])
    pid = extract.get("parity_id").fn(rec)
    # depth 1 is odd -> A = parent's = 0 (the root), B = own = 1-based row
    assert list(pid[0]) == [0, 1] and list(pid[1]) == [0, 2]
