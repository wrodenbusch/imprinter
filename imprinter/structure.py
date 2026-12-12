"""The declared-structure contract: what an extractor may read.

An extractor never sees raw text. It sees a ``Structure``: a record-indexed set of arrays
describing a document's declared tree (or grid, or turn structure) and the mapping from
tokens to nodes. This is the topos sidecar vocabulary, named rather than implied:

  per token (length == number of tokens in the pack)
    tok_node     node the token belongs to as an INCREMENTAL reader would know it
                 (record-local id; ABSENT outside the tree). topos: ``tok_node.npy`` in
                 ``_dompath`` sidecars, ``tok_causal.npy`` in ``_treepos_v3`` (topos_data.py:111,
                 204; the causal-vs-final distinction is tree_pos.py:33-38).
    tok_within   the token's ordinal among its node's tokens. topos: ``tok_within.npy``.
  per node (length == number of nodes; ``node_off`` gives each record's slice)
    node_parent  parent node id, ABSENT at a root            (``node_parent.npy``)
    node_depth   depth, root's children at 1                 (``node_depth.npy``)
    node_rank    rank among the parent's children            (``node_sib.npy``)
    node_path    ranks from the root's child down, ABSENT past the node's depth
                 (``node_path.npy``, shape (n, levels)) -- derivable from parent+rank but stored
                 because the per-level rotary coordinate reads it directly
    node_field   optional: which field of the parent the node fills (e.g. the pyast
                 extension's ASDL field ids, which e.g. topos's py_stmtgrid_pack.py:14-20
                 uses to find statements)
    node_ref     optional: id of the node this one refers to, ABSENT if none or if the
                 target comes later (e.g. topos's build_py_anchor_sidecar.py:30-33; a
                 grid format would build the equivalent per axis)
    node_kind    optional: small-int node type (element, text, cell, turn, block...)
  per record
    tok_off, node_off   record boundaries into the token and node arrays
    record_corpus       optional: which corpus a record came from in a mixed pack (mix4)

Two things the contract fixes that topos left to convention:

  1. ``tok_node`` is RECORD-LOCAL. topos_data.py:260-272 records a silent failure from
     rebasing it a second time ("every id negative, every token reads as outside the tree,
     the tree arm ... silently becomes the none arm"). ``Structure.check()`` asserts
     ``tok_node.max() == n_nodes - 1`` per record, as test_topos_data.py does.
  2. Node tables are in PREFIX (pre-order) order, so a parent row precedes its children.
     Every derived coordinate's causality argument rests on it (depth_parent_pack.py:20-23,
     parity_id_pack.py:26-28). ``check()`` verifies it on a sample.

Milestone 1 reads the `_dompath` layout only; `_treepos_v3` and derived parent/rank tables come later (see the M1 plan, Out of scope).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from imprinter.spec import ABSENT


@dataclass
class Structure:
    """Memory-mapped structure arrays for one corpus. Built by ``Structure.open``.

    Milestone 1 reads the ``_dompath`` layout only (tok_node, node_path, node_off,
    tok_within). ``node_parent``/``node_depth``/``node_rank`` stay None: nothing in the
    milestone reads them, and filling them would mean writing beside a topos sidecar.
    """
    root: str
    levels: int
    tok_off: Any
    node_off: Any
    tok_node: Any
    node_path: Any
    tok_within: Any | None = None
    node_parent: Any | None = None
    node_depth: Any | None = None
    node_rank: Any | None = None
    node_field: Any | None = None
    node_ref: Any | None = None
    node_kind: Any | None = None
    record_corpus: Any | None = None
    manifest: dict | None = None

    @classmethod
    def open(cls, structure_root: str, pack_root: str) -> "Structure":
        """Memory-map a ``_dompath`` sidecar; ``tok_off`` comes from the pack beside it."""
        import json
        import os

        import numpy as np

        def load(name: str, required: bool = True):
            p = os.path.join(structure_root, name + ".npy")
            if not os.path.exists(p):
                if required:
                    raise FileNotFoundError(f"{structure_root}: {name}.npy is absent. Refusing "
                                            "rather than reading a structure with no coordinates "
                                            "(topos_data.py:104-110)")
                return None
            return np.load(p, mmap_mode="r")

        if (os.path.exists(os.path.join(structure_root, "tok_causal.npy"))
                and not os.path.exists(os.path.join(structure_root, "tok_node.npy"))):
            raise NotImplementedError("the _treepos_v3 layout is out of scope for milestone 1")
        man_p = os.path.join(structure_root, "manifest.json")
        manifest = json.load(open(man_p)) if os.path.exists(man_p) else None
        node_path = load("node_path")
        return cls(root=structure_root, levels=int(node_path.shape[1]),
                   tok_off=np.load(os.path.join(pack_root, "tok_off.npy"), mmap_mode="r"),
                   node_off=load("node_off"), tok_node=load("tok_node"), node_path=node_path,
                   tok_within=load("tok_within", required=False), manifest=manifest)

    @property
    def n_records(self) -> int:
        return len(self.tok_off) - 1

    def record(self, r: int) -> "RecordView":
        import numpy as np
        a, b = int(self.tok_off[r]), int(self.tok_off[r + 1])
        na, nb = int(self.node_off[r]), int(self.node_off[r + 1])
        tw = None if self.tok_within is None else np.asarray(self.tok_within[a:b], np.int64)
        return RecordView(r=r, tok_node=np.asarray(self.tok_node[a:b], np.int64),
                          node_path=np.asarray(self.node_path[na:nb], np.int64), tok_within=tw)

    def check(self, sample: int = 300, seed: int = 0) -> list[str]:
        """Length agreement, record-local node ids, and pre-order node tables on a sample."""
        import numpy as np
        p: list[str] = []
        n_tok = int(self.tok_off[-1])
        if len(self.tok_node) != n_tok:
            p.append(f"tok_node has {len(self.tok_node)} rows, the pack {n_tok} tokens")
        if self.tok_within is not None and len(self.tok_within) != n_tok:
            p.append(f"tok_within has {len(self.tok_within)} rows, the pack {n_tok} tokens")
        if len(self.node_off) != len(self.tok_off):
            p.append(f"node_off has {len(self.node_off)} entries, tok_off {len(self.tok_off)}")
        elif int(self.node_off[-1]) != len(self.node_path):
            p.append(f"node_off ends at {int(self.node_off[-1])}, node_path has "
                     f"{len(self.node_path)} rows")
        if p:
            return p
        rng = np.random.default_rng(seed)
        for r in rng.choice(self.n_records, min(sample, self.n_records), replace=False):
            rec = self.record(int(r))
            inside = rec.tok_node[rec.tok_node >= 0]
            if len(inside) and int(inside.max()) != rec.n_nodes - 1:
                p.append(f"record {r}: tok_node max {int(inside.max())} != n_nodes-1 "
                         f"{rec.n_nodes - 1}; node ids must be record-local (topos_data.py:260-272)")
                continue
            first: dict[tuple, int] = {}
            for i, row in enumerate(rec.node_path):
                first.setdefault(tuple(row[row >= 0]), i)
            for i, row in enumerate(rec.node_path):
                parent = tuple(row[row >= 0])[:-1]
                if parent and parent in first and first[parent] > i:
                    p.append(f"record {r}: node {i} precedes its parent; tables must be pre-order")
                    break
        return p


@dataclass
class RecordView:
    """One record's slices, with node ids already local. What an extractor receives."""
    r: int
    tok_node: Any
    node_path: Any
    tok_within: Any | None = None
    node_parent: Any | None = None
    node_depth: Any | None = None
    node_rank: Any | None = None
    node_field: Any | None = None
    node_ref: Any | None = None
    node_kind: Any | None = None
    corpus: int | None = None
    #: "fields" layout: per-token arrays by name (no node table). See formats/fields.py.
    fields: dict | None = None
    #: Token count when there is no ``tok_node`` (the fields layout).
    n: int | None = None

    @property
    def n_tokens(self) -> int:
        return self.n if self.n is not None else len(self.tok_node)

    @property
    def n_nodes(self) -> int:
        return 0 if self.node_path is None else len(self.node_path)

    def per_token(self, per_node: Any) -> Any:
        """Gather a per-node array to per-token through ``tok_node``; ABSENT outside the tree.
        The single most common extractor step (tree_pos.py:106-124 does it three times)."""
        import numpy as np
        per_node = np.asarray(per_node)
        out = np.full((self.n_tokens,) + per_node.shape[1:], ABSENT, dtype=np.int64)
        inside = self.tok_node >= 0
        out[inside] = per_node[self.tok_node[inside]]
        return out

    def prefix(self, k: int) -> "RecordView":
        """The record as an incremental reader holds it after ``k`` tokens: the first ``k``
        tokens and the nodes they have reached. Pre-order makes that a leading slice of the
        node tables. The causality audit compares extractor output on this with the full
        record (depth_parent_pack.py:118-125, parity_id_pack.py:338-340). The fields layout
        simply cuts every field."""
        import dataclasses
        cutf = None if self.fields is None else {f: v[:k] for f, v in self.fields.items()}
        if self.tok_node is None:
            return dataclasses.replace(self, n=min(k, self.n_tokens), fields=cutf)
        tn = self.tok_node[:k]
        n_keep = int(tn.max()) + 1 if (tn >= 0).any() else 0
        cut = lambda a: None if a is None else a[:n_keep]  # noqa: E731
        return dataclasses.replace(
            self, tok_node=tn, node_path=cut(self.node_path),
            tok_within=None if self.tok_within is None else self.tok_within[:k],
            node_parent=cut(self.node_parent), node_depth=cut(self.node_depth),
            node_rank=cut(self.node_rank), node_field=cut(self.node_field),
            node_ref=cut(self.node_ref), node_kind=cut(self.node_kind), fields=cutf)


__all__ = ["ABSENT", "Structure", "RecordView"]
