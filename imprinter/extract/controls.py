"""Controls: coordinates that keep a shape and destroy the information. Each must be paired
in its family with the coordinate it controls for (stats/family.py refuses otherwise)."""
from __future__ import annotations

from typing import Any

from imprinter.extract import extractor
from imprinter.spec import Kind, Lookahead, Provenance
from imprinter.structure import RecordView


@extractor("shuffled", version=1, kind=Kind.METRIC, lookahead=Lookahead.UNBOUNDED,
           provenance=Provenance.CONTROL, params={"of": "depth", "seed": 0})
def shuffled(rec: RecordView, of: str = "depth", seed: int = 0) -> Any:
    """``of`` with its in-tree values permuted among the record's nodes (node-level, so tokens
    of one node still agree). Ports shuffle_depth_pack.shuffled_depths
    (shuffle_depth_pack.py:43-53). Lookahead is UNBOUNDED by construction: a permutation of a
    whole record is not a prefix function, which is one more reason it is a control.

    What it is for: it separates "the coordinate's VALUES carry information" from "a coordinate
    is present at all". The shuffled twin keeps the alphabet, the absence pattern and the
    node-level structure, and destroys only which node holds which value. A gain that survives
    shuffling came from the extra parameters or from the presence signal, not from the
    structure -- and this project has twice mistaken one for the other.

    Permuting at NODE level, not token level, is the point: tokens of one node go on agreeing
    with each other, so the control differs from its twin in exactly one way. A token-level
    permutation would destroy that agreement too, which is two changes at once.

    Two deliberate departures from topos. It generalises past ``depth`` to any node-derived
    coordinate, taking each node's value from its first token -- so a node with no tokens of
    its own cannot be sampled and stays absent. And the generator is seeded per record,
    ``default_rng([seed, rec.r])``, as ``shuffled_field`` already is: topos drew from a single
    generator across a whole block, which makes a record's permutation depend on how many
    records preceded it in that build, and an extractor here sees one record at a time.
    """
    import numpy as np

    from imprinter.extract import get
    from imprinter.spec import ABSENT

    base = np.asarray(get(of).fn(rec))
    tok_node = np.asarray(rec.tok_node)
    inside = tok_node >= 0
    n_nodes = rec.n_nodes
    if n_nodes == 0 or not inside.any():
        return base.copy()

    # Each node's value, taken from its first token; tokens of one node already agree.
    per_node = np.full((n_nodes,) + base.shape[1:], ABSENT, dtype=np.int64)
    present = np.zeros(n_nodes, bool)
    tok_idx = np.flatnonzero(inside)
    nodes_in_order = tok_node[tok_idx]
    firsts = np.unique(nodes_in_order, return_index=True)[1]
    rows = nodes_in_order[firsts]
    per_node[rows] = base[tok_idx[firsts]]
    present[rows] = True

    # Permute among nodes that have a value and are in the tree (depth >= 1), as topos does.
    depth = (np.asarray(rec.node_path) >= 0).sum(axis=1)
    movable = np.flatnonzero(present & (depth > 0))
    if len(movable) > 1:
        rng = np.random.default_rng([seed, rec.r])
        per_node[movable] = per_node[movable[rng.permutation(len(movable))]]
    return rec.per_token(per_node)


@extractor("constant", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
           provenance=Provenance.CONTROL, params={"value": 0, "of": ""})
def constant(rec: RecordView, value: int = 0, of: str = "") -> Any:
    """Every in-tree token at ``value``. gen_depth_eval.py's arm (d).

    ``of`` names the coordinate this controls for and is **not used in the computation** --
    a constant does not need to know what it replaces. It exists because
    ``Family.validate`` (stats/family.py:177-185) requires every CONTROL coordinate to carry
    ``extract.params["of"]`` naming a coordinate another arm of the family holds, and refuses
    the family otherwise. Without this parameter ``constant`` could never be in a family at
    all: ``params.get("of")`` returned None, the guard's ``twin and ...`` was falsy, and the
    refusal fired unconditionally. Nothing caught it because no spec in this project's history
    had ever used ``constant`` -- it is documented in COMMON.md as the floor of the control
    ladder and was unusable for as long as that guard has existed. Found by a gate review on
    2026-10-30 that built a seven-arm family and validated it.

    What it is for: the floor of the control ladder. It carries the coordinate's SHAPE and no
    information whatever -- same planes, same parameters, same absence pattern, one value. An
    arm that beats its baseline with this attached is measuring the cost or benefit of the
    machinery itself, not of any structure, which is the first thing to rule out when a gain
    looks too good. ``shuffled`` is the next rung up: it keeps the alphabet as well.

    ABSENT outside the tree, so the absence pattern matches a real tree coordinate's exactly.
    That is what makes it a control rather than merely a constant array.
    """
    import numpy as np

    from imprinter.spec import ABSENT

    out = np.full(rec.n_tokens, ABSENT, dtype=np.int64)
    if rec.tok_node is not None:
        out[np.asarray(rec.tok_node) >= 0] = value
    else:
        out[:] = value
    return out


@extractor("random_value", version=1, kind=Kind.CATEGORICAL, lookahead=Lookahead.NONE,
           provenance=Provenance.CONTROL,
           params={"rows": 3, "seed": 0, "per": "token", "of": ""})
def random_value(rec: RecordView, rows: int = 3, seed: int = 0, per: str = "token",
                 of: str = "") -> Any:
    """A deterministic draw from ``range(rows)``, independent of the record's content.

    **Reach for ``shuffled_field`` first.** This extractor was written on 2026-10-30 to be "the
    capacity control the project lacks", on the belief that ``shuffled_field`` permutes a
    coordinate's ALPHABET and so leaves a periodic quantity correlated with the record. That is
    wrong: ``shuffled_field`` permutes the values **among the record's present token positions**
    (fields.py:70-74), which on a near-uniform cycling quantity destroys the periodicity and the
    within-step agreement and leaves only the marginal. It already is a matched-width random-key
    table, it preserves the marginal exactly, and arms of that shape had already answered the
    capacity question on chorales four times over. A gate review caught this before the round
    built on it could run.

    So the narrow thing this does that ``shuffled_field`` cannot: it draws **with replacement**
    and needs **no field to permute**. That makes it the only capacity control available for a
    coordinate that is not a field on a fields-layout corpus -- where ``shuffled`` is node-level
    and silently no-ops -- and the only one that can leave table rows the data never visits. Both
    are weaker questions than "is it the information or the parameters", so prefer
    ``shuffled_field`` whenever there is a field to shuffle, and say in the brief why you did not.

    ``of`` names the coordinate this controls for. It is **not used in the computation**; it
    exists because ``Family.validate`` refuses any CONTROL coordinate that does not carry it.

    ``per`` chooses what the draw is constant over, and the choice is not cosmetic:

    * ``"token"`` -- an independent draw per token. Matches the table size and destroys
      everything else, including the agreement between tokens of one node that every real
      node-derived coordinate has. That is two differences at once, and the reason to accept it
      here is that capacity is the question: this is the emptiest key of the right width.
    * ``"node"`` -- one draw per node, gathered to tokens. Keeps node agreement, so it differs
      from a real node coordinate in content alone. Prefer it on a tree-structured corpus.
      Falls back to ``"token"`` where there is no node table (the fields layout, as DNA and the
      chorales use), because there is nothing to be constant over.

    Prefix-stable by construction, which the causality audit checks: ``default_rng`` produces one
    deterministic stream per ``(seed, record)``, so the first *k* draws of *n* are the first *k*
    draws of any larger *n*. The value at a token never depends on how long the record is.

    ABSENT outside the tree, as ``constant`` is, so the absence pattern matches a real tree
    coordinate's exactly.
    """
    import numpy as np

    from imprinter.spec import ABSENT

    if rows < 1:
        raise ValueError(f"random_value needs rows >= 1, got {rows}")
    rng = np.random.default_rng([seed, rec.r])
    tok_node = None if rec.tok_node is None else np.asarray(rec.tok_node)

    if per == "node" and tok_node is not None and rec.n_nodes > 0:
        return rec.per_token(rng.integers(0, rows, rec.n_nodes))
    if per not in ("token", "node"):
        raise ValueError(f"random_value: per must be 'token' or 'node', got {per!r}")

    out = rng.integers(0, rows, rec.n_tokens).astype(np.int64)
    if tok_node is not None:
        out[tok_node < 0] = ABSENT
    return out


@extractor("estimated", version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE,
           provenance=Provenance.ESTIMATED, params={"of": "depth", "estimator": ""})
def estimated(rec: RecordView, of: str = "depth", estimator: str = "") -> Any:
    """``of`` as predicted from the prefix by a named estimator (a registered model run under
    ``imprinter.contract``). The spec must carry the estimator's measured accuracy or it is
    refused (Spec.validate ESTIMATOR_UNMEASURED). gen_depth_eval.py's arm (b): 17% accurate,
    7.2% worse than no coordinate."""
    raise NotImplementedError
