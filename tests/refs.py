"""Shared test fixtures: paths to the read-only topos oracle, a tiny synthetic corpus in the
_dompath layout, and spec builders for it."""
import json
import os
import sys

import numpy as np

from imprinter.spec import (Coordinate, Corpus, ExtractorRef, Geometry, InferenceMode,
                            InferenceRule, Kind, Provenance, RotaryAllocation, Schedule, Site,
                            Spec)

# Local oracles and corpora, none of them in this repo. Each test that needs one is marked
# so it SKIPS when the path is absent -- which is the default for anyone but the original
# machine. Point these at your own copies to run those tests:
#
#   IMPRINTER_TEST_TOPOS      the topos release tree (the reference implementation)
#   IMPRINTER_TEST_PY_PACK    the Python AST pack, and _STRUCT its dompath sidecar
#   IMPRINTER_TEST_TOPOS_RUNS topos's own run logs, read-only, for the milestone comparison
#   IMPRINTER_TEST_CATH_PACK  the CATH 4.2 pack built by imprinter_extensions.cath
TOPOS = os.environ.get("IMPRINTER_TEST_TOPOS", "/home/will/topos-release")
PY_PACK = os.environ.get("IMPRINTER_TEST_PY_PACK", "/home/will/packs/py_ast_423k")
PY_STRUCT = os.environ.get("IMPRINTER_TEST_PY_STRUCT", "/home/will/packs/py_ast_423k_dompath")
TOPOS_RUNS = os.environ.get("IMPRINTER_TEST_TOPOS_RUNS", "/mnt/ai/topos-runs/py")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M1 = os.path.join(REPO, "campaigns", "m1-py-depth")


def topos_modules():
    """topos-release's model, rope_pos and topos_data, imported read-only."""
    if TOPOS not in sys.path:
        sys.path.insert(0, TOPOS)
    import model
    import rope_pos
    import topos_data
    return model, rope_pos, topos_data


#: Four nodes per record in pre-order: a, a.0, b, b.0 (depths 1, 2, 1, 2).
_PATHS = np.array([[0, -1, -1, -1], [0, 0, -1, -1], [1, -1, -1, -1], [1, 0, -1, -1]], np.int16)


def make_synthetic(root, n_records: int = 40, vocab: int = 64, block: int = 32,
                   seed: int = 0) -> Corpus:
    """A pack + _dompath sidecar small enough to train on CPU in seconds. Every record opens
    with one framing token outside the tree (tok_node -1), then walks nodes 0..3 in order."""
    rng = np.random.default_rng(seed)
    pack, struct = os.path.join(root, "pack"), os.path.join(root, "pack_dompath")
    os.makedirs(pack)
    os.makedirs(struct)
    toks, tok_node, tok_within, node_path = [], [], [], []
    tok_off, node_off = [0], [0]
    for _ in range(n_records):
        n = int(rng.integers(6, block + 1))
        toks.append(rng.integers(1, vocab, n))
        ids = np.sort(rng.integers(0, 4, n - 1))
        ids[-1] = 3
        tn = np.concatenate([[-1], ids])
        w = np.full(n, -1, np.int64)
        for i in range(1, n):
            w[i] = w[i - 1] + 1 if tn[i] == tn[i - 1] else 0
        tok_node.append(tn)
        tok_within.append(w)
        node_path.append(_PATHS)
        tok_off.append(tok_off[-1] + n)
        node_off.append(node_off[-1] + 4)
    np.save(os.path.join(pack, "tokens.npy"), np.concatenate(toks).astype(np.int32))
    np.save(os.path.join(pack, "tok_off.npy"), np.array(tok_off, np.int64))
    json.dump({"block_size": block, "vocab_size": vocab, "eot": 0, "n_train": 30, "n_val": 6,
               "n_test": n_records - 36}, open(os.path.join(pack, "meta.json"), "w"))
    np.save(os.path.join(struct, "tok_node.npy"), np.concatenate(tok_node).astype(np.int32))
    np.save(os.path.join(struct, "tok_within.npy"), np.concatenate(tok_within).astype(np.int16))
    np.save(os.path.join(struct, "node_path.npy"), np.concatenate(node_path).astype(np.int16))
    np.save(os.path.join(struct, "node_off.npy"), np.array(node_off, np.int64))
    json.dump({"levels": 4, "absent": -1}, open(os.path.join(struct, "manifest.json"), "w"))
    return Corpus("synth", pack, struct, "synthetic", block, vocab, 0)


GEOM = Geometry(2, 2, 32)            # head_dim 16 -> 8 planes
SCHED = Schedule(records_per_step=8, token_budget=256, max_iters=4, learning_rate=1e-3,
                 min_lr=1e-4, warmup_iters=1, lr_decay_iters=4, eval_interval=2, eval_records=6,
                 lr_smoked=True, compile=False, micro_batch=2)


def seq_coord(planes: int = 4) -> Coordinate:
    return Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes, spectrum="geometric", presence=False, learned=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_PREFIX, parser="identity"))


def depth_coord(planes: int = 2) -> Coordinate:
    return Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes, presence=False), Provenance.DERIVED,
                      InferenceRule(InferenceMode.FROM_SOURCE), range=5)


def synth_spec(corpus: Corpus, *coords: Coordinate) -> Spec:
    return Spec(corpus, GEOM, SCHED, tuple(coords), name="synth")


CATH_PACK = os.environ.get("IMPRINTER_TEST_CATH_PACK", "/mnt/ai/packs/cath42_v2")


def cath_corpus() -> Corpus:
    meta = json.load(open(os.path.join(CATH_PACK, "meta.json")))
    return Corpus("cath42", CATH_PACK, CATH_PACK, "residues", int(meta["block_size"]),
                  int(meta["vocab_size"]), int(meta["eot"]), format="imprinter_extensions.cath:cath_pack")


def make_fields(root, n_records: int = 40, vocab: int = 21, block: int = 32, seed: int = 0) -> Corpus:
    """A synthetic "fields" pack (shaped like the cath extension's, with seven fields): residues
    as tokens and every CATH field beside them. ``burial`` equals the token itself, so with shift
    1 it names the next token exactly (a lookup test). Every fourth residue is unresolved (NaN
    floats, -1 integers)."""
    rng = np.random.default_rng(seed)
    pack = os.path.join(root, "fields_pack")
    os.makedirs(pack)
    toks, off = [], [0]
    for _ in range(n_records):
        n = int(rng.integers(6, block + 1))
        toks.append(rng.integers(0, vocab - 1, n))
        off.append(off[-1] + n)
    t = np.concatenate(toks).astype(np.int16)
    n_tok = len(t)
    unres = (np.arange(n_tok) % 4) == 3
    coords = rng.normal(0, 10, (n_tok, 3)).astype(np.float32)
    coords[unres] = np.nan
    dih = rng.uniform(-np.pi, np.pi, (n_tok, 2)).astype(np.float32)
    dih[unres] = np.nan
    burial = t.astype(np.float32)
    sse_class = rng.integers(0, 3, n_tok).astype(np.int8)
    sse_class[unres] = -1
    sse_elem = rng.integers(0, 5, n_tok).astype(np.int32)
    sse_elem[unres] = -1
    sse_off = rng.integers(0, 9, n_tok).astype(np.int32)
    sse_off[unres] = -1
    for name, arr in (("tokens", t), ("tok_off", np.array(off, np.int64)), ("coords", coords),
                      ("dihedral", dih), ("burial", burial), ("sse_class", sse_class),
                      ("sse_elem", sse_elem), ("sse_off", sse_off), ("resolved", ~unres)):
        np.save(os.path.join(pack, f"{name}.npy"), arr)
    json.dump({"block_size": block, "vocab_size": vocab, "eot": vocab - 1, "n_train": 30,
               "n_val": 6, "n_test": n_records - 36,
               "fields": {"coords": 3, "dihedral": 2, "burial": 1, "sse_class": 1, "sse_elem": 1,
                          "sse_off": 1, "resolved": 1}},
              open(os.path.join(pack, "meta.json"), "w"))
    return Corpus("synth_fields", pack, pack, "residues", block, vocab, vocab - 1,
                  format="imprinter.formats.fields:fields_pack")


def make_continuous(root, n_records: int = 40, vocab: int = 23, block: int = 32,
                    dim: int = 6, every: int = 3, seed: int = 0) -> Corpus:
    """A "fields" pack where every ``every``-th position carries a VECTOR instead of a symbol.

    The vectors are deliberately recognisable rather than random: row ``j`` is
    ``[j, j+1, ..., j+dim-1] / 100``, so a round-trip test can say *which* row landed at a
    position and not merely that something float-shaped did. ``continuous_id`` is ``vocab - 3``,
    a real row of ``wte`` that no ordinary token uses.

    The mapping from position to row is implied by ORDER -- the n-th continuous position in the
    whole pack reads row n -- so ``cont_off`` is built the same way ``tok_off`` is, by
    accumulating counts, and nothing here writes an index array that could disagree with the
    tokens.
    """
    rng = np.random.default_rng(seed)
    pack = os.path.join(root, "cont_pack")
    os.makedirs(pack)
    cid = vocab - 3
    toks, off, cont_off = [], [0], [0]
    for _ in range(n_records):
        n = int(rng.integers(6, block + 1))
        t = rng.integers(0, cid, n)                       # no ordinary token is the reserved id
        t[np.arange(n) % every == 1] = cid                # positions 1, 1+every, ... are vectors
        toks.append(t)
        off.append(off[-1] + n)
        cont_off.append(cont_off[-1] + int((t == cid).sum()))
    t = np.concatenate(toks).astype(np.int16)
    n_tok = len(t)
    n_cont = int((t == cid).sum())
    assert n_cont == cont_off[-1]
    embeds = ((np.arange(n_cont)[:, None] + np.arange(dim)[None, :]) / 100.0).astype(np.float16)
    burial = t.astype(np.float32)
    for name, arr in (("tokens", t), ("tok_off", np.array(off, np.int64)),
                      ("cont_off", np.array(cont_off, np.int64)), ("embeds", embeds),
                      ("burial", burial)):
        np.save(os.path.join(pack, f"{name}.npy"), arr)
    json.dump({"block_size": block, "vocab_size": vocab, "eot": vocab - 1, "n_train": 30,
               "n_val": 6, "n_test": n_records - 36, "continuous_dim": dim, "continuous_id": cid,
               "fields": {"burial": 1}},
              open(os.path.join(pack, "meta.json"), "w"))
    return Corpus("synth_cont", pack, pack, "residues", block, vocab, vocab - 1,
                  format="imprinter.formats.fields:fields_pack",
                  continuous_dim=dim, continuous_id=cid)


def make_labelled(root, n_records: int = 60, vocab: int = 21, block: int = 32,
                  n_classes: int = 2, seed: int = 0) -> Corpus:
    """A synthetic "fields" pack with a LABEL per record, for ``Spec.task == "classify"``.

    The label is **learnable from the tokens but not trivially**: class ``c`` draws its tokens
    from a distribution biased toward residues congruent to ``c`` modulo ``n_classes``. So a
    classifier that reads the sequence can do better than chance and one that reads nothing
    cannot, which is what makes a test of the loss and the gradient meaningful rather than
    vacuous. Records vary in length, so the last real position differs per record and a
    classifier that pooled at ``t - 1`` would read padding.
    """
    rng = np.random.default_rng(seed)
    pack = os.path.join(root, "labelled_pack")
    os.makedirs(pack)
    toks, off, labels = [], [0], []
    for r in range(n_records):
        c = r % n_classes
        n = int(rng.integers(6, block + 1))
        w = np.where(np.arange(vocab - 1) % n_classes == c, 3.0, 1.0)
        toks.append(rng.choice(vocab - 1, size=n, p=w / w.sum()))
        off.append(off[-1] + n)
        labels.append(c)
    t = np.concatenate(toks).astype(np.int16)
    burial = t.astype(np.float32)
    for name, arr in (("tokens", t), ("tok_off", np.array(off, np.int64)),
                      ("labels", np.array(labels, np.int8)), ("burial", burial)):
        np.save(os.path.join(pack, f"{name}.npy"), arr)
    json.dump({"block_size": block, "vocab_size": vocab, "eot": vocab - 1,
               "n_train": n_records - 20, "n_val": 10, "n_test": 10,
               "n_classes": n_classes, "fields": {"burial": 1}},
              open(os.path.join(pack, "meta.json"), "w"))
    return Corpus("synth_labelled", pack, pack, "residues", block, vocab, vocab - 1,
                  format="imprinter.formats.fields:fields_pack", n_classes=n_classes)
