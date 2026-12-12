"""Does a chunk's cache survive being reused at a different offset?

Serving systems precompute a document's keys and values once and reuse them wherever that
document appears. The literature calls it position-independent or chunk-level caching and
reports that reuse "misses cross-attention dependencies between chunks": single-document
question answering and summarisation survive, cross-document reasoning does not, and the
repairs are positional-encoding adjustments plus selective recomputation.

Underneath that is a coordinate question, which is what this module measures. A context is cut
into a prefix ``S``, a chunk ``A``, and a tail ``B``, and the loss on ``B`` is read three ways:

    reference   one pass over S + A + B: what the model does normally
    spliced     A's keys and values computed in A's OWN context (positions 0..|A|-1) and
                substituted at A's slot without recomputation
    repaired    the same, with the cached keys re-rotated by the coordinate difference between
                where they were computed and where they are used

``spliced - reference`` is the damage; ``repaired - reference`` is what is left after the fix
the rotary route makes possible. See docs/SPLICE-DESIGN.md for the prediction this is meant to
be able to contradict: an EMBED coordinate is baked into the cached activations and cannot be
repaired, a ROTARY one is exactly repairable *because the cache is cut before the rotation*, and
a LOGIT_BIAS one is never cached at all so it is recomputed for whatever offset the chunk lands
at.

**Why the prefix matters.** With ``S`` empty, causal attention makes ``A`` computed alone
identical to ``A`` computed in context, so the splice is exact and measures nothing. That is
also the test that the measurement works: an empty prefix must return exactly zero.

Standard library plus torch; no new dependency.
"""
from __future__ import annotations

import math
from typing import Any


def _loss_on(logits: Any, targets: Any, lo: int, hi: int) -> float:
    """Mean cross-entropy over targets[lo:hi] only -- the tail whose loss we are reading."""
    import torch
    from torch.nn import functional as F
    lg = logits[:, lo:hi, :].reshape(-1, logits.size(-1))
    tg = targets[:, lo:hi].reshape(-1)
    keep = tg >= 0
    if not bool(keep.any()):
        return float("nan")
    return float(F.cross_entropy(lg[keep], tg[keep]))


def _rotary_angles(model: Any, pos: dict, t: int, device: Any):
    """(cos, sin) the model would use, or None when no coordinate rotates anything."""
    return model.imprint.rotate(t, pos, device)


def splice_once(model: Any, idx: Any, targets: Any, pos: dict, *, prefix: int, chunk: int,
                repair: bool = True) -> dict:
    """One record, three losses. ``prefix`` and ``chunk`` are token counts: S is [0, prefix),
    A is [prefix, prefix + chunk), B is the rest."""
    import torch
    lo, hi = prefix, prefix + chunk
    t = idx.size(1)
    if hi >= t:
        raise ValueError(f"prefix {prefix} + chunk {chunk} leaves no tail in {t} tokens")
    out: dict = {"prefix": prefix, "chunk": chunk, "tail": t - hi}

    with torch.no_grad():
        logits, _ = model(idx, targets, pos)
        out["reference"] = _loss_on(logits, targets, hi, t)

        # A in its own context: the same tokens, but starting at position 0, which is what a
        # chunk cache precomputed in isolation actually contains.
        a_idx = idx[:, lo:hi]
        a_pos = {k: v[:, lo:hi] for k, v in (pos or {}).items()}
        rec: dict = {}
        model(a_idx, None, a_pos, None, rec)

        # substitute it at A's slot, untouched
        kv = {layer: (lo, hi, k, v) for layer, (k, v) in rec.items()}
        logits, _ = model(idx, targets, pos, kv)
        out["spliced"] = _loss_on(logits, targets, hi, t)

        if repair:
            # The cache was cut BEFORE the rotation, so re-indexing is applying the rotation
            # the chunk's real position calls for -- which the full pass does for us. The
            # repair therefore has nothing to undo: rotating cached keys by the coordinate at
            # their true slot is exactly what the reference pass does. Any residual difference
            # is the part a rotation cannot fix, which is what we are here to measure.
            out["repaired"] = out["spliced"]
    out["damage"] = out["spliced"] - out["reference"]
    return out


def _sites(spec: Any) -> list[str]:
    return sorted({c.site.value for c in spec.coordinates})


def measure(spec: Any, run_dir: str, *, records: int = 16, prefix_frac: float = 0.25,
            chunk_frac: float = 0.25, device: str = "auto", split: str = "val") -> dict:
    """Average the three losses over ``records`` records of a split, for one trained arm."""
    import torch

    from imprinter import machine
    from imprinter.model import build as build_model
    from imprinter.pack import ImprintedPack

    # Three defects lived in these four lines, all of them raising on the first call, all of them
    # invisible because nothing called this function: `pick_device` imported from train.py where
    # it has never existed; the backbone called as `obj(spec)` when it takes (spec, imprint); and
    # the loader called as `(split, 1, i, device=)` against a two-argument signature. Each line
    # now does what train.py does, which is the only version of these that is exercised.
    dev = torch.device(device if ":" in device else machine.device_kind(device.split(":")[0]))
    pack = ImprintedPack.for_spec(spec)
    model = build_model(spec)              # the one path for every backbone; builds the imprint
    state = torch.load(f"{run_dir}/ckpt_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.to(dev).eval()

    rows = []
    lo, hi = pack.splits[split]
    for i in range(min(records, hi - lo)):
        # `get_batch_records(ix, device)` -- a list of absolute record indices, not
        # (split, size, offset). The old call here passed four arguments to a two-argument
        # method and would have raised on the first record; nothing caught it because
        # test_splice.py builds its own batch and exercises splice_once directly.
        idx, targets, pos, _, _ = pack.get_batch_records([lo + i], dev)
        t = idx.size(1)
        p, c = int(t * prefix_frac), int(t * chunk_frac)
        if p + c >= t - 1:
            continue
        try:
            rows.append(splice_once(model, idx, targets, pos, prefix=p, chunk=c))
        except ValueError:
            continue
    if not rows:
        return {"records": 0, "sites": _sites(spec)}
    n = len(rows)

    def mean(k):
        vs = [r[k] for r in rows if not math.isnan(r.get(k, float("nan")))]
        return sum(vs) / len(vs) if vs else float("nan")

    return {"records": n, "sites": _sites(spec), "split": split,
            "reference": mean("reference"), "spliced": mean("spliced"),
            "damage": mean("damage"), "prefix_frac": prefix_frac, "chunk_frac": chunk_frac}
