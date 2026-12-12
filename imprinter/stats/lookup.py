"""The no-model baseline: how much of a coordinate's gain a lookup table reproduces.

morphe's paper (§4) found a 576-cell histogram over binned torsions recovers 0.225 of 0.357
nats with no model at all, and beats the structure-blind baseline such gains are reported
against. Every coordinate in a campaign is reported beside its lookup. p(next token | cell of
the coordinate at that position) is fitted on TRAIN with add-alpha smoothing and scored on
held-out splits over exactly the positions training scores (whole records, y = tokens[1:]).
The absent cell is its own row, and the report gives the figure with and without absent tokens
(the paper's disclosure: the absent row was 43% of the spatial figure). numpy, lazily.

Plug-in mutual information on the training data is biased upward (paper §6), so nothing here
is scored on train: the fit is train, the figures are val (and test where the caller allows)."""
from __future__ import annotations

from typing import Any


def lookup_baseline(corpus: Any, coord: Any, *, bins: int | None = None, lo: Any = None,
                    hi: Any = None, alpha: float = 0.5,
                    splits: tuple[str, ...] = ("val",), channel: int | None = None,
                    quantile: bool = False) -> dict:
    """Test is never computed by omission: a caller must pass ``"test"`` in ``splits``.
    ``lo``/``hi`` may be per-channel sequences; ``channel`` reads one channel of a vector
    coordinate alone (the leak canary measures each channel by itself). ``quantile`` bins each
    channel into ``bins`` equal-count cells instead of equal-width ones over [lo, hi), so no
    outlier or scale can collapse the values into one cell (``lo``/``hi`` are then ignored)."""
    import json
    import os

    import numpy as np

    from imprinter import cache
    from imprinter.sites.binning import cells_np
    e = cache.lookup(corpus, coord)
    if e is None:
        raise ValueError(f"{coord.name}: no cache entry; build the coordinate first")
    if e.domain != "token":
        # This baseline reads the whole corpus's values against the whole token stream, so it
        # would have to expand a per-node array to per-token -- reinstating the 157 GB that
        # storing per node exists to avoid. Refusing is right: scoring per-node values against
        # per-token targets would still produce a plausible number, so it would be wrong in a
        # way nobody would notice.
        from imprinter.api import ComponentError
        raise ComponentError("COMPONENT_ARGS",
                             f"{coord.name}: the lookup baseline reads per-token values and this "
                             f"coordinate is stored per {e.domain}. Expanding it here would cost "
                             "exactly what the domain exists to save; it needs a chunked "
                             "implementation that gathers one record at a time.")
    vals = np.asarray(cache.open_values(e))
    if channel is not None:
        vals = vals[:, channel] if vals.ndim == 2 else vals
    if quantile:
        if bins is None:
            raise ValueError("quantile binning needs bins")
        v2 = vals.astype(np.float64).reshape(len(vals), -1)
        for k in range(v2.shape[1]):
            x = v2[:, k]
            ok = np.isfinite(x)
            edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1))) if ok.any() else np.zeros(2)
            x[ok] = np.searchsorted(edges[1:-1], x[ok], side="right") + 0.5
        vals = v2[:, 0] if vals.ndim == 1 else v2
        lo, hi = 0.0, float(bins)
    if lo is not None and not np.isscalar(lo):
        lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
    with open(os.path.join(corpus.pack, "meta.json")) as f:
        meta = json.load(f)
    toks = np.load(os.path.join(corpus.pack, "tokens.npy"), mmap_mode="r")
    off = np.asarray(np.load(os.path.join(corpus.pack, "tok_off.npy"), mmap_mode="r"))
    n_tr, n_va = int(meta["n_train"]), int(meta["n_val"])
    ranges = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va), "test": (n_tr + n_va, len(off) - 1)}
    V = int(corpus.vocab_size)

    def positions(split: str):
        a, b = ranges[split]
        pairs = [(int(s), int(t)) for s, t in zip(off[a:b], off[a + 1:b + 1]) if t - s >= 2]
        return (np.concatenate([np.arange(s, t - 1) for s, t in pairs]) if pairs
                else np.zeros(0, np.int64))

    def cells(p):
        v = vals[p]
        if bins is not None:
            return cells_np(v, bins=bins, lo=lo, hi=hi)
        if v.dtype.kind == "f" or v.ndim != 1:
            raise ValueError(f"{coord.name}: a float or vector coordinate needs bins, lo and hi")
        present = v >= 0
        return np.where(present, v, 0).astype(np.int64), present

    p_tr = positions("train")
    i_tr, pr_tr = cells(p_tr)
    if bins is not None:
        n_cells = bins ** (1 if vals.ndim == 1 else vals.shape[1])
    else:
        n_cells = int(i_tr[pr_tr].max()) + 1

    def rows(idx, present):        # absent, and integer values unseen in train, read the last row
        return np.where(present & (idx < n_cells), idx, n_cells)

    counts = np.zeros((n_cells + 1, V))
    np.add.at(counts, (rows(i_tr, pr_tr), np.asarray(toks[p_tr + 1], np.int64)), 1.0)
    logp = np.log((counts + alpha) / (counts.sum(1, keepdims=True) + alpha * V))
    tot = counts.sum(0)
    uni = np.log((tot + alpha) / (tot.sum() + alpha * V))
    out = {"coordinate": coord.name, "cells": n_cells, "bins": bins,
           "lo": lo.tolist() if hasattr(lo, "tolist") else lo,
           "hi": hi.tolist() if hasattr(hi, "tolist") else hi,
           "alpha": alpha, "splits": {}}
    for split in splits:
        p = positions(split)
        idx, present = cells(p)
        y = np.asarray(toks[p + 1], np.int64)
        nll = -logp[rows(idx, present), y]
        unll = -uni[y]
        r = rows(idx, present)
        any_p = bool(present.any())
        out["splits"][split] = {
            "tokens": int(len(y)), "nats": float(nll.mean()),
            "nats_present": float(nll[present].mean()) if any_p else None,
            "absent_frac": float(1 - present.mean()), "unigram_nats": float(unll.mean()),
            "unigram_nats_present": float(unll[present].mean()) if any_p else None,
            "gain": float(unll.mean() - nll.mean()),
            "gain_present": float(unll[present].mean() - nll[present].mean()) if any_p else None,
            "top1": float((logp[r].argmax(1) == y).mean()),
            "unigram_top1": float((int(uni.argmax()) == y).mean())}
    return out


def val_gain(corpus: Any, coord: Any, *, bins: int | None = None, lo: Any = None,
             hi: Any = None, alpha: float = 0.5, channel: int | None = None,
             quantile: bool = False) -> dict:
    """Validation-only summary, fitted once: the figure a leak check compares a model against."""
    v = lookup_baseline(corpus, coord, bins=bins, lo=lo, hi=hi, alpha=alpha,
                        splits=("val",), channel=channel, quantile=quantile)["splits"]["val"]
    return {k: v[k] for k in ("gain", "top1", "nats", "unigram_nats", "absent_frac")}
