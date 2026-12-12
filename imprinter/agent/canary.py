"""The propose-time leak canary for agent-written (file:) coordinates. For each one, the
held-out VALIDATION lookup gain (unigram nats minus lookup nats; Task 14's machinery, fit on
train, scored on val) and the lookup's top-1 accuracy are measured. The coordinate is refused
COORDINATE_LEAK when the gain exceeds gain_ratio x max(reference gain, 0) + gain_margin, where
the reference is the campaign's best built-in structural coordinate (dihedral, binned 24x24),
measured by the same machinery and cached; or when top-1 accuracy exceeds max_acc. A real
structural coordinate does not name the next token; one that does has read it from somewhere.
This catches leaks by their effect, whatever path they took, which is why it backs up the lint."""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any


def _gain(corpus: Any, coord: Any, **binning: Any) -> tuple[float, float]:
    """(held-out val lookup gain in nats, its top-1 accuracy): stats.lookup.val_gain."""
    from imprinter.stats.lookup import val_gain
    v = val_gain(corpus, coord, **binning)
    return v["gain"], v["top1"]


#: Bump when the measurement changes, so cached reference figures are recomputed.
MEASURE_VERSION = 2
_JOINT_CELLS = 4096


def _views(entry: Any, width: int) -> list[tuple[str, dict]]:
    """The binnings a coordinate is measured under: each channel alone, and (for a vector) all
    channels jointly, in equal-count (quantile) cells, so neither a wide second channel nor an
    outlier can flatten the informative values into one cell. The joint table is capped at
    ``_JOINT_CELLS`` cells, at the reference's granularity (24 per channel) where it fits."""
    st = entry.stats
    if st.dtype == "int" and width == 1 and st.max < 4096:
        return [("raw", {"bins": None, "lo": None, "hi": None})]
    if width == 1:
        return [("all", {"bins": 24, "quantile": True})]
    out = [(f"channel {k}", {"bins": 24, "channel": k, "quantile": True}) for k in range(width)]
    b = 1
    while (b + 1) ** width <= _JOINT_CELLS:      # the integer width-th root, exactly
        b += 1
    b = max(2, min(24, b))
    out.append(("joint", {"bins": b, "quantile": True}))
    return out


def _measure(corpus: Any, coord: Any, entry: Any, width: int) -> dict:
    """The worst (highest gain, highest top-1) over the coordinate's views."""
    worst, top = None, 0.0
    for label, b in _views(entry, width):
        gain, acc = _gain(corpus, coord, **b)
        top = max(top, acc)
        if worst is None or gain > worst["gain"]:
            worst = {"gain": gain, "view": label, "bins": b.get("bins")}
    return {**worst, "acc": top}


def reference(campaign: Any) -> dict:
    """The reference coordinate's val lookup gain, cached beside the cache entries."""
    from imprinter import cache
    from imprinter.spec import _coordinate_from_dict
    cfg = campaign.leak_canary
    coord = _coordinate_from_dict(cfg["reference"])
    entry = cache.build(campaign.corpus, coord)
    key = hashlib.sha256(json.dumps([entry.key, cfg["bins"], cfg["lo"], cfg["hi"],
                                     MEASURE_VERSION]).encode()).hexdigest()[:16]
    path = os.path.join(cache.cache_root(), campaign.corpus.name, f"canary_reference-{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    # Measured exactly as agent coordinates are (_measure), so the threshold compares like with
    # like; the campaign's fixed binning is kept as a floor on the reference's gain.
    fixed, fixed_acc = _gain(campaign.corpus, coord, bins=cfg["bins"], lo=cfg["lo"], hi=cfg["hi"])
    m = _measure(campaign.corpus, coord, entry, coord.width)
    out = {"coordinate": coord.name, "gain": max(m["gain"], fixed), "acc": max(m["acc"], fixed_acc)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(path + ".tmp", path)
    return out


def check(campaign: Any, family: Any) -> tuple[list[str], dict]:
    """(refusal messages, measured numbers by coordinate name) for the family's file: coordinates."""
    from imprinter import cache
    cfg = campaign.leak_canary
    if not cfg:
        return [], {}
    seen, probs, record = set(), [], {}
    ref = None
    for spec in family.arms.values():
        for c in spec.coordinates:
            if not (c.extract.fn or "").startswith("file:"):
                continue
            entry = cache.lookup(spec.corpus, c)
            if entry is None or entry.key in seen:    # one measurement per cached value set
                continue
            seen.add(entry.key)
            if ref is None:
                ref = reference(campaign)
            m = _measure(spec.corpus, c, entry, c.width)
            gain, acc = m["gain"], m["acc"]
            thr = cfg["gain_ratio"] * max(ref["gain"], 0.0) + cfg["gain_margin"]
            record[c.name] = {"gain": gain, "acc": acc, "top1": acc, "view": m["view"],
                              "threshold": thr, "max_acc": cfg["max_acc"],
                              "reference_gain": ref["gain"], "reference": ref["coordinate"]}
            if gain > thr or acc > cfg["max_acc"]:
                probs.append(f"{c.name}: held-out val lookup gain {gain:.4f} nats ({m['view']}; "
                             f"threshold {thr:.4f} = {cfg['gain_ratio']} x {ref['coordinate']}'s "
                             f"{ref['gain']:.4f} + {cfg['gain_margin']}) and top-1 accuracy "
                             f"{acc:.3f} (max {cfg['max_acc']}): a coordinate this predictive of "
                             "the next token on its own has probably read it")
    return probs, record
