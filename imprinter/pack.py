"""Record-indexed token loader plus named coordinate arrays.

Copied conventions (from topos_data.py, with line references), kept because each was learned
the hard way:
  * whole records, never a random offset into a flat stream (topos_data.py:3-21);
  * x padded with EOT, y padded with -1 = ignore_index (364-376: padding y with 0 would train
    the model to predict EOT on 6% of positions and never show as an error);
  * batch order is a function of the seed alone, so arms at one seed see identical records in
    identical order (282-292, train.py:186-190); a resumed run advances the generator
    (train.py:298-306);
  * length-bucketed micro-batches with token-weighted loss, so the grouping changes speed and
    not the gradient (step_batches 319-360; train.py:410-434);
  * a fixed validation set, the first ``eval_records`` val records (train.py:319-339).

What changes: there is no ``sidecar`` argument and no ``need_slot`` / ``need_ref`` /
``need_ref_<format>`` flags (e.g. topos_data.py:86-88, 130-183). The loader is given the spec's coordinate
list, opens one cache entry per coordinate, and serves ``pos`` as ``{name: (B, t[, width])}``.
A missing cache entry refuses at construction -- the same refusal topos makes for a missing
sidecar (topos_data.py:104-110, 130-136), now for every coordinate uniformly and derived from
the spec rather than from three hand-maintained mode tuples (train.py:162-184).
"""
from __future__ import annotations

import json
import os
from typing import Any, Iterator, Mapping

from imprinter.cache import CacheEntry
from imprinter.spec import ABSENT, Corpus, Spec

BUCKET_SIZES = (64, 48, 32, 16, 8, 4, 2, 1)   # topos_data.py:316
PAD_TO = 128                                  # topos_data.py:317


class CacheMissing(Exception):
    """A coordinate the spec names has no cache entry. topos refuses a missing sidecar the
    same way (topos_data.py:104-110): never train an arm with silently absent coordinates."""


class ImprintedPack:
    """Tokens plus the coordinates a spec names, record by record."""

    def __init__(self, corpus: Corpus, entries: Mapping[str, CacheEntry], *,
                 micro_batch: int = 2, task: str = "read") -> None:
        import numpy as np
        from imprinter import cache
        self.task = task
        #: ``[lo, hi)`` of ids that count as targets, or None to score everything.
        self.scored_ids = tuple(corpus.scored_ids) if corpus.scored_ids else None
        #: ``[lo, hi)`` of within-record POSITIONS whose prediction counts, or None.
        self.scored_span = tuple(corpus.scored_span) if corpus.scored_span else None
        self.meta = json.load(open(os.path.join(corpus.pack, "meta.json")))
        if int(self.meta.get("eot", 0)) != corpus.eot:
            raise ValueError(f"pack eot {self.meta.get('eot')} != spec eot {corpus.eot}")
        self.tokens = np.load(os.path.join(corpus.pack, "tokens.npy"), mmap_mode="r")
        self.tok_off = np.load(os.path.join(corpus.pack, "tok_off.npy"), mmap_mode="r")
        self.n_records = len(self.tok_off) - 1
        self.block_size, self.eot, self.micro_batch = corpus.block_size, corpus.eot, micro_batch
        self.values = {n: cache.open_values(e) for n, e in entries.items()}
        #: name -> what its stored rows are indexed by ("token", "node", "record"). A non-token
        #: coordinate is gathered to tokens in ``record``; see imprinter.api.DOMAINS.
        self.domains = {n: e.domain for n, e in entries.items()}
        self._struct = None
        if any(d == "node" for d in self.domains.values()):
            from imprinter.structure import Structure
            self._struct = Structure.open(corpus.structure, corpus.pack)
        for n, v in self.values.items():
            want = {"token": len(self.tokens), "record": self.n_records,
                    "node": None if self._struct is None else int(self._struct.node_off[-1])}
            exp = want[self.domains[n]]
            if exp is not None and len(v) != exp:
                raise ValueError(f"coordinate {n} is stored per {self.domains[n]} with {len(v)} "
                                 f"rows, and this corpus has {exp} {self.domains[n]}s")
        n_tr, n_va = int(self.meta["n_train"]), int(self.meta["n_val"])
        self.splits = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va),
                       "test": (n_tr + n_va, self.n_records)}
        self._open_continuous(corpus)
        self._open_labels(corpus)

    def _open_labels(self, corpus: Corpus) -> None:
        """The per-record LABELS, when the corpus has any.

        A label is a target, never an input, so it is loaded here and handed to the model only as
        ``targets`` -- never through ``pos``, which is the dictionary of things the model is
        allowed to condition on. That is the whole reason the label is not a coordinate: a
        coordinate can be injected, and an injected label is a perfect leak.
        """
        import numpy as np
        self.labels = None
        self.n_classes = int(corpus.n_classes)
        meta_n = int(self.meta.get("n_classes", 0))
        if meta_n != self.n_classes:
            raise ValueError(f"pack n_classes {meta_n} != corpus n_classes {self.n_classes}: the "
                             f"labels in this pack are not the ones the spec says they are")
        if not self.n_classes:
            if self.task == "classify":
                raise ValueError(f"{corpus.name}: task is 'classify' and the corpus declares no "
                                 f"classes, so there is nothing to predict")
            return
        p = os.path.join(corpus.pack, "labels.npy")
        if not os.path.isfile(p):
            raise ValueError(f"{corpus.name} declares {self.n_classes} classes but {corpus.pack} "
                             f"has no labels.npy")
        self.labels = np.load(p, mmap_mode="r")
        if self.labels.ndim != 1 or len(self.labels) != self.n_records:
            raise ValueError(f"{corpus.name}: labels.npy is {self.labels.shape} and this corpus "
                             f"has {self.n_records} records, which needs ({self.n_records},)")
        lo, hi = int(np.asarray(self.labels).min()), int(np.asarray(self.labels).max())
        if lo < 0 or hi >= self.n_classes:
            raise ValueError(f"{corpus.name}: labels run {lo}..{hi} and n_classes is "
                             f"{self.n_classes}; a label must be a class index")

    def _open_continuous(self, corpus: Corpus) -> None:
        """The per-position VECTORS, when the corpus has any. A corpus with
        ``continuous_dim == 0`` sets three attributes to None and pays nothing else, anywhere --
        no array is opened, no tensor is allocated, and ``record`` and ``get_batch_records``
        take exactly the path they took before this feature existed.

        **No index array.** Positions holding ``continuous_id``, taken in order across the whole
        pack, map to rows 0, 1, 2, ... of ``embeds.npy``; the mapping is implied by order, so
        there is nothing to keep in sync and nothing to corrupt. ``cont_off`` makes a record's
        slice of rows O(1), the same shape and the same reading as ``tok_off``.
        """
        import numpy as np
        self.embeds = self.cont_off = self.continuous_id = None
        self.continuous_dim = int(corpus.continuous_dim)
        meta_dim = int(self.meta.get("continuous_dim", 0))
        if meta_dim != self.continuous_dim:
            raise ValueError(f"pack continuous_dim {meta_dim} != corpus continuous_dim "
                             f"{self.continuous_dim}: the vectors in this pack are not the width "
                             f"the spec says they are")
        if not self.continuous_dim:
            return
        for fn in ("embeds.npy", "cont_off.npy"):
            # Refused at open, not at the first batch: a run that dies three minutes in has
            # already taken a card and written a log that looks like a real failure.
            if not os.path.isfile(os.path.join(corpus.pack, fn)):
                raise ValueError(f"{corpus.name} declares continuous_dim "
                                 f"{self.continuous_dim} but {corpus.pack} has no {fn}")
        if "continuous_id" not in self.meta:
            raise ValueError(f"{corpus.name} declares continuous_dim {self.continuous_dim} but "
                             f"its pack meta.json has no continuous_id, so no position can be "
                             f"recognised as carrying a vector")
        self.continuous_id = int(self.meta["continuous_id"])
        if corpus.continuous_id is None or int(corpus.continuous_id) != self.continuous_id:
            raise ValueError(f"pack continuous_id {self.continuous_id} != corpus continuous_id "
                             f"{corpus.continuous_id}: the spec and the bytes disagree about "
                             f"which positions carry vectors, and either answer would train a "
                             f"model on the wrong inputs silently")
        if not 0 <= self.continuous_id < corpus.vocab_size:
            raise ValueError(f"{corpus.name}: continuous_id {self.continuous_id} is not a row of "
                             f"a {corpus.vocab_size}-token embedding. The reserved id has to be "
                             f"a real id: the discrete embedding is computed for the whole batch "
                             f"and overwritten at continuous positions, which is what keeps the "
                             f"all-symbol path free of a gather")
        self.embeds = np.load(os.path.join(corpus.pack, "embeds.npy"), mmap_mode="r")
        self.cont_off = np.load(os.path.join(corpus.pack, "cont_off.npy"), mmap_mode="r")
        if self.embeds.ndim != 2 or self.embeds.shape[1] != self.continuous_dim:
            raise ValueError(f"{corpus.name}: embeds.npy is {self.embeds.shape}, and a corpus of "
                             f"continuous_dim {self.continuous_dim} needs (n_continuous, "
                             f"{self.continuous_dim})")
        if len(self.cont_off) != self.n_records + 1:
            raise ValueError(f"{corpus.name}: cont_off.npy has {len(self.cont_off)} entries and "
                             f"this corpus has {self.n_records} records, which needs "
                             f"{self.n_records + 1}")
        if int(self.cont_off[-1]) != len(self.embeds):
            raise ValueError(f"{corpus.name}: cont_off ends at {int(self.cont_off[-1])} and "
                             f"embeds.npy has {len(self.embeds)} rows. The mapping is implied by "
                             f"order, so a mismatch here means some record's vectors are wrong "
                             f"and none of them can be trusted")

    @classmethod
    def for_spec(cls, spec: Spec) -> "ImprintedPack":
        from imprinter import cache, data
        from imprinter.api import ComponentError
        if spec.corpus.content_addressed and not data.matches(spec.corpus):
            raise ComponentError("DATA_MISMATCH", f"{spec.corpus.name}: the bytes at "
                                 f"{spec.corpus.pack} are not the corpus's files; run imprint fetch")
        entries, missing = {}, []
        for c in spec.coordinates:
            e = cache.lookup(spec.corpus, c)
            if e is None:
                missing.append(c.name)
            else:
                entries[c.name] = e
        if missing:
            raise CacheMissing(f"no cache entry for {missing} on corpus {spec.corpus.name}; run "
                               "`imprint build` on this spec")
        return cls(spec.corpus, entries, micro_batch=spec.schedule.micro_batch, task=spec.task)

    def record(self, r: int) -> tuple[Any, dict[str, Any], Any]:
        """One record's tokens, every coordinate's values PER TOKEN, and its continuous vectors.

        The single place a coordinate is turned into per-token values, which is why the gather
        for a non-token domain belongs here: everything above it -- batch assembly, and anything
        else that reads a record -- gets it without knowing domains exist, and the model still
        receives one fixed-width value per token.

        The third element is ``None`` for every corpus whose positions are all symbols, which is
        every corpus that existed before continuous positions did.
        """
        import numpy as np
        a, b = int(self.tok_off[r]), int(self.tok_off[r + 1])
        out = {}
        for n, v in self.values.items():
            dt = np.float32 if v.dtype.kind == "f" else np.int64
            d = self.domains[n]
            if d == "token":
                out[n] = np.array(v[a:b], dt)
            elif d == "record":
                row = np.asarray(v[r], dt)
                out[n] = np.broadcast_to(row, (b - a,) + row.shape).astype(dt, copy=True)
            else:
                # ``tok_node`` is RECORD-LOCAL (structure.py says so, and topos lost an arm to
                # rebasing it twice), so the row in a corpus-wide per-node array is
                # ``node_off[r] + local``. A token outside the tree has no node and takes
                # ABSENT -- NaN for a float -- which is exactly what ``RecordView.per_token``
                # produced when this coordinate was stored per token.
                na = int(self._struct.node_off[r])
                tn = np.asarray(self._struct.tok_node[a:b], np.int64)
                inside = tn >= 0
                fill = float("nan") if dt is np.float32 else ABSENT
                res = np.full((b - a,) + v.shape[1:], fill, dtype=dt)
                res[inside] = np.asarray(v[na + tn[inside]], dt)
                out[n] = res
        emb = None
        if self.continuous_dim:
            c, d = int(self.cont_off[r]), int(self.cont_off[r + 1])
            emb = np.asarray(self.embeds[c:d], np.float32)
        return (np.asarray(self.tokens[a:b], np.int64), out, emb)

    def prime(self, generator) -> None:
        """train.py fetches one batch of ``batch_size`` records before its first step and never
        uses it under bucket_batching (topos-release/train.py:383). It moves the generator, so
        a reproduction must make the same draw."""
        import torch
        lo, hi = self.splits["train"]
        torch.randint(lo, hi, (self.micro_batch,), generator=generator)

    def step_batches(self, split: str, n_records: int, token_budget: int, generator=None):
        """Copied from topos_data.PackedWindows.step_batches (topos_data.py:319-360)."""
        import torch
        lo, hi = self.splits[split]
        ix = torch.randint(lo, hi, (n_records,), generator=generator).tolist()
        lens = [int(self.tok_off[r + 1]) - int(self.tok_off[r]) - 1 for r in ix]
        order = sorted(range(len(ix)), key=lambda i: lens[i])
        groups, i = [], 0
        while i < len(order):
            best = None
            for b in BUCKET_SIZES:
                if b > len(order) - i:
                    continue
                t = max(lens[order[j]] for j in range(i, i + b))
                t = min(self.block_size, ((t + PAD_TO - 1) // PAD_TO) * PAD_TO)
                if b * t <= token_budget:
                    best = b
                    break
            if best is None:
                best = 1
            groups.append([ix[order[j]] for j in range(i, i + best)])
            i += best
        return groups, sum(lens)

    def get_batch_records(self, ix: list[int], device
                          ) -> tuple[Any, Any, dict[str, Any], Any, Any]:
        """x padded with EOT, y with -1 (ignore_index), every integer coordinate with ABSENT, every float
        coordinate with NaN (topos_data.py:364-376).

        The fourth element is the batch's continuous vectors, ``(B, t, continuous_dim)`` padded
        with zeros, or **None for every corpus whose positions are all symbols** -- in which case
        nothing in this method allocates or touches a tensor on that account, which is what makes
        the discrete path bit-identical rather than merely equal. No continuous MASK is returned:
        it is exactly ``x == continuous_id`` and the model computes it, because a stored mask is a
        second copy of the same fact and can disagree with the first.

        The fifth is each record's real length in ``x``, which a classifier needs and a language
        model does not: ``y != -1`` already gives a language model its mask, while a classifier's
        ``y`` is one label per record and carries no per-position information at all.

        **``task="classify"`` changes two things, and only these two.** ``x`` holds the WHOLE
        record rather than all but its last token, because there is no next-token target to shift
        against and the final token is as informative as any other; and ``y`` is ``(B,)`` class
        indices rather than ``(B, t)`` next tokens. Coordinates, continuous vectors, bucketing and
        padding are untouched -- a coordinate means the same thing whatever is being predicted
        from it, which is the property that makes a classification result comparable with a
        language-modelling one on the same coordinate.
        """
        import torch
        cls = self.task == "classify"
        recs = [self.record(r) for r in ix]
        t_max = max(len(toks) for toks, _, _ in recs) - (0 if cls else 1)
        b = len(recs)
        x = torch.full((b, t_max), self.eot, dtype=torch.long)
        lengths = torch.zeros(b, dtype=torch.long)
        y = (torch.as_tensor([int(self.labels[r]) for r in ix], dtype=torch.long) if cls
             else torch.full((b, t_max), -1, dtype=torch.long))
        pos = {}
        for n, v in self.values.items():
            shape = (b, t_max) + tuple(v.shape[1:])
            # floats pad with NaN (absent), integers with ABSENT
            pos[n] = (torch.full(shape, float("nan"), dtype=torch.float32) if v.dtype.kind == "f"
                      else torch.full(shape, ABSENT, dtype=torch.long))
        cont = (torch.zeros((b, t_max, self.continuous_dim), dtype=torch.float32)
                if self.continuous_dim else None)
        for i, (toks, p, emb) in enumerate(recs):
            t = len(toks) - (0 if cls else 1)
            lengths[i] = t
            x[i, :t] = torch.from_numpy(toks[:t])
            if not cls:
                y[i, :t] = torch.from_numpy(toks[1:t + 1])
            for n, v in p.items():
                pos[n][i, :t] = torch.from_numpy(v[:t])
            if cont is not None:
                # The record's rows are its continuous positions IN ORDER, and ``x`` holds a
                # PREFIX of the record (the whole of it when classifying, all but its last token
                # when not) -- so the rows belonging to x are a prefix of the record's rows, and
                # ``k`` is how many. Scattering by the mask rather than assuming a stride is what
                # lets a record interleave vectors and symbols freely.
                m = torch.from_numpy(toks[:t] == self.continuous_id)
                k = int(m.sum())
                if k:
                    cont[i, :t][m] = torch.from_numpy(emb[:k])
                # A continuous position is NOT A TARGET. Predicting the reserved id out of the
                # vocabulary is free -- those positions are structural, not semantic -- so
                # scoring them would cost capacity for nothing and, worse, dilute nats/token
                # with positions whose prediction is trivial. On a VLA where most positions are
                # image patches, most of the loss would be exactly that, and the headline would
                # mostly measure how fast the model learned where the patches are. Masked here so
                # the number keeps meaning "nats per predicted symbol" and stays comparable with
                # every other corpus in this project (design doc section 7). A classifier's
                # targets are labels, so there is nothing to mask.
                if not cls:
                    y[i, :t][torch.from_numpy(toks[1:t + 1] == self.continuous_id)] = -1
        if self.scored_span is not None and not cls:
            # Position-based, applied per record against ITS OWN length, because a record shorter
            # than the span must not be scored outside itself. ``y[i, p]`` is the prediction made
            # AT position p, whose target is the record's token p+1 -- so a span of [lo, hi) over
            # record positions masks y outside [lo, hi-1).
            lo, hi = self.scored_span
            for i in range(b):
                t = int(lengths[i])
                y[i, :min(lo, t)] = -1
                if hi - 1 < t:
                    y[i, hi - 1:t] = -1
        if self.scored_ids is not None and not cls:
            # One rule for every position that is CONTEXT rather than TASK: a target outside the
            # scored id range is not scored. Applied to the whole batch at once, after the rows
            # are filled, because it depends only on y. A reserved continuous id lies outside the
            # range by construction, so this subsumes the continuous-position masking above
            # rather than competing with it.
            lo, hi = self.scored_ids
            y[(y >= 0) & ((y < lo) | (y >= hi))] = -1
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
            lengths = lengths.pin_memory().to(device, non_blocking=True)
            pos = {n: v.pin_memory().to(device, non_blocking=True) for n, v in pos.items()}
            if cont is not None:
                cont = cont.pin_memory().to(device, non_blocking=True)
        else:
            x, y, pos = x.to(device), y.to(device), {n: v.to(device) for n, v in pos.items()}
            lengths = lengths.to(device)
            if cont is not None:
                cont = cont.to(device)
        return x, y, pos, cont, lengths

    def eval_batches(self, split: str, n: int) -> Iterator[list[int]]:
        """The first ``n`` records of ``split`` in fixed chunks of ``micro_batch``
        (train.py ``evaluate_fixed_val``)."""
        lo, hi = self.splits[split]
        hi = min(hi, lo + n)
        for start in range(lo, hi, self.micro_batch):
            yield list(range(start, min(start + self.micro_batch, hi)))
