# Measuring whether a cached chunk can be reused at a different offset

A design note, written before the code, so the measurement can contradict the prediction.

## The question

Serving systems want to precompute a document's keys and values once and reuse them wherever
that document appears — after a different system prompt, in a different conversation, behind a
different retrieved passage. The literature calls this **position-independent caching** (PIC)
or **chunk-level caching**, and reports a consistent failure: reuse "misses cross-attention
dependencies between chunks", which leaves single-document question answering and summarisation
largely intact and breaks cross-document reasoning. The repairs are "positional-encoding
adjustments" plus selective recomputation (MEPIC arXiv:2512.16822, KVShareArena
arXiv:2609.10266, KV-Repurpose arXiv:2610.13060, chunk-cache study arXiv:2603.20218).

Those are inference-serving results on large pretrained models. The question underneath them is
a coordinate question, which is this project's subject: **what representation of position makes
a chunk's cache portable?**

## The prediction, from the mechanism alone

`CausalSelfAttention.forward` projects `x` to q, k, v, then applies the rotary rotation to q and
k, then attends with an optional additive bias. Where a route enters that sequence decides
whether a cached chunk survives being moved:

| route | where it enters | what a cache holds | portable? |
|---|---|---|---|
| `Site.EMBED` | added to `x` before the blocks | baked into k and v | **No.** The coordinate's value is inseparable from the cached activations; moving the chunk cannot be repaired, only recomputed. |
| `Site.ROTARY` | rotates q and k inside attention | depends where you cut | **Only if the cache stores keys BEFORE rotation.** Then re-rotating by the angle difference is exact. A conventional cache stores post-rotation keys and is wrong at any other offset. |
| `Site.LOGIT_BIAS` | added to the attention logits, computed from coordinates at attention time | nothing — it is never stored | **Yes, trivially.** It is recomputed for whatever offset the chunk lands at. |

**That prediction was too strong, and building the instrument refuted part of it.** Measured on
a two-layer model, the per-layer maximum difference between a chunk's keys computed in isolation
and the same keys computed in context:

    layer 0:  0.000e+00      exactly identical
    layer 1:  5.828e-02      not identical, and not repairable

Layer 0's keys are a per-token linear map of the token embedding, so a chunk computed alone
produces exactly the same keys; position enters only afterwards, through the rotation, which the
full pass applies at whatever offset the chunk really sits at. **Every layer above reads a
representation built by attending over the prefix**, and a chunk computed in isolation never saw
that prefix. No positional adjustment can recover it.

So the honest statement is narrower and more useful than the original claim:

* the **positional** part of a cached chunk is exactly repairable, and the rotary route makes
  the repair free, provided the cache is cut before the rotation;
* the **content** part — what the chunk would have attended to in its real context — is lost at
  every layer above the first, for every route, and is exactly the "misses cross-attention
  dependencies between chunks" that this literature reports;
* which means the interesting quantity is not whether reuse is lossy (it is, above layer 0) but
  **how much**, and whether a coordinate choice changes it.

That reframes the experiment. The question is no longer "can a cache be made portable" but "how
far up the stack does a chunk need its real context, and does the route it is told its position
by change the answer". A route-by-route comparison of the damage, at a fixed prefix and chunk,
is the measurement worth running.

## What the measurement is

Split a record into three spans: a prefix `S`, the chunk `A` to be cached, and a tail `B` whose
loss we read. The prefix is what makes this a non-prefix reuse problem: with `S` empty, causal
attention means `A` computed alone is *identical* to `A` computed in context, so prefix caching
is exact and uninteresting. The offset is the whole point.

Three numbers, all of them loss on `B` only:

1. **reference** — one forward pass over `S + A + B`. What the model would do normally.
2. **spliced** — `A`'s keys and values computed in their own context (positions `0..|A|-1`),
   then substituted into the full pass at `A`'s slot without recomputation.
3. **repaired** — the same, with the cached keys re-rotated by the coordinate difference
   between where they were computed and where they are used. Only defined for rotary
   coordinates; for the others there is nothing to repair.

The finding is `spliced − reference` and `repaired − reference`, per route. A route whose
repaired figure is zero to numerical precision is exactly portable; one whose spliced figure is
already zero never needed repair.

## What has to change in the harness

`CausalSelfAttention.forward` must accept optional externally supplied keys and values for a
span, and the model must thread that through the block stack. It defaults to absent, so
training is untouched — which a test must prove rather than assert, because every result this
project has rests on that path.

Nothing about the coordinate contract changes. This is an evaluation, not a new site.

## Why a code repository is the corpus for it

The measurement needs a corpus where `B` genuinely depends on `A`, or reuse looks free because
nothing was being attended to. Multiple source files from one repository give dense, verifiable
cross-chunk dependency: a later file imports names a former one defines, and the dependency is
visible in the text rather than hoped for. Loss is ordinary next-token loss, with no task head.
Multi-document question answering would be sharper still, since the dependency is guaranteed by
construction, but reading loss on answer tokens alone needs contrast masks, which are not built.

The chorale and protein corpora can validate the *measurement* — a prefix splice must come back
exactly zero — before any new data is introduced.
