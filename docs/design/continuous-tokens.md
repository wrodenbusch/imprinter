# Continuous tokens — design

A position whose identity is a **vector** rather than a symbol. Needed so a vision-language-action
model's image patches can live in a pack; useful for any continuous per-position input —
proprioception, sensor streams, audio frames, pre-computed embeddings.

Owner's rulings, 2026-10-25:

- **Continuous, not frozen-and-precomputed.** The alternative was to pre-compute vision
  embeddings and carry them as a wide float field, which only works if the vision tower is
  frozen. Rejected: it bakes an assumption into the data and changes what the experiment
  measures.
- **Replace, not add.** At a continuous position there is no discrete identity; the projected
  vector *is* the embedding. A position is either a symbol or a vector, never both. Rejected
  "add" because it is nearly indistinguishable from the existing EMBED route — which also adds a
  vector per token — and two mechanisms that differ only in where the vector came from is a
  confusing contract for an outside author.
- **A continuous token is an INPUT, not an imprint.** This is the line that keeps the project's
  subject intact. The vector is the token's identity, as a patch embedding is. What imprinter
  studies remains the *coordinate layered on top*: the patch's row and column, the modality, the
  action-chunk step. Blur these and a round stops being about imprinting and becomes about VLA
  architecture.

## 1. Pack format

One new array and one new declaration.

    tokens.npy      unchanged: int ids, with a reserved id CONTINUOUS at vector positions
    embeds.npy      (n_continuous, d) float16
    meta.json       gains "continuous_dim": d  and "continuous_id": <the reserved id>

**No index array.** Positions holding `CONTINUOUS`, taken in order across the whole pack, map to
rows `0, 1, 2, ...` of `embeds.npy`. The mapping is implied by order, so there is nothing to keep
in sync and nothing to corrupt. A record's slice of rows is found by counting continuous positions
before it, which `tok_off` plus one cumulative count per record makes O(1):

    cont_off.npy    (n_records + 1,) int64 — cumulative continuous positions, as tok_off is for tokens

That is the same shape as the structure's `node_off`, deliberately: one more array of record
boundaries, read the same way.

## 2. Corpus and the contract

`Corpus` gains `continuous_dim: int = 0`. Zero means "no continuous positions", which every
existing corpus is, and the code path must then be **bit-identical** to today (see §6).

`embeds.npy` and `cont_off.npy` join `share.data_files`, so a continuous corpus is
content-addressed over its vectors too. A corpus whose `continuous_dim` is non-zero and whose
pack lacks `embeds.npy` is refused at open, not at first batch.

## 3. The model side

`ImprintedGPT.forward` currently does `x = wte(idx)`. It becomes: embed the discrete ids as now,
then at continuous positions **replace** those rows with `proj(embeds[rows])`, where `proj` is a
single learned `Linear(continuous_dim, n_embd)` owned by the backbone.

`proj` is **not** zero-initialised, unlike every imprint table. A zero projection would give a
continuous token no identity at all — it is the token, not a perturbation of one. This is the one
place in the harness where the zero-init principle deliberately does not apply, and the reason
belongs in the code.

A backbone that does not implement the projection must refuse a corpus with
`continuous_dim > 0` rather than silently ignore the vectors. The bundled model implements it;
`imprinter_extensions.progen` refuses, since its pretrained embedding has no such projector.

## 4. Batch assembly

`ImprintedPack.record(r)` returns the record's slice of `embeds` alongside its tokens, using
`cont_off`. `get_batch_records` pads the continuous block with zeros and carries a boolean mask of
which positions are continuous, because the model needs to know where to replace. The mask is
derivable from `tokens == continuous_id`, so it is computed rather than stored.

## 5. What does NOT change

The imprint. All five routes, every extractor, the statistics, the floors, the predicates. A
coordinate over a continuous corpus works exactly as over a discrete one — `phase`, `patch_row`,
`modality` are ordinary coordinates read by ordinary extractors. **The research question is
unchanged**; only the kind of thing occupying a position is new.

## 6. The test that protects everything already measured

Every existing result rests on the discrete path. So: for a corpus with `continuous_dim == 0`,
the forward pass, the batch assembly and the pack loading must be **bit-identical** to the
current code — asserted with `torch.equal`, not `allclose`, exactly as the five routes assert it.
A corpus with no continuous positions must not pay a tensor operation for the feature's
existence.

Plus: a round-trip test (vectors stored and recovered at the right positions), the projection
receiving gradient, a refusal when `embeds.npy` is absent, and a refusal from a backbone that
cannot project.

## 7. Limits and non-goals

- **One continuous stream per corpus.** Two different continuous inputs at different positions
  (patches and proprioception) would need a second dimension and a second projection. Not built;
  say so rather than half-supporting it.
- **No "add" mode.** Ruled out above. A position carrying both a symbol and a vector is not
  expressible, and proprioception beside a discrete action token is therefore out of scope.
- **float16 only.** The vectors are inputs, not parameters; if a corpus needs more precision it
  should say so and the format can gain a dtype.
- **A continuous position is still a TARGET, and nothing here changes that.** `y` is `x` shifted
  by one, so at a position whose *next* position carries a vector the model is trained to predict
  the reserved id out of the vocabulary. That is trivially learnable — the reserved id's positions
  are structural, not semantic — so it costs capacity for nothing and, worse, it dilutes the
  reported nats/token with positions whose prediction is free. On a VLA where most positions are
  image patches, **most of the loss would be this**, and a headline nats/token would be mostly
  a measure of how quickly the model learned where the patches are.

  Found during implementation; the design did not anticipate it. **Owner's ruling, 2026-10-25:
  mask them.** `y` is set to `-1` (ignore_index) wherever the true next token is the reserved id,
  so the loss runs over the positions that carry meaning and nats/token keeps meaning "nats per
  predicted symbol" — the same thing it means on every other corpus here, and therefore
  comparable across rounds. The rejected alternative was to score every position, which would
  have made a VLA headline mostly a measure of how quickly the model learned where the patches
  are.

  The masking is confined to a continuous corpus: `test_a_discrete_corpus_scores_every_target`
  pins that a pack with no vectors scores exactly the targets it scored before this existed.
- Not in this design: the VLA pack builder itself, action tokenisation, the LIBERO data path, or
  closed-loop evaluation. Each is built against this contract afterwards.
