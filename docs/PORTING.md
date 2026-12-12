# Imprinter — porting topos

How topos's four corpora and its coordinate variants map onto the spec, and where they do not.
Rule from the brief: *a spec that cannot express a coordinate we already ran is a failed
design.* Each row below says whether it is expressible, and the last section lists the misfits.

## 1. Corpora → `Corpus` + `Structure`

| topos pack (release `config/`) | render | structure sidecar | `Corpus` |
|---|---|---|---|
| `py_ast_423k` (16 configs) | compact prefix AST serialisation, identifiers renamed | `_dompath` (tok_node, node_path, node_off, tok_within, tok_slot) + source `treepos_v3` (node_ref, node_field) | `Corpus("py", pack, structure, "astcompact", 1024, 32768, eot)` |
| `sheet_values_v2` (9), `sheet_values`, `sheet_vanilla*` | cell values, TAB/NEWLINE separators; spine root→sheet→row→cell | `_dompath` + tok_ref_sheet/row/col | `render="values"` / `"vanilla"` — two corpora, two streams |
| `web_whole_b2048` (6), `web_c4html_text_gpt2_b4096*` (11), `web_text_full_v3` | visible text, markup stripped | `_dompath` | `render="text"`; block 2048 / 4096 |
| `web_tags_b8192` (2) | same pages with `<tag>…</tag>` in the stream | `_dompath` | `render="tags"` — a different stream; contrasts against `text` need `mask="visible"` |
| `web_whole_b2048_marked` | compact depth-change markers in the stream | `_dompath` | `render="marked"`; same rule |
| `chat_wildchat_b2048_causal` (working repo `chat_c_*`; the release's 4 configs use `chat_wildchat_b2048`) | role line + content, Markdown parsed **causally**: each token's node is what a parse of the text up to that token assigns | `_dompath` (turn→section→blocks) | `render="chat"`; **the causal pack is the one ported** (ruled 2026-10-13) |
| `mix4_b4096` and its derivatives | four corpora token-balanced in one pack, vocab 83,072 | `_dompath` + per-record corpus id | `record_corpus` in `Structure` |

`Structure.open` accepts both sidecar layouts (`_dompath`: `tok_node`, `node_path`,
`node_off`, `tok_within`; `_treepos_v3`: `tok_causal`, `node_parent`, `node_depth`,
`node_sib`, `node_off`) and fills in whichever table the other lacks; the two layouts carry the
same information (`topos_data.py:111-114` vs `204-208`).

**Chat uses the causal pack.** The release's chat pack parsed whole messages, and CommonMark
decides some structure from later lines (loose lists, table delimiter rows, setext headings):
2.8% of message tokens carried a node a generator could not know yet, which cost depth all of
its chat gain at generation (working repo `config/chat_c_depth.py:1-6`,
`causal_chat_pack.py`, `stream_depth_eval.py`). The harness's `LOOKAHEAD` check (> 1%) would
refuse the original for any `FROM_PREFIX` coordinate. Reproducing a released chat number bit
for bit needs the original pack and is not a goal.

Derived packs are **not** ported as corpora. Every one of the 26 is a coordinate (next
section) over its parent's structure.

## 2. Coordinate variants → specs

Geometry for the 4.7M cells is `Geometry(6, 2, 256)` → head_dim 128, 64 planes; Web-L is
`Geometry(10, 4, 512)` (`config/web2_rope_leaf.py:10`). "seq16" below means
`Coordinate("seq", seq, METRIC, ROTARY, RotaryAllocation(16, spectrum="geometric",
presence=False, learned=False))`. All inference rules are `FROM_PREFIX` with the corpus's
streaming parser unless stated.

| # | topos arm (config) | coordinates in the spec | expressible? |
|---|---|---|---|
| 1 | `none` | no coordinates | yes |
| 2 | `learned` (nanoGPT `wpe`) | `seq` METRIC **EMBED** rows=block_size init=normal | yes |
| 3 | `rope_seq` | seq16 | yes |
| 4 | `rope_graph` | `path` ORDINAL ROTARY 2 planes/level, width 22, presence | yes |
| 5 | `rope_both` | seq16 + #4 | yes |
| 6 | `rope_leaf` / `rope_all` | #4 (+seq16) + `within` METRIC ROTARY 4 planes, ladder_ratio 4 | yes |
| 7 | `rope_depth` (`py_depth`, `webc_depth`, `chat_depth`) | seq16 + `depth` METRIC ROTARY 2 planes, presence=False (`rope_pos.py:920-939`: no theta) | yes |
| 8 | `depth_emb` (`py_depthemb`, `webc_depthemb`) | seq16 + `depth` METRIC **EMBED** rows 23 init=zeros | yes |
| 9 | `depth_bias` rel / abs (working repo `webc_depthbias*`; **never trained in either tree**) | seq16 + `depth` METRIC **LOGIT_BIAS** form rel/abs | yes; no quality result exists to port |
| 10 | `rope_rel` (`*_rel`) | seq16 + #4 + #7's depth group | yes |
| 11 | depth + rank (`*_drank`) | seq16 + `depth` 2 planes + `rank` ORDINAL 2 planes | yes (two scalars, not a 2-wide path) |
| 12 | depth + parent tag, per-depth / global / 3-plane (`*_dparent`, `*_dparentg`, `sheet_dparentg3`) | seq16 + `depth` + `parent_tag(per_depth=…)` CATEGORICAL ROTARY 2 or 3 planes | yes — the validator warns `COINCIDENCE_ONLY` and would have flagged the 3-plane need from stats (p99 1,000+ tags) |
| 13 | depth + rank + parent tag (`py_drankparent`) | #11 + #12 | yes |
| 14 | parity ids (`py_parityid`) | seq16 + `parity_id` CATEGORICAL ROTARY width 2, 3 planes + `depth` 3 planes | yes; `ALIASING` reproduces the by-hand 2→3 plane decision |
| 15 | statement grid ± depth (`py_stmtgrid*`) | seq16 + `stmt_ordinal` METRIC 2 planes + `stmt_offset` METRIC 4 planes ratio 4; `+ depth` | yes (ruled: two scalars, §3A) |
| 16 | chat grid ± Markdown depth (`chat_grid*`) | seq16 + `exchange` METRIC 2 + `speaker` CATEGORICAL 2 + `within` 4 planes ratio 4; `+ depth` | yes; and `speaker` at EMBED is one spec away — the experiment the brief's finding 1 asks for |
| 17 | sheets grid / top level (`sheet_grid` = `_lvl3`, `*_toplevel` = `_lvl1`) | seq16 + `path(levels=3)` or three `path_level(k)` coordinates; `path(levels=1)` | yes |
| 18 | symbol slot (`py_ref_slot`) | seq16 + #4 + `slot(gate="carry")` CATEGORICAL ROTARY 2 | yes; **refused by `ABSENT_CLASS`** at 57% absent unless `acknowledge=("ABSENT_CLASS",)`, in which case the report records the override — the pattern that lets a reproduction through while flagging it |
| 19 | grid pointer (`sheet_ref`, `rope_ref_path`) | seq16 + #4 + `ref_target(axes=(1,2), own_if_absent=True)` ORDINAL ROTARY width 2, 2 planes each | yes (as the control it turned out to be) |
| 20 | anchor (`sheet_ref_anchor`) | seq16 + `anchored(base="path", mode="prefix", prefix_levels=3)` in place of #4 | yes, zero extra planes, as it ran |
| 21 | Python anchor whole / splice (`py_anchor`, `py_splice`) | `anchored(mode="whole")` / `anchored(mode="splice")` | yes; both kept so the lost one can be a control |
| 22 | ref delta (`sheet_ref_delta`) | #20 with `RotaryAllocation(..., offset_on="is_ref")` + `is_ref` CATEGORICAL **NONE** (`NoAllocation`) | yes (ruled: `Site.NONE`, §3B) |
| 23 | `tree` (additive, `topos_tree`) | `node_ordinal(of="self")` CATEGORICAL EMBED rows 2048 init=normal; `node_ordinal(of="parent")` EMBED `share_table_with="own"`; `depth` EMBED rows 49; `rank` EMBED rows 64 | yes (`tree_pos.py:60-67` constants become `rows`) |
| 24 | head split (`*_head_split`) | seq METRIC ROTARY 64 geometric `heads=(0,1)`; `path` 2/level + `within` 4 `heads=(1,2)` | yes |
| 25 | layer split / layer plan (`*_layer_split`, `py_layer_*`, `'ssttnn'`) | seq 64 geometric `layers="110000"`; `path`+`within` `layers="001100"` | yes |
| 26 | shuffled depth (`*_depthshuf`) | seq16 + `shuffled(of="depth", seed=0)` CONTROL | yes; `CONTROL_UNPAIRED` unless true depth is in the family |
| 27 | depth dropout 30/50% (working repo `webc_depthdrop*`) | #7 with `InferenceRule(WITHHELD, withhold_frac=0.3)` | yes |
| 28 | predicted / stale / constant depth (`gen_depth_eval.py` arms) | `estimated(of="depth", estimator="head")` with accuracy 0.17; `constant(value=median)` CONTROL | yes; `ESTIMATOR_UNMEASURED` until accuracy is in the spec |
| 29 | mix4 shared depth / per-corpus / depth+grid / rescaled | `depth` shared; four `masked(of="depth", corpus=k)` coordinates, 2 planes each; `path(levels=3)` for the grid corpora + `depth`; `depth` with a per-corpus scale param | yes (ruled: masked coordinates, §3C) |
| 30 | tags / marked renders (`webc_html_*`, `marked_*`) | ordinary coordinates on a different `Corpus.render`; contrasts need `mask="visible"` | yes, as corpora |

Thirty rows; after the rulings on A, B and C, 28 express directly and 2 are renders rather
than coordinates.

## 3. The misfits

**A. Per-component allocation on a vector coordinate — RULED: two scalars.** `stmt` was
`[statement ordinal, offset within statement]`: topos rotates the first on 2 planes at ratio 16
and the second on the 4 token-leaf planes at ratio 4 (`py_stmtgrid_pack.py` docstring, "HOW").
It is now `stmt_ordinal` and `stmt_offset` (`imprinter_extensions.pystmt`, named by `ExtractorRef.fn`), consistent with #11/#16 where
the grid axes are already separate coordinates and with the paper, which reasons about grid and
depth as separate coordinates. The path coordinate is the only vector that genuinely wants
uniform per-level treatment; everything else that was a "2-level path" in topos was two scalars
wearing a path's shape because `rope_both` was the only rotation available
(`config/py_drank.py:9-12`).

**B. The one-sided offset mask needs a carrier — RULED: `Site.NONE`.** `offset_on` names a
boolean coordinate, and for `rope_ref_delta` the `is_ref` mask must affect nothing but the
offset; at EMBED it would add a 2×n_embd table the original never had. `Site.NONE` with
`NoAllocation()` is in `spec.py`; `Spec._check_none_site` refuses (`NONE_SITE_UNREFERENCED`) any
NONE coordinate that no `offset_on` names, so it cannot become a general dumping ground.

**C. Per-corpus private parameters — RULED: masked coordinates.** mix4's `percorpus` arm is
four `masked(of="depth", corpus=k)` coordinates (`extract/grid.py`), each on 2 planes with its
own learned step. The fourfold plane cost stays visible in the allocation report rather than
folded into a flag, because the plane cost is what the four-corpus result is about ("costs four
times the planes", `depth-perception.md:319`). A METRIC coordinate ABSENT on 75% of tokens is
legitimate here — the token is not in that corpus — and `ABSENT_CLASS` applies to CATEGORICAL
coordinates only.

**D. The `tree` arm's node-ordinal table size.** `tree_pos.py:60` fixes `MAX_NODES = 2048` and
clamps; in a spec `rows` comes from the measured `max`. A ported arm must set `rows=2048`
explicitly to reproduce the clamp. Fine, but it is a reproduction detail a porter could miss.

**E. The sheets reference arms' pointer gate.** `rope_ref_path` keyed its selector on the row
alone; `rope_ref_anchor` requires every axis present (`rope_pos.py:941-1010`, with the measured
0-vs-16 token count). The `anchored` extractor implements the all-axes rule only; the row-only
rule is reproducible as a param if anyone wants the lost arm bit-exact. Not a design gap.

**F. Two things that are not coordinates.** `rope_decay=True` (the early cell-2 runs) is
`decay=True` on the allocation — expressible, kept for reproduction. `bucket_batching`,
`records_per_step`, `compile` are schedule, shared by the family.

## 4. Config-key migration

| topos key | becomes |
|---|---|
| `pos_mode` | the coordinate list (one spec per arm) |
| `pack` | `Corpus.pack` for base packs; a coordinate for derived packs |
| `rope_seq_planes` | `seq`'s `RotaryAllocation.planes` |
| `rope_levels`, `rope_planes_per_level` | `path`'s `width` (via `params.levels`) and `planes` |
| `rope_token_planes` | `within`'s `planes` (0 → no `within` coordinate; "idle planes" are simply unallocated) |
| `rope_rel_planes` | `depth`'s `planes` |
| `rope_slot_planes`, `rope_ref_planes` | `slot`'s / `ref_target`'s `planes` |
| `rope_layer_plan` | `layers` plans on two coordinates |
| `depth_emb`, `depth_bias`, `depth_bias_kind` | `depth` at EMBED / LOGIT_BIAS(form) |
| `rope_decay` | `decay` per allocation |
| `depth_dropout` | `InferenceRule(WITHHELD, frac)` |
| `seed`, `out_dir` | `imprint train --seed --out` |
| everything else | `Schedule` / `Geometry`, written once per family |

## 5. Not ported, on purpose

The paper (`make_appendix.py`, `make_figures.py`, `audit_paper_numbers.build`), the
understanding evals' category masks (corpus-specific; later as registered masks for
`Contrast.mask`), the Web-L cell's 536,000-step single-seed runs (a budget, not a coordinate),
and every `mix4_*.sh` / `*_run.sh` orchestration script (the queue and the ledger replace them).
