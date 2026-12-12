# Imprinter — the agent API

The surface an automated researcher drives. It does not exist in topos; this is the piece
designed from scratch, against the failures topos recorded.

## 0. Principles

1. **Everything is declared before anything runs.** A proposal carries its hypothesis (text and
   a machine-checkable predicate), its arms, its contrasts, its seeds and its noise floor. It is
   hashed into a family id and frozen. The verdict is computed by the harness against the
   predicate; the loop never writes it.
2. **Refusal is the ordinary answer.** A bad proposal is refused with codes and reasons the loop
   can act on. The codes are topos's failure catalogue (`imprinter/agent/api.py: Refusal`).
3. **Results are data with their caveats attached.** Each contrast row carries its q-value, its
   minimum detectable effect, whether its curves are still moving, the arms' plane and parameter
   costs, and the assumed-learning-rate flag. The loop cannot receive a number without its
   qualifier.
4. **The ledger is in every report.** Every family ever proposed in the campaign — refused,
   abandoned, running, complete — is listed, so "family 7 of 23" is part of what "q < 0.05"
   means.
5. **The harness owns time.** It decides when a family is complete (every seed of every
   contrasted arm at the schedule's final step) and refuses to be read early except with an
   explicit `partial` flag that marks the report non-reportable.

## 1. Objects

**Campaign settings** — one file per campaign, `campaigns/<name>/campaign.json` in the repo (its `root` field names the runs directory): the corpus, the
fixed `Geometry` and `Schedule` every family in the campaign shares, the floor source, the
cards it may use and its GPU-hour budget. `SearchSpace` is read from it; `BUDGET` refuses
against it; `search` stops when the budget is spent.

All in `imprinter/agent/api.py` and `imprinter/stats/family.py`; JSON on the wire.

**`SearchSpace`** — what the loop may propose from. Produced by `Harness.space()`:
corpora; registered extractors with their kind, lookahead, provenance, params and width;
sites; kinds; inference modes; registered streaming parsers; the campaign's fixed geometry and
schedule; seeds available; floor sources; cards; GPU-hours remaining; and the ledger entries of
every prior family in the campaign. Everything in it is something the harness can build and
validate without a human.

**`Proposal`**:
```json
{
  "campaign": "chat-speaker-site",
  "hypothesis": {
    "text": "On chat, the speaker bit (an absolute, categorical payload) is better carried by an
             input embedding than by rotary planes; depth (a relational payload) is not.",
    "predicate": "mean('speaker@embed vs speaker@rotary') < 0 and won('speaker@embed vs speaker@rotary') >= 4
                  and not (mean('depth@embed vs depth@rotary') < 0 and q('depth@embed vs depth@rotary') < 0.05)"
  },
  "arms": {
    "seq":              {"spec": "...Spec JSON: seq on 16 geometric planes..."},
    "speaker@rotary":   {"spec": "...seq + speaker CATEGORICAL ROTARY 2 planes..."},
    "speaker@embed":    {"spec": "...seq + speaker CATEGORICAL EMBED rows 2, zeros..."},
    "depth@rotary":     {"spec": "...seq + depth METRIC ROTARY 2 planes..."},
    "depth@embed":      {"spec": "...seq + depth METRIC EMBED rows 23, zeros..."}
  },
  "contrasts": [
    {"a": "speaker@embed",  "b": "speaker@rotary", "label": "speaker@embed vs speaker@rotary"},
    {"a": "depth@embed",    "b": "depth@rotary",   "label": "depth@embed vs depth@rotary"},
    {"a": "speaker@rotary", "b": "seq",            "label": "speaker@rotary vs seq"},
    {"a": "speaker@embed",  "b": "seq",            "label": "speaker@embed vs seq"}
  ],
  "seeds": [0, 1, 2, 3, 4],
  "floor": {"source": "pooled:chat", "sd_paired": 0.006},
  "parent": null
}
```
Each arm's spec is a full `Spec` (docs/DESIGN.md §3). Arms share corpus, geometry and
schedule; the family validator refuses otherwise.

**`Accepted`** — `family_id`, warnings (every `warn`-level finding from every arm, e.g.
`COINCIDENCE_ONLY`, `LR_UNSMOKED`, `SLOW_KERNEL`), per-arm costs (rotated planes, idle planes,
imprinter parameters, slow-kernel flag), estimated GPU-hours.

**`Refused`** — `family_id` (so the refusal is in the ledger under the same id a retry would
get), a tuple of `(Refusal, reason)`, and any warnings collected before the refusal.

**`Status`** — per arm, per seed: pending / running / done / failed, last step, ETA.

**`FamilyReport`** (`imprinter/stats/score.py`) — rows, verdict, predicate, hypothesis text,
arm costs, flags, ledger position, `partial`. A row:
```json
{"contrast": "speaker@embed vs speaker@rotary",
 "result": {"n": 5, "mean": -0.0112, "sd": 0.0041, "se": 0.0018, "t": -6.1, "p": 0.0036,
            "won": 5, "ci95": [-0.0163, -0.0061], "verdict": "SEPARATED",
            "slope_a": -0.00004, "slope_b": -0.00001, "flags": []},
 "q": 0.0144, "mde": 0.0075, "below_resolution": false, "still_moving": false}
```
plus, in `flags`: `ASSUMED_LR` if any arm's schedule has `lr_smoked=False`; `STREAM_MASK:<name>`
when a contrast used a mask; `PARTIAL` when read early. Three fields are on every report
whatever the rows say: `family_statement` (what the correction family is and what it
excludes, in words), `overrides` (every acknowledged refusal, with threshold and measured
value), and `proxy_note` ("the metric is a proxy; separability is not importance").

## 2. The flow

```
space()  ->  propose(P)  ->  Accepted(fid) | Refused(codes)
              (builds every arm's caches first, CPU only, so the
               stats-dependent refusals arrive here, never later)
                                 |
                              run(fid)   (enqueue (arm, seed) jobs)
                                 |
                              status(fid) ... until complete
                                 |
                              results(fid)  ->  FamilyReport (verdict computed)
                                 |
                       next propose(P', parent=fid)
```
`Harness.search(proposer)` runs this loop for a proposer callable
`(SearchSpace, [FamilyReport]) -> Proposal | None`, until the proposer returns `None` or the
campaign's GPU-hour budget is spent. There is no family-count cap (§5). The harness, not the proposer, decides when
a family is complete and what its verdict is.

## 3. What a loop can propose

Within one family, any set of arms that differ only in their coordinates:

- a new **coordinate**: any registered extractor with any legal (kind, site) and any allocation
  that fits the head; vector coordinates by `width`; a level of a path by `path_level`;
- a new **site** for a known coordinate — the move finding 1 says to always have in reach;
- a new **allocation**: more or fewer planes, a different ladder ratio, placement by layers or
  heads, a learned one-sided offset on a boolean mask;
- a **control**: `shuffled(of=...)`, `constant`, which the family must pair with the coordinate
  they control for;
- a **contract variant**: the same coordinate `WITHHELD(0.3)` instead of `FROM_PREFIX`, with
  the scorer evaluating both with and without it;
- an **estimated** coordinate, once its estimator's accuracy has been measured through
  `contract.run_estimator` and written into the spec.

Across families: a child family with `parent` set, proposing on the basis of the parent's
report. The parent stays in the ledger with its own verdict; nothing is edited.

## 4. What the harness refuses

**Every refusal that depends on measured data is decided at `propose`, not at `run`** (ruled
2026-10-13). `propose` runs `build` for every arm — extraction, stats, the causality audit;
CPU only, cached, so a second proposal on the same coordinates costs nothing — and validates
against those stats. An accepted family can then fail only for compute reasons
(`DEVICE_UNAVAILABLE`, `CARDS`) or a run failure, never because its data turned out to break a
rule it was already checked against. The price is that a proposal on a new coordinate takes as
long as one extraction pass.

| code | triggered by | the measured reason |
|---|---|---|
| `SPEC_INVALID` | any `error` finding from `Spec.validate` | — |
| `ILLEGAL_SITE` | a `refuse` entry in the legality table (none today; the table has the slot) | — |
| `PLANES_EXCEED_HEAD` | rotated planes in one (layer, head) cell > head_dim/2 | `rope_pos.py:755-763` refuses the same, per mode |
| `INFERENCE_CONTRACT` | `task="generate"` with a coordinate `NONE` or `FROM_SOURCE` at inference | depth present in training, absent at generation: 3.30% worse than sequence-only, 0/10 seeds (`appendix.md:90`) |
| `ESTIMATOR_UNMEASURED` | provenance `ESTIMATED` without a named estimator and its accuracy | 17%-accurate depth: 7.2% worse than no coordinate (`paper:396-399`) |
| `ALIASING` | > 1% of tokens beyond the slowest plane's wrap (acknowledgeable; the override is recorded) | parity ids max 602 at a 318 wrap → 3 planes (`config/py_parityid.py:13-15`) |
| `ABSENT_CLASS` | CATEGORICAL on ROTARY with > 25% ABSENT (acknowledgeable; the override is recorded) | `rope_ref_slot`: presence flag learned instead of identity |
| `LOOKAHEAD` | `FROM_PREFIX` declared, > 1% of values depend on later tokens | `stream_depth_eval.py`'s question, answered at build |
| `UNPAIRED_SEEDS` | < 2 seeds, or repeated seeds | paired test needs n ≥ 2; the sign across seeds carries more than the mean (`paired.py:6-11`) |
| `SCHEDULE_MISMATCH` | arms with different schedule or geometry | "A hand-edited family of configs is how an arm ends up with a different warmup than its baseline and nobody notices" (working repo `make_mix4_configs.py:5-8`) |
| `STREAM_MISMATCH` | arms on different token streams, no `mask` on the contrast | ~70% of the tags pack is markup (`config/webc_html_depth.py:15-19`) |
| `CONTROL_UNPAIRED` | a CONTROL coordinate with no arm carrying the coordinate it controls for | a shuffled-depth result means nothing without true depth beside it |
| `DUPLICATE_ARM` | same family id, or an arm_id already queued | — |
| `NO_PREDICATE` | hypothesis without a predicate | no verdict can be computed |
| `NONE_SITE_UNREFERENCED` | a `Site.NONE` coordinate no `offset_on` names | NONE exists for the offset mask only |
| `POST_HOC_CONTRAST` | an attempt to add a contrast to a family with results | the family is the correction's denominator |
| `RAGGED` | `results` on runs at different steps | `paired.py:152-167`: +1.03 ± 3.24 "looked like a result, not like a bug" |
| `PARTIAL_READ` | `results` before every seed of every contrasted arm is at the final step, without `partial=True` | `audit_paper_numbers.py:1251-1258` refuses numbers beside "in progress" |
| `BUDGET` | GPU-hours over the campaign's allowance | — |
| `CARDS` | more devices than the machine file allows, or an excluded one | the machine file (`~/.config/imprinter/machine.toml`) |
| `DEVICE_UNAVAILABLE` (alias `GPU_UNAVAILABLE`) | `run` when the machine has no device of `Campaign.device`'s kind, or its machine file leaves none usable (`run` resolves `"auto"` once and gives every job the concrete kind, so a job that later finds no such device fails rather than falling back to the CPU) | the driver mismatch (cleared 2026-10-13) |
| `BACKBONE_NOT_ALLOWED` | `propose` with a `Spec.backbone` outside `Campaign.allowed_backbones` (refused before import) | the scorer-boundary ruling, applied to the model body |
| `FAMILY_MIXED_ENV` | `results`/`score` when the family's runs' `train.jsonl` headers differ in `device` or `precision` | a contrast must differ in the imprint only; bf16 against fp32 is a second difference |
| `CACHE_MISSING` | `train` for a coordinate not built | `topos_data.py:104-110, 130-136` refuse a missing sidecar "rather than training an arm with no coordinates" |

Warnings (returned, never block): `COINCIDENCE_ONLY`, `EQUAL_SPACING`, `REL_IS_EQUALITY`,
`CYCLIC_LADDER`, `SLOW_KERNEL`, `LR_UNSMOKED`, `READ_ONLY_COORDINATE`, `LOW_ACCURACY`.

## 5. What a loop cannot do, and how that is enforced

- **Read a result and then decide what the hypothesis was.** The predicate is in the family
  hash; the verdict is computed from it.
- **Add the contrast that happened to come out significant.** `POST_HOC_CONTRAST`; a child
  family is the only way, and the ledger shows both.
- **Compare a finished run with an unfinished one.** `RAGGED` / `PARTIAL_READ`.
- **Quote a below-resolution null as evidence of equivalence.** `below_resolution` is on the
  row; the paper's own "a tie is evidence that sharing is cheap, not proof that it is free"
  (`paper/depth-perception.md:319`) is the model.
- **Quote an unconverged endpoint as a converged gap.** `still_moving`.
- **Train on a coordinate it cannot have at generation while claiming a generation result.**
  `INFERENCE_CONTRACT`.
- **Re-run an arm under a new name.** `arm_id` is content-hashed.
- **Change the learning rate per arm.** Schedule is family-wide; `LR_UNSMOKED` is carried.
- **Hide how many families it took.** The ledger position and the `family_statement` are in
  every report; there is no max-families budget (ruled: a budget is either too high to matter
  or too low to be legitimate, and invites splitting a campaign to reset the counter).
- **Silently override a refusal.** `acknowledge` turns a threshold refusal into a warning that
  names the threshold and the measured value, and the report lists every override.
- **Read "separable" as "matters".** `proxy_note` on every report.

**Agent-written components are linted, and the lint is not a sandbox.** A local `file:`
component (an agent's coordinate or injection) is checked when it is loaded and again at propose
(`resolve.guard_imports`, by role): an import allowlist (numpy, math, `imprinter.api`, typing,
dataclasses, functools, `__future__`; torch, torch.nn and torch.nn.functional for injections and
backbones only), no `open`/`exec`/`eval`/`compile`/`__import__`/`globals`/`vars`/`__builtins__`,
no file-I/O attribute anywhere in a chain (`np.load`, `np.lib`, `tofile`, `torch.save`,
`torch.serialization`...), no reaching `os`, `sys`, `subprocess`, `pickle`... by any route, and
no dunder access beyond `__init__` and `__call__`. A violation is refused `component_unresolved`
with the file, line and reason. The leak canary backs the lint up at propose by measuring what a
coordinate predicts. Agent-written code still runs in the training jobs, as the invoking user: the
lint catches mistakes and obvious misuse, not a determined author.

## 6. CLI equivalents

```
imprint validate spec.json                      # Spec.validate, exit 1 on error
imprint build    spec.json                      # caches + stats + causality + contract
imprint train    spec.json --seed 3 --out runs/<arm_id>/s3
imprint score    <family_id> --campaign PATH [--partial]   # FamilyReport as JSON
imprint search   proposer.py --campaign PATH    # Harness.search; PATH is a campaign.json
imprint ledger   --campaign PATH                # PATH is a campaign.json
```

## 7. Honest limits of this API

- It controls the false discovery rate **within** a family. Across a campaign it discloses
  (ledger) and does not control (DESIGN.md §12.3).
- Its contract checks are against **its own** streaming parsers; a deployment parser is a
  residual stated in words.
- The `still_moving` rule is a heuristic with a home, not a convergence test.
- It measures separability on a proxy metric. Whether a separable effect has downstream value
  is outside the harness (DESIGN.md §12.7).
- A proposer can still declare a wrong `kind`. The harness can check that a CATEGORICAL
  coordinate has few distinct values, or that a METRIC one is dense, and warn; it cannot know
  what a value means. The declaration is in the spec and is reviewable.

## Running an autoresearch agent

imprinter runs a research agent the conventional way (karpathy/autoresearch): a coding agent is
started in the campaign folder with its permissions disabled, and told "have a look at
program.md and kick off the campaign". It works until the budget is spent. No human intervenes.

**What the agent may edit.** Only `components/` (its coordinates and injections, as `file:`
components), `proposals/` (one JSON file per family) and `notes.md` (its memory). The imprinter
package, the campaign file, the specs it did not write and everything under the campaign root
(`/mnt/ai/imprinter/runs/<campaign>`: ledger, families, runs) are read-only to it **by rule**.

**The commands it runs**, each its own process, each printing JSON:

    imprint space   --campaign campaign.json        # what may be proposed, budget left, runs done
    imprint propose proposals/NNN.json --campaign campaign.json
    imprint run FID --campaign campaign.json --wait # queue the missing runs, block until finished
    imprint status  FID --campaign campaign.json
    imprint results FID --campaign campaign.json    # the scored family; refused until complete
    imprint lookup  ...                             # the no-model lookup baseline

`imprint wait FID` blocks on its own: exit 0 when the family is complete (and prints its report),
1 when it failed, 2 on `--timeout-h`.

**Keep or discard.** A family whose pre-registered predicate is True is kept: the agent commits
its `components/`, `proposals/` and `notes.md`. Anything else (False, refused, failed) is
discarded: the agent restores `components/` and `proposals/` to HEAD and cleans their untracked
files. `notes.md` is never reset, so a discarded family's lesson survives into the next commit.

**`results.tsv`** (untracked, in the campaign folder) is the ledger rendered as a table: one row
per family in a terminal state (`complete`, `refused`, `failed`), with columns `family_id`,
`commit`, `verdict`, `mean`, `q`, `status`, `description`. It is rewritten in full after every
terminal event, so it cannot drift from the ledger, which remains the record. `mean` and `q` are
the family's first contrast.

**The branch.** The agent works on its own branch in a git worktree
(`autoresearch/<campaign>`), not in a nested repository, so its commits and resets touch nothing
else and the audit of the harness is one line: `git diff --stat <base>..autoresearch/<campaign>
-- imprinter/`. The `imprint` it runs is the venv's editable install of the main checkout, so an
edit to the worktree's own copy of `imprinter/` changes nothing that runs (and the audit shows it).

**Who proposed what.** `IMPRINTER_AGENT`, a JSON object such as
`{"name": "claude-code", "version": "...", "model": "..."}`, is set by the launcher and recorded
on every ledger entry (`"unknown"` when unset). It is provenance, not a security control. Each
entry also records the campaign checkout's commit when the family was proposed.

**Any CLI agent works.** Nothing here depends on one: Claude Code
(`claude -p "Have a look at program.md and kick off the campaign." --dangerously-skip-permissions`)
or Codex (`codex exec ... --dangerously-bypass-approvals-and-sandbox`) run the same brief.

**The risk, stated plainly.** With permissions off, the agent's shell commands and its components
run as the invoking user, with that user's files, network and GPUs, exactly as in the standard
autoresearch setup. The read-only rules are rules, not walls. What makes a violation visible
rather than impossible:
- the harness owns scoring, the statistics allowlist and the verdict; scoring never runs in a
  process that loaded agent code (`SCORER_CONTAMINATED`), and agent components are built in a
  child process;
- the component lint and the leak canary run at propose;
- the ledger is hash-chained, and run logs and family files are hashed at completion;
- after the run, `git diff` audits the imprinter repository, and a clean-checkout
  `imprint reproduce` of the confirmation family retrains it independently. That retrain, not
  the ledger, is the real check.
