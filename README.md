# Imprinter

An **imprinter** is the component that stamps per-token metadata onto a model's input before the
model ever sees the tokens: the thing that decides what a model is told about each token beyond
its identity. Every transformer has one. Today it is trivial — it emits the sequence index — and
it is hidden inside the position-embedding table or the rotary buffer, where nobody treats it as
a design surface.

This harness makes that channel a first-class object you can declare, cache, inject at a chosen
site, and measure. The thesis it exists to test is that the channel can carry much more than an
index; that the metadata is usually **declared by the data's own format** (an AST, a DOM, a
spreadsheet grid, a chat role line) rather than something the model must infer; and that
computing it outside the model is cheap.

*Not* **weight imprinting** (Qi, Brown & Lowe, *Low-Shot Learning with Imprinted Weights*, CVPR
2018), which initialises classifier weights from embedding activations for few-shot learning. The
two share a word and nothing else.

**Experiments live in a separate repository.** This one is the tool. The corpora, the domain
extensions, the campaigns and the findings are at
[imprinter-research](https://github.com/wrodenbusch/imprinter-research).

## What it does

It lets a researcher — or an agent loop — **propose, run and score positional-metadata
experiments without hand-writing a config per arm.** That is the design constraint everything
else serves.

A **spec** names coordinates. Each coordinate has four parts:

| part | what it is |
|---|---|
| `extract` | a registered function from declared structure to a per-token value, run once and cached |
| `kind` | `ORDINAL` · `METRIC` · `CATEGORICAL` · `CYCLIC` — what the value means; constrains which sites are legal |
| `site` | `ROTARY` · `EMBED` · `LOGIT_BIAS` (· `NONE` for a mask another coordinate references) — where it enters the model |
| `allocation` | planes / table rows / bias buckets, and how they are parameterised |

plus `provenance` (declared / derived / estimated / control) and `at_inference` — the
train/inference contract, which the harness **checks rather than assumes**.

Four verbs:

```
imprint build    extract and cache coordinates, audit causality
imprint train    one arm, one seed
imprint score    a pre-registered family: paired seeds, false-discovery-rate correction,
                 a stated resolution floor, an audit that regenerates every number from logs
imprint search   an agent loop driving the other three, through docs/AGENT-API.md
```

The scoring path is the point of the tool as much as the injection path. A family is
**pre-registered** — arms, contrasts, seeds and a resolution floor are fixed before any run — and
the audit regenerates every reported number from the training logs rather than trusting a summary.

## Data-neutral by construction

A kind of data enters only through components that a spec names by import path: a format, a
coordinate, an injection, a statistic, a backbone. Each is a decorated function (`@api.format`,
`@api.coordinate`, …) named as `pkg.mod:name`, or — for a campaign's own throwaway code — by file
and content hash (`file:x.py:name#sha256=…`). **The core never imports an extension**, and
resolution checks the pins before it imports anything.

See [docs/design/extension-contracts.md](docs/design/extension-contracts.md) for the contract an
outside package implements, and [docs/PORTING.md](docs/PORTING.md) for bringing your own model
body.

Generic, and so part of the core: `dompath`, the self-describing "fields" format, and the
`field` / `fields` / `shuffled_field` coordinates. Domain-specific formats (proteins, Python ASTs,
DNA, chat) are extensions and live in the research repo.

Two honest gaps: the generic `grid` and `reference` extractors in `imprinter/extract/` are
**signatures, not implementations**. Grid-shaped data is handled today through the `fields` format
instead.

## Layout

```
imprinter/
  spec.py          Spec, Coordinate, Kind, Site, allocations, InferenceRule, validate()  [stdlib]
  legality.py      the kind x site legality table                                        [stdlib]
  structure.py     the declared-structure contract extractors read
  extract/         registry + extractors (seq, depth, tree, controls implemented)
  cache.py         run-once cache keyed by (corpus, extractor, version, params)
  contract.py      train/inference contract checks (prefix recompute, withhold, estimators)
  pack.py          record-indexed loader serving {coordinate: tensor}
  formats/         the self-describing "fields" pack format
  sites/           rotary / embed / logit_bias injection modules (torch)
  model.py         ImprintedGPT, the bundled backbone; build(spec)
  splice.py        grafting an imprint onto a pretrained body
  machine.py       the machine file, device choice, precision
  stats/           paired.py (t-dist), family.py (pre-registration, BH, floor, ledger),
                   score.py (verdicts), audit.py (regenerate numbers from logs)
  claims.py        the claim-file parser used by the research repo's primers
  queue/           runqueue.py, add_jobs.py, env.py
  agent/           Harness, Proposal, Accepted/Refused, SearchSpace, canary, isolation
  verbs/           build / train / score / search
  campaign.py      campaign pinning and arm compatibility
  dashboard.py     a read-only run dashboard
  cli.py           the `imprint` command: validate, build, train, score, search, run, status,
                   wait, results, ledger, pin-campaign, open, close, export, reproduce, lookup,
                   decode, propose, fetch, weights, publish, publish-library, dashboard, space
                   (`imprint --help` is the authoritative list)
```

## Setup

```
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'    # not the system Python
.venv/bin/python -m pytest -q
.venv/bin/python -m imprinter.cli validate examples/py_depth.json
```

**561 tests: 544 pass and 17 skip** in a fresh virtualenv with nothing but this package
installed — verified by building exactly that and running them. The 17 skip because they need
something this repo does not ship: a reference implementation tree, a built corpus, the
extensions, or a CUDA device. `tests/refs.py` lists the `IMPRINTER_TEST_*` environment variables
that point them at your own copies; everything else runs against synthetic corpora the fixtures
build on the fly.

## Runs on whatever torch runs on

Device and precision are chosen by torch: `--device auto` (the default) uses cuda (ROCm
included), then mps, then cpu, and trains in bf16 where supported, else fp16 with a GradScaler on
cuda, else fp32. The train log's header records both.

A machine's limits — which devices, how many jobs at once, which to leave alone — are not in the
code. They live in `~/.config/imprinter/machine.toml` (or `$IMPRINTER_MACHINE`), and with no file
every visible device is used:

```toml
devices = [0, 1, 2]             # or "all"
max_concurrent = 3
exclude = [3]
foreign_process_check = true    # a GPU running a process we did not start is not free
```

## Publishing a result

`imprint publish FAMILY --campaign C --repo ORG/NAME --dry-run` stages one finished family as a
Hugging Face dataset repo — the shareable experiment file, a dataset card, Parquet tables of the
contrasts, per-seed values and curves, and optionally safetensors weights — and prints what would
be uploaded. Without `--dry-run` it uploads, private by default.

It refuses anything carrying a local path, a secret or a pickle; data whose licence does not allow
redistribution; and an existing public repo. A permissive code licence does not make a corpus
publishable, so each extension declares its own terms.

## Licence

MIT, **for the code only**. Every corpus keeps its own terms, which are stricter and are enforced
separately by `imprint publish`.

## Provenance

Some modules were copied from the sibling project *topos* rather than reimplemented, and each
says so in its docstring: `stats/paired.py`, `queue/runqueue.py`, `queue/add_jobs.py`,
`sites/rotary.py`. There is no runtime dependency on topos.
