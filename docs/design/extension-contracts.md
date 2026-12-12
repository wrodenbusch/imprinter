# Extension contracts and shareable experiments — design

Status: approved in conversation 2026-10-14; this document records it. Float coordinates (§4.2) were added after approval, on the evidence cited there; the user was away and had asked for work to continue. Sub-project 1 of the
extension work (contract first; the file-type data pipeline and new components follow as their
own designs).

Evidence: two surveys run before this design was written — one of what the language-model data
ecosystem stores and how, one of how comparable small research tools accept outside code. Their
conclusions are the constraints stated below; the surveys themselves are not part of this repo.

## 1. Goal and constraints

Outside researchers must be able to publish, as ordinary Python packages, new **file types**,
**coordinates**, **injection methods** and **statistics**, and use them without forking
imprinter. A whole experiment must be shareable as **one file** that someone else can rerun and
get the same verdict from, when the data is public.

Rulings this design rests on (user, 2026-10-14):

- Authors are outside researchers publishing publicly, so the interface is versioned and
  imprinter refuses on mismatch rather than trusting.
- Low lift: no plugin system, no registry, no entry points. Follow what comparable tools do.
- The shared unit is the **experiment** (a family: arms, seeds, contrasts, hypothesis, floor).
- "Reproducible" means **same inputs, same verdict**: identical data bytes, code versions,
  settings, initial weights and record order, all checked before training; then the result is
  reported against the original within seed noise. Not bit-identical results (GPU training is
  not bit-reproducible; topos's own same-seed reruns spread sd 0.0023).
- Data is named as **raw documents by public ID pinned to a version**, and rebuilt.
- A missing or mismatched extension makes imprinter **refuse and print the install line**. It
  never installs code itself.
- Interface promise: **versioned; refuse on mismatch**. Imprinter supports the current and the
  previous interface version and breaks only in a new numbered version.

## 2. The mechanism: import paths

Every place a spec can vary behaviour is a **component reference**:

```json
{"fn": "package.module.name", "args": {"key": "value"}}
```

- `fn` is a dotted import path to a function or class. `args` are keyword arguments, JSON only.
- Imprinter's own pieces use the same form (`"fn": "imprinter.coords.depth"`), so built-in and
  outside code take one path. The extractor registry (`imprinter/extract/__init__.py`) and the
  parser registry (`contract._PARSERS`) are removed.
- A local file is allowed for unpublished work: `"fn": "./my_coords.py:indent_level"`, resolved
  relative to the spec file.

### 2.1 Component metadata

A component carries its metadata as a plain attribute set by a decorator. There is no global list:

```python
from imprinter.api import coordinate, Kind, Lookahead

@coordinate(api=1, version=2, kind=Kind.METRIC, lookahead=Lookahead.NONE)
def indent_level(rec, *, width=4):
    ...
```

The decorator sets `fn.__imprinter__ = {"api": 1, "role": "coordinate", "version": 2, ...}`.
The decorators are `format`, `coordinate`, `injection` and `statistic`, one per contract (§4).
`version` is the component's own semantic version. Bumping it is the author's statement that
the output changed. It enters the cache key and the arm id.

### 2.2 The resolver

One function, `imprinter.resolve.resolve(ref, *, base_dir) -> Resolved`, about 30 lines plus
checks:

1. Map `fn`'s top-level module to its installed distribution using
   `importlib.metadata.packages_distributions()`. If the spec carries a code pin (§3.2), compare
   the installed version against it **without importing**. On a mismatch, refuse and print
   `pip install '<dist>==<version>'` (or the pinned git URL and commit). Nothing is imported
   until every pin in the spec matches.
2. Import the module and get the attribute. Refuse on an import error, a missing attribute, a
   missing `__imprinter__`, or the wrong `role` for the field it was used in.
3. Check `api`. The current and previous interface versions are accepted; anything else is
   refused with the supported range.
4. Validate `args` against the callable's signature with `inspect.signature(...).bind`. An
   unknown or missing argument is refused at load time, not at use time.

Every component in a spec is resolved when the spec loads, before any build, proposal or
training step. A bad path is a refusal with a message, never a silent `None`. (OLMo-core's
`resolve_cls` returns `None` silently on a bad name, and that is the failure mode avoided here.)

### 2.3 What a component's identity is

A component's identity is `(fn, args, version)` plus the code pin of its distribution, or the
sha256 of its local file. Identity enters:

- **the cache key** for built values, replacing `(extractor name, version, params)`;
- **`Spec.arm_id()`**, so new code means a new arm, never a silent reuse of earlier results.

## 3. The shareable experiment file

### 3.1 Shape

One JSON file per experiment. Produce it with `imprint export <family_id> > run.json`.

```json
{
  "imprinter": {"file_version": 1, "api": 1, "version": "0.2.0", "commit": "<sha>"},
  "experiment": { "...": "the Family: arms (full specs), contrasts, seeds, hypothesis, floor" },
  "code": {
    "imprinter":   {"version": "0.2.0", "commit": "<sha>"},
    "imprinter-py": {"version": "1.2.0"},
    "local": {"./my_coords.py": "sha256:<hex>"}
  },
  "data": {
    "source": "hf://datasets/<org>/<name>@<revision>",
    "files": {"<relative path>": "sha256:<hex>"}
  },
  "builds": {
    "tokens": "sha256:<hex>", "offsets": "sha256:<hex>", "structure": "sha256:<hex>",
    "coordinates": {"<coordinate name>": "sha256:<hex>"}
  },
  "result": {
    "verdict": true,
    "rows": [ "...FamilyReport rows..." ],
    "per_seed": {"<arm>": {"<seed>": 0.0}},
    "step0": {"<arm>": 0.0}
  }
}
```

- **No local paths.** Data and builds are found through the per-machine cache, keyed by their
  fingerprints. `Corpus.pack` and `Corpus.structure` are no longer part of a shareable spec;
  they become cache lookups by fingerprint.
- `code` is filled in automatically from `importlib.metadata`, including PEP 610
  `direct_url.json` for git installs (the commit). Nobody writes it by hand.
- `data.source` takes `hf://datasets/...@<revision>` or any `https://...` URL. The file
  fingerprints are the authority; the source is only where to fetch from.
- Private data: `data.source` is `"private"`. The fingerprints are still recorded, so the owner
  can rerun, and `reproduce` says the data is unavailable.

### 3.2 `imprint reproduce run.json`

It stops at the first failure and names it:

1. **Code.** Every pin is installed at its version. Checked without importing (§2.2). Else it
   refuses and prints the install lines.
2. **Data.** Fetch from `data.source` into the cache and check every file fingerprint.
3. **Builds.** Rebuild tokens, structure and coordinates with the pinned code, and check every
   build fingerprint. A mismatch here with data that matched is reported as "build is not
   deterministic".
4. **Start.** Train. At step 0, each arm's seed-0 validation loss must be within 1e-4 of
   `result.step0` (the milestone-1 check B).
5. **Result.** Score. Report whether the verdict matches, and, per contrast, whether
   |rerun mean − original mean| ≤ t(0.975, 2n−2) · floor · √(2/n) (milestone-1 check C2). Each
   arm's level is compared the same way.

Output: `REPRODUCED` or `NOT REPRODUCED: <stage>: <what differed>`, and a report file shaped
like milestone 1's `RESULT.md`.

## 4. The four contracts (interface version 1)

### 4.1 File type (`@format`)

```python
@format(api=1, version=1, render="astcompact")
def py_ast(doc: dict, **args) -> Document: ...
```

- **Input:** one document row `{"id": str, "text": str, "metadata": dict}`. That is the row shape
  of Hugging Face `datasets`, datatrove and Dolma, read from Parquet or JSONL.
- **Output:** `Document(text: str, nodes: list[Node])`.
  - `text` is the text to tokenize. It equals the input unless the format renders, as the Python
    pack's compact AST serialisation does.
  - `Node(start: int, end: int, parent: int, label: str, fields: dict[str, int])` is a byte span
    in `text`, with `parent = -1` for the root. Nodes are in pre-order.
- **Imprinter does the alignment.** It tokenizes `text` with the spec's tokenizer component and
  gets per-token byte offsets from an adapter. The adapter covers Hugging Face fast tokenizers
  (`return_offsets_mapping`, converted to bytes), tiktoken (`decode_with_offsets`) and
  sentencepiece (`offset_mapping` with bytes). Each token gets the innermost node containing its
  first byte. A format never sees tokens.
- **Optional streaming parser:** `py_ast.stream = <factory(tokenizer) -> Stream>`, with the
  `reset() / feed(token_id) -> value / describe(i)` contract the Python parser already has.
  Agreement is measured and gated exactly as in milestone 1.
- **Storage is unchanged:** a flat token array, document offsets, and one per-token int array per
  coordinate. That is the pattern datatrove (`.ds.loss`) and OLMo-core (`label_mask_paths`) use
  for per-token masks. A Parquet export (`input_ids` plus one `list<int32>` column per
  coordinate) belongs to the data-pipeline design, not this one.

### 4.2 Coordinate (`@coordinate`)

```python
@coordinate(api=1, version=1, kind=Kind.METRIC, lookahead=Lookahead.NONE, width=1)
def depth(rec: RecordView, **args) -> "np.ndarray[int]": ...
```

It returns shape `(n_tokens,)` or `(n_tokens, width)`. Values are int64, with −1 for "no
value", or float32 for `METRIC` and `CYCLIC` coordinates, with NaN for "no value". Floats are allowed because binning a
continuous coordinate costs more than the effects being measured: morphe's CATH work measured
0.026–0.073 nats lost to binning against route margins of ~0.02 (`/home/will/morphe-linear/paper/what-a-per-residue-coordinate-buys.md` §3).
The dtype is part of the cache entry. This is the existing extractor contract with the registry removed.

### 4.3 Injection method (`@injection`)

```python
@injection(api=1, version=1, hook="rotate", kinds={Kind.METRIC, Kind.ORDINAL})
class Rotary(nn.Module):
    def __init__(self, geometry, coords): ...
    def rotate(self, t, pos, device) -> tuple[Tensor, Tensor]: ...   # cos, sin
```

- There are exactly three hook points. The model calls hooks, never names:
  - `rotate(t, pos, device) -> (cos, sin)`, applied to q and k on the planes the method owns;
  - `embed(pos) -> (B, t, n_embd)`, added to the token embedding;
  - `attn_bias(pos) -> (B, n_head, t, t)`, added to the attention logits.
- `kinds` declares which value kinds the method accepts. That replaces the method's row in
  `legality.TABLE`. Warnings such as `COINCIDENCE_ONLY` move onto the built-in methods as
  declared notes.
- Optional: `decayed_parameters()`. By default, every parameter a method owns is in the no-decay
  group, as now.
- A coordinate names its method: `"inject": {"fn": "imprinter.sites.rotary.Rotary", "args": {"planes": 2, ...}}`.
  The method-specific allocation dataclasses (`RotaryAllocation` etc.) become that method's
  `args`. `Site.NONE` stays as `"inject": null` for mask-only coordinates.
- The four value kinds (`ORDINAL`, `METRIC`, `CATEGORICAL`, `CYCLIC`) stay a fixed list in
  version 1.

### 4.4 Statistic (`@statistic`)

```python
@statistic(api=1, version=1)
def paired_t(a: dict[int, list[float]], b: dict[int, list[float]], floor: Floor, **args) -> dict[str, float]: ...
```

- It receives each arm's per-seed validation curve, keyed by seed. Pairing is by seed id.
- It returns named numbers. It must include `mean`, `p` and `n`. The family's BH correction
  produces `q`. The hypothesis predicate may refer to any returned name.
- A contrast names its statistic: `"stat": {"fn": "imprinter.stats.paired.paired_t"}`, which is
  the default.

## 5. Errors

Every failure is a refusal with a reason, in the existing `Refusal` style. New codes:

| code | when |
|---|---|
| `COMPONENT_UNRESOLVED` | import error, missing attribute, missing `__imprinter__`, wrong role |
| `COMPONENT_API` | the component's `api` is outside the supported range |
| `COMPONENT_ARGS` | `args` do not bind to the signature |
| `CODE_PIN` | an installed distribution differs from the spec's pin (carries the install line) |
| `DATA_MISMATCH` | a fetched raw file's fingerprint differs |
| `BUILD_NONDETERMINISTIC` | data matched, but a rebuilt array's fingerprint differs |

## 6. First build (this sub-project)

Move the existing pieces onto the contracts. No new capability.

- `seq` and `depth` become `@coordinate` functions. The Python AST file type becomes a `@format`
  with `ast_stream` as its `.stream`. Rotary becomes an `@injection` with `hook="rotate"`.
  `paired_compare` becomes a `@statistic`.
- Add `imprinter/api.py` (the decorators and contract types, stdlib-only), `imprinter/resolve.py`,
  `imprint export` and `imprint reproduce`.
- Milestone 1's specs are re-expressed in the new form. Their arm ids change; that is expected
  and recorded.

**Acceptance, all without retraining:**

1. Rebuilding milestone 1's coordinates through the resolver gives arrays bit-identical to the
   milestone-1 cache values.
2. The model built from the re-expressed specs is bit-identical at init to milestone 1's at seeds
   0–4, and its fp32 step-0 loss is equal.
3. Scoring milestone 1's ten harness runs through the `@statistic` path gives
   −0.00691 / 5/5 / q 0.0001, the same as `RESULT.md`.
4. `imprint export` on family `441e82b19f3e` produces a file. `imprint reproduce` on that file
   passes stages 1 to 3 on this machine. Stage 2 runs against a local file source, because the
   milestone-1 raw data is not public (§7).
5. Refusal tests for every code in §5.

## 7. Limits and non-goals

- **Milestone 1 is not yet reproducible by others.** Its data is topos's locally built Python
  pack. Publishing the raw documents (for example as a Hugging Face dataset) is a separate step.
  Until then its export says `"source": "private"`.
- No sandboxing. Imprinter refuses to import code that does not match the pins, but importing a
  pinned package still runs that package's code. The file says so on `reproduce`.
- The value kinds, the three hook points and the contract shapes are fixed for interface
  version 1. Changing any of them is interface version 2.
- Not in this design: downloading and rendering new file types at scale, the Parquet export,
  new injection methods, and new statistics. Each is built later against these contracts.
