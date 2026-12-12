"""The spec: what a model is told about each token, declared once, serialised as JSON.

A ``Spec`` is one arm of an experiment. It names a corpus, a model geometry, a training
schedule and a tuple of ``Coordinate``s. Each coordinate has the four parts the brief fixes:

    extract     a registered function from declared structure to a per-token value
    kind        ORDINAL | METRIC | CATEGORICAL | CYCLIC   (what the value means)
    site        ROTARY | EMBED | LOGIT_BIAS               (where it enters the model)
    allocation  how many planes / rows / buckets, and how they are parameterised

plus two the evidence demands: ``provenance`` (declared / derived / estimated / control) and
``at_inference`` (the train/inference contract).

WHY A DATACLASS AND NOT A CONFIG FILE. topos-release/config/ holds 100 Python files that each
re-state ~35 training knobs; the ones that define the *coordinate* are ``pos_mode`` (18 distinct
values across the 100 files), six plane-count keys, ``rope_layer_plan``, ``depth_emb`` and --
crucially -- the ``pack`` name, because 24 of the 38 distinct packs are derived packs whose only
difference from their parent is the coordinate array (e.g. topos's ``slice_levels.py``,
``depth_rank_pack.py``, ``depth_parent_pack.py``, ``parity_id_pack.py`` and four more scripts). A spec keeps the token stream and the
coordinate separate, so "same tokens, different coordinate" is the default rather than a
symlink discipline.

HASHING. ``Spec.arm_id()`` is the SHA-256 of the canonical JSON with ``notes`` removed. Two specs
with the same arm_id train the same model on the same data with the same schedule; the harness
refuses to queue an arm_id twice (see ``imprinter.agent.api.Refusal.DUPLICATE_ARM``).

This module imports only the standard library. It must stay that way: the agent loop and the
statistics read specs without torch or numpy present.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping


# ------------------------------------------------------------------------------- constants
#: Sentinel for "this token has no value on this coordinate". Copied from
#: topos-release/rope_pos.py:522 and topos_data.py (a pad or framing token is ABSENT on every
#: coordinate). An ABSENT value contributes exactly zero at every site.
ABSENT = -1

#: Fast-plane step per unit of a ladder spectrum: adjacent values resolvable at the 5% alias
#: threshold. Copied verbatim from topos-release/rope_pos.py:525 (written as the expression,
#: not the rounded 0.316, for the same reason given there).
BASE_STEP = math.sqrt(2 * (1 - 0.95))

#: Geometric ratio between successive planes of a ladder. topos uses 16 for tree levels
#: (rope_pos.py:528) and 4 for the within-node index (rope_pos.py:531).
DEFAULT_LADDER_RATIO = 16.0

#: Default thresholds for the two stats-dependent refusals. Defensible defaults, indefensible
#: as absolutes: neither is validated, so a coordinate may ``acknowledge`` the code, which turns
#: the refusal into a warning that records the threshold, the measured value and the override.
#: ABSENT_CLASS: fraction of tokens ABSENT on a CATEGORICAL rotary coordinate (rope_ref_slot
#: failed at 0.57). ALIASING: fraction of tokens beyond the slowest plane's wrap.
ABSENT_CLASS_FRAC = 0.25
ALIASING_FRAC = 0.01
#: FROM_PREFIX contract: the fraction of held-out tokens on which the registered streaming
#: parser must reproduce the training value before a ``task="generate"`` spec is accepted.
#: Fixed before measuring (2026-10-14). A coordinate below it is refused for generation, never
#: waved through: finding 3 is that a coordinate the model cannot have at generation hurts.
PREFIX_AGREEMENT_MIN = 0.99


# ----------------------------------------------------------------------------------- enums
class Kind(str, Enum):
    """What a coordinate's value means. Constrains which sites are legal (see legality.py)."""
    #: Order matters; the spacing between consecutive values does not (e.g. sibling rank, a
    #: turn index). A ladder step treats rank 3->4 like rank 30->31, which is an assumption.
    ORDINAL = "ordinal"
    #: Differences are quantities (e.g. sequence index, depth, row number).
    METRIC = "metric"
    #: Identity only. Equal means "same thing"; the distance between two codes is meaningless
    #: (e.g. a label, a symbol slot, a parent tag, a node id, a corpus id).
    CATEGORICAL = "categorical"
    #: Wraps with a known period. The only kind for which a rotary plane's wrap is a feature.
    CYCLIC = "cyclic"


class Site(str, Enum):
    """Where the coordinate enters the model."""
    #: Rotation of q and k on a range of planes. Exposes only angle DIFFERENCES between two
    #: tokens, hard-coded, at two parameters per plane (step, theta). topos: rope_pos.GraphRoPE.
    ROTARY = "rotary"
    #: A learned table added to the token embedding. Carries the ABSOLUTE value; attention can
    #: learn to compare two tokens' vectors. topos: tree_pos.TreeAddEmbedding, model.depth_emb.
    EMBED = "embed"
    #: A per-head scalar added to the attention logits, indexed by a bucketed difference
    #: (``rel``) or by the key's own value (``abs``). Exists only in the topos WORKING repo
    #: (model.py:212-218, 296-326, 379-395) and was never trained in either tree: the only
    #: numbers for it are step-time measurements, never a loss comparison.
    LOGIT_BIAS = "logit_bias"
    #: A learned vector ADDED to the query and/or key, per head, after the rotation. Expanding
    #: ``(q + a_i).(k + a_j)`` gives four terms -- content, two content-DEPENDENT positional
    #: terms, and a pure coordinate-coordinate term which is what LOGIT_BIAS computes. It
    #: contains a CONSTRAINED FORM of the bias route, not the whole of it: with the same vector
    #: on both sides that term is a Gram matrix, symmetric and positive semidefinite with rank
    #: at most the vector width, so it cannot express an arbitrary pairwise bias at fixed width.
    #: (This said "strictly contains"; round four's protein and chorale campaigns both corrected
    #: it from the algebra. docs/{RULES,MEASURED,GUESSES}.md, site=qk_sum, carries the long version.) It does keep the fast
    #: attention kernel, because the coordinate folds into q and k instead of an N x N logit
    #: matrix -- measured at a 3.6% overhead over a whole run. The decomposition is
    #: standard: Transformer-XL (arXiv:1901.02860) parameterises all four, Shaw et al.
    #: (arXiv:1803.02155) keep content plus ``q.a_j`` and that is Music Transformer's mechanism,
    #: TUPE (arXiv:2006.15595) argues the cross terms are noise and drops them. ``to_q``/``to_k``
    #: select which side is written, so which terms exist is a thing an arm can test.
    #: Added by round four; nothing has measured it yet. docs/GUESSES.md.
    QK_SUM = "qk_sum"
    #: A per-token scalar ADDED TO THE BACKBONE'S OWN POSITION INDEX before it computes its
    #: rotary angles, so the angle on every position plane becomes ``(t + lambda*c_t) * inv_freq``
    #: and the relative angle between two tokens becomes ``(t_i - t_j) + lambda*(c_i - c_j)``.
    #: The model therefore perceives two tokens as NEARER OR FURTHER THAN THEIR SEQUENCE
    #: SEPARATION, expressed in the units it already understands.
    #:
    #: Why this is not just another rotary coordinate. The other three routes give a frozen
    #: pretrained model something it was never trained to read, which is why a frozen stack
    #: barely responds to them (measured: -0.008 on ProGen2, i.e. slightly worse than nothing).
    #: This route changes an input the model is ALREADY FLUENT IN -- its attention heads were
    #: trained to use position-induced angle differences -- so no new reading has to be learned
    #: and no weight update is required in principle. At lambda = 0 it is the unmodified model
    #: exactly. It is the one mechanism that could make a coordinate pay without fine-tuning.
    #:
    #: Only meaningful for a backbone with BUILT-IN position: the bundled nanoGPT has none (its
    #: position arrives as an ordinary rotary coordinate, where shifting the index is the same
    #: as changing the coordinate's values), so it refuses rather than ignoring the coordinate.
    #: Added round four, nothing measured. docs/GUESSES.md.
    POS_SHIFT = "pos_shift"
    #: A learned vector ADDED TO THE VALUES, per head, before attention. Every other route
    #: changes WHO ATTENDS TO WHOM; this is the only one that changes WHAT IS RETRIEVED once
    #: attention has already decided. The attention weights are untouched, so a coordinate here
    #: cannot redirect a head -- it can only colour what the head brings back. Zero-init, so an
    #: arm starts bit-identical to its baseline, and the fast kernel is kept because ``v`` is
    #: just another input to it.
    #: Added round four; nothing measured. docs/GUESSES.md.
    VALUE_SUM = "value_sum"
    #: A learned per-token POSITIVE SCALAR multiplying the query and/or key, per head: the
    #: MULTIPLICATIVE sibling of QK_SUM. Written ``1 + s`` with ``s`` zero-initialised, so the
    #: identity is the starting point.
    #:
    #: What the algebra gives you, verified numerically before this was built. Scaling the query
    #: alone multiplies every logit in that token's row by the same factor, which is a per-token
    #: attention TEMPERATURE: it sharpens or flattens how much that token attends at all, and
    #: provably leaves the ORDER of what it attends to unchanged. Scaling query and key together
    #: gives ``m_ij = (1+s_i)(1+s_j)`` on the logits -- an exact RANK-1 multiplicative gate,
    #: still on the fast kernel.
    #:
    #: It is NOT expressible through LOGIT_BIAS, and that is the point: reproducing a
    #: temperature additively would need ``s_i * q_i.k_j``, which depends on content, so a
    #: content-independent bias table cannot do it at any width. Nor does rank-1 reach the
    #: general case: zeroing one pair needs a whole row or column zeroed, so "mask one relation
    #: off and leave the rest" is still out of reach and the multiplicative entry in
    #: docs/GUESSES.md's unbuilt-routes claims are only PARTLY retired by this route.
    #: Added round four; nothing measured.
    QK_SCALE = "qk_scale"
    #: A learned per-token factor on the BLOCK'S CONTRIBUTION to the residual stream -- how
    #: loudly a token SPEAKS, rather than who hears it. ``1 + g`` with ``g`` zero-initialised.
    #: Attention is untouched within the layer; what changes is the magnitude of the update the
    #: block writes for that token, which is a per-token, coordinate-driven LayerScale.
    #:
    #: Deliberately NOT a gate on the normalised input: scaling that would scale what the token
    #: READS as well (its q, k and v all derive from it), conflating two mechanisms in one arm.
    #: Scaling the contribution keeps the read side fixed, which is what makes the arm
    #: interpretable. The two model forms differ -- the bundled model adds attention and MLP
    #: sequentially, ProGen2 adds them in parallel from one normalisation -- and the same factor
    #: applies to each contribution in both.
    #: Added round four; nothing measured.
    RESIDUAL_GATE = "residual_gate"
    #: No site. The coordinate exists only to be referenced by another coordinate's
    #: ``RotaryAllocation.offset_on`` (the boolean mask of rope_ref_delta). ``Spec.validate``
    #: refuses a NONE coordinate nothing references, so it cannot become a dumping ground.
    NONE = "none"


class Provenance(str, Enum):
    """Where the value comes from. Finding 2: declared beats estimated in proportion to
    estimator accuracy, and a 17%-accurate estimate made models worse than no coordinate."""
    #: Read off the data's own format: an HTML DOM, an AST, a sheet grid, a chat role line.
    DECLARED = "declared"
    #: An exact function of declared structure (depth from a path, parent tag, parity id).
    DERIVED = "derived"
    #: Predicted by a model from the tokens. Requires ``InferenceRule.estimator_accuracy``.
    ESTIMATED = "estimated"
    #: Information deliberately destroyed or fixed (shuffled depth, constant depth). A control
    #: must be paired in its family with the coordinate it is a control for.
    CONTROL = "control"


class Lookahead(str, Enum):
    """Whether an extractor reads anything after the token it labels."""
    NONE = "none"           # the value at token t depends only on tokens <= t
    BOUNDED = "bounded"     # on at most k later tokens (declare k in ExtractorRef.params)
    UNBOUNDED = "unbounded" # a whole-document parse (an HTML5 parser's implicit closes)


class InferenceMode(str, Enum):
    """How the coordinate will exist when the model is used. Finding 3: a coordinate supplied
    in training and absent at generation is worse than never having had it."""
    #: Recomputable from the generated prefix by a registered streaming parser. The harness
    #: verifies prefix-recomputed == training value on held-out documents.
    FROM_PREFIX = "from_prefix"
    #: Supplied by an external source at inference (e.g. a document's layout when reading it).
    #: Legal only for ``Spec.task == "read"``.
    FROM_SOURCE = "from_source"
    #: Withheld on a fraction of training records, so the model also learns to run without it.
    #: The measured remedy (topos appendix.md:90, ctl:DROP).
    WITHHELD = "withheld"
    #: Predicted at inference by a named estimator whose accuracy has been measured.
    ESTIMATED = "estimated"
    #: Not available at inference. Refused for ``task == "generate"``.
    NONE = "none"


#: Field metadata for a field added in milestone 2. Content hashes (arm_id, family_id, cache
#: keys) omit such a field while it holds its default, so every milestone-1 id is unchanged and
#: a new field moves an id only when an arm actually uses it.
_M2 = {"since": 2}
#: Added after the campaign terms pins were written. ``campaign.terms`` omits a since-3 field
#: while it holds its default, so adding one moves no existing pin; a since-2 field is already
#: PRESENT in those pins (``"scored_span": null`` and friends) and must keep being emitted, or
#: every pin breaks at once. Both are invisible to arm ids, which skip any since>=2 default.
_M3 = {"since": 3}
#: The bundled backbone (imprinter.model:gpt); ``Spec.backbone`` set to it normalises to None.
#: resolve.DEFAULT_BACKBONE is this value.
DEFAULT_BACKBONE = "imprinter.model:gpt"


# ------------------------------------------------------------------------------ components
@dataclass(frozen=True)
class ExtractorRef:
    """A registered extractor by name and version, with its parameters.

    ``name`` must be registered in ``imprinter.extract``; ``version`` is part of the cache key,
    so a change to an extractor's semantics must bump it or the cache serves stale values.
    ``params`` are JSON-serialisable and part of the cache key too.
    """
    name: str
    version: int = 1
    params: Mapping[str, Any] = field(default_factory=dict)
    #: An outside coordinate by import path or pinned local file (imprinter.resolve). None: the
    #: built-in named ``name``. ``name`` is then only a label, and ``version`` must match the
    #: component's declared version.
    fn: str | None = field(default=None, metadata=_M2)

    def key(self) -> str:
        d = {"name": self.name, "version": self.version, "params": dict(self.params)}
        if self.fn is not None:
            d["fn"] = self.fn
        return hashlib.sha256(_canon(d).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class InferenceRule:
    """The train/inference contract for one coordinate."""
    mode: InferenceMode
    #: FROM_PREFIX: name of a registered streaming parser (``imprinter.contract``).
    parser: str | None = None
    #: WITHHELD: fraction of TRAIN records on which the coordinate is ABSENT. topos used 0.3
    #: and 0.5 (working repo topos_data.py:240 ``depth_dropout``).
    withhold_frac: float = 0.0
    #: ESTIMATED: name of the estimator and its measured held-out accuracy in [0, 1].
    estimator: str | None = None
    estimator_accuracy: float | None = None


@dataclass(frozen=True)
class RotaryAllocation:
    """Planes on which q and k rotate by this coordinate's value.

    ``spectrum``:
      ``ladder``     plane p steps ``base_step / ladder_ratio**p`` per unit, learned, with an
                     optional presence term ``theta`` (angle added when the value is not
                     ABSENT). This is topos's tree-level rotation (rope_pos.py:794-799).
      ``geometric``  plane p steps ``base ** (-p / planes)``, a fixed buffer, no presence term.
                     This is topos's sequence spectrum (rope_pos.py:794 ``inv_freq``). METRIC only.
      ``period``     CYCLIC only: one plane at exactly ``2*pi / period``; the wrap is the point.
      ``harmonic``   CYCLIC only: plane p steps ``harmonics[p] * 2*pi / period`` per unit.

    ``layers`` / ``heads`` give the placement. ``None`` means every layer and every head. A
    plan string has one character per layer, ``1`` to rotate and ``0`` to skip; a head range is
    ``(lo, hi)``. topos's ``rope_layer_plan`` 'ssttnn' is two coordinates with plans '110000'
    and '001100' (rope_pos.py module docstring, "THE PER-LAYER PLAN"); ``rope_head_split`` is
    heads ``(0, nh/2)`` for one and ``(nh/2, nh)`` for the other.

    ``offset_on``: name of a boolean coordinate; where it is true the token's angles on these
    planes get ONE learned constant added, one-sided. This is topos's ``rope_ref_delta``
    (rope_pos.py:1012 ``_add_ref_delta``), the only arm with a learned per-mask offset.
    """
    planes: int
    spectrum: Literal["ladder", "geometric", "period", "harmonic"] = "ladder"
    base_step: float = BASE_STEP
    ladder_ratio: float = DEFAULT_LADDER_RATIO
    base: float = 10000.0
    presence: bool = True
    learned: bool = True
    layers: str | None = None
    heads: tuple[int, int] | None = None
    offset_on: str | None = None
    #: Weight-decay the step/theta tables. False is the corrected setting (topos model.py
    #: GPTConfig.rope_decay comment, model.py:186); True only to reproduce the early cell-2 runs.
    decay: bool = False
    #: ``harmonic`` (CYCLIC): plane p steps ``harmonics[p] * 2*pi / period`` per unit, learned
    #: when ``learned``. Integer harmonics close over the period, so +pi and -pi rotate the same;
    #: morphe's CoordSpec.angular (coord_rope.py:162-208), e.g. for backbone torsions in radians.
    harmonics: tuple[int, ...] = field(default=(), metadata=_M2)
    period: float = field(default=2 * math.pi, metadata=_M2)

    def slowest_period(self) -> float | None:
        """Values at which the slowest plane wraps; a value range beyond it aliases.

        Ladder: ``2*pi / (base_step / ratio**(planes-1))``. topos quotes ~318 for 2 planes at
        ratio 16 and ~1,272 for 4 planes at ratio 4 (e.g. in two of its pack scripts,
        chat_grid_pack.py:44 and py_stmtgrid_pack.py:56).
        Geometric: the longest wavelength, ``2*pi * base**((planes-1)/planes)``.
        Period: the declared period, by construction.
        """
        if self.planes <= 0:
            return None
        if self.spectrum == "ladder":
            return 2 * math.pi / (self.base_step / self.ladder_ratio ** (self.planes - 1))
        if self.spectrum == "geometric":
            return 2 * math.pi * self.base ** ((self.planes - 1) / self.planes)
        if self.spectrum == "harmonic":
            return self.period
        return None  # period: set from Coordinate.range


@dataclass(frozen=True)
class EmbedAllocation:
    """A learned table of ``rows`` vectors of width ``n_embd``, added to the token embedding.

    ``rows`` None means ``Coordinate.range + 1`` once stats are known. ABSENT contributes a zero
    vector, not row 0 (tree_pos.py:40-43 says why: row 0 is a real value).
    ``init`` ``zeros`` makes the arm bit-identical to its baseline at step 0 (model.py:262-268
    for depth_emb); ``normal`` is nanoGPT's std-0.02 init under a private RNG seed
    (tree_pos.py:69-87) so the block stack stays identical across arms.
    ``share_table_with`` names another EMBED coordinate whose table this one indexes -- topos's
    ``tree`` arm looks up a token's own node ordinal and its parent's ordinal in ONE table
    (tree_pos.py:45-47, 111-118).
    """
    rows: int | None = None
    init: Literal["zeros", "normal"] = "zeros"
    share_table_with: str | None = None
    decay: bool = False
    #: Binning for a float coordinate: ``bins`` equal cells on [lo, hi) per component, clamped
    #: at the edges; one joint table of ``bins**width`` cells, or ``width`` tables summed when
    #: ``factored``. NaN in any component (joint) or that component (factored) adds zero.
    bins: int | None = field(default=None, metadata=_M2)
    lo: float | None = field(default=None, metadata=_M2)
    hi: float | None = field(default=None, metadata=_M2)
    factored: bool = field(default=False, metadata=_M2)


@dataclass(frozen=True)
class LogitBiasAllocation:
    """A per-head scalar table added to attention logits.

    ``rel``: indexed by the clamped signed difference ``v_i - v_j`` (``2*range+1`` buckets);
    ``abs``: indexed by the KEY token's own value (``range+1`` buckets). One table shared across
    layers as T5 does. Zero-initialised. Copied in shape from the working-repo model.py:296-326.

    COST, measured there (model.py:316-319 comment): the ``rel`` form loses the flash-attention
    kernel because sdpa takes an additive mask or ``is_causal`` but not both, and ran 6.6x slower
    per step than rotary depth. ``Spec.validate`` warns on every logit-bias allocation.
    ``dist``: indexed by the bucketed Euclidean distance between two tokens' 3-vector coordinates.
    """
    form: Literal["rel", "abs", "dist"] = "rel"
    buckets: int | None = None
    shared_across_layers: bool = True
    decay: bool = False
    #: Bucket width in coordinate units (e.g. angstrom for ``dist`` on a protein). ``rel``
    #: rounds the signed difference; ``abs`` and ``dist`` floor. Pairs with an absent value read
    #: one extra bucket.
    bucket_width: float = field(default=1.0, metadata=_M2)
    #: Keys read the coordinate this many positions earlier. With a ``shift=1`` field
    #: coordinate (position t holds token t+1's value), ``key_offset=1`` makes key j hold
    #: token j's own value, so ``dist`` becomes |x(token being predicted) - x(token j)|: the
    #: distance from the token being predicted to each token whose identity the model has
    #: read. 0 compares the two positions' own values.
    key_offset: int = field(default=0, metadata=_M2)


@dataclass(frozen=True)
class QkSumAllocation:
    """A learned table of vectors added to the query and/or key, per head, after the rotation.

    One row per value (or per bin) of width ``head_dim``, so the table is
    ``(rows, n_head, head_dim)`` -- a head's own view of the coordinate, which is how
    Transformer-XL and TUPE parameterise their positional terms. ``shared_across_heads`` makes
    it ``(rows, 1, head_dim)`` instead, which is cheaper and usually where to start.

    **Why ``to_q`` and ``to_k`` are separate.** Writing both sides gives all four terms of
    ``(q + a_i).(k + a_j)``. Writing only the key side gives content plus ``q.a_j``: the query
    decides how much it cares about the key's coordinate, which is content-dependent, is what a
    scalar logit bias provably cannot express, and is Shaw et al.'s and Music Transformer's
    mechanism. Writing only the query side gives ``a_i.k``. TUPE's claim is that both cross
    terms are noise and only ``a_i.a_j`` earns its place; with these two flags that is an arm,
    not an opinion.

    Zero-initialised, so an arm is bit-identical to its baseline at step 0 -- the same guarantee
    ``EmbedAllocation`` gives, and the thing that makes a contrast a contrast.

    **This route is NOT norm-preserving**, unlike the rotation, so it can change how much
    attention a position attracts in total and not merely where its attention goes. That is new
    capacity (an attention sink as a function of a coordinate) and new risk: a large table can
    swamp the content term, and ``Spec.validate`` warns when ``rows`` is large relative to the
    data. It is also NOT translation-invariant -- ``a_i.a_j`` depends on the pair, not the
    difference -- **unless the coordinate is a sinusoid**, whose dot product depends only on the
    offset. That is the classical observation about the original Transformer's encoding and the
    natural first arm for this route.
    """
    rows: int | None = None
    to_q: bool = True
    to_k: bool = True
    shared_across_heads: bool = True
    decay: bool = False
    #: Binning for a float coordinate, read exactly as ``EmbedAllocation``'s: ``bins`` equal
    #: cells on [lo, hi) per component, one joint table of ``bins**width`` cells, or ``width``
    #: tables summed when ``factored``. NaN adds zero, so an absent value is no term at all.
    bins: int | None = None
    lo: float | None = None
    hi: float | None = None
    factored: bool = False


@dataclass(frozen=True)
class ValueSumAllocation:
    """A learned table of vectors added to the VALUES, per head, of width ``head_dim``.

    Shapes follow ``QkSumAllocation`` exactly -- ``(rows, H, head_dim)``, with ``H`` 1 when
    ``shared_across_heads`` -- because the two routes differ only in which tensor they are
    added to. Zero-initialised and no ``normal`` option offered, for the same reason: a random
    table on the values perturbs every retrieved vector at step 0, which is a different model
    rather than a contrast against a baseline.
    """
    rows: int | None = None
    shared_across_heads: bool = True
    decay: bool = False
    #: Binning for a float coordinate, read exactly as ``EmbedAllocation``'s.
    bins: int | None = None
    lo: float | None = None
    hi: float | None = None
    factored: bool = False


@dataclass(frozen=True)
class QkScaleAllocation:
    """A learned per-token scalar multiplying the query and/or key, per head, as ``1 + s``.

    One scalar per (row, head), not a vector: the whole point is to scale a head's query or key
    uniformly, which is what makes it a temperature rather than a direction change.

    ``to_q`` / ``to_k`` select the sides, and the choice is the experiment. Query only is a
    per-token temperature and leaves the ORDER of that token's attention untouched. Both sides
    give an exact rank-1 multiplicative gate on the logits, ``(1+s_i)(1+s_j)``. Key only scales
    how much a token is attended TO, across all queries -- the nearest thing in this harness to
    a learned per-token salience.

    ``clamp`` bounds ``s`` so the factor cannot collapse to zero or explode. A factor of 0 makes
    a token's attention uniform and a large one makes it argmax-hard; both are reachable and
    neither is likely to be wanted by accident. Default 4.0 keeps the factor inside (0.2, 5).
    """
    rows: int | None = None
    to_q: bool = True
    to_k: bool = False
    shared_across_heads: bool = True
    clamp: float = 4.0
    decay: bool = False
    bins: int | None = None
    lo: float | None = None
    hi: float | None = None
    factored: bool = False


@dataclass(frozen=True)
class ResidualGateAllocation:
    """A learned per-token factor on the block's contribution to the residual stream, ``1 + g``.

    One scalar per row and NOT per head: the residual stream is not head-split, so a per-head
    gate has nowhere to apply. ``clamp`` bounds ``g``; the default allows the block's write to
    be silenced (factor 0) or doubled, which is the range worth exploring, and forbids a sign
    flip, which would make the block subtract what it would have added.
    """
    rows: int | None = None
    clamp: float = 1.0
    decay: bool = False
    bins: int | None = None
    lo: float | None = None
    hi: float | None = None
    factored: bool = False


@dataclass(frozen=True)
class PosShiftAllocation:
    """How a coordinate's value becomes a shift of the backbone's own position index.

    ``scale`` is lambda in ``t + lambda * c_t``, in units of POSITIONS per unit of the
    coordinate -- so a scale of 1.0 on a coordinate measured in angstroms says "one angstrom
    of this quantity counts as one residue of sequence separation". The unit mismatch is the
    whole design question, which is why ``learned`` exists: with it, lambda is a single trained
    scalar initialised at ``scale``, and a frozen-backbone arm trains exactly one parameter.

    **One parameter is the point.** The frozen case fails for the other routes because the model
    must learn to read a novel input; here there is nothing to read, only a scale to set, and a
    single scalar cannot overfit 18,000 training structures. ``learned=False`` with a swept
    ``scale`` is the even stronger version: then the arm trains NOTHING AT ALL and any gain is
    the pretrained model using information it was never given before.

    ``absent`` is the shift applied where the value is missing; 0.0 leaves such tokens at their
    true sequence position, which is the honest default.
    """
    scale: float = 1.0
    learned: bool = True
    absent: float = 0.0
    decay: bool = False
    #: Clamp the shift to +/- this many positions before it is added. A pretrained model has
    #: never seen a position beyond its context, and an unclamped shift on a raw coordinate can
    #: push the effective index far outside the range its angles were trained on -- which looks
    #: like "the route does not work" and is really an out-of-range artefact.
    clamp: float | None = None


@dataclass(frozen=True)
class NoAllocation:
    """The allocation of a ``Site.NONE`` coordinate: nothing enters the model."""


@dataclass(frozen=True)
class ComponentAllocation:
    """The allocation of a coordinate whose injection is an outside component
    (``Coordinate.inject``): ``args`` are read by that component's class."""
    args: Mapping[str, Any] = field(default_factory=dict)


_ALLOCATION_TYPES = (RotaryAllocation, EmbedAllocation, LogitBiasAllocation, QkSumAllocation,
                     ValueSumAllocation, QkScaleAllocation, ResidualGateAllocation,
                     PosShiftAllocation, NoAllocation, ComponentAllocation)

Allocation = (RotaryAllocation | EmbedAllocation | LogitBiasAllocation | QkSumAllocation
              | ValueSumAllocation | QkScaleAllocation | ResidualGateAllocation
              | PosShiftAllocation | NoAllocation | ComponentAllocation)

_SITE_OF_ALLOCATION = {
    RotaryAllocation: Site.ROTARY,
    EmbedAllocation: Site.EMBED,
    LogitBiasAllocation: Site.LOGIT_BIAS,
    QkSumAllocation: Site.QK_SUM,
    ValueSumAllocation: Site.VALUE_SUM,
    QkScaleAllocation: Site.QK_SCALE,
    ResidualGateAllocation: Site.RESIDUAL_GATE,
    PosShiftAllocation: Site.POS_SHIFT,
    NoAllocation: Site.NONE,
    ComponentAllocation: None,  # the component's own hook decides (resolve.injection_of)
}


@dataclass(frozen=True)
class Coordinate:
    """One per-token value and where it goes."""
    name: str
    extract: ExtractorRef
    kind: Kind
    site: Site
    allocation: Allocation
    provenance: Provenance
    at_inference: InferenceRule
    #: Vector-valued coordinates: a 22-level tree path is one coordinate of width 22, each
    #: component getting its own planes (rope_pos.py:798, ``step`` is ``(levels, ppl)``).
    width: int = 1
    #: Declared exclusive upper bound on the value. None: taken from the extractor's measured
    #: stats at build time. CYCLIC: the period.
    range: int | None = None
    #: Free text: why this coordinate is in the arm. Not hashed.
    why: str = ""
    #: Refusal codes the author explicitly overrides (``"ABSENT_CLASS"``, ``"ALIASING"``). An
    #: acknowledged refusal becomes a warning ``<CODE>_ACKNOWLEDGED`` carrying the threshold and
    #: the measured value, and every report prints it. Not hashed: it does not change the model.
    acknowledge: tuple[str, ...] = ()
    #: An outside injection method by component reference; its allocation is a
    #: ComponentAllocation and ``site`` must match the component's hook.
    inject: str | None = field(default=None, metadata=_M2)


@dataclass(frozen=True)
class Corpus:
    """A token stream plus the declared structure it came from.

    ``pack`` is a directory holding ``tokens.npy``, ``tok_off.npy`` and ``meta.json`` in the
    topos layout (topos_data.py:96-98, 218-223); ``structure`` is the directory of per-node
    and per-token structure arrays the extractors read (topos's ``_dompath`` / ``_treepos_v3``
    sidecars; see imprinter.structure). ``render`` records how the text was serialised
    (``text``, ``tags``, ``marked``, ``astcompact``, ``values``...) because two renders of the
    same documents have different token streams and their losses are not comparable without a
    mask (topos eval_visible_text.py).
    """
    name: str
    pack: str
    structure: str
    render: str
    block_size: int
    vocab_size: int
    eot: int
    #: The file type that opens ``structure`` (an imprinter.api.format reference). None: the
    #: topos ``_dompath`` reader, imprinter.formats.dompath.
    format: str | None = field(default=None, metadata=_M2)
    #: Where the bytes come from when they are not private to this machine:
    #: ``hf://datasets/<org>/<name>@<40-hex commit>[/<dir>]`` (imprinter.data). A locator: never
    #: hashed.
    source: str | None = field(default=None, metadata=_M2)
    #: sha256 of every file ``source`` must deliver, keyed by repo-relative path. Never hashed: it is
    #: the provenance of the bytes ``files`` pins.
    source_files: Mapping[str, str] = field(default_factory=dict, hash=False, metadata=_M2)
    #: sha256 of every file the corpus opens, keyed as share.data_files labels them ("pack/<fn>",
    #: and "structure/<fn>" when the structure is elsewhere). When set, the corpus is
    #: CONTENT-ADDRESSED: arm ids and cache keys hash these instead of ``pack`` and ``structure``,
    #: which are then only where the bytes happen to be on this machine. A content id covers
    #: exactly the top-level .npy/.json files share.data_files opens; a format that opens any
    #: other file must extend data_files, or those bytes are not pinned. ``hash=False`` here and
    #: on ``source_files`` (dicts) keeps a Corpus hashable; equality and every content id still
    #: include them.
    files: Mapping[str, str] = field(default_factory=dict, hash=False, metadata=_M2)
    #: Width of the per-position VECTORS this corpus carries, or 0 for a corpus whose every
    #: position is a symbol -- which is every corpus that existed before 2026-10-25, and the path
    #: that must stay bit-identical (the design doc,
    #: docs/superpowers/specs/2026-10-25-continuous-tokens-design.md, section 6). Non-zero means
    #: the pack holds ``embeds.npy`` of shape ``(n_continuous, continuous_dim)`` in float16 and
    #: ``cont_off.npy`` of record boundaries, and that positions holding the pack's
    #: ``continuous_id`` take their embedding from a learned projection of those vectors instead
    #: of from ``wte``.
    #:
    #: **A continuous position's vector is its IDENTITY, not an imprint** -- it is to a position
    #: what a patch embedding is to an image model. What imprinter studies is still the
    #: coordinate layered on top: the patch's row and column, the modality, the action-chunk
    #: step. Those stay ordinary coordinates read by ordinary extractors, and every route,
    #: extractor, statistic and floor is untouched by this field.
    #:
    #: ``embeds.npy`` and ``cont_off.npy`` need no entry of their own anywhere: ``data_files``
    #: already fingerprints every .npy in the pack, so a continuous corpus is content-addressed
    #: over its vectors by construction.
    continuous_dim: int = field(default=0, metadata=_M2)
    #: The reserved token id that marks a position as carrying a vector. Must be a real row of
    #: ``wte`` (that is, below ``vocab_size``) because the discrete embedding is computed for the
    #: whole batch and then overwritten at these positions -- which keeps the discrete path free
    #: of a gather. Checked against the pack's ``meta.json`` at open; ignored when
    #: ``continuous_dim`` is 0. It lives on the Corpus rather than being read from meta.json by
    #: whoever needs it so that the mask ``idx == continuous_id`` can be computed wherever the
    #: spec is in hand, which is the design's "the mask is computed, never stored".
    continuous_id: int | None = field(default=None, metadata=_M2)
    #: Number of RECORD labels when ``Spec.task == "classify"``, or 0 for a corpus with no
    #: labels -- which is every corpus that existed before 2026-10-25. Non-zero means the pack
    #: holds ``labels.npy`` of shape ``(n_records,)``.
    #:
    #: **The label is a TARGET and is deliberately not expressible as a coordinate.** Every
    #: coordinate can be injected into the model, so a label-valued coordinate would be a perfect
    #: leak wearing an imprint's clothes, and on a classification task it would produce a
    #: spectacular, meaningless result. Keeping the label on the Corpus, reachable only through
    #: the loss, makes that mistake unexpressible rather than merely discouraged. The same
    #: caution applies one step out: a coordinate computed from sequence CONTENT can carry the
    #: label too (GC content is 54% in coding DNA against 40% in intergenomic), and that one the
    #: harness cannot catch for you.
    n_classes: int = field(default=0, metadata=_M2)
    #: Half-open range ``[lo, hi)`` of token ids that COUNT AS TARGETS, or None to score every
    #: non-padding position -- which is every corpus that existed before mixed-modality streams
    #: did, and the path that must stay bit-identical.
    #:
    #: **Why a corpus needs this.** A robot episode is a stream of image patches, proprioception
    #: readings and action tokens. Only the actions are the prediction task; the rest is context.
    #: Unmasked, 128 of every 150 positions would be asking the model to predict "an image patch
    #: comes next", which is free -- those positions are structural, not semantic -- so the
    #: reported nats/token would mostly measure how fast the model learned the record's layout.
    #: With the range set, the number means **nats per predicted action**, which is what an
    #: action-accuracy figure is comparable with.
    #:
    #: This generalises the continuous-position masking: a reserved continuous id sits outside
    #: the scored range by construction, so one rule covers both.
    scored_ids: tuple[int, int] | None = field(default=None, metadata=_M2)
    #: Half-open range ``[lo, hi)`` of WITHIN-RECORD POSITIONS whose prediction counts, or None to
    #: score every position. Positions are counted in the record's own tokens, so position 0 is
    #: the record's first token and ``hi`` is exclusive.
    #:
    #: **Why a corpus needs this, and it is the only way to compare two token streams honestly.**
    #: A base-level DNA model predicts bases 2..200 of a 200-base record. A codon-level model over
    #: the same record predicts codons 2..66, which is bases 4..198, and never sees the two-base
    #: remainder. Their total log-likelihoods are therefore over DIFFERENT bases -- about 2% of the
    #: record -- and round six's effects are 0.2%, so the confound is ten times the signal. Set
    #: both corpora to score exactly the bases they share and the comparison is sound; leave it
    #: unset and a cross-render number is meaningless however carefully it is computed.
    #:
    #: ``scored_ids`` restricts WHICH SYMBOLS count and this restricts WHICH POSITIONS do. A
    #: mixed-modality stream wants the first; a cross-render comparison wants the second; a corpus
    #: may set both.
    scored_span: tuple[int, int] | None = field(default=None, metadata=_M2)
    #: How many ATOMIC UNITS one of this corpus's tokens spans: 1 for a stream whose token *is*
    #: the unit (every corpus before cross-render comparison existed), 3 for a codon stream over
    #: bases. The unit is whatever the two streams being compared have in common.
    #:
    #: **This is what makes a cross-render comparison checkable rather than asserted.**
    #: ``scored_span`` lets a corpus say which of its own positions count, but two spans in
    #: different token units cannot be compared by looking at them -- (5, 198) over bases and
    #: (1, 66) over codons are the same 192 bases, and nothing in the numbers says so. With a
    #: scale the scored atomic units have a closed form (``scored_units``), so the harness can
    #: VERIFY that two arms score the same units instead of trusting a declaration. That check
    #: lives in ``imprinter.stats.family``, and it is why a differing pack no longer needs a
    #: token mask -- the mask was the old stand-in for a guarantee nobody could check.
    unit_scale: int = field(default=1, metadata=_M3)

    def scored_units(self) -> tuple[int, int] | None:
        """The half-open interval of ATOMIC UNITS this corpus scores, or None without a span.

        ``y[p]`` predicts token ``p+1`` and a span ``[lo, hi)`` scores ``p`` in ``[lo, hi-1)``,
        so the predicted tokens are ``[lo+1, hi)`` and the units they cover are::

            [unit_scale * (lo + 1), unit_scale * hi)

        Checked against the element-by-element derivation in ``campaigns/make_round12_dna.py``,
        which builds both streams' base lists explicitly and asserts they are equal: base
        ``scale=1, (5, 198)`` and codon ``scale=3, (1, 66)`` both give ``[6, 198)`` -- bases
        6..197, 192 of them. ``tests/test_cross_render.py`` pins that agreement, because this
        closed form is what the acceptance check trusts.
        """
        if self.scored_span is None:
            return None
        lo, hi = self.scored_span
        return (self.unit_scale * (lo + 1), self.unit_scale * hi)

    @property
    def content_addressed(self) -> bool:
        return bool(self.files)

    @property
    def continuous(self) -> bool:
        return self.continuous_dim > 0

    def _unhashed(self) -> set[str]:
        """Fields a content hash leaves out: locators, never content."""
        return {"source", "source_files"} | ({"pack", "structure"} if self.files else set())

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Corpus":
        d = dict(d)
        for k in ("source_files", "files"):
            d[k] = dict(d.get(k) or {})
        return cls(**d)


@dataclass(frozen=True)
class Geometry:
    n_layer: int
    n_head: int
    n_embd: int
    bias: bool = False
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def n_planes(self) -> int:
        return self.head_dim // 2


@dataclass(frozen=True)
class Schedule:
    """The training recipe. Everything here is identical across the arms of one family; the
    family validator refuses otherwise (stats/family.py)."""
    records_per_step: int
    token_budget: int
    max_iters: int
    learning_rate: float
    min_lr: float
    warmup_iters: int
    lr_decay_iters: int
    eval_interval: int
    eval_records: int = 1024
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    #: Was the learning rate chosen by a smoke on THIS pack at THIS batch shape? topos marks
    #: inherited rates as "ASSUMPTION, no longer a measurement" (e.g. one topos config,
    #: config/sheet_v2_both.py:42, 52-58). False is allowed but every result carries the flag.
    lr_smoked: bool = False
    compile: bool = False
    #: topos's ``batch_size``: the size of the one unused training draw train.py makes before
    #: its first step (``X, Y, POS = get_batch('train')``, topos-release/train.py:383) and of
    #: each fixed-validation chunk (``evaluate_fixed_val``). A reproduction detail: it moves the
    #: batch generator, so a different value gives a different record order.
    micro_batch: int = 2
    #: Test records scored at every milestone, never used to choose anything (as morphe's
    #: eval_test_records; validation picks the step, paired_select.py).
    eval_test_records: int = field(default=0, metadata=_M2)
    #: "all": a model checkpoint per milestone (milestone 1). "best": only ckpt_best.pt at the
    #: best validation step, plus the resumable ckpt.pt.
    keep_checkpoints: str = field(default="all", metadata=_M2)

    def __post_init__(self) -> None:
        # These reach a shell command line (max_iters) and loop bounds: real ints only.
        for n in ("records_per_step", "token_budget", "max_iters", "warmup_iters",
                  "lr_decay_iters", "eval_interval", "eval_records", "micro_batch",
                  "eval_test_records"):
            v = getattr(self, n)
            if type(v) is not int or v < 0:
                raise ValueError(f"schedule.{n} must be a non-negative int, got {v!r}")


@dataclass(frozen=True)
class Finding:
    """One validation outcome. ``level`` is ``error`` (the spec is refused) or ``warn``."""
    level: Literal["error", "warn"]
    code: str
    message: str
    coordinate: str | None = None


@dataclass(frozen=True)
class Spec:
    corpus: Corpus
    geometry: Geometry
    schedule: Schedule
    coordinates: tuple[Coordinate, ...]
    #: ``read``: the coordinate may come from a source at inference. ``generate``: every
    #: coordinate must be reproducible from the prefix, withheld in training, or estimated.
    #: ``classify``: the target is the RECORD's label rather than the next token -- the form
    #: almost every published benchmark takes, in every domain this tool might touch. A classify
    #: spec needs ``corpus.n_classes``; see that field for why the label is deliberately not
    #: expressible as a coordinate.
    task: Literal["read", "generate", "classify"] = "read"
    name: str = ""
    notes: str = ""
    #: The model body (an imprinter.api.backbone reference). None: the bundled nanoGPT,
    #: imprinter.model:gpt. Hashed only when set, so milestone-1 ids do not move.
    backbone: str | None = field(default=None, metadata=_M2)
    #: Arguments for the backbone, when it takes any. A backbone reference is a bare string with
    #: no parameter mechanism of its own (unlike ``ExtractorRef.params``), so a body that is
    #: configurable -- a LoRA adapter's rank and target modules, for instance -- has nowhere
    #: else to record what it did. This belongs in the spec rather than in code or an environment
    #: variable precisely because it changes the trained model: it is part of the arm id whenever
    #: it is set, so two arms differing only in LoRA rank are two arms. Empty is the default and
    #: is omitted from the hash, so no existing id moves.
    backbone_args: Mapping[str, Any] = field(default_factory=dict, metadata=_M3)

    def __post_init__(self) -> None:
        # Naming the bundled backbone explicitly is the same model as leaving it unset: one
        # arm id, one equality, one JSON form.
        if self.backbone == DEFAULT_BACKBONE:
            object.__setattr__(self, "backbone", None)

    # ---------------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return _to_jsonable(self)

    def to_json(self, indent: int | None = 1) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Spec":
        return _spec_from_dict(d)

    @classmethod
    def from_json(cls, text: str) -> "Spec":
        return cls.from_dict(json.loads(text))

    def arm_id(self) -> str:
        """Content hash of everything that affects the trained model. ``name``, ``notes`` and
        every ``Coordinate.why`` are excluded."""
        d = _to_jsonable(self, for_hash=True)
        d.pop("name", None)
        d.pop("notes", None)
        for c in d["coordinates"]:
            c.pop("why", None)
            c.pop("acknowledge", None)
        return hashlib.sha256(_canon(d).encode()).hexdigest()[:16]

    # ---------------------------------------------------------------- validation
    def coordinate(self, name: str) -> Coordinate:
        for c in self.coordinates:
            if c.name == name:
                return c
        raise KeyError(name)

    def validate(self, stats: Mapping[str, "CoordinateStats"] | None = None) -> list[Finding]:
        """Static checks, plus the stats-dependent ones when ``stats`` is given.

        Returns every finding; the spec is refused if any has ``level == "error"``. The checks
        are the four findings of the brief made executable; each is annotated with which.
        """
        from imprinter.legality import check_kind_site  # local: keeps legality importable alone
        out: list[Finding] = []
        out.extend(self._check_task())
        names = [c.name for c in self.coordinates]
        if len(set(names)) != len(names):
            out.append(Finding("error", "DUPLICATE_NAME", f"coordinate names repeat: {names}"))
        for c in self.coordinates:
            site_of = _SITE_OF_ALLOCATION[type(c.allocation)]
            if site_of is not None and site_of is not c.site:
                out.append(Finding("error", "ALLOCATION_SITE_MISMATCH",
                                   f"{c.name}: site {c.site.value} but allocation is "
                                   f"{type(c.allocation).__name__}", c.name))
                continue
            if isinstance(c.allocation, ComponentAllocation) != (c.inject is not None):
                out.append(Finding("error", "COMPONENT_ALLOCATION",
                                   f"{c.name}: an outside injection (inject) takes a "
                                   "ComponentAllocation, and a ComponentAllocation needs inject",
                                   c.name))
                continue
            if c.inject is None:
                out.extend(check_kind_site(c))                                # finding 1
            out.extend(self._check_contract(c))                               # findings 2, 3
            if isinstance(c.allocation, RotaryAllocation):
                out.extend(self._check_rotary_refs(c))
            if isinstance(c.allocation, EmbedAllocation) and c.allocation.share_table_with:
                try:
                    other = self.coordinate(c.allocation.share_table_with)
                except KeyError:
                    out.append(Finding("error", "SHARED_TABLE_MISSING",
                                       f"{c.name} shares a table with unknown coordinate "
                                       f"{c.allocation.share_table_with!r}", c.name))
                else:
                    if other.site is not Site.EMBED:
                        out.append(Finding("error", "SHARED_TABLE_SITE",
                                           f"{c.name} shares a table with {other.name}, which "
                                           f"is not an EMBED coordinate", c.name))
            if isinstance(c.allocation, EmbedAllocation) and c.allocation.bins is None \
                    and c.allocation.rows is None and c.range is None:
                out.append(Finding("error", "EMBED_ROWS",
                                   f"{c.name}: an integer EMBED coordinate needs rows or a "
                                   "declared range (stats never reach model construction)", c.name))
            if isinstance(c.allocation, EmbedAllocation) and c.allocation.bins is not None:
                a = c.allocation
                if a.bins < 2 or a.lo is None or a.hi is None or not a.lo < a.hi:
                    out.append(Finding("error", "EMBED_BINS",
                                       f"{c.name}: binned EMBED needs bins >= 2 and lo < hi, got "
                                       f"bins={a.bins} lo={a.lo} hi={a.hi}", c.name))
            if isinstance(c.allocation, LogitBiasAllocation):
                a = c.allocation
                if a.form == "dist" and (c.width != 3 or c.kind is not Kind.METRIC):
                    out.append(Finding("error", "DIST_NEEDS_XYZ",
                                       f"{c.name}: a distance bias reads a METRIC 3-vector "
                                       f"coordinate; got {c.kind.value} width {c.width}", c.name))
                if a.form in ("rel", "abs") and c.width != 1:
                    out.append(Finding("error", "BIAS_NEEDS_SCALAR",
                                       f"{c.name}: a {a.form} bias reads a scalar coordinate; "
                                       f"got width {c.width}", c.name))
                # Sized statically: stats never reach model construction.
                if (a.buckets is None and c.range is None) or \
                        (a.buckets is not None and a.buckets < 2) or a.bucket_width <= 0 \
                        or a.key_offset < 0:
                    out.append(Finding("error", "BIAS_BUCKETS",
                                       f"{c.name}: a logit bias needs buckets >= 2 or a declared "
                                       "range, bucket_width > 0 and key_offset >= 0", c.name))
                out.append(Finding("warn", "SLOW_KERNEL",
                                   f"{c.name}: an additive logit bias drops the flash-attention "
                                   "path (topos measured 6.6x slower per step for 'rel')", c.name))
            if stats is not None and c.name in stats:
                out.extend(self._check_stats(c, stats[c.name]))               # findings 1, 2
        out.extend(self._check_planes())
        out.extend(self._check_none_site())
        out.extend(self._check_source())
        sch = self.schedule
        if sch.keep_checkpoints not in ("all", "best") or sch.eval_test_records < 0:
            out.append(Finding("error", "SCHEDULE_FIELD",
                               f"keep_checkpoints must be 'all' or 'best' and eval_test_records "
                               f">= 0; got {sch.keep_checkpoints!r}, {sch.eval_test_records}"))
        if not self.schedule.lr_smoked:
            out.append(Finding("warn", "LR_UNSMOKED",
                               "learning rate was not smoked on this pack at this batch shape; "
                               "results will carry the ASSUMED_LR flag"))
        return out

    def _check_task(self) -> list[Finding]:
        """``classify`` needs labels, and a corpus with labels needs the task to use them.

        Both directions are errors rather than warnings. A classify spec on an unlabelled corpus
        has nothing to predict; a labelled corpus trained with ``task="read"`` quietly measures
        next-token loss and is then liable to be reported against a classification benchmark,
        which is the substitution this whole layer exists to prevent.
        """
        out: list[Finding] = []
        sid = self.corpus.scored_ids
        if sid is not None:
            lo, hi = sid
            if not (0 <= lo < hi <= self.corpus.vocab_size):
                out.append(Finding("error", "SCORED_IDS_RANGE",
                                   f"{self.corpus.name}: scored_ids is {sid}, which is not a "
                                   f"half-open range inside [0, {self.corpus.vocab_size})"))
            elif self.task == "classify":
                out.append(Finding("error", "SCORED_IDS_WITH_CLASSIFY",
                                   f"{self.corpus.name}: scored_ids restricts which NEXT-TOKEN "
                                   f"targets count, and a classifier's target is the record's "
                                   f"label; one or the other, not both"))
        sp = self.corpus.scored_span
        if sp is not None:
            lo, hi = sp
            if not (0 <= lo < hi <= self.corpus.block_size):
                out.append(Finding("error", "SCORED_SPAN_RANGE",
                                   f"{self.corpus.name}: scored_span is {sp}, which is not a "
                                   f"half-open range inside [0, {self.corpus.block_size}]"))
            if self.task == "classify":
                out.append(Finding("error", "SCORED_SPAN_WITH_CLASSIFY",
                                   f"{self.corpus.name}: scored_span restricts which POSITIONS' "
                                   f"next-token predictions count, and a classifier predicts one "
                                   f"label per record; one or the other, not both"))
        us = self.corpus.unit_scale
        if us < 1:
            out.append(Finding("error", "UNIT_SCALE_RANGE",
                               f"{self.corpus.name}: unit_scale is {us}; a token spans at least "
                               f"one atomic unit"))
        elif us != 1 and sp is None:
            # A scale is only ever read through scored_units(), which is None without a span, so
            # a scale on its own expresses nothing and silently fails to buy the comparison it
            # looks like it bought.
            out.append(Finding("error", "UNIT_SCALE_NEEDS_SPAN",
                               f"{self.corpus.name}: unit_scale is {us} but no scored_span is "
                               f"set, so the scored units are undefined and nothing can be "
                               f"compared against this corpus; set scored_span too"))
        out.extend(self._check_classes())
        return out

    def _check_classes(self) -> list[Finding]:
        out: list[Finding] = []
        n = self.corpus.n_classes
        if self.task == "classify":
            if n < 2:
                out.append(Finding("error", "CLASSIFY_NEEDS_LABELS",
                                   f"{self.corpus.name}: task is 'classify' but n_classes is {n}; "
                                   f"a classification spec needs a corpus with at least two "
                                   f"labels and a labels.npy in its pack"))
            for c in self.coordinates:
                if c.at_inference.mode is InferenceMode.NONE:
                    out.append(Finding("error", "CLASSIFY_COORDINATE_ABSENT",
                                       f"{c.name}: absent at inference, so it cannot be part of a "
                                       f"classifier that has to run on unseen records", c.name))
        elif n:
            out.append(Finding("warn", "LABELS_UNUSED",
                               f"{self.corpus.name} carries {n} record labels and the task is "
                               f"{self.task!r}, so they are not used. The result is next-token "
                               f"loss and must not be reported against a classification "
                               f"benchmark."))
        return out

    def _check_source(self) -> list[Finding]:
        import re
        from imprinter.api import ComponentError
        from imprinter.data import _safe_rel, parse_source
        c, out = self.corpus, []
        bad = sorted(k for k in c.files if not re.fullmatch(r"(pack|structure)/[^/\\]+", k)
                     or k.split("/")[1] in (".", ".."))
        if bad:
            out.append(Finding("error", "DATA_SOURCE", f"{c.name}: files keys are "
                               f"'pack/<file>' or 'structure/<file>'; got {bad[:5]}"))
        if c.source is None:
            return out
        if not c.files:
            out.append(Finding("error", "DATA_SOURCE",
                               f"{c.name}: a corpus with a source must pin its bytes (files)"))
        try:
            parse_source(c.source)
            for k in c.source_files:
                _safe_rel(k)
        except ComponentError as e:
            out.append(Finding("error", "DATA_SOURCE", str(e)))
        return out

    def _check_contract(self, c: Coordinate) -> list[Finding]:
        out: list[Finding] = []
        r = c.at_inference
        if c.provenance is Provenance.ESTIMATED or r.mode is InferenceMode.ESTIMATED:
            if r.estimator is None or r.estimator_accuracy is None:
                out.append(Finding("error", "ESTIMATOR_UNMEASURED",
                                   f"{c.name}: an estimated coordinate needs a named estimator "
                                   "and its measured held-out accuracy (finding 2: a 17%-accurate "
                                   "estimate was worse than no coordinate)", c.name))
        if r.mode is InferenceMode.FROM_PREFIX and not r.parser:
            out.append(Finding("error", "NO_STREAMING_PARSER",
                               f"{c.name}: from_prefix needs a registered streaming parser", c.name))
        if r.mode is InferenceMode.WITHHELD and not (0.0 < r.withhold_frac < 1.0):
            out.append(Finding("error", "WITHHOLD_FRACTION",
                               f"{c.name}: withhold_frac must be in (0, 1), got {r.withhold_frac}",
                               c.name))
        if self.task == "generate" and r.mode in (InferenceMode.NONE, InferenceMode.FROM_SOURCE):
            out.append(Finding("error", "INFERENCE_CONTRACT",
                               f"{c.name}: task is 'generate' but the coordinate is "
                               f"{r.mode.value} at inference (finding 3: supplied in training "
                               "and absent at generation is worse than never having had it)",
                               c.name))
        if self.task == "read" and r.mode is InferenceMode.NONE:
            out.append(Finding("warn", "READ_ONLY_COORDINATE",
                               f"{c.name}: absent at inference; the result speaks to reading "
                               "with the coordinate supplied, never to generation", c.name))
        return out

    def _check_rotary_refs(self, c: Coordinate) -> list[Finding]:
        out: list[Finding] = []
        a = c.allocation
        assert isinstance(a, RotaryAllocation)
        if a.offset_on is not None:
            try:
                m = self.coordinate(a.offset_on)
            except KeyError:
                out.append(Finding("error", "OFFSET_MASK_MISSING",
                                   f"{c.name}: offset_on names unknown coordinate {a.offset_on!r}",
                                   c.name))
            else:
                if m.kind is not Kind.CATEGORICAL or m.range not in (None, 2):
                    out.append(Finding("error", "OFFSET_MASK_NOT_BOOLEAN",
                                       f"{c.name}: offset_on must name a boolean (CATEGORICAL, "
                                       f"range 2) coordinate; {m.name} is {m.kind.value} "
                                       f"range {m.range}", c.name))
        if a.layers is not None:
            if len(a.layers) != self.geometry.n_layer or set(a.layers) - {"0", "1"}:
                out.append(Finding("error", "LAYER_PLAN",
                                   f"{c.name}: layer plan {a.layers!r} must be one of '0'/'1' per "
                                   f"layer for {self.geometry.n_layer} layers", c.name))
        if a.heads is not None:
            lo, hi = a.heads
            if not (0 <= lo < hi <= self.geometry.n_head):
                out.append(Finding("error", "HEAD_RANGE",
                                   f"{c.name}: head range {a.heads} outside "
                                   f"[0, {self.geometry.n_head})", c.name))
        if a.spectrum == "geometric" and c.kind is not Kind.METRIC:
            out.append(Finding("error", "GEOMETRIC_NEEDS_METRIC",
                               f"{c.name}: a geometric spectrum encodes a distance; kind is "
                               f"{c.kind.value}", c.name))
        if a.spectrum == "period" and c.kind is not Kind.CYCLIC:
            out.append(Finding("error", "PERIOD_NEEDS_CYCLIC",
                               f"{c.name}: spectrum 'period' is for CYCLIC coordinates", c.name))
        if a.spectrum == "harmonic":
            if c.kind is not Kind.CYCLIC:
                out.append(Finding("error", "HARMONIC_NEEDS_CYCLIC",
                                   f"{c.name}: spectrum 'harmonic' is for CYCLIC coordinates", c.name))
            if len(a.harmonics) != a.planes or any(type(h) is not int or h < 1 for h in a.harmonics):
                out.append(Finding("error", "HARMONIC_PLANES",
                                   f"{c.name}: harmonic needs one positive integer harmonic per "
                                   f"plane; planes={a.planes} harmonics={a.harmonics}", c.name))
        if a.spectrum == "harmonic" and not (type(a.period) in (int, float)
                                             and math.isfinite(a.period) and a.period > 0):
            out.append(Finding("error", "HARMONIC_PERIOD",
                               f"{c.name}: period must be a finite number > 0; got {a.period!r}",
                               c.name))
        if a.spectrum == "period" and c.range is None:
            out.append(Finding("error", "PERIOD_UNDECLARED",
                               f"{c.name}: a CYCLIC coordinate must declare its period as range",
                               c.name))
        return out

    def _check_none_site(self) -> list[Finding]:
        """A Site.NONE coordinate must be referenced by some other coordinate's ``offset_on``."""
        referenced = {c.allocation.offset_on for c in self.coordinates
                      if isinstance(c.allocation, RotaryAllocation) and c.allocation.offset_on}
        return [Finding("error", "NONE_SITE_UNREFERENCED",
                        f"{c.name}: site NONE but no coordinate names it in offset_on", c.name)
                for c in self.coordinates if c.site is Site.NONE and c.name not in referenced]

    def _refuse_or_acknowledge(self, c: Coordinate, code: str, message: str) -> Finding:
        if code in c.acknowledge:
            return Finding("warn", f"{code}_ACKNOWLEDGED", f"OVERRIDDEN by the author: {message}",
                           c.name)
        return Finding("error", code, message, c.name)

    def _check_planes(self) -> list[Finding]:
        """Per (layer, head) the rotated planes must fit in head_dim/2. A remainder is allowed
        -- partial RoPE -- and reported, because plane counts are a disclosed confound
        (config/py_depth.py:24-36: 18 against 60 'is a far larger plane-count gap than anything
        this project has disclosed before')."""
        out: list[Finding] = []
        g = self.geometry
        used = [[0] * g.n_head for _ in range(g.n_layer)]
        for c in self.coordinates:
            a = c.allocation
            if not isinstance(a, RotaryAllocation):
                continue
            layers = [i for i in range(g.n_layer) if a.layers is None or a.layers[i] == "1"]
            heads = range(*a.heads) if a.heads else range(g.n_head)
            for i in layers:
                for h in heads:
                    used[i][h] += a.planes * c.width
        worst = max((used[i][h] for i in range(g.n_layer) for h in range(g.n_head)), default=0)
        if worst > g.n_planes:
            out.append(Finding("error", "PLANES_EXCEED_HEAD",
                               f"rotary allocation reaches {worst} planes in one head; "
                               f"head_dim/2 is {g.n_planes}"))
        return out

    def _check_stats(self, c: Coordinate, s: "CoordinateStats") -> list[Finding]:
        out: list[Finding] = []
        a = c.allocation
        if s.dtype == "float":
            rng = s.max - s.min                   # the largest difference two values can take
        else:
            rng = c.range if c.range is not None else s.max + 1
        if isinstance(a, RotaryAllocation) and a.spectrum not in ("period", "harmonic"):
            period = a.slowest_period()
            if period is not None and rng > period:
                if s.dtype == "float":
                    out.append(Finding("warn", "ALIASING", f"{c.name}: values span {rng:.1f} but the "
                                       f"slowest of {a.planes} planes wraps at {period:.0f}", c.name))
                else:
                    frac = s.frac_above(period)
                    msg = (f"{c.name}: values reach {rng} but the slowest of {a.planes} planes wraps "
                           f"at {period:.0f}; {100*frac:.2f}% of tokens alias (threshold "
                           f"{100*ALIASING_FRAC:.0f}%; topos chose 3 planes per level at the 2-plane "
                           "wrap, config/py_parityid.py:13-15)")
                    out.append(self._refuse_or_acknowledge(c, "ALIASING", msg) if frac > ALIASING_FRAC
                               else Finding("warn", "ALIASING", msg, c.name))
        if isinstance(a, EmbedAllocation) and a.bins is None:
            if s.dtype == "float":
                out.append(Finding("error", "EMBED_NEEDS_BINS", f"{c.name}: a float coordinate at "
                                   "EMBED needs bins, lo and hi", c.name))
            else:
                rows = a.rows if a.rows is not None else (c.range + 1 if c.range is not None else None)
                if rows is not None and s.max >= rows:
                    out.append(Finding("error", "EMBED_ROWS", f"{c.name}: values reach {s.max} but "
                                       f"the table has {rows} rows", c.name))
        if isinstance(a, RotaryAllocation) and c.kind is Kind.CATEGORICAL:
            # The rope_ref_slot failure: 57% of tokens absent and mutually coincident, so theta
            # became a presence flag and step barely moved (rope_pos.py docstring, "NO ABSENT
            # CLASS FOR THE COMMON CASE").
            if s.absent_frac > ABSENT_CLASS_FRAC:
                out.append(self._refuse_or_acknowledge(c, "ABSENT_CLASS",
                    f"{c.name}: {100*s.absent_frac:.0f}% of tokens are ABSENT on a CATEGORICAL "
                    f"rotary coordinate (threshold {100*ABSENT_CLASS_FRAC:.0f}%); they will be "
                    "mutually coincident and the presence term will be learned as a flag. Declare "
                    "a value for them, move the coordinate to EMBED, or acknowledge"))
        if isinstance(a, RotaryAllocation) and s.distinct_per_record_p99 <= 1.0:
            # A rotation delivers its value through the DIFFERENCE of two angles: one (cos, sin) is
            # applied to the query at i and the key at j, so the logit depends on theta_j - theta_i.
            # A coordinate with one distinct value per record contributes the same angle to both and
            # the difference is exactly zero:
            #
            #     (R(c) q) . (R(c) k) = q^T R(c)^T R(c) k = q^T k
            #
            # So a record-level quantity -- species, metre, task id, document class -- delivered as
            # a symmetric rotation is algebraically incapable of doing anything, at every layer and
            # every head. The harness used to accept it, and the result would read as "rotation
            # cannot carry this quantity" when it is an identity rather than a measurement.
            # POS_SHIFT cancels the same way: it shifts the index by lambda*c, and the difference of
            # shifted indices is the difference of the originals.
            #
            # EMBED is the route for a record-level value: it adds to the residual stream, where
            # nothing downstream pairs it with a second copy to cancel it.
            if s.absent_frac < 0.01:
                out.append(Finding("error", "RECORD_ROTATION_CANCELS",
                    f"{c.name}: one distinct value per record (p99 "
                    f"{s.distinct_per_record_p99:.2f}) on a ROTARY coordinate. A symmetric rotation "
                    f"carries its value in the angle DIFFERENCE between two positions, which is "
                    f"exactly zero when the value is constant within a record -- this arm cannot "
                    f"differ from its baseline by construction. Use EMBED, or vary the coordinate "
                    f"within a record", c.name))
            else:
                out.append(Finding("warn", "RECORD_ROTATION_MOSTLY_CANCELS",
                    f"{c.name}: one distinct value per record on a ROTARY coordinate, so the angle "
                    f"difference cancels. Only the presence term survives, on the "
                    f"{100*s.absent_frac:.0f}% of tokens where the value is absent -- that is a "
                    f"presence flag, not the coordinate", c.name))
        if c.provenance is Provenance.ESTIMATED and s.prefix_agreement is not None:
            if s.prefix_agreement < 0.5:
                out.append(Finding("warn", "LOW_ACCURACY",
                                   f"{c.name}: estimator agrees with the declared value on only "
                                   f"{100*s.prefix_agreement:.0f}% of tokens", c.name))
        if s.lookahead_frac > 0 and c.at_inference.mode is InferenceMode.FROM_PREFIX:
            out.append(Finding("error" if s.lookahead_frac > 0.01 else "warn", "LOOKAHEAD",
                               f"{c.name}: {100*s.lookahead_frac:.2f}% of tokens take a value that "
                               "depends on later tokens, but the contract says from_prefix", c.name))
        if c.at_inference.mode is InferenceMode.FROM_PREFIX:
            if s.prefix_agreement is None:
                if self.task == "generate":
                    out.append(Finding("error", "PREFIX_UNVERIFIED",
                                       f"{c.name}: task is 'generate' but the streaming parser "
                                       f"{c.at_inference.parser!r} has no measured agreement; run "
                                       "imprint build", c.name))
            elif s.prefix_agreement < PREFIX_AGREEMENT_MIN:
                out.append(Finding("error" if self.task == "generate" else "warn",
                                   "PREFIX_AGREEMENT",
                                   f"{c.name}: parser {c.at_inference.parser!r} reproduces the "
                                   f"training value on {100 * s.prefix_agreement:.3f}% of held-out "
                                   f"tokens (gate {100 * PREFIX_AGREEMENT_MIN:.0f}%)", c.name))
        return out


@dataclass(frozen=True)
class CoordinateStats:
    """Measured at build time by ``imprinter.cache`` and stored beside the values."""
    n_tokens: int
    absent_frac: float
    max: int
    p50: float
    p99: float
    #: Distinct values per record at p99 -- the number a ladder must count to without wrapping.
    distinct_per_record_p99: float
    #: Fraction of tokens whose value depends on tokens after them (causality audit).
    lookahead_frac: float = 0.0
    #: FROM_PREFIX contract: fraction of held-out tokens where the streaming parser's value
    #: equals the training value. None until the contract check has run.
    prefix_agreement: float | None = None
    #: Histogram tail: (threshold, fraction of tokens with value >= threshold) pairs, so
    #: ``frac_above`` can answer the aliasing question without the values on disk.
    tail: tuple[tuple[int, float], ...] = ()
    #: Smallest present value, and the value dtype ("int" or "float").
    min: float = 0.0
    dtype: str = "int"

    def frac_above(self, threshold: float) -> float:
        best = 0.0
        for t, f in self.tail:
            if t >= threshold:
                return f
            best = f
        return 0.0 if self.max < threshold else best


# ---------------------------------------------------------------------------- (de)serialise
def _canon(d: Any) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def _default(f: dataclasses.Field) -> Any:
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:
        return f.default_factory()
    return dataclasses.MISSING


def _to_jsonable(obj: Any, for_hash: bool = False) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        d = {}
        for f in dataclasses.fields(obj):
            v = getattr(obj, f.name)
            since = f.metadata.get("since", 0)
            # A since-3 field is omitted while it holds its default in EVERY serialisation, not
            # only the hashing one. Campaign terms pins store the corpus with for_hash=False and
            # include every field they knew about, so emitting a newly added key there moves all
            # 48 pins at once -- measured, before this line existed. A since-2 field is already
            # present in those pins (``"scored_span": null``) and must keep being emitted.
            if (since >= 3 or for_hash and since >= 2) and v == _default(f):
                continue
            d[f.name] = _to_jsonable(v, for_hash)
        if for_hash and hasattr(obj, "_unhashed"):
            for k in obj._unhashed():
                d.pop(k, None)
        if isinstance(obj, _ALLOCATION_TYPES):
            d["_type"] = type(obj).__name__
        return d
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x, for_hash) for x in obj]
    if isinstance(obj, Mapping):
        return {k: _to_jsonable(v, for_hash) for k, v in obj.items()}
    return obj


_ALLOCATIONS = {cls.__name__: cls for cls in _ALLOCATION_TYPES}


def _allocation_from_dict(d: Mapping[str, Any]) -> Allocation:
    d = dict(d)
    cls = _ALLOCATIONS[d.pop("_type")]
    if "heads" in d and d["heads"] is not None:
        d["heads"] = tuple(d["heads"])
    if "harmonics" in d:
        d["harmonics"] = tuple(d["harmonics"])
    return cls(**d)


def _coordinate_from_dict(d: Mapping[str, Any]) -> Coordinate:
    d = dict(d)
    d["extract"] = ExtractorRef(**d["extract"])
    d["kind"] = Kind(d["kind"])
    d["site"] = Site(d["site"])
    d["provenance"] = Provenance(d["provenance"])
    r = dict(d["at_inference"])
    r["mode"] = InferenceMode(r["mode"])
    d["at_inference"] = InferenceRule(**r)
    d["allocation"] = _allocation_from_dict(d["allocation"])
    if "acknowledge" in d:
        d["acknowledge"] = tuple(d["acknowledge"])
    return Coordinate(**d)


def _spec_from_dict(d: Mapping[str, Any]) -> Spec:
    d = dict(d)
    sch = dict(d["schedule"])
    sch["betas"] = tuple(sch["betas"])
    return Spec(
        corpus=Corpus.from_dict(d["corpus"]),
        geometry=Geometry(**d["geometry"]),
        schedule=Schedule(**sch),
        coordinates=tuple(_coordinate_from_dict(c) for c in d["coordinates"]),
        task=d.get("task", "read"),
        name=d.get("name", ""),
        notes=d.get("notes", ""),
        backbone=d.get("backbone"),
        backbone_args=dict(d.get("backbone_args", {})),
    )
