"""The extension interface, version 1.

``docs/superpowers/specs/2026-10-14-extension-contracts-design.md`` is the contract. An
extension is an ordinary Python object -- a function or a class -- carrying an
``__imprinter__`` dict set by one of the five decorators below. There is no registry: a spec
names the object by import path (``"pkg.module:name"``) or by a pinned local file
(``"file:components/x.py:name#sha256=<hex>"``), and ``imprinter.resolve`` imports it, checks the
dict, and refuses anything that does not fit.

Everything a component needs is importable from here. A file under a campaign's
``components/`` may import ``imprinter.api`` and no other imprinter module; ``resolve`` refuses
one that does. Standard library only at module level, like spec.py.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Protocol

from imprinter.spec import ABSENT, Kind, Lookahead, Provenance

#: The interface version this imprinter implements, and the versions it loads. A breaking change
#: to any contract here is a new number; the previous one stays loadable for one release (ruled
#: 2026-10-14: versioned, refuse on mismatch). There is no previous version yet.
API_VERSION = 1
SUPPORTED_APIS: tuple[int, ...] = (1,)

ROLES = ("format", "coordinate", "injection", "statistic", "backbone")
HOOKS = ("rotate", "embed", "attn_bias", "qk_sum", "pos_shift", "v_sum",
         "qk_scale", "residual_gate")
#: What a coordinate's values are indexed BY. Orthogonal to ``width``, which says how many
#: values each element carries: the tree path is ``node`` x 22, a corpus label is ``record`` x 1,
#: a geometric descriptor is ``token`` x 50.
#:
#: ADDITIVE, so the interface version stays 1: ``token`` is the default, an extractor that
#: declares nothing behaves exactly as before, and nothing published is removed or redefined.
#: What it buys is storage. On the 896M-token web corpus the 22-level tree path is 157 GB per
#: token and 4.7 GB per node, because 7.8 tokens share a node on average; a per-record value is
#: 38 MB. The cache stores one row per element and ``ImprintedPack.record`` gathers to tokens
#: when it assembles a batch, which is what topos did and is why its 44-plane arm ever ran.
DOMAINS = ("token", "node", "record")
#: Refusal codes a component can cause (spec §5); imprinter.agent.api.Refusal mirrors them.
CODES = ("COMPONENT_UNRESOLVED", "COMPONENT_API", "COMPONENT_ARGS", "CODE_PIN",
         "DATA_MISMATCH", "DATA_SOURCE", "BUILD_NONDETERMINISTIC", "BUILD_KEY_MISMATCH",
         # A coordinate build whose in-memory footprint this machine cannot hold. Refused up
         # front with the arithmetic, because an OOM kill is machine-wide: one width-22
         # coordinate on a 896M-token corpus took down three unrelated campaigns.
         "CACHE_TOO_LARGE",
         "REPRODUCE_START",
         "REPRODUCE_RESULT", "REPRODUCE_ROOT", "FILE_MALFORMED",
         "PUBLISH_PUBLIC_EXISTS", "PUBLISH_OTHER_FAMILY", "PUBLISH_PICKLE", "PUBLISH_LEAK",
         "PUBLISH_LICENCE", "PUBLISH_UNSCORED", "PUBLISH_CONFIRM", "PUBLISH_UNPINNED")


class ComponentError(Exception):
    """A component could not be used. ``code`` is one of ``CODES``."""

    def __init__(self, code: str, message: str) -> None:
        if code not in CODES:
            raise ValueError(f"unknown component error code {code!r}")
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


class Stream(Protocol):
    """A streaming parser: feed one token id, get that token's value from the tokens fed since
    ``reset`` and nothing later (imprinter.contract.Stream)."""

    def reset(self) -> None: ...

    def feed(self, token: int) -> Any: ...

    def describe(self, i: int) -> str: ...


def _mark(meta: dict) -> Callable[[Any], Any]:
    def deco(obj: Any) -> Any:
        obj.__imprinter__ = dict(meta)
        return obj
    return deco


def _api(api: int) -> int:
    if not isinstance(api, int):
        raise TypeError(f"api must be an int, got {api!r}")
    return api


def coordinate(*, api: int, version: int, kind: Kind, lookahead: Lookahead = Lookahead.NONE,
               provenance: Provenance = Provenance.DERIVED, width: int = 1,
               dtype: str = "int", domain: str = "token") -> Callable[[Any], Any]:
    """``fn(rec, **args) -> array (n, ) or (n, width)``, where ``n`` is the number of elements of
    ``domain`` in the record: ``rec.n_tokens`` for ``token`` (the default), ``rec.n_nodes`` for
    ``node``, and 1 for ``record``. ``rec`` is an ``imprinter.structure.RecordView``.

    ``domain`` says what a value is indexed BY; ``width`` says how many values each element
    carries. They are independent (``DOMAINS``). A ``node`` extractor returns its per-node array
    directly instead of calling ``rec.per_token`` on it, and the cache stores one row per node --
    which is the difference between 4.7 GB and 157 GB for a 22-level tree path on a 896M-token
    corpus. ``ImprintedPack.record`` gathers to tokens when it assembles a batch, so the model
    still receives one fixed-width value per token and nothing downstream changes.

    ``dtype`` "int" uses -1 (ABSENT) for "no value"; "float" uses NaN and is for METRIC and
    CYCLIC coordinates only. ``version`` is the component's own: bump it whenever its output
    changes, because it is part of the cache key and of every arm id that uses it. Changing a
    coordinate's ``domain`` also changes its cache key, so an existing entry is never read as
    the wrong layout.
    """
    if dtype not in ("int", "float"):
        raise ValueError(f"dtype must be 'int' or 'float', got {dtype!r}")
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}, got {domain!r}")
    kind, lookahead, provenance = Kind(kind), Lookahead(lookahead), Provenance(provenance)
    if dtype == "float" and kind not in (Kind.METRIC, Kind.CYCLIC):
        raise ValueError(f"a float coordinate must be METRIC or CYCLIC, not {kind.value}")
    return _mark(dict(api=_api(api), role="coordinate", version=int(version), kind=kind,
                      lookahead=lookahead, provenance=provenance, width=int(width), dtype=dtype,
                      domain=domain))


def format(*, api: int, version: int, render: str, layout: str) -> Callable[[Any], Any]:  # noqa
    """``open(corpus, **args) -> structure`` with ``n_records``, ``tok_off``, ``record(r)`` and
    ``check()``. Optional attribute ``.stream``: a factory ``(corpus) -> Stream``. ``layout`` is
    ``"dompath"`` (a declared tree) or ``"fields"`` (per-token arrays). API version 1 adopts
    prebuilt packs; rendering raw documents into one is the data-pipeline design's job."""
    if layout not in ("dompath", "fields"):
        raise ValueError(f"layout must be 'dompath' or 'fields', got {layout!r}")
    return _mark(dict(api=_api(api), role="format", version=int(version), render=render,
                      layout=layout))


def injection(*, api: int, version: int, hook: str, kinds: Iterable[Kind]) -> Callable[[Any], Any]:
    """A ``torch.nn.Module`` class ``cls(geometry, coords)`` with the method ``hook`` names:
    ``rotate(t, pos, device) -> (cos, sin)``, ``embed(pos, t) -> (B, t, n_embd)`` or
    ``attn_bias(pos, t) -> (B, n_head, t, t)``. ``pos[name]`` is ``(B, T[, width])``, long with -1
    for absent or float32 with NaN. ``kinds`` are the value kinds it accepts. Its parameters
    are in the no-decay group unless returned by an optional ``decayed_parameters()``. It must
    initialise its own parameters (zeros, or a private ``torch.Generator``): the model's
    nanoGPT init does not touch modules under ``imprint`` and must not see extra RNG draws."""
    if hook not in HOOKS:
        raise ValueError(f"hook must be one of {HOOKS}, got {hook!r}")
    return _mark(dict(api=_api(api), role="injection", version=int(version), hook=hook,
                      kinds=frozenset(Kind(k) for k in kinds)))


def statistic(*, api: int, version: int) -> Callable[[Any], Any]:
    """``fn(A, B, *, contrast, floor, require_step, **args)``. ``A`` and ``B`` map seed ->
    ``imprinter.stats.paired.ArmRun`` (``final``, ``best``, ``curve``, ``selected_step``); pairing
    is by seed id. Returns a ``PairedResult`` or a dict with at least ``mean``, ``p`` and ``n``."""
    return _mark(dict(api=_api(api), role="statistic", version=int(version)))


def backbone(*, api: int, version: int, mode: str = "causal",
             heads: Iterable[str] = ("next_token",)) -> Callable[[Any], Any]:
    """A model body around the imprint. The decorated callable is ``build(spec, imprint, **kw) ->
    nn.Module``; it must accept and ignore keyword arguments it does not know, so that a later API
    can pass more (a task head, an encoder mode) without breaking it. The module:

      * holds ``imprint`` as ``.imprint``, so that its parameters train and the optimizer sees them;
      * ``forward(idx, targets=None, pos=None) -> (logits, loss)``. With ``targets`` it returns
        logits at every position and the mean cross-entropy (``ignore_index=-1``); without, logits
        whose ``[:, -1]`` is the last position's and ``loss`` None;
      * routes all three hooks: ``imprint.embed_sum(pos, t)`` is added to the token embedding;
        ``imprint.rotate(t, pos, device)`` gives the (cos, sin) every attention layer rotates q and
        k by (or None); ``imprint.attn_bias(pos, t)`` is added to the attention logits (or None);
      * ``configure_optimizers(weight_decay, learning_rate, betas, device_type)``.

    ``mode`` and ``heads`` declare what the backbone is trained as. This version trains
    ``mode="causal"`` with the ``"next_token"`` head only; a later milestone adds task heads
    (classification, regression) and an encoder mode by widening what the harness accepts, not by
    changing this signature."""
    heads = (heads,) if isinstance(heads, str) else tuple(heads)   # "next_token" is one head
    return _mark(dict(api=_api(api), role="backbone", version=int(version), mode=str(mode),
                      heads=heads))


def meta(obj: Any) -> dict | None:
    """The component dict set on ``obj`` itself, or None. Read from the object's own namespace,
    not by ``getattr``: an undecorated subclass must not inherit its parent's marker."""
    try:
        m = vars(obj).get("__imprinter__")
    except TypeError:
        return None
    return m if isinstance(m, dict) else None


__all__ = ["ABSENT", "API_VERSION", "CODES", "ComponentError", "HOOKS", "Kind", "Lookahead",
           "Provenance", "ROLES", "SUPPORTED_APIS", "Stream", "backbone", "coordinate", "format",
           "injection", "meta", "statistic"]
