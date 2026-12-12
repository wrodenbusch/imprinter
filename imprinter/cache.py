"""Run extractors once, store the values beside their stats, invalidate by key.

LAYOUT
    $IMPRINTER_CACHE/<corpus.name>/<coord_key>/values.npy     int16 or int32, (n_elements[, width])
                                              /stats.json     CoordinateStats
                                              /manifest.json  the key's components, plus ``domain``

ELEMENTS, not always tokens. A coordinate declares what its values are indexed by
(``api.DOMAINS``): ``token`` (the default and the original), ``node``, or ``record``. The rows
stored here are one per element, and ``ImprintedPack.record`` gathers them to tokens when it
assembles a batch, so the model still sees one fixed-width value per token. This is why the
22-level tree path is storable at all: 896M tokens x 22 levels is 157 GB, and 115M nodes x 22 is
4.7 GB, because 7.8 tokens share a node. topos stored it per node for the same reason.
``CoordinateStats`` stays defined over TOKENS whatever the domain -- each element weighted by how
many tokens it covers -- because its fields gate refusals whose thresholds were tuned per token.

KEY  sha256 of (realpath(corpus.pack), realpath(corpus.structure), the structure manifest's
     hash, extractor name, version, params, width), plus -- only when set, so milestone-1
     keys are unchanged -- the ``domain`` when it is not ``token``, the extractor's ``fn``
     reference, the corpus ``format`` reference,
     and, for a structure with no manifest, its meta.json hash. For a content-addressed corpus
     (``Corpus.files`` set), its data id in place of the paths and manifest. Anything else -- the spec's site, kind,
     allocation, schedule -- is NOT in the key: the same values serve every arm that reads
     them, which is the point. Two coordinates that differ only in site share one cache entry.

INVALIDATION is by key: a bumped extractor version or a rebuilt structure gets a new
directory; the old one is left until ``gc`` finds no registered spec referencing it.
values.npy is never rewritten, so a run that started against one entry keeps its values;
stats.json is rewritten atomically when a prefix agreement is stored.

WHAT THIS REPLACES. topos derives a new PACK per coordinate and symlinks every untouched array
so the token stream stays byte-identical (slice_levels.py:18-25 argues it). That discipline is
right and fragile: it lives in seven scripts, the derived pack's name is the coordinate's name
(e.g. topos's ``py_ast_423k_dparentg``), and the model refuses a path wider than its level
count, so a 2-level arm needs 2-level data (e.g. topos's config/sheet_grid.py:14-19). Here the token stream
is one pack, coordinates are separate arrays, and width is a property of the coordinate.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

from imprinter.spec import Coordinate, CoordinateStats, Corpus

_DEFAULT_ROOT = os.path.join(os.path.dirname(__file__), "..", "cache")


def cache_root() -> str:
    """Read at call time, so a test or a shell can point it elsewhere."""
    return os.environ.get("IMPRINTER_CACHE", _DEFAULT_ROOT)


@dataclass(frozen=True)
class CacheEntry:
    key: str
    path: str
    stats: CoordinateStats
    #: What the stored rows are indexed by: "token" (one row per token, the original and the
    #: default), "node" or "record". Read from the entry's manifest; an entry written before
    #: domains existed has no such field and reads as "token", which is what it is. Consumers
    #: branch on this -- ``ImprintedPack.record`` gathers, and the whole-corpus readers refuse.
    domain: str = "token"

    @property
    def values_path(self) -> str:
        return os.path.join(self.path, "values.npy")


def domain_of(coord: Coordinate) -> str:
    """What ``coord``'s values are indexed by, for the cache key. **Never imports anything.**

    This is reached from ``key_for`` and therefore from every ``lookup``, including inside the
    scoring process -- which must not load an agent's code, because the scorer boundary is the
    whole reason a family's statistic is computed in a clean process. An earlier version of this
    function resolved an outside ``fn`` to read its declaration, and a cache lookup then imported
    agent-local modules as a side effect and tripped SCORER_CONTAMINATED. Reading a key must
    never run a component.

    So: a built-in alias comes from the registry, which is a dict lookup, and an outside ``fn``
    reads as "token" here. That is sound rather than a compromise. The key already contains the
    extractor's identity (the alias, or the pinned ``fn`` reference with its sha256) and its
    ``version``, and a domain is a property of that function at that version -- so two entries
    agreeing on identity and version necessarily agree on domain, and the field distinguishes
    nothing extra for them. What it does catch is a BUILT-IN whose domain changes without a
    version bump, which is exactly what happened when ``path`` became per-node: without the
    domain in the key, an existing per-token entry for it would be read as per-node.

    ``build`` never trusts this function: it takes the domain from the resolved metadata and
    writes it into the manifest, and ``lookup`` reads it back from there.
    """
    ref = coord.extract
    if ref.fn is not None:
        return "token"
    from imprinter import extract
    try:
        return extract.get(ref.name).domain
    except KeyError:
        return "token"      # an unknown alias refuses later, with a better message than this


def _key_parts(corpus: Corpus, coord: Coordinate) -> dict:
    import hashlib
    # The domain enters the key ONLY when it is not "token", so every entry built before
    # domains existed keeps its key byte for byte -- which matters because campaigns were
    # training against those entries when this landed. A per-node and a per-token build of the
    # same extractor must never share a directory: the rows mean different things and the
    # consumer would read one as the other.
    domain = domain_of(coord)
    extra = {} if domain == "token" else {"domain": domain}
    if corpus.content_addressed:
        from imprinter.data import data_id
        parts = {"data": data_id(corpus.files), "extractor": coord.extract.name,
                 "version": coord.extract.version, "params": dict(coord.extract.params),
                 "width": coord.width, **extra}
        if coord.extract.fn is not None:
            parts["fn"] = coord.extract.fn
        if corpus.format is not None:
            parts["format"] = corpus.format
        return parts
    man = os.path.join(corpus.structure, "manifest.json")
    mh = ""
    if os.path.exists(man):
        with open(man, "rb") as f:
            mh = hashlib.sha256(f.read()).hexdigest()
    parts = {"pack": os.path.realpath(corpus.pack), "structure": os.path.realpath(corpus.structure),
             "manifest_sha256": mh, "extractor": coord.extract.name,
             "version": coord.extract.version, "params": dict(coord.extract.params),
             "width": coord.width, **extra}
    if coord.extract.fn is not None:
        parts["fn"] = coord.extract.fn
    if corpus.format is not None:
        parts["format"] = corpus.format
    if not mh:                                     # a "fields" structure has no manifest
        meta = os.path.join(corpus.structure, "meta.json")
        if os.path.exists(meta):
            with open(meta, "rb") as f:
                parts["meta_sha256"] = hashlib.sha256(f.read()).hexdigest()
    return parts


def key_for(corpus: Corpus, coord: Coordinate) -> str:
    """The cache key. Deterministic in the inputs listed in the module docstring."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(_key_parts(corpus, coord), sort_keys=True).encode()
                          ).hexdigest()[:16]


def _entry_dir(corpus: Corpus, coord: Coordinate) -> str:
    return os.path.join(cache_root(), corpus.name, key_for(corpus, coord))


def _read_stats(path: str) -> CoordinateStats:
    import json
    with open(os.path.join(path, "stats.json")) as f:
        d = json.load(f)
    d["tail"] = tuple(tuple(x) for x in d["tail"])
    return CoordinateStats(**d)


def _read_domain(path: str) -> str:
    """The stored layout, from the entry's manifest. Absent means "token": an entry written
    before domains existed holds one row per token, which is exactly what that field would say."""
    import json
    p = os.path.join(path, "manifest.json")
    if not os.path.exists(p):
        return "token"
    try:
        with open(p) as f:
            return str(json.load(f).get("domain", "token"))
    except (OSError, ValueError):
        return "token"


def lookup(corpus: Corpus, coord: Coordinate) -> CacheEntry | None:
    path = _entry_dir(corpus, coord)
    if not os.path.exists(os.path.join(path, "stats.json")):
        return None
    return CacheEntry(os.path.basename(path), path, _read_stats(path), _read_domain(path))


def build(corpus: Corpus, coord: Coordinate, *, verify_sample: int = 300, seed: int = 0) -> CacheEntry:
    """Run the extractor over every record, write values and stats, verify on a sample.

    Stats computed here feed ``Spec.validate(stats=...)``: ``max``/``p99`` for aliasing,
    ``absent_frac`` for the categorical-on-rotary check, ``distinct_per_record_p99`` for the
    ladder count. The causality audit (``lookahead_frac``) re-runs the extractor on random
    prefixes of ``verify_sample`` records and counts tokens whose value changed; it is what
    depth_parent_pack.py:118-125 and parity_id_pack.py:338-340 each do by hand.
    """
    import dataclasses
    import json

    import numpy as np

    from imprinter import data, resolve
    from imprinter.api import ComponentError
    from imprinter.formats import open_structure

    if corpus.content_addressed and not data.matches(corpus):
        raise ComponentError("DATA_MISMATCH", f"{corpus.name}: the bytes at {corpus.pack} are not "
                             "the corpus's files; run imprint fetch")
    found = lookup(corpus, coord)
    if found is not None:
        return found
    res = resolve.coordinate_fn(coord.extract)
    fn, is_float = res.obj, res.meta.get("dtype") == "float"
    st = open_structure(corpus)
    problems = st.check()
    if problems:
        raise ValueError(f"structure {corpus.structure} fails its invariants: {problems[:3]}")
    params = dict(coord.extract.params)
    n_tok = int(st.tok_off[-1])
    # Where the rows go. ``domain`` says what one row IS -- a token, a node, or a whole record --
    # and the offsets that slice a record's rows differ accordingly. See api.DOMAINS for why
    # this exists: the 22-level tree path is 157 GB per token and 4.7 GB per node.
    domain = (res.meta or {}).get("domain", "token")
    if domain == "token":
        offs, n_elem, unit = st.tok_off, n_tok, "tokens"
    elif domain == "node":
        if st.node_off is None:
            raise ComponentError("COMPONENT_ARGS", f"{coord.name}: a per-node coordinate needs a "
                                 f"structure with a node table, and {corpus.structure} has none "
                                 "(the 'fields' layout is per-token only)")
        offs, n_elem, unit = st.node_off, int(st.node_off[-1]), "nodes"
        if st.tok_node is None:
            raise ComponentError("COMPONENT_ARGS", f"{coord.name}: a per-node coordinate needs "
                                 "tok_node to gather through, and this structure has none")
    else:
        offs, n_elem, unit = None, st.n_records, "records"
    # **Refuse a build that would exhaust the machine, with the arithmetic, instead of inviting
    # the OOM killer.** This is not hypothetical: building `path` (width 22) on the 896M-token
    # web corpus allocated an int64 buffer of 157 GB, then `astype` made a narrowed second copy,
    # and the kernel killed the process at 161 GB resident -- taking three unrelated
    # autoresearch campaigns, their job queues and a calibration run down with it, because an
    # OOM kill is machine-wide and does not respect whose work it was.
    #
    # It sizes ELEMENTS, not tokens, so a per-node coordinate is charged what it actually costs.
    # That is the fix for the case above: the same coordinate is 4.7 GB per node.
    _refuse_if_too_big(coord, n_elem, is_float, domain=domain, unit=unit)
    vals = np.empty((n_elem,) if coord.width == 1 else (n_elem, coord.width),
                    np.float32 if is_float else np.int64)
    for i in range(st.n_records):
        lo, hi = (i, i + 1) if offs is None else (int(offs[i]), int(offs[i + 1]))
        v = np.asarray(fn(st.record(i), **params), np.float32 if is_float else None)
        # The FULL shape, not just the element count. ``vals[lo:hi]`` is (hi-lo, width), and
        # numpy broadcasts a (hi-lo, 1) right-hand side across every column: a coordinate
        # declaring width 3 whose extractor returned one value per element was cached as three
        # identical columns, every arm and seed read the duplicated values, and ``reproduce``
        # rebuilt the same wrong thing and called it a match. Nothing downstream compares an
        # extractor's output with ``Coordinate.width``.
        want = (hi - lo,) if coord.width == 1 else (hi - lo, coord.width)
        if v.shape != want:
            raise ValueError(f"{coord.extract.name} returned shape {tuple(v.shape)} for record "
                             f"{i}, expected {want} ({hi - lo} {unit} x width {coord.width})")
        vals[lo:hi] = v
    stats = _measure(vals, st, fn, params, verify_sample, seed, domain=domain)
    path = _entry_dir(corpus, coord)
    tmp = f"{path}.tmp-{os.getpid()}"
    os.makedirs(tmp, exist_ok=True)
    if is_float:
        np.save(os.path.join(tmp, "values.npy"), vals)
    else:
        small = vals.min() >= -32768 and vals.max() < 32768
        np.save(os.path.join(tmp, "values.npy"), vals.astype(np.int16 if small else np.int32))
    with open(os.path.join(tmp, "stats.json"), "w") as f:
        json.dump(dataclasses.asdict(stats), f, indent=1)
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        # ``domain`` is always written, even when "token", so a reader never has to guess which
        # kind of silence it is looking at. It is in the KEY only when non-default.
        json.dump({**_key_parts(corpus, coord), "domain": domain}, f, indent=1)
    try:
        os.replace(tmp, path)          # atomic; nothing is ever overwritten in place
    except OSError:
        import shutil
        shutil.rmtree(tmp)             # another builder got there first; keep theirs
    return lookup(corpus, coord)


def _refuse_if_too_big(coord: Coordinate, n_elem: int, is_float: bool, *,
                       domain: str = "token", unit: str = "tokens") -> None:
    """Refuse before allocating, naming the numbers, when a build cannot fit in this machine.

    Sizes ELEMENTS of the coordinate's domain, not tokens: a per-node coordinate allocates one
    row per node, and charging it per token would refuse the very thing that makes it fit.

    Peak is roughly twice the buffer: the build array plus the narrowed copy ``astype`` makes
    for the stored file. A quarter of total RAM is the budget, which leaves room for the
    structure memmaps, the stats pass, and whatever else is running -- an OOM kill is
    machine-wide, so a coordinate build that is merely large is still everyone else's problem.
    """
    from imprinter.api import ComponentError
    wide = max(int(coord.width), 1)
    buf = n_elem * wide * (4 if is_float else 8)
    peak = buf * 2
    total = 0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
                break
    except OSError:
        return                      # no /proc: not this function's job to guess
    if not total or peak <= total // 4:
        return
    g = 1 << 30
    hint = ("a narrower coordinate (fewer levels: `path` accepts `levels`), a smaller corpus, "
            "or the streaming build this cache does not yet have (imprinter/cache.py)")
    if domain == "token":
        hint = ("declaring the extractor `domain=\"node\"` or `domain=\"record\"` if its values "
                "are really per node or per record -- many tokens share a node, so that alone "
                "cut the 22-level tree path from 157 GB to 4.7 GB; otherwise " + hint)
    raise ComponentError(
        "CACHE_TOO_LARGE",
        f"{coord.name}: building this coordinate needs about {peak / g:.0f} GB of memory "
        f"({n_elem:,} {unit} x width {wide} x {4 if is_float else 8} bytes, doubled by the "
        f"narrowing copy), and this machine has {total / g:.0f} GB total. Refusing rather than "
        f"inviting the OOM killer, which is machine-wide and would take down anything else "
        f"running. Options: {hint}.")


def _measure(vals, st, fn, params, verify_sample, seed, *, domain: str = "token"
             ) -> CoordinateStats:
    """``CoordinateStats`` for a built array, PER TOKEN whatever the array is indexed by.

    Every field of ``CoordinateStats`` is defined over tokens -- ``n_tokens``, ``absent_frac``,
    the ``tail`` the aliasing refusal reads, ``lookahead_frac`` -- and those thresholds were
    tuned against per-token fractions. So a node spanning fifty tokens counts fifty times, and
    the numbers a per-node build reports are the numbers its per-token equivalent would have
    reported. Redefining them per element would have been cheaper and would have quietly moved
    the refusal boundary.

    The token-domain path below is the original code, untouched, so no existing figure moves.
    """
    if domain != "token":
        return _measure_weighted(vals, st, fn, params, verify_sample, seed, domain)
    import numpy as np
    from imprinter.spec import ABSENT
    is_float = vals.dtype.kind == "f"
    miss = ~np.isfinite(vals) if is_float else (vals == ABSENT)
    absent = miss if vals.ndim == 1 else miss.all(axis=1)
    present = vals[~miss]
    n = len(absent)
    if len(present):
        mx = int(np.ceil(present.max())) if is_float else int(present.max())
        mn = float(present.min())
    else:
        mx, mn = 0, 0.0
    srt = np.sort(present)
    thr = (np.arange(1, mx + 1) if mx <= 4096
           else np.unique(np.round(np.logspace(0, np.log10(mx), 256)).astype(np.int64)))
    # fraction over ALL tokens; absent tokens have no value and count as not exceeding
    frac_ge = (len(present) - np.searchsorted(srt, thr, side="left")) / n
    rng = np.random.default_rng(seed)
    sample = rng.choice(st.n_records, min(verify_sample, st.n_records), replace=False)
    changed = total = 0
    distinct = []
    for r in sample:
        a, b = int(st.tok_off[r]), int(st.tok_off[r + 1])
        full = vals[a:b]
        fmiss = ~np.isfinite(full) if is_float else (full == ABSENT)
        distinct.append(len(np.unique(full[~fmiss])))
        if b - a < 2:
            continue
        k = int(rng.integers(1, b - a))
        pv = np.asarray(fn(st.record(int(r)).prefix(k), **params), dtype=vals.dtype)
        diff = pv != full[:k]
        if is_float:                                   # NaN == NaN for this audit
            diff &= ~(np.isnan(pv) & np.isnan(full[:k]))
        changed += int(diff.any(axis=1).sum() if diff.ndim > 1 else diff.sum())
        total += k
    return CoordinateStats(
        n_tokens=n, absent_frac=float(absent.mean()), max=mx,
        p50=float(np.percentile(present, 50)) if len(present) else 0.0,
        p99=float(np.percentile(present, 99)) if len(present) else 0.0,
        distinct_per_record_p99=float(np.percentile(distinct, 99)) if distinct else 0.0,
        lookahead_frac=changed / total if total else 0.0,
        tail=tuple((int(t), float(f)) for t, f in zip(thr, frac_ge)),
        min=mn, dtype="float" if is_float else "int")


def _token_weights(st, domain: str, n_elem: int):
    """How many tokens each element of ``domain`` covers -- the weight that makes a per-element
    array report per-token statistics.

    Built in one streaming pass over ``tok_node`` for the node domain, record by record, because
    the whole point is never to materialise anything per token: an array of each token's global
    node id would be 7 GB on the corpus this exists for. A node no token maps to gets weight 0
    and so contributes nothing, which is correct -- it is absent from the expanded array too.
    """
    import numpy as np
    if domain == "record":
        return np.diff(np.asarray(st.tok_off, np.int64))
    w = np.zeros(n_elem, np.int64)
    for r in range(st.n_records):
        a, b = int(st.tok_off[r]), int(st.tok_off[r + 1])
        na, nb = int(st.node_off[r]), int(st.node_off[r + 1])
        tn = np.asarray(st.tok_node[a:b], np.int64)
        tn = tn[tn >= 0]                       # tokens outside the tree belong to no node
        if len(tn):
            w[na:nb] += np.bincount(tn, minlength=nb - na)[: nb - na]
    return w


def _weighted_hist(vals, w, mx: int):
    """Weighted count of every integer value 0..mx over all (element, channel) slots.

    One ``bincount`` per channel, so the transient is one column's worth rather than the whole
    array flattened and its weights repeated -- repeating the weights for a 115M x 22 coordinate
    would be 20 GB, which is the thing this design exists to avoid.
    """
    import numpy as np
    hist = np.zeros(mx + 1, np.float64)
    cols = 1 if vals.ndim == 1 else vals.shape[1]
    for k in range(cols):
        col = vals if vals.ndim == 1 else vals[:, k]
        ok = col >= 0                           # ABSENT (-1) is not a value
        if ok.any():
            hist += np.bincount(np.asarray(col[ok], np.int64), weights=w[ok], minlength=mx + 1)
    return hist


def _measure_weighted(vals, st, fn, params, verify_sample, seed, domain: str) -> CoordinateStats:
    """``_measure`` for a non-token domain: the same per-token numbers, weighted by span.

    Integer coordinates only. A float coordinate in a non-token domain would need weighted
    quantiles over a continuous distribution, and guessing at that would put wrong numbers into
    the field that gates the aliasing refusal -- so it refuses instead, and says so.
    """
    import numpy as np
    from imprinter.api import ComponentError
    from imprinter.spec import ABSENT
    if vals.dtype.kind == "f":
        raise ComponentError("COMPONENT_ARGS",
                             f"a float coordinate with domain={domain!r} is not supported: its "
                             "per-token statistics need weighted quantiles over a continuous "
                             "distribution, and this build will not guess at the number the "
                             "aliasing refusal reads. Use an integer coordinate, or "
                             "domain='token'.")
    n_elem = len(vals)
    n_tokens = int(st.tok_off[-1])
    w = _token_weights(st, domain, n_elem)
    elem_off = None if domain == "record" else st.node_off

    absent = (vals == ABSENT) if vals.ndim == 1 else (vals == ABSENT).all(axis=1)
    # A token that maps to NO element -- one outside the tree -- has no value and is absent,
    # exactly as it was when this coordinate was stored per token. It is invisible to a count
    # over elements, so it has to be added back explicitly: every record in the synthetic
    # corpus opens with such a token, and without this term ``absent_frac`` read 0.000 where
    # the per-token build read 0.057. That field gates the categorical-on-rotary refusal.
    orphan = n_tokens - int(w.sum())
    absent_frac = (float(w[absent].sum()) + orphan) / n_tokens if n_tokens else 0.0

    # ``vals.max()`` and not ``vals[vals >= 0].max()``: ABSENT is -1, below every real value, so
    # the plain maximum already IS the largest present value. The masked form copies every
    # present slot to find one number -- 20 GB on the 115M x 22 coordinate this exists for,
    # measured, which is most of what the per-node layout had just saved.
    mx = int(vals.max()) if vals.size else 0
    mx = max(mx, 0)
    hist = _weighted_hist(vals, w, mx)
    cum = np.cumsum(hist)
    n_vals = float(cum[-1]) if len(cum) else 0.0      # weighted count of present value slots
    nz = np.flatnonzero(hist > 0)
    mn = float(nz[0]) if len(nz) else 0.0
    mx = int(nz[-1]) if len(nz) else 0

    def value_at(i: int) -> float:
        """The i-th smallest value of the expanded array (0-based)."""
        return float(np.searchsorted(cum, i + 1, side="left"))

    def wq(q: float) -> float:
        """``np.percentile(expanded, q)`` with numpy's default linear interpolation, computed
        from the weighted histogram so the expanded array never has to exist."""
        if n_vals <= 0:
            return 0.0
        pos = q / 100.0 * (n_vals - 1)
        lo = int(np.floor(pos))
        frac = pos - lo
        a = value_at(lo)
        return a if frac == 0 else a * (1 - frac) + value_at(lo + 1) * frac

    thr = (np.arange(1, mx + 1) if mx <= 4096
           else np.unique(np.round(np.logspace(0, np.log10(mx), 256)).astype(np.int64)))
    # fraction over ALL tokens, matching the token path: values at or above t, weighted, over
    # the token count. ``cum[t-1]`` is the weighted count of values strictly below t.
    below = np.where(thr > 0, cum[np.clip(thr - 1, 0, len(cum) - 1)], 0.0) if len(cum) else \
        np.zeros(len(thr))
    frac_ge = (n_vals - below) / n_tokens if n_tokens else np.zeros(len(thr))

    rng = np.random.default_rng(seed)
    sample = rng.choice(st.n_records, min(verify_sample, st.n_records), replace=False)
    changed = total = 0
    distinct = []
    for r in sample:
        a, b = int(st.tok_off[r]), int(st.tok_off[r + 1])
        lo, hi = (int(r), int(r) + 1) if elem_off is None else (int(elem_off[r]),
                                                                int(elem_off[r + 1]))
        full = vals[lo:hi]
        # Distinct values as the EXPANDED array would show them: an element no token maps to is
        # not in it, so a zero-weight element must not contribute a value.
        seen = full[(full >= 0) & (w[lo:hi, None] > 0 if full.ndim > 1 else w[lo:hi] > 0)]
        distinct.append(len(np.unique(seen)))
        if b - a < 2:
            continue
        k = int(rng.integers(1, b - a))
        pv = np.asarray(fn(st.record(int(r)).prefix(k), **params), dtype=vals.dtype)
        m = min(len(pv), len(full))
        diff = pv[:m] != full[:m]
        bad = diff.any(axis=1) if diff.ndim > 1 else diff
        # ``lookahead_frac`` is a fraction of TOKENS. An element whose value changed taints
        # every one of the prefix's tokens that maps to it, so count those tokens rather than
        # the elements -- the per-token meaning the field is documented to have.
        if domain == "record":
            changed += int(k) if bool(np.any(bad)) else 0
        else:
            tn = np.asarray(st.tok_node[a:a + k], np.int64)
            ids = np.flatnonzero(bad)
            if len(ids):
                changed += int(np.isin(tn, ids).sum())
        total += k
    return CoordinateStats(
        n_tokens=n_tokens, absent_frac=absent_frac, max=mx,
        p50=wq(50), p99=wq(99),
        distinct_per_record_p99=float(np.percentile(distinct, 99)) if distinct else 0.0,
        lookahead_frac=changed / total if total else 0.0,
        tail=tuple((int(t), float(f)) for t, f in zip(thr, frac_ge)),
        min=mn, dtype="int")


def stats_for(coords: Mapping[str, Coordinate], corpus: Corpus) -> dict[str, CoordinateStats]:
    out = {}
    for name, c in coords.items():
        e = lookup(corpus, c)
        if e is not None:
            out[name] = e.stats
    return out


def gc(referenced_keys: set[str], dry_run: bool = True) -> list[str]:
    """Remove cache directories whose key no registered spec references. Not in milestone 1."""
    raise NotImplementedError("cache gc is out of scope for milestone 1")


def open_values(entry: CacheEntry) -> Any:
    """Memory-map the values array (numpy)."""
    import numpy as np
    return np.load(entry.values_path, mmap_mode="r")


_PKG_ROOT = os.path.dirname(os.path.abspath(__file__))


def _format_module(parser: str) -> Any:
    """The module that defines the format ``parser`` names (a legacy alias applied). A module
    reference is imported, not vetted: this locates files to hash, and ``contract.stream_factory``
    vets the component before the parser runs. A file reference goes through ``resolve``."""
    import importlib
    import sys
    from imprinter import resolve
    from imprinter.api import ComponentError
    ref = resolve.LEGACY_ALIASES.get(parser, parser)
    kind, where, attr, _ = resolve.parse(ref)
    if kind == "file":
        obj = resolve.resolve(ref, role="format").obj
    else:
        try:
            obj = getattr(importlib.import_module(where), attr)
        except Exception as e:
            raise ComponentError("COMPONENT_UNRESOLVED", f"{parser}: cannot locate {ref}: "
                                 f"{type(e).__name__}: {e}") from e
    mod = sys.modules.get(getattr(obj, "__module__", None) or "")
    if mod is None or not getattr(mod, "__file__", None):
        raise ComponentError("COMPONENT_UNRESOLVED", f"{parser}: {ref} has no source file to "
                             "fingerprint")
    return mod


def _parser_sources(parser: str) -> list[tuple[str, str]]:
    """(label, path) of every file ``parser``'s behaviour can depend on, sorted by label: core's
    contract.py and formats/__init__.py and, for a parser that is a format's ``.stream``, every
    ``*.py`` of the package that defines the format (only the module's own file when the format
    is defined in a plain module). A label is the path relative to the directory that holds the
    top-level package, so a rename moves the fingerprint. A parser in ``contract._PARSERS``
    depends on the core files only."""
    import sys
    from imprinter import contract

    def label(path: str, top_dir: str) -> str:
        return os.path.relpath(path, top_dir).replace(os.sep, "/")

    base = os.path.dirname(_PKG_ROOT)
    out = [(label(p, base), p) for p in (os.path.join(_PKG_ROOT, "contract.py"),
                                         os.path.join(_PKG_ROOT, "formats", "__init__.py"))]
    if parser not in contract._PARSERS:
        mod = _format_module(parser)
        tf = os.path.abspath(sys.modules[mod.__name__.split(".")[0]].__file__)
        top_dir = os.path.dirname(os.path.dirname(tf) if os.path.basename(tf) == "__init__.py" else tf)
        f = os.path.abspath(mod.__file__)
        if os.path.basename(f) == "__init__.py":
            for d, dirs, names in os.walk(os.path.dirname(f)):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                out += [(label(os.path.join(d, n), top_dir), os.path.join(d, n))
                        for n in names if n.endswith(".py")]
        else:
            out.append((label(f, top_dir), f))
    return sorted(out)


def parser_fingerprint(parser: str) -> str:
    """sha256 over ``_parser_sources(parser)``: each file contributes its label and its bytes, in
    label order (so a rename counts). Coarse on purpose: any edit in those files invalidates the
    parser's stored report. A stored report is only valid for the code that produced it."""
    import hashlib
    h = hashlib.sha256()
    for label, path in _parser_sources(parser):
        with open(path, "rb") as f:
            data = f.read()
        h.update(label.encode() + b"\0" + len(data).to_bytes(8, "big") + data)
    return h.hexdigest()


def read_prefix_report(entry: CacheEntry, parser: str) -> dict | None:
    """The stored report for ``parser``, or None when absent or when its fingerprint is missing
    or differs from the parser's current source (the report is then stale)."""
    import json
    p = os.path.join(entry.path, f"prefix_{parser}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        rep = json.load(f)
    return rep if rep.get("fingerprint") == parser_fingerprint(parser) else None


def _put_json(entry: CacheEntry, name: str, obj) -> None:
    import json
    tmp = os.path.join(entry.path, f".{name}.tmp-{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, os.path.join(entry.path, name))


def set_prefix_agreement(entry: CacheEntry, agreement: float) -> None:
    """Point ``prefix_agreement`` in stats.json at ``agreement`` (atomic replace)."""
    import dataclasses
    stats = dataclasses.replace(_read_stats(entry.path), prefix_agreement=agreement)
    _put_json(entry, "stats.json", dataclasses.asdict(stats))


def write_prefix_report(entry: CacheEntry, parser: str, report: dict) -> None:
    """Store a FROM_PREFIX agreement report as ``prefix_<parser>.json`` (stamped with the
    parser's source fingerprint) and set ``prefix_agreement`` in stats.json to its agreement.
    Both files are replaced atomically; ``values.npy`` is never touched. stats.json holds ONE
    agreement shared by every parser on the entry (last writer wins); the per-parser file is
    the source of truth, and ``contract.prefix_report`` re-asserts stats.json from it on read."""
    rep = dict(report, fingerprint=parser_fingerprint(parser))
    _put_json(entry, f"prefix_{parser}.json", rep)
    set_prefix_agreement(entry, rep["agreement"])
