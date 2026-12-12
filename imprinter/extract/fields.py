"""Per-token coordinates read from a "fields" structure (imprinter.formats.fields): one field,
several stacked as channels, or one shuffled within its record as a control.

``shift``: position t carries token t+shift's value (morphe's ``coord_shift``). Integer fields'
-1 and float fields' NaN both become NaN -- one absence convention.

Lookahead. ``field`` and ``fields`` are labelled BOUNDED: TOKEN lookahead with k = ``shift``
(none at shift 0, exactly one token at the default shift 1). The label covers token lookahead
only. A field's values are whatever the structure declares; a field computed from the whole
record (e.g. in the cath extension, chain-centred coordinates or burial) is legitimate only when
the task supplies that structure as its source (FROM_SOURCE). Whether a field is derived from
the predicted tokens themselves is a property of the data, not of this module."""
from __future__ import annotations

from typing import Any

import numpy as np

from imprinter.extract import extractor
from imprinter.spec import Kind, Lookahead, Provenance


def _shifted(v: Any, shift: int) -> np.ndarray:
    v = np.asarray(v)
    if v.dtype.kind == "b":
        v = v.astype(np.float32)
    elif v.dtype.kind in "iu":
        v = np.where(v < 0, np.nan, v).astype(np.float32)
    else:
        v = v.astype(np.float32)
    if v.ndim == 1:
        v = v[:, None]
    if shift < 0:
        raise ValueError(f"shift must be >= 0, got {shift}")
    out = np.full_like(v, np.nan)
    if shift < len(v):
        out[: len(v) - shift] = v[shift:]
    return out


@extractor("field", version=1, kind=Kind.METRIC, lookahead=Lookahead.BOUNDED,
           provenance=Provenance.DECLARED, dtype="float",
           params={"name": None, "shift": 1, "channels": None})
def field(rec: Any, name: str, shift: int = 1, channels: list[int] | None = None) -> np.ndarray:
    """One field, optionally a subset of its channels, shifted; (n,) when one channel.
    Lookahead BOUNDED means token lookahead k = shift (0 at shift 0). The field's values may
    depend on the whole record's structure, which a FROM_SOURCE task allows."""
    out = _shifted(rec.fields[name], shift)
    if channels is not None:
        out = out[:, list(channels)]
    return out[:, 0] if out.shape[1] == 1 else out


@extractor("fields", version=1, kind=Kind.METRIC, lookahead=Lookahead.BOUNDED,
           provenance=Provenance.DECLARED, dtype="float", params={"names": None, "shift": 1})
def fields(rec: Any, names: list[str], shift: int = 1) -> np.ndarray:
    """Several one-channel fields stacked as channels (e.g. morphe's sse_grid = sse_elem,
    sse_off). Lookahead BOUNDED means token lookahead k = shift (0 at shift 0). The values may
    depend on the whole record's structure, which a FROM_SOURCE task allows."""
    return np.concatenate([_shifted(rec.fields[n], shift) for n in names], axis=1)


@extractor("shuffled_field", version=1, kind=Kind.METRIC, lookahead=Lookahead.UNBOUNDED,
           provenance=Provenance.CONTROL, dtype="float",
           params={"of": None, "name": None, "shift": 1, "channels": None, "seed": 0})
def shuffled_field(rec: Any, of: str, name: str, shift: int = 1,
                   channels: list[int] | None = None, seed: int = 0) -> np.ndarray:
    """Control for coordinate ``of``: field()'s values permuted among the record's present
    tokens (morphe's ``shuf_within``), by a generator seeded on (seed, record)."""
    v = field(rec, name, shift, channels)
    v2 = v if v.ndim == 2 else v[:, None]
    idx = np.flatnonzero(~np.isnan(v2).any(axis=1))
    out = v2.copy()
    out[idx] = v2[np.random.default_rng([seed, rec.r]).permutation(idx)]
    return out if v.ndim == 2 else out[:, 0]
