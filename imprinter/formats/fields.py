"""Per-token field arrays beside a pack (layout "fields"): no node table, no tree. This is for data
whose per-token metadata is a set of arrays rather than a declared tree -- geometry, measurements,
labels -- where a DOM-style sidecar (record-local node ids, pre-order node tables) has nothing to
hold, and bending it to hold floats would couple unrelated structures (morphe docs/DESIGN.md D6).
Example: the bundled ``imprinter_extensions.cath`` reads a protein pack this way."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

from imprinter import api


@dataclass
class FieldStructure:
    root: str
    tok_off: Any
    arrays: dict
    widths: dict

    @classmethod
    def open(cls, root: str, pack_root: str, fields: Mapping[str, int]) -> "FieldStructure":
        import numpy as np
        arrays = {}
        for name in fields:
            p = os.path.join(root, f"{name}.npy")
            if not os.path.exists(p):
                raise FileNotFoundError(f"{root}: {name}.npy is absent; refusing rather than "
                                        "serving a field with no values")
            arrays[name] = np.load(p, mmap_mode="r")
        return cls(root, np.load(os.path.join(pack_root, "tok_off.npy"), mmap_mode="r"), arrays,
                   dict(fields))

    @property
    def n_records(self) -> int:
        return len(self.tok_off) - 1

    def record(self, r: int):
        import numpy as np
        from imprinter.structure import RecordView
        a, b = int(self.tok_off[r]), int(self.tok_off[r + 1])
        return RecordView(r=r, tok_node=None, node_path=None, n=b - a,
                          fields={k: np.asarray(v[a:b]) for k, v in self.arrays.items()})

    def check(self, sample: int = 300, seed: int = 0) -> list[str]:
        n = int(self.tok_off[-1])
        p = []
        for k, v in self.arrays.items():
            if len(v) != n:
                p.append(f"{k} has {len(v)} rows, the pack {n} tokens")
            w = 1 if v.ndim == 1 else int(v.shape[1])
            if w != self.widths[k]:
                p.append(f"{k} has width {w}, declared {self.widths[k]}")
        return p


@api.format(api=1, version=1, render="any", layout="fields")
def fields_pack(corpus):
    """A "fields" structure that declares its own fields: ``meta.json["fields"]`` in the structure
    directory maps each field name to its width (channels), and each is ``<name>.npy`` there. A pack
    whose meta.json cannot say so (a read-only pack) gets a format of its own that supplies the
    mapping, as the bundled cath extension does."""
    import json
    p = os.path.join(corpus.structure, "meta.json")
    try:
        with open(p) as f:
            declared = json.load(f)["fields"]
    except (OSError, KeyError, ValueError) as e:
        raise FileNotFoundError(f'{p}: no "fields" mapping (name -> width); refusing rather than '
                                "guessing which arrays are fields") from e
    return FieldStructure.open(corpus.structure, corpus.pack,
                               {str(k): int(v) for k, v in declared.items()})
