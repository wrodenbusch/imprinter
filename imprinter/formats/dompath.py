"""The topos ``_dompath`` sidecar as a format: imprinter.structure.Structure."""
from __future__ import annotations

from imprinter import api


@api.format(api=1, version=1, render="any", layout="dompath")
def dompath(corpus):
    """A declared tree in topos's ``_dompath`` layout (tok_node, node_path, node_off)."""
    from imprinter.structure import Structure
    return Structure.open(corpus.structure, corpus.pack)
