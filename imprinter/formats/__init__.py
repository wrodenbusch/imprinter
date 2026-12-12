"""File types (``imprinter.api.format``). A format opens a corpus's declared structure and may
carry a streaming parser as ``.stream``. ``open_structure`` is the one place the harness opens a
structure; ``Corpus.format`` None means the topos ``_dompath`` reader. Standard library only."""
from __future__ import annotations

from typing import Any


def open_structure(corpus: Any) -> Any:
    from imprinter import resolve
    return resolve.format_of(corpus).obj(corpus)
