"""Imprinter: the component that stamps per-token metadata onto a model's input.

Every transformer has a trivial imprinter -- it emits the sequence index. This package makes the
imprinter an explicit, declarative object (``imprinter.spec.Spec``) so that positional-metadata
experiments can be proposed, built, trained, scored and searched without a hand-written config
per arm.

Not to be confused with *weight imprinting* (Qi, Brown & Lowe, CVPR 2018), which initialises
classifier weights from embedding activations for few-shot learning. Unrelated; see README.md.

Import-safety: ``imprinter.spec``, ``imprinter.legality``, ``imprinter.stats`` and
``imprinter.agent`` depend on the standard library only. ``imprinter.sites`` and
``imprinter.model`` import torch. ``imprinter.extract`` and ``imprinter.cache`` import numpy.
"""
from imprinter.spec import (  # noqa: F401
    Kind, Site, Provenance, Lookahead, InferenceMode, ExtractorRef, InferenceRule,
    RotaryAllocation, EmbedAllocation, LogitBiasAllocation, NoAllocation, Coordinate, Corpus, Geometry,
    Schedule, Spec, Finding,
)

__version__ = "0.0.1"
