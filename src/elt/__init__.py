"""ELT — hardened reproduction of arXiv:2604.09168.

Faithful port of *Elastic Looped Transformers for Visual Generation*
(Goyal, Agrawal, Anil, Jain, Paul, Kusupati — Google DeepMind, 2026).

Paper anchor: docs/2604.09168.pdf.
"""

from __future__ import annotations

from elt._version import __version__
from elt.config import (
    DiffusionConfig,
    ELTConfig,
    ILSDConfig,
    LoopConfig,
    MaskGITConfig,
    TrainConfig,
    TransformerConfig,
)
from elt.models.looped import LoopedTransformer
from elt.training.ilsd import ILSDLoss, ilsd_step

__all__ = [
    "DiffusionConfig",
    "ELTConfig",
    "ILSDConfig",
    "ILSDLoss",
    "LoopConfig",
    "LoopedTransformer",
    "MaskGITConfig",
    "TrainConfig",
    "TransformerConfig",
    "__version__",
    "ilsd_step",
]
