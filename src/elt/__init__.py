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
from elt.log import configure as configure_logging
from elt.log import get_logger
from elt.models.looped import LoopedTransformer
from elt.settings import ELTSettings, load_settings
from elt.training.ilsd import ILSDLoss, ilsd_step

__all__ = [
    "DiffusionConfig",
    "ELTConfig",
    "ELTSettings",
    "ILSDConfig",
    "ILSDLoss",
    "LoopConfig",
    "LoopedTransformer",
    "MaskGITConfig",
    "TrainConfig",
    "TransformerConfig",
    "__version__",
    "configure_logging",
    "get_logger",
    "ilsd_step",
    "load_settings",
]
