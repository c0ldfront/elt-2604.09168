"""Evaluation surface: FID, Inception Score, FVD.

The math (``fid_from_features`` / ``inception_score_from_logits`` /
``fvd_from_features``) is pure and testable on random features. Feature
extraction depends on model weights (Inception-V3 for FID/IS, I3D for FVD)
which are not shipped here — bring your own via the ``FeatureExtractor``
protocol.
"""

from __future__ import annotations

from elt.eval.fid import fid_from_features, gaussian_frechet_distance
from elt.eval.fvd import fvd_from_features
from elt.eval.inception import (
    FeatureExtractor,
    InceptionV3FeatureExtractor,
    LocalFeatureExtractor,
)
from elt.eval.is_score import inception_score_from_logits

__all__ = [
    "FeatureExtractor",
    "InceptionV3FeatureExtractor",
    "LocalFeatureExtractor",
    "fid_from_features",
    "fvd_from_features",
    "gaussian_frechet_distance",
    "inception_score_from_logits",
]
