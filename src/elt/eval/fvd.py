"""Fréchet Video Distance — same math as FID, different feature extractor.

FVD on UCF-101 uses I3D features (Kinetics-pretrained) rather than Inception
pool3. We don't ship I3D weights; the function accepts pre-computed feature
tensors so the math can be validated independently of the extractor.
"""

from __future__ import annotations

from torch import Tensor

from elt.eval.fid import fid_from_features


def fvd_from_features(real: Tensor, fake: Tensor) -> Tensor:
    """FVD from I3D features of shape ``(N, D)``. Math is identical to FID."""
    return fid_from_features(real, fake)
