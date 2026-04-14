"""MaskGIT mask schedule and batch masking helpers.

The schedule is the paper's cosine: at training time a random ratio
``r ~ U[0, 1]`` is drawn and ``f(r) = cos(pi/2 * r)`` fraction of tokens stay
masked. At each sampling step, ``f((t+1)/T)`` governs how many stay masked.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def maskgit_schedule(ratio: float) -> float:
    """Cosine mask schedule from the MaskGIT paper: ``cos(pi/2 * r)``."""
    if not 0.0 <= ratio <= 1.0:
        msg = f"ratio must be in [0, 1], got {ratio}"
        raise ValueError(msg)
    return math.cos(math.pi * 0.5 * ratio)


def apply_maskgit_mask(
    targets: Tensor,
    *,
    mask_token_id: int,
    mask_ratio: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Corrupt ``targets`` by replacing ``mask_ratio`` of positions with ``mask_token_id``.

    Returns ``(inputs, mask)`` — ``inputs`` is the masked sequence fed to the
    model, ``mask`` is the boolean ``(B, T)`` tensor marking which positions
    were masked (and therefore must be predicted).
    """
    if targets.dim() != 2:  # noqa: PLR2004
        msg = f"expected (B, T), got {tuple(targets.shape)}"
        raise ValueError(msg)
    if not 0.0 <= mask_ratio <= 1.0:
        msg = f"mask_ratio must be in [0, 1], got {mask_ratio}"
        raise ValueError(msg)
    probs = torch.full(targets.shape, mask_ratio, dtype=torch.float32)
    mask = torch.bernoulli(probs, generator=generator).bool()
    inputs = torch.where(mask, torch.full_like(targets, mask_token_id), targets)
    return inputs, mask
