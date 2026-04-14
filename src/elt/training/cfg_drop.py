"""Classifier-free guidance: training-time class-label dropping.

With probability ``drop_prob``, replace a sample's class label with the
null-class id before computing the ILSD loss. This teaches the model to
produce a coherent unconditional distribution alongside the conditional one.

The paper uses ``drop_prob = 0.10``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def apply_cfg_dropout(
    labels: Tensor,
    *,
    null_class_id: int,
    drop_prob: float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Randomly replace labels with ``null_class_id`` — per-sample Bernoulli draw."""
    if labels.dim() != 1:
        msg = f"labels must be shape (B,); got {tuple(labels.shape)}"
        raise ValueError(msg)
    if not 0.0 <= drop_prob <= 1.0:
        msg = f"drop_prob must be in [0, 1], got {drop_prob}"
        raise ValueError(msg)
    if drop_prob == 0.0:
        return labels
    drop_mask = torch.bernoulli(
        torch.full(labels.shape, drop_prob, dtype=torch.float32), generator=generator
    ).bool()
    return torch.where(drop_mask, torch.full_like(labels, null_class_id), labels)
