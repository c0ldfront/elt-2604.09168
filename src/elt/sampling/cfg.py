"""Classifier-free guidance (CFG) — combine conditional and unconditional logits.

``logits_cfg = (1 + w) * logits_cond - w * logits_uncond``

where ``w`` is the guidance scale. ``w = 0`` recovers the conditional model;
larger ``w`` sharpens toward the conditional distribution at the cost of mode
coverage. ELT Table 1 reports ``w = 3.0`` on ImageNet 256.
"""

from __future__ import annotations

import torch
from torch import Tensor

from elt.config import MaskGITConfig
from elt.models.looped import LoopedTransformer


def combine_logits(
    logits_cond: Tensor, logits_uncond: Tensor, guidance_scale: float
) -> Tensor:
    """CFG combination rule. ``guidance_scale=0`` falls back to ``logits_cond``."""
    if logits_cond.shape != logits_uncond.shape:
        msg = "conditional and unconditional logits must match in shape"
        raise ValueError(msg)
    if guidance_scale < 0:
        msg = f"guidance_scale must be >= 0, got {guidance_scale}"
        raise ValueError(msg)
    return (1.0 + guidance_scale) * logits_cond - guidance_scale * logits_uncond


@torch.no_grad()
def cfg_forward(
    model: LoopedTransformer,
    tokens: Tensor,
    class_labels: Tensor,
    *,
    guidance_scale: float,
    loops: int | None = None,
) -> Tensor:
    """Run two forward passes (cond + uncond) and return combined logits."""
    head = model.cfg.head
    if not isinstance(head, MaskGITConfig):
        msg = "cfg_forward requires a MaskGIT-head model"
        raise TypeError(msg)
    if head.num_classes is None:
        msg = "cfg_forward requires a class-conditional config (set num_classes)"
        raise ValueError(msg)

    cond_logits = model(tokens, loops=loops, class_labels=class_labels).logits
    null_id = head.null_class_id
    assert null_id is not None  # guaranteed by the check above
    null_labels = torch.full_like(class_labels, fill_value=null_id)
    uncond_logits = model(tokens, loops=loops, class_labels=null_labels).logits
    return combine_logits(cond_logits, uncond_logits, guidance_scale)
