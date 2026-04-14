"""Inception Score.

``IS = exp( E_x[ KL( p(y|x) || p(y) ) ] )``

where ``p(y|x)`` is the classifier's softmax for a generated image and
``p(y)`` is the marginal. Computed in chunks and reported as (mean, std)
across splits per the standard protocol.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def inception_score_from_logits(
    logits: Tensor,
    *,
    splits: int = 10,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """IS from classifier logits of shape ``(N, K)``. Returns ``(mean, std)``."""
    expected_rank = 2
    if logits.dim() != expected_rank:
        msg = "logits must be rank-2 (N, K)"
        raise ValueError(msg)
    if splits < 1:
        msg = "splits must be >= 1"
        raise ValueError(msg)
    probs = torch.softmax(logits, dim=-1)
    chunk = max(1, probs.shape[0] // splits)
    scores: list[float] = []
    for start in range(0, probs.shape[0], chunk):
        part = probs[start : start + chunk]
        if part.shape[0] == 0:
            continue
        marginal = part.mean(dim=0, keepdim=True)  # (1, K)
        kl = part * ((part + eps).log() - (marginal + eps).log())
        scores.append(math.exp(kl.sum(dim=-1).mean().item()))
    tensor = torch.tensor(scores)
    return float(tensor.mean()), float(tensor.std(unbiased=False))
