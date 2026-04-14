"""MaskGIT-style iterative decoding (ELT §3.6 eq. 14-15 baseline).

At each step, all currently-masked positions are scored by the model. We keep
the ``top-k`` most confident predictions and re-mask the rest for the next step.
Cosine masking schedule: ``f(t) = cos(pi/2 * t/T)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from elt.config import MaskGITConfig
from elt.models.looped import LoopedTransformer
from elt.security.bounds import check_loops


@dataclass(frozen=True)
class SampleResult:
    """Final sampled tokens plus per-step audit data."""

    tokens: Tensor
    steps: int
    loops_per_step: int


def _cosine_schedule(step: int, total_steps: int) -> float:
    t = (step + 1) / total_steps
    return math.cos(math.pi * 0.5 * t)


@torch.no_grad()
def sample_maskgit(
    model: LoopedTransformer,
    *,
    batch_size: int,
    steps: int = 12,
    loops: int | None = None,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> SampleResult:
    """Draw ``batch_size`` sequences via MaskGIT iterative decoding."""
    head = model.cfg.head
    if not isinstance(head, MaskGITConfig):
        msg = "sample_maskgit requires a MaskGIT-head model"
        raise TypeError(msg)
    if steps <= 0:
        msg = "steps must be positive"
        raise ValueError(msg)
    if temperature <= 0:
        msg = "temperature must be positive"
        raise ValueError(msg)
    loop_cfg = model.cfg.loop
    effective_loops = loops if loops is not None else loop_cfg.loops_max
    check_loops(effective_loops, loops_min=loop_cfg.loops_min, loops_max=loop_cfg.loops_max)

    tokens = torch.full(
        (batch_size, head.num_tokens), fill_value=head.mask_token_id, dtype=torch.int64
    )
    model.eval()
    for step in range(steps):
        logits = model(tokens, loops=effective_loops).logits
        probs = torch.softmax(logits / temperature, dim=-1)
        sampled = torch.multinomial(
            probs.reshape(-1, probs.shape[-1]), num_samples=1, generator=generator
        ).reshape(tokens.shape)
        confidence = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        masked_positions = tokens == head.mask_token_id
        # Determine how many positions remain masked after this step.
        mask_ratio = _cosine_schedule(step, steps)
        keep_masked = max(0, int(mask_ratio * head.num_tokens))
        remaining_mask = _select_lowest_confidence(confidence, masked_positions, keep_masked)
        tokens = torch.where(masked_positions, sampled, tokens)
        tokens = torch.where(remaining_mask, torch.full_like(tokens, head.mask_token_id), tokens)
    return SampleResult(tokens=tokens, steps=steps, loops_per_step=effective_loops)


def _select_lowest_confidence(
    confidence: Tensor, masked_positions: Tensor, keep_masked: int
) -> Tensor:
    """Return a boolean mask selecting the ``keep_masked`` lowest-confidence positions per row.

    Only positions that were masked *before* this step are eligible — fully
    decoded positions stay frozen.
    """
    if keep_masked <= 0:
        return torch.zeros_like(masked_positions)
    neg_inf = torch.tensor(float("-inf"), dtype=confidence.dtype)
    scored = torch.where(masked_positions, -confidence, neg_inf)
    _, num_tokens = scored.shape
    k = min(keep_masked, num_tokens)
    _, idx = torch.topk(scored, k=k, dim=-1, largest=True, sorted=False)
    out = torch.zeros_like(masked_positions)
    out.scatter_(1, idx, True)
    return out & masked_positions
