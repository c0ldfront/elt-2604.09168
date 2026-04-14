"""Learning-rate schedules.

``cosine_with_warmup`` is a pure function of ``step``; no PyTorch scheduler state
is required to re-derive the LR for any step, which makes resume trivial.
"""

from __future__ import annotations

import math


def linear_warmup(step: int, warmup_steps: int, base_lr: float) -> float:
    """Linear ramp from 0 to ``base_lr`` over ``warmup_steps``."""
    if warmup_steps <= 0:
        return base_lr
    if step >= warmup_steps:
        return base_lr
    return base_lr * (step / warmup_steps)


def cosine_decay(
    step: int, start_step: int, total_steps: int, base_lr: float, min_lr: float
) -> float:
    """Half-cosine from ``base_lr`` at ``start_step`` to ``min_lr`` at ``total_steps``."""
    if total_steps <= start_step:
        return min_lr
    if step <= start_step:
        return base_lr
    if step >= total_steps:
        return min_lr
    progress = (step - start_step) / (total_steps - start_step)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def cosine_with_warmup(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup then cosine decay — paper-standard schedule."""
    if step < 0:
        msg = f"step must be non-negative, got {step}"
        raise ValueError(msg)
    if warmup_steps < 0 or total_steps <= 0 or warmup_steps >= total_steps:
        msg = "require 0 <= warmup_steps < total_steps"
        raise ValueError(msg)
    if min_lr > base_lr:
        msg = f"min_lr ({min_lr}) must be <= base_lr ({base_lr})"
        raise ValueError(msg)
    if step < warmup_steps:
        return linear_warmup(step, warmup_steps, base_lr)
    return cosine_decay(step, warmup_steps, total_steps, base_lr, min_lr)
