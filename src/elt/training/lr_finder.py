"""Learning-rate range test ("LR finder").

Run a short warm-up over an exponential sweep of learning rates and report
the LR at which loss begins to diverge. Classic Smith (2017) / fast.ai
technique. Use before committing to a long training run.

The finder does not mutate the caller's model — it constructs a fresh one
from ``cfg`` with a fresh optimizer, sweeps, then drops everything. Returns
the sweep as a list of (lr, smoothed_loss) pairs and the recommended LR.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.optim import AdamW

from elt.config import ELTConfig
from elt.models.looped import LoopedTransformer
from elt.security.determinism import seed_everything
from elt.training.ilsd import ILSDLoss, ilsd_step

Batch = tuple[Tensor, Tensor, Tensor]
BatchFn = Callable[[int], Batch]


@dataclass(frozen=True)
class LRFinderResult:
    """Output of :func:`lr_find`."""

    lrs: list[float]
    losses: list[float]
    suggested_lr: float
    divergence_lr: float | None


def lr_find(
    cfg: ELTConfig,
    batch_fn: BatchFn,
    *,
    lr_min: float = 1e-8,
    lr_max: float = 1.0,
    steps: int = 100,
    smoothing: float = 0.05,
    divergence_threshold: float = 4.0,
) -> LRFinderResult:
    """Exponential LR sweep; returns (lrs, smoothed losses, suggested LR).

    The suggested LR is the point of steepest descent on the smoothed-loss
    curve — a conservative choice, one order of magnitude below the divergence
    point is also a common heuristic.
    """
    min_steps = 2
    if steps < min_steps:
        msg = "steps must be >= 2"
        raise ValueError(msg)
    if lr_min <= 0 or lr_max <= lr_min:
        msg = "require 0 < lr_min < lr_max"
        raise ValueError(msg)
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LoopedTransformer(cfg).to(device)
    loss_fn = ILSDLoss(cfg).to(device)
    opt = AdamW(model.parameters(), lr=lr_min)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    lrs: list[float] = []
    losses: list[float] = []
    smoothed = 0.0
    best_loss = math.inf
    divergence_lr: float | None = None
    log_lr_min, log_lr_max = math.log(lr_min), math.log(lr_max)

    model.train()
    for step in range(steps):
        frac = step / (steps - 1)
        lr = math.exp(log_lr_min + frac * (log_lr_max - log_lr_min))
        for pg in opt.param_groups:
            pg["lr"] = lr

        inputs, targets, mask = (t.to(device) for t in batch_fn(step))
        out = ilsd_step(
            model, loss_fn, inputs, step=step, targets=targets, mask=mask, generator=gen
        )
        opt.zero_grad(set_to_none=True)
        out.total.backward()  # type: ignore[no-untyped-call]
        opt.step()

        loss_val = float(out.total.detach())
        smoothed = loss_val if step == 0 else smoothing * loss_val + (1 - smoothing) * smoothed
        lrs.append(lr)
        losses.append(smoothed)
        best_loss = min(best_loss, smoothed)
        if smoothed > divergence_threshold * best_loss and divergence_lr is None:
            divergence_lr = lr
            break

    suggested_lr = _suggest_lr(lrs, losses, divergence_lr)
    return LRFinderResult(
        lrs=lrs, losses=losses, suggested_lr=suggested_lr, divergence_lr=divergence_lr
    )


def _suggest_lr(lrs: list[float], losses: list[float], divergence_lr: float | None) -> float:
    """Pick the LR at the steepest negative gradient of ``loss(log lr)``."""
    min_points = 3
    if len(lrs) < min_points:
        return lrs[0]
    log_lrs = [math.log(x) for x in lrs]
    grads = [
        (losses[i + 1] - losses[i - 1]) / (log_lrs[i + 1] - log_lrs[i - 1])
        for i in range(1, len(lrs) - 1)
    ]
    best_idx = min(range(len(grads)), key=lambda i: grads[i])
    suggestion = lrs[best_idx + 1]
    # Cap conservatively below any divergence point.
    if divergence_lr is not None:
        suggestion = min(suggestion, divergence_lr / 10)
    return suggestion
