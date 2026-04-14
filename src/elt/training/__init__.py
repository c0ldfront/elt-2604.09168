"""Training surface: ILSD loss, losses, schedules, EMA, precision, trainer."""

from __future__ import annotations

from elt.training.ema import ExponentialMovingAverage
from elt.training.ilsd import ILSDLoss, ILSDOutput, ilsd_step
from elt.training.losses import (
    diffusion_distillation,
    diffusion_mse,
    kl_distillation,
    lambda_schedule,
    masked_cross_entropy,
    sample_student_loops,
)
from elt.training.lr_finder import LRFinderResult, lr_find
from elt.training.precision import autocast_ctx, dtype_of, make_grad_scaler
from elt.training.schedules import cosine_decay, cosine_with_warmup, linear_warmup
from elt.training.trainer import (
    SyntheticMaskGITBatch,
    TrainStep,
    build_optimizer,
    train,
    train_loop,
)

__all__ = [
    "ExponentialMovingAverage",
    "ILSDLoss",
    "ILSDOutput",
    "LRFinderResult",
    "SyntheticMaskGITBatch",
    "TrainStep",
    "autocast_ctx",
    "build_optimizer",
    "cosine_decay",
    "cosine_with_warmup",
    "diffusion_distillation",
    "diffusion_mse",
    "dtype_of",
    "ilsd_step",
    "kl_distillation",
    "lambda_schedule",
    "linear_warmup",
    "lr_find",
    "make_grad_scaler",
    "masked_cross_entropy",
    "sample_student_loops",
    "train",
    "train_loop",
]
