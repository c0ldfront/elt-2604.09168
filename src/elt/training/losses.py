"""Ground-truth and distillation losses for ELT (eq. 6 / 7 / 8 / 9).

Discrete (MaskGIT):
    L_GT   = CE(F_(N,L)(x), y)                      # eq. 6
    L_dist = KL(F_(N,l_ss)(x) || sg(F_(N,L_max)(x))) # eq. 7

Continuous (Diffusion):
    L_GT   = u(t) * || F_(N,L)(x_t) - x_0 ||_2^2            # eq. 8
    L_dist = u(t) * || F_(N,l_ss)(x_t) - sg(F_(N,L_max)(x_t)) ||_2^2 # eq. 9
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as fn


def masked_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor,
    *,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Cross-entropy restricted to masked positions (ELT eq. 6).

    ``logits``: ``(B, T, V)``. ``targets``: ``(B, T)``. ``mask``: ``(B, T)`` with
    ``True`` at positions that were originally masked (i.e. predicted).
    """
    expected_rank = 3
    if logits.dim() != expected_rank:
        msg = "logits must be rank-3 (B, T, V)"
        raise ValueError(msg)
    if targets.shape != mask.shape:
        msg = "targets and mask must share shape (B, T)"
        raise ValueError(msg)
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    flat_mask = mask.reshape(-1)
    loss = fn.cross_entropy(
        flat_logits, flat_targets, reduction="none", label_smoothing=label_smoothing
    )
    loss = loss * flat_mask.to(loss.dtype)
    denom = flat_mask.to(loss.dtype).sum().clamp_min(1.0)
    return loss.sum() / denom


def kl_distillation(student_logits: Tensor, teacher_logits: Tensor, mask: Tensor) -> Tensor:
    """Soft-label KL(student || stop_grad(teacher)) restricted to masked positions (eq. 7)."""
    if student_logits.shape != teacher_logits.shape:
        msg = "student and teacher logits must match in shape"
        raise ValueError(msg)
    log_p_student = fn.log_softmax(student_logits, dim=-1)
    p_teacher = fn.softmax(teacher_logits.detach(), dim=-1)
    kl = fn.kl_div(log_p_student, p_teacher, reduction="none").sum(dim=-1)
    mask_f = mask.to(kl.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (kl * mask_f).sum() / denom


def diffusion_mse(pred: Tensor, target: Tensor, weight: Tensor) -> Tensor:
    """Time-weighted MSE for diffusion (eq. 8).

    ``pred``, ``target``: ``(B, T, D)``. ``weight``: ``(B,)`` per-sample ``u(t)``.
    """
    if pred.shape != target.shape:
        msg = "pred and target must share shape"
        raise ValueError(msg)
    if weight.dim() != 1 or weight.shape[0] != pred.shape[0]:
        msg = "weight must be shape (B,)"
        raise ValueError(msg)
    per_sample = (pred - target).pow(2).flatten(start_dim=1).mean(dim=1)
    return (weight * per_sample).mean()


def diffusion_distillation(
    student_pred: Tensor, teacher_pred: Tensor, weight: Tensor
) -> Tensor:
    """Time-weighted MSE between student and stop-grad teacher (eq. 9)."""
    return diffusion_mse(student_pred, teacher_pred.detach(), weight)


def lambda_schedule(
    step: int, curriculum_steps: int, lambda_max: float, lambda_min: float
) -> float:
    """Linear lambda(k) = lambda_max + (lambda_min - lambda_max) * min(k/K, 1)."""
    if curriculum_steps <= 0:
        msg = "curriculum_steps must be positive"
        raise ValueError(msg)
    t = min(max(step, 0) / curriculum_steps, 1.0)
    return lambda_max + (lambda_min - lambda_max) * t


def sample_student_loops(
    *,
    loops_min: int,
    loops_max: int,
    generator: torch.Generator | None = None,
) -> int:
    """Uniformly sample ``l_ss`` in ``[loops_min, loops_max)`` (strict upper bound)."""
    if loops_min < 1 or loops_max <= loops_min:
        msg = "require 1 <= loops_min < loops_max"
        raise ValueError(msg)
    span = loops_max - loops_min
    draw = torch.randint(low=0, high=span, size=(1,), generator=generator).item()
    return loops_min + int(draw)
