"""Intra-Loop Self-Distillation — the heart of ELT (eq. 5).

L_ILSD = L_GT(F_(N, L_max)(x), y)
       + lambda(k) * L_GT(F_(N, l_ss)(x), y)
       + (1 - lambda(k)) * L_dist(F_(N, l_ss)(x), sg(F_(N, L_max)(x)))

One forward pass at ``L_max`` builds the teacher; a second pass at ``l_ss`` builds
the student. Teacher gradients flow through its GT term only; student gradients
flow through both GT and distillation terms. ``sg(.)`` is enforced via ``.detach()``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from elt.config import ELTConfig, MaskGITConfig
from elt.models.looped import LoopedTransformer
from elt.training.losses import (
    diffusion_distillation,
    diffusion_mse,
    kl_distillation,
    lambda_schedule,
    masked_cross_entropy,
    sample_student_loops,
)


@dataclass(frozen=True)
class ILSDOutput:
    """Structured loss output for logging and gate checks."""

    total: Tensor
    gt_teacher: Tensor
    gt_student: Tensor
    distill: Tensor
    lambda_value: float
    student_loops: int
    teacher_loops: int


class ILSDLoss(nn.Module):
    """Compose eq. 5 from its three components."""

    def __init__(self, cfg: ELTConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        *,
        teacher_logits: Tensor,
        student_logits: Tensor,
        targets: Tensor | None,
        mask: Tensor | None,
        lambda_value: float,
        teacher_loops: int,
        student_loops: int,
        weight: Tensor | None = None,
    ) -> ILSDOutput:
        """Compute the full ILSD loss on one batch."""
        if not 0.0 <= lambda_value <= 1.0:
            msg = f"lambda must be in [0, 1], got {lambda_value}"
            raise ValueError(msg)
        head = self.cfg.head
        if isinstance(head, MaskGITConfig):
            if targets is None or mask is None:
                msg = "MaskGIT ILSD requires targets and mask"
                raise ValueError(msg)
            gt_teacher = masked_cross_entropy(
                teacher_logits, targets, mask, label_smoothing=head.label_smoothing
            )
            gt_student = masked_cross_entropy(
                student_logits, targets, mask, label_smoothing=head.label_smoothing
            )
            distill = kl_distillation(student_logits, teacher_logits, mask)
        else:
            if targets is None or weight is None:
                msg = "Diffusion ILSD requires targets (x_0) and weight (u(t))"
                raise ValueError(msg)
            gt_teacher = diffusion_mse(teacher_logits, targets, weight)
            gt_student = diffusion_mse(student_logits, targets, weight)
            distill = diffusion_distillation(student_logits, teacher_logits, weight)

        total = gt_teacher + lambda_value * gt_student + (1.0 - lambda_value) * distill
        return ILSDOutput(
            total=total,
            gt_teacher=gt_teacher.detach(),
            gt_student=gt_student.detach(),
            distill=distill.detach(),
            lambda_value=lambda_value,
            student_loops=student_loops,
            teacher_loops=teacher_loops,
        )


def ilsd_step(
    model: LoopedTransformer,
    loss_fn: ILSDLoss,
    inputs: Tensor,
    *,
    step: int,
    targets: Tensor | None = None,
    mask: Tensor | None = None,
    weight: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> ILSDOutput:
    """One ILSD training step — runs both teacher and student forward passes."""
    cfg = model.cfg
    lambda_value = lambda_schedule(
        step,
        curriculum_steps=cfg.ilsd.curriculum_steps,
        lambda_max=cfg.ilsd.lambda_max,
        lambda_min=cfg.ilsd.lambda_min,
    )
    teacher_out = model(inputs, loops=cfg.loop.loops_max)
    if cfg.loop.loops_max == cfg.loop.loops_min:
        student_loops = cfg.loop.loops_max
    else:
        student_loops = sample_student_loops(
            loops_min=cfg.loop.loops_min,
            loops_max=cfg.loop.loops_max,
            generator=generator,
        )
    student_out = model(inputs, loops=student_loops)
    result: ILSDOutput = loss_fn(
        teacher_logits=teacher_out.logits,
        student_logits=student_out.logits,
        targets=targets,
        mask=mask,
        lambda_value=lambda_value,
        teacher_loops=teacher_out.loops_executed,
        student_loops=student_out.loops_executed,
        weight=weight,
    )
    return result
