"""Losses — eq. 6, 7, 8, 9 contracts."""

from __future__ import annotations

import pytest
import torch

from elt.training.losses import (
    diffusion_distillation,
    diffusion_mse,
    kl_distillation,
    lambda_schedule,
    masked_cross_entropy,
    sample_student_loops,
)


class TestMaskedCrossEntropy:
    def test_zero_mask_yields_zero(self) -> None:
        logits = torch.randn(2, 4, 8)
        targets = torch.randint(0, 8, (2, 4))
        mask = torch.zeros(2, 4, dtype=torch.bool)
        loss = masked_cross_entropy(logits, targets, mask)
        assert loss.item() == 0.0

    def test_all_mask_matches_standard_ce(self) -> None:
        logits = torch.randn(2, 4, 8)
        targets = torch.randint(0, 8, (2, 4))
        mask = torch.ones(2, 4, dtype=torch.bool)
        loss_custom = masked_cross_entropy(logits, targets, mask)
        loss_builtin = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 8), targets.reshape(-1), reduction="mean"
        )
        assert torch.allclose(loss_custom, loss_builtin, atol=1e-6)

    def test_rank_validation(self) -> None:
        with pytest.raises(ValueError):
            masked_cross_entropy(
                torch.randn(4, 8),
                torch.zeros(4, dtype=torch.long),
                torch.ones(4, dtype=torch.bool),
            )


class TestKLDistillation:
    def test_identical_logits_yields_zero(self) -> None:
        logits = torch.randn(2, 4, 8)
        mask = torch.ones(2, 4, dtype=torch.bool)
        loss = kl_distillation(logits, logits, mask)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_teacher_gradient_blocked(self) -> None:
        student = torch.randn(1, 2, 4, requires_grad=True)
        teacher = torch.randn(1, 2, 4, requires_grad=True)
        mask = torch.ones(1, 2, dtype=torch.bool)
        loss = kl_distillation(student, teacher, mask)
        loss.backward()
        assert teacher.grad is None
        assert student.grad is not None


class TestDiffusionMSE:
    def test_zero_when_pred_eq_target(self) -> None:
        x = torch.randn(2, 4, 3)
        w = torch.ones(2)
        assert diffusion_mse(x, x, w).item() == pytest.approx(0.0)

    def test_weight_scales_loss(self) -> None:
        pred = torch.zeros(2, 4, 3)
        target = torch.ones(2, 4, 3)
        base = diffusion_mse(pred, target, torch.ones(2))
        scaled = diffusion_mse(pred, target, torch.full((2,), 2.0))
        assert torch.allclose(2 * base, scaled)


class TestDiffusionDistillation:
    def test_stop_grad_on_teacher(self) -> None:
        student = torch.zeros(1, 2, 3, requires_grad=True)
        teacher = torch.ones(1, 2, 3, requires_grad=True)
        w = torch.ones(1)
        loss = diffusion_distillation(student, teacher, w)
        loss.backward()
        assert teacher.grad is None


class TestLambdaSchedule:
    def test_monotone_decrease(self) -> None:
        vals = [lambda_schedule(k, 100, 1.0, 0.0) for k in range(0, 101, 10)]
        assert vals == sorted(vals, reverse=True)
        assert vals[0] == 1.0
        assert vals[-1] == 0.0

    def test_clamps_beyond_end(self) -> None:
        assert lambda_schedule(1000, 100, 1.0, 0.0) == 0.0


class TestSampleStudentLoops:
    def test_in_range(self) -> None:
        g = torch.Generator().manual_seed(0)
        for _ in range(50):
            loops = sample_student_loops(loops_min=1, loops_max=4, generator=g)
            assert 1 <= loops < 4

    def test_rejects_invalid_range(self) -> None:
        with pytest.raises(ValueError):
            sample_student_loops(loops_min=3, loops_max=3)
