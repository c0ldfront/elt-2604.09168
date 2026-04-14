"""Learning-rate schedules — pure functions, bit-deterministic."""

from __future__ import annotations

import math

import pytest

from elt.training.schedules import cosine_decay, cosine_with_warmup, linear_warmup


class TestLinearWarmup:
    def test_zero_at_start(self) -> None:
        assert linear_warmup(0, 100, 1e-3) == 0.0

    def test_base_lr_at_warmup_end(self) -> None:
        assert linear_warmup(100, 100, 1e-3) == 1e-3

    def test_midpoint(self) -> None:
        assert linear_warmup(50, 100, 2e-3) == pytest.approx(1e-3)

    def test_past_warmup_holds(self) -> None:
        assert linear_warmup(200, 100, 2e-3) == 2e-3


class TestCosineDecay:
    def test_at_start(self) -> None:
        assert cosine_decay(100, 100, 500, 1e-3, 1e-5) == 1e-3

    def test_at_end(self) -> None:
        assert cosine_decay(500, 100, 500, 1e-3, 1e-5) == pytest.approx(1e-5)

    def test_midpoint_is_half(self) -> None:
        mid = cosine_decay(300, 100, 500, 1.0, 0.0)
        assert mid == pytest.approx(0.5, abs=1e-6)

    def test_monotone_decreasing(self) -> None:
        prev = math.inf
        for step in range(100, 501, 25):
            v = cosine_decay(step, 100, 500, 1e-3, 0.0)
            assert v <= prev
            prev = v


class TestCosineWithWarmup:
    def test_at_zero(self) -> None:
        v = cosine_with_warmup(
            0, warmup_steps=100, total_steps=500, base_lr=1e-3, min_lr=0
        )
        assert v == 0.0

    def test_peaks_at_warmup_end(self) -> None:
        v = cosine_with_warmup(
            100, warmup_steps=100, total_steps=500, base_lr=1e-3, min_lr=0
        )
        assert v == 1e-3

    def test_lands_at_min_at_total(self) -> None:
        v = cosine_with_warmup(
            500, warmup_steps=100, total_steps=500, base_lr=1e-3, min_lr=1e-5
        )
        assert v == pytest.approx(1e-5)

    def test_rejects_invalid_bounds(self) -> None:
        with pytest.raises(ValueError):
            cosine_with_warmup(10, warmup_steps=500, total_steps=100, base_lr=1e-3, min_lr=0)

    def test_rejects_negative_step(self) -> None:
        with pytest.raises(ValueError):
            cosine_with_warmup(-1, warmup_steps=10, total_steps=100, base_lr=1e-3, min_lr=0)

    def test_rejects_min_greater_than_base(self) -> None:
        with pytest.raises(ValueError):
            cosine_with_warmup(
                10, warmup_steps=10, total_steps=100, base_lr=1e-5, min_lr=1e-3
            )
