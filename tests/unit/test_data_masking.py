"""MaskGIT mask schedule + apply_maskgit_mask."""

from __future__ import annotations

import math

import pytest
import torch

from elt.data.masking import apply_maskgit_mask, maskgit_schedule


class TestSchedule:
    def test_endpoints(self) -> None:
        assert maskgit_schedule(0.0) == pytest.approx(1.0)
        assert maskgit_schedule(1.0) == pytest.approx(0.0, abs=1e-6)

    def test_midpoint(self) -> None:
        assert maskgit_schedule(0.5) == pytest.approx(math.cos(math.pi / 4), abs=1e-6)

    def test_rejects_out_of_range(self) -> None:
        with pytest.raises(ValueError):
            maskgit_schedule(-0.1)
        with pytest.raises(ValueError):
            maskgit_schedule(1.1)


class TestApplyMaskGITMask:
    def test_zero_ratio_leaves_untouched(self) -> None:
        targets = torch.randint(0, 16, (4, 8))
        inputs, mask = apply_maskgit_mask(targets, mask_token_id=15, mask_ratio=0.0)
        assert torch.equal(inputs, targets)
        assert not mask.any()

    def test_full_ratio_masks_all(self) -> None:
        targets = torch.randint(0, 16, (4, 8))
        inputs, mask = apply_maskgit_mask(targets, mask_token_id=15, mask_ratio=1.0)
        assert torch.equal(inputs, torch.full_like(targets, 15))
        assert mask.all()

    def test_shape_contract(self) -> None:
        targets = torch.randint(0, 16, (3, 5))
        inputs, mask = apply_maskgit_mask(targets, mask_token_id=15, mask_ratio=0.5)
        assert inputs.shape == targets.shape
        assert mask.shape == targets.shape
        assert mask.dtype is torch.bool

    def test_rejects_bad_input(self) -> None:
        with pytest.raises(ValueError):
            apply_maskgit_mask(torch.zeros(4, dtype=torch.long), mask_token_id=0, mask_ratio=0.5)
        with pytest.raises(ValueError):
            apply_maskgit_mask(
                torch.zeros(2, 2, dtype=torch.long), mask_token_id=0, mask_ratio=1.5
            )
