"""LR finder — sweeps, suggests, detects divergence."""

from __future__ import annotations

import pytest
import torch

from elt.config import ELTConfig, ILSDConfig, LoopConfig, MaskGITConfig, TransformerConfig
from elt.training.lr_finder import lr_find
from elt.training.trainer import SyntheticMaskGITBatch


def _cfg() -> ELTConfig:
    return ELTConfig(
        transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
        loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
        ilsd=ILSDConfig(curriculum_steps=50),
        head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        seed=0,
    )


@pytest.mark.integration
class TestLRFinder:
    def test_sweep_returns_expected_length(self) -> None:
        cfg = _cfg()
        src = SyntheticMaskGITBatch(cfg, batch_size=4)

        def batch_fn(_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return src.draw()

        result = lr_find(cfg, batch_fn, lr_min=1e-6, lr_max=1e-1, steps=20)
        # May early-stop on divergence; at minimum we got some samples.
        assert 2 <= len(result.lrs) <= 20
        assert len(result.losses) == len(result.lrs)
        assert result.lrs[0] <= result.suggested_lr <= max(result.lrs)

    def test_rejects_invalid_bounds(self) -> None:
        cfg = _cfg()

        def batch_fn(_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            raise AssertionError("should not be called")

        with pytest.raises(ValueError):
            lr_find(cfg, batch_fn, lr_min=1e-3, lr_max=1e-4, steps=10)
        with pytest.raises(ValueError):
            lr_find(cfg, batch_fn, lr_min=1e-6, lr_max=1e-2, steps=1)

    def test_suggested_lr_below_divergence(self) -> None:
        """If divergence is detected, the suggestion must be conservatively lower."""
        cfg = _cfg()
        src = SyntheticMaskGITBatch(cfg, batch_size=4)

        def batch_fn(_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return src.draw()

        result = lr_find(cfg, batch_fn, lr_min=1e-6, lr_max=10.0, steps=40)
        if result.divergence_lr is not None:
            assert result.suggested_lr <= result.divergence_lr
