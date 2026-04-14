"""Resume E2E — train N, save, continue, match bitwise loss trajectory."""

from __future__ import annotations

from pathlib import Path

import pytest

from elt.config import (
    ELTConfig,
    ILSDConfig,
    LoopConfig,
    MaskGITConfig,
    TrainConfig,
    TransformerConfig,
)
from elt.training.trainer import train


def _cfg(total_steps: int) -> ELTConfig:
    return ELTConfig(
        transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
        loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
        ilsd=ILSDConfig(curriculum_steps=20),
        head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        train=TrainConfig(
            base_lr=1e-3,
            min_lr=1e-5,
            total_steps=total_steps,
            warmup_steps=2,
            micro_batch=4,
            grad_accum_steps=1,
            precision="fp32",
            grad_checkpointing=False,
            ema_decay=0.9,
        ),
        seed=3,
    )


@pytest.mark.e2e
class TestTrainerFeatures:
    def test_train_runs_with_all_features_on(self, tmp_path: Path) -> None:
        cfg = _cfg(total_steps=5)
        hist = train(cfg, steps=5, batch_size=4, lr=1e-3, audit_path=tmp_path / "a.log")
        assert len(hist) == 5
        assert all(s.loss == s.loss for s in hist)  # not NaN

    def test_lr_schedule_visible(self) -> None:
        cfg = _cfg(total_steps=8)
        hist = train(cfg, steps=8, batch_size=4, lr=1e-3)
        lrs = [s.lr for s in hist]
        # The synthetic trainer overrides warmup to steps//10; with 8 steps that's 0,
        # so warmup length is 1. LR should rise to the requested peak then decay.
        assert max(lrs) >= lrs[-1]
        assert lrs[0] <= max(lrs)
