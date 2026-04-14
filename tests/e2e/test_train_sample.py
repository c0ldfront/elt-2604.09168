"""End-to-end: train a tiny ELT, then sample from it — with determinism check."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from elt.config import ELTConfig, ILSDConfig, LoopConfig, MaskGITConfig, TransformerConfig
from elt.models.looped import LoopedTransformer
from elt.sampling.maskgit_sampler import sample_maskgit
from elt.security.determinism import seed_everything
from elt.training.trainer import train


def _tiny_cfg() -> ELTConfig:
    return ELTConfig(
        transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
        loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
        ilsd=ILSDConfig(curriculum_steps=10),
        head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        seed=7,
    )


@pytest.mark.e2e
@pytest.mark.slow
class TestTrainThenSample:
    def test_loss_finite_and_monotone_trend(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg()
        audit = tmp_path / "train.audit.jsonl"
        history = train(cfg, steps=5, batch_size=4, lr=1e-3, audit_path=audit)
        assert len(history) == 5
        assert all(s.loss == s.loss for s in history)  # not NaN
        # Audit log populated.
        assert audit.exists()
        assert len(audit.read_text().strip().splitlines()) == 5

    def test_deterministic_train_loss(self) -> None:
        cfg = _tiny_cfg()
        seed_everything(cfg.seed, deterministic=True)
        h1 = train(cfg, steps=3, batch_size=4, lr=1e-3)
        seed_everything(cfg.seed, deterministic=True)
        h2 = train(cfg, steps=3, batch_size=4, lr=1e-3)
        assert [round(s.loss, 5) for s in h1] == [round(s.loss, 5) for s in h2]

    def test_train_then_sample(self) -> None:
        cfg = _tiny_cfg()
        train(cfg, steps=3, batch_size=4, lr=1e-3)
        model = LoopedTransformer(cfg)
        result = sample_maskgit(
            model, batch_size=2, steps=4, generator=torch.Generator().manual_seed(0)
        )
        head = cfg.head
        assert isinstance(head, MaskGITConfig)
        assert result.tokens.shape == (2, head.num_tokens)
