"""Class-conditional LoopedTransformer + CFG helpers."""

from __future__ import annotations

import pytest
import torch

from elt.config import ELTConfig, LoopConfig, MaskGITConfig, TransformerConfig
from elt.models.looped import LoopedTransformer
from elt.sampling.cfg import cfg_forward, combine_logits
from elt.training.cfg_drop import apply_cfg_dropout


def _cond_cfg(num_classes: int = 10) -> ELTConfig:
    return ELTConfig(
        transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
        loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
        head=MaskGITConfig(
            vocab_size=16, num_tokens=8, mask_token_id=15, num_classes=num_classes
        ),
        seed=0,
    )


class TestClassConditioning:
    def test_forward_requires_labels(self) -> None:
        cfg = _cond_cfg()
        m = LoopedTransformer(cfg)
        with pytest.raises(ValueError, match="class_labels"):
            m(torch.randint(0, 16, (2, 8)))

    def test_forward_shape(self) -> None:
        cfg = _cond_cfg()
        m = LoopedTransformer(cfg)
        x = torch.randint(0, 16, (4, 8))
        labels = torch.tensor([0, 3, 7, 9])
        out = m(x, class_labels=labels)
        assert out.logits.shape == (4, 8, 16)

    def test_null_class_id_accepted(self) -> None:
        cfg = _cond_cfg(num_classes=10)
        m = LoopedTransformer(cfg)
        head = cfg.head
        assert isinstance(head, MaskGITConfig)
        x = torch.randint(0, 16, (2, 8))
        labels = torch.full((2,), head.null_class_id)
        out = m(x, class_labels=labels)
        assert torch.isfinite(out.logits).all()

    def test_unconditional_model_ignores_labels(self) -> None:
        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        )
        m = LoopedTransformer(cfg)
        out = m(torch.randint(0, 16, (2, 8)))
        assert out.logits.shape == (2, 8, 16)


class TestCFGCombine:
    def test_zero_guidance_returns_cond(self) -> None:
        cond = torch.randn(2, 8, 16)
        uncond = torch.randn(2, 8, 16)
        assert torch.equal(combine_logits(cond, uncond, 0.0), cond)

    def test_scales_difference(self) -> None:
        cond = torch.ones(1, 1, 4)
        uncond = torch.zeros(1, 1, 4)
        # (1+w)*1 - w*0 = 1 + w
        assert torch.allclose(combine_logits(cond, uncond, 3.0), torch.full_like(cond, 4.0))

    def test_rejects_negative_scale(self) -> None:
        with pytest.raises(ValueError, match="guidance_scale"):
            combine_logits(torch.zeros(1), torch.zeros(1), -0.5)

    def test_rejects_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="match in shape"):
            combine_logits(torch.zeros(2, 4), torch.zeros(2, 3), 1.0)


class TestCFGForward:
    def test_runs_two_branches(self) -> None:
        cfg = _cond_cfg()
        m = LoopedTransformer(cfg)
        x = torch.randint(0, 16, (2, 8))
        labels = torch.tensor([1, 2])
        combined = cfg_forward(m, x, labels, guidance_scale=2.0)
        assert combined.shape == (2, 8, 16)

    def test_requires_class_conditional_model(self) -> None:
        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        )
        m = LoopedTransformer(cfg)
        with pytest.raises(ValueError, match="num_classes"):
            cfg_forward(
                m,
                torch.randint(0, 16, (2, 8)),
                torch.zeros(2, dtype=torch.long),
                guidance_scale=1.0,
            )


class TestCFGDropout:
    def test_zero_drop_returns_original(self) -> None:
        labels = torch.tensor([1, 2, 3])
        out = apply_cfg_dropout(labels, null_class_id=99, drop_prob=0.0)
        assert torch.equal(out, labels)

    def test_full_drop_replaces_all(self) -> None:
        labels = torch.tensor([1, 2, 3])
        out = apply_cfg_dropout(labels, null_class_id=99, drop_prob=1.0)
        assert torch.equal(out, torch.full_like(labels, 99))

    def test_rejects_bad_shape(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            apply_cfg_dropout(torch.zeros(2, 3, dtype=torch.long), null_class_id=0, drop_prob=0.5)

    def test_rejects_bad_prob(self) -> None:
        with pytest.raises(ValueError, match="drop_prob"):
            apply_cfg_dropout(torch.zeros(3, dtype=torch.long), null_class_id=0, drop_prob=1.5)
