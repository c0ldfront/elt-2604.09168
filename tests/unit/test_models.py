"""Model surface — shared block, looped transformer, shape contracts."""

from __future__ import annotations

import pytest
import torch

from elt.config import (
    DiffusionConfig,
    ELTConfig,
    LoopConfig,
    MaskGITConfig,
    TransformerConfig,
)
from elt.models.block import SharedBlock, TransformerLayer, sinusoidal_positions
from elt.models.looped import LoopedTransformer


class TestSinusoidalPositions:
    def test_shape(self) -> None:
        pe = sinusoidal_positions(16, 32)
        assert pe.shape == (16, 32)

    def test_deterministic(self) -> None:
        a = sinusoidal_positions(8, 16)
        b = sinusoidal_positions(8, 16)
        assert torch.equal(a, b)

    def test_rejects_zero(self) -> None:
        with pytest.raises(ValueError):
            sinusoidal_positions(0, 8)


class TestTransformerLayer:
    def test_forward_shape(self) -> None:
        cfg = TransformerConfig(dim=32, num_heads=4)
        layer = TransformerLayer(cfg)
        x = torch.randn(2, 8, 32)
        out = layer(x)
        assert out.shape == x.shape


class TestSharedBlock:
    def test_parameter_count_scales_with_layers(self) -> None:
        cfg = TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0)
        block2 = SharedBlock(cfg, num_layers=2)
        block4 = SharedBlock(cfg, num_layers=4)
        assert 2 * block2.parameter_count() == block4.parameter_count()


class TestLoopedTransformer:
    def test_maskgit_forward(self, maskgit_model: LoopedTransformer) -> None:
        cfg = maskgit_model.cfg
        head = cfg.head
        assert isinstance(head, MaskGITConfig)
        x = torch.randint(0, head.vocab_size, (2, head.num_tokens))
        out = maskgit_model(x)
        assert out.logits.shape == (2, head.num_tokens, head.vocab_size)
        assert out.loops_executed == cfg.loop.loops_max

    def test_diffusion_forward(self, diffusion_model: LoopedTransformer) -> None:
        cfg = diffusion_model.cfg
        head = cfg.head
        assert isinstance(head, DiffusionConfig)
        x = torch.randn(2, head.num_tokens, head.latent_dim)
        out = diffusion_model(x)
        assert out.logits.shape == (2, head.num_tokens, head.latent_dim)

    def test_any_time_inference(self, maskgit_model: LoopedTransformer) -> None:
        cfg = maskgit_model.cfg
        head = cfg.head
        assert isinstance(head, MaskGITConfig)
        x = torch.randint(0, head.vocab_size, (2, head.num_tokens))
        out1 = maskgit_model(x, loops=1)
        out3 = maskgit_model(x, loops=3)
        assert out1.loops_executed == 1
        assert out3.loops_executed == 3

    def test_rejects_out_of_bounds_loops(self, maskgit_model: LoopedTransformer) -> None:
        head = maskgit_model.cfg.head
        assert isinstance(head, MaskGITConfig)
        x = torch.randint(0, head.vocab_size, (2, head.num_tokens))
        with pytest.raises(ValueError):
            maskgit_model(x, loops=99)

    def test_maskgit_rejects_float_input(self, maskgit_model: LoopedTransformer) -> None:
        with pytest.raises(TypeError):
            maskgit_model(torch.randn(2, 8))

    def test_shared_params_independent_of_loops(self) -> None:
        """Adding loops should not add parameters — the core ELT claim (Table 1)."""
        cfg_short = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        )
        cfg_long = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=8, loops_min=1),
            head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        )
        m_short = LoopedTransformer(cfg_short)
        m_long = LoopedTransformer(cfg_long)
        assert m_short.parameter_count() == m_long.parameter_count()
