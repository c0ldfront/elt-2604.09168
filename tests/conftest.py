"""Shared pytest fixtures — deterministic configs and models for every test."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

from elt.config import (
    DiffusionConfig,
    ELTConfig,
    ILSDConfig,
    LoopConfig,
    MaskGITConfig,
    TransformerConfig,
)
from elt.models.looped import LoopedTransformer
from elt.security.determinism import seed_everything


@pytest.fixture(autouse=True)
def _deterministic() -> Iterator[None]:
    """Force deterministic RNG state for every test."""
    seed_everything(0, deterministic=True)
    yield


@pytest.fixture
def tiny_maskgit_cfg() -> ELTConfig:
    """Fast, shape-correct MaskGIT config for unit tests."""
    return ELTConfig(
        transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
        loop=LoopConfig(num_layers=2, loops_max=3, loops_min=1),
        ilsd=ILSDConfig(curriculum_steps=100),
        head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        seed=0,
    )


@pytest.fixture
def tiny_diffusion_cfg() -> ELTConfig:
    """Fast, shape-correct diffusion config for unit tests."""
    return ELTConfig(
        transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
        loop=LoopConfig(num_layers=2, loops_max=3, loops_min=1),
        ilsd=ILSDConfig(curriculum_steps=100),
        head=DiffusionConfig(num_tokens=8, latent_dim=4, timesteps=50),
        seed=0,
    )


@pytest.fixture
def maskgit_model(tiny_maskgit_cfg: ELTConfig) -> LoopedTransformer:
    return LoopedTransformer(tiny_maskgit_cfg)


@pytest.fixture
def diffusion_model(tiny_diffusion_cfg: ELTConfig) -> LoopedTransformer:
    return LoopedTransformer(tiny_diffusion_cfg)


TensorTriple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@pytest.fixture
def maskgit_batch(tiny_maskgit_cfg: ELTConfig) -> TensorTriple:
    head = tiny_maskgit_cfg.head
    assert isinstance(head, MaskGITConfig)
    torch.manual_seed(42)
    targets = torch.randint(0, head.vocab_size, (4, head.num_tokens))
    mask = torch.bernoulli(torch.full(targets.shape, 0.5)).bool()
    inputs = torch.where(mask, torch.full_like(targets, head.mask_token_id), targets)
    return inputs, targets, mask


@pytest.fixture
def diffusion_batch(tiny_diffusion_cfg: ELTConfig) -> TensorTriple:
    head = tiny_diffusion_cfg.head
    assert isinstance(head, DiffusionConfig)
    torch.manual_seed(42)
    x = torch.randn(4, head.num_tokens, head.latent_dim)
    target = torch.randn_like(x)
    weight = torch.ones(4)
    return x, target, weight
