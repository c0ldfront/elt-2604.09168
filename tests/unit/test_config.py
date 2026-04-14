"""Config validation — bounds, immutability, threat-model invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from elt.config import (
    MAX_LOOPS,
    DiffusionConfig,
    ELTConfig,
    ILSDConfig,
    LoopConfig,
    MaskGITConfig,
    TransformerConfig,
)


class TestTransformerConfig:
    def test_defaults_are_consistent(self) -> None:
        cfg = TransformerConfig()
        assert cfg.dim % cfg.num_heads == 0

    def test_dim_must_divide_by_heads(self) -> None:
        with pytest.raises(ValidationError):
            TransformerConfig(dim=33, num_heads=4)

    def test_frozen(self) -> None:
        cfg = TransformerConfig()
        with pytest.raises(ValidationError):
            cfg.dim = 512  # type: ignore[misc]

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            TransformerConfig(unknown=1)  # type: ignore[call-arg]


class TestLoopConfig:
    def test_loops_min_le_max(self) -> None:
        with pytest.raises(ValidationError):
            LoopConfig(loops_min=5, loops_max=3)

    def test_bounds_on_loops_max(self) -> None:
        with pytest.raises(ValidationError):
            LoopConfig(loops_max=MAX_LOOPS + 1)

    def test_positive_layers(self) -> None:
        with pytest.raises(ValidationError):
            LoopConfig(num_layers=0)


class TestILSDConfig:
    def test_lambda_monotonic(self) -> None:
        with pytest.raises(ValidationError):
            ILSDConfig(lambda_max=0.2, lambda_min=0.5)

    def test_curriculum_steps_positive(self) -> None:
        with pytest.raises(ValidationError):
            ILSDConfig(curriculum_steps=0)


class TestMaskGITConfig:
    def test_mask_token_in_vocab(self) -> None:
        with pytest.raises(ValidationError):
            MaskGITConfig(vocab_size=10, mask_token_id=10)


class TestELTConfig:
    def test_effective_depth(self) -> None:
        cfg = ELTConfig(loop=LoopConfig(num_layers=8, loops_max=4))
        assert cfg.effective_depth() == 32

    def test_diffusion_head_accepted(self) -> None:
        cfg = ELTConfig(head=DiffusionConfig())
        assert isinstance(cfg.head, DiffusionConfig)

    def test_json_round_trip(self) -> None:
        cfg = ELTConfig()
        dumped = cfg.model_dump_json()
        restored = ELTConfig.model_validate_json(dumped)
        assert restored == cfg
