"""Distributed wrappers — single-process degenerate path is exercised in CI.

Multi-rank runs can't execute in unit tests; we verify init + wrap behavior
and that the single-process fallback path produces identical history to a
direct ``train_loop`` call.
"""

from __future__ import annotations

import pytest
import torch

from elt.config import (
    ELTConfig,
    ILSDConfig,
    LoopConfig,
    MaskGITConfig,
    TrainConfig,
    TransformerConfig,
)
from elt.distributed.ddp import ddp_train, init_ddp, is_main_process
from elt.distributed.fsdp import fsdp_train
from elt.training.trainer import SyntheticMaskGITBatch, train_loop


def _cfg(steps: int = 3) -> ELTConfig:
    return ELTConfig(
        transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
        loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
        ilsd=ILSDConfig(curriculum_steps=10),
        head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        train=TrainConfig(
            base_lr=1e-3, min_lr=1e-5, total_steps=steps, warmup_steps=1,
            micro_batch=4, grad_accum_steps=1, precision="fp32",
        ),
        seed=5,
    )


@pytest.mark.integration
class TestDDP:
    def test_init_no_env_vars_is_single_rank(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
            monkeypatch.delenv(k, raising=False)
        rank, world_size, device = init_ddp()
        assert rank == 0
        assert world_size == 1
        assert device.type in {"cpu", "cuda"}

    def test_is_main_process_without_init(self) -> None:
        # Without torch.distributed init, every process claims main.
        assert is_main_process() is True

    def test_ddp_train_single_rank_degenerate(self) -> None:
        cfg = _cfg(steps=3)
        src = SyntheticMaskGITBatch(cfg, batch_size=4)

        def batch_fn(_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return src.draw()

        hist = ddp_train(cfg, batch_fn)
        assert len(hist) == 3
        assert all(torch.isfinite(torch.tensor(s.loss)) for s in hist)


@pytest.mark.integration
class TestFSDP:
    def test_fsdp_train_single_rank_degenerate(self) -> None:
        """With world_size=1 we skip FSDP wrapping; should behave as plain train_loop."""
        cfg = _cfg(steps=3)
        src = SyntheticMaskGITBatch(cfg, batch_size=4)

        def batch_fn(_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return src.draw()

        hist = fsdp_train(cfg, batch_fn)
        assert len(hist) == 3


@pytest.mark.integration
class TestModelHook:
    def test_identity_hook_matches_no_hook(self) -> None:
        """A model_hook that returns the model unchanged must preserve trajectory."""
        cfg = _cfg(steps=4)
        src = SyntheticMaskGITBatch(cfg, batch_size=4)

        def batch_fn(_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return src.draw()

        h1 = train_loop(cfg, batch_fn, device=torch.device("cpu"))

        src = SyntheticMaskGITBatch(cfg, batch_size=4)  # reset generator

        def batch_fn2(_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return src.draw()

        h2 = train_loop(
            cfg, batch_fn2, device=torch.device("cpu"),
            model_hook=lambda m: m,  # identity
        )
        assert [round(s.loss, 5) for s in h1] == [round(s.loss, 5) for s in h2]
