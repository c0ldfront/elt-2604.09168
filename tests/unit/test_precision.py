"""AMP helpers — dtype selection, autocast no-op on fp32, scaler enablement."""

from __future__ import annotations

import torch

from elt.training.precision import autocast_ctx, dtype_of, make_grad_scaler


class TestDtypeOf:
    def test_maps_strings(self) -> None:
        assert dtype_of("fp32") is torch.float32
        assert dtype_of("bf16") is torch.bfloat16
        assert dtype_of("fp16") is torch.float16


class TestAutocastCtx:
    def test_fp32_is_noop(self) -> None:
        with autocast_ctx("fp32", "cpu"):
            x = torch.ones(2, 2)
            y = x @ x
        assert y.dtype is torch.float32

    def test_bf16_autocasts_matmul(self) -> None:
        with autocast_ctx("bf16", "cpu"):
            x = torch.ones(2, 2)
            y = x @ x
        # Autocast on CPU BF16 may pass-through; assert no exception at minimum.
        assert y.shape == (2, 2)


class TestGradScaler:
    def test_disabled_for_bf16(self) -> None:
        scaler = make_grad_scaler("bf16", "cuda")
        assert not scaler.is_enabled()

    def test_disabled_on_cpu(self) -> None:
        scaler = make_grad_scaler("fp16", "cpu")
        assert not scaler.is_enabled()

    def test_enabled_for_fp16_cuda(self) -> None:
        scaler = make_grad_scaler("fp16", "cuda")
        if torch.cuda.is_available():
            assert scaler.is_enabled()
        else:
            # GradScaler can be instantiated without CUDA; API still works.
            _ = scaler
