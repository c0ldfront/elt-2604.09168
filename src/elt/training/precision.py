"""Mixed-precision helpers.

``bf16`` (bfloat16) is the default for Ada/Hopper GPUs — same dynamic range as
FP32, so no loss scaler required. ``fp16`` uses ``torch.amp.GradScaler``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

import torch

Precision = Literal["fp32", "bf16", "fp16"]

_DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def dtype_of(precision: Precision) -> torch.dtype:
    return _DTYPES[precision]


@contextmanager
def autocast_ctx(precision: Precision, device_type: str) -> Iterator[None]:
    """Autocast context for the given precision; no-op for fp32."""
    if precision == "fp32":
        yield
        return
    # torch.amp.autocast is re-exported via the torch package; mypy struggles
    # with the dynamic re-export, hence the targeted ignore.
    with torch.amp.autocast(  # type: ignore[attr-defined]
        device_type=device_type, dtype=_DTYPES[precision]
    ):
        yield


def make_grad_scaler(precision: Precision, device_type: str) -> Any:
    """Return a GradScaler enabled only for fp16 on CUDA. Always safe to call.

    Return type is ``Any`` because ``torch.amp.GradScaler`` is not exposed in
    the stubs; callers get the concrete class at runtime.
    """
    enabled = precision == "fp16" and device_type == "cuda"
    return torch.amp.GradScaler(device_type, enabled=enabled)  # type: ignore[attr-defined]
