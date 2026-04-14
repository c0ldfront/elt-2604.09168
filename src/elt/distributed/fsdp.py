"""Fully Sharded Data Parallel wrapper.

Prefer FSDP over DDP when the model approaches VRAM limits — parameters,
gradients, and optimizer state shard across ranks. The shared-block module
is auto-wrapped at ``TransformerLayer`` granularity.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.distributed.fsdp import MixedPrecision as FSDPMixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from elt.config import ELTConfig
from elt.distributed.ddp import init_ddp, is_main_process
from elt.log import get_logger
from elt.models.block import TransformerLayer
from elt.training.trainer import TrainStep, train_loop

_log = get_logger(__name__)

Batch = tuple[Tensor, Tensor, Tensor]
BatchFn = Callable[[int], Batch]


def wrap_fsdp(
    model: nn.Module,
    *,
    precision: str = "bf16",
    device: torch.device | None = None,
) -> FullyShardedDataParallel:
    """Wrap ``model`` with FSDP using transformer-layer auto-wrap."""
    dtype_map = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    mp_dtype = dtype_map.get(precision, torch.bfloat16)
    mixed_precision = FSDPMixedPrecision(
        param_dtype=mp_dtype,
        reduce_dtype=mp_dtype,
        buffer_dtype=mp_dtype,
    )
    return FullyShardedDataParallel(
        model,
        auto_wrap_policy=partial(
            transformer_auto_wrap_policy, transformer_layer_cls={TransformerLayer}
        ),
        mixed_precision=mixed_precision,
        device_id=device.index if device is not None and device.type == "cuda" else None,
    )


def fsdp_train(
    cfg: ELTConfig,
    batch_fn: BatchFn,
    *,
    audit_path: Path | None = None,
    checkpoint_every: int | None = None,
    checkpoint_path: Path | None = None,
    resume_from: Path | None = None,
    backend: str = "nccl",
) -> list[TrainStep]:
    """FSDP counterpart to :func:`ddp_train`."""
    rank, world_size, device = init_ddp(backend=backend)
    if world_size > 1 and is_main_process():
        _log.info(
            "fsdp_init", extra={"rank": rank, "world_size": world_size, "device": str(device)}
        )
    history = train_loop(
        cfg,
        batch_fn,
        device=device,
        audit_path=audit_path if is_main_process() else None,
        checkpoint_every=checkpoint_every if is_main_process() else None,
        checkpoint_path=checkpoint_path,
        resume_from=resume_from,
        model_hook=lambda m: wrap_fsdp(m, precision=cfg.train.precision, device=device)
        if world_size > 1
        else m,
    )
    if world_size > 1:
        dist.barrier()
        if is_main_process():
            _log.info("fsdp_complete", extra={"steps": len(history)})
        dist.destroy_process_group()
    return history
