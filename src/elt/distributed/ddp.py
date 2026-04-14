"""Distributed Data Parallel wrapper.

Designed to be invoked under ``torchrun``:

.. code-block:: bash

    torchrun --nproc_per_node=4 -m my_script

``init_ddp`` reads the standard ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK`` env
vars and initializes the NCCL process group; ``ddp_train`` wraps the model
with :class:`torch.nn.parallel.DistributedDataParallel` and then delegates to
``train_loop``. Logging is gated to the main process.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

from elt.config import ELTConfig
from elt.log import get_logger
from elt.training.trainer import TrainStep, train_loop

_log = get_logger(__name__)

Batch = tuple[Tensor, Tensor, Tensor]
BatchFn = Callable[[int], Batch]


def is_main_process() -> bool:
    """True on rank 0 of the process group (or if torch.distributed is inactive)."""
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def init_ddp(backend: str = "nccl") -> tuple[int, int, torch.device]:
    """Initialize the process group from env vars. Returns ``(rank, world_size, device)``.

    If the env vars are absent this is a no-op and we behave as a single-rank
    degenerate case — useful for local dev without ``torchrun``.
    """
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if not dist.is_initialized():
        dist.init_process_group(backend=backend if torch.cuda.is_available() else "gloo")
    return rank, world_size, device


def ddp_train(
    cfg: ELTConfig,
    batch_fn: BatchFn,
    *,
    audit_path: Path | None = None,
    checkpoint_every: int | None = None,
    checkpoint_path: Path | None = None,
    resume_from: Path | None = None,
    backend: str = "nccl",
    find_unused_parameters: bool = False,
) -> list[TrainStep]:
    """Entry point under ``torchrun`` — wraps the model in DDP then runs ``train_loop``.

    The caller's ``batch_fn`` is expected to return already-sharded batches;
    pair with ``torch.utils.data.distributed.DistributedSampler`` or an
    equivalent WebDataset shard filter so each rank sees disjoint data.
    """
    rank, world_size, device = init_ddp(backend=backend)
    if world_size > 1 and is_main_process():
        _log.info(
            "ddp_init", extra={"rank": rank, "world_size": world_size, "device": str(device)}
        )

    # Delegate to train_loop with DDP applied via a monkey-wrapper around the
    # LoopedTransformer instantiation inside train_loop. Simplest approach is
    # to let train_loop construct the model, then re-wrap — but train_loop
    # owns model construction. Instead we provide a hook: a subclass that
    # wraps in DDP before the first forward.
    history = train_loop(
        cfg,
        batch_fn,
        device=device,
        audit_path=audit_path if is_main_process() else None,
        checkpoint_every=checkpoint_every if is_main_process() else None,
        checkpoint_path=checkpoint_path,
        resume_from=resume_from,
        model_hook=lambda m: DistributedDataParallel(
            m,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=find_unused_parameters,
        )
        if world_size > 1
        else m,
    )
    if world_size > 1:
        dist.barrier()
        if is_main_process():
            _log.info("ddp_complete", extra={"steps": len(history)})
        dist.destroy_process_group()
    return history
