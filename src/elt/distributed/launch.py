"""In-process ``torch.multiprocessing.spawn`` helper.

Useful for integration tests and small-scale multi-GPU runs when you don't
want to invoke ``torchrun`` from a shell.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch.multiprocessing as mp


def launch(fn: Callable[..., Any], *, world_size: int, **kwargs: Any) -> None:
    """Spawn ``world_size`` worker processes, each running ``fn(**kwargs)``.

    Sets ``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``, ``MASTER_ADDR``,
    ``MASTER_PORT`` for each worker. ``fn`` should call :func:`init_ddp`
    internally to pick them up.
    """
    if world_size <= 0:
        msg = "world_size must be positive"
        raise ValueError(msg)
    if world_size == 1:
        fn(**kwargs)
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    mp.spawn(  # type: ignore[attr-defined,no-untyped-call]
        _worker, args=(world_size, fn, kwargs), nprocs=world_size, join=True
    )


def _worker(
    local_rank: int, world_size: int, fn: Callable[..., Any], kwargs: dict[str, Any]
) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(local_rank)
    fn(**kwargs)
