"""Distributed training surface — DDP and FSDP wrappers around ``train_loop``.

Import order is important: importing anything from this package eagerly
imports ``torch.distributed``, which is safe on single-GPU boxes.
"""

from __future__ import annotations

from elt.distributed.ddp import ddp_train, init_ddp, is_main_process
from elt.distributed.fsdp import fsdp_train, wrap_fsdp
from elt.distributed.launch import launch

__all__ = [
    "ddp_train",
    "fsdp_train",
    "init_ddp",
    "is_main_process",
    "launch",
    "wrap_fsdp",
]
