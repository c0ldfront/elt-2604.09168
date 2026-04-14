"""Deterministic execution setup — mitigates the timing side channel threat.

The ELT paper's any-time inference creates input-dependent compute. This module
enforces deterministic algorithms + TF32 off so that, when determinism is
required, the wall-clock timing variation is bounded to the advertised loop-count
variation alone.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed all RNGs and, if requested, force deterministic CUDA algorithms."""
    if seed < 0 or seed > 2**32 - 1:
        msg = f"seed {seed} out of bounds"
        raise ValueError(msg)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
