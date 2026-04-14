"""Checkpoint IO via safetensors — no pickle, no arbitrary code execution.

Mitigates the tampering/EoP vectors in the threat model: ``torch.load`` on
untrusted checkpoints is a known RCE primitive. We exclusively use the
safetensors format, which is strictly tensor-only and cannot carry executable
payloads.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn


def save_checkpoint(model: nn.Module, path: Path) -> None:
    """Save a model state dict as a safetensors file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path))


def load_checkpoint(model: nn.Module, path: Path, *, strict: bool = True) -> None:
    """Load a safetensors checkpoint into ``model``.

    ``strict=True`` rejects any missing or unexpected keys — defense in depth
    against silently accepting modified checkpoints.
    """
    if not path.exists():
        msg = f"checkpoint not found: {path}"
        raise FileNotFoundError(msg)
    state = load_file(str(path), device="cpu")
    result = model.load_state_dict(state, strict=strict)
    if strict and (result.missing_keys or result.unexpected_keys):
        msg = (
            "strict checkpoint load rejected: "
            f"missing={result.missing_keys} unexpected={result.unexpected_keys}"
        )
        raise RuntimeError(msg)
    _ = torch  # keep import referenced for typing subclasses
