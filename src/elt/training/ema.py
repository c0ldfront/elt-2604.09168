"""Exponential moving average of model parameters.

Standard formulation used by DDPM, DiT, MaskGIT and the ELT paper lineage:

    ema = decay * ema + (1 - decay) * current

EMA weights are *not* used for training — only for evaluation and the final
published checkpoint. Use :meth:`apply_to` to swap EMA weights into the model
for sampling, and restore with :meth:`restore`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn


class ExponentialMovingAverage:
    """Shadow copy of a model's parameters, updated in-place after each step."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0.0 <= decay <= 1.0:
            msg = f"decay must be in [0, 1], got {decay}"
            raise ValueError(msg)
        self.decay = decay
        self._shadow: dict[str, Tensor] = {
            name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad
        }
        self._backup: dict[str, Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Apply ``ema = decay * ema + (1 - decay) * param`` over all tracked params."""
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            shadow = self._shadow.get(name)
            if shadow is None:
                self._shadow[name] = p.detach().clone()
                continue
            shadow.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Copy EMA weights into ``model`` in-place (no restore)."""
        for name, p in model.named_parameters():
            shadow = self._shadow.get(name)
            if shadow is not None:
                p.data.copy_(shadow.data)

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        """Context manager: swap EMA weights in, run block, restore originals."""
        self._backup = {
            name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad
        }
        try:
            self.copy_to(model)
            yield
        finally:
            for name, p in model.named_parameters():
                if name in self._backup:
                    p.data.copy_(self._backup[name].data)
            self._backup = {}

    def state_dict(self) -> dict[str, Tensor | float]:
        """Serializable EMA state (shadow tensors + decay)."""
        state: dict[str, Tensor | float] = {"__decay__": self.decay}
        state.update(self._shadow)
        return state

    def load_state_dict(self, state: dict[str, Tensor | float]) -> None:
        """Restore shadow tensors from a prior :meth:`state_dict`."""
        decay = state.get("__decay__")
        if not isinstance(decay, float):
            msg = "EMA state missing __decay__ scalar"
            raise ValueError(msg)
        self.decay = decay
        self._shadow = {k: v for k, v in state.items() if isinstance(v, Tensor)}
