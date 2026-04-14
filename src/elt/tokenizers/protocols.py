"""VQTokenizer protocol — structural interface every tokenizer must satisfy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from torch import Tensor


@dataclass(frozen=True)
class TokenizationResult:
    """Output of :meth:`VQTokenizer.encode`.

    ``tokens``: integer ids, shape ``(B, T)`` with ``T = num_tokens``.
    ``latents``: the pre-quantization continuous features, if the tokenizer
    exposes them; ``None`` otherwise.
    """

    tokens: Tensor
    latents: Tensor | None = None


@runtime_checkable
class VQTokenizer(Protocol):
    """Structural protocol for VQ tokenizers.

    Implementations must be side-effect-free on construction (no network
    traffic, no implicit weight downloads). Weight loading is the caller's
    responsibility and should happen through an explicit factory.
    """

    vocab_size: int
    num_tokens: int

    def encode(self, images: Tensor) -> TokenizationResult:
        """``images``: ``(B, 3, H, W)`` in ``[0, 1]`` or ``[-1, 1]``. Returns ids ``(B, T)``."""
        ...

    def decode(self, tokens: Tensor) -> Tensor:
        """``tokens``: ``(B, T)`` int64. Returns reconstructed images ``(B, 3, H, W)``."""
        ...
