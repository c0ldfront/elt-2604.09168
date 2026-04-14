"""A deterministic pseudo-tokenizer for CI — maps images to pseudo-random token ids.

Not useful for quality evaluation; useful for exercising trainer / sampler
shape contracts without pulling a 100 MB VQ-VAE.
"""

from __future__ import annotations

import hashlib

import torch
from torch import Tensor

from elt.tokenizers.protocols import TokenizationResult


class RandomVQTokenizer:
    """Hash-derived pseudo-tokens; deterministic per-input."""

    def __init__(self, vocab_size: int, num_tokens: int, seed: int = 0) -> None:
        if vocab_size <= 0 or num_tokens <= 0:
            msg = "vocab_size and num_tokens must be positive"
            raise ValueError(msg)
        self.vocab_size = vocab_size
        self.num_tokens = num_tokens
        self.seed = seed

    def encode(self, images: Tensor) -> TokenizationResult:
        if images.dim() != 4:  # noqa: PLR2004 - rank-4 is the NCHW contract
            msg = f"expected (B, 3, H, W), got shape {tuple(images.shape)}"
            raise ValueError(msg)
        batch = images.shape[0]
        tokens = torch.empty(batch, self.num_tokens, dtype=torch.int64)
        bytes_needed = self.num_tokens * 4
        for i in range(batch):
            key = hashlib.sha256(
                images[i].detach().cpu().numpy().tobytes() + self.seed.to_bytes(8, "little")
            ).digest()
            # Expand key bytes to ``bytes_needed`` deterministically; take the
            # first ``num_tokens * 4`` bytes and reinterpret as int32.
            expanded = (key * ((bytes_needed // len(key)) + 1))[:bytes_needed]
            ids = torch.frombuffer(bytearray(expanded), dtype=torch.int32).to(torch.int64)
            ids = ids.abs() % self.vocab_size
            tokens[i] = ids[: self.num_tokens]
        return TokenizationResult(tokens=tokens, latents=None)

    def decode(self, tokens: Tensor) -> Tensor:
        if tokens.dim() != 2:  # noqa: PLR2004
            msg = f"expected (B, T), got shape {tuple(tokens.shape)}"
            raise ValueError(msg)
        # Reconstruct a grey placeholder image from token-id mean.
        batch, n_tokens = tokens.shape
        side = max(1, int(n_tokens**0.5))
        mean = tokens.to(torch.float32).mean(dim=1) / max(1, self.vocab_size - 1)
        return mean.view(batch, 1, 1, 1).expand(batch, 3, side * 16, side * 16)
