"""Generic VQ-VAE tokenizer loaded from safetensors.

Expects three files named ``encoder.safetensors``, ``decoder.safetensors``,
``codebook.safetensors`` in a directory. The encoder/decoder state_dicts
must match the ``nn.Module`` you pass in via ``encoder_cls`` / ``decoder_cls``.
This is an adapter, not a concrete VQ-VAE implementation — bring your own
architecture (MaskGIT VQ, VQ-GAN, etc.).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from elt.tokenizers.protocols import TokenizationResult

EncoderFactory = Callable[[], nn.Module]
DecoderFactory = Callable[[], nn.Module]


class SafetensorsVQTokenizer:
    """Adapter: wire your encoder + decoder + codebook from safetensors files."""

    def __init__(
        self,
        *,
        vocab_size: int,
        num_tokens: int,
        weights_dir: Path,
        encoder_factory: EncoderFactory,
        decoder_factory: DecoderFactory,
        device: torch.device | None = None,
    ) -> None:
        if vocab_size <= 0 or num_tokens <= 0:
            msg = "vocab_size and num_tokens must be positive"
            raise ValueError(msg)
        self.vocab_size = vocab_size
        self.num_tokens = num_tokens
        self.device = device or torch.device("cpu")

        for name in ("encoder.safetensors", "decoder.safetensors", "codebook.safetensors"):
            if not (weights_dir / name).exists():
                msg = f"missing weight file: {weights_dir / name}"
                raise FileNotFoundError(msg)

        self.encoder = encoder_factory().to(self.device).eval()
        self.encoder.load_state_dict(
            load_file(str(weights_dir / "encoder.safetensors"), device=str(self.device))
        )
        self.decoder = decoder_factory().to(self.device).eval()
        self.decoder.load_state_dict(
            load_file(str(weights_dir / "decoder.safetensors"), device=str(self.device))
        )
        codebook_state = load_file(
            str(weights_dir / "codebook.safetensors"), device=str(self.device)
        )
        if "embedding" not in codebook_state:
            msg = "codebook.safetensors must contain key 'embedding'"
            raise KeyError(msg)
        self.codebook: Tensor = codebook_state["embedding"]  # (V, D)
        if self.codebook.shape[0] != vocab_size:
            msg = (
                f"codebook size {self.codebook.shape[0]} mismatches declared "
                f"vocab_size {vocab_size}"
            )
            raise ValueError(msg)

    @torch.no_grad()
    def encode(self, images: Tensor) -> TokenizationResult:
        if images.dim() != 4:  # noqa: PLR2004 - NCHW
            msg = f"expected (B, 3, H, W), got {tuple(images.shape)}"
            raise ValueError(msg)
        features = self.encoder(images.to(self.device))
        if features.dim() == 4:  # noqa: PLR2004 - (B, D, h, w) -> (B, h*w, D)
            b, d, h, w = features.shape
            features = features.reshape(b, d, h * w).transpose(1, 2)
        # Nearest-neighbor lookup into the codebook.
        dists = torch.cdist(features, self.codebook.unsqueeze(0).expand(features.shape[0], -1, -1))
        tokens = dists.argmin(dim=-1)
        return TokenizationResult(tokens=tokens, latents=features)

    @torch.no_grad()
    def decode(self, tokens: Tensor) -> Tensor:
        if tokens.dim() != 2:  # noqa: PLR2004
            msg = f"expected (B, T), got {tuple(tokens.shape)}"
            raise ValueError(msg)
        quantized = self.codebook[tokens]  # (B, T, D)
        recon: Tensor = self.decoder(quantized)
        return recon
