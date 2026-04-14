"""VQ tokenizer protocols + random adapter."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor, nn

from elt.tokenizers.protocols import VQTokenizer
from elt.tokenizers.random import RandomVQTokenizer
from elt.tokenizers.safetensors_vq import SafetensorsVQTokenizer


class TestRandomVQTokenizer:
    def test_conforms_to_protocol(self) -> None:
        tok = RandomVQTokenizer(vocab_size=1024, num_tokens=64)
        assert isinstance(tok, VQTokenizer)

    def test_encode_shape(self) -> None:
        tok = RandomVQTokenizer(vocab_size=1024, num_tokens=64)
        images = torch.randn(2, 3, 32, 32)
        result = tok.encode(images)
        assert result.tokens.shape == (2, 64)
        assert int(result.tokens.min()) >= 0
        assert int(result.tokens.max()) < 1024

    def test_encode_is_deterministic(self) -> None:
        tok = RandomVQTokenizer(vocab_size=256, num_tokens=16, seed=42)
        images = torch.randn(2, 3, 32, 32)
        a = tok.encode(images).tokens
        b = tok.encode(images).tokens
        assert torch.equal(a, b)

    def test_decode_shape(self) -> None:
        tok = RandomVQTokenizer(vocab_size=256, num_tokens=16)
        tokens = torch.randint(0, 256, (2, 16))
        recon = tok.decode(tokens)
        assert recon.dim() == 4
        assert recon.shape[0] == 2
        assert recon.shape[1] == 3

    def test_rejects_bad_rank(self) -> None:
        tok = RandomVQTokenizer(vocab_size=256, num_tokens=16)
        with pytest.raises(ValueError):
            tok.encode(torch.randn(3, 32, 32))


class _DummyEncoder(nn.Module):
    def __init__(self, in_ch: int = 3, latent: int = 8) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, latent, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class _DummyDecoder(nn.Module):
    def __init__(self, latent: int = 8, out_ch: int = 3) -> None:
        super().__init__()
        self.proj = nn.Linear(latent, out_ch)

    def forward(self, x: Tensor) -> Tensor:
        # (B, T, D) -> (B, 3, H, W) for a dummy reconstruction.
        batch, tokens, _ = x.shape
        side = max(1, int(tokens**0.5))
        return self.proj(x).transpose(1, 2).reshape(batch, 3, side, side)


class TestSafetensorsVQTokenizer:
    def test_round_trip(self, tmp_path: Path) -> None:
        enc = _DummyEncoder()
        dec = _DummyDecoder()
        save_file(enc.state_dict(), str(tmp_path / "encoder.safetensors"))
        save_file(dec.state_dict(), str(tmp_path / "decoder.safetensors"))
        save_file(
            {"embedding": torch.randn(16, 8)}, str(tmp_path / "codebook.safetensors")
        )

        tok = SafetensorsVQTokenizer(
            vocab_size=16,
            num_tokens=4,
            weights_dir=tmp_path,
            encoder_factory=_DummyEncoder,
            decoder_factory=_DummyDecoder,
        )
        images = torch.randn(2, 3, 2, 2)  # encoder produces (2, 8, 2, 2) -> 4 tokens
        result = tok.encode(images)
        assert result.tokens.shape == (2, 4)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            SafetensorsVQTokenizer(
                vocab_size=16,
                num_tokens=4,
                weights_dir=tmp_path,
                encoder_factory=_DummyEncoder,
                decoder_factory=_DummyDecoder,
            )

    def test_rejects_codebook_mismatch(self, tmp_path: Path) -> None:
        enc = _DummyEncoder()
        dec = _DummyDecoder()
        save_file(enc.state_dict(), str(tmp_path / "encoder.safetensors"))
        save_file(dec.state_dict(), str(tmp_path / "decoder.safetensors"))
        save_file(
            {"embedding": torch.randn(32, 8)}, str(tmp_path / "codebook.safetensors")
        )
        with pytest.raises(ValueError, match="mismatches"):
            SafetensorsVQTokenizer(
                vocab_size=16,  # codebook has 32
                num_tokens=4,
                weights_dir=tmp_path,
                encoder_factory=_DummyEncoder,
                decoder_factory=_DummyDecoder,
            )
