"""VQ tokenizer surface.

The ELT port consumes pre-tokenized integer sequences — a ``VQTokenizer``
turns an image/latent into such a sequence (and back). We ship protocols
plus two reference adapters: a random one for CI and a safetensors-backed
one that loads any VQ-VAE whose weights have been exported to safetensors.

The paper uses Google's pretrained MaskGIT tokenizer (images) and MAGVIT
(video); those weights are not shipped here. Point the safetensors adapter
at your own exported weights or build your own encoder/decoder.
"""

from __future__ import annotations

from elt.tokenizers.protocols import TokenizationResult, VQTokenizer
from elt.tokenizers.random import RandomVQTokenizer
from elt.tokenizers.safetensors_vq import SafetensorsVQTokenizer

__all__ = [
    "RandomVQTokenizer",
    "SafetensorsVQTokenizer",
    "TokenizationResult",
    "VQTokenizer",
]
