"""Data protocols — what a batch looks like at the trainer boundary."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class TokenizedBatch:
    """One minibatch of tokenized inputs ready for ILSD.

    ``inputs``: ``(B, T)`` int64 — masked token sequence.
    ``targets``: ``(B, T)`` int64 — the unmasked ground-truth sequence.
    ``mask``: ``(B, T)`` bool — True where the model must predict.
    ``labels``: ``(B,)`` int64 — class conditioning; ``None`` for unconditional
    runs.
    """

    inputs: Tensor
    targets: Tensor
    mask: Tensor
    labels: Tensor | None = None
