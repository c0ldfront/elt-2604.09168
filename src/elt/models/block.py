"""Single transformer layer ``f_{theta_i}`` and the stacked composite block ``g_Theta``.

Maps to ELT eq. 3: ``g_Theta(x) = f_{theta_N}( ... (f_{theta_1}(x)) )``.

Pre-norm residual layout matches the ViT/DiT convention adopted by MaskGIT and DiT,
which the ELT paper builds on. We keep the block small enough to reason about in
unit tests while remaining numerically faithful.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from elt.config import TransformerConfig


class TransformerLayer(nn.Module):
    """One pre-norm transformer layer with multi-head self-attention and a GELU MLP."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.norm1 = nn.LayerNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
            bias=True,
        )
        self.norm2 = nn.LayerNorm(cfg.dim, eps=cfg.norm_eps)
        hidden = int(cfg.dim * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.dim, hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden, cfg.dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """``x``: ``(B, T, D)`` → ``(B, T, D)`` with residual + pre-norm."""
        h: Tensor = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        y: Tensor = x + self.mlp(self.norm2(x))
        return y


class SharedBlock(nn.Module):
    """``g_Theta`` — the ordered stack of ``N`` unique transformer layers (ELT eq. 3).

    This module holds the only parameters that get reused across loop iterations.
    """

    def __init__(self, cfg: TransformerConfig, num_layers: int) -> None:
        super().__init__()
        if num_layers <= 0:
            msg = "num_layers must be positive"
            raise ValueError(msg)
        self.layers = nn.ModuleList([TransformerLayer(cfg) for _ in range(num_layers)])

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def sinusoidal_positions(num_tokens: int, dim: int, device: torch.device | None = None) -> Tensor:
    """Fixed sinusoidal positions; deterministic and weight-free."""
    if num_tokens <= 0 or dim <= 0:
        msg = "num_tokens and dim must be positive"
        raise ValueError(msg)
    position = torch.arange(num_tokens, dtype=torch.float32, device=device).unsqueeze(1)
    denom = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32, device=device)
        * (-torch.log(torch.tensor(10_000.0, device=device)) / dim)
    )
    pe = torch.zeros(num_tokens, dim, device=device)
    pe[:, 0::2] = torch.sin(position * denom)
    pe[:, 1::2] = torch.cos(position * denom[: pe[:, 1::2].shape[1]])
    return pe
