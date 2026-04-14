"""Looped transformer ``F_{(N,L)}`` implementing ELT eq. 4.

The key invariant: the same ``SharedBlock`` is applied ``L`` times. No extra
parameters are introduced by adding loops — this is what enables the 4x parameter
reduction claim (Table 1 of the paper).

The module also supports any-time inference: ``forward(..., loops=l)`` exits early
after ``l`` applications of the shared block for ``l in [1, loops_max]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from elt.config import ELTConfig, MaskGITConfig
from elt.models.block import SharedBlock, sinusoidal_positions
from elt.security.bounds import check_loops, check_sequence_shape


@dataclass(frozen=True)
class LoopedOutput:
    """Structured result from a looped forward pass."""

    logits: Tensor
    loops_executed: int


class LoopedTransformer(nn.Module):
    """End-to-end ELT backbone: embed -> (shared block)^L -> head.

    The module accepts either a ``MaskGITConfig`` head (discrete token logits) or a
    ``DiffusionConfig`` head (continuous latent regression). Both branches share the
    same shared-block weights; only the projection head differs.
    """

    def __init__(self, cfg: ELTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.shared_block = SharedBlock(cfg.transformer, num_layers=cfg.loop.num_layers)
        self.norm = nn.LayerNorm(cfg.transformer.dim, eps=cfg.transformer.norm_eps)
        self.head = self._build_head()
        self.embed = self._build_embedding()
        self.class_embed = self._build_class_embedding()
        self.register_buffer(
            "pos_embed",
            sinusoidal_positions(self._num_tokens(), cfg.transformer.dim),
            persistent=False,
        )
        # Activation-recompute toggle; enabled by the trainer, ignored at eval.
        self._grad_checkpointing: bool = False

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Toggle activation recomputation on each shared-block loop iteration."""
        self._grad_checkpointing = bool(enabled)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _num_tokens(self) -> int:
        return self.cfg.head.num_tokens

    def _build_head(self) -> nn.Module:
        head = self.cfg.head
        dim = self.cfg.transformer.dim
        if isinstance(head, MaskGITConfig):
            return nn.Linear(dim, head.vocab_size, bias=True)
        return nn.Linear(dim, head.latent_dim, bias=True)

    def _build_embedding(self) -> nn.Module:
        head = self.cfg.head
        dim = self.cfg.transformer.dim
        if isinstance(head, MaskGITConfig):
            return nn.Embedding(head.vocab_size, dim)
        return nn.Linear(head.latent_dim, dim, bias=True)

    def _build_class_embedding(self) -> nn.Module | None:
        """Allocate a class-embedding table with ``num_classes + 1`` entries.

        The extra slot is the null-class id used at sample time for the
        unconditional branch of classifier-free guidance.
        """
        head = self.cfg.head
        dim = self.cfg.transformer.dim
        if isinstance(head, MaskGITConfig) and head.num_classes is not None:
            return nn.Embedding(head.num_classes + 1, dim)
        return None

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def embed_inputs(self, x: Tensor) -> Tensor:
        """Embed tokens (int64) or latents (float) and add positional encoding."""
        if isinstance(self.cfg.head, MaskGITConfig):
            if x.dtype not in (torch.int32, torch.int64):
                msg = "MaskGIT head requires integer token ids"
                raise TypeError(msg)
            check_sequence_shape(x, expected_rank=2, max_tokens=self._num_tokens())
            h = self.embed(x)
        else:
            check_sequence_shape(x, expected_rank=3, max_tokens=self._num_tokens())
            h = self.embed(x)
        pos: Tensor = self.pos_embed  # type: ignore[assignment]
        out: Tensor = h + pos.unsqueeze(0)
        return out

    def forward(
        self,
        x: Tensor,
        *,
        loops: int | None = None,
        class_labels: Tensor | None = None,
    ) -> LoopedOutput:
        """Apply the shared block ``loops`` times (default: ``loops_max``).

        ELT eq. 4: ``F_{(N,L)}(x) = g_Theta( ... g_Theta(x) )`` with ``L`` applications.

        ``class_labels`` (``(B,)`` int64) must be provided when the config
        declares ``num_classes``. Pass ``null_class_id`` to take the
        unconditional branch (used for CFG).
        """
        loop_cfg = self.cfg.loop
        effective_loops = loops if loops is not None else loop_cfg.loops_max
        check_loops(effective_loops, loops_min=loop_cfg.loops_min, loops_max=loop_cfg.loops_max)

        h = self.embed_inputs(x)
        if self.class_embed is not None:
            if class_labels is None:
                msg = "model is class-conditional but no class_labels were provided"
                raise ValueError(msg)
            if class_labels.dim() != 1 or class_labels.shape[0] != h.shape[0]:
                msg = f"class_labels must be shape (B,); got {tuple(class_labels.shape)}"
                raise ValueError(msg)
            class_bias = self.class_embed(class_labels).unsqueeze(1)  # (B, 1, D)
            h = h + class_bias
        if self._grad_checkpointing and self.training and h.requires_grad:
            for _ in range(effective_loops):
                h = checkpoint(self.shared_block, h, use_reentrant=False)
        else:
            for _ in range(effective_loops):
                h = self.shared_block(h)
        h = self.norm(h)
        logits = self.head(h)
        return LoopedOutput(logits=logits, loops_executed=effective_loops)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def shared_parameter_count(self) -> int:
        return self.shared_block.parameter_count()
