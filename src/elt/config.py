"""Pydantic v2 configuration models for ELT.

Every hyperparameter has paper provenance in its ``description``. Bounds reflect the
threat-model contract: no field accepts values that would enable DoS (e.g. runaway
loop counts or unbounded token budgets).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

# --- Hard bounds enforced by configs -----------------------------------------
# ELT §4.3 reports up to 10 loops during training; we allow a small buffer but
# cap at 32 to prevent DoS via adversarial configs (threat-model: Denial of
# Service → bounds on L).
MAX_LOOPS: int = 32
MAX_LAYERS: int = 64
MAX_DIM: int = 4096
MAX_TOKENS: int = 4096
MAX_VOCAB: int = 131_072


class _FrozenBase(BaseModel):
    """Pydantic base with immutable, validated-on-assign semantics."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )


class TransformerConfig(_FrozenBase):
    """Single transformer layer ``f_{theta_i}`` — the unit of the shared block (ELT eq. 3)."""

    dim: int = Field(
        default=384,
        gt=0,
        le=MAX_DIM,
        description="Hidden width per token (ELT §4.1; baseline 384).",
    )
    num_heads: int = Field(
        default=6,
        gt=0,
        le=64,
        description="Multi-head attention heads; ``dim`` must divide by this.",
    )
    mlp_ratio: float = Field(
        default=4.0,
        gt=0,
        le=16,
        description="Expansion ratio for the feed-forward block (standard ViT default).",
    )
    dropout: float = Field(
        default=0.0,
        ge=0,
        le=0.9,
        description="Residual/attention dropout. Paper uses 0.0; increase for ablations only.",
    )
    norm_eps: float = Field(
        default=1e-6,
        gt=0,
        le=1e-2,
        description="LayerNorm epsilon. Locked small for deterministic fp32 parity.",
    )

    @model_validator(mode="after")
    def _heads_divide_dim(self) -> Self:
        if self.dim % self.num_heads != 0:
            msg = f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})"
            raise ValueError(msg)
        return self


class LoopConfig(_FrozenBase):
    """Shared-block loop schedule (ELT eq. 4: ``F_{(N,L)}(x) = g_Theta^L(x)``)."""

    num_layers: int = Field(
        default=8,
        gt=0,
        le=MAX_LAYERS,
        description="``N`` — number of unique transformer layers in the shared block.",
    )
    loops_max: int = Field(
        default=4,
        gt=0,
        le=MAX_LOOPS,
        description="``L_max`` — maximum loops applied at training/teacher time.",
    )
    loops_min: int = Field(
        default=1,
        gt=0,
        description="``L_min`` — smallest student exit loop permitted for any-time inference.",
    )

    @model_validator(mode="after")
    def _min_le_max(self) -> Self:
        if self.loops_min > self.loops_max:
            msg = f"loops_min ({self.loops_min}) must be <= loops_max ({self.loops_max})"
            raise ValueError(msg)
        return self


class ILSDConfig(_FrozenBase):
    """Intra-Loop Self-Distillation curriculum (ELT eq. 5)."""

    lambda_max: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="Initial value of lambda(k); paper uses 1.0 (pure GT).",
    )
    lambda_min: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Terminal value of lambda(k); paper uses 0.0 (pure distillation).",
    )
    curriculum_steps: int = Field(
        default=500_000,
        gt=0,
        le=10_000_000,
        description="``K`` — steps over which lambda(k) = lambda_max -> lambda_min linearly.",
    )
    student_sampler: Literal["uniform", "curriculum"] = Field(
        default="uniform",
        description="How ``l_ss`` is drawn from ``[L_min, L_max)`` each step.",
    )

    @model_validator(mode="after")
    def _lambda_monotonic(self) -> Self:
        if self.lambda_min > self.lambda_max:
            msg = "lambda_min must be <= lambda_max"
            raise ValueError(msg)
        return self


class MaskGITConfig(_FrozenBase):
    """Masked generative head settings (ELT eq. 6/7; MaskGIT-style)."""

    family: Literal["maskgit"] = "maskgit"
    vocab_size: int = Field(default=1024, gt=0, le=MAX_VOCAB)
    num_tokens: int = Field(default=256, gt=0, le=MAX_TOKENS, description="Grid size e.g. 16x16.")
    mask_token_id: int = Field(default=1023, ge=0)
    label_smoothing: float = Field(default=0.0, ge=0, le=0.5)
    num_classes: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Class-conditional label space. ``None`` = unconditional. The model "
            "reserves ``num_classes`` as the null/unconditional class id used by "
            "classifier-free guidance."
        ),
    )

    @model_validator(mode="after")
    def _mask_in_vocab(self) -> Self:
        if self.mask_token_id >= self.vocab_size:
            msg = "mask_token_id must be < vocab_size"
            raise ValueError(msg)
        return self

    @property
    def null_class_id(self) -> int | None:
        """Null-class id used at sample time for the unconditional CFG branch."""
        return self.num_classes


class DiffusionConfig(_FrozenBase):
    """Diffusion head settings (ELT eq. 8/9; DiT-style)."""

    family: Literal["diffusion"] = "diffusion"
    num_tokens: int = Field(default=256, gt=0, le=MAX_TOKENS)
    latent_dim: int = Field(default=4, gt=0, le=64, description="VAE latent channels per token.")
    timesteps: int = Field(default=1000, gt=0, le=4000)
    schedule: Literal["cosine", "shifted_cosine"] = "shifted_cosine"


class TrainConfig(_FrozenBase):
    """Training-runtime configuration.

    All fields are independent of model topology; the same ``ELTConfig`` can be
    trained under many ``TrainConfig``'s (different batch size, precision, etc.).
    """

    # Optimization
    base_lr: float = Field(default=1e-4, gt=0, le=1.0, description="Peak LR after warmup.")
    min_lr: float = Field(default=1e-6, ge=0, description="Floor LR at end of cosine decay.")
    weight_decay: float = Field(default=0.0, ge=0, le=1.0)
    beta1: float = Field(default=0.9, gt=0, lt=1)
    beta2: float = Field(default=0.95, gt=0, lt=1)
    grad_clip: float = Field(default=1.0, ge=0, description="0 disables clipping.")

    # Schedule
    total_steps: int = Field(default=500_000, gt=0, le=10_000_000)
    warmup_steps: int = Field(default=1_000, ge=0)

    # Batch / accumulation
    micro_batch: int = Field(
        default=16, gt=0, le=4096, description="Per-device micro-batch size."
    )
    grad_accum_steps: int = Field(
        default=1, gt=0, le=1024, description="Micro-batches per optimizer step."
    )

    # Mixed precision — 'bf16' preferred on Ada+ GPUs; 'fp16' needs GradScaler.
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"

    # Memory tradeoff
    grad_checkpointing: bool = Field(
        default=False,
        description="Recompute activations in backward to fit larger models.",
    )

    # EMA — disabled when decay is None; typical value 0.9999 for generative models.
    ema_decay: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _min_lr_le_base(self) -> Self:
        if self.min_lr > self.base_lr:
            msg = f"min_lr ({self.min_lr}) must be <= base_lr ({self.base_lr})"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _warmup_lt_total(self) -> Self:
        if self.warmup_steps >= self.total_steps:
            msg = f"warmup_steps ({self.warmup_steps}) must be < total_steps ({self.total_steps})"
            raise ValueError(msg)
        return self

    @property
    def effective_batch(self) -> int:
        """Logical batch size after accumulation: ``micro_batch * grad_accum_steps``."""
        return self.micro_batch * self.grad_accum_steps


class ELTConfig(_FrozenBase):
    """Top-level ELT model + training config."""

    transformer: TransformerConfig = Field(default_factory=TransformerConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)
    ilsd: ILSDConfig = Field(default_factory=ILSDConfig)
    head: MaskGITConfig | DiffusionConfig = Field(default_factory=MaskGITConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    seed: int = Field(default=0, ge=0, le=2**32 - 1, description="Deterministic seed anchor.")
    deterministic: bool = Field(
        default=True,
        description=(
            "If True, forces deterministic CUDA + disables TF32 "
            "(threat-model: side channel)."
        ),
    )

    def effective_depth(self) -> int:
        """``N * L_max`` — reported as effective depth in Table 1."""
        return self.transformer_layers * self.loop.loops_max

    @property
    def transformer_layers(self) -> int:
        return self.loop.num_layers
