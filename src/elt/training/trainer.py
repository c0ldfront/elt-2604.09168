"""Minimal, auditable training loop for ELT.

This is a reference driver — not a full production trainer. It emits audit
records for every step so determinism and configuration can be verified after
the fact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW

from elt.config import ELTConfig
from elt.models.looped import LoopedTransformer
from elt.security import audit, seed_everything
from elt.training.ilsd import ILSDLoss, ILSDOutput, ilsd_step


@dataclass(frozen=True)
class TrainStep:
    """Per-step telemetry."""

    step: int
    loss: float
    lambda_value: float
    student_loops: int
    teacher_loops: int


class SyntheticMaskGITBatch:
    """Paper-faithful synthetic batch for tests and smoke runs."""

    def __init__(self, cfg: ELTConfig, batch_size: int, mask_ratio: float = 0.5) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.mask_ratio = mask_ratio
        self.generator = torch.Generator().manual_seed(cfg.seed)

    def draw(self) -> tuple[Tensor, Tensor, Tensor]:
        head = self.cfg.head
        vocab = getattr(head, "vocab_size", 1024)
        tokens = head.num_tokens
        targets = torch.randint(
            low=0, high=vocab, size=(self.batch_size, tokens), generator=self.generator
        )
        mask_prob = torch.full((self.batch_size, tokens), self.mask_ratio)
        mask = torch.bernoulli(mask_prob, generator=self.generator).bool()
        mask_token_id = getattr(head, "mask_token_id", vocab - 1)
        inputs = torch.where(mask, torch.full_like(targets, mask_token_id), targets)
        return inputs, targets, mask


def train(
    cfg: ELTConfig,
    *,
    steps: int,
    batch_size: int,
    lr: float = 1e-4,
    audit_path: Path | None = None,
) -> list[TrainStep]:
    """Run ``steps`` ILSD updates on synthetic MaskGIT data."""
    if steps <= 0:
        msg = "steps must be positive"
        raise ValueError(msg)
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    model = LoopedTransformer(cfg)
    loss_fn = ILSDLoss(cfg)
    optimizer: torch.optim.Optimizer = AdamW(model.parameters(), lr=lr)
    data = SyntheticMaskGITBatch(cfg, batch_size=batch_size)
    history: list[TrainStep] = []
    model.train()
    for step in range(steps):
        inputs, targets, mask = data.draw()
        out: ILSDOutput = ilsd_step(
            model,
            loss_fn,
            inputs,
            step=step,
            targets=targets,
            mask=mask,
            generator=data.generator,
        )
        optimizer.zero_grad(set_to_none=True)
        out.total.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        history.append(
            TrainStep(
                step=step,
                loss=float(out.total.detach()),
                lambda_value=out.lambda_value,
                student_loops=out.student_loops,
                teacher_loops=out.teacher_loops,
            )
        )
        if audit_path is not None:
            audit.emit(
                audit_path,
                event="train_step",
                inputs=inputs,
                outputs=out.total.detach().unsqueeze(0),
                cfg=cfg,
                loops=out.student_loops,
                meta={"step": step, "loss": float(out.total.detach())},
            )
    return history
