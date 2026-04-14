"""Training driver with AMP, grad checkpointing, accumulation, cosine+warmup,
EMA, and full resume.

The driver is *non-distributed*; DDP/FSDP is out of scope. It exposes two
entry points: :func:`train` (synthetic data, used by tests and smoke runs) and
:func:`train_loop` (bring-your-own dataloader, used by real runs). Both share
the same inner step so behavior is identical.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW

from elt.config import ELTConfig, TrainConfig
from elt.io.training_state import TrainingState, load_state, save_state
from elt.log import get_logger
from elt.models.looped import LoopedTransformer
from elt.security import audit, seed_everything
from elt.training.ema import ExponentialMovingAverage
from elt.training.ilsd import ILSDLoss, ILSDOutput, ilsd_step
from elt.training.precision import autocast_ctx, make_grad_scaler
from elt.training.schedules import cosine_with_warmup

_log = get_logger(__name__)


@dataclass(frozen=True)
class TrainStep:
    """Per-optimizer-step telemetry."""

    step: int
    loss: float
    lr: float
    lambda_value: float
    student_loops: int
    teacher_loops: int
    grad_norm: float


Batch = tuple[Tensor, Tensor, Tensor]
BatchFn = Callable[[int], Batch]
ModelHook = Callable[[nn.Module], nn.Module]  # step -> (inputs, targets, mask)


class SyntheticMaskGITBatch:
    """Paper-faithful synthetic batch for tests and smoke runs."""

    def __init__(self, cfg: ELTConfig, batch_size: int, mask_ratio: float = 0.5) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.mask_ratio = mask_ratio
        self.generator = torch.Generator().manual_seed(cfg.seed)

    def draw(self) -> Batch:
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


def _infinite(batches: Iterable[Batch]) -> Iterator[Batch]:
    while True:
        yield from batches


def build_optimizer(model: nn.Module, tc: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with paper-standard betas; decoupled weight decay."""
    return AdamW(
        model.parameters(),
        lr=tc.base_lr,
        betas=(tc.beta1, tc.beta2),
        weight_decay=tc.weight_decay,
    )


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr


def train_loop(
    cfg: ELTConfig,
    batch_fn: BatchFn,
    *,
    device: torch.device | None = None,
    audit_path: Path | None = None,
    checkpoint_every: int | None = None,
    checkpoint_path: Path | None = None,
    resume_from: Path | None = None,
    model_hook: ModelHook | None = None,
) -> list[TrainStep]:
    """Bring-your-own-batch training loop.

    ``batch_fn(step)`` must return ``(inputs, targets, mask)`` on CPU tensors;
    the trainer moves them to ``device``. All schedule/accumulation/AMP logic
    is handled here — the caller just supplies data.

    ``model_hook`` lets callers wrap the instantiated model before training
    begins (e.g. DDP or FSDP). Must return an ``nn.Module`` whose ``forward``
    is compatible with the base ``LoopedTransformer.forward`` contract.
    """
    tc = cfg.train
    if tc.total_steps <= 0:
        msg = "total_steps must be positive"
        raise ValueError(msg)
    seed_everything(cfg.seed, deterministic=cfg.deterministic)

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_model = LoopedTransformer(cfg).to(device)
    raw_model.set_gradient_checkpointing(tc.grad_checkpointing)
    model: nn.Module = model_hook(raw_model) if model_hook is not None else raw_model
    loss_fn = ILSDLoss(cfg).to(device)
    optimizer = build_optimizer(model, tc)
    scaler = make_grad_scaler(tc.precision, device.type)
    ema = ExponentialMovingAverage(model, tc.ema_decay) if tc.ema_decay is not None else None

    start_step = 0
    if resume_from is not None:
        start_step = _resume(resume_from, model=model, optimizer=optimizer, ema=ema)
        _log.info(
            "resumed",
            extra={"resume_from": str(resume_from), "start_step": start_step},
        )

    _log.info(
        "train_start",
        extra={
            "device": str(device),
            "precision": tc.precision,
            "grad_checkpointing": tc.grad_checkpointing,
            "grad_accum_steps": tc.grad_accum_steps,
            "effective_batch": tc.effective_batch,
            "ema_decay": tc.ema_decay,
            "total_steps": tc.total_steps,
            "params": raw_model.parameter_count(),
        },
    )

    history: list[TrainStep] = []
    model.train()
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + start_step)

    for step in range(start_step, tc.total_steps):
        lr = cosine_with_warmup(
            step,
            warmup_steps=tc.warmup_steps,
            total_steps=tc.total_steps,
            base_lr=tc.base_lr,
            min_lr=tc.min_lr,
        )
        _set_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        last_out: ILSDOutput | None = None
        for micro in range(tc.grad_accum_steps):
            inputs, targets, mask = batch_fn(step * tc.grad_accum_steps + micro)
            inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
            with autocast_ctx(tc.precision, device.type):
                out = ilsd_step(
                    model,  # type: ignore[arg-type]
                    loss_fn,
                    inputs,
                    step=step,
                    targets=targets,
                    mask=mask,
                    generator=gen,
                )
                scaled = out.total / tc.grad_accum_steps
            scaler.scale(scaled).backward()
            accum_loss += float(scaled.detach())
            last_out = out

        if tc.grad_clip > 0:
            scaler.unscale_(optimizer)
            grad_norm = float(
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=tc.grad_clip)
            )
        else:
            grad_norm = 0.0

        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)

        assert last_out is not None  # at least one micro-batch ran
        history.append(
            TrainStep(
                step=step,
                loss=accum_loss * tc.grad_accum_steps,
                lr=lr,
                lambda_value=last_out.lambda_value,
                student_loops=last_out.student_loops,
                teacher_loops=last_out.teacher_loops,
                grad_norm=grad_norm,
            )
        )
        if audit_path is not None:
            audit.emit(
                audit_path,
                event="train_step",
                inputs=inputs,
                outputs=last_out.total.detach().unsqueeze(0),
                cfg=cfg,
                loops=last_out.student_loops,
                meta={"step": step, "loss": history[-1].loss, "lr": lr, "grad_norm": grad_norm},
            )
        if (
            checkpoint_every is not None
            and checkpoint_path is not None
            and (step + 1) % checkpoint_every == 0
        ):
            save_state(
                TrainingState(step=step + 1, model=model, optimizer=optimizer, ema=ema),
                checkpoint_path,
            )
            _log.info(
                "checkpoint_saved",
                extra={"step": step + 1, "path": str(checkpoint_path)},
            )
    _log.info(
        "train_end",
        extra={"steps_run": len(history), "final_loss": history[-1].loss if history else None},
    )
    return history


def _resume(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: ExponentialMovingAverage | None,
) -> int:
    return load_state(path, model=model, optimizer=optimizer, ema=ema)


# ----------------------------------------------------------------------
# Back-compat synthetic trainer — same signature as before, now backed by
# the full train_loop so all Track-2 features are exercised in tests.
# ----------------------------------------------------------------------


def train(
    cfg: ELTConfig,
    *,
    steps: int,
    batch_size: int,
    lr: float = 1e-4,
    audit_path: Path | None = None,
) -> list[TrainStep]:
    """Synthetic ILSD run — used by tests, examples, and CLI smoke.

    Internally delegates to :func:`train_loop` with a synthetic batch source.
    """
    if steps <= 0:
        msg = "steps must be positive"
        raise ValueError(msg)
    # Shallow-override the train config with the requested step budget and LR
    # so callers keep the simple signature while we pick up the full machinery.
    overrides: dict[str, object] = {
        "total_steps": max(steps, 2),  # warmup must be strictly < total
        "warmup_steps": max(0, min(steps // 10, steps - 1)),
        "base_lr": lr,
        "min_lr": min(lr, cfg.train.min_lr),
        "micro_batch": batch_size,
        "grad_accum_steps": 1,
    }
    tc = cfg.train.model_copy(update=overrides)
    cfg = cfg.model_copy(update={"train": tc})
    source = SyntheticMaskGITBatch(cfg, batch_size=batch_size)

    def _draw(_step: int) -> Batch:
        return source.draw()

    return train_loop(cfg, _draw, audit_path=audit_path)
