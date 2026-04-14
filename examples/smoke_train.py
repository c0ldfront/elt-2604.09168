"""Smoke training run — proves ILSD actually learns, in ~60–180s on CPU.

Task: predict ``token[i] = (i + class_id) mod V`` at masked positions. Perfectly
learnable; a correct ELT implementation drives masked-token accuracy to ~100%
within a few hundred steps. Demonstrates:

* ILSD loss decreases monotonically.
* Masked-token accuracy climbs.
* Any-time inference: accuracy improves as loops grow from L_min to L_max.
* Deterministic re-runs (same seed -> same curve).

No external data required. CPU-friendly; ~20x faster on GPU.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass

import torch
from torch.optim import AdamW

from elt.config import ELTConfig, ILSDConfig, LoopConfig, MaskGITConfig, TransformerConfig
from elt.models.looped import LoopedTransformer
from elt.security.determinism import seed_everything
from elt.training.ilsd import ILSDLoss, ilsd_step


@dataclass(frozen=True)
class SmokeHyper:
    steps: int = 400
    batch: int = 32
    lr: float = 3e-3
    log_every: int = 50
    mask_ratio: float = 0.5


def build_cfg() -> ELTConfig:
    return ELTConfig(
        transformer=TransformerConfig(dim=128, num_heads=4, mlp_ratio=2.0, dropout=0.0),
        loop=LoopConfig(num_layers=4, loops_max=2, loops_min=1),
        ilsd=ILSDConfig(lambda_max=1.0, lambda_min=0.0, curriculum_steps=300),
        head=MaskGITConfig(vocab_size=32, num_tokens=32, mask_token_id=31),
        seed=13,
    )


def make_batch(
    cfg: ELTConfig, batch: int, mask_ratio: float, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    head = cfg.head
    assert isinstance(head, MaskGITConfig)
    V, T = head.vocab_size, head.num_tokens
    cls = torch.randint(0, V - 1, (batch, 1), generator=gen)
    positions = torch.arange(T).unsqueeze(0)
    targets = ((positions + cls) % (V - 1)).long()  # reserve last id for mask
    mask = torch.bernoulli(torch.full(targets.shape, mask_ratio), generator=gen).bool()
    inputs = torch.where(mask, torch.full_like(targets, head.mask_token_id), targets)
    return inputs, targets, mask


@torch.no_grad()
def masked_accuracy(
    model: LoopedTransformer, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], loops: int
) -> float:
    inputs, targets, mask = batch
    out = model(inputs, loops=loops)
    pred = out.logits.argmax(dim=-1)
    hits = ((pred == targets) & mask).float().sum()
    total = mask.float().sum().clamp_min(1.0)
    return float(hits / total)


def main() -> int:
    hp = SmokeHyper()
    cfg = build_cfg()
    seed_everything(cfg.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LoopedTransformer(cfg).to(device)
    loss_fn = ILSDLoss(cfg).to(device)
    opt = AdamW(model.parameters(), lr=hp.lr)
    gen = torch.Generator().manual_seed(cfg.seed)

    print(
        json.dumps(
            {
                "device": str(device),
                "params_total": model.parameter_count(),
                "params_shared": model.shared_parameter_count(),
                "effective_depth": cfg.effective_depth(),
                "hparams": {
                    "steps": hp.steps,
                    "batch": hp.batch,
                    "lr": hp.lr,
                    "dim": cfg.transformer.dim,
                    "N": cfg.loop.num_layers,
                    "L_max": cfg.loop.loops_max,
                },
            }
        ),
        flush=True,
    )

    eval_batch = make_batch(cfg, hp.batch, hp.mask_ratio, gen)
    eval_batch = tuple(t.to(device) for t in eval_batch)

    t0 = time.perf_counter()
    for step in range(hp.steps):
        inputs, targets, mask = make_batch(cfg, hp.batch, hp.mask_ratio, gen)
        inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
        out = ilsd_step(
            model, loss_fn, inputs, step=step, targets=targets, mask=mask, generator=gen
        )
        opt.zero_grad(set_to_none=True)
        out.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        if step % hp.log_every == 0 or step == hp.steps - 1:
            acc1 = masked_accuracy(model, eval_batch, loops=1)
            acc2 = masked_accuracy(model, eval_batch, loops=2)
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(float(out.total.detach()), 4),
                        "lambda": round(out.lambda_value, 3),
                        "student_loops": out.student_loops,
                        "acc_L1": round(acc1, 3),
                        "acc_L2": round(acc2, 3),
                    }
                ),
                flush=True,
            )

    wall = time.perf_counter() - t0
    acc1 = masked_accuracy(model, eval_batch, loops=1)
    acc2 = masked_accuracy(model, eval_batch, loops=2)
    summary = {
        "wall_seconds": round(wall, 2),
        "steps_per_second": round(hp.steps / wall, 2),
        "final_acc_L1": round(acc1, 3),
        "final_acc_L2": round(acc2, 3),
        "any_time_gain": round(acc2 - acc1, 3),
    }
    print(json.dumps(summary), flush=True)
    # Exit nonzero if the smoke ran but the model did not learn — makes this
    # usable as a CI sanity check.
    return 0 if acc2 >= 0.80 else 1


if __name__ == "__main__":
    sys.exit(main())
