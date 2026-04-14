"""Paper-scale training template — all Track-2 features wired.

This is a *template*, not a runnable ImageNet recipe (we don't ship the VQ
tokenizer or the dataloader). It demonstrates how to compose:

* Mixed precision (``bf16``)
* Gradient checkpointing
* Gradient accumulation to hit the paper's effective batch 512
* Cosine-with-warmup LR schedule
* EMA of weights
* Checkpoint every N steps + resume from disk

Plug your own ``(inputs, targets, mask)`` batch source into ``batch_fn`` and run.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from elt.config import (
    ELTConfig,
    ILSDConfig,
    LoopConfig,
    MaskGITConfig,
    TrainConfig,
    TransformerConfig,
)
from elt.training.trainer import SyntheticMaskGITBatch, train_loop


def build_cfg() -> ELTConfig:
    return ELTConfig(
        transformer=TransformerConfig(dim=1152, num_heads=16, mlp_ratio=4.0),
        loop=LoopConfig(num_layers=7, loops_max=4, loops_min=1),
        ilsd=ILSDConfig(lambda_max=1.0, lambda_min=0.0, curriculum_steps=500_000),
        head=MaskGITConfig(vocab_size=1024, num_tokens=256, mask_token_id=1023),
        train=TrainConfig(
            base_lr=3e-4,
            min_lr=3e-5,
            weight_decay=0.01,
            grad_clip=1.0,
            total_steps=500_000,
            warmup_steps=5_000,
            micro_batch=16,
            grad_accum_steps=32,  # 16 x 32 = effective batch 512 (paper)
            precision="bf16",
            grad_checkpointing=True,
            ema_decay=0.9999,
        ),
        seed=0,
    )


def main() -> None:
    cfg = build_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Replace this with a real ImageNet -> MaskGIT-tokenizer loader.
    data = SyntheticMaskGITBatch(cfg, batch_size=cfg.train.micro_batch)

    def batch_fn(_micro_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return data.draw()

    hist = train_loop(
        cfg,
        batch_fn,
        device=device,
        audit_path=Path("artifacts/train.audit.jsonl"),
        checkpoint_every=5_000,
        checkpoint_path=Path("artifacts/ckpt/latest"),
    )
    print(json.dumps({"steps_run": len(hist), "final_loss": round(hist[-1].loss, 4)}))


if __name__ == "__main__":
    main()
