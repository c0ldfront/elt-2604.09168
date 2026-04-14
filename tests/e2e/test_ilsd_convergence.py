"""Tier-2 paper anchor: ILSD loss trains on synthetic data.

The paper does not report synthetic-data loss curves, so this is a proxy claim:
if ILSD is correctly implemented, the total loss on a fixed synthetic batch
must decrease under gradient descent. A training loop that does not reduce
loss on its own input distribution cannot match the paper's convergence.
"""

from __future__ import annotations

import pytest
import torch
from torch.optim import AdamW

from elt.config import ELTConfig, ILSDConfig, LoopConfig, MaskGITConfig, TransformerConfig
from elt.models.looped import LoopedTransformer
from elt.security.determinism import seed_everything
from elt.training.ilsd import ILSDLoss, ilsd_step


def _tiny_cfg() -> ELTConfig:
    return ELTConfig(
        transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
        loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
        ilsd=ILSDConfig(curriculum_steps=20),
        head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        seed=11,
    )


@pytest.mark.e2e
@pytest.mark.slow
class TestILSDReducesLoss:
    def test_loss_trend_is_downward(self) -> None:
        cfg = _tiny_cfg()
        seed_everything(cfg.seed, deterministic=True)
        model = LoopedTransformer(cfg)
        loss_fn = ILSDLoss(cfg)
        opt: torch.optim.Optimizer = AdamW(model.parameters(), lr=3e-3)
        gen = torch.Generator().manual_seed(cfg.seed)

        head = cfg.head
        assert isinstance(head, MaskGITConfig)
        # Fix the batch — a correct ILSD implementation must overfit this.
        targets = torch.randint(0, head.vocab_size, (8, head.num_tokens), generator=gen)
        mask = torch.bernoulli(torch.full(targets.shape, 0.5), generator=gen).bool()
        inputs = torch.where(mask, torch.full_like(targets, head.mask_token_id), targets)

        losses: list[float] = []
        for step in range(80):
            out = ilsd_step(
                model, loss_fn, inputs, step=step, targets=targets, mask=mask, generator=gen
            )
            opt.zero_grad(set_to_none=True)
            out.total.backward()
            opt.step()
            losses.append(float(out.total.detach()))

        head_avg = sum(losses[:10]) / 10
        tail_avg = sum(losses[-10:]) / 10
        assert tail_avg < head_avg * 0.6, f"loss did not fall: {head_avg:.3f} -> {tail_avg:.3f}"
