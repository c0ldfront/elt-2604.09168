"""ILSD integration — eq. 5 contract end to end."""

from __future__ import annotations

import pytest
import torch

from elt.models.looped import LoopedTransformer
from elt.training.ilsd import ILSDLoss, ilsd_step


@pytest.mark.integration
class TestILSDLoss:
    def test_total_combines_three_terms(
        self, tiny_maskgit_cfg, maskgit_batch
    ) -> None:
        model = LoopedTransformer(tiny_maskgit_cfg)
        inputs, targets, mask = maskgit_batch
        loss_fn = ILSDLoss(tiny_maskgit_cfg)
        out = ilsd_step(model, loss_fn, inputs, step=0, targets=targets, mask=mask)
        # At step 0, lambda = lambda_max = 1.0: distill weight = 0.
        expected = out.gt_teacher + 1.0 * out.gt_student + 0.0 * out.distill
        assert torch.allclose(out.total.detach(), expected)

    def test_gradients_flow_to_shared_params(
        self, tiny_maskgit_cfg, maskgit_batch
    ) -> None:
        model = LoopedTransformer(tiny_maskgit_cfg)
        inputs, targets, mask = maskgit_batch
        loss_fn = ILSDLoss(tiny_maskgit_cfg)
        out = ilsd_step(model, loss_fn, inputs, step=0, targets=targets, mask=mask)
        out.total.backward()
        grads = [p.grad for p in model.shared_block.parameters() if p.grad is not None]
        assert grads, "no gradients reached the shared block"
        assert all(torch.isfinite(g).all() for g in grads)

    def test_diffusion_ilsd(self, tiny_diffusion_cfg, diffusion_batch) -> None:
        model = LoopedTransformer(tiny_diffusion_cfg)
        inputs, target, weight = diffusion_batch
        loss_fn = ILSDLoss(tiny_diffusion_cfg)
        out = ilsd_step(
            model, loss_fn, inputs, step=0, targets=target, weight=weight
        )
        assert torch.isfinite(out.total)

    def test_rejects_missing_targets(self, tiny_maskgit_cfg) -> None:
        model = LoopedTransformer(tiny_maskgit_cfg)
        loss_fn = ILSDLoss(tiny_maskgit_cfg)
        inputs = torch.randint(0, 16, (2, 8))
        with pytest.raises(ValueError):
            ilsd_step(model, loss_fn, inputs, step=0)
