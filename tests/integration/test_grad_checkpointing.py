"""Gradient checkpointing — outputs unchanged; memory tradeoff is compute, not math."""

from __future__ import annotations

import torch

from elt.models.looped import LoopedTransformer


def _cfg_from_fixture(tiny_maskgit_cfg):  # type: ignore[no-untyped-def]
    return tiny_maskgit_cfg


class TestGradientCheckpointing:
    def test_forward_output_invariant(self, tiny_maskgit_cfg) -> None:
        """With the same weights and inputs, checkpointing must not change logits."""
        model = LoopedTransformer(tiny_maskgit_cfg)
        model.train()
        x = torch.randint(0, 16, (2, 8))

        out_off = model(x)
        model.set_gradient_checkpointing(True)
        # checkpoint() needs a graph; supply dummy requires_grad input path.
        out_on = model(x)
        assert torch.allclose(out_off.logits, out_on.logits, atol=1e-5)

    def test_gradients_flow_through_checkpointed_path(self, tiny_maskgit_cfg) -> None:
        model = LoopedTransformer(tiny_maskgit_cfg)
        model.train()
        model.set_gradient_checkpointing(True)
        x = torch.randint(0, 16, (2, 8))
        out = model(x)
        loss = out.logits.sum()
        loss.backward()
        grads = [p.grad for p in model.shared_block.parameters() if p.grad is not None]
        assert grads, "no gradients reached shared block with checkpointing on"
        assert all(torch.isfinite(g).all() for g in grads)

    def test_eval_mode_bypasses_checkpointing(self, tiny_maskgit_cfg) -> None:
        model = LoopedTransformer(tiny_maskgit_cfg)
        model.set_gradient_checkpointing(True)
        model.eval()
        x = torch.randint(0, 16, (2, 8))
        with torch.no_grad():
            out = model(x)  # must not error; checkpointing skipped at eval
        assert torch.isfinite(out.logits).all()
