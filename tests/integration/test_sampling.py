"""Sampling integration — MaskGIT decoder and any-time inference."""

from __future__ import annotations

import pytest
import torch

from elt.config import MaskGITConfig
from elt.models.looped import LoopedTransformer
from elt.sampling.anytime import any_time_forward
from elt.sampling.maskgit_sampler import sample_maskgit


@pytest.mark.integration
class TestMaskGITSampler:
    def test_produces_valid_tokens(self, maskgit_model: LoopedTransformer) -> None:
        head = maskgit_model.cfg.head
        assert isinstance(head, MaskGITConfig)
        g = torch.Generator().manual_seed(0)
        result = sample_maskgit(maskgit_model, batch_size=2, steps=4, generator=g)
        assert result.tokens.shape == (2, head.num_tokens)
        assert int(result.tokens.min()) >= 0
        assert int(result.tokens.max()) < head.vocab_size

    def test_rejects_invalid_steps(self, maskgit_model: LoopedTransformer) -> None:
        with pytest.raises(ValueError):
            sample_maskgit(maskgit_model, batch_size=1, steps=0)


@pytest.mark.integration
class TestAnyTimeForward:
    def test_variable_loop_counts(self, maskgit_model: LoopedTransformer) -> None:
        head = maskgit_model.cfg.head
        assert isinstance(head, MaskGITConfig)
        x = torch.randint(0, head.vocab_size, (2, head.num_tokens))
        outs = [any_time_forward(maskgit_model, x, loops=n).output for n in (1, 2, 3)]
        assert {o.loops_executed for o in outs} == {1, 2, 3}

    def test_rejects_above_max(self, maskgit_model: LoopedTransformer) -> None:
        head = maskgit_model.cfg.head
        assert isinstance(head, MaskGITConfig)
        x = torch.randint(0, head.vocab_size, (2, head.num_tokens))
        with pytest.raises(ValueError):
            any_time_forward(maskgit_model, x, loops=99)
