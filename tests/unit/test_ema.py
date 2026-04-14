"""EMA — update formula, apply/restore semantics, state-dict round-trip."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from elt.training.ema import ExponentialMovingAverage


class TestEMA:
    def test_update_formula(self) -> None:
        model = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        ema = ExponentialMovingAverage(model, decay=0.9)

        with torch.no_grad():
            model.weight.fill_(3.0)
        ema.update(model)
        # ema = 0.9 * 1.0 + 0.1 * 3.0 = 1.2 (elementwise)
        assert ema._shadow["weight"].mean().item() == pytest.approx(1.2)

    def test_apply_restores_originals(self) -> None:
        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.fill_(5.0)
        ema = ExponentialMovingAverage(model, decay=0.5)
        with torch.no_grad():
            model.weight.fill_(10.0)
        with ema.apply_to(model):
            assert model.weight.mean().item() == pytest.approx(5.0)
        assert model.weight.mean().item() == pytest.approx(10.0)

    def test_state_dict_roundtrip(self) -> None:
        model = nn.Linear(2, 2, bias=False)
        ema = ExponentialMovingAverage(model, decay=0.999)
        state = ema.state_dict()
        fresh = ExponentialMovingAverage(nn.Linear(2, 2, bias=False), decay=0.5)
        fresh.load_state_dict(state)
        assert fresh.decay == 0.999
        for k, v in ema._shadow.items():
            assert torch.equal(fresh._shadow[k], v)

    def test_rejects_bad_decay(self) -> None:
        with pytest.raises(ValueError):
            ExponentialMovingAverage(nn.Linear(2, 2), decay=1.5)

    def test_load_rejects_missing_decay(self) -> None:
        model = nn.Linear(2, 2)
        ema = ExponentialMovingAverage(model, decay=0.9)
        with pytest.raises(ValueError):
            ema.load_state_dict({"weight": torch.zeros(2, 2)})
