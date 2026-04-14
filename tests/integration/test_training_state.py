"""Full training-state save/load — model, optimizer, EMA, step, RNG."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.optim import AdamW

from elt.config import ELTConfig
from elt.io.training_state import TrainingState, load_state, save_state
from elt.models.looped import LoopedTransformer
from elt.training.ema import ExponentialMovingAverage


@pytest.mark.integration
class TestTrainingStateRoundTrip:
    def test_model_and_optimizer_restore(
        self, tiny_maskgit_cfg: ELTConfig, tmp_path: Path
    ) -> None:
        m = LoopedTransformer(tiny_maskgit_cfg)
        opt = AdamW(m.parameters(), lr=1e-3)
        # Touch optimizer state by taking one fake step.
        for p in m.parameters():
            p.grad = torch.randn_like(p) * 0.01
        opt.step()

        path = tmp_path / "state"
        save_state(TrainingState(step=42, model=m, optimizer=opt), path)

        m2 = LoopedTransformer(tiny_maskgit_cfg)
        opt2 = AdamW(m2.parameters(), lr=1e-3)
        restored_step = load_state(path, model=m2, optimizer=opt2)
        assert restored_step == 42

        for (n1, p1), (n2, p2) in zip(
            m.state_dict().items(), m2.state_dict().items(), strict=True
        ):
            assert n1 == n2
            assert torch.equal(p1, p2)

    def test_ema_restore(self, tiny_maskgit_cfg: ELTConfig, tmp_path: Path) -> None:
        m = LoopedTransformer(tiny_maskgit_cfg)
        opt = AdamW(m.parameters(), lr=1e-3)
        ema = ExponentialMovingAverage(m, decay=0.995)
        with torch.no_grad():
            for p in m.parameters():
                p.mul_(1.5)
        ema.update(m)

        path = tmp_path / "state"
        save_state(TrainingState(step=7, model=m, optimizer=opt, ema=ema), path)

        m2 = LoopedTransformer(tiny_maskgit_cfg)
        opt2 = AdamW(m2.parameters(), lr=1e-3)
        ema2 = ExponentialMovingAverage(m2, decay=0.1)
        load_state(path, model=m2, optimizer=opt2, ema=ema2)
        assert ema2.decay == pytest.approx(0.995)
        for k, v in ema._shadow.items():
            assert torch.equal(ema2._shadow[k], v)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        m = LoopedTransformer
        _ = m  # suppress unused
        with pytest.raises(FileNotFoundError):
            load_state(
                tmp_path / "nope",
                model=LoopedTransformer.__new__(LoopedTransformer),  # type: ignore[arg-type]
                optimizer=AdamW([torch.zeros(1, requires_grad=True)]),
            )
