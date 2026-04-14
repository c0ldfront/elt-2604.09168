"""Checkpoint + config IO integration — safe serialization round trips."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from elt.config import ELTConfig
from elt.io.checkpoints import load_checkpoint, save_checkpoint
from elt.io.config_io import load_config, save_config
from elt.models.looped import LoopedTransformer


@pytest.mark.integration
class TestCheckpointIO:
    def test_round_trip(self, tiny_maskgit_cfg: ELTConfig, tmp_path: Path) -> None:
        m = LoopedTransformer(tiny_maskgit_cfg)
        path = tmp_path / "model.safetensors"
        save_checkpoint(m, path)
        m2 = LoopedTransformer(tiny_maskgit_cfg)
        load_checkpoint(m2, path)
        for (n1, p1), (n2, p2) in zip(
            m.state_dict().items(), m2.state_dict().items(), strict=True
        ):
            assert n1 == n2
            assert torch.equal(p1, p2)

    def test_missing_file(self, tiny_maskgit_cfg: ELTConfig, tmp_path: Path) -> None:
        m = LoopedTransformer(tiny_maskgit_cfg)
        with pytest.raises(FileNotFoundError):
            load_checkpoint(m, tmp_path / "nope.safetensors")


@pytest.mark.integration
class TestConfigIO:
    def test_round_trip(self, tiny_maskgit_cfg: ELTConfig, tmp_path: Path) -> None:
        path = tmp_path / "cfg.json"
        save_config(tiny_maskgit_cfg, path)
        loaded = load_config(path, ELTConfig)
        assert loaded == tiny_maskgit_cfg

    def test_rejects_bad_json(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("{this is not json", encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path, ELTConfig)
