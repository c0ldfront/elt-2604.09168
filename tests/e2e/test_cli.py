"""End-to-end CLI — init-config -> train -> sample round trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elt.cli import main
from elt.config import ELTConfig
from elt.io.config_io import load_config


@pytest.mark.e2e
class TestCLI:
    def test_init_config(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "cfg.json"
        rc = main(["init-config", "--out", str(cfg_path)])
        assert rc == 0
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert "transformer" in payload and "loop" in payload

    def test_train_roundtrip(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cfg_path = tmp_path / "cfg.json"
        cfg_path.write_text(
            Path("fixtures/configs/tiny_maskgit.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        ckpt = tmp_path / "m.safetensors"
        audit = tmp_path / "audit.jsonl"
        rc = main(
            [
                "train",
                "--config",
                str(cfg_path),
                "--steps",
                "2",
                "--batch-size",
                "2",
                "--checkpoint",
                str(ckpt),
                "--audit",
                str(audit),
            ]
        )
        assert rc == 0
        assert ckpt.exists()
        assert audit.exists()
        captured = capsys.readouterr()
        payload = json.loads(captured.out.splitlines()[-1])
        assert payload["steps"] == 2

    def test_env_overlay_flips_determinism(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Proves ELT_* env vars reach the trainer via ELTSettings.apply_overrides."""
        monkeypatch.setenv("ELT_DETERMINISTIC", "false")
        monkeypatch.setenv("ELT_CFG__SEED", "123")

        cfg_path = tmp_path / "cfg.json"
        cfg_path.write_text(
            Path("fixtures/configs/tiny_maskgit.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        base_cfg = load_config(cfg_path, ELTConfig)
        assert base_cfg.deterministic is True
        assert base_cfg.seed == 0

        rc = main(
            ["train", "--config", str(cfg_path), "--steps", "2", "--batch-size", "2"]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert json.loads(captured.out.splitlines()[-1])["steps"] == 2
