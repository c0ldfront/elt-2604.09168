"""End-to-end CLI — init-config -> train -> sample round trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elt.cli import main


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
