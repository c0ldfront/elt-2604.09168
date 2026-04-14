"""Env-var-driven settings — overlay semantics, device resolution, defaults."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from elt.config import ELTConfig
from elt.settings import ELTSettings, load_settings


class TestDefaults:
    def test_instantiates_with_no_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for k in list(dict.fromkeys(["ELT_LOG_LEVEL", "ELT_DEVICE", "ELT_DETERMINISTIC"])):
            monkeypatch.delenv(k, raising=False)
        s = load_settings(_env_file=None)
        assert s.log_level == "INFO"
        assert s.log_json is True
        assert s.device == "auto"
        assert s.deterministic is None
        assert s.audit_path is None


class TestEnvOverrides:
    def test_log_level_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ELT_LOG_LEVEL", "DEBUG")
        s = load_settings(_env_file=None)
        assert s.log_level == "DEBUG"

    def test_boolean_parsing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ELT_LOG_JSON", "false")
        s = load_settings(_env_file=None)
        assert s.log_json is False

    def test_audit_path(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("ELT_AUDIT_PATH", str(tmp_path / "a.log"))
        s = load_settings(_env_file=None)
        assert s.audit_path == tmp_path / "a.log"

    def test_invalid_log_level_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ELT_LOG_LEVEL", "VERBOSE")
        with pytest.raises(ValueError):
            load_settings(_env_file=None)


class TestDeviceResolution:
    def test_auto_picks_cuda_if_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ELT_DEVICE", "auto")
        s = load_settings(_env_file=None)
        device = s.resolve_device()
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        assert device.type == expected

    def test_explicit_cpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ELT_DEVICE", "cpu")
        s = load_settings(_env_file=None)
        assert s.resolve_device().type == "cpu"


class TestApplyOverrides:
    def test_determinism_overlay(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ELT_DETERMINISTIC", "false")
        s = load_settings(_env_file=None)
        base = ELTConfig()
        assert base.deterministic is True
        overlaid = s.apply_overrides(base)
        assert overlaid.deterministic is False

    def test_no_overlay_when_env_empty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for k in ("ELT_DETERMINISTIC", "ELT_CFG"):
            monkeypatch.delenv(k, raising=False)
        s = load_settings(_env_file=None)
        base = ELTConfig()
        out = s.apply_overrides(base)
        assert out == base

    def test_nested_cfg_overlay(self) -> None:
        """Programmatic overlay mirrors what ELT_CFG__TRAIN__BASE_LR=3e-4 does."""
        s = ELTSettings(cfg={"train": {"base_lr": 3e-4, "precision": "fp32"}})
        base = ELTConfig()
        out = s.apply_overrides(base)
        assert out.train.base_lr == pytest.approx(3e-4)
        assert out.train.precision == "fp32"
        # Untouched fields preserve defaults.
        assert out.train.total_steps == base.train.total_steps
