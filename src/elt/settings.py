"""Environment-driven runtime settings via ``pydantic-settings``.

Operational knobs — log level, JSON output, audit path, device selection,
determinism override — are loaded from environment variables prefixed with
``ELT_``. ``.env`` files are honored but never committed (gitignored).

Nested ``ELTConfig`` fields can be overlaid from the environment using the
``ELT_CFG__<path>`` convention. For example::

    ELT_CFG__TRAIN__BASE_LR=3e-4
    ELT_CFG__TRAIN__PRECISION=bf16

The settings object is intentionally separate from :class:`elt.config.ELTConfig`
— model shape and training schedule live in immutable config files; *runtime*
behavior is what's driven by the environment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from elt.config import ELTConfig

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
DeviceChoice = Literal["auto", "cpu", "cuda"]


class ELTSettings(BaseSettings):
    """Runtime settings read from environment variables (and ``.env``)."""

    model_config = SettingsConfigDict(
        env_prefix="ELT_",
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Observability
    log_level: LogLevel = "INFO"
    log_json: bool = Field(
        default=True, description="Emit structured JSON logs (False for human text)."
    )
    log_stream: Literal["stderr", "stdout"] = "stderr"
    audit_path: Path | None = Field(
        default=None,
        description="If set, the trainer emits an append-only SHA-256 audit log here.",
    )

    # Execution
    device: DeviceChoice = Field(
        default="auto", description="'auto' picks CUDA when available, else CPU."
    )
    deterministic: bool | None = Field(
        default=None,
        description="Override ELTConfig.deterministic when set; None leaves it alone.",
    )

    # Raw nested-config overrides (`ELT_CFG__TRAIN__BASE_LR=3e-4` -> cfg.train.base_lr).
    cfg: dict[str, Any] = Field(default_factory=dict, description="Nested overlay.")

    def resolve_device(self) -> torch.device:
        """Translate ``device`` into a concrete ``torch.device``."""
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def apply_overrides(self, cfg: ELTConfig) -> ELTConfig:
        """Return a copy of ``cfg`` with env-driven fields overlaid."""
        updates: dict[str, Any] = {}
        if self.deterministic is not None:
            updates["deterministic"] = self.deterministic
        # Deep-merge the nested overlay from ELT_CFG__* on top of cfg.
        if self.cfg:
            base = cfg.model_dump()
            _deep_merge(base, self.cfg)
            return ELTConfig.model_validate(base)
        return cfg.model_copy(update=updates) if updates else cfg


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> None:
    for key, value in overlay.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def load_settings(**overrides: Any) -> ELTSettings:
    """Load settings from the environment, with optional programmatic overrides."""
    return ELTSettings(**overrides)
