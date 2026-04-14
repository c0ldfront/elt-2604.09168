"""Config IO — JSON only, no YAML, no pickle.

YAML ``unsafe_load`` is a historical CVE magnet. We require JSON so the parser
surface is narrow and every accepted config round-trips through pydantic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def save_config(cfg: BaseModel, path: Path) -> None:
    """Serialize a pydantic config to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")


def load_config(path: Path, model: type[T]) -> T:
    """Load and validate a JSON config against ``model``."""
    if not path.exists():
        msg = f"config not found: {path}"
        raise FileNotFoundError(msg)
    data = json.loads(path.read_text(encoding="utf-8"))
    return model.model_validate(data)
