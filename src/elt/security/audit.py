"""Append-only, structured audit log — mitigates the repudiation threat.

Every inference and training call emits a JSON record with input hash, config
hash, loop count, and output hash. Records are append-only (``"a"`` mode) and
hashed with SHA-256; no PII beyond what the caller supplies.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from torch import Tensor


@dataclass(frozen=True)
class AuditRecord:
    """One row of the audit log."""

    timestamp: float
    event: str
    input_sha256: str
    config_sha256: str
    output_sha256: str
    loops: int
    meta: dict[str, Any]


def _sha256_tensor(x: Tensor) -> str:
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _sha256_config(cfg: Any) -> str:
    payload = cfg.model_dump_json() if hasattr(cfg, "model_dump_json") else json.dumps(cfg)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def emit(
    log_path: Path,
    *,
    event: str,
    inputs: Tensor,
    outputs: Tensor,
    cfg: Any,
    loops: int,
    meta: dict[str, Any] | None = None,
) -> AuditRecord:
    """Hash inputs/outputs/config and append a JSON line to ``log_path``."""
    record = AuditRecord(
        timestamp=time.time(),
        event=event,
        input_sha256=_sha256_tensor(inputs),
        config_sha256=_sha256_config(cfg),
        output_sha256=_sha256_tensor(outputs.detach()) if isinstance(outputs, Tensor) else "",
        loops=loops,
        meta=meta or {},
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record)) + "\n")
    return record
