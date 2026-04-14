"""Structured runtime logging.

``configure()`` installs a JSON formatter on the root logger (or a terse human
formatter if ``json_output=False``). All ELT modules obtain loggers via
``get_logger(__name__)``; the audit log in :mod:`elt.security.audit` is a
separate, tamper-evident sink — this module is for developer/runtime logs.

Log records automatically capture any keyword arguments passed via ``extra``::

    log = get_logger(__name__)
    log.info("train_step", extra={"step": 42, "loss": 1.3})

Yields::

    {"ts": "2026-04-15T03:42:50", "level": "INFO", "name": "elt.training.trainer",
     "msg": "train_step", "step": 42, "loss": 1.3}
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Literal, TextIO

_RESERVED: frozenset[str] = frozenset(
    logging.makeLogRecord({}).__dict__.keys()
    | {"message", "asctime"}
)


class JSONFormatter(logging.Formatter):
    """One JSON object per log line. Extra fields from ``extra=`` are included."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "name": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            try:
                json.dumps(value)
                payload[key] = value
            except TypeError:
                payload[key] = repr(value)
        return json.dumps(payload, default=str, ensure_ascii=False)


_TEXT_FMT = "%(asctime)s %(levelname)s %(name)s — %(message)s"
_DATE_FMT = "%Y-%m-%dT%H:%M:%S"

class _State:
    configured: bool = False


def configure(
    *,
    level: str = "INFO",
    json_output: bool = True,
    stream: Literal["stderr", "stdout"] | TextIO = "stderr",
    reset: bool = True,
) -> None:
    """Install one handler on the root logger.

    ``reset=True`` clears existing handlers so callers can reconfigure mid-run.
    Idempotent when ``reset=False`` — repeated calls do nothing after the first.
    """
    if _State.configured and not reset:
        return

    resolved: TextIO
    if stream == "stderr":
        resolved = sys.stderr
    elif stream == "stdout":
        resolved = sys.stdout
    else:
        resolved = stream

    handler = logging.StreamHandler(resolved)
    formatter: logging.Formatter = (
        JSONFormatter() if json_output else logging.Formatter(_TEXT_FMT, datefmt=_DATE_FMT)
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    if reset:
        for existing in list(root.handlers):
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)
    _State.configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger. Auto-configures the root on first call."""
    if not _State.configured:
        configure()
    return logging.getLogger(name)
