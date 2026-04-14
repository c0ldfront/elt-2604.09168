"""Structured logger — JSON formatting, extra-field propagation, configuration."""

from __future__ import annotations

import io
import json
import logging

import pytest

from elt.log import JSONFormatter, configure, get_logger


class TestJSONFormatter:
    def test_basic_record(self) -> None:
        rec = logging.LogRecord(
            name="elt.test", level=logging.INFO, pathname=__file__, lineno=1,
            msg="hello", args=(), exc_info=None,
        )
        out = JSONFormatter().format(rec)
        payload = json.loads(out)
        assert payload["level"] == "INFO"
        assert payload["name"] == "elt.test"
        assert payload["msg"] == "hello"
        assert "ts" in payload

    def test_extra_fields_preserved(self) -> None:
        rec = logging.LogRecord(
            name="elt.test", level=logging.INFO, pathname=__file__, lineno=1,
            msg="train_step", args=(), exc_info=None,
        )
        rec.step = 42
        rec.loss = 1.3
        payload = json.loads(JSONFormatter().format(rec))
        assert payload["step"] == 42
        assert payload["loss"] == 1.3

    def test_non_json_extra_is_repr(self) -> None:
        rec = logging.LogRecord(
            name="elt.test", level=logging.INFO, pathname=__file__, lineno=1,
            msg="x", args=(), exc_info=None,
        )
        rec.obj = object()
        payload = json.loads(JSONFormatter().format(rec))
        assert "obj" in payload
        assert isinstance(payload["obj"], str)


class TestConfigure:
    def test_install_json_handler(self) -> None:
        buf = io.StringIO()
        configure(level="INFO", json_output=True, stream=buf, reset=True)
        log = get_logger("elt.test")
        log.info("line", extra={"k": 1})
        payload = json.loads(buf.getvalue().strip())
        assert payload["msg"] == "line"
        assert payload["k"] == 1

    def test_install_text_handler(self) -> None:
        buf = io.StringIO()
        configure(level="INFO", json_output=False, stream=buf, reset=True)
        log = get_logger("elt.test")
        log.info("line")
        assert "INFO" in buf.getvalue()
        assert "line" in buf.getvalue()

    def test_level_filtering(self) -> None:
        buf = io.StringIO()
        configure(level="WARNING", json_output=True, stream=buf, reset=True)
        log = get_logger("elt.test")
        log.info("should_not_appear")
        log.warning("should_appear")
        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        assert len(lines) == 1
        assert "should_appear" in lines[0]


@pytest.fixture(autouse=True)
def _restore_logging() -> None:
    """Reset root logger handlers between tests so mutations don't leak."""
    yield
    for h in list(logging.getLogger().handlers):
        logging.getLogger().removeHandler(h)
