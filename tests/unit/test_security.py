"""Security surface — bounds, determinism, audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from elt.config import ELTConfig
from elt.security.audit import emit
from elt.security.bounds import check_batch, check_loops, check_sequence_shape
from elt.security.determinism import seed_everything


class TestCheckLoops:
    def test_accepts_in_range(self) -> None:
        check_loops(2, loops_min=1, loops_max=4)

    def test_rejects_below_min(self) -> None:
        with pytest.raises(ValueError, match="outside"):
            check_loops(0, loops_min=1, loops_max=4)

    def test_rejects_above_max(self) -> None:
        with pytest.raises(ValueError, match="outside"):
            check_loops(5, loops_min=1, loops_max=4)

    def test_rejects_non_int(self) -> None:
        with pytest.raises(TypeError):
            check_loops(2.5, loops_min=1, loops_max=4)  # type: ignore[arg-type]


class TestCheckSequenceShape:
    def test_accepts_valid(self) -> None:
        check_sequence_shape(
            torch.zeros(2, 16, dtype=torch.int64), expected_rank=2, max_tokens=64
        )

    def test_rejects_wrong_rank(self) -> None:
        with pytest.raises(ValueError, match="rank"):
            check_sequence_shape(torch.zeros(2, 16), expected_rank=3, max_tokens=64)

    def test_rejects_zero_tokens(self) -> None:
        with pytest.raises(ValueError):
            check_sequence_shape(
                torch.zeros(2, 0, dtype=torch.int64), expected_rank=2, max_tokens=64
            )


class TestCheckBatch:
    def test_accepts_in_range(self) -> None:
        check_batch(torch.zeros(4, 8))

    def test_rejects_empty(self) -> None:
        with pytest.raises(ValueError):
            check_batch(torch.zeros(0, 8))


class TestSeedEverything:
    def test_reproducible(self) -> None:
        seed_everything(123, deterministic=True)
        a = torch.rand(5)
        seed_everything(123, deterministic=True)
        b = torch.rand(5)
        assert torch.equal(a, b)

    def test_rejects_negative_seed(self) -> None:
        with pytest.raises(ValueError):
            seed_everything(-1)


class TestAudit:
    def test_emits_json_line(self, tmp_path: Path) -> None:
        cfg = ELTConfig()
        log = tmp_path / "audit.log"
        inputs = torch.zeros(1, 4)
        outputs = torch.ones(1, 4)
        record = emit(log, event="test", inputs=inputs, outputs=outputs, cfg=cfg, loops=2)
        assert log.exists()
        line = log.read_text().strip().splitlines()[-1]
        parsed = json.loads(line)
        assert parsed["event"] == "test"
        assert parsed["loops"] == 2
        assert parsed["input_sha256"] == record.input_sha256
        assert parsed["config_sha256"] == record.config_sha256
