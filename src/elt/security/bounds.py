"""Hard bounds enforced at call sites — first-line defense against DoS and OOM.

Every public entry point validates its arguments here before any tensor op runs.
These checks are the a "every function has a threat model" contract.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from elt.config import MAX_LOOPS, MAX_TOKENS

if TYPE_CHECKING:
    from torch import Tensor


def check_loops(loops: int, *, loops_min: int, loops_max: int) -> None:
    """Validate a runtime loop count against config bounds and the global ceiling."""
    if not isinstance(loops, int):
        msg = f"loops must be int, got {type(loops).__name__}"  # type: ignore[unreachable]
        raise TypeError(msg)
    if loops < loops_min or loops > loops_max:
        msg = f"loops={loops} outside [{loops_min}, {loops_max}]"
        raise ValueError(msg)
    if loops > MAX_LOOPS:
        msg = f"loops={loops} exceeds global ceiling {MAX_LOOPS}"
        raise ValueError(msg)


def check_sequence_shape(x: Tensor, *, expected_rank: int, max_tokens: int) -> None:
    """Reject tensors with unexpected rank or runaway token counts."""
    if x.dim() != expected_rank:
        msg = f"expected rank-{expected_rank} tensor, got rank-{x.dim()}"
        raise ValueError(msg)
    if max_tokens > MAX_TOKENS:
        msg = f"max_tokens={max_tokens} exceeds global ceiling {MAX_TOKENS}"
        raise ValueError(msg)
    tokens = x.shape[1]
    if tokens <= 0 or tokens > max_tokens:
        msg = f"sequence length {tokens} outside (0, {max_tokens}]"
        raise ValueError(msg)


def check_batch(x: Tensor, *, max_batch: int = 4096) -> None:
    """Reject oversized batches at API boundaries."""
    batch = x.shape[0] if x.dim() >= 1 else 0
    if batch <= 0 or batch > max_batch:
        msg = f"batch size {batch} outside (0, {max_batch}]"
        raise ValueError(msg)
