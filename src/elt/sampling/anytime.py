"""Any-time inference — early-exit sampling at arbitrary ``l in [L_min, L_max]``.

This is the operational payoff of ELT: a single trained model serves many
compute budgets. We validate ``l`` against the configured bounds before any
tensor work to prevent DoS via adversarial requests.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from elt.models.looped import LoopedOutput, LoopedTransformer
from elt.security.bounds import check_loops


@dataclass(frozen=True)
class AnytimeResult:
    """Result of an any-time inference call."""

    output: LoopedOutput
    requested_loops: int


def any_time_forward(
    model: LoopedTransformer,
    inputs: Tensor,
    *,
    loops: int,
) -> AnytimeResult:
    """Run the model at exactly ``loops`` iterations of the shared block."""
    cfg = model.cfg.loop
    check_loops(loops, loops_min=cfg.loops_min, loops_max=cfg.loops_max)
    with torch.no_grad():
        output = model(inputs, loops=loops)
    return AnytimeResult(output=output, requested_loops=loops)
