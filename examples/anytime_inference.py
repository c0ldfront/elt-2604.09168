"""Any-time inference: same model, five different compute budgets."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import torch

from elt.config import ELTConfig, MaskGITConfig
from elt.io.config_io import load_config
from elt.models.looped import LoopedTransformer
from elt.sampling.anytime import any_time_forward


def main() -> None:
    cfg: ELTConfig = load_config(Path("fixtures/configs/tiny_maskgit.json"), ELTConfig)
    model = LoopedTransformer(cfg)
    head = cfg.head
    assert isinstance(head, MaskGITConfig)
    x = torch.randint(0, head.vocab_size, (2, head.num_tokens))
    rows = []
    for loops in range(cfg.loop.loops_min, cfg.loop.loops_max + 1):
        t0 = perf_counter()
        any_time_forward(model, x, loops=loops)
        rows.append({"loops": loops, "ms": round((perf_counter() - t0) * 1000, 3)})
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
