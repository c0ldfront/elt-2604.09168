"""Quickstart: load a fixture config, train 5 synthetic steps, sample 2 sequences."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from elt.config import ELTConfig
from elt.io.config_io import load_config
from elt.models.looped import LoopedTransformer
from elt.sampling.maskgit_sampler import sample_maskgit
from elt.training.trainer import train


def main() -> None:
    cfg: ELTConfig = load_config(Path("fixtures/configs/tiny_maskgit.json"), ELTConfig)
    history = train(cfg, steps=5, batch_size=4, lr=1e-3)
    print(json.dumps({"final_loss": round(history[-1].loss, 4), "steps": len(history)}))

    model = LoopedTransformer(cfg)
    result = sample_maskgit(
        model, batch_size=2, steps=4, generator=torch.Generator().manual_seed(cfg.seed)
    )
    print(json.dumps({"sample_shape": list(result.tokens.shape)}))


if __name__ == "__main__":
    main()
