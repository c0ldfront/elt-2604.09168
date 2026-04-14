"""Minimal CLI entry point — purely reference; enterprise deployments wrap this."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from elt import __version__
from elt.config import ELTConfig
from elt.io.checkpoints import load_checkpoint, save_checkpoint
from elt.io.config_io import load_config, save_config
from elt.log import configure as configure_logging
from elt.models.looped import LoopedTransformer
from elt.sampling.maskgit_sampler import sample_maskgit
from elt.settings import load_settings
from elt.training.trainer import train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="elt", description="ELT reference CLI.")
    parser.add_argument("--version", action="version", version=f"elt {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run a synthetic ILSD training loop.")
    p_train.add_argument("--config", type=Path, required=True)
    p_train.add_argument("--steps", type=int, default=5)
    p_train.add_argument("--batch-size", type=int, default=4)
    p_train.add_argument("--checkpoint", type=Path, default=None)
    p_train.add_argument("--audit", type=Path, default=None)

    p_sample = sub.add_parser("sample", help="Draw samples from a trained model.")
    p_sample.add_argument("--config", type=Path, required=True)
    p_sample.add_argument("--checkpoint", type=Path, required=True)
    p_sample.add_argument("--batch-size", type=int, default=2)
    p_sample.add_argument("--loops", type=int, default=None)
    p_sample.add_argument("--steps", type=int, default=8)

    p_cfg = sub.add_parser("init-config", help="Write a default config JSON.")
    p_cfg.add_argument("--out", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    settings = load_settings()
    configure_logging(
        level=settings.log_level, json_output=settings.log_json, stream=settings.log_stream
    )

    if args.command == "init-config":
        save_config(ELTConfig(), args.out)
        return 0
    if args.command == "train":
        cfg = settings.apply_overrides(load_config(args.config, ELTConfig))
        audit_target = args.audit or settings.audit_path
        history = train(
            cfg,
            steps=args.steps,
            batch_size=args.batch_size,
            audit_path=audit_target,
        )
        if args.checkpoint is not None:
            model = LoopedTransformer(cfg)
            save_checkpoint(model, args.checkpoint)
        print(json.dumps({"final_loss": history[-1].loss, "steps": len(history)}))
        return 0
    if args.command == "sample":
        cfg = settings.apply_overrides(load_config(args.config, ELTConfig))
        model = LoopedTransformer(cfg)
        load_checkpoint(model, args.checkpoint)
        result = sample_maskgit(
            model,
            batch_size=args.batch_size,
            steps=args.steps,
            loops=args.loops,
            generator=torch.Generator().manual_seed(cfg.seed),
        )
        print(json.dumps({"tokens_shape": list(result.tokens.shape), "steps": result.steps}))
        return 0
    parser.error(f"unknown command: {args.command}")  # argparse exits; line below unreachable
    return 2  # type: ignore[unreachable]


if __name__ == "__main__":
    raise SystemExit(main())
