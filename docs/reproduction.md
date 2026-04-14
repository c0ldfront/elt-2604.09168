# Reproduction notes — ELT

## Paper settings (Table 1)

| Config | `N` | `L` | `dim`† | Paper params | Our params | FID-256 | IS-256 |
|---|---|---|---|---|---|---|---|
| ELT (8×3L) | 8 | 3 | 1024 | 101M | 102.9M (+1.9%) | 2.2 | 254.3 |
| ELT-L (12×2L) | 12 | 2 | 1024 | 152M | 153.3M (+0.8%) | 2.1 | 281.8 |
| ELT-XL (7×4L) | 7 | 4 | 1152 | 111M | 113.9M (+2.7%) | **2.0** | 266.1 |

† `dim` is inferred — the paper doesn't publish it per row. Values chosen so our
parameter counts fall within 5% of the reported ones; gated by
`tests/integration/test_paper_anchors.py::test_table1_param_count_within_tolerance`.

## What we can and can't match against the paper

**Tier 1 — structural invariants (gated in CI):** parameter counts of Table 1 within
5%, weight-tying (loops do not add parameters), λ(k) linear curriculum endpoints,
`l_ss` uniform in `[L_min, L_max)`, any-time validity (finite output for every
`l ∈ [L_min, L_max]`), stop-grad on teacher in distillation.

**Tier 2 — convergence proxy (slow test):** ILSD reduces loss by >40% over 80 synthetic
steps (`tests/e2e/test_ilsd_convergence.py`). Not a quality claim, a wiring claim.

**Tier 3 — out of scope for CI:** FID 2.0 / IS 266.1 on ImageNet 256×256, FVD 72.8
on UCF-101, Figure 4 pareto. These require the pretrained MaskGIT/MAGVIT tokenizer,
ImageNet, 500K steps at batch 512, and Inception weights for FID — none shipped here.

## Single-GPU budget on an RTX 4080 (16 GB)

With BF16 + gradient checkpointing + accumulation to effective batch 512 and
``examples/train_paper_scale.py`` as the entry point:

| Config | Paper params | 500K-step estimate | 100K-step smoke |
|---|---|---|---|
| ELT (8N×3L) @ dim=1024 | 101M | ~9–12 days | ~2 days |
| ELT-L (12N×2L) @ dim=1024 | 152M | ~12–15 days | ~2.5 days |
| **ELT-XL (7N×4L) @ dim=1152** | 111M | ~12–15 days | ~2.5 days |

If your goal is *prove ILSD trains end-to-end*, run `python examples/smoke_train.py`
first — 12 seconds on this GPU, 34 seconds on CPU, drives masked-token accuracy to
>90% on a learnable synthetic task.

The paper uses Adam, batch 512, 500K steps, classifier-free guidance (10% dropout),
MaskGIT iterative decoding for images and DDPM with sigmoid-weighted MSE for video.

## This port

`fixtures/configs/paper_elt_7n4l.json` matches the winning `ELT (7×4L)` config. It is
*not* exercised in CI — CI runs only the `tiny_maskgit` fixture (vocab 16, tokens 8, 2
layers, 2 loops) to keep gates under ten seconds on commodity hardware.

## Determinism checklist

1. `seed_everything(cfg.seed, deterministic=True)` before any tensor op.
2. All data synthesis uses a seeded `torch.Generator`.
3. `tests/e2e/test_train_sample.py::test_deterministic_train_loss` gates this.

## How to scale up

The trainer supports everything needed to run paper-scale on a single-node GPU:

- **Mixed precision** — `TrainConfig(precision="bf16")` is the default; Ada+
  GPUs (RTX 4080/4090, H100) don't need a GradScaler. Use `"fp16"` only on
  pre-Ampere silicon.
- **Gradient checkpointing** — `TrainConfig(grad_checkpointing=True)` recomputes
  activations through each shared-block loop iteration; lets paper-scale
  batches fit 16 GB VRAM.
- **Gradient accumulation** — `TrainConfig(micro_batch=16, grad_accum_steps=32)`
  produces an effective batch of 512 on a single GPU; `effective_batch` is
  exposed on the config.
- **Cosine LR + warmup** — `TrainConfig(base_lr=3e-4, min_lr=3e-5,
  warmup_steps=5_000, total_steps=500_000)` — matches the shape used across
  DiT/MaskGIT/ELT.
- **EMA of weights** — `TrainConfig(ema_decay=0.9999)`; swap in for eval with
  `ema.apply_to(model)`.
- **Checkpoint/resume** — `train_loop(..., checkpoint_every=5000,
  checkpoint_path=...)` writes a full snapshot; pass
  `resume_from=<path>` to continue from the last saved step. Model +
  optimizer + EMA + RNG + step are restored.

Still not shipped (out of scope for this repo):

1. **Pretrained tokenizer** — MaskGIT (images) or MAGVIT (video). The trainer
   takes pre-tokenized integer sequences; bring your own tokenizer.
2. **Real dataloader** — see `examples/train_paper_scale.py` for the `batch_fn`
   contract. A WebDataset or FFCV loader for ImageNet slots into a few lines.
3. **FID / IS / FVD eval** — requires Inception and the paper's eval protocol.
4. **Classifier-free guidance** — 10% label drop at train time and guidance
   scale 3.0 at sample time per the paper; wire into your dataloader and
   `sample_maskgit` call.

## Known divergences from the paper

- We do not ship pretrained tokenizers or VQ-GAN encoders.
- We do not reproduce the full FID/IS evaluation pipeline — that depends on Inception
  weights distributed under a separate license.
- Video (`UCF-101`) is not wired up; the diffusion head is validated by unit + integration
  tests against its shape and loss contracts (eq. 8/9).
