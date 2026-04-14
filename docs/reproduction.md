# Reproduction notes — ELT

## Paper settings (Table 1)

| Config | `N` | `L` | Params | FID-256 | IS-256 |
|---|---|---|---|---|---|
| ELT (8×3L) | 8 | 3 | 101M | 2.2 | 254.3 |
| ELT-L (12×2L) | 12 | 2 | 152M | 2.1 | 281.8 |
| ELT (7×4L) | 7 | 4 | 111M | **2.0** | 266.1 |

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

1. Provision a pretrained tokenizer (MaskGIT for images, MAGVIT for video). ELT
   accepts pre-tokenized integer sequences; the tokenizer is out of scope.
2. Replace `SyntheticMaskGITBatch` with a real dataloader.
3. Use `fixtures/configs/paper_elt_7n4l.json` as a starting config; tune `dim`, `N`,
   `L_max` per Table 1.
4. Keep `deterministic=True` until you have a regression baseline; disable only when the
   throughput loss is justified.

## Known divergences from the paper

- We do not ship pretrained tokenizers or VQ-GAN encoders.
- We do not reproduce the full FID/IS evaluation pipeline — that depends on Inception
  weights distributed under a separate license.
- Video (`UCF-101`) is not wired up; the diffusion head is validated by unit + integration
  tests against its shape and loss contracts (eq. 8/9).
