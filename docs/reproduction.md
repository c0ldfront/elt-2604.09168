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
