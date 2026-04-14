# Architecture — ELT

## Paper anchor

**Paper:** *Elastic Looped Transformers for Visual Generation* — Goyal, Agrawal, Anil,
Jain, Paul, Kusupati (Google DeepMind, April 2026). Canonical PDF:
[`docs/2604.09168.pdf`](2604.09168.pdf).

## One-paragraph summary

An ELT model applies a *single* stack of `N` transformer layers (the **shared block**,
`g_Theta`) *`L` times* in series. The resulting `F_{(N,L)}(x) = g_Theta^L(x)` has
effective depth `N * L` but only `N`-worth of parameters. Intra-Loop Self-Distillation
(**ILSD**) trains the model so that *every* intermediate loop count `l ∈ [L_min, L_max]`
produces a usable output, which unlocks **any-time inference**: a single trained
checkpoint serves many compute budgets.

## Module map

```
src/elt/
├── config.py              pydantic v2 configs (TransformerConfig, LoopConfig,
│                          ILSDConfig, MaskGITConfig, DiffusionConfig, TrainConfig,
│                          ELTConfig)
├── models/
│   ├── block.py           TransformerLayer, SharedBlock (eq. 3)
│   └── looped.py          LoopedTransformer (eq. 4) + gradient-checkpointing toggle
├── training/
│   ├── losses.py          L_GT, L_dist (eq. 6, 7, 8, 9), λ(k) schedule
│   ├── ilsd.py            ILSDLoss + ilsd_step (eq. 5)
│   ├── schedules.py       cosine_with_warmup LR (pure function, resume-safe)
│   ├── ema.py             ExponentialMovingAverage of weights
│   ├── precision.py       AMP autocast context + GradScaler factory
│   └── trainer.py         train_loop: AMP + checkpointing + accumulation +
│                          cosine+warmup + EMA + resume + audit
├── sampling/
│   ├── anytime.py         early-exit forward for l ∈ [L_min, L_max]
│   └── maskgit_sampler.py cosine-masked iterative decode
├── io/
│   ├── checkpoints.py     safetensors only — model-only state dict
│   ├── config_io.py       JSON only — no YAML
│   └── training_state.py  full run snapshot (model + optimizer + EMA + RNG + step)
├── security/              bounds, deterministic seeding, SHA-256 audit log
├── settings.py            pydantic-settings runtime layer (ELT_* env vars, .env files)
├── log.py                 structured JSON logger (root configuration + get_logger)
├── distributed/           DDP + FSDP wrappers + torch.multiprocessing launcher
├── tokenizers/            VQTokenizer protocol + Random + Safetensors-backed adapter
├── data/                  TokenizedBatch + maskgit schedule + WebDataset loader
└── eval/                  FID / IS / FVD (math pure; Inception-V3 extractor adapter)
├── security/
│   ├── bounds.py          loop / token / batch bounds checks
│   ├── determinism.py     deterministic CUDA + RNG seeding
│   └── audit.py           append-only SHA-256 audit log
└── cli.py                 reference CLI: init-config, train, sample
```

## Data flow (training)

```
x (tokens)
  │
  ▼
embed + sinusoidal positions   ──────────┐
  │                                      │ shared parameters
  ▼                                      │
g_Theta  ──  (repeat L_max times)  ──────┘  ► teacher logits (full depth)
  │
  ▼  sample l_ss ~ U[L_min, L_max)
  g_Theta  ── (repeat l_ss times)  ────────► student logits (early exit)
  │
  ▼
ILSDLoss(teacher, student, targets)  = L_GT_teacher
                                     + λ · L_GT_student
                                     + (1-λ) · L_dist(student, sg(teacher))
```

## Data flow (inference / any-time)

```
x  ──►  embed  ──►  g_Theta^l  ──►  head  ──►  logits
                    ^^^^^^^^^
                    caller picks l ∈ [L_min, L_max]
```

## Why "elastic"

The paper uses *elastic* to mean **elastic compute via elastic loop count** — a single
model that serves anywhere from latency-critical (few loops) to high-fidelity
(many loops) deployments. It is **not** elastic token routing (ToMe / DynamicViT);
our port is faithful to the paper and deliberately rejects that conflation.

## Parameter accounting (Table 1 faithful)

`parameter_count()` is a *strict* function of `N` (layers) and `dim`, independent of
`L`. Adding loops never adds parameters — this is enforced by
`test_models.py::test_shared_params_independent_of_loops`.
