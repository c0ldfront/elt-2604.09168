# API reference — ELT

All public names are re-exported from `elt`; submodule paths are stable.

## Configs (`elt.config`)

| Class | Purpose | Paper anchor |
|---|---|---|
| `TransformerConfig` | One layer `f_{theta_i}` | eq. 3 |
| `LoopConfig` | `N`, `L_min`, `L_max` | eq. 4 |
| `ILSDConfig` | `lambda(k)` curriculum, student sampler | eq. 5 |
| `MaskGITConfig` | Discrete-token head | eq. 6/7 |
| `DiffusionConfig` | Continuous-latent head | eq. 8/9 |
| `ELTConfig` | Top-level config (immutable, `extra="forbid"`) | full model |

All configs are frozen pydantic v2 models. `ELTConfig.model_validate_json` is the only
supported load path.

## Models (`elt.models`)

| Symbol | Shape contract |
|---|---|
| `TransformerLayer(cfg).forward(x)` | `(B, T, D) -> (B, T, D)` |
| `SharedBlock(cfg, N).forward(x)` | `(B, T, D) -> (B, T, D)` |
| `LoopedTransformer(cfg).forward(x, loops=l)` | MaskGIT: `(B, T) int -> (B, T, V)`; Diffusion: `(B, T, D_lat) -> (B, T, D_lat)` |

## Training (`elt.training`)

- `masked_cross_entropy(logits, targets, mask)` — eq. 6.
- `kl_distillation(student_logits, teacher_logits, mask)` — eq. 7. Teacher grad blocked.
- `diffusion_mse(pred, target, weight)` — eq. 8.
- `diffusion_distillation(student, teacher, weight)` — eq. 9.
- `lambda_schedule(step, K, lambda_max, lambda_min)` — linear curriculum.
- `sample_student_loops(loops_min, loops_max, generator)` — `l_ss` draw.
- `ILSDLoss(cfg)(…)` — eq. 5 aggregator.
- `ilsd_step(model, loss_fn, inputs, …)` — one training step.
- `train(cfg, steps, batch_size, lr, audit_path)` — reference driver.

## Sampling (`elt.sampling`)

- `any_time_forward(model, inputs, loops=l)` — early-exit inference at exact `l`.
- `sample_maskgit(model, batch_size, steps, loops, temperature, generator)` — cosine-masked
  iterative decoding.

## IO (`elt.io`)

- `save_checkpoint(model, path)` / `load_checkpoint(model, path, strict=True)` — safetensors.
- `save_config(cfg, path)` / `load_config(path, model)` — JSON only.

## Security (`elt.security`)

- `seed_everything(seed, deterministic=True)`.
- `check_loops` / `check_sequence_shape` / `check_batch`.
- `emit(log_path, event, inputs, outputs, cfg, loops, meta)` — audit record.
