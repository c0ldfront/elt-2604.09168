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
| `TrainConfig` | Training runtime (LR, batch, AMP, EMA, accumulation, checkpointing) | — |
| `ELTConfig` | Top-level config (immutable, `extra="forbid"`) — nests all of the above | full model |

All configs are frozen pydantic v2 models. `ELTConfig.model_validate_json` is the only
supported load path.

## Models (`elt.models`)

| Symbol | Shape contract |
|---|---|
| `TransformerLayer(cfg).forward(x)` | `(B, T, D) -> (B, T, D)` |
| `SharedBlock(cfg, N).forward(x)` | `(B, T, D) -> (B, T, D)` |
| `LoopedTransformer(cfg).forward(x, loops=l)` | MaskGIT: `(B, T) int -> (B, T, V)`; Diffusion: `(B, T, D_lat) -> (B, T, D_lat)` |

## Training (`elt.training`)

Losses (paper equations):
- `masked_cross_entropy(logits, targets, mask)` — eq. 6.
- `kl_distillation(student_logits, teacher_logits, mask)` — eq. 7. Teacher grad blocked.
- `diffusion_mse(pred, target, weight)` — eq. 8.
- `diffusion_distillation(student, teacher, weight)` — eq. 9.
- `lambda_schedule(step, K, lambda_max, lambda_min)` — ILSD λ(k) curriculum.
- `sample_student_loops(loops_min, loops_max, generator)` — `l_ss` draw.
- `ILSDLoss(cfg)(…)` — eq. 5 aggregator.
- `ilsd_step(model, loss_fn, inputs, …)` — one teacher+student forward.

Runtime:
- `cosine_with_warmup(step, warmup_steps, total_steps, base_lr, min_lr)` — LR.
- `linear_warmup` / `cosine_decay` — composable pieces.
- `ExponentialMovingAverage(model, decay)` — `update()`, `apply_to(model)` context
  manager, `state_dict` / `load_state_dict`.
- `autocast_ctx(precision, device_type)` — AMP context (fp32/bf16/fp16).
- `make_grad_scaler(precision, device_type)` — GradScaler factory (fp16 only).
- `build_optimizer(model, train_cfg)` — AdamW with paper betas.
- `train_loop(cfg, batch_fn, …)` — full driver (AMP + checkpointing + accumulation
  + cosine warmup + EMA + resume + audit).
- `train(cfg, steps, batch_size, lr, audit_path)` — synthetic wrapper used by
  tests and smoke runs; internally calls `train_loop`.

## Sampling (`elt.sampling`)

- `any_time_forward(model, inputs, loops=l)` — early-exit inference at exact `l`.
- `sample_maskgit(model, batch_size, steps, loops, temperature, generator)` — cosine-masked
  iterative decoding.

## IO (`elt.io`)

- `save_checkpoint(model, path)` / `load_checkpoint(model, path, strict=True)` — model-
  only safetensors.
- `save_config(cfg, path)` / `load_config(path, model)` — JSON only.
- `save_state(TrainingState, path)` / `load_state(path, model=…, optimizer=…, ema=…)`
  — full run snapshot: model + optimizer tensors + EMA shadow + RNG + step counter.
  Tensor half goes to ``<path>.safetensors``, metadata half to ``<path>.json``.

## Security (`elt.security`)

- `seed_everything(seed, deterministic=True)`.
- `check_loops` / `check_sequence_shape` / `check_batch`.
- `emit(log_path, event, inputs, outputs, cfg, loops, meta)` — audit record.

## Runtime settings (`elt.settings`)

- `ELTSettings` — pydantic-settings class. Env prefix `ELT_`; honors `.env`
  and `.env.local`. Fields: `log_level`, `log_json`, `log_stream`,
  `audit_path`, `device` (`auto`/`cpu`/`cuda`), `deterministic`, `cfg` (nested
  overlay onto `ELTConfig`).
- `load_settings(**overrides)` — instantiate from env + keyword overrides.
- `ELTSettings.resolve_device()` → `torch.device`.
- `ELTSettings.apply_overrides(cfg)` → returns a new `ELTConfig` with env
  fields overlaid (deterministic, plus any nested `cfg=...` fields).

Nested overlay example: `ELT_CFG__TRAIN__BASE_LR=3e-4` overrides
`cfg.train.base_lr` when `apply_overrides` is called.

## Structured logging (`elt.log`)

- `configure(level, json_output, stream, reset)` — install one handler on the
  root logger. Called automatically on first `get_logger()`.
- `get_logger(name)` → `logging.Logger`. Use `extra={...}` to attach
  structured fields; `JSONFormatter` serializes them into the log line.
- The trainer emits `train_start`, `train_end`, `resumed`,
  `checkpoint_saved` events with structured context.

The logger is separate from `elt.security.audit`: the audit log is
tamper-evident (SHA-256, append-only JSON lines); the runtime logger is for
development and operations visibility.
