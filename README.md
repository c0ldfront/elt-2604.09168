# ELT

Hardened reproduction of **Elastic Looped Transformers for Visual Generation**
(Goyal, Agrawal, Anil, Jain, Paul, Kusupati — Google DeepMind, 2026;
[arXiv:2604.09168](https://arxiv.org/abs/2604.09168)).

The shared block `g_Θ` is applied `L` times (eq. 4) so effective depth `N×L`
is decoupled from parameter count. Intra-Loop Self-Distillation (eq. 5) makes
every loop count in `[L_min, L_max]` a usable exit — one trained checkpoint
serves many compute budgets via any-time inference.

## 60-second tour

```bash
make install    # auto: CUDA wheels if NVIDIA driver, else CPU
make smoke      # 12-34s end-to-end training on a learnable synthetic task
make test       # 128 tests, 90.86% coverage
```

Expected smoke tail:

```json
{"step": 399, "loss": 0.2168, "acc_L1": 0.925, "acc_L2": 0.935}
{"wall_seconds": 11.1, "final_acc_L1": 0.925, "final_acc_L2": 0.935}
```

For the step-by-step walkthrough (train a model, sample, any-time inference,
env vars, checkpoint/resume, paper-scale template, troubleshooting) see
**[`docs/USAGE.md`](docs/USAGE.md)**.

Explicit install-variant selection:

```bash
make install-cuda   # cu128 torch wheels (RTX 20-series+)
make install-cpu    # CPU torch wheels (CI / macOS / no GPU)
```

`pyproject.toml` declares `torch>=2.7` as a lower bound only — the CPU/CUDA
split is a wheel-index choice made at install time.

## Layout

```
src/elt/      models, training, sampling, io, security, settings, log
tests/        unit, integration, e2e (128 tests)
fixtures/     deterministic sample configs
examples/     quickstart, smoke_train, anytime_inference, train_paper_scale
docs/         paper PDF, USAGE, architecture, API, threat model, reproduction,
              ROADMAP, system prompt
```

## Docs

- **[`docs/USAGE.md`](docs/USAGE.md)** — install → first run → sample →
  any-time → env vars → checkpoint/resume → paper scale → troubleshooting.
- [`docs/architecture.md`](docs/architecture.md) — module map + data flow.
- [`docs/api.md`](docs/api.md) — public API surface.
- [`docs/reproduction.md`](docs/reproduction.md) — paper anchors, determinism,
  scale-up on a single GPU.
- [`docs/threat-model.md`](docs/threat-model.md) — STRIDE with executable
  controls.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — what's in, what's open.

## Runtime settings (env vars)

Settings are read from the environment (and `.env` / `.env.local`) via
`pydantic-settings`. All prefixed with `ELT_`:

```
ELT_LOG_LEVEL=INFO            # DEBUG | INFO | WARNING | ERROR | CRITICAL
ELT_LOG_JSON=true             # false -> human-readable text
ELT_LOG_STREAM=stderr         # stderr | stdout
ELT_AUDIT_PATH=/var/log/a.log # default audit sink for the trainer
ELT_DEVICE=auto               # auto | cpu | cuda
ELT_DETERMINISTIC=true        # overrides ELTConfig.deterministic when set
ELT_CFG__TRAIN__BASE_LR=3e-4  # double-underscore = nested config override
```

## Gates

`ruff`, `mypy --strict`, `pytest --cov` ≥ 85%, `pip-audit`. All must be green.

## Open gaps

See `docs/ROADMAP.md` for the open training-scale (DDP, dataloader,
tokenizer, FID harness, CFG) and enterprise-hygiene (`LICENSE`,
`SECURITY.md`, `CHANGELOG.md`, lockfile, SBOM, secrets scan, Dockerfile,
CODEOWNERS, signed releases) items.
