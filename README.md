# ELT

Hardened reproduction of **Elastic Looped Transformers for Visual Generation**
(Goyal, Agrawal, Anil, Jain, Paul, Kusupati — Google DeepMind, 2026;
[arXiv:2604.09168](https://arxiv.org/abs/2604.09168)).

See `docs/` for the full architecture, threat model, API reference, and
reproduction notes. The paper PDF is pinned at `docs/2604.09168.pdf`.

## Quick start

```bash
make install    # auto-detects NVIDIA driver -> CUDA wheels, else CPU
make test       # pytest suite
make smoke      # 30s-2min end-to-end train smoke (GPU/CPU auto)
```

Explicit variant selection if you need it:

```bash
make install-cuda   # force CUDA 12.8 torch wheels (cu128)
make install-cpu    # force CPU torch wheels (CI default)
```

`pyproject.toml` pins `torch>=2.5` only; the CPU/CUDA split is a wheel-index
choice made at install time. This avoids locking the package to one variant.

## Layout

```
src/elt/      models, training, sampling, io, security
tests/            unit, integration, e2e
fixtures/         deterministic sample payloads
examples/         runnable reference scripts
docs/             paper PDF + enterprise documentation
```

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
