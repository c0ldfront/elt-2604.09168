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
make install-cuda   # force CUDA 12.4 torch wheels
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

## Gates

`ruff`, `mypy --strict`, `pytest --cov` ≥ 85%, `pip-audit`. All must be green.
