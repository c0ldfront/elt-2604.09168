# ELT

Hardened reproduction of **Elastic Looped Transformers for Visual Generation**
(Goyal, Agrawal, Anil, Jain, Paul, Kusupati — Google DeepMind, 2026;
[arXiv:2604.09168](https://arxiv.org/abs/2604.09168)).

See `docs/` for the full architecture, threat model, API reference, and
reproduction notes. The paper PDF is pinned at `docs/2604.09168.pdf`.

## Quick start

```bash
uv venv .venv
. .venv/bin/activate
uv pip install -e '.[dev]'
pytest -q
```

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
