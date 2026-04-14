# Roadmap — open gaps

What's in the repo vs. what isn't, grouped by the two tracks we drew around
this port. Update this file in the same commit that closes a bullet.

## In-scope and shipped

| Area | Status | Anchor |
|---|---|---|
| Paper math (eq. 3–9) | ✅ | `src/elt/models/`, `src/elt/training/ilsd.py`, `src/elt/training/losses.py` |
| Any-time inference | ✅ | `src/elt/sampling/anytime.py` |
| MaskGIT iterative decoder | ✅ | `src/elt/sampling/maskgit_sampler.py` |
| Pydantic v2 config (frozen, `extra="forbid"`) | ✅ | `src/elt/config.py` |
| AMP (bf16/fp16) + GradScaler | ✅ | `src/elt/training/precision.py` |
| Gradient checkpointing | ✅ | `src/elt/models/looped.py::set_gradient_checkpointing` |
| Gradient accumulation | ✅ | `src/elt/training/trainer.py::train_loop` |
| Cosine + warmup LR | ✅ | `src/elt/training/schedules.py` |
| EMA of weights | ✅ | `src/elt/training/ema.py` |
| Full resume (model + optim + EMA + RNG + step) | ✅ | `src/elt/io/training_state.py` |
| Safetensors IO (no pickle) | ✅ | `src/elt/io/checkpoints.py` |
| JSON config IO (no YAML) | ✅ | `src/elt/io/config_io.py` |
| Append-only SHA-256 audit log | ✅ | `src/elt/security/audit.py` |
| Deterministic RNG setup | ✅ | `src/elt/security/determinism.py` |
| Input bounds checks | ✅ | `src/elt/security/bounds.py` |
| Env-driven runtime settings (`ELT_*`) | ✅ | `src/elt/settings.py` |
| Structured JSON logger | ✅ | `src/elt/log.py` |
| Paper-anchor tests (Table 1 within 5%, curriculum, any-time) | ✅ | `tests/integration/test_paper_anchors.py` |
| ILSD convergence proxy | ✅ | `tests/e2e/test_ilsd_convergence.py` |
| CI pipeline (ruff + mypy --strict + pytest + coverage) | ✅ | `.github/workflows/ci.yml` |
| Pre-commit hooks | ✅ | `.pre-commit-config.yaml` |
| STRIDE threat model | ✅ | `docs/threat-model.md` |

## Training-scale — still open

These are required to press "go" on a paper-scale reproduction. None are
code-correctness issues; every one is infrastructure you plug in beside the
existing `train_loop`.

- [ ] **Distributed training (DDP / FSDP)** — single-node only today.
  Entry point would be a thin wrapper around `train_loop` that initializes a
  process group and wraps the model in `DDP` or `FSDP` before calling it.
- [ ] **Real ImageNet dataloader** — `examples/train_paper_scale.py` declares
  the `batch_fn` contract; a WebDataset or FFCV loader for ImageNet-1k slots
  in without touching the trainer.
- [ ] **Pretrained VQ tokenizer** — paper uses MaskGIT for images, MAGVIT for
  video. Port takes pre-tokenized integer sequences; tokenizer is separate.
- [ ] **Classifier-free guidance (10% label drop at train, scale 3.0 at
  sample)** — sampler supports variable `loops`; the label-drop is a dataloader
  responsibility and guidance requires an unconditional-token head.
- [ ] **FID / IS / FVD evaluation** — needs Inception weights and the paper's
  eval protocol (50k samples, guidance sweep).
- [ ] **Learning-rate finder / sweep tooling** — optional; useful before
  committing to a 12-day run.

## Enterprise-hygiene — still open

Production-hardening that is independent of the ML algorithm. Each item is
standalone; close in any order.

- [ ] **`LICENSE` file at the repo root** — Apache-2.0 is declared in
  `pyproject.toml` but the file itself isn't committed.
- [ ] **`SECURITY.md`** — vulnerability disclosure policy and contact.
- [ ] **`CHANGELOG.md`** — semver-tracked release notes (keep-a-changelog
  format).
- [ ] **`uv.lock` with hash-pinned dependencies** — today's `pyproject.toml`
  has lower-bound pins only, which means fresh installs can drift. A committed
  lockfile with SHA-256 per wheel eliminates that and retires the per-CVE
  security pins listed below.

  Interim security pins currently in `pyproject.toml` (remove when the lockfile
  lands or when upstream constrains it):

  | Dep | Pin | Reason |
  |---|---|---|
  | `setuptools>=78.1.1` | lower bound | `torch` declares `setuptools` with no version bound; 78.1.1 closes PYSEC-2025-49 |
- [ ] **SBOM generation in CI** — CycloneDX or SPDX emitted from the lockfile
  on every build; uploaded as a release artifact.
- [ ] **Secrets scanning** — `gitleaks` or `trufflehog` as a pre-commit hook
  and a CI job.
- [ ] **Dockerfile / OCI image** — reproducible build container for CI and
  distribution; multi-stage with a thin runtime layer.
- [ ] **CODEOWNERS + governance files** — routing for PRs and security
  disclosures.
- [ ] **Signed release artifacts** — sigstore/cosign on wheels and container
  images when we start cutting tagged releases.

## Done this cycle

- ✅ Package renamed `elt_nsa` → `elt` and NSA wording scrubbed.
- ✅ `torch` variant is install-time (`make install-cuda` / `make install-cpu`).
- ✅ Dependency lower bounds bumped to current `numpy 2.4 / pytest 9 /
  pytest-cov 7 / pydantic 2.13 / safetensors 0.7 / torch 2.5 / ruff 0.15 /
  mypy 1.20 / hypothesis 6.150 / pip-audit 2.10`.
- ✅ `pydantic-settings` wired (`ELT_*` env vars + `.env` files).
- ✅ Structured JSON logger wired through trainer and CLI.
