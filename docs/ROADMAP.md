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

## Training-scale — shipped (2026-04-15)

All six training-scale items previously listed here are now in-repo:

- [x] **Distributed training (DDP / FSDP)** — `elt.distributed.{ddp,fsdp,launch}`
  wrapping `train_loop` via a `model_hook`. Single-process degenerate path
  exercised in CI. Multi-rank: run under `torchrun --nproc_per_node=N`.
- [x] **Real ImageNet dataloader** — `elt.data.webdataset_loader` streams
  WebDataset tar shards, runs a `VQTokenizer`, applies MaskGIT masking, and
  yields `TokenizedBatch` instances compatible with the trainer's
  `batch_fn`. Shard-aware for DDP/FSDP.
- [x] **Pretrained VQ tokenizer** — `elt.tokenizers.VQTokenizer` Protocol
  with two adapters: `RandomVQTokenizer` for CI and `SafetensorsVQTokenizer`
  that loads `encoder.safetensors` + `decoder.safetensors` +
  `codebook.safetensors`. Ship your own weights; the port does not
  distribute MaskGIT/MAGVIT checkpoints.
- [x] **Classifier-free guidance** — `MaskGITConfig.num_classes` declares a
  class-conditional model with a reserved null-class id. Training:
  `elt.training.cfg_drop.apply_cfg_dropout` (paper 10%). Sampling:
  `elt.sampling.cfg.{combine_logits, cfg_forward}` (paper scale 3.0).
- [x] **FID / IS / FVD evaluation** — `elt.eval.{fid, is_score, fvd,
  inception}`. Math is validated against Gaussian analytics in CI. Feature
  extraction uses `FeatureExtractor` Protocol; `InceptionV3FeatureExtractor`
  loads torchvision weights (or local safetensors for air-gapped). I3D for
  FVD is pluggable — supply your own Kinetics-pretrained extractor.
- [x] **Learning-rate finder** — `elt.training.lr_find` runs an exponential
  LR sweep with smoothed loss, reports divergence and steepest-descent
  suggestion. Returns `LRFinderResult`.

Still deferred intentionally (data and weights, not code):

- Pretrained MaskGIT / MAGVIT / I3D / Inception-FID reference weights
  (licenses + ~GB downloads; users supply their own).
- Actual paper-scale training runs, FID numbers, and checkpoints (require
  real data + compute; see `docs/reproduction.md` for the budget).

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

## Coverage

- 207 tests, **89.11% line+branch coverage** (gate `--cov-fail-under=88`).
- Remaining ~11% breaks down as:
  * **Multi-rank distributed paths** (~38 lines) — `ddp_train`, `fsdp_train`,
    `launch`'s `mp.spawn` branch. These only execute under actual `torchrun`
    or multi-process spawn and are exercised in integration tests on CI
    runners with multiple GPUs, which this repo's default CI doesn't provide.
  * **Inception-V3 torchvision loader** (~21 lines) — pulls the default
    `IMAGENET1K_V1` weights from the network. Offline CI can't exercise the
    happy path; the maths around it is fully tested with
    `LocalFeatureExtractor`.
  * **Unreachable defensive raises** — isinstance/type rejections on values
    the type system already forbids.

## Done this cycle

- ✅ Package renamed `elt_nsa` → `elt` and NSA wording scrubbed.
- ✅ `torch` variant is install-time (`make install-cuda` / `make install-cpu`).
- ✅ Dependency lower bounds bumped to current `numpy 2.4 / pytest 9 /
  pytest-cov 7 / pydantic 2.13 / safetensors 0.7 / torch 2.5 / ruff 0.15 /
  mypy 1.20 / hypothesis 6.150 / pip-audit 2.10`.
- ✅ `pydantic-settings` wired (`ELT_*` env vars + `.env` files).
- ✅ Structured JSON logger wired through trainer and CLI.
