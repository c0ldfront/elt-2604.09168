# Usage guide

Walks from a fresh clone to a working training run, sampling, any-time
inference, and checkpoint resume. Every block is runnable; expected output
is shown inline.

## Contents

1. [Install](#1-install)
2. [First run — the smoke](#2-first-run--the-smoke)
3. [Train a minimal model programmatically](#3-train-a-minimal-model-programmatically)
4. [Sample from the model](#4-sample-from-the-model)
5. [Any-time inference](#5-any-time-inference)
6. [Runtime settings via environment](#6-runtime-settings-via-environment)
7. [Checkpoint and resume](#7-checkpoint-and-resume)
8. [Paper-scale training template](#8-paper-scale-training-template)
9. [Customizing the model](#9-customizing-the-model)
10. [Running the gates](#10-running-the-gates)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Install

Prerequisite: `uv` ≥ 0.4 and Python 3.10 – 3.14. ELT uses `hatchling` as the
build backend and declares minimum versions only — real pins arrive when the
`uv.lock` lands (see `docs/ROADMAP.md`).

```bash
make install       # auto: CUDA wheels if an NVIDIA driver is detected, else CPU
# or:
make install-cuda  # force cu128 wheels (RTX 20-series and newer)
make install-cpu   # force CPU wheels (CI default; macOS; no GPU)
```

Verify:

```bash
. .venv/bin/activate
python -c "import torch, elt; print(torch.__version__, 'cuda' if torch.cuda.is_available() else 'cpu', 'elt', elt.__version__)"
# 2.11.0+cu128 cuda elt 0.1.0
```

## 2. First run — the smoke

Proves ILSD actually trains end-to-end on a deterministic, learnable task.
~12 seconds on an RTX 4080, ~34 seconds on CPU.

```bash
make smoke
```

Expected tail:

```json
{"step": 0,   "loss": 7.1584, "acc_L1": 0.037, "acc_L2": 0.047}
{"step": 100, "loss": 2.7391, "acc_L1": 0.373, "acc_L2": 0.377}
{"step": 200, "loss": 0.8612, "acc_L1": 0.774, "acc_L2": 0.790}
{"step": 399, "loss": 0.2168, "acc_L1": 0.925, "acc_L2": 0.935}
{"wall_seconds": 11.1, "final_acc_L1": 0.925, "final_acc_L2": 0.935}
```

`acc_L1` is masked-token accuracy at loops=1; `acc_L2` at loops=2. Both
climbing above 0.9 means the shared block trained, the ILSD objective
composed correctly, and any-time inference works. The script exits non-zero
if accuracy falls below 0.8 — you can use it as a CI sanity gate.

## 3. Train a minimal model programmatically

Shortest working example:

```python
# save as run_small.py
from elt.config import ELTConfig, LoopConfig, MaskGITConfig, TransformerConfig
from elt.training.trainer import train

cfg = ELTConfig(
    transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
    loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
    head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
    seed=0,
)
history = train(cfg, steps=20, batch_size=8, lr=1e-3)
print(f"final loss = {history[-1].loss:.3f} @ step {history[-1].step}")
```

```bash
python run_small.py
# final loss = 5.609 @ step 19
```

The synthetic batch is re-drawn every step, so 20 iterations won't converge
hard — this just confirms the optimizer takes gradient steps without NaN.
For a task that *does* converge quickly, see `examples/smoke_train.py`.

Each `history[i]` is a `TrainStep(step, loss, lr, lambda_value, student_loops,
teacher_loops, grad_norm)` dataclass. Log it, plot it, or feed it to the
audit sink.

## 4. Sample from the model

After training, sample via the MaskGIT-style iterative decoder:

```python
import torch
from elt.models.looped import LoopedTransformer
from elt.sampling.maskgit_sampler import sample_maskgit

model = LoopedTransformer(cfg)  # same cfg as above
# ...load weights if you saved them (see §7)...

result = sample_maskgit(
    model,
    batch_size=4,
    steps=8,          # iterative-decode steps
    loops=cfg.loop.loops_max,  # loops per decode step
    temperature=1.0,
    generator=torch.Generator().manual_seed(42),
)
print(result.tokens.shape)   # torch.Size([4, 8]) — (batch, num_tokens)
```

`steps` is how many MaskGIT iterations to run; `loops` is how many times
the shared block is applied *per step*. They control two independent axes of
compute.

## 5. Any-time inference

The same trained model serves many compute budgets — no retraining, no
distillation round-trip:

```python
import torch
from elt.sampling.anytime import any_time_forward

x = torch.randint(0, 16, (2, 8))  # (batch, tokens) as int64

for l in range(cfg.loop.loops_min, cfg.loop.loops_max + 1):
    out = any_time_forward(model, x, loops=l)
    print(f"loops={l} -> logits {tuple(out.output.logits.shape)}")
```

Output:

```
loops=1 -> logits (2, 8, 16)
loops=2 -> logits (2, 8, 16)
```

Every loop count in `[L_min, L_max]` is valid because ILSD made intermediate
depths first-class during training.

## 6. Runtime settings via environment

Operational knobs come from `ELT_*` env vars (and `.env` / `.env.local`
files). Model shape and training schedule stay in `ELTConfig`.

```bash
cp .env.example .env         # uncomment and edit what you need
export ELT_LOG_LEVEL=DEBUG
export ELT_LOG_JSON=false
export ELT_AUDIT_PATH=./artifacts/audit.jsonl
export ELT_DEVICE=cuda
export ELT_CFG__TRAIN__BASE_LR=3e-4   # double-underscore for nested cfg fields
python run_small.py
```

With `ELT_LOG_JSON=false` you get human-readable logs:

```
2026-04-15T03:42:50 INFO elt.training.trainer — train_start
```

With `ELT_LOG_JSON=true` (default):

```json
{"ts":"2026-04-15T03:42:50","level":"INFO","name":"elt.training.trainer",
 "msg":"train_start","precision":"bf16","effective_batch":8,"params":18192}
```

The CLI (`python -m elt.cli train ...`) honors these automatically. Calls
through `ELTSettings.apply_overrides(cfg)` overlay `ELT_CFG__*` onto the
config loaded from JSON.

## 7. Checkpoint and resume

`save_state` captures everything needed to continue training bit-deterministically:
model weights, optimizer state (Adam moments), EMA shadow (if used), RNG
state (torch + CUDA + numpy), and the step counter. Tensor half is
safetensors, metadata half is JSON — no pickle anywhere.

```python
from pathlib import Path
from elt.io.training_state import TrainingState, save_state, load_state
from elt.training.trainer import build_optimizer

# Save
opt = build_optimizer(model, cfg.train)
state = TrainingState(step=100, model=model, optimizer=opt, ema=None)
save_state(state, Path("artifacts/ckpt/step100"))

# Resume
from elt.models.looped import LoopedTransformer
m2 = LoopedTransformer(cfg)
opt2 = build_optimizer(m2, cfg.train)
start_step = load_state(Path("artifacts/ckpt/step100"), model=m2, optimizer=opt2)
# start_step == 100; resumed run continues with identical trajectory
```

`train_loop` has built-in support — pass `checkpoint_every=N`,
`checkpoint_path=Path(...)`, and (on restart) `resume_from=Path(...)`:

```python
from elt.training.trainer import train_loop
train_loop(
    cfg, batch_fn,
    checkpoint_every=5000,
    checkpoint_path=Path("artifacts/ckpt/latest"),
    resume_from=Path("artifacts/ckpt/latest"),  # None on first launch
)
```

## 8. Paper-scale training template

`examples/train_paper_scale.py` composes everything Track 2 ships:

| Feature | Config field | Effect |
|---|---|---|
| bf16 autocast | `TrainConfig.precision="bf16"` | 2–3× throughput on Ada+ |
| Gradient checkpointing | `grad_checkpointing=True` | Fits paper-scale batches in 16 GB |
| Gradient accumulation | `micro_batch=16, grad_accum_steps=32` | Effective batch 512 on one GPU |
| Cosine + warmup | `warmup_steps=5000, total_steps=500_000` | Paper schedule shape |
| EMA of weights | `ema_decay=0.9999` | Improves eval FID |
| Checkpoint every 5K | trainer kwarg | Recoverable runs |

To actually run it you plug in a real dataloader — the template uses
`SyntheticMaskGITBatch` as a placeholder:

```python
from elt.training.trainer import SyntheticMaskGITBatch, train_loop

# Replace this with your ImageNet -> MaskGIT-tokenizer pipeline.
def batch_fn(step):
    # return (inputs[B,T], targets[B,T], mask[B,T])
    return data.draw()

train_loop(cfg, batch_fn, device=torch.device("cuda"),
           audit_path=Path("artifacts/train.audit.jsonl"),
           checkpoint_every=5000,
           checkpoint_path=Path("artifacts/ckpt/latest"))
```

Budget expectations on a single RTX 4080: ~12–15 days for 500K steps at
effective batch 512 for the ELT-XL (7N×4L, dim=1152, 111M) config. See
`docs/reproduction.md` for the full scale-up table and what the port does
*not* ship (VQ tokenizer, FID eval, CFG).

## 9. Customizing the model

All knobs live on frozen pydantic configs:

```python
from elt.config import ELTConfig, LoopConfig, MaskGITConfig, DiffusionConfig, TransformerConfig, TrainConfig

# Wider model with more loops:
cfg = ELTConfig(
    transformer=TransformerConfig(dim=768, num_heads=12, mlp_ratio=4.0),
    loop=LoopConfig(num_layers=10, loops_max=6, loops_min=2),
    head=MaskGITConfig(vocab_size=8192, num_tokens=256, mask_token_id=8191),
    train=TrainConfig(base_lr=3e-4, grad_checkpointing=True, ema_decay=0.9999),
)

# Same backbone, diffusion head instead of MaskGIT:
cfg = cfg.model_copy(update={
    "head": DiffusionConfig(num_tokens=256, latent_dim=4, timesteps=1000),
})
```

Pydantic enforces bounds (`loops_max <= 32`, `num_tokens <= 4096`, `dim` divisible
by `num_heads`, `warmup_steps < total_steps`, etc.) at construction time — so
bad configs fail fast, not mid-training.

## 10. Running the gates

All four must pass locally before push:

```bash
make lint       # ruff
make typecheck  # mypy --strict
make test       # pytest
make cov        # pytest --cov --cov-fail-under=85
make audit      # pip-audit --strict on frozen non-editable deps
make all        # lint + typecheck + cov
```

Pre-commit (one-time):

```bash
. .venv/bin/activate && pre-commit install
```

## 11. Troubleshooting

- **`torch.cuda.is_available() == False` after `make install-cuda`**
  Run `nvidia-smi`. If that works, the NVIDIA driver is fine. If `torch`
  still reports False, the wheel didn't match the driver's CUDA version.
  Reinstall explicitly: `uv pip install 'torch>=2.7' --index-url https://download.pytorch.org/whl/cu128`.
- **OOM at paper-scale config on a 16 GB GPU**
  Lower `TrainConfig.micro_batch` and raise `grad_accum_steps` to keep
  `effective_batch` constant. If still OOM, set `grad_checkpointing=True`.
- **Non-deterministic loss trajectory across runs**
  Check `ELTConfig.deterministic=True` (default) and that no caller seeds
  a fresh `torch.Generator` after `seed_everything`. Flash-attention may
  still emit a "non-deterministic algorithm" warning; the backward is
  non-deterministic on some shapes, which is why `seed_everything` uses
  `warn_only=True`. Forward is deterministic.
- **`pip-audit --strict` fails locally with "distribution marked as editable"**
  Use `make audit` instead of calling `pip-audit` directly — the Makefile
  target freezes non-editable deps first, which the flag combination
  needs.
- **"ValueError: warmup_steps >= total_steps"**
  You set `total_steps` <= `warmup_steps`. For tiny runs use
  `TrainConfig(total_steps=2, warmup_steps=0)`.
