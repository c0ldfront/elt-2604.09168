# Fixtures

Deterministic JSON configs and tensor payloads used by tests and examples.

- `configs/tiny_maskgit.json` — fast config for unit tests (2 layers, 2 loops, vocab 16).
- `configs/paper_elt_7n4l.json` — paper-faithful `ELT-XL (7N x 4L)` at dim=1152
  with full Track-2 training knobs (BF16, grad checkpointing, accumulation to
  effective batch 512, cosine+warmup LR, EMA 0.9999). Template for full-scale
  runs; not exercised in CI.

Never commit checkpoints (`*.safetensors`) here — they go to artifacts or external storage.
