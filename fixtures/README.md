# Fixtures

Deterministic JSON configs and tensor payloads used by tests and examples.

- `configs/tiny_maskgit.json` — fast config for unit tests (2 layers, 2 loops, vocab 16).
- `configs/paper_elt_7n4l.json` — paper-faithful `ELT (7N x 4L)` config (Table 1, FID 2.0
  on ImageNet 256x256). Useful as a template for full-scale runs; not exercised in CI.

Never commit checkpoints (`*.safetensors`) here — they go to artifacts or external storage.
