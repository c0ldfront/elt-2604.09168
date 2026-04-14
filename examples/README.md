# Examples

- `quickstart.py` — load a fixture config, train 5 synthetic steps, sample 2
  sequences.
- `anytime_inference.py` — demonstrate that one model serves multiple compute
  budgets (same weights, variable loop count).
- `smoke_train.py` — self-contained 30s–2min ILSD training on a learnable
  synthetic task; exits non-zero if accuracy falls below 80%.
- `train_paper_scale.py` — template wiring for a paper-scale run: ELT-XL
  (7N×4L, dim=1152), BF16 AMP, gradient checkpointing, gradient accumulation
  to effective batch 512, cosine+warmup LR, EMA 0.9999, checkpoint every
  5k steps. Swap in your own tokenized dataloader before running.

Run from the repo root after `make install`:

```bash
python examples/quickstart.py
python examples/anytime_inference.py
python examples/smoke_train.py
python examples/train_paper_scale.py     # needs real data wired
```
