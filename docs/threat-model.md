# Threat model — ELT

STRIDE pass. Every mitigation has an executable control in
`src/elt/security/` or the build system.

| STRIDE | Attack surface | Control |
|---|---|---|
| **S** – Spoofing | Unsigned checkpoints; rogue configs | safetensors-only (`io/checkpoints.py`); pydantic `extra="forbid"`; strict `load_state_dict` |
| **T** – Tampering | `torch.load` pickle RCE; YAML unsafe load | No `torch.load`; JSON-only configs (`io/config_io.py`); no YAML dependency |
| **R** – Repudiation | No trace of which config ran | `security/audit.py` emits append-only SHA-256 per step |
| **I** – Info disclosure | Timing side channel from variable `l`; CUDA non-determinism | `seed_everything(…, deterministic=True)` forces cuDNN determinism and disables TF32; deployments can pad to `L_max` for constant time |
| **D** – DoS | Runaway `L`; oversized tokens; huge batches | Hard ceilings in `config.py` (`MAX_LOOPS`, `MAX_TOKENS`, `MAX_VOCAB`); `bounds.py` re-checks at every public call |
| **E** – Elevation of privilege | Arbitrary code via pickle in checkpoints | safetensors forbids bytecode; deployments should run inference in a seccomp/AppArmor sandbox |

## Supply-chain controls

- Pinned dependencies in `pyproject.toml` with explicit lower bounds on security-relevant
  packages (`safetensors`, `pydantic`).
- CI runs `pip-audit` on every push. Any known CVE in the dep tree fails the gate.
- No network access at import time; no wheel installs during inference.

## Residual risk

- Adaptive compute inherently leaks *input class* via wall-clock time when callers
  expose any-time inference directly. Operators that need strong confidentiality must
  run at fixed `L = L_max` or pad.
- ILSD couples teacher and student gradient flows through the *same* shared block.
  Adversarial training inputs that destabilize the teacher will propagate to the
  student. Clip gradients (`clip_grad_norm_(max_norm=1.0)`) and monitor the audit log
  for loss blow-ups.
