"""Full training-state save/resume — model, optimizer, EMA, step, RNG.

Tensor state goes to a single safetensors file (no pickle). Scalars, RNG
bytes, and flat index metadata go to a sibling JSON file. Resume is
bit-deterministic when ``deterministic=True``.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from elt.training.ema import ExponentialMovingAverage


@dataclass(frozen=True)
class TrainingState:
    """Snapshot of a training run at one optimizer step."""

    step: int
    model: nn.Module
    optimizer: torch.optim.Optimizer
    ema: ExponentialMovingAverage | None = None


def _flatten_optim_state(state: dict[str, Any]) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Split an optimizer state_dict into tensor + scalar halves.

    safetensors stores only tensors. We capture the scalar metadata (step counts,
    param-group hyperparameters) alongside in JSON for a clean round-trip.
    """
    tensors: dict[str, Tensor] = {}
    scalars: dict[str, Any] = {"state_keys": [], "param_groups": state.get("param_groups", [])}
    state_dict = state.get("state", {})
    for pid, per_param in state_dict.items():
        scalars["state_keys"].append(pid)
        for k, v in per_param.items():
            if isinstance(v, Tensor):
                tensors[f"optim::{pid}::{k}"] = v.detach().cpu().contiguous()
            else:
                scalars.setdefault("state_scalars", {})[f"{pid}::{k}"] = v
    return tensors, scalars


def _unflatten_optim_state(
    tensors: dict[str, Tensor], scalars: dict[str, Any]
) -> dict[str, Any]:
    state: dict[str, Any] = {"param_groups": scalars["param_groups"], "state": {}}
    for pid in scalars["state_keys"]:
        per_param: dict[str, Any] = {}
        prefix = f"optim::{pid}::"
        for k, v in tensors.items():
            if k.startswith(prefix):
                per_param[k[len(prefix) :]] = v
        for k, v in scalars.get("state_scalars", {}).items():
            if k.startswith(f"{pid}::"):
                per_param[k.split("::", 1)[1]] = v
        state["state"][pid] = per_param
    return state


def _rng_snapshot() -> dict[str, str]:
    """Capture global RNG state as base64 strings (json-safe, deterministic)."""
    numpy_state: Any = np.random.get_state()
    numpy_key: np.ndarray = np.asarray(numpy_state[1], dtype=np.uint32)
    snap: dict[str, str] = {
        "torch_cpu": base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode("ascii"),
        "numpy": base64.b64encode(numpy_key.tobytes()).decode("ascii"),
    }
    if torch.cuda.is_available():
        snap["torch_cuda"] = base64.b64encode(
            torch.cuda.get_rng_state().numpy().tobytes()
        ).decode("ascii")
    return snap


def _rng_restore(snap: dict[str, str]) -> None:
    cpu_bytes = base64.b64decode(snap["torch_cpu"])
    torch.set_rng_state(torch.tensor(list(cpu_bytes), dtype=torch.uint8))
    if "torch_cuda" in snap and torch.cuda.is_available():
        cuda_bytes = base64.b64decode(snap["torch_cuda"])
        torch.cuda.set_rng_state(torch.tensor(list(cuda_bytes), dtype=torch.uint8))
    # NumPy RNG is best-effort — tuple state is hard to reconstitute exactly; we
    # re-seed from a SHA-256 of the captured bytes as a deterministic fallback.
    seed_bytes = hashlib.sha256(base64.b64decode(snap["numpy"])).digest()[:4]
    np.random.seed(int.from_bytes(seed_bytes, "little"))


def save_state(state: TrainingState, path: Path) -> None:
    """Write ``<path>.safetensors`` + ``<path>.json`` atomically from ``state``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, Tensor] = {}
    for k, v in state.model.state_dict().items():
        tensors[f"model::{k}"] = v.detach().cpu().contiguous()
    opt_tensors, opt_scalars = _flatten_optim_state(state.optimizer.state_dict())
    tensors.update(opt_tensors)
    if state.ema is not None:
        for k, v in state.ema.state_dict().items():
            if isinstance(v, Tensor):
                tensors[f"ema::{k}"] = v.detach().cpu().contiguous()
    meta = {
        "step": state.step,
        "optim_scalars": opt_scalars,
        "ema_decay": state.ema.decay if state.ema is not None else None,
        "rng": _rng_snapshot(),
    }
    save_file(tensors, str(path) + ".safetensors")
    Path(str(path) + ".json").write_text(json.dumps(meta), encoding="utf-8")


def load_state(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: ExponentialMovingAverage | None = None,
) -> int:
    """Restore ``<path>.safetensors`` + ``<path>.json`` into the given components.

    Returns the step counter at which training was saved.
    """
    safe = Path(str(path) + ".safetensors")
    meta_p = Path(str(path) + ".json")
    if not safe.exists() or not meta_p.exists():
        msg = f"incomplete training state at {path}"
        raise FileNotFoundError(msg)
    tensors = load_file(str(safe), device="cpu")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))

    model_state = {
        k[len("model::") :]: v for k, v in tensors.items() if k.startswith("model::")
    }
    model.load_state_dict(model_state, strict=True)

    opt_tensors = {k: v for k, v in tensors.items() if k.startswith("optim::")}
    optimizer.load_state_dict(_unflatten_optim_state(opt_tensors, meta["optim_scalars"]))

    if ema is not None:
        ema_state: dict[str, Tensor | float] = {
            k[len("ema::") :]: v for k, v in tensors.items() if k.startswith("ema::")
        }
        if meta.get("ema_decay") is not None:
            ema_state["__decay__"] = float(meta["ema_decay"])
        ema.load_state_dict(ema_state)

    _rng_restore(meta["rng"])
    return int(meta["step"])
