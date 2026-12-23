"""Shared utility helpers for the two-layer model.

These are small, reusable operations that do not belong in ``config.py``
(which is reserved for hyperparameters) and are shared across the training
scripts and analysis code.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import numpy as np
import torch


def resolve_device(name: str) -> torch.device:
    """Resolve a torch device from 'auto' / 'cpu' / 'cuda'."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA was requested but torch.cuda.is_available() is False."
        )
    return torch.device(name)


def save_config_snapshot(output_dir: Path, config_module: ModuleType) -> None:
    """Serialize ``config.py``'s module-level constants to JSON.

    Writes ``config_snapshot.json`` into ``output_dir`` so each training run
    preserves the exact settings it was launched with. Values that are not
    JSON-native (``Path``, ``tuple``) are converted to ``str`` / ``list``.
    Names starting with ``_`` and imported modules/functions are excluded.
    The write is best-effort: failures are reported as a warning and do not
    abort training.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot: dict[str, object] = {}
    for key, value in vars(config_module).items():
        if not key.isupper() or key.startswith("_"):
            continue
        if isinstance(value, ModuleType):
            continue
        if isinstance(value, Path):
            value = str(value)
        elif isinstance(value, tuple):
            value = list(value)
        snapshot[key] = value

    path = output_dir / "config_snapshot.json"
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(snapshot, fh, indent=2, sort_keys=True)
            fh.write("\n")
    except OSError as exc:
        print(f"Warning: could not write config snapshot to {path}: {exc}")


def resolve_resume_path(
    path: Path, state_filename: str, basis_filename: str
) -> Path:
    """Resolve a resume path: directory -> state file -> basis file."""
    if not path.is_dir():
        return path
    state_path = path / state_filename
    if state_path.exists():
        return state_path
    basis_path = path / basis_filename
    if basis_path.exists():
        return basis_path
    raise FileNotFoundError(
        f"{path} contains neither {state_filename} nor {basis_filename}."
    )


def save_checkpoint(
    output_dir: Path,
    basis_np: np.ndarray,
    basis_filename: str,
    state: dict,
    state_filename: str,
    energy_history: list,
    energy_filename: str,
) -> None:
    """Write a training checkpoint: basis .npy, state .pt, energy .npy.

    Each training script builds its own state dict and basis array so the
    exact filenames, state keys, dtypes and shapes are preserved; this helper
    only factors out the identical IO writes.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / basis_filename, basis_np)
    torch.save(state, output_dir / state_filename)
    np.save(output_dir / energy_filename, np.asarray(energy_history, dtype=np.float64))
