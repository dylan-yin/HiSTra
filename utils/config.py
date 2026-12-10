from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def load_config(path: str | Path) -> dict:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    return _expand_environment(config)


def _expand_environment(value):
    if isinstance(value, dict):
        return {
            key: _expand_environment(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if not isinstance(value, str):
        return value
    expanded = os.path.expandvars(os.path.expanduser(value))
    return expanded


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def configure_precision(precision: str) -> None:
    if precision not in {"fp32", "tf32", "bf16"}:
        raise ValueError("precision must be fp32, tf32, or bf16")
    allow_tf32 = precision in {"tf32", "bf16"}
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
