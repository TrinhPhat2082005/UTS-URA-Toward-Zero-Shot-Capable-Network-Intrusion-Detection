"""
Shared helpers for Layer 1 training on the improved CSE-CIC-IDS2018 splits.

Paths (environment variables, defaults relative to this repo):
  UTS_IMPROVED_SPLITS   split root                       (default: LAYER1/data)
  UTS_L1I_ART           checkpoints, encoder caches, scores (default: LAYER1/artifacts_improved, git-ignored)
  UTS_LAYER1_CODE       folder holding models/ of Layer 1 (default: LAYER1/03_training)

Feature sets, fold groups and split sizes come from LAYER1/02_splits_improved/improved_config.py
(the single source of truth).
"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAYER1 = HERE.parent
sys.path.insert(0, str(LAYER1 / "02_splits_improved"))
import improved_config as C  # noqa: E402

SPLITS = C.OUT_DIR
ART = Path(os.environ.get("UTS_L1I_ART", LAYER1 / "artifacts_improved"))
L1_CODE = Path(os.environ.get("UTS_LAYER1_CODE", LAYER1 / "03_training"))

FOLDS = list(C.FOLD_GROUPS)
FEATURE_SETS = C.FEATURE_SETS


def use_layer1_models():
    """Make `from models... import` (autoencoder, svdd, clad) importable."""
    if str(L1_CODE) not in sys.path:
        sys.path.insert(0, str(L1_CODE))


def set_seed(seed: int, deterministic: bool = True):
    """Seed python, numpy and torch; ask torch for deterministic kernels on this device."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def torch_device(name: str | None = None) -> str:
    if name:
        return name
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def environment() -> dict:
    """Hardware and library versions, stored next to every model (SoK: report the platform)."""
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "processor": platform.processor(), "cpu_count": os.cpu_count()}
    for mod in ("numpy", "pandas", "sklearn", "xgboost", "torch"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return env


def ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: Path, obj):
    ensure(path.parent)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def encoder_dir(name: str, fs: str, seed: int) -> Path:
    return ART / "encoders" / f"seed_{seed}" / fs / name


def model_dir(model: str, fs: str, seed: int, fold: str) -> Path:
    return ART / "models" / model / fs / f"seed_{seed}" / fold


def score_file(model: str, fs: str, seed: int, fold: str) -> Path:
    return ART / "scores" / model / fs / f"seed_{seed}" / f"{fold}.npz"
