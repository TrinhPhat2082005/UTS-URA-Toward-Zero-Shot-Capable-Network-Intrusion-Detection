"""Shared helpers of Layer 1 training.

ZETA_SET (B1, B2 or B3) selects the walk-forward benign set. It must be set before this module is imported;
train_detectors.py and the RQ2/RQ3 scripts do this. All other paths come from zeta_paths.py.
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
for _p in (HERE.parents[1], HERE.parent, HERE.parent / "data_prep"):     # zeta_paths, models/, dataset_config
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import dataset_config as C  # noqa: E402
import zeta_paths as Z      # noqa: E402

SET = os.environ.get("ZETA_SET", "B1")
SPLITS = Z.WF_DATA
ART = Z.LAYER1 / SET
FEATURE_SETS = C.FEATURE_SETS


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


def environment() -> dict:
    """Hardware and library versions, stored next to every model."""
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
