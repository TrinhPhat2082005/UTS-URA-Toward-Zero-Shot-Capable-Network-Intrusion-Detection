"""Data loader of the baselines: the same walk-forward files and folds as LAYER1/training/data.py.

Fold f of benign set B:
  train = B/benign_train + attack_train without the withheld labels of f
  val   = B/benign_val   + attack_val   without the withheld labels of f
  test  = B/benign_test  + every withheld flow of attack_all
Rows keep file order; test rows are benign first, then attacks. y: 0 benign, 1 attack.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import zeta_paths as Z  # noqa: E402

DATA = Z.WF_DATA
CFG = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
FEATURES: dict[str, list[str]] = {"S0": CFG["feature_sets"]["S0"]}   # the 83 features of the paper
FOLDS: list[str] = CFG["fold_order"]                                 # 7 withheld campaigns
SETS = ("B1", "B2", "B3")
SEEDS = tuple(CFG["model_seeds"])                                    # vary the model only, data is fixed


@dataclass
class Part:
    X: np.ndarray          # float32 (n, n_features)
    y: np.ndarray          # int8, 0 benign / 1 attack
    label: np.ndarray      # object, sub-label

    def __len__(self):
        return len(self.y)


def _read(path: Path, fs: str, extra=()) -> pd.DataFrame:
    return pd.read_parquet(path, columns=FEATURES[fs] + ["label", *extra])


def _part(frames, fs: str) -> Part:
    df = pd.concat(frames, ignore_index=True)
    label = df["label"].to_numpy()
    return Part(df[FEATURES[fs]].to_numpy(np.float32), (label != "BENIGN").astype(np.int8), label)


def held_out(fold: str) -> set[str]:
    return set(CFG["folds"][fold]["held_out_labels"])


def benign(bset: str, split: str, fs: str = "S0") -> Part:
    """Benign only (split = train / val / test): for models trained on benign data alone."""
    return _part([_read(DATA / bset / f"benign_{split}.parquet", fs)], fs)


def load_fold(bset: str, fold: str, fs: str = "S0", with_test: bool = False) -> dict[str, Part]:
    """{'train', 'val'} (+ 'test' if with_test; the P1 test holds ~3.2M flows, prefer iter_test)."""
    h = held_out(fold)
    tr = _read(DATA / "attacks/attack_train.parquet", fs)
    va = _read(DATA / "attacks/attack_val.parquet", fs)
    out = {"train": _part([_read(DATA / bset / "benign_train.parquet", fs), tr[~tr["label"].isin(h)]], fs),
           "val": _part([_read(DATA / bset / "benign_val.parquet", fs), va[~va["label"].isin(h)]], fs)}
    if with_test:
        out["test"] = _part(list(_test_frames(bset, fold, fs)), fs)
    return out


def _test_frames(bset: str, fold: str, fs: str, batch_size: int = 200_000):
    members = set(CFG["folds"][fold]["members"])
    yield _read(DATA / bset / "benign_test.parquet", fs)
    cols = FEATURES[fs] + ["label", "fold_group"]
    for b in pq.ParquetFile(DATA / "attacks/attack_all.parquet").iter_batches(batch_size=batch_size, columns=cols):
        f = b.to_pandas()
        f = f[f["fold_group"].isin(members)]
        if len(f):
            yield f[FEATURES[fs] + ["label"]]


def iter_test(bset: str, fold: str, fs: str = "S0", batch_size: int = 200_000):
    """Test rows in batches (benign first, then the held-out attacks), same order as load_fold(...)['test']."""
    for f in _test_frames(bset, fold, fs, batch_size):
        yield _part([f], fs)


class Scaler:
    """Preprocessing of every model: signed log1p on columns whose max|x| on
    benign_train exceeds 10, then StandardScaler fitted on benign_train of the same set. Fit on benign
    train only, never on val/test."""

    def __init__(self, X_benign_train: np.ndarray, log_min_abs_max: float = 10.0):
        from sklearn.preprocessing import StandardScaler
        Xb = X_benign_train.astype(np.float64)
        self.log_idx = np.flatnonzero(np.abs(Xb).max(axis=0) > log_min_abs_max)
        self.ss = StandardScaler().fit(self._log(Xb))

    def _log(self, X):
        X = X.astype(np.float64, copy=True)
        X[:, self.log_idx] = np.sign(X[:, self.log_idx]) * np.log1p(np.abs(X[:, self.log_idx]))
        return X

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.ss.transform(self._log(X)).astype(np.float32)


def measure_latency(score_fn, X: np.ndarray, warmup: int = 20, n: int = 300, seed: int = 0) -> dict:
    """Detection latency of ONE flow per call (score_fn includes all preprocessing), timed with
    time.perf_counter: 20 warm-up calls, then 300 measured calls on fixed random flows of X. Returns ms."""
    import time
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), warmup + n, replace=len(X) < warmup + n)
    for i in idx[:warmup]:
        score_fn(X[i:i + 1])
    t = np.empty(n)
    for k, i in enumerate(idx[warmup:]):
        t0 = time.perf_counter()
        score_fn(X[i:i + 1])
        t[k] = (time.perf_counter() - t0) * 1e3
    return {"latency_ms_median": float(np.median(t)), "latency_ms_p95": float(np.percentile(t, 95)),
            "latency_ms_mean": float(t.mean()), "latency_calls": n, "latency_warmup": warmup}


def save_meta(path: Path, **info):
    """Side file <fold>.json next to the score file: fit time, latency, hardware."""
    import platform
    path = Path(path).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    info.setdefault("machine", f"{platform.processor() or platform.machine()} | {platform.system()} | "
                               f"{os.cpu_count()} logical CPUs")
    path.write_text(json.dumps(info, indent=1), encoding="utf-8")


def save_scores(path: Path, val: Part, val_score, test_y, test_score, test_label=None):
    """Score file read by LAYER1/evaluation/table_layer1.py. Higher score = more likely attack."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, val_score=np.asarray(val_score, np.float64), val_y=val.y,
                        test_score=np.asarray(test_score, np.float64), test_y=np.asarray(test_y, np.int8),
                        **({"test_label": np.asarray(test_label)} if test_label is not None else {}))
