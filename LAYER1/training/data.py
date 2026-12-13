"""
Load one walk-forward benign set (common.SET) and assemble its folds.

Every set is returned as a Part: X (float32, columns of the feature set), y (0 benign, 1 attack) and label
(attack label, 'BENIGN' for benign rows). For withheld campaign g:
  train = benign_train + attack_train without the labels of g
  val   = benign_val   + attack_val   without the labels of g
  test  = benign_test  + every flow of g in attack_all
The data do not depend on the model seed; `seed` is kept in the signatures because the encoders are cached per seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from common import C, FEATURE_SETS, SET, SPLITS


@dataclass
class Part:
    X: np.ndarray
    y: np.ndarray
    label: np.ndarray

    def __len__(self):
        return len(self.y)


def path_of(name: str):
    """benign_{train,val,test} belong to the benign set; attack_{train,val,all} are shared by all sets."""
    return SPLITS / ("attacks" if name.startswith("attack") else SET) / f"{name}.parquet"


@lru_cache(maxsize=None)
def _frame(name: str, fs: str) -> pd.DataFrame:
    extra = ["fold_group"] if name == "attack_all" else []
    return pd.read_parquet(path_of(name), columns=FEATURE_SETS[fs] + ["label"] + extra)


def _part(frames, fs) -> Part:
    df = pd.concat(frames, ignore_index=True)
    X = df[FEATURE_SETS[fs]].to_numpy(dtype=np.float32)
    label = df["label"].to_numpy()
    return Part(X=X, y=(label != C.BENIGN_LABEL).astype(np.int8), label=label)


def clear_cache():
    """Drop the cached parquet frames."""
    _frame.cache_clear()


def benign(seed: int, split: str, fs: str) -> Part:
    return _part([_frame(f"benign_{split}", fs)], fs)


def members_of(fold: str) -> list[str]:
    return C.PATTERN_FOLDS.get(fold, [fold])


def fold_a(seed: int, fold: str, fs: str, include_test: bool = True) -> dict[str, Part]:
    held = {lab for g in members_of(fold) for lab in C.FOLD_GROUPS[g]}
    tr, va = _frame("attack_train", fs), _frame("attack_val", fs)
    parts = {
        "train": _part([_frame("benign_train", fs), tr[~tr["label"].isin(held)]], fs),
        "val": _part([_frame("benign_val", fs), va[~va["label"].isin(held)]], fs),
    }
    if include_test:
        allatt = _frame("attack_all", fs)
        parts["test"] = _part([_frame("benign_test", fs),
                               allatt.loc[allatt["fold_group"].isin(members_of(fold)), FEATURE_SETS[fs] + ["label"]]], fs)
    return parts


def iter_test_a(seed: int, fold: str, fs: str, batch_size: int = 100_000):
    """Same rows and order as fold_a()['test'], without holding millions of flows in RAM."""
    import pyarrow.parquet as pq
    for name in ("benign_test", "attack_all"):
        attacks = name == "attack_all"
        cols = FEATURE_SETS[fs] + ["label"] + (["fold_group"] if attacks else [])
        for batch in pq.ParquetFile(path_of(name)).iter_batches(batch_size=batch_size, columns=cols):
            frame = batch.to_pandas()
            if attacks:
                frame = frame[frame["fold_group"].isin(members_of(fold))]
            if len(frame):
                yield _part([frame], fs)
