"""
Load the improved splits (LAYER1/data) and assemble Protocol A folds / Protocol B sets.

Every set is returned as a Part: X (float32, columns of the chosen feature set), y (0 benign,
1 attack) and label (sub-label string, 'BENIGN' for benign rows).

Protocol A, fold g, seed s:
  train = benign_train + protocol_a/attack_train without the labels of g
  val   = benign_val   + protocol_a/attack_val   without the labels of g
  test  = benign_test  + every flow of g in pools/attack_all.parquet
Protocol B, seed s: benign_{train,val,test} + protocol_b/attack_{train,val,test}.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from common import SPLITS, FEATURE_SETS, C


@dataclass
class Part:
    X: np.ndarray
    y: np.ndarray
    label: np.ndarray

    def __len__(self):
        return len(self.y)


@lru_cache(maxsize=None)
def _seed_file(seed: int, rel: str, fs: str) -> pd.DataFrame:
    return pd.read_parquet(SPLITS / f"seed_{seed}" / rel, columns=FEATURE_SETS[fs] + ["label"])


@lru_cache(maxsize=None)
def _attack_all(fs: str) -> pd.DataFrame:
    return pd.read_parquet(SPLITS / "pools" / "attack_all.parquet",
                           columns=FEATURE_SETS[fs] + ["label", "fold_group"])


def _part(frames, fs) -> Part:
    df = pd.concat(frames, ignore_index=True)
    X = df[FEATURE_SETS[fs]].to_numpy(dtype=np.float32)
    label = df["label"].to_numpy()
    return Part(X=X, y=(label != C.BENIGN_LABEL).astype(np.int8), label=label)


def clear_cache():
    """Drop the cached parquet frames (call between seeds; attack_all is kept per feature set)."""
    _seed_file.cache_clear()


def benign(seed: int, split: str, fs: str) -> Part:
    return _part([_seed_file(seed, f"benign_{split}.parquet", fs)], fs)


def fold_a(seed: int, fold: str, fs: str, include_test: bool = True) -> dict[str, Part]:
    # --- original (single-campaign folds only, before Protocol A', 2026-11-21):
    # held = set(C.FOLD_GROUPS[fold])
    # ... test: allatt.loc[allatt["fold_group"] == fold, ...]
    members = getattr(C, "PATTERN_FOLDS", {}).get(fold, [fold])     # a campaign fold is its own single member
    held = {lab for g in members for lab in C.FOLD_GROUPS[g]}
    tr = _seed_file(seed, "protocol_a/attack_train.parquet", fs)
    va = _seed_file(seed, "protocol_a/attack_val.parquet", fs)
    parts = {
        "train": _part([_seed_file(seed, "benign_train.parquet", fs), tr[~tr["label"].isin(held)]], fs),
        "val": _part([_seed_file(seed, "benign_val.parquet", fs), va[~va["label"].isin(held)]], fs),
    }
    if include_test:
        allatt = _attack_all(fs)
        parts["test"] = _part([_seed_file(seed, "benign_test.parquet", fs),
                              allatt.loc[allatt["fold_group"].isin(members), FEATURE_SETS[fs] + ["label"]]], fs)
    return parts


def iter_test_a(seed: int, fold: str, fs: str, batch_size: int = 100_000):
    """Same rows/order as fold_a()['test'], without retaining millions of features in RAM."""
    import pyarrow.parquet as pq
    members = getattr(C, "PATTERN_FOLDS", {}).get(fold, [fold])
    paths = [(SPLITS / f"seed_{seed}" / "benign_test.parquet", False),
             (SPLITS / "pools" / "attack_all.parquet", True)]
    for path, attacks in paths:
        cols = FEATURE_SETS[fs] + ["label"] + (["fold_group"] if attacks else [])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=cols):
            frame = batch.to_pandas()
            if attacks:
                frame = frame[frame["fold_group"].isin(members)]
            if len(frame):
                yield _part([frame], fs)


def protocol_b(seed: int, fs: str) -> dict[str, Part]:
    return {k: _part([_seed_file(seed, f"benign_{k}.parquet", fs),
                      _seed_file(seed, f"protocol_b/attack_{k}.parquet", fs)], fs)
            for k in ("train", "val", "test")}
