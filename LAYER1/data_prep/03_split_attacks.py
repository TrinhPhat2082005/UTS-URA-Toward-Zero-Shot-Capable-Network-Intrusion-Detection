"""Step 3: attack training and validation splits (Table 4), shared by every benign set.

Per attack label: a grouped 80/20 split, so every copy of one feature vector (same group_id) goes to the same side,
then each side is trimmed so that the label has at most ATTACK_CAP flows in total. The split is fixed for all benign
sets and model seeds.

  -> <ZETA_WF_DATA>/attacks/attack_{train,val}.parquet; column pool_row is the row number in attack_all.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import dataset_config as C  # noqa: E402
import zeta_paths as Z      # noqa: E402


def split_by_groups(gid: np.ndarray, targets: dict[str, int], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Row indices per split; no group_id is shared by two splits. Rows left over are unused."""
    uniq, inv, cnt = np.unique(gid, return_inverse=True, return_counts=True)
    order = rng.permutation(len(uniq))
    split_of_group = np.full(len(uniq), len(targets), dtype=np.int64)   # len(targets) = unused
    p = 0
    for k, t in enumerate(targets.values()):             # each split takes shuffled groups until it reaches its target
        if p >= len(order) or t <= 0:
            continue
        c = np.cumsum(cnt[order[p:]])
        j = int(np.searchsorted(c, t, side="left"))
        take = order[p:p + j + 1]
        split_of_group[take] = k
        p += len(take)
    row_split = split_of_group[inv]
    out = {}
    for k, (name, t) in enumerate(targets.items()):
        idx = np.flatnonzero(row_split == k)
        if len(idx) > t:                                 # overshoot of the last group: sample rows
            idx = np.sort(rng.choice(idx, t, replace=False))
        out[name] = idx
    return out


def share_targets(n: int, shares: dict[str, float]) -> dict[str, int]:
    names = list(shares)
    t = {k: int(round(n * shares[k])) for k in names[:-1]}
    t[names[-1]] = n - sum(t.values())
    return t


def main():
    folder = Z.WF_DATA / "attacks"
    attack = pd.read_parquet(folder / "attack_all.parquet")
    attack["pool_row"] = np.arange(len(attack), dtype=np.int64)
    rng = np.random.default_rng([C.ATTACK_SPLIT_SEED, 1])
    parts = {k: [] for k in C.ATTACK_SHARES}
    for lab in C.ATTACK_LABELS:
        g = attack.loc[attack["label"] == lab]
        idx = split_by_groups(g["group_id"].to_numpy(), share_targets(len(g), C.ATTACK_SHARES), rng)
        cap = share_targets(min(len(g), C.ATTACK_CAP), C.ATTACK_SHARES)
        for k, ii in idx.items():
            if len(ii) > cap[k]:
                ii = np.sort(rng.choice(ii, cap[k], replace=False))
            parts[k].append(g.iloc[ii])
    out = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    for lab in C.ATTACK_LABELS:
        a, b = (set(out[k].loc[out[k]["label"] == lab, "group_id"]) for k in ("train", "val"))
        if a & b:
            raise RuntimeError(f"{lab}: a feature vector is in both splits")
    for k, df in out.items():
        df.to_parquet(folder / f"attack_{k}.parquet", index=False)
    print(pd.DataFrame({"all": attack["label"].value_counts(), **{k: d["label"].value_counts() for k, d in out.items()}})
          .fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
