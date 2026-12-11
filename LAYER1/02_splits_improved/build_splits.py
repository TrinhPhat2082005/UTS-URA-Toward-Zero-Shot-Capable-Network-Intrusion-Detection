"""
Step 2 of the improved-release splits: per-seed train/val/test files from the pools of
build_pools.py.

  <OUT_DIR>/seed_<s>/
    benign_train.parquet   560,000   benign, fixed for every fold of this seed
    benign_val.parquet      70,000   tau_alpha = (1 - alpha) quantile of the scores on this set
    benign_test.parquet     70,000   FPR is reported here
    protocol_a/attack_train.parquet  80% of <= ATTACK_CAP flows per sub-label (all 14 sub-labels)
    protocol_a/attack_val.parquet    20%                                        (tau_zd)
    protocol_a/folds.json            fold group -> held-out sub-labels and assembled sizes
    protocol_b/attack_{train,val,test}.parquet   70/15/15 of <= ATTACK_CAP flows per sub-label
  <OUT_DIR>/manifest.json            sizes, per-label counts, sha256 of every file, checks

A Protocol A fold is assembled at training time:
  train = benign_train + protocol_a/attack_train minus the held-out group
  val   = benign_val   + protocol_a/attack_val   minus the held-out group
  test  = benign_test  + every flow of the held-out group in pools/attack_all.parquet (no cap)

Grouped split: all copies of one feature vector (same group_id) go to the same split, inside
benign and inside each attack sub-label. Copies are kept (not removed). The groups are shuffled,
assigned to the splits by cumulative row count, and a split that overshoots its target because of
a large group is trimmed by sampling rows inside it. A seed changes the benign sample, the attack
sample and the attack split (and, at training time, the model initialisation).

  python build_splits.py                # all seeds of improved_config.SEEDS
  python build_splits.py --seeds 0 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow

import improved_config as C


def split_by_groups(gid: np.ndarray, targets: dict[str, int], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Row indices per split; no group_id is shared by two splits. Rows left over are unused."""
    uniq, inv, cnt = np.unique(gid, return_inverse=True, return_counts=True)
    order = rng.permutation(len(uniq))
    # fill the splits one after another: each takes shuffled groups until it reaches its target,
    # so a large group that overshoots one split does not eat into the next one
    split_of_group = np.full(len(uniq), len(targets), dtype=np.int64)   # len(targets) = unused
    p = 0
    for k, t in enumerate(targets.values()):
        if p >= len(order) or t <= 0:
            continue
        c = np.cumsum(cnt[order[p:]])
        j = int(np.searchsorted(c, t, side="left"))      # groups p..p+j reach >= t rows
        take = order[p:p + j + 1]
        split_of_group[take] = k
        p += len(take)
    row_split = split_of_group[inv]
    out = {}
    for k, (name, t) in enumerate(targets.items()):
        idx = np.flatnonzero(row_split == k)
        if len(idx) > t:
            idx = np.sort(rng.choice(idx, t, replace=False))
        out[name] = idx
    return out


def share_targets(n: int, shares: dict[str, float]) -> dict[str, int]:
    names = list(shares)
    t = {k: int(round(n * shares[k])) for k in names[:-1]}
    t[names[-1]] = n - sum(t.values())
    return t


def split_attacks(attack: pd.DataFrame, shares: dict[str, float], rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """Per sub-label: grouped split by `shares` of all its rows, then each split trimmed so the
    label contributes at most ATTACK_CAP rows in total, in the same shares."""
    parts = {k: [] for k in shares}
    for lab in C.ATTACK_LABELS:
        g = attack.loc[attack["label"] == lab]
        if g.empty:
            raise RuntimeError(f"no rows for {lab}")
        idx = split_by_groups(g["group_id"].to_numpy(), share_targets(len(g), shares), rng)
        cap = share_targets(min(len(g), C.ATTACK_CAP), shares)
        for k, ii in idx.items():
            if len(ii) > cap[k]:
                ii = np.sort(rng.choice(ii, cap[k], replace=False))
            parts[k].append(g.iloc[ii])
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(df: pd.DataFrame, path: Path, files: dict, root: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    files[path.relative_to(root).as_posix()] = {"rows": int(len(df)), "sha256": sha256(path)}


def label_counts(df: pd.DataFrame) -> dict[str, int]:
    return {k: int(v) for k, v in df["label"].value_counts().sort_index().items()}


def shared_groups(a: pd.DataFrame, b: pd.DataFrame) -> int:
    return int(np.intersect1d(a["group_id"].to_numpy(), b["group_id"].to_numpy()).size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default=str(C.POOLS_DIR))
    ap.add_argument("--out", default=str(C.OUT_DIR))
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    args = ap.parse_args()
    pools, root = Path(args.pools), Path(args.out)

    benign = pd.read_parquet(pools / "benign_pool.parquet")
    attack = pd.read_parquet(pools / "attack_all.parquet")
    benign["pool_row"] = np.arange(len(benign), dtype=np.int64)
    attack["pool_row"] = np.arange(len(attack), dtype=np.int64)
    group_size = attack.groupby("fold_group").size().to_dict()

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"seeds": {}}
    manifest.update({
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "pools": {p.name: {"sha256": sha256(p)} for p in sorted(pools.glob("*.parquet"))},
        "config": {"benign_split": C.BENIGN_SPLIT, "attack_cap": C.ATTACK_CAP,
                   "protocol_a_shares": C.PROTOCOL_A_SHARES, "protocol_b_shares": C.PROTOCOL_B_SHARES,
                   "fold_groups": C.FOLD_GROUPS, "n_features": {k: len(v) for k, v in C.FEATURE_SETS.items()}},
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__},
    })

    for s in args.seeds:
        sd = root / f"seed_{s}"
        files: dict = {}
        rng_b, rng_a, rng_p = (np.random.default_rng([s, k]) for k in (0, 1, 2))

        bidx = split_by_groups(benign["group_id"].to_numpy(), C.BENIGN_SPLIT, rng_b)
        ben = {k: benign.iloc[v].reset_index(drop=True) for k, v in bidx.items()}
        for k, df in ben.items():
            write(df, sd / f"benign_{k}.parquet", files, root)

        pa = split_attacks(attack, C.PROTOCOL_A_SHARES, rng_a)
        for k, df in pa.items():
            write(df, sd / "protocol_a" / f"attack_{k}.parquet", files, root)
        pb = split_attacks(attack, C.PROTOCOL_B_SHARES, rng_p)
        for k, df in pb.items():
            write(df, sd / "protocol_b" / f"attack_{k}.parquet", files, root)

        folds = {}
        for g, labs in C.FOLD_GROUPS.items():
            tr = int((~pa["train"]["label"].isin(labs)).sum())
            va = int((~pa["val"]["label"].isin(labs)).sum())
            folds[g] = {"held_out_labels": labs,
                        "train": {"benign": len(ben["train"]), "attack": tr},
                        "val": {"benign": len(ben["val"]), "attack": va},
                        "test": {"benign": len(ben["test"]), "attack": int(group_size[g])}}
        fp = sd / "protocol_a" / "folds.json"
        fp.write_text(json.dumps(folds, indent=2), encoding="utf-8")
        files[fp.relative_to(root).as_posix()] = {"sha256": sha256(fp)}

        checks = {
            "benign_groups_shared_train_val": shared_groups(ben["train"], ben["val"]),
            "benign_groups_shared_train_test": shared_groups(ben["train"], ben["test"]),
            "benign_groups_shared_val_test": shared_groups(ben["val"], ben["test"]),
            "protocol_a_groups_shared_train_val_same_label": int(sum(
                shared_groups(pa["train"][pa["train"]["label"] == l], pa["val"][pa["val"]["label"] == l])
                for l in C.ATTACK_LABELS)),
            "protocol_b_groups_shared_train_test_same_label": int(sum(
                shared_groups(pb["train"][pb["train"]["label"] == l], pb["test"][pb["test"]["label"] == l])
                for l in C.ATTACK_LABELS)),
            # kept by design, reported only: attack vectors that also occur in a benign split
            "protocol_a_attack_train_rows_identical_to_benign_test": int(
                np.isin(pa["train"]["group_id"], ben["test"]["group_id"]).sum()),
        }
        bad = {k: v for k, v in checks.items()
               if k.startswith(("benign_groups", "protocol_a_groups", "protocol_b_groups")) and v}
        if bad:
            raise RuntimeError(f"seed {s}: groups shared across splits: {bad}")

        manifest["seeds"][str(s)] = {
            "files": files,
            "protocol_a": {k: label_counts(v) for k, v in pa.items()},
            "protocol_b": {k: label_counts(v) for k, v in pb.items()},
            "checks": checks,
        }
        print(f"seed {s}: benign {[len(v) for v in ben.values()]}, A {[len(v) for v in pa.values()]}, "
              f"B {[len(v) for v in pb.values()]}", flush=True)

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
