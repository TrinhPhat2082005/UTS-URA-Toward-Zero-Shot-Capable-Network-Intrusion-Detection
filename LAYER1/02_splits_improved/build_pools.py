"""
Step 1 of the improved-release splits: read the DistriNet zip once and write two pools plus a
data report. No split is made here.

  pools/attack_all.parquet    every clean attack flow (Attempted flows and FTP-BruteForce dropped)
  pools/benign_pool.parquet   BENIGN_POOL_SIZE benign flows, a uniform sample of all clean benign flows
  pools/data_report.json      counts, dropped rows, duplicate structure, attack/benign identical vectors,
                              per-column variance (to re-check the dead group), timestamp/date check

Columns of both pools: the 83 S0 features (float32), label, fold_group (attack only), group_id
(uint64 hash of the 83 float32 feature values: identical vectors share a group_id), day (source
file), Src IP, Dst IP, Timestamp (string, as in the CSV).

Rows with NaN or +-Inf in any S0 feature are dropped and counted. Duplicates are kept: the split
step keeps all copies of a vector in the same split.

  python build_pools.py                 # paths from improved_config.py / environment
  python build_pools.py --chunksize 500000
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object

import improved_config as C

N_BENIGN_EXPECTED = 59_353_486   # clean benign rows counted from the zip (label_counts_by_day.csv)


def row_hash(feat: pd.DataFrame) -> np.ndarray:
    """uint64 per row, equal for rows with equal float32 feature values."""
    return hash_pandas_object(feat, index=False).to_numpy(dtype=np.uint64)


def group_of(col: str) -> str:
    for g, lst in [("shortcut", C.SHORTCUT), ("dead", C.DEAD), ("duplicate", C.DUPLICATE),
                   ("caution", C.CAUTION), ("keep", C.KEEP)]:
        if col in lst:
            return g
    raise KeyError(col)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(C.RAW_ZIP))
    ap.add_argument("--out", default=str(C.POOLS_DIR))
    ap.add_argument("--chunksize", type=int, default=500_000)
    ap.add_argument("--pool-size", type=int, default=C.BENIGN_POOL_SIZE, help="smaller for a smoke test")
    ap.add_argument("--max-chunks", type=int, default=0, help="chunks per file, 0 = all (smoke test)")
    args = ap.parse_args()
    pool_size = args.pool_size

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(args.zip)
    names = sorted(n for n in zf.namelist() if n.endswith(".csv"))

    # sample benign at a slightly higher rate, then trim to the exact pool size (pool RNG, file order)
    rng = np.random.default_rng(C.POOL_SEED)
    p_keep = (pool_size * 1.03) / N_BENIGN_EXPECTED
    if args.max_chunks:
        p_keep = 1.0

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_zip": Path(args.zip).name,
        "rows_read": 0,
        "dropped_attempted_by_label": defaultdict(int),
        "dropped_label_prefix": defaultdict(int),
        "dropped_nan_inf_by_label": defaultdict(int),
        "unknown_labels": defaultdict(int),
        "rows_by_file_and_date": {},
    }
    attack_parts, benign_parts, benign_hashes = [], [], []
    clean_counts = defaultdict(int)
    t0 = time.perf_counter()

    for name in names:
        day = name.removesuffix(".csv")
        date_counts = defaultdict(int)
        with zf.open(name) as fh:
            for i_ch, ch in enumerate(pd.read_csv(fh, chunksize=args.chunksize, low_memory=False)):
                if args.max_chunks and i_ch >= args.max_chunks:
                    break
                report["rows_read"] += len(ch)
                for d, n in ch["Timestamp"].astype(str).str[:10].value_counts().items():
                    date_counts[d] += int(n)

                att = ch[C.ATTEMPTED_COL] != -1
                for lab, n in ch.loc[att, C.LABEL_COL].value_counts().items():
                    report["dropped_attempted_by_label"][lab] += int(n)
                ch = ch.loc[~att]
                pref = ch[C.LABEL_COL].astype(str).str.startswith(tuple(C.DROPPED_LABEL_PREFIXES))
                for lab, n in ch.loc[pref, C.LABEL_COL].value_counts().items():
                    report["dropped_label_prefix"][lab] += int(n)
                ch = ch.loc[~pref]

                known = ch[C.LABEL_COL].isin(C.ATTACK_LABELS) | (ch[C.LABEL_COL] == C.BENIGN_LABEL)
                for lab, n in ch.loc[~known, C.LABEL_COL].value_counts().items():
                    report["unknown_labels"][lab] += int(n)
                ch = ch.loc[known]

                feat = ch[C.S0].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                bad = feat.isna().any(axis=1).to_numpy()
                for lab, n in ch.loc[bad, C.LABEL_COL].value_counts().items():
                    report["dropped_nan_inf_by_label"][lab] += int(n)
                feat = feat.loc[~bad].astype(np.float32).reset_index(drop=True)
                ch = ch.loc[~bad].reset_index(drop=True)

                part = feat
                part["label"] = ch[C.LABEL_COL].to_numpy()
                part["group_id"] = row_hash(feat[C.S0])
                part["day"] = day
                for m in C.META_KEEP:
                    part[m] = ch[m].astype(str).to_numpy()
                for lab, n in part["label"].value_counts().items():
                    clean_counts[lab] += int(n)

                is_b = (part["label"] == C.BENIGN_LABEL).to_numpy()
                benign_hashes.append(part.loc[is_b, "group_id"].to_numpy())
                ben = part.loc[is_b]
                benign_parts.append(ben.loc[rng.random(len(ben)) < p_keep])
                attack_parts.append(part.loc[~is_b])
        report["rows_by_file_and_date"][day] = dict(sorted(date_counts.items()))
        print(f"{day}: done  ({time.perf_counter() - t0:.0f} s, {report['rows_read']:,} rows read)", flush=True)

    attack = pd.concat(attack_parts, ignore_index=True)
    del attack_parts
    attack["fold_group"] = attack["label"].map(C.LABEL_TO_GROUP)
    benign = pd.concat(benign_parts, ignore_index=True)
    del benign_parts
    if len(benign) < pool_size:
        raise RuntimeError(f"benign sample {len(benign):,} < pool size {pool_size:,}; raise p_keep")
    keep = np.sort(rng.choice(len(benign), pool_size, replace=False))
    benign = benign.iloc[keep].reset_index(drop=True)

    # ---- duplicate structure and attack/benign identical vectors
    all_benign_h = np.unique(np.concatenate(benign_hashes))
    del benign_hashes
    n_benign_clean = clean_counts[C.BENIGN_LABEL]
    dup = {C.BENIGN_LABEL: {"rows": n_benign_clean, "unique_vectors": int(len(all_benign_h)),
                            "unique_share": round(len(all_benign_h) / n_benign_clean, 4)}}
    ident = {}
    for lab, g in attack.groupby("label"):
        vc = g["group_id"].value_counts()
        dup[lab] = {"rows": int(len(g)), "unique_vectors": int(len(vc)),
                    "unique_share": round(len(vc) / len(g), 4),
                    "largest_vector_share": round(int(vc.iloc[0]) / len(g), 4)}
        same = np.isin(g["group_id"].to_numpy(), all_benign_h)
        ident[lab] = {"rows_identical_to_a_benign_flow": int(same.sum()), "share": round(float(same.mean()), 4)}
    del all_benign_h

    # ---- per-column variance on benign pool + all attacks, to re-check the dead group
    cols = {}
    for c in C.S0:
        v = np.concatenate([benign[c].to_numpy(), attack[c].to_numpy()])
        cols[c] = {"group": group_of(c), "std": float(np.std(v, dtype=np.float64)),
                   "zero_share": round(float(np.mean(v == 0)), 6), "n_unique": int(pd.unique(v).size)}
    dead_check = {c: cols[c] for c in C.DEAD}

    report.update({
        "clean_counts": dict(sorted(clean_counts.items())),
        "pool_sizes": {"attack_all": int(len(attack)), "benign_pool": int(len(benign))},
        "duplicates": dup,
        "attack_identical_to_benign": ident,
        "dead_group_check": dead_check,
        "columns": cols,
        "seconds": round(time.perf_counter() - t0, 1),
    })
    for k in ["dropped_attempted_by_label", "dropped_label_prefix", "dropped_nan_inf_by_label", "unknown_labels"]:
        report[k] = dict(sorted(report[k].items()))

    attack.to_parquet(out / "attack_all.parquet", index=False)
    benign.to_parquet(out / "benign_pool.parquet", index=False)
    with open(out / "data_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"attack_all {len(attack):,} rows | benign_pool {len(benign):,} rows | {report['seconds']} s")
    print("dead group (std>0, zero share):", {c: (d["std"] > 0, d["zero_share"]) for c, d in dead_check.items()})


if __name__ == "__main__":
    main()
