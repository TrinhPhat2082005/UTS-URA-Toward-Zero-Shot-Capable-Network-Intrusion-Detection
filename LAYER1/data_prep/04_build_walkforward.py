"""Step 4: the three walk-forward benign sets (Table 3) and splits.json.

Each set is train (two capture days), validation (the next day, sets the alert threshold) and test (later days).
Flows are sampled uniformly from all clean benign flows of each day; duplicates are kept. A flow's timestamp must fall
on its own capture day (00:00 to 06:00 of the next day), and the three parts must be ordered in time.
Sizes: 560,000 train, 70,000 validation, 100,000 test per test day.

  -> <ZETA_WF_DATA>/<B1|B2|B3>/benign_{train,val,test}.parquet, meta.json; <ZETA_WF_DATA>/splits.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import dataset_config as C  # noqa: E402
import zeta_paths as Z      # noqa: E402

PARTS = ("train", "val", "test")


def need(s, part):
    return {"train": C.N_TRAIN, "val": C.N_VAL, "test": C.N_TEST_DAY * len(C.BENIGN_SETS[s]["test"])}[part]


def sample_days(rng):
    """One pass over the zip; returns {(set, part): [frames]} with about 10% more rows than needed."""
    counts = pd.read_csv(Z.out_dir("data_prep") / "label_counts_by_day.csv")
    n_benign = counts[counts["Label"] == C.BENIGN_LABEL].groupby("day")["n"].sum()
    by_day = {}
    for s, spec in C.BENIGN_SETS.items():
        for part, days in spec.items():
            total = sum(n_benign[C.DAYS[d]] for d in days)
            for d in days:
                by_day.setdefault(C.DAYS[d], []).append((s, part, min(1.0, need(s, part) * 1.10 / total)))
    frames = {(s, p): [] for s in C.BENIGN_SETS for p in PARTS}
    report = {"read_benign": 0, "dropped_off_day_timestamp": 0, "dropped_nan_inf": 0}
    zf = zipfile.ZipFile(Z.RAW_ZIP)
    for name in sorted(zf.namelist()):
        day = name.removesuffix(".csv")
        if day not in by_day:
            continue
        d0 = pd.Timestamp(pd.to_datetime(day.split("-", 1)[1], format="%d-%m-%Y").date())
        with zf.open(name) as fh:
            for ch in pd.read_csv(fh, chunksize=500_000, low_memory=False,
                                  usecols=C.S0 + [C.LABEL_COL, C.ATTEMPTED_COL, "Timestamp"]):
                ch = ch[(ch[C.LABEL_COL] == C.BENIGN_LABEL) & (ch[C.ATTEMPTED_COL] == -1)]
                report["read_benign"] += len(ch)
                ts = pd.to_datetime(ch["Timestamp"], format="ISO8601", errors="coerce")
                on_day = ((ts >= d0) & (ts < d0 + pd.Timedelta(hours=30))).to_numpy()
                report["dropped_off_day_timestamp"] += int((~on_day).sum())
                ch = ch[on_day]
                feat = ch[C.S0].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                bad = feat.isna().any(axis=1).to_numpy()
                report["dropped_nan_inf"] += int(bad.sum())
                ch, feat = ch.loc[~bad], feat.loc[~bad].astype(np.float32)
                for s, part, rate in by_day[day]:
                    keep = rng.random(len(ch)) < rate
                    f = feat[keep].reset_index(drop=True)
                    f["label"] = C.BENIGN_LABEL
                    f["group_id"] = hash_pandas_object(f[C.S0], index=False).to_numpy(dtype=np.uint64)
                    f["day"] = day
                    f["Timestamp"] = ch.loc[keep, "Timestamp"].astype(str).to_numpy()
                    frames[(s, part)].append(f)
        print("done", day, flush=True)
    return frames, report


def trim(s, part, df, rng):
    if part == "test":                                   # exactly N_TEST_DAY flows per test day
        df = pd.concat([g.iloc[np.sort(rng.choice(len(g), C.N_TEST_DAY, replace=False))] for _, g in df.groupby("day")],
                       ignore_index=True)
    else:
        df = df.iloc[np.sort(rng.choice(len(df), need(s, part), replace=False))].reset_index(drop=True)
    return df.sort_values("Timestamp", kind="stable").reset_index(drop=True)


def write_splits_json(info):
    folds = {f: {"members": C.PATTERN_FOLDS.get(f, [f])} for f in C.CAMPAIGNS}
    for v in folds.values():
        v["held_out_labels"] = [lab for g in v["members"] for lab in C.FOLD_GROUPS[g]]
    md5 = {p.relative_to(Z.WF_DATA).as_posix(): hashlib.md5(p.read_bytes()).hexdigest()
           for p in sorted(Z.WF_DATA.rglob("*.parquet"))}
    (Z.WF_DATA / "splits.json").write_text(json.dumps({
        "source": "CSE-CIC-IDS2018 corrected release (Liu et al., IEEE CNS 2022), "
                  "https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html",
        "feature_sets": C.FEATURE_SETS, "folds": folds, "fold_order": C.CAMPAIGNS,
        "benign_sets": {s: {p: {"days": list(i[p]["day_counts"]), "rows": i[p]["rows"]} for p in PARTS}
                        for s, i in info.items()},
        "model_seeds": [0, 1, 2], "md5": md5}, indent=1), encoding="utf-8")


def main():
    rng = np.random.default_rng(0)
    frames, report = sample_days(rng)
    info = {}
    for s in C.BENIGN_SETS:
        out = Z.WF_DATA / s
        out.mkdir(parents=True, exist_ok=True)
        df = {p: trim(s, p, pd.concat(frames[(s, p)], ignore_index=True), rng) for p in PARTS}
        ts = {p: pd.to_datetime(df[p]["Timestamp"], format="ISO8601") for p in PARTS}
        if not (ts["train"].max() < ts["val"].min() and ts["val"].max() < ts["test"].min()):
            raise RuntimeError(f"{s}: parts are not ordered in time")
        info[s] = {p: {"rows": len(df[p]), "ts_min": str(ts[p].min()), "ts_max": str(ts[p].max()),
                       "day_counts": df[p]["day"].value_counts().to_dict()} for p in PARTS}
        for p in PARTS:
            df[p].to_parquet(out / f"benign_{p}.parquet", index=False)
        (out / "meta.json").write_text(json.dumps({"set": s, "info": info[s], "report": report}, indent=1), encoding="utf-8")
    write_splits_json(info)
    print(json.dumps({"report": report, "sets": info}, indent=1))


if __name__ == "__main__":
    main()
