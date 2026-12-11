"""Build chronological benign splits while copying the existing attack splits unchanged.

Outputs are separate from the original random split. Source-file day blocks follow
PLAN_BENIGN_RESPLIT.md; timestamps also have to respect the block boundaries.
Copies of an 83-feature vector cannot cross benign train/val/test.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import improved_config as C
from build_splits import sha256, shared_groups, write

DAYS = {
    "train": ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
              "Tuesday-20-02-2018", "Wednesday-21-02-2018", "Thursday-22-02-2018"],
    "val": ["Friday-23-02-2018", "Wednesday-28-02-2018"],
    "test": ["Thursday-01-03-2018", "Friday-02-03-2018"],
}
VAL_START = pd.Timestamp("2018-02-23")
TEST_START = pd.Timestamp("2018-03-01")


def choose_rows(meta: pd.DataFrame, seed: int, sizes=None):
    sizes = C.BENIGN_SPLIT if sizes is None else sizes
    ts = pd.to_datetime(meta["Timestamp"], format="ISO8601", errors="raise")
    chronological = {"train": ts < VAL_START,
                     "val": (ts >= VAL_START) & (ts < TEST_START),
                     "test": ts >= TEST_START}
    rng = np.random.default_rng(seed)
    seen = set()
    indices, info = {}, {}
    for split, days in DAYS.items():
        day_mask = meta["day"].isin(days)
        valid = day_mask & chronological[split]
        available = valid & ~meta["group_id"].isin(seen)
        candidates = np.flatnonzero(available.to_numpy())
        if len(candidates) < sizes[split]:
            raise RuntimeError(f"seed {seed}, {split}: only {len(candidates)} eligible rows")
        idx = np.sort(rng.choice(candidates, sizes[split], replace=False))
        indices[split] = idx
        seen.update(meta.iloc[idx]["group_id"].unique())
        selected_ts = ts.iloc[idx]
        info[split] = {
            "source_days": days, "source_day_rows": int(day_mask.sum()),
            "timestamp_boundary_exclusions": int((day_mask & ~chronological[split]).sum()),
            "rows_after_timestamp_filter": int(valid.sum()), "rows_after_group_filter": len(candidates),
            "rows": len(idx), "timestamp_min": str(selected_ts.min()),
            "timestamp_max": str(selected_ts.max()),
            "day_counts": {str(k): int(v) for k, v in meta.iloc[idx]["day"].value_counts().items()},
        }
    if not (info["train"]["timestamp_max"] < info["val"]["timestamp_min"]
            and info["val"]["timestamp_max"] < info["test"]["timestamp_min"]):
        raise RuntimeError("timestamp order violated")
    return indices, info


def selected_frames(path: Path, indices: dict):
    """Read full features in chunks, retaining only the selected 700K rows."""
    parts = {k: [] for k in indices}
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000):
        frame = None
        for split, rows in indices.items():
            left, right = np.searchsorted(rows, [offset, offset + batch.num_rows])
            if right > left:
                if frame is None:
                    frame = batch.to_pandas()
                selected = frame.iloc[rows[left:right] - offset].copy()
                selected["pool_row"] = rows[left:right]
                parts[split].append(selected)
        offset += batch.num_rows
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}


def copy_verified(source: Path, dest: Path):
    digest = sha256(source)
    if dest.exists():
        if sha256(dest) != digest:
            raise RuntimeError(f"existing copy differs: {dest}")
        return digest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".partial")
    shutil.copyfile(source, temp)
    if sha256(temp) != digest:
        raise RuntimeError(f"copy checksum failed: {dest}")
    temp.replace(dest)
    return digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=C.LAYER1 / "data")
    ap.add_argument("--out", type=Path, default=C.LAYER1 / "data_temporal")
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    args = ap.parse_args()
    source, root = args.source.resolve(), args.out.resolve()
    if source == root or source in root.parents or root in source.parents:
        raise RuntimeError("source and output must be separate directory trees")
    source_manifest = source / "manifest.json"
    source_sha = sha256(source_manifest)
    root.mkdir(parents=True, exist_ok=True)
    manifest_file = root / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {
        "seeds": {}, "source_manifest_sha256": source_sha,
        "benign_split_mode": "temporal", "source": str(source),
        "config": {"benign_split": C.BENIGN_SPLIT, "source_days": DAYS,
                   "val_start": str(VAL_START), "test_start": str(TEST_START),
                   "group_definition": "existing group_id: all 83 float32 features",
                   "attack_split": "byte-identical copies of the original per-seed attack splits"},
    }
    if manifest["source_manifest_sha256"] != source_sha:
        raise RuntimeError("source manifest changed since this build started")
    meta = pd.read_parquet(source / "pools" / "benign_pool.parquet",
                           columns=["day", "group_id", "Timestamp"])
    manifest["pools"] = {}
    for name in ("benign_pool.parquet", "attack_all.parquet", "data_report.json"):
        manifest["pools"][name] = {"sha256": copy_verified(source / "pools" / name, root / "pools" / name)}
    for seed in args.seeds:
        if str(seed) in manifest["seeds"]:
            for rel, record in manifest["seeds"][str(seed)]["files"].items():
                if sha256(root / rel) != record["sha256"]:
                    raise RuntimeError(f"existing split changed: {rel}")
            print(f"seed {seed}: verified completed split", flush=True)
            continue
        indices, info = choose_rows(meta, seed)
        ben = selected_frames(source / "pools" / "benign_pool.parquet", indices)
        checks = {f"benign_groups_shared_{a}_{b}": shared_groups(ben[a], ben[b])
                  for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
        if any(checks.values()):
            raise RuntimeError(f"overlapping benign groups: {checks}")
        files = {}
        sd = root / f"seed_{seed}"
        for split, frame in ben.items():
            if len(frame) != C.BENIGN_SPLIT[split] or set(frame["label"]) != {C.BENIGN_LABEL}:
                raise RuntimeError(f"invalid benign {split}")
            write(frame, sd / f"benign_{split}.parquet", files, root)
        for protocol in ("protocol_a", "protocol_b"):
            for old in sorted((source / f"seed_{seed}" / protocol).iterdir()):
                if old.suffix not in (".parquet", ".json"):
                    continue
                dest = sd / protocol / old.name
                digest = copy_verified(old, dest)
                files[dest.relative_to(root).as_posix()] = {"sha256": digest, "source_copy": True}
        manifest["seeds"][str(seed)] = {"files": files, "benign": info, "checks": checks}
        manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        temp = manifest_file.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temp.replace(manifest_file)
        print(f"seed {seed}: sizes {[len(ben[k]) for k in DAYS]}, checks {checks}", flush=True)
        print(json.dumps(info), flush=True)
        del ben, indices
        gc.collect()
    print(f"COMPLETE {manifest_file}", flush=True)


if __name__ == "__main__":
    main()
