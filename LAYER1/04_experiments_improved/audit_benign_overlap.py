"""Read-only comparison of random/temporal benign train-to-validation overlap.

Exact S1 overlap and marginal statistics use all rows for seeds 0--4. Seed 0
also uses exact nearest neighbours in one common train-only-scaled S1 space.
Temporarily suspends the owned tree pilot, restoring it in a finally block.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

LAYER1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAYER1 / "03_training_improved"))
from common import FEATURE_SETS
from encoders import Scaler

COLS = FEATURE_SETS["S1"]
ART = LAYER1 / "artifacts_temporal"
OUT = ART / "benign_overlap_audit"


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


@contextmanager
def paused_pilot(enabled):
    import psutil
    processes = []
    record = {"state": "not_paused", "started_at_utc": now(), "pids": []}
    try:
        status = ART / "pilot_seed0" / "status.json"
        if enabled and status.exists():
            s = json.loads(status.read_text())
            if s.get("state") == "running":
                parent = psutil.Process(s["pid"])
                if "pilot_temporal_seed.py" not in " ".join(parent.cmdline()):
                    raise RuntimeError("pilot PID identity mismatch")
                parent.suspend()
                processes.append(parent)
                for child in parent.children(recursive=True):
                    try:
                        child.suspend()
                        processes.append(child)
                    except psutil.NoSuchProcess:
                        pass
                record.update(state="paused", pids=[p.pid for p in processes])
                save(OUT / "pilot_pause.json", record)
                print(f"PILOT_PAUSED {record['pids']}", flush=True)
        yield
    finally:
        for p in reversed(processes):
            try:
                if p.is_running():
                    p.resume()
            except psutil.NoSuchProcess:
                pass
        if processes:
            record.update(state="resumed", resumed_at_utc=now())
            save(OUT / "pilot_pause.json", record)
            print("PILOT_RESUMED", flush=True)


def read_part(root, seed, split):
    frame = pd.read_parquet(root / f"seed_{seed}" / f"benign_{split}.parquet",
                            columns=COLS + ["group_id", "day"])
    x = np.array(frame[COLS].to_numpy(dtype=np.float32), copy=True, order="C")
    x[x == 0] = 0.0  # +0 and -0 are numerically the same input for the models.
    if not np.isfinite(x).all():
        raise RuntimeError("non-finite features")
    h = pd.util.hash_pandas_object(pd.DataFrame(x, columns=COLS), index=False).to_numpy(np.uint64)
    groups = frame["group_id"].to_numpy(copy=True)
    days = frame["day"].value_counts().to_dict()
    return x, h, groups, {str(k): int(v) for k, v in days.items()}


def match_rows(train, ht, val, hv):
    unique, first = np.unique(ht, return_index=True)
    pos = np.searchsorted(unique, hv)
    clipped = np.minimum(pos, len(unique) - 1)
    matches = (pos < len(unique)) & (unique[clipped] == hv)
    vi = np.flatnonzero(matches)
    if len(vi):
        # Explicit equality check for every alleged matched validation row.
        if not np.all(train[first[clipped[vi]]] == val[vi]):
            raise RuntimeError("hash collision: do not interpret hash overlap as exact overlap")
    return matches, first


def nearest_geometry(train, first, val, matches, mode, queries, scaler):
    import faiss
    from scipy.spatial.distance import cdist
    faiss.omp_set_num_threads(2)
    # Use direct squared differences rather than the norm/dot-product formula,
    # avoiding cancellation for large norms and nearly identical feature vectors.
    faiss.cvar.distance_compute_blas_threshold = 1_000_000_000
    reference = np.ascontiguousarray(scaler(train[first]))
    index = faiss.IndexFlatL2(len(COLS))
    index.add(reference)
    rng = np.random.default_rng(20261123)
    idx_all = rng.choice(len(val), min(queries, len(val)), replace=False)
    unseen = np.flatnonzero(~matches)
    idx_new = rng.choice(unseen, min(queries, len(unseen)), replace=False)
    idx_loo = rng.choice(len(reference), min(queries, len(reference)), replace=False)

    def search(q, k=1):
        q = np.ascontiguousarray(q)
        _, ids = index.search(q, k)
        diff = q.astype(np.float64) - reference[ids[:, -1]].astype(np.float64)
        return np.sqrt(np.einsum("ij,ij->i", diff, diff) / len(COLS)), ids[:, -1]

    started = time.monotonic()
    q_all = scaler(val[idx_all])
    all_d, _ = search(q_all)
    new_d, _ = search(scaler(val[idx_new])) if len(idx_new) else (np.array([]), np.array([]))
    loo_d, _ = search(reference[idx_loo], k=2)
    # Verify the index's exact-search result on 12 queries using independent float64 cdist.
    checked = np.sqrt(cdist(q_all[:12].astype(np.float64), reference.astype(np.float64),
                           metric="sqeuclidean").min(axis=1) / len(COLS))
    np.testing.assert_allclose(all_d[:12], checked, rtol=1e-5, atol=1e-7)
    radius = float(np.quantile(loo_d, .95))

    def quantiles(values):
        if not len(values):
            return None
        return {"n": len(values), "mean": float(values.mean()),
                **{f"q{p}": float(np.quantile(values, p / 100)) for p in (5, 25, 50, 75, 95, 99)}}

    info = {"mode": mode, "seed": 0, "reference_unique_S1": len(reference),
            "metric": "RMS Euclidean distance, same temporal-seed0 train-only scaler for both splits",
            "query_sampling_seed": 20261123, "val_all": quantiles(all_d), "val_nonexact": quantiles(new_d),
            "train_unique_leave_one_out": quantiles(loo_d), "train_loo_q95_radius": radius,
            "val_all_within_own_train_radius": float((all_d <= radius).mean()),
            "val_nonexact_within_own_train_radius": float((new_d <= radius).mean()) if len(new_d) else None,
            "seconds": round(time.monotonic() - started, 1), "independent_cdist_checks": 12}
    np.savez_compressed(OUT / f"nn_{mode}_seed0.npz", val_all=all_d, val_nonexact=new_d, train_loo=loo_d)
    save(OUT / f"nn_{mode}_seed0.json", info)
    print(f"NEAREST_DONE {mode}: {json.dumps(info)}", flush=True)
    return info


def analyze(mode, seed, queries, scaler):
    root = LAYER1 / ("data" if mode == "random" else "data_temporal")
    t0 = time.monotonic()
    tr, ht, gt, days_tr = read_part(root, seed, "train")
    va, hv, gv, days_va = read_part(root, seed, "val")
    matched, first = match_rows(tr, ht, va, hv)
    outside = (va < tr.min(axis=0)) | (va > tr.max(axis=0))
    feature_rows = []
    for j, col in enumerate(COLS):
        x, y = tr[:, j], va[:, j]
        ks = float(ks_2samp(x, y, method="asymp").statistic)
        edges = np.r_[-np.inf, np.unique(np.quantile(x, np.linspace(0, 1, 101))), np.inf]
        a = np.histogram(x, bins=edges)[0] / len(x)
        b = np.histogram(y, bins=edges)[0] / len(y)
        feature_rows.append({"mode": mode, "seed": seed, "feature": col, "ks_D": ks,
                             "histogram_overlap": float(np.minimum(a, b).sum()),
                             "val_outside_train_range": float(outside[:, j].mean())})
    f = pd.DataFrame(feature_rows)
    row = {"mode": mode, "seed": seed, "train_rows": len(tr), "val_rows": len(va),
           "train_unique_S1": len(first), "val_unique_S1": int(len(np.unique(hv))),
           "val_exact_S1_rows": int(matched.sum()), "val_exact_S1_fraction": float(matched.mean()),
           "val_unique_S1_covered_fraction": float(len(np.intersect1d(ht, hv)) / len(np.unique(hv))),
           "shared_original83_group_ids": int(len(np.intersect1d(gt, gv))),
           "val_original83_group_matches": int(np.isin(gv, gt).sum()),
           "val_outside_any_train_feature_range": float(outside.any(axis=1).mean()),
           "mean_feature_ks_D": float(f.ks_D.mean()), "max_feature_ks_D": float(f.ks_D.max()),
           "mean_feature_histogram_overlap": float(f.histogram_overlap.mean()),
           "train_days": days_tr, "val_days": days_va,
           "seconds_marginal": round(time.monotonic() - t0, 1)}
    save(OUT / f"overlap_{mode}_seed{seed}.json", row)
    f.to_csv(OUT / f"features_{mode}_seed{seed}.csv", index=False)
    print(f"EXACT_AND_MARGINAL {mode} seed={seed}: {json.dumps(row)}", flush=True)
    nn = nearest_geometry(tr, first, va, matched, mode, queries, scaler) if seed == 0 else None
    del tr, va, outside
    gc.collect()
    return row, f, nn


def score_diagnostics():
    from sklearn.metrics import roc_curve
    rows = []
    for model in ("xgb", "ae_xgb_mono", "svdd_xgb_mono", "rf", "lgbm"):
        for p in sorted((ART / "scores" / (model + "_pilot_fixedcfg") / "S1" / "seed_0").glob("*.npz")):
            if ".tmp." in p.name:
                continue
            with np.load(p) as z:
                vb = z["val_score"][z["val_y"] == 0]
                score, label = z["test_score"], z["test_y"]
                tau = float(np.quantile(vb, .995, method="higher"))
                fpr, tpr, _ = roc_curve(label, score, drop_intermediate=False)
                ok = fpr <= .005
                rows.append({"model": model, "fold": p.stem, "seed": 0,
                             "tau_val_0.5pct": tau, "benign_val_score_zero_fraction": float((vb == 0).mean()),
                             "benign_val_median": float(np.median(vb)),
                             "test_fpr_at_val_tau": float((score[label == 0] >= tau).mean()),
                             "zs_recall_at_val_tau": float((score[label == 1] >= tau).mean()),
                             "zs_recall_matched_test_fpr_0.5pct_interpolated": float(np.interp(.005, fpr, tpr)),
                             "zs_recall_best_deterministic_test_fpr_le_0.5pct": float(tpr[ok].max())})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "score_diagnostics_seed0.csv", index=False)
    print("SCORE_DIAGNOSTICS\n" + result.to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--nn-queries", type=int, default=2000)
    ap.add_argument("--pause-pilot", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "plan.json", {"created_at_utc": now(), "seeds": args.seeds, "nn_seed": 0,
         "nn_queries_each": args.nn_queries, "features": COLS,
         "description": "full-row exact/marginal audit; exact NN on sampled queries vs all unique S1 train",
         "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    scaler_obj = joblib.load(ART / "encoders" / "seed_0" / "S1" / "scaler" / "scaler.pkl")
    scaler = Scaler(scaler_obj["log_idx"], scaler_obj["ss"])
    rows, features, nns = [], [], []
    with paused_pilot(args.pause_pilot):
        for seed in args.seeds:
            for mode in ("random", "temporal"):
                row, f, nn = analyze(mode, seed, args.nn_queries, scaler)
                rows.append(row)
                features.append(f)
                if nn:
                    nns.append(nn)
                pd.DataFrame(rows).to_csv(OUT / "overlap_all_seeds.csv", index=False)
                pd.concat(features).to_csv(OUT / "feature_statistics.csv", index=False)
        score_diagnostics()
    save(OUT / "nearest_summary.json", nns)
    save(OUT / "status.json", {"state": "complete", "completed_at_utc": now(), "comparisons": len(rows)})
    print(f"COMPLETE {OUT}", flush=True)


if __name__ == "__main__":
    main()
