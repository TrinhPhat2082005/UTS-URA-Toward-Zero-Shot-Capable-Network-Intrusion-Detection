"""
Do do tre tren checkpoint walk-forward da luu (khong train). Moi tap lanh tinh mot tien trinh:

    UTS_WS=<workspace> python experiments/latency_wf.py --set B1            # XGBoost, RF: 3 seed x 7 fold
    UTS_WS=<workspace> python experiments/latency_wf.py --set B1 --pipeline # AE-XGBoost (B1, P1, seed 0): diem, TreeSHAP, tra R

Cung quy tac voi wf2018_baseline_kit/code/wf_data.py::measure_latency: mot luong moi lan goi (gom ca chuan hoa),
time.perf_counter, 20 lan khoi dong + 300 lan do tren cac luong co dinh lay ngau nhien tu phan kiem dinh, gioi han 4 luong CPU.
Ket qua: LAYER2/output/latency_wf/<set>.json (moi dong: model, seed, fold, median, p95, mean).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "rq4_vlm"))
import wf_setup as W                                   # noqa: E402
from experiments import paths                          # noqa: E402

THREADS = 4
MODELS = ["xgb_wf", "rf_wf"]


def measure_latency(score_fn, X, warmup=20, n=300, seed=0):
    """Ban sao cua wf_data.measure_latency (bo kit cua nhom), tra ve ms."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), warmup + n, replace=len(X) < warmup + n)
    for i in idx[:warmup]:
        score_fn(X[i:i + 1])
    t = np.empty(n)
    for k, i in enumerate(idx[warmup:]):
        t0 = time.perf_counter()
        score_fn(X[i:i + 1])
        t[k] = (time.perf_counter() - t0) * 1e3
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "mean_ms": float(t.mean())}


def baselines(set_name, seeds):
    import joblib
    import xgboost as xgb
    import data
    import encoders
    from common import model_dir
    rows = []
    for seed in seeds:
        scaler = encoders.get_scaler(seed, W.FS)
        for fold in W.FOLDS:
            Xv = data.fold_a(seed, fold, W.FS, include_test=False)["val"].X
            for model in MODELS:
                md = model_dir(model, W.FS, seed, fold)
                if model == "rf_wf":
                    est = joblib.load(md / "model.joblib")
                    est.n_jobs = THREADS
                    fn = lambda x, e=est: e.predict_proba(scaler(x))[:, 1]          # noqa: E731
                else:
                    bst = xgb.Booster()
                    bst.load_model(str(md / W.MODEL_FILE))          # model_nocut.ubj (bang RQ1 dung ban khong cat)
                    bst.set_param({"nthread": THREADS})
                    fn = lambda x, b=bst: b.predict(xgb.DMatrix(scaler(x)))         # noqa: E731
                r = {"model": model, "set": set_name, "seed": seed, "fold": fold, **measure_latency(fn, Xv, seed=seed)}
                rows.append(r)
                print(f"{model:8s} {set_name} seed {seed} {fold:14s} median {r['median_ms']:.3f} ms  p95 {r['p95_ms']:.3f}",
                      flush=True)
                del fn
            data.clear_cache()
    return rows


def pipeline(set_name):
    """Duong phat hien cua RQ3: (a) diem p(x) gom chuan hoa + AE + XGBoost, (b) them TreeSHAP chinh xac, (c) tra R."""
    import torch
    torch.set_num_threads(THREADS)
    import data
    fold = W.RUN_FOLDS[0]
    eng = W.WFEngine(fold, set_name)
    eng.bst.set_param({"nthread": THREADS})
    store = W.load_store(fold, set_name, feature_names=eng.feature_names)
    Xv = data.fold_a(W.SEED, fold, W.FS, include_test=False)["val"].X
    Q = eng.shap_values(eng.build_input(Xv[np.random.default_rng(1).choice(len(Xv), 400, replace=False)]))
    out = []
    for name, fn, X in (
            ("score", lambda x: eng.model.predict_proba(eng.build_input(x)), Xv),
            ("score+treeshap", lambda x: eng.shap_values(eng.build_input(x)), Xv),
            ("lookup_R", lambda q: store.lookup(q[0]), Q)):
        r = {"model": W.MODEL, "set": set_name, "seed": W.SEED, "fold": fold, "step": name, "n_R": len(store),
             **measure_latency(fn, X)}
        out.append(r)
        print(f"{name:15s} median {r['median_ms']:.3f} ms  p95 {r['p95_ms']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["B1", "B2", "B3"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pipeline", action="store_true")
    a = ap.parse_args()
    W.use_layer1_improved(a.set)
    rows = pipeline(a.set) if a.pipeline else baselines(a.set, a.seeds)
    out = paths.OUT / "latency_wf"
    out.mkdir(parents=True, exist_ok=True)
    f = out / (f"{a.set}_pipeline.json" if a.pipeline else f"{a.set}.json")
    import platform
    f.write_text(json.dumps({"threads": THREADS, "machine": f"{platform.processor()} | {os.cpu_count()} logical CPUs",
                             "rule": "1 flow/call, 20 warm-up + 300 calls, perf_counter", "rows": rows}, indent=1),
                 encoding="utf-8")
    print("->", f)


if __name__ == "__main__":
    main()
