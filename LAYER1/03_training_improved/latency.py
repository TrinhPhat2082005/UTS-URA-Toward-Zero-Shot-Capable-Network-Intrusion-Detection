"""
Exact-TreeSHAP latency of an XGBoost gate and the budget cut used by tune.py / refit_tuned.py.

  tree_units(booster)       leaves L_t and max leaf depth D_t of every tree (from the text dump)
  predicted_ms(L, D, k)     SHAP_COST model of tree_configs: A + B*k + C*sum_{t<k} L_t D_t^2 / 1e6
  budget_k(booster, k_max)  largest k <= k_max whose predicted single-flow time is <= SHAP_BUDGET_MS
  measure(booster, rows)    median / p95 of single-flow pred_contribs, 1 thread, 20 warm-up + 300 calls

CLI (measures a saved model on real flows of the fold's val split; no training):
  python latency.py --model xgb_tuned --seed 1 --fold Web
  python latency.py --model xgb_p19 --seed 1 --fold Web --fit      # re-fit the cost model over tree slices
Rows: 200 benign val + 120 retained-attack val flows (seed's split), through the seed's scaler (and the
encoder of a hybrid). Results go to <ART>/latency/<model>_<fold>_seed<s>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np  # noqa: E402

import tree_configs as TC  # noqa: E402


def tree_units(booster) -> tuple[np.ndarray, np.ndarray]:
    L, D = [], []
    for t in booster.get_dump():
        leaves = [ln for ln in t.split("\n") if "leaf=" in ln]
        L.append(len(leaves))
        D.append(max(len(ln) - len(ln.lstrip("\t")) for ln in leaves))
    return np.array(L, dtype=np.int64), np.array(D, dtype=np.int64)


def predicted_ms(L: np.ndarray, D: np.ndarray, k: int | None = None) -> float:
    k = len(L) if k is None else k
    c = TC.SHAP_COST
    return float(c["A"] + c["B"] * k + c["C"] * float((L[:k] * D[:k] ** 2).sum()) / 1e6)


def budget_k(booster, k_max: int | None = None) -> dict:
    """Largest number of leading trees (<= k_max) within the SHAP budget, with its predicted cost."""
    L, D = tree_units(booster)
    k_max = len(L) if k_max is None else min(k_max, len(L))
    c = TC.SHAP_COST
    cum = c["A"] + c["B"] * np.arange(1, len(L) + 1) + c["C"] * np.cumsum(L * D ** 2) / 1e6
    ok = np.nonzero(cum[:k_max] <= TC.SHAP_BUDGET_MS)[0]
    k = int(ok[-1] + 1) if len(ok) else 1
    return {"k": k, "k_max": int(k_max), "pred_ms": round(float(cum[k - 1]), 3),
            "pred_ms_k_max": round(float(cum[k_max - 1]), 3), "leaves_mean": round(float(L[:k].mean()), 1),
            "depth_mean": round(float(D[:k].mean()), 2), "U": int((L[:k] * D[:k] ** 2).sum())}


def measure(booster, rows: np.ndarray, n_warm: int = 20, n: int = 300) -> dict:
    import xgboost as xgb
    booster.set_param({"nthread": 1})
    for i in range(n_warm):
        booster.predict(xgb.DMatrix(rows[i % len(rows)][None, :]), pred_contribs=True)
    ts = []
    for i in range(n):
        r = rows[(n_warm + i) % len(rows)][None, :]
        t0 = time.perf_counter()
        booster.predict(xgb.DMatrix(r), pred_contribs=True)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return {"median_ms": round(float(np.median(ts)), 3), "p95_ms": round(float(np.percentile(ts, 95)), 3)}


def _rows(model: str, seed: int, fold: str, fs: str) -> np.ndarray:
    import data
    import encoders
    from detectors import XGB_MODELS
    import improved_config as C
    members = getattr(C, "PATTERN_FOLDS", {}).get(fold, [fold])
    held = {lab for g in members for lab in C.FOLD_GROUPS[g]}
    bv = data.benign(seed, "val", fs).X
    av = data._seed_file(seed, "protocol_a/attack_val.parquet", fs)
    av = av[~av["label"].isin(held)][data.FEATURE_SETS[fs]].to_numpy(np.float32)
    rng = np.random.default_rng(0)
    X = np.vstack([bv[rng.choice(len(bv), 200, replace=False)], av[rng.choice(len(av), 120, replace=False)]])
    Xs = encoders.get_scaler(seed, fs)(X)
    base = model.rsplit("_", 1)[0] if model not in XGB_MODELS else model
    enc_name = XGB_MODELS.get(base, {}).get("encoder")
    if enc_name:
        enc = encoders.get_encoder(enc_name, seed, fs)
        Xs = np.concatenate([Xs, enc.features(Xs)], axis=1)
    return Xs[rng.permutation(len(Xs))].astype(np.float32)


def main():
    import xgboost as xgb
    from common import ART, ensure, model_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fold", default="Web")
    ap.add_argument("--fs", default=TC.FS)
    ap.add_argument("--fit", action="store_true", help="time tree slices and re-fit A, B, C")
    args = ap.parse_args()
    d = model_dir(args.model, args.fs, args.seed, args.fold)
    path = d / "model.ubj" if (d / "model.ubj").exists() else d / "model.json"
    bst = xgb.Booster()
    bst.load_model(str(path))
    rows = _rows(args.model, args.seed, args.fold, args.fs)
    L, D = tree_units(bst)
    out = {"model": args.model, "seed": args.seed, "fold": args.fold, "file": path.name,
           "file_MB": round(path.stat().st_size / 1e6, 2), "trees": int(len(L)),
           "leaves_mean": round(float(L.mean()), 1), "depth_mean": round(float(D.mean()), 2),
           "U": int((L * D ** 2).sum()), "pred_ms": round(predicted_ms(L, D), 3),
           "measured": measure(bst, rows), "budget_ms": TC.SHAP_BUDGET_MS}
    if args.fit:
        pts = []
        for k in sorted({25, 50, 100, 250, 500, 1000, 2000, len(L)}):
            if k <= len(L):
                m = measure(bst[0:k], rows, n_warm=10, n=150)["median_ms"]
                pts.append((k, int((L[:k] * D[:k] ** 2).sum()), m))
        P = np.array(pts, dtype=float)
        A = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1] / 1e6])
        coef = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
        out["slices"] = pts
        out["fit"] = {"A": round(float(coef[0]), 4), "B": round(float(coef[1]), 5), "C": round(float(coef[2]), 4)}
    print(json.dumps(out, indent=1))
    ensure(ART / "latency")
    (ART / "latency" / f"{args.model}_{args.fold}_seed{args.seed}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
