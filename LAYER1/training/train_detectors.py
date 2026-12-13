"""
Train XGBoost, Random Forest, AE-XGBoost and SVDD-XGBoost on one walk-forward benign set and write their scores.

  python train_detectors.py B1 --seeds 0 1 2 --models xgb ae_xgb svdd_xgb rf [--folds Web Bot]

Boosting stops early on the log loss of the fold's validation split (benign validation flows and retained attacks; the
withheld campaign is never in it). The scaler, autoencoder and SVDD of the (set, seed) are trained first if missing.
Cells whose score file exists are skipped unless --force is given.

Output, under <ZETA_LAYER1>/<set>/:
  models/<model>/S0/seed_<s>/<campaign>/{model.ubj | model.joblib, meta.json}
  scores/<model>/S0/seed_<s>/<campaign>.npz   val_score, val_y, val_label, test_score, test_y, test_label
                                              (test rows: benign flows first, then the withheld campaign)
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("B1", "B2", "B3"):
    os.environ["ZETA_SET"] = sys.argv[1]                # before common is imported

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data
import encoders
import tree_configs as TC
from common import C, ensure, environment, model_dir, score_file, set_seed, write_json
from detectors import ENCODER, DetectorInput

MODELS = ["xgb", "ae_xgb", "svdd_xgb", "rf"]
FS = "S0"
BATCH = int(os.environ.get("ZETA_BATCH_ROWS", "100000"))


def batched(X, fn):
    return np.concatenate([fn(X[i:i + BATCH]) for i in range(0, len(X), BATCH)]).astype(np.float32)


def run_one(model: str, seed: int, fold: str, force: bool):
    out = score_file(model, FS, seed, fold)
    if out.exists() and not force:
        print(f"  skip {model} seed {seed} {fold}")
        return
    set_seed(seed)
    parts = data.fold_a(seed, fold, FS, include_test=False)
    tr, va = parts["train"], parts["val"]
    scaler = encoders.get_scaler(seed, FS)
    md = ensure(model_dir(model, FS, seed, fold))
    t0 = time.perf_counter()
    if model == "rf":
        import joblib
        est, inputs, info = TC.make_rf(seed), scaler, {}
        est.fit(inputs(tr.X), tr.y)
        joblib.dump(est, md / "model.joblib", compress=3)
        predict = lambda A: est.predict_proba(A)[:, 1]
    else:
        enc = encoders.get_encoder(ENCODER[model], seed, FS) if ENCODER[model] else None
        inputs = DetectorInput(model, scaler, enc)
        mono = inputs.monotone(tr.X.shape[1])
        est = TC.make_xgb(seed, tr.y, mono)
        est.fit(inputs(tr.X), tr.y, eval_set=[(inputs(va.X), va.y)], verbose=False)
        k = int(est.best_iteration) + 1
        est.get_booster()[0:k].save_model(str(md / "model.ubj"))
        info = {"n_trees": k, "n_inputs": int(est.n_features_in_), "n_monotone": int(sum(mono)) if mono else 0}
        predict = lambda A: est.predict_proba(A, iteration_range=(0, k))[:, 1]
    fit_s = time.perf_counter() - t0

    val_score = predict(inputs(va.X)).astype(np.float32)
    score, y, label = [], [], []
    for part in data.iter_test_a(seed, fold, FS, BATCH):
        score.append(batched(part.X, lambda xb: predict(inputs(xb))))
        y.append(part.y)
        label.append(part.label.astype(str))
    y = np.concatenate(y)
    write_json(md / "meta.json", {
        "model": model, "feature_set": FS, "seed": seed, "fold": fold,
        "params": {k: str(v) for k, v in est.get_params().items()},
        "rows": {"train": len(tr), "val": len(va), "test": len(y)},
        "attack_rows": {"train": int(tr.y.sum()), "val": int(va.y.sum()), "test": int(y.sum())},
        "fit_s": round(fit_s, 1), **info, "platform": environment()})
    ensure(out.parent)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, val_score=val_score, val_y=va.y, val_label=va.label.astype(str),
                        test_score=np.concatenate(score), test_y=y, test_label=np.concatenate(label))
    tmp.replace(out)
    print(f"  {model:9s} seed {seed} {fold:14s} fit {fit_s:6.1f}s  {info}", flush=True)
    gc.collect()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=list(C.BENIGN_SETS))
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--folds", nargs="+", default=C.CAMPAIGNS, choices=C.CAMPAIGNS)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for seed in a.seeds:
        for fold in a.folds:
            for model in a.models:
                run_one(model, seed, fold, a.force)


if __name__ == "__main__":
    main()
