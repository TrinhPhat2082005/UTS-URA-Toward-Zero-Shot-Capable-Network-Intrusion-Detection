"""
Fast Layer 1 baselines on the improved splits (Protocol A). Same splits, same input (signed log +
StandardScaler of encoders.get_scaler) and same score-file format as run.py, so
LAYER1/04_experiments_improved/evaluate.py reads them with --models.

  rf       RandomForest, 200 trees, min_samples_leaf 2, sqrt features, class_weight balanced_subsample
           (settings of the original-release baseline 03_training/baselines/train_random_forest.py)
  linsvm   LinearSVC, C = 1, class_weight balanced, dual = False (as train_svm_only.py); score = margin
  lgbm     LightGBM, 500 trees, lr 0.03, 63 leaves (~ depth 6), subsample 0.8, colsample 0.7,
           scale_pos_weight = (#benign/#attack)/2: the same budget as the XGBoost gate, no early stopping
  iforest  IsolationForest on benign_train only (one-class), 200 trees; score = -score_samples
           (fit once per (seed, feature set), the same for the 10 folds)

Higher score = attack for every model. Models are not saved (only scores + meta.json).

  python baselines.py --models rf linsvm lgbm iforest --fs S0 S1 --seeds 0
"""
from __future__ import annotations

import argparse
import gc
import time

import numpy as np

import data
import encoders
from common import FOLDS, environment, ensure, model_dir, score_file, set_seed, write_json

# --- original (before the AE + RF test, 2026-11-21): BASELINES = ["rf", "linsvm", "lgbm", "iforest"]
# ae_rf_mono: the rf settings unchanged, input = scaler(X) + AE latent (free) + AE reconstruction error with
# monotonic_cst +1, i.e. the ae_xgb_mono input with RandomForest as the classifier (AE cached, not retrained)
# --- before the monotone/latent ablation (2026-11-21):
# BASELINES = ["rf", "linsvm", "lgbm", "iforest", "ae_rf_mono"]
# ENCODER_OF = {"ae_rf_mono": "ae"}
# ablation of ae_rf_mono: ae_rf = same input without monotonic_cst; ae_err_rf_mono = latent dropped,
# only the reconstruction error (monotone +1) is added (as ae_err_xgb_mono)
# rf_d6 (2026-11-21): common tree-capacity rule for the baselines -- every tree model limited to depth 6,
# the depth of the XGBoost gate (LightGBM: 63 leaves ~ depth 6). Everything else as rf.
BASELINES = ["rf", "linsvm", "lgbm", "iforest", "ae_rf_mono", "ae_rf", "ae_err_rf_mono", "rf_d6"]
ENCODER_OF = {"ae_rf_mono": "ae", "ae_rf": "ae", "ae_err_rf_mono": "ae"}
RF_FAMILY = ("rf", "ae_rf_mono", "ae_rf", "ae_err_rf_mono", "rf_d6")
RF_MAX_DEPTH = {"rf_d6": 6}                      # absent = unlimited (max_depth=None)
MONOTONE = {"ae_rf_mono", "ae_err_rf_mono"}
NO_LATENT = {"ae_err_rf_mono"}


# --- original signature: def make(name: str, seed: int, y: np.ndarray):
def make(name: str, seed: int, y: np.ndarray, monotonic_cst=None):
    if name in RF_FAMILY:
        from sklearn.ensemble import RandomForestClassifier
        # --- original: max_depth=None for every RF variant
        return RandomForestClassifier(n_estimators=200, max_depth=RF_MAX_DEPTH.get(name), min_samples_leaf=2, max_features="sqrt",
                                      class_weight="balanced_subsample", bootstrap=True, n_jobs=12, random_state=seed,
                                      monotonic_cst=monotonic_cst)
    if name == "linsvm":
        from sklearn.svm import LinearSVC
        return LinearSVC(C=1.0, class_weight="balanced", dual=False, max_iter=5000, random_state=seed)
    if name == "lgbm":
        import lightgbm as lgb
        scale_pos = float((y == 0).sum()) / float((y == 1).sum()) / 2.0
        return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.7, reg_lambda=2.0, reg_alpha=0.1, min_child_samples=20,
                                  scale_pos_weight=scale_pos, n_jobs=12, random_state=seed, verbose=-1)
    if name == "iforest":
        from sklearn.ensemble import IsolationForest
        return IsolationForest(n_estimators=200, max_samples=256, n_jobs=12, random_state=seed)
    raise ValueError(name)


def score(name: str, model, Xs: np.ndarray, batch: int = 500_000) -> np.ndarray:
    out = []
    for i in range(0, len(Xs), batch):
        xb = Xs[i:i + batch]
        if name in RF_FAMILY or name == "lgbm":
            out.append(model.predict_proba(xb)[:, 1])
        elif name == "linsvm":
            out.append(model.decision_function(xb))
        else:                                   # iforest: lower score_samples = more abnormal
            out.append(-model.score_samples(xb))
    return np.concatenate(out).astype(np.float32)


# --- before the latent ablation:
# def with_encoder(enc, Xs: np.ndarray, batch: int = 200_000) -> np.ndarray:
#     out = [np.concatenate([Xs[i:i + batch], enc.features(Xs[i:i + batch])], axis=1) for i in range(0, len(Xs), batch)]
#     return np.concatenate(out).astype(np.float32)
def with_encoder(enc, Xs: np.ndarray, batch: int = 200_000, latent: bool = True) -> np.ndarray:
    """[scaled features | encoder features (free columns, then monotone columns)], as XGBDetector.inputs;
    latent=False drops the free (latent) columns."""
    def feats(xb):
        F = enc.features(xb)
        return F if latent else F[:, enc.n_free:]
    out = [np.concatenate([Xs[i:i + batch], feats(Xs[i:i + batch])], axis=1) for i in range(0, len(Xs), batch)]
    return np.concatenate(out).astype(np.float32)


def run_seed_fs(names, fs: str, seed: int, folds, force: bool):
    scaler = encoders.get_scaler(seed, fs)
    encs = {e: encoders.get_encoder(e, seed, fs) for e in {ENCODER_OF[n] for n in names if n in ENCODER_OF}}
    one_class = {}                              # benign-only models, shared by the folds of this seed
    for fold in folds:
        todo = [n for n in names if force or not score_file(n, fs, seed, fold).exists()]
        if not todo:
            continue
        t0 = time.perf_counter()
        parts = data.fold_a(seed, fold, fs)
        Xtr, Xva, Xte = scaler(parts["train"].X), scaler(parts["val"].X), scaler(parts["test"].X)
        t_load = time.perf_counter() - t0
        for name in todo:
            set_seed(seed)
            t1 = time.perf_counter()
            if name == "iforest":
                if name not in one_class:
                    one_class[name] = make(name, seed, None).fit(Xtr[parts["train"].y == 0])
                model = one_class[name]
                Ava, Ate = Xva, Xte
            elif name in ENCODER_OF:
                enc = encs[ENCODER_OF[name]]
                lat = name not in NO_LATENT
                # --- before the ablation: Atr, Ava, Ate = with_encoder(enc, Xtr), with_encoder(enc, Xva), with_encoder(enc, Xte)
                Atr, Ava, Ate = (with_encoder(enc, Xtr, latent=lat), with_encoder(enc, Xva, latent=lat),
                                 with_encoder(enc, Xte, latent=lat))
                # --- before the ablation: cst = [0] * Xtr.shape[1] + [0] * enc.n_free + [1] * enc.n_mono
                cst = [0] * Xtr.shape[1] + [0] * (enc.n_free if lat else 0) + [1] * enc.n_mono
                assert len(cst) == Atr.shape[1], (len(cst), Atr.shape)
                if name not in MONOTONE:
                    cst = None
                model = make(name, seed, parts["train"].y, monotonic_cst=cst).fit(Atr, parts["train"].y)
                del Atr
            else:
                model = make(name, seed, parts["train"].y).fit(Xtr, parts["train"].y)
                Ava, Ate = Xva, Xte
            t_fit = time.perf_counter() - t1
            t2 = time.perf_counter()
            # --- original: val_s, test_s = score(name, model, Xva), score(name, model, Xte)
            val_s, test_s = score(name, model, Ava), score(name, model, Ate)
            t_score = time.perf_counter() - t2
            md = ensure(model_dir(name, fs, seed, fold))
            write_json(md / "meta.json", {
                "model": name, "feature_set": fs, "seed": seed, "fold": fold,
                "rows": {k: len(v) for k, v in parts.items()},
                "attack_rows": {k: int(v.y.sum()) for k, v in parts.items()},
                "seconds": {"load": round(t_load, 1), "fit": round(t_fit, 1), "score": round(t_score, 1)},
                "params": {k: str(v) for k, v in model.get_params().items()}, "platform": environment(),
            })
            out = score_file(name, fs, seed, fold)
            ensure(out.parent)
            tmp = out.with_name(out.stem + ".tmp.npz")
            np.savez_compressed(tmp, val_score=val_s, val_y=parts["val"].y, val_label=parts["val"].label.astype(str),
                                test_score=test_s, test_y=parts["test"].y, test_label=parts["test"].label.astype(str))
            tmp.replace(out)
            print(f"  {name:8s} {fs} seed {seed} {fold:12s} fit {t_fit:6.1f}s  score {t_score:5.1f}s", flush=True)
            if name != "iforest":
                del model
            gc.collect()
        del parts, Xtr, Xva, Xte
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=BASELINES, choices=BASELINES)
    ap.add_argument("--fs", nargs="+", default=["S1"], choices=["S0", "S1", "S2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", nargs="+", default=FOLDS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for seed in args.seeds:
        for fs in args.fs:
            run_seed_fs(args.models, fs, seed, args.folds, args.force)
        data.clear_cache()
        gc.collect()


if __name__ == "__main__":
    main()
