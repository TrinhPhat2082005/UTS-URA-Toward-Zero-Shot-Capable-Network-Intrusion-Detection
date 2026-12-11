"""
Refit the tuned tree models on the full data of each Protocol A' fold and write their scores.
Configurations: <ART>/tuning/S1/seed_0/<fold>/best.json (tune.py). The hybrids inherit the XGBoost choice.

  model            family  input                                         budget
  xgb_tuned        xgb     scaler(X)                                     exact-TreeSHAP cut (latency.budget_k)
  ae_xgb_mono_tuned   xgb  scaler(X) + AE latent + recon error (mono +1)  same cut
  svdd_xgb_mono_tuned xgb  scaler(X) + SVDD distances + d_min (mono +1)   same cut
  rf_tuned         rf      scaler(X)                                     RF_TREES_FINAL trees
  lgbm_tuned       lgbm    scaler(X)                                     -
Boosting: early stopping (EARLY_STOP rounds, logloss) on the fold's val split (benign val + retained attacks;
the held-out campaign is never in it), then, for the gate family, the cut to the SHAP budget.
Score files use the format of run.py, so the usual evaluation reads them.

  python refit_tuned.py --seeds 1 --models xgb ae_xgb_mono svdd_xgb_mono rf lgbm
  python refit_tuned.py --report --seeds 1        # table vs the old-config and p19 references
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np

import data
import encoders
import latency
import tree_configs as TC
from common import SPLITS, ensure, environment, model_dir, score_file, set_seed, write_json
from detectors import XGBDetector
from tune import tuning_dir, zs_metrics

MODELS = ["xgb", "ae_xgb_mono", "svdd_xgb_mono", "rf", "lgbm"]
SUFFIX = "_tuned"


def best_cfg(fold: str, family: str, config_root: Path | None = None) -> tuple[dict, str]:
    """Per-fold choice if the fold was tuned, else the consensus of the tuned folds (tune.py --consensus)."""
    p = (config_root / fold if config_root is not None else tuning_dir(fold)) / "best.json"
    if p.exists():
        b = json.loads(p.read_text())
        if family in b:
            return b[family]["cfg"], str(p)
    c = (config_root if config_root is not None else tuning_dir(fold).parent) / "consensus.json"
    cons = json.loads(c.read_text())
    if family not in cons["cfg"]:
        raise RuntimeError(f"{fold}: not tuned and no consensus for {family}")
    return cons["cfg"][family], str(c)


def _batches(X, fn, batch=None):
    batch = batch or int(os.environ.get("UTS_L1I_BATCH_ROWS", "500000"))
    return np.concatenate([fn(X[i:i + batch]) for i in range(0, len(X), batch)]).astype(np.float32)


def _test_scores(parts, seed, fold, fs, predictors):
    """Score multiple tree slices in one streaming pass; labels retain original test order."""
    batches = [parts["test"]] if "test" in parts else data.iter_test_a(
        seed, fold, fs, int(os.environ.get("UTS_L1I_BATCH_ROWS", "100000")))
    scores = [[] for _ in predictors]
    ys, labels = [], []
    for part in batches:
        for out, fn in zip(scores, predictors):
            out.append(_batches(part.X, fn))
        ys.append(part.y)
        labels.append(part.label.astype(str))
    return [np.concatenate(v) for v in scores], np.concatenate(ys), np.concatenate(labels)


def run_one(model: str, seed: int, fold: str, fs: str, force: bool,
            suffix: str = SUFFIX, config_root: Path | None = None):
    name = model + suffix
    out = score_file(name, fs, seed, fold)
    if out.exists() and not force:
        print(f"  skip {name} seed {seed} {fold}")
        return
    family = TC.INHERITS.get(model, model)
    cfg, cfg_source = best_cfg(fold, family, config_root)
    set_seed(seed)
    t0 = time.perf_counter()
    parts = data.fold_a(seed, fold, fs, include_test=os.environ.get("UTS_L1I_STREAM_TEST") != "1")
    scaler = encoders.get_scaler(seed, fs)
    tr, va = parts["train"], parts["val"]
    t_load = time.perf_counter() - t0
    info = {}
    t1 = time.perf_counter()
    if family == "xgb":
        from detectors import XGB_MODELS
        enc = encoders.get_encoder(XGB_MODELS[model]["encoder"], seed, fs) if XGB_MODELS[model]["encoder"] else None
        det = XGBDetector(model, scaler, enc, seed=seed)
        det.n_base = tr.X.shape[1]
        Atr, Ava = det.inputs(tr.X), det.inputs(va.X)
        mono = det.monotone()
        est = TC.make_model("xgb", cfg, seed, tr.y, Atr.shape[1], final=True, monotone=mono)
        est.fit(Atr, tr.y, eval_set=[(Ava, va.y)], verbose=False)
        del Atr
        k_es = int(est.best_iteration) + 1
        bud = latency.budget_k(est.get_booster(), k_es)
        k = bud["k"]
        t_fit = time.perf_counter() - t1
        t2 = time.perf_counter()
        val_s = est.predict_proba(Ava, iteration_range=(0, k))[:, 1].astype(np.float32)
        predictors = [lambda xb: est.predict_proba(det.inputs(xb), iteration_range=(0, k))[:, 1]]
        if k < k_es:
            predictors.append(lambda xb: est.predict_proba(det.inputs(xb), iteration_range=(0, k_es))[:, 1])
        test_scores, test_y, test_label = _test_scores(parts, seed, fold, fs, predictors)
        test_s = test_scores[0]
        md = ensure(model_dir(name, fs, seed, fold))
        est.get_booster()[0:k].save_model(str(md / "model.ubj"))
        est.get_booster()[0:k_es].save_model(str(md / "model_nocut.ubj"))
        info = {"k_early_stop": k_es, "budget": bud, "n_inputs": int(est.n_features_in_),
                "n_monotone": int(sum(mono)) if mono else 0}
        # reference row without the SHAP-budget cut (all k_es trees): separates "algorithm" from "latency limit"
        if k < k_es:
            nc_val = est.predict_proba(Ava, iteration_range=(0, k_es))[:, 1].astype(np.float32)
            nc_test = test_scores[1]
        else:
            nc_val, nc_test = val_s, test_s
        nc = score_file(name + "_nocut", fs, seed, fold)
        ensure(nc.parent)
        nc_temp = nc.with_name(nc.stem + ".tmp.npz")
        np.savez_compressed(nc_temp, val_score=nc_val, val_y=va.y, val_label=va.label.astype(str),
                            test_score=nc_test, test_y=test_y, test_label=test_label)
        nc_temp.replace(nc)
    else:
        Xtr, Xva = scaler(tr.X), scaler(va.X)
        est = TC.make_model(family, cfg, seed, tr.y, Xtr.shape[1], final=True)
        if family == "lgbm":
            import lightgbm as lgb
            est.fit(Xtr, tr.y, eval_set=[(Xva, va.y)], eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(TC.EARLY_STOP, verbose=False)])
            info = {"k_early_stop": int(est.best_iteration_ or TC.MAX_ROUNDS)}
        else:
            est.fit(Xtr, tr.y)
            info = {"leaves_mean": round(float(np.mean([t.tree_.n_leaves for t in est.estimators_])), 1),
                    "depth_mean": round(float(np.mean([t.tree_.max_depth for t in est.estimators_])), 1)}
        del Xtr
        t_fit = time.perf_counter() - t1
        t2 = time.perf_counter()
        val_s = _batches(Xva, lambda xb: est.predict_proba(xb)[:, 1])
        test_scores, test_y, test_label = _test_scores(
            parts, seed, fold, fs, [lambda xb: est.predict_proba(scaler(xb))[:, 1]])
        test_s = test_scores[0]
        md = ensure(model_dir(name, fs, seed, fold))
        if family == "rf":
            import joblib
            joblib.dump(est, md / "model.joblib", compress=3)
        else:
            est.booster_.save_model(str(md / "model.txt"))
    t_score = time.perf_counter() - t2
    write_json(md / "meta.json", {
        "model": name, "family": family, "feature_set": fs, "seed": seed, "fold": fold,
        "cfg": cfg, "cfg_source": cfg_source,
        "params": {k: str(v) for k, v in est.get_params().items()},
        "rows": {**{k: len(v) for k, v in parts.items()}, "test": len(test_y)},
        "attack_rows": {**{k: int(v.y.sum()) for k, v in parts.items()}, "test": int(test_y.sum())},
        "split_root": str(SPLITS.resolve()),
        "seconds": {"load": round(t_load, 1), "fit": round(t_fit, 1), "score": round(t_score, 1)},
        **info, "platform": environment()})
    ensure(out.parent)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, val_score=val_s, val_y=va.y, val_label=va.label.astype(str),
                        test_score=test_s, test_y=test_y, test_label=test_label)
    tmp.replace(out)
    extra = f"  k {info['budget']['k']}/{info['k_early_stop']} shap~{info['budget']['pred_ms']}ms" if family == "xgb" else ""
    print(f"  {name:20s} seed {seed} {fold:14s} {TC.cfg_id(cfg):52s} fit {t_fit:6.1f}s score {t_score:5.1f}s{extra}",
          flush=True)
    del est
    gc.collect()


def report(seeds, fs: str):
    """Zero-shot recall at 0.1 / 0.5 / 1 % per fold and macro, tuned vs references, for the given seeds."""
    refs = {"xgb": ["xgb", "xgb_p19"], "ae_xgb_mono": ["ae_xgb_mono", "ae_xgb_mono_p19"],
            "svdd_xgb_mono": ["svdd_xgb_mono", "svdd_xgb_mono_p19"], "rf": ["rf", "rf_p19"], "lgbm": ["lgbm", "lgbm_p19"]}
    folds = TC.OUTER_FOLDS
    for seed in seeds:
        print(f"\n{fs} seed {seed}: zs recall @0.5% per fold | macro7 @0.1/0.5/1% | macro6 (no P1) @0.5% | known@0.5%")
        print(f"{'model':22s}" + "".join(f"{f[:9]:>10s}" for f in folds))
        for m in MODELS:
            extra = [m + SUFFIX + "_nocut"] if m in ("xgb", "ae_xgb_mono", "svdd_xgb_mono") else []
            for name in [m + SUFFIX] + extra + refs[m]:
                cells, ms = [], []
                for f in folds:
                    p = score_file(name, fs, seed, f)
                    if not p.exists():
                        cells.append(f"{'-':>10s}")
                        continue
                    z = np.load(p)
                    vb = z["val_score"][z["val_y"] == 0]
                    r = zs_metrics(vb, z["test_score"][z["test_y"] == 1])
                    r["known"] = float((z["val_score"][z["val_y"] == 1] >= np.quantile(vb, 0.995, method="higher")).mean())
                    ms.append((f, r))
                    cells.append(f"{r['rec@0.005']:10.3f}")
                line = f"{name:22s}" + "".join(cells)
                if len(ms) == len(folds):
                    line += "  | " + " ".join(f"{np.mean([r[f'rec@{a:g}'] for _, r in ms]):.3f}" for a in TC.OBJ_ALPHAS)
                six = [r for f, r in ms if f != "P1_http_flood"]
                if len(six) == len(folds) - 1:
                    line += f"  | {np.mean([r['rec@0.005'] for r in six]):.3f}"
                if ms:
                    line += f"  | {np.mean([r['known'] for _, r in ms]):.3f}"
                print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--folds", nargs="+", default=TC.OUTER_FOLDS, choices=TC.OUTER_FOLDS)
    ap.add_argument("--fs", default=TC.FS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--config-root", type=Path, help="existing per-fold best.json root; no tuning is run")
    ap.add_argument("--suffix", default=SUFFIX, help="separate score/model names for a fixed-config pilot")
    ap.add_argument("--skip-report", action="store_true", help="write scores without repeatedly loading the report references")
    args = ap.parse_args()
    if args.report:
        report(args.seeds, args.fs)
        return
    for seed in args.seeds:
        for fold in args.folds:
            for model in args.models:
                run_one(model, seed, fold, args.fs, args.force, args.suffix, args.config_root)
            gc.collect()
        data.clear_cache()
    if not args.skip_report:
        report(args.seeds, args.fs)


if __name__ == "__main__":
    main()
