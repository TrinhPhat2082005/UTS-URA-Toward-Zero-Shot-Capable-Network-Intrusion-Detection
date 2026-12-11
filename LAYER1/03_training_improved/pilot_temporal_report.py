"""Check and summarize the single-seed, frozen-config temporal pilot.

No inferential confidence intervals: this is an exploratory one-seed run.
Saved checkpoint predictions are checked against committed validation scores.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import ART, SPLITS, ensure
import tree_configs as TC

MODELS = ["xgb", "ae_xgb_mono", "svdd_xgb_mono", "rf", "lgbm"]
SUFFIX = "_pilot_fixedcfg"
ALPHAS = (0.001, 0.005, 0.01)


def markdown(frame):
    """Small numeric report table without pandas' optional tabulate dependency."""
    def cell(value):
        if pd.isna(value):
            return "—"
        return f"{value:.5g}" if isinstance(value, (float, np.floating)) else str(value)
    headers = [frame.index.name or "item", *[str(c) for c in frame.columns]]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=True, name=None))
    return "\n".join(lines)


def metrics(z, alpha):
    val_s, val_y = z["val_score"], z["val_y"]
    test_s, test_y = z["test_score"], z["test_y"]
    tau = float(np.quantile(val_s[val_y == 0], 1 - alpha, method="higher"))
    return {"tau": tau, "zs_recall": float((test_s[test_y == 1] >= tau).mean()),
            "fpr_val": float((val_s[val_y == 0] >= tau).mean()),
            "fpr_test": float((test_s[test_y == 0] >= tau).mean()),
            "known_val_recall": float((val_s[val_y == 1] >= tau).mean())}


def validate(z):
    for split in ("val", "test"):
        score, y, labels = (z[f"{split}_{k}"] for k in ("score", "y", "label"))
        if not (len(score) == len(y) == len(labels)):
            raise RuntimeError(f"{split}: mismatched score/label lengths")
        if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1:
            raise RuntimeError(f"{split}: invalid probability scores")
        np.testing.assert_array_equal(y == 0, labels == "BENIGN")
        if (y == 0).sum() != 70_000:
            raise RuntimeError(f"{split}: wrong benign count")


def checkpoint_check(model, seed, fold, scores):
    import data
    import encoders
    import xgboost as xgb
    md = ART / "models" / (model + SUFFIX) / "S1" / f"seed_{seed}" / fold
    scaler = encoders.get_scaler(seed, "S1")
    raw = data.benign(seed, "val", "S1").X[:128]
    if model in ("xgb", "ae_xgb_mono", "svdd_xgb_mono"):
        from detectors import XGB_MODELS, XGBDetector
        enc_name = XGB_MODELS[model]["encoder"]
        encoder = encoders.get_encoder(enc_name, seed, "S1") if enc_name else None
        det = XGBDetector(model, scaler, encoder, seed=seed)
        inputs = det.inputs(raw)
        bst = xgb.Booster()
        bst.load_model(str(md / "model.ubj"))
        bst.set_param({"nthread": 2})
        predicted = bst.predict(xgb.DMatrix(inputs))
    elif model == "rf":
        import joblib
        est = joblib.load(md / "model.joblib")
        est.set_params(n_jobs=2)
        predicted = est.predict_proba(scaler(raw))[:, 1]
    else:
        import lightgbm as lgb
        est = lgb.Booster(model_file=str(md / "model.txt"))
        predicted = est.predict(scaler(raw), num_threads=2)
    reference = scores["val_score"][:len(raw)]
    np.testing.assert_allclose(predicted, reference, rtol=1e-5, atol=1e-7)
    return float(np.max(np.abs(predicted - reference)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-fold", help="reload and check all five checkpoints of this completed fold")
    args = ap.parse_args()
    output = ensure(ART / f"pilot_seed{args.seed}")
    test_days = pd.read_parquet(SPLITS / f"seed_{args.seed}" / "benign_test.parquet", columns=["day"])["day"].to_numpy()
    rows, daily, checks = [], [], []
    old_art = ART.parent / "artifacts_improved"
    for fold in TC.OUTER_FOLDS:
        reference = None
        for model in MODELS:
            name = model + SUFFIX
            score_path = ART / "scores" / name / "S1" / f"seed_{args.seed}" / f"{fold}.npz"
            if not score_path.exists():
                continue
            with np.load(score_path, allow_pickle=False) as archive:
                z = {k: archive[k] for k in archive.files}
            validate(z)
            if reference is None:
                reference = {k: z[k] for k in ("val_y", "val_label", "test_y", "test_label")}
            else:
                for k in reference:
                    np.testing.assert_array_equal(z[k], reference[k])
            md = ART / "models" / name / "S1" / f"seed_{args.seed}" / fold / "meta.json"
            meta = json.loads(md.read_text(encoding="utf-8"))
            if Path(meta["split_root"]).resolve() != SPLITS.resolve():
                raise RuntimeError("checkpoint is from another split")
            old = old_art / "scores" / (model + "_tuned") / "S1" / f"seed_{args.seed}" / f"{fold}.npz"
            old_metrics = {}
            if old.exists():
                with np.load(old, allow_pickle=False) as old_z:
                    old_metrics = {a: metrics(old_z, a) for a in ALPHAS}
            for alpha in ALPHAS:
                m = metrics(z, alpha)
                row = {"model": model, "seed": args.seed, "fold": fold, "alpha": alpha, **m,
                       "fit_seconds": meta["seconds"]["fit"], "score_seconds": meta["seconds"]["score"],
                       "shap_predicted_ms": meta.get("budget", {}).get("pred_ms"),
                       "random_split_zs_recall": old_metrics.get(alpha, {}).get("zs_recall"),
                       "random_split_fpr_test": old_metrics.get(alpha, {}).get("fpr_test")}
                rows.append(row)
                benign_scores = z["test_score"][z["test_y"] == 0]
                for day in np.unique(test_days):
                    mask = test_days == day
                    daily.append({"model": model, "seed": args.seed, "fold": fold, "alpha": alpha,
                                  "day": day, "n_benign": int(mask.sum()),
                                  "fpr_test_day": float((benign_scores[mask] >= m["tau"]).mean())})
            if args.verify_fold == fold:
                error = checkpoint_check(model, args.seed, fold, z)
                checks.append({"model": model, "fold": fold, "max_abs_prediction_error": error, "passed": True})
                print(f"CHECKPOINT_OK {model} {fold} max_abs_diff={error:.3g}", flush=True)
            del z
    if not rows:
        raise RuntimeError("no completed pilot score files")
    df = pd.DataFrame(rows)
    df.to_csv(output / "fold_metrics.csv", index=False)
    pd.DataFrame(daily).to_csv(output / "fpr_by_day.csv", index=False)
    if checks:
        path = output / "checkpoint_checks.json"
        previous = json.loads(path.read_text()) if path.exists() else []
        previous = [r for r in previous if r["fold"] != args.verify_fold]
        path.write_text(json.dumps(previous + checks, indent=2), encoding="utf-8")
    lines = [f"# Temporal benign pilot, seed {args.seed}", "",
             "Frozen configurations selected on the previous random-benign split. No retuning on pilot test results.",
             "New temporal scaler/AE/SVDD, same S1 and Protocol A' patterns. Single seed: descriptive results only.",
             "Known recall below is validation recall, used for early stopping; it is not an independent known-attack test.", ""]
    for alpha in ALPHAS:
        g = df[df.alpha == alpha]
        table = g.pivot(index="fold", columns="model", values="zs_recall").reindex(TC.OUTER_FOLDS)
        table = table[[m for m in MODELS if m in table.columns]]
        lines.extend([f"## Nominal FPR {alpha:.1%}", "", "Zero-shot recall by held-out pattern:", "",
                      markdown(table.round(4)), ""])
        counts = g.groupby("model").fold.nunique()
        summary = g.groupby("model")[["zs_recall", "fpr_val", "fpr_test", "known_val_recall"]].mean()
        summary["completed_folds"] = counts
        lines.extend(["Means across available folds (macro7 only when completed_folds = 7):", "",
                      markdown(summary.reindex(MODELS).round(5)), ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    primary = df[df.alpha == 0.005]
    print(primary[["fold", "model", "zs_recall", "fpr_val", "fpr_test", "known_val_recall"]].to_string(index=False), flush=True)
    # Refresh paired depth-ablation comparisons as unrestricted baseline folds finish.
    # The depth worker keeps its own outputs; this only recomputes descriptive tables.
    if args.seed == 0:
        import sys
        from common import LAYER1
        sys.path.insert(0, str(LAYER1 / "04_experiments_improved"))
        from run_rf_depth_pilot import report as depth_report
        for folder in ART.glob("rf_depth*_pilot_seed0"):
            plan = folder / "plan.json"
            if plan.exists() and (folder / "comparison.csv").exists():
                depth_report(int(json.loads(plan.read_text())["depth"]), folder)
    print(f"WROTE {output}", flush=True)


if __name__ == "__main__":
    main()
