"""Frozen-threshold false-alarm stability on later benign capture days.

Uses committed score files only; no fitting, parameter selection or test-set
recalibration. The primary threshold is the existing pooled benign-validation
quantile. Single-validation-day thresholds are explicitly exploratory panels:
both validation days participated in boosting early stopping in the pilot.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

LAYER1 = Path(__file__).resolve().parents[1]
ART = LAYER1 / "artifacts_temporal"
OUT = ART / "robustness_seed0"
NAMES = {"xgb": "xgb_pilot_fixedcfg", "ae_xgb_mono": "ae_xgb_mono_pilot_fixedcfg",
         "svdd_xgb_mono": "svdd_xgb_mono_pilot_fixedcfg", "rf": "rf_pilot_fixedcfg",
         "lgbm": "lgbm_pilot_fixedcfg", "rf_depth8": "rf_depth8_fixedcfg"}
FOLDS = ["Web", "SSH", "Slowloris", "LOIC-UDP", "Bot", "Infiltration", "P1_http_flood"]
ALPHAS = (.001, .005, .01)


def table(frame):
    headers = [str(c) for c in frame.columns]
    text = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        text.append("| " + " | ".join("—" if pd.isna(v) else f"{v:.5g}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = LAYER1 / "data_temporal" / "seed_0"
    val_days = pd.read_parquet(split / "benign_val.parquet", columns=["day"])["day"].to_numpy()
    test_days = pd.read_parquet(split / "benign_test.parquet", columns=["day"])["day"].to_numpy()
    rows, daily = [], []
    for model, name in NAMES.items():
        for fold in FOLDS:
            path = ART / "scores" / name / "S1" / "seed_0" / f"{fold}.npz"
            if not path.exists():
                continue
            with np.load(path, allow_pickle=False) as z:
                vs, vy, ts, ty = (z[k] for k in ("val_score", "val_y", "test_score", "test_y"))
            vb, known, tb, held = vs[vy == 0], vs[vy == 1], ts[ty == 0], ts[ty == 1]
            if len(vb) != len(val_days) or len(tb) != len(test_days):
                raise RuntimeError(f"{model}/{fold}: benign row-order/count mismatch")
            calibrators = {"pooled_val_primary": np.ones(len(vb), dtype=bool)}
            calibrators.update({f"single_day_{day}_exploratory": val_days == day for day in np.unique(val_days)})
            for calibration, mask in calibrators.items():
                for alpha in ALPHAS:
                    tau = float(np.quantile(vb[mask], 1 - alpha, method="higher"))
                    record = {"model": model, "seed": 0, "fold": fold, "alpha": alpha,
                              "calibration": calibration, "tau": tau, "calibration_n": int(mask.sum()),
                              "calibration_fp": int((vb[mask] >= tau).sum()),
                              "calibration_fpr_ge": float((vb[mask] >= tau).mean()),
                              "calibration_fpr_strict_gt": float((vb[mask] > tau).mean()),
                              "tie_mass_at_tau": float((vb[mask] == tau).mean()),
                              "known_validation_recall": float((known >= tau).mean()),
                              "zero_shot_recall": float((held >= tau).mean()),
                              "test_fp": int((tb >= tau).sum()), "test_n": len(tb),
                              "test_fpr": float((tb >= tau).mean())}
                    future = []
                    for role, days, scores in [("validation_used_for_selection_or_calibration", val_days, vb),
                                                ("held_out_future_test", test_days, tb)]:
                        for day in np.unique(days):
                            q = days == day
                            fp = int((scores[q] >= tau).sum())
                            rate = fp / int(q.sum())
                            daily.append({"model": model, "seed": 0, "fold": fold, "alpha": alpha,
                                          "calibration": calibration, "source_capture_day": day, "role": role,
                                          "false_positives": fp, "n_benign": int(q.sum()), "fpr": rate,
                                          "fpr_over_nominal_budget": rate / alpha})
                            if role == "held_out_future_test":
                                future.append(rate)
                    record.update(worst_test_day_fpr=max(future), worst_test_day_budget_ratio=max(future)/alpha,
                                  day_to_day_fpr_range=max(future)-min(future))
                    rows.append(record)
    if not rows:
        raise RuntimeError("no committed temporal scores")
    df, days = pd.DataFrame(rows), pd.DataFrame(daily)
    df.to_csv(OUT / "frozen_threshold_metrics.csv", index=False)
    days.to_csv(OUT / "fpr_by_capture_day.csv", index=False)
    sets = [set(df[(df.model == model) & (df.calibration == "pooled_val_primary")].fold) for model in NAMES]
    common = set.intersection(*sets)
    primary = df[(df.alpha == .005) & (df.calibration == "pooled_val_primary") & df.fold.isin(common)]
    summary = primary.groupby("model").agg(completed_paired_folds=("fold", "nunique"),
        macro_zero_shot_recall=("zero_shot_recall", "mean"), mean_test_fpr=("test_fpr", "mean"),
        worst_test_day_fpr=("worst_test_day_fpr", "max"),
        largest_future_budget_ratio=("worst_test_day_budget_ratio", "max")).reset_index()
    summary.to_csv(OUT / "paired_available_folds.csv", index=False)
    primary_days = days[(days.alpha == .005) & (days.calibration == "pooled_val_primary") &
                        (days.role == "held_out_future_test") & days.fold.isin(common)].copy()
    view = primary_days.pivot(index=["fold", "model"], columns="source_capture_day", values="fpr") * 100
    view = view.reset_index()
    lines = ["# Frozen-threshold temporal robustness, seed 0", "",
             "Pilot, frozen old configurations. Descriptive evaluation only; a maximum is over the available two future capture days.",
             "Primary tau: q99.5 of all benign validation, frozen before testing. No ROC/test-FPR threshold is substituted.",
             "Known recall is validation recall; those rows participated in early stopping for boosting.",
             "FPR is not latency. Nominal calibration budget is not a guarantee under distribution shift.", "",
             f"## Paired completed patterns: {', '.join(f for f in FOLDS if f in common)}", "",
             table(summary), "", "## Future-day FPR (%), same frozen threshold", "", table(view), "",
             "## Interpretation constraints", "",
             "- Do not compare different models' macro means over different available fold sets.",
             "- Single-day calibration panels are exploratory. Both validation days were used in the pilot's model selection/early stopping.",
             "- Temporal splitting also excludes previously seen 83-feature groups; future test is a group-disjoint subset, not unfiltered traffic.",
             "- Two future days from one testbed do not establish robustness to arbitrary drift or prove overfitting.",
             "- Counts and rates are reported. There is no independent-network or pooled-over-seeds confidence interval.",
             "- Record score ties at the threshold; >= can exceed nominal calibration FPR for discrete scores."]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "status.json").write_text(json.dumps({"updated_at_utc": datetime.now(timezone.utc).isoformat(),
         "state": "complete_for_available_scores", "paired_patterns": sorted(common),
         "model_fold_pairs_available": int(df[["model", "fold"]].drop_duplicates().shape[0])}, indent=2), encoding="utf-8")
    print("PAIRED_SUMMARY\n" + summary.to_string(index=False), flush=True)
    print("FUTURE_DAY_FPR_PERCENT\n" + view.to_string(index=False), flush=True)
    print(f"WROTE {OUT}", flush=True)


if __name__ == "__main__":
    main()
