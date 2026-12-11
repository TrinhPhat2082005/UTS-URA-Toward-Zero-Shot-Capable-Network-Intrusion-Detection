"""Read-only synthesis of existing seed-0 scores; no fitting or test-based selection."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from evaluate_frozen_threshold_drift import table

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts_temporal"
OUT = ART / "config_decision_seed0"
FOLDS = ["Web", "SSH", "Slowloris", "LOIC-UDP", "Bot", "Infiltration", "P1_http_flood"]
VARIANTS = {"XGB": "xgb_pilot_fixedcfg", "AE-XGB": "ae_xgb_mono_pilot_fixedcfg",
            "SVDD-XGB": "svdd_xgb_mono_pilot_fixedcfg", "LightGBM": "lgbm_pilot_fixedcfg",
            "RF-deep": "rf_pilot_fixedcfg", **{f"RF-depth{d}": f"rf_depth{d}_fixedcfg" for d in [8, 12, 16, 24]},
            "RF-leaf10": "rf_minleaf10_fixedcfg", "RF-leaf100": "rf_minleaf100_fixedcfg"}


def conservative_threshold(scores, alpha):
    """Attainable >= threshold, <=floor(alpha*n) calibration exceedances, no random tie splitting.

    All comparisons must use float64, matching this nextafter boundary. This is a NEW
    proposed protocol; original pilot metrics retain their existing quantile rule.
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    if not len(s) or not np.isfinite(s).all() or not 0 <= alpha < 1:
        raise ValueError("invalid calibration scores/alpha")
    k = int(np.floor(alpha * len(s)))
    return float(np.nextafter(s[len(s) - k - 1], np.inf))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = json.loads((ART / "pilot_seed0/checkpoint_checks.json").read_text())
    verified = {(r["model"], r["fold"]) for r in checks if r.get("passed")}
    days = pd.read_parquet(ROOT / "data_temporal/seed_0/benign_test.parquet", columns=["day"])["day"].to_numpy()
    coverage, rows, sources = [], [], []
    for variant, name in VARIANTS.items():
        for fold in FOLDS:
            score = ART / "scores" / name / "S1/seed_0" / f"{fold}.npz"
            meta = ART / "models" / name / "S1/seed_0" / fold / "meta.json"
            checked = False
            if score.exists() and meta.exists():
                m = json.loads(meta.read_text())
                if name.endswith("_pilot_fixedcfg"):
                    checked = (name.removesuffix("_pilot_fixedcfg"), fold) in verified
                else:
                    checked = m.get("checkpoint_prediction_check") == "passed"
            coverage.append(dict(variant=variant, fold=fold, scores_present=score.exists(), checkpoint_verified=checked))
            if not checked:
                continue
            sources.append(dict(path=str(score), sha256=hashlib.sha256(score.read_bytes()).hexdigest()))
            with np.load(score, allow_pickle=False) as z:
                vb = z["val_score"][z["val_y"] == 0].astype(np.float64)
                tb = z["test_score"][z["test_y"] == 0].astype(np.float64)
                held = z["test_score"][z["test_y"] == 1].astype(np.float64)
            if len(tb) != len(days):
                raise RuntimeError("test benign count mismatch")
            for rule in ["pilot_quantile_higher_ge", "proposed_attainable_ge_sensitivity"]:
                tau = float(np.quantile(vb, .995, method="higher")) if rule.startswith("pilot") else conservative_threshold(vb, .005)
                cal_rate = float((vb >= tau).mean())
                if rule.startswith("proposed") and int((vb >= tau).sum()) > int(np.floor(.005 * len(vb))):
                    raise RuntimeError("conservative calibration rule violated")
                rates = [(tb[days == day] >= tau).mean() for day in np.unique(days)]
                rows.append(dict(variant=variant, fold=fold, rule=rule, threshold=tau,
                    calibration_fpr=cal_rate, test_fpr=float((tb >= tau).mean()),
                    zero_shot_recall=float((held >= tau).mean()), worst_day_fpr=float(max(rates))))
    cv = pd.DataFrame(coverage)
    df = pd.DataFrame(rows)
    cv.to_csv(OUT / "coverage_all7.csv", index=False)
    df.to_csv(OUT / "verified_fold_metrics.csv", index=False)
    sets = [set(df[df.variant == v].fold) for v in VARIANTS]
    common = set.intersection(*sets)
    paired = df[df.fold.isin(common)]
    aggregate = paired.groupby(["rule", "variant"]).agg(folds=("fold", "nunique"),
        zero_shot_recall=("zero_shot_recall", "mean"), test_fpr=("test_fpr", "mean"),
        worst_day_fpr=("worst_day_fpr", "max"),
        passing_test_folds=("test_fpr", lambda x: int((x <= .005).sum())),
        passing_all_days_folds=("worst_day_fpr", lambda x: int((x <= .005).sum()))).reset_index()
    aggregate.to_csv(OUT / "paired_summary.csv", index=False)
    original = paired[paired.rule == "pilot_quantile_higher_ge"].pivot(index="fold", columns="variant", values="zero_shot_recall")
    delta = pd.DataFrame({"AE_minus_XGB_pp": 100*(original["AE-XGB"]-original["XGB"]),
                          "SVDD_minus_XGB_pp": 100*(original["SVDD-XGB"]-original["XGB"])})
    delta.to_csv(OUT / "paired_augmentation_deltas.csv")
    primary = aggregate[aggregate.rule == "pilot_quantile_higher_ge"].drop(columns="rule").copy()
    for col in ["zero_shot_recall", "test_fpr", "worst_day_fpr"]:
        primary[col] *= 100
    availability = cv.assign(status=np.where(cv.checkpoint_verified, "verified", np.where(cv.scores_present, "UNVERIFIED", "missing"))).pivot(index="variant", columns="fold", values="status").reset_index()
    lines = ["# Configuration evidence synthesis — seed 0", "",
             f"Generated {datetime.now(timezone.utc).isoformat()}", "",
             "No fitting and no model selection. All summaries use the intersection of VERIFIED folds across every variant.",
             f"Protocol has 7 folds; this paired subset has {len(common)}: {', '.join(f for f in FOLDS if f in common)}.", "",
             "## Primary existing-protocol metrics (%)", "", table(primary), "",
             "Passing counts are descriptive TEST outcomes; they must not select the final configuration.",
             "Worst-day value is the maximum over pattern-by-capture-day cells, not an unseen-network estimate.", "",
             "## Paired augmentation deltas (percentage points)", "", table(delta.reset_index()), "",
             "Macro AE delta: " + str(float(delta.AE_minus_XGB_pp.mean())) + " pp; macro SVDD delta: " + str(float(delta.SVDD_minus_XGB_pp.mean())) + " pp.", "",
             "## Coverage (all seven folds)", "", table(availability), "",
             "Bot scores exist for the five main models, but the completed-fold reload verification failed before results were committed to checkpoint_checks.json; they are excluded here.",
             "Known validation recall is not independent test recall. Do not pool folds as independent benign samples.", "",
             "## Threshold sensitivity", "",
             "paired_summary.csv contains the original protocol and a separately labelled NEW conservative calibration rule applied to all variants.",
             "The new rule admits <=floor(alpha*n) calibration false positives using >= with float64 comparisons and no random splitting of ties.",
             "It guarantees only the empirical calibration count, not future FPR. This is sensitivity analysis, not a retrospectively chosen winner.", "",
             "## Runtime evidence", "",
             "Only the Web six-model benchmark has 20 warmups/300 measured CPU batch-1 calls. RF sweep SHAP timings use 12 calls and are diagnostic, not a common-SLA ranking.",
             "The baseline RF direct-tree aggregation (~2.17 ms full scoring) preserves model outputs and prevents attributing ~31 ms standard-API cost to depth.",
             "Exact RF SHAP (~139.90 ms median in that Web benchmark) is more expensive than the XGB variants (~4.11–5.34 ms). All such differences are implementation/hardware-specific.",
             "Existing XGB rows were subject to an XGB-only predicted-SHAP tree cut. Keep uncut rows in the future main detector comparison; use measured common constraints for system gates."]
    (OUT / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (OUT / "sources.json").write_text(json.dumps(dict(score_files=sources, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2), encoding="utf-8")
    print(primary.to_string(index=False))
    print("\nAUGMENTATION\n" + delta.to_string())
    print(f"WROTE {OUT}")


if __name__ == "__main__":
    main()
