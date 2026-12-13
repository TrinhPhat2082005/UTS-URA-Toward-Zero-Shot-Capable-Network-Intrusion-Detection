"""Where the score files of the ten detectors are, and the operating-point metrics computed from one file."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import zeta_paths as Z  # noqa: E402

# name in the paper -> (folder of score files, name of the model in it)
DETECTORS = {"XGBoost": ("layer1", "xgb"), "LightGBM": ("baselines", "lightgbm"), "Random Forest": ("layer1", "rf"),
             "KNN": ("baselines", "knn"), "SVM": ("baselines", "svm"), "Deep SVDD": ("baselines", "deep_svdd"),
             "OptIForest": ("baselines", "optiforest"), "CLAD": ("baselines", "clad"),
             "AE-XGBoost": ("layer1", "ae_xgb"), "SVDD-XGBoost": ("layer1", "svdd_xgb")}


def score_path(detector, bset, seed, campaign):
    kind, name = DETECTORS[detector]
    if kind == "layer1":
        return Z.LAYER1 / bset / "scores" / name / "S0" / f"seed_{seed}" / f"{campaign}.npz"
    return Z.BASELINE_SCORES / name / bset / f"seed_{seed}" / f"{campaign}.npz"


def operating_points(path, alphas):
    """tau = (1 - alpha) quantile ("higher") of the benign validation scores; alert when score >= tau.
    Known F1: held-out 20% of the retained attacks against benign test flows. Recall: flows of the withheld campaign."""
    z = np.load(path, allow_pickle=True)
    benign_val, known = z["val_score"][z["val_y"] == 0], z["val_score"][z["val_y"] == 1]
    benign_test, withheld = z["test_score"][z["test_y"] == 0], z["test_score"][z["test_y"] == 1]
    for alpha in alphas:
        tau = np.quantile(benign_val, 1 - alpha, method="higher")
        tp, fp = int((known >= tau).sum()), int((benign_test >= tau).sum())
        yield {"alpha": alpha, "tau": float(tau), "known_f1": 2 * tp / (tp + len(known) + fp),
               "withheld_recall": float(np.mean(withheld >= tau)), "fpr": float(np.mean(benign_test >= tau))}


def collect(detectors, alphas):
    """One row per detector x 3 benign sets x 3 seeds x 7 campaigns (63 runs) x alpha."""
    rows = []
    for d in detectors:
        for bset in Z.SETS:
            for seed in Z.SEEDS:
                for c in Z.CAMPAIGNS:
                    for r in operating_points(score_path(d, bset, seed, c), alphas):
                        rows.append({"detector": d, "set": bset, "seed": seed, "campaign": c, **r})
    return pd.DataFrame(rows)


def summarize(runs, metrics=("known_f1", "withheld_recall", "fpr")):
    """Mean over the 63 runs; SD (ddof = 1) of the three per-seed means."""
    out = []
    for (d, alpha), g in runs.groupby(["detector", "alpha"], sort=False):
        per_seed = g.groupby("seed")[list(metrics)].mean()
        row = {"detector": d, "alpha": alpha, "runs": len(g)}
        for m in metrics:
            row[m], row[f"{m}_sd"] = g[m].mean(), per_seed[m].std(ddof=1)
        out.append(row)
    return pd.DataFrame(out)
