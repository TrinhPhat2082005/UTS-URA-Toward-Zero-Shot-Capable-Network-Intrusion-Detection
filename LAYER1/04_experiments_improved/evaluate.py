"""
Thresholds and metrics for the improved-release runs, computed from the score files written by
LAYER1/03_training_improved/run.py (one file at a time, so it can run on a 16 GB laptop).

Per (model, feature set, seed, fold):
  tau_alpha      = (1 - alpha) quantile ("higher") of the scores of benign_val, per fold
  zs_recall      = share of the held-out campaign's flows (test) with score >= tau
  zs_recall[l]   = the same per held-out sub-label (Web and Infiltration have 3)
  fpr_test       = share of benign_test with score >= tau
  known_recall   = share of the retained attacks of val with score >= tau
  pauc_1pct      = normalised area under zs_recall(FPR on benign_test) for FPR in [0, 1%]
Aggregates: mean and SD over seeds per fold; macro over folds per seed, then mean +- SD over seeds;
paired bootstrap (resampling (seed, fold) pairs) of the macro difference model - xgb;
Clopper-Pearson 95% CI for the recall of each fold (pooled over seeds).

  python evaluate.py --fs S0                       # 3 gate models, every complete seed, alpha 0.5%
  python evaluate.py --fs S0 S1 --alpha 0.001 0.005 0.01
Outputs: LAYER1/output_improved/tables/ (CSV + Markdown); env UTS_L1I_OUT overrides.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
LAYER1 = HERE.parent
sys.path.insert(0, str(LAYER1 / "03_training_improved"))
from common import ART, FOLDS  # noqa: E402

OUT = Path(os.environ.get("UTS_L1I_OUT", LAYER1 / "output_improved")) / "tables"
MODELS = ["xgb", "ae_xgb_mono", "svdd_xgb_mono"]
BASE = "xgb"


def score_path(model, fs, seed, fold) -> Path:
    return ART / "scores" / model / fs / f"seed_{seed}" / f"{fold}.npz"


def seeds_found(model, fs) -> list[int]:
    root = ART / "scores" / model / fs
    if not root.exists():
        return []
    return sorted(int(p.name.split("_")[1]) for p in root.glob("seed_*")
                  if all((p / f"{f}.npz").exists() for f in FOLDS))


def pauc(benign: np.ndarray, attack: np.ndarray, fmax: float = 0.01, n: int = 101) -> float:
    grid = np.linspace(0, fmax, n)
    taus = np.quantile(benign, 1 - grid, method="higher")
    rec = np.array([(attack >= t).mean() for t in taus])
    return float(np.trapezoid(rec, grid) / fmax)


def fold_metrics(z, alpha: float) -> dict:
    vb = z["val_score"][z["val_y"] == 0]
    tau = float(np.quantile(vb, 1 - alpha, method="higher"))
    tb = z["test_score"][z["test_y"] == 0]
    ta, tl = z["test_score"][z["test_y"] == 1], z["test_label"][z["test_y"] == 1]
    va = z["val_score"][z["val_y"] == 1]
    m = {"tau": tau, "zs_recall": float((ta >= tau).mean()), "zs_hits": int((ta >= tau).sum()), "zs_n": int(len(ta)),
         "fpr_val": float((vb >= tau).mean()),
         "fpr_test": float((tb >= tau).mean()), "known_recall": float((va >= tau).mean()), "pauc_1pct": pauc(tb, ta)}
    for lab in np.unique(tl):
        m[f"zs_recall[{lab}]"] = float((ta[tl == lab] >= tau).mean())
    return m


def collect(models, fs_list, alphas) -> pd.DataFrame:
    rows = []
    for fs in fs_list:
        for model in models:
            for seed in seeds_found(model, fs):
                for fold in FOLDS:
                    z = dict(np.load(score_path(model, fs, seed, fold), allow_pickle=False))
                    for a in alphas:
                        rows.append({"model": model, "fs": fs, "seed": seed, "fold": fold, "alpha": a,
                                     **fold_metrics(z, a)})
                    del z
    return pd.DataFrame(rows)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def paired_bootstrap(g: pd.DataFrame, model: str, base: str = BASE, metric="zs_recall", B=10_000, seed=0) -> dict:
    """Mean difference (model - base) over (seed, fold) pairs with a 95% bootstrap CI."""
    p = g.pivot_table(index=["seed", "fold"], columns="model", values=metric)[[model, base]].dropna()
    d = (p[model] - p[base]).to_numpy()
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
    return {"diff": float(d.mean()), "ci95_lo": float(np.quantile(boot, 0.025)), "ci95_hi": float(np.quantile(boot, 0.975)),
            "pairs": int(len(d)), "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}


def pm(mean: pd.Series, sd: pd.Series, fmt="{:.3f}") -> pd.Series:
    return mean.map(fmt.format) + " ± " + sd.fillna(0).map(fmt.format)


def tables(df: pd.DataFrame, models):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "fold_metrics.csv", index=False)
    md = []
    for (fs, a), g in df.groupby(["fs", "alpha"]):
        n_seeds = g.groupby("model")["seed"].nunique().to_dict()
        md.append(f"## {fs}, alpha = {a:.2%}  (seeds per model: {n_seeds})\n")
        s = g.groupby(["fold", "model"])["zs_recall"].agg(["mean", "std"])
        tab = pd.DataFrame({m: pm(s.xs(m, level="model")["mean"], s.xs(m, level="model")["std"])
                            for m in models if m in set(g.model)}).reindex(FOLDS)
        md += ["Zero-shot recall per held-out campaign (mean ± SD over seeds)\n", tab.to_markdown() + "\n"]

        macro = g.groupby(["model", "seed"])[["zs_recall", "fpr_test", "known_recall", "pauc_1pct"]].mean()
        agg = macro.groupby("model").agg(["mean", "std"])
        mt = pd.DataFrame({c: pm(agg[(c, "mean")], agg[(c, "std")], "{:.4f}")
                           for c in ["zs_recall", "fpr_test", "known_recall", "pauc_1pct"]})
        md += [f"Macro over the {len(FOLDS)} folds (mean ± SD over seeds)\n", mt.to_markdown() + "\n"]

        cp = []
        for (fold, m), gm in g.groupby(["fold", "model"]):
            k, n = int(gm["zs_hits"].sum()), int(gm["zs_n"].sum())
            lo, hi = clopper_pearson(k, n)
            cp.append({"fold": fold, "model": m, "recall_pooled": k / n, "ci95_lo": lo, "ci95_hi": hi})
        pd.DataFrame(cp).to_csv(OUT / f"clopper_pearson_{fs}_alpha{a}.csv", index=False)

        if BASE in set(g.model):
            bs = [{"model": m, **paired_bootstrap(g, m)} for m in models if m != BASE and m in set(g.model)]
            if bs:
                md += [f"Paired bootstrap of zero-shot recall, model minus {BASE} over (seed, fold) pairs\n",
                       pd.DataFrame(bs).round(4).to_markdown(index=False) + "\n"]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    global FOLDS, BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs", nargs="+", default=["S0"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--alpha", nargs="+", type=float, default=[0.005])
    ap.add_argument("--folds", nargs="+", default=FOLDS)
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()
    FOLDS, BASE = args.folds, args.base
    df = collect(args.models, args.fs, args.alpha)
    if df.empty:
        raise SystemExit("no complete score sets found")
    tables(df, args.models)


if __name__ == "__main__":
    main()
