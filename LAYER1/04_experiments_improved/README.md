# 04_experiments_improved: thresholds and metrics on the improved CSE-CIC-IDS2018

Reads the score files of `LAYER1/03_training_improved/run.py`
(`LAYER1/artifacts_improved/scores/<model>/<fs>/seed_<s>/<fold>.npz`), one at a time, and writes
tables to `LAYER1/output_improved/tables/`. No model is loaded or retrained here.

```
cd LAYER1/04_experiments_improved
python evaluate.py --fs S0                                  # gate models, every complete seed, alpha 0.5%
python evaluate.py --fs S0 S1 S2 --alpha 0.001 0.005 0.01   # several feature sets and budgets
```

Run it when no training job is running (16 GB RAM: the Hulk fold alone holds 1.87M test scores).

## Definitions

| Quantity | Definition |
|---|---|
| τ_α | (1 − α) quantile (`method="higher"`) of the scores of **benign_val** (70,000 flows), **per fold** (each fold has its own model). Changed from the original-release tables, which used the benign training pool and the mean over folds (`meanfold`) |
| Zero-shot recall | share of the held-out campaign's test flows (all its flows, no cap) with score ≥ τ_α; also per held-out sub-label |
| FPR | share of **benign_test** (70,000 flows) with score ≥ τ_α; the target is α |
| Known-attack recall | share of the retained attack flows of val with score ≥ τ_α |
| pAUC [0, 1%] | normalised area under zero-shot recall as a function of FPR on benign_test, FPR ∈ [0, 1%] |
| Macro | mean over the 10 folds within a seed; reported as mean ± SD over seeds |
| Paired bootstrap | 10,000 resamples of the (seed, fold) differences model − XGBoost-only; 95% CI, wins and losses (a 5-seed Wilcoxon test cannot reach p < 0.05, so it is not used) |
| Clopper–Pearson | exact 95% CI of the recall of each fold, flows pooled over seeds (needed for Web: 283 flows) |

## Outputs (`LAYER1/output_improved/tables/`)

| File | Content |
|---|---|
| `fold_metrics.csv` | one row per (model, fs, seed, fold, α): τ, recalls, FPR, pAUC, per-sub-label recall |
| `summary.md` | per-fold table, macro table, paired bootstrap |
| `clopper_pearson_<fs>_alpha<α>.csv` | per-fold pooled recall with its exact CI |
