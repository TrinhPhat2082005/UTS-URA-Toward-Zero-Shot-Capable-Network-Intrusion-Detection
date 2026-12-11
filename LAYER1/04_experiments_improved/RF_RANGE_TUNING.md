# RF-first range tuning (seed 0)

User-directed exploratory run: tune RF first, compare with existing XGB augmentation checkpoints, then decide the next experiment. This run does not launch the new five-model fixed protocol or a five-seed job.

Runner: `run_rf_range_tuning.py`. Output: `artifacts_temporal/rf_range_tuning_seed0/`.

## Search range and rationale

| Parameter | Values | Reason |
|---|---|---|
| n_estimators | 500 fixed | Stable averaging and identical tree count in tuning/refit; avoid changing vote resolution after selection. |
| max_depth | 8,12,16,24,None | Cover compact, intermediate and flexible trees; do not force a depth-only limitation on bagging. |
| min_samples_leaf | 1,2,5,10,20,50 | Include singleton leaves and gradual support floors; intermediate 2/5 are necessary to inspect the gap between 1 and 10. |
| max_features | sqrt,ceil(0.25p),ceil(0.5p) | Vary tree diversity vs individual-tree strength, rather than attributing everything to depth. |
| max_leaf_nodes | 255,1023,None | Bound total terminal regions separately from path length; retain a strong unbounded-leaf option. |
| class_weight | None,balanced_subsample | Inspect imbalance treatment; do not fix a favorable weighting for one model. |

Full discrete space: 540 combinations. Evaluate 36 reproducible candidates (sample seed 20261124), including every distinct original RF configuration and coverage anchors. This is a sampled search, not exhaustive tuning; all candidates are frozen in plan.json before training. Each marginal value is guaranteed represented, not every interaction.

## Fixed data and procedure

- Existing `data_temporal`, S1, seed0; reuse existing scaler and frozen XGB checkpoints. No re-splitting or encoder fitting.
- All seven outer folds: Web, SSH, Slowloris, LOIC-UDP, Bot, Infiltration, P1_http_flood.
- Reuse the existing tuning code's two inner patterns per outer fold for continuity with previous configuration selection. This schedule excludes Infiltration as an inner proxy; keep that inherited limitation explicit. Infiltration remains an outer evaluation fold.
- Same fixed 20% fraction of benign training and each retained attack label; preserve the class ratio. Outer and inner attack patterns are excluded from the current RF fit.
- 36 candidates ×2 inner targets ×7 outer folds =504 subset training fits. 500 trees in each fit. The selected candidate gets one full-training refit per outer fold (7 additional fits).
- Primary selection: maximum mean inner recall at nominal calibration FPR 0.5%. Configurations within 1pp use inner pAUC[0,1%], then fewer nodes. Primary rule is frozen before launch. Sensitivity at 0.1%/1% is recorded.
- Thresholding remains the original quantile-higher, >= convention for comparability with the old augmentation scores. Record empirical calibration FPR/ties. No future test FPR is used to filter/select candidates; FPR failures remain outcomes. This run is not the proposed stricter future-validation-feasibility protocol.
- Inner fitting/selection reads only train/validation attack parquet, never the attack-all test pool. Test scoring occurs after best.json is saved, with streamed evaluation and checkpoint reload checks.
- The 20% subset changes effective leaf support relative to full refit; report this selection-fidelity limitation rather than treating subset ranking as guaranteed on full data.

## Comparison and limits

After each full refit, comparison.csv/summary.md show the new RF alongside existing same-split XGB, AE-XGB, SVDD-XGB and old RF. No old model is retrained. Missing temporal Infiltration/P1 XGB references are explicit; Bot references remain excluded until the prior reload-check issue is diagnosed. Do not substitute old random-benign scores into a same-split table.

The old checkpoint comparison has unequal tuning effort and previously inspected test outcomes; it is exploratory and cannot establish a confirmatory fair-budget victory. It directly answers whether RF tuning merits a different next step.

SHAP refit timing uses the existing 12-call diagnostic, not a full throughput benchmark or a gate selection constraint. Model runtime/hardware is held fixed (one worker, 4 training threads). Every completed trial is flushed to disk and resumable. No train-time pruning based on the emerging outer-test comparison.

Current fixed_protocol_v1.json is a separate future specification; it is not silently applied to this RF-first run.
