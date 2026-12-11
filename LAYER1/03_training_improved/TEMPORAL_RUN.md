# Temporal-benign training — 2026-11-23

Current scope (author's follow-up): the five-seed batch was stopped on request after
all five encoder sets finished and 62/72 Web tuning trials. The active follow-up is
a **seed-0 pilot with frozen prior configurations**, run by `pilot_temporal_seed.py`.
It reuses the temporal seed-0 encoders and does not retune or run seeds 1–4.
See `../artifacts_temporal/pilot_seed0/README.md` for the pilot's distinct outputs.

Authorized scope: resplit benign by time and retrain the five models for evaluation.
The existing random-split experiments remain in `data/` and `artifacts_improved/`.

## Fixed design

- Splits: `LAYER1/data_temporal/`, 560K train / 70K validation / 70K test benign,
  fixed day blocks, five seeds 0–4. See that directory's README and manifest.
- Features: S1, 71 columns, unchanged. Attack split membership is unchanged.
- Protocol A′: seven outer patterns, grouping the related HTTP floods as P1.
- Models: `xgb_tuned`, `ae_xgb_mono_tuned`, `svdd_xgb_mono_tuned`, `rf_tuned`, `lgbm_tuned`.
  Total: **175 primary score files** (5 models × 7 folds × 5 seeds).
- Refit scaler, AE and SVDD on the new benign training rows; no old encoder caches.
- Retune all seven folds, independently, on temporal benign. Keep the v2 grids:
  12 configurations per family (XGBoost, RF, LightGBM), two fixed inner patterns,
  tuning seed 0, the same subsets and objective as `TUNING.md`. No consensus shortcut.
- Hybrids inherit each outer fold's selected XGBoost configuration.
- Keep existing early stopping on retained-attack/benign validation and the
  predicted 10 ms TreeSHAP cut. Save uncut XGBoost scores and checkpoints too.
  The cost model predicts latency; a fresh hardware timing measurement is separate.
- Thresholds: quantiles of **benign validation**, at 0.1%, 0.5%, 1% nominal FPR.
  Report held-out recall, actual benign-test FPR, known-validation recall and pAUC.
- Run one heavy child process at a time, four tree-model threads, two BLAS threads.
  Test features are read/scored in 100K-row batches to bound memory.

## Run and resume

Use the existing `ai_env` Python. From the repository root:

```powershell
python -u LAYER1/03_training_improved/run_temporal.py --threads 4
```

The runner sets `UTS_IMPROVED_SPLITS`, `UTS_L1I_ART` and `UTS_L1I_OUT` only in its
child environments. It does not change global environment variables or live paths.
Completed tasks and score files are skipped on resume. Configuration, source-code
and split-manifest hashes must match the original run.

## Outputs and progress

All run artifacts are under `LAYER1/artifacts_temporal/` (git-ignored):

- `run_config.json`: seeds, folds, scope and source hashes.
- `status.json`: running/completed/failed state, current task, child PID, heartbeat,
  available RAM, primary scores completed out of 175.
- `runner.log`, `runner.stderr.log`, `logs/*.log`: process and per-task logs.
- `logs/*.done.json`: successful task receipts, used when resuming.
- `encoders/seed_<s>/S1/{scaler,ae,svdd}/`: freshly trained benign encoders.
- `tuning/S1/seed_0/<fold>/`: 72 trial records per fold, selections and environment.
- `models/<model>/S1/seed_<s>/<fold>/`: saved XGBoost UBJSON, RF joblib or LightGBM text,
  plus model metadata with the temporal split path.
- `scores/<model>/S1/seed_<s>/<fold>.npz`: validation/test scores and ordered labels.
- `evaluation/tables/`: metrics and paired-bootstrap comparisons after all fits finish.

No result is inferred from a running job. The final `state: complete` means all
scheduled tasks, including evaluation, returned successfully. Seeds describe
sampling/model variation within these day blocks, not independent networks.
