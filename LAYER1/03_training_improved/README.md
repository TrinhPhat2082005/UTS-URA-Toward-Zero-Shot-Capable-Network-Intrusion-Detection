# 03_training_improved: Layer 1 training on the improved CSE-CIC-IDS2018

Trains the Layer 1 gate and its variants on the splits in `LAYER1/data/` (built by
`LAYER1/02_splits_improved/`) and writes one score file per (model, feature set, seed, fold).
Thresholds, metrics and statistics are computed from those files by `LAYER1/04_experiments_improved/`.
The original-release code (`03_training/`, `04_experiments/`) is untouched; the model classes
(`03_training/models/autoencoder.py`, `svdd.py`) are imported from there, not copied.

## Files

| File | Role |
|---|---|
| `common.py` | paths (env `UTS_IMPROVED_SPLITS`, `UTS_L1I_ART`, `UTS_LAYER1_CODE`), `set_seed`, platform record, artifact paths; imports `improved_config.py` (feature sets S0/S1/S2, folds) |
| `data.py` | reads a seed's parquet files and assembles a Protocol A fold or the Protocol B sets as `Part(X, y, label)` |
| `encoders.py` | benign-only parts, trained once per (seed, feature set) and cached: scaler (signed log + StandardScaler), AE (latent 16 + reconstruction error), Mixture Deep SVDD (K sphere distances + d_min) |
| `detectors.py` | XGBoost family: `xgb`, `ae_xgb_mono`, `svdd_xgb_mono` (ours), `ae_xgb`, `svdd_xgb` (no monotone, ablation) |
| `run.py` | command line: trains the requested runs, writes scores + model + metadata, skips runs already done |

## Run

```
cd LAYER1/03_training_improved
python run.py --models xgb ae_xgb_mono svdd_xgb_mono --fs S1 --seeds 0                 # pilot (30 fits)
python run.py --models xgb ae_xgb_mono svdd_xgb_mono --fs S0 S1 S2 --seeds 0 1 2 3 4   # tier 1
python run.py --models ae_xgb svdd_xgb --fs S1 --seeds 0 1 2 3 4                       # tier 2
python run.py --models ae_xgb_mono svdd_xgb_mono xgb --fs S1 --seeds 0 --protocol B    # deployed models
```

Options: `--folds Web Hulk` (subset), `--xgb-device cpu|cuda` (default cpu; keep one device for all
runs that are compared, CPU and GPU give different trees), `--torch-device`, `--force`.

## What a run does

```
run.py --models ae_xgb_mono --fs S1 --seeds 0 --folds Hulk
  set_seed(0)
  data.fold_a(0, "Hulk", "S1")            train 665,271 | val 96,318 | test 70,000 + 1,803,160 (71 columns)
  encoders.get_scaler(0, "S1")            signed log + StandardScaler on benign_train (cached)
  encoders.get_ae(0, "S1")                AE on benign_train (cached; trained on first use)
  XGBDetector.fit(train)                  input [71 scaled | 16 latent | 1 recon error], monotone +1 on recon error
  score val and test  ->  scores/ae_xgb_mono/S1/seed_0/Hulk.npz
```

## Settings (same as the original-release runs unless stated)

| Part | Setting |
|---|---|
| Input of every model (changed) | signed log `sign(x)·ln(1+|x|)` on every column with max\|x\| > 10 on benign_train, then StandardScaler fit on benign_train, **no clipping** (the original runs used RobustScaler + clip ±20, which turned the 8 Active/Idle columns into 0/20 flags because their IQR is 0). Same recipe as the leakage-free R-GCN study and "Adversarial Robustness Is Not Zero-Day Generalization" (arXiv 2026), with max instead of their 99th percentile because the bulk columns are >99% zeros. XGBoost-only uses the same input, so the hybrids differ only by the encoder columns. Columns logged per seed and feature set: `encoders/.../scaler/meta.json` |
| XGBoost | 500 trees, depth 6, lr 0.03, gamma 0.2, min_child_weight 3, subsample 0.8, colsample 0.7, L2 2.0, L1 0.1, hist; scale_pos_weight = (#benign/#attack)/2; random_state = seed; **no early stopping** (changed: val is kept for thresholds) |
| Monotone constraints | +1 on AE reconstruction error; +1 on every SVDD sphere distance and d_min; latent and flow features free |
| AE | 64-32-16 encoder, LayerNorm, dropout 0.1; Adam lr 1e-2, wd 1e-5, ReduceLROnPlateau; batch 2048; ≤100 epochs, early stop patience 7 on a 10% benign hold-out |
| Mixture SVDD | KMeans on ≤100K benign, K by silhouette among K > 6, largest cluster split in 3, clusters < 2048 dropped; nu 0.01, lr 1e-3, 50 epochs, batch 2048, embedding 64 |
| Seeds | 0-4: change the split files (see `LAYER1/data/README.md`), XGBoost `random_state`, torch/numpy seeds (deterministic kernels) |

## Outputs (`LAYER1/artifacts_improved/`, git-ignored)

```
artifacts_improved/
├── encoders/seed_<s>/<S0|S1|S2>/{scaler,ae,svdd}/     scaler.pkl, ae_best.pt, svdd_model/, meta.json
├── models/<model>/<fs>/seed_<s>/<fold>/               model.json, meta.json (rows, seconds, inputs, params, platform)
└── scores/<model>/<fs>/seed_<s>/<fold>.npz            val_score, val_y, val_label, test_score, test_y, test_label
```

## Measured (this laptop: Ryzen 7 7735HS, RTX 4060 Laptop, 16 GB)

| Step | Time |
|---|---|
| XGBoost-only, one fold (681K rows, 62 columns, CPU) | ~16 s fit |
| AE / SVDD encoder, once per (seed, feature set) | filled in after the pilot |

## Planned next (not yet in this folder)

Baselines on S1: LightGBM, XGBOD-light (iForest + HBOS scores into XGBoost), Deep SVDD (one-class),
CLAD; later RF, KNN, linear SVM, VAE, OptiForest.
