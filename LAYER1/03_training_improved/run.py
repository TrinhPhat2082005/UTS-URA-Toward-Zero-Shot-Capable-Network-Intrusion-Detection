"""
Train Layer 1 models on the improved splits and write their scores.

  python run.py --models xgb ae_xgb_mono svdd_xgb_mono --fs S1 --seeds 0            # pilot
  python run.py --models xgb ae_xgb_mono svdd_xgb_mono --fs S0 S1 S2 --seeds 0 1 2 3 4   # tier 1
  python run.py --models ae_xgb svdd_xgb --fs S1 --seeds 0 1 2 3 4                  # tier 2 (monotone ablation)
  python run.py --models ae_xgb_mono --fs S1 --seeds 0 --protocol B                 # deployed model

For every (model, feature set, seed, fold) it writes
  <ART>/scores/<model>/<fs>/seed_<s>/<fold>.npz   val_score, val_y, val_label, test_score, test_y, test_label
  <ART>/models/<model>/<fs>/seed_<s>/<fold>/      model.json + meta.json (times, inputs, params, platform)
and skips the run when the score file already exists (use --force to redo). Protocol B uses fold
name "B". Thresholds and metrics are computed from the score files by LAYER1/04_experiments_improved.
"""
from __future__ import annotations

import argparse
import gc
import time

import numpy as np

import data
import encoders
from common import FOLDS, environment, ensure, model_dir, score_file, set_seed, write_json
from detectors import XGB_MODELS, XGBDetector


def run_one(model: str, fs: str, seed: int, fold: str, xgb_device: str, torch_device: str | None, force: bool):
    out = score_file(model, fs, seed, fold)
    if out.exists() and not force:
        print(f"  skip {model} {fs} seed {seed} {fold} (scores exist)")
        return
    set_seed(seed)
    t0 = time.perf_counter()
    parts = data.protocol_b(seed, fs) if fold == "B" else data.fold_a(seed, fold, fs)
    t_load = time.perf_counter() - t0

    spec = XGB_MODELS[model]
    scaler = encoders.get_scaler(seed, fs)
    enc = encoders.get_encoder(spec["encoder"], seed, fs, torch_device) if spec["encoder"] else None
    det = XGBDetector(model, scaler, enc, seed=seed, device=xgb_device)

    t1 = time.perf_counter()
    det.fit(parts["train"])
    t_fit = time.perf_counter() - t1
    t2 = time.perf_counter()
    val_s, test_s = det.score(parts["val"].X), det.score(parts["test"].X)
    t_score = time.perf_counter() - t2

    # model and metadata first, score file last: a score file only exists once everything is saved
    md = ensure(model_dir(model, fs, seed, fold))
    det.save(md)
    info = det.info()
    write_json(md / "meta.json", {
        "model": model, "feature_set": fs, "seed": seed, "fold": fold,
        "rows": {k: len(v) for k, v in parts.items()},
        "attack_rows": {k: int(v.y.sum()) for k, v in parts.items()},
        "seconds": {"load": round(t_load, 1), "fit": round(t_fit, 1), "score": round(t_score, 1)},
        **info, "platform": environment(),
    })
    ensure(out.parent)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, val_score=val_s, val_y=parts["val"].y, val_label=parts["val"].label.astype(str),
                        test_score=test_s, test_y=parts["test"].y, test_label=parts["test"].label.astype(str))
    tmp.replace(out)
    print(f"  {model:14s} {fs} seed {seed} {fold:12s} fit {t_fit:6.1f}s  score {t_score:5.1f}s  "
          f"inputs {info['n_inputs']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["xgb", "ae_xgb_mono", "svdd_xgb_mono"], choices=list(XGB_MODELS))
    ap.add_argument("--fs", nargs="+", default=["S1"], choices=["S0", "S1", "S2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", nargs="+", default=FOLDS, help="Protocol A folds (default: all 10)")
    ap.add_argument("--protocol", choices=["A", "B"], default="A")
    ap.add_argument("--xgb-device", default="cpu", help="one device for every XGBoost fit (cpu by default)")
    ap.add_argument("--torch-device", default=None, help="device for the AE/SVDD encoders (default: cuda if available)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    folds = ["B"] if args.protocol == "B" else args.folds
    for fs in args.fs:
        for seed in args.seeds:
            for model in args.models:
                for fold in folds:
                    run_one(model, fs, seed, fold, args.xgb_device, args.torch_device, args.force)
                    gc.collect()
            data.clear_cache()            # files of this seed are not needed again
            gc.collect()


if __name__ == "__main__":
    main()
