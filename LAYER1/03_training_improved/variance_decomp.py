"""
Variance decomposition at one fixed data seed (diagnostic; does not change the tier-1 runs).

The tier-1 seeds change three things at once: the data sample, the encoder initialisation and the
XGBoost random_state. Here the data are fixed (data seed D, default 4) and one source varies at a time:

  A  encoder init : AE trained with torch seeds 0..4 on the same benign_train of data seed D
                    (same hold-out split and batch order, seed D); XGBoost random_state = D
  B  XGBoost init : the tier-1 AE of data seed D (= init D); XGBoost random_state 0..4

enc<D>_xgb<D> is the tier-1 configuration and must reproduce its score files (sanity check).
If A varies as much as the tier-1 seeds, the instability comes from the encoder initialisation, and a
larger or shared benign set would not remove it; if A and B are both stable, it comes from the data.

  python variance_decomp.py                                  # data seed 4, S1, both models, 7 folds
  python variance_decomp.py --models ae_err_xgb_mono --folds Bot Infiltration

Writes  <ART>/variance/<fs>/seed_<D>/<model>/enc<e>_xgb<x>/<fold>.npz   (same keys as run.py)
        <ART>/encoders/seed_<D>/<fs>/ae_init<e>/                       (e != D; e = D is the tier-1 AE)
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np

import data
import encoders
from common import ART, encoder_dir, ensure, set_seed, torch_device, use_layer1_models
from detectors import XGBDetector

UNSTABLE_FOLDS = ["SSH", "GoldenEye", "Slowloris", "LOIC-UDP", "Web", "Infiltration", "Bot"]


def get_ae_init(dseed: int, fs: str, init: int, device: str | None):
    """AE on benign_train of data seed `dseed`, weights initialised with torch seed `init`."""
    if init == dseed:
        return encoders.get_ae(dseed, fs, device)          # the tier-1 encoder
    import torch
    use_layer1_models()
    from models.autoencoder import BenignAutoencoder
    device = torch_device(device)
    d = encoder_dir("ae", fs, dseed).parent / f"ae_init{init}"
    meta_f = d / "meta.json"
    if not meta_f.exists():
        ensure(d)
        Xs = encoders.get_scaler(dseed, fs)(data.benign(dseed, "train", fs).X)
        set_seed(init)                                      # only the weight init / dropout stream changes
        t0 = time.perf_counter()
        model, info = encoders._train_ae(Xs, dseed, device, d)   # split and batch order use dseed
        info.update({"seconds": round(time.perf_counter() - t0, 1), "device": device, "input_dim": Xs.shape[1],
                     "data_seed": dseed, "init_seed": init, "cfg": dict(encoders.AE_CFG)})
        meta_f.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"  AE init {init}: best val {info['best_val_loss']:.4f}  epochs {info['epochs_run']}  "
              f"{info['seconds']:.0f}s", flush=True)
    meta = json.loads(meta_f.read_text(encoding="utf-8"))
    model = BenignAutoencoder(input_dim=meta["input_dim"], bottleneck_dim=encoders.AE_CFG["bottleneck"]).to(device)
    model.load_state_dict(torch.load(d / "ae_best.pt", map_location=device))
    return encoders.AEEncoder(model, device)


def run(model: str, enc, enc_id: int, xgb_seed: int, dseed: int, fs: str, fold: str):
    out = ART / "variance" / fs / f"seed_{dseed}" / model / f"enc{enc_id}_xgb{xgb_seed}" / f"{fold}.npz"
    if out.exists():
        return
    parts = data.fold_a(dseed, fold, fs)
    det = XGBDetector(model, encoders.get_scaler(dseed, fs), enc, seed=xgb_seed, device="cpu")
    t0 = time.perf_counter()
    det.fit(parts["train"])
    val_s, test_s = det.score(parts["val"].X), det.score(parts["test"].X)
    ensure(out.parent)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, val_score=val_s, val_y=parts["val"].y, val_label=parts["val"].label.astype(str),
                        test_score=test_s, test_y=parts["test"].y, test_label=parts["test"].label.astype(str))
    tmp.replace(out)
    print(f"  {model:16s} enc{enc_id} xgb{xgb_seed} {fold:12s} {time.perf_counter() - t0:6.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-seed", type=int, default=4)
    ap.add_argument("--fs", default="S1")
    ap.add_argument("--models", nargs="+", default=["ae_xgb_mono", "ae_err_xgb_mono"])
    ap.add_argument("--folds", nargs="+", default=UNSTABLE_FOLDS)
    ap.add_argument("--inits", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--torch-device", default=None)
    args = ap.parse_args()
    D, fs = args.data_seed, args.fs

    for init in args.inits:                                 # A: encoder init, XGBoost random_state = D
        enc = get_ae_init(D, fs, init, args.torch_device)
        for model in args.models:
            for fold in args.folds:
                run(model, enc, init, D, D, fs, fold)
                gc.collect()
    enc = get_ae_init(D, fs, D, args.torch_device)          # B: tier-1 encoder, XGBoost random_state varies
    for xs in args.inits:
        for model in args.models:
            for fold in args.folds:
                run(model, enc, D, xs, D, fs, fold)
                gc.collect()


if __name__ == "__main__":
    main()
