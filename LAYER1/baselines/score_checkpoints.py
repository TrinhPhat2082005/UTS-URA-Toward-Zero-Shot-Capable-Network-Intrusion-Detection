"""Score the released LightGBM, SVM, Deep SVDD and OptIForest checkpoints on every fold. Nothing is trained here.

  python score_checkpoints.py --models lightgbm svm deep_svdd optiforest [--sets B1] [--seeds 0]

  lightgbm     predict_proba[:, 1]
  svm          decision_function of a linear SVM
  deep_svdd    squared distance to the centre, ||f(x) - c||^2 (MLP 83-256-128-64, LeakyReLU 0.1, no bias)
  optiforest   -decision_function (Xiang et al., VLDB 2023)

Higher score = more likely attack. Every model uses the scaler stored with it. The benign-only models are scored once per
(set, seed) and the folds are cut from that pass. OptIForest needs the official code (github.com/xiagll/OptIForest):
clone it and set OPTIFOREST_DIR to the folder that holds the `detectors` package.

Input <ZETA_ARTIFACTS>/baselines/checkpoints/<model>/<set>/, output <ZETA_ARTIFACTS>/baselines/scores/<model>/<set>/seed_<s>/<fold>.npz
(existing files are skipped).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wf_data as W  # noqa: E402

CKPTS, OUT = W.Z.BASELINE_CKPTS, W.Z.BASELINE_SCORES
COLS = W.FEATURES["S0"]
SUPERVISED = ("lightgbm", "svm")
BENIGN_ONLY = ("deep_svdd", "optiforest")


def load_attacks():
    df = pd.read_parquet(W.DATA / "attacks/attack_all.parquet", columns=COLS + ["label", "fold_group"])
    group = df["fold_group"].to_numpy()
    rows = {f: np.flatnonzero(np.isin(group, W.CFG["folds"][f]["members"])) for f in W.FOLDS}
    return df[COLS].to_numpy(np.float32), df["label"].to_numpy(), rows


def load_attack_val():
    df = pd.read_parquet(W.DATA / "attacks/attack_val.parquet", columns=COLS + ["label"])
    return df[COLS].to_numpy(np.float32), df["label"].to_numpy()


def scorer(model, bset, seed, fold=None):
    root = CKPTS / model / bset
    scale = joblib.load(root / "scaler.pkl")
    if model == "lightgbm":
        m = joblib.load(root / f"seed_{seed}" / f"{fold}.pkl")
        m.set_params(n_jobs=4)
        return lambda X: m.predict_proba(scale(X))[:, 1]
    if model == "svm":
        m = joblib.load(root / f"seed_{seed}" / f"{fold}.pkl")
        return lambda X: m.decision_function(scale(X))
    if model == "deep_svdd":
        import torch
        from torch import nn
        torch.set_num_threads(4)
        ck = torch.load(root / f"seed_{seed}" / "model.pt", map_location="cpu", weights_only=False)
        d, e = int(ck["input_dim"]), int(ck["embed_dim"])
        net = nn.Module()
        net.net = nn.Sequential(nn.Linear(d, 256, bias=False), nn.LeakyReLU(0.1), nn.Linear(256, 128, bias=False),
                                nn.LeakyReLU(0.1), nn.Linear(128, e, bias=False))
        net.load_state_dict(ck["encoder_state_dict"])
        net.eval()
        centre = ck["center"].float()

        def score(X):
            out = []
            with torch.no_grad():
                for i in range(0, len(X), 65536):
                    z = net.net(torch.from_numpy(scale(X[i:i + 65536])))
                    out.append(((z - centre) ** 2).sum(1).numpy())
            return np.concatenate(out) if out else np.empty(0)
        return score
    if model == "optiforest":
        from joblib import Parallel, delayed
        if "OPTIFOREST_DIR" not in os.environ:
            raise SystemExit("set OPTIFOREST_DIR to the official OptIForest code (github.com/xiagll/OptIForest)")
        sys.path.insert(0, os.environ["OPTIFOREST_DIR"])
        m = joblib.load(root / f"seed_{seed}" / "optiforest_model.pkl")

        def score(X, chunk=2500):
            r = Parallel(n_jobs=6)(delayed(m.decision_function)(scale(X[i:i + chunk])) for i in range(0, len(X), chunk))
            return -1.0 * np.concatenate(r)
        return score
    raise ValueError(model)


def save(path, val_y, val_s, n_benign, benign_s, attack_s, attack_label, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, val_score=np.asarray(val_s, np.float64), val_y=val_y,
        test_score=np.concatenate([benign_s, attack_s]).astype(np.float64),
        test_y=np.concatenate([np.zeros(n_benign, np.int8), np.ones(len(attack_s), np.int8)]),
        test_label=np.concatenate([np.array(["BENIGN"] * n_benign, dtype=object), attack_label.astype(object)]).astype(str))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, choices=SUPERVISED + BENIGN_ONLY)
    ap.add_argument("--sets", nargs="+", default=list(W.SETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(W.SEEDS))
    ap.add_argument("--p1-sample", type=int, default=0,
                    help="score a random sample (seed 0) of n HTTP-flood flows instead of all 3.2 M; OptIForest is slow")
    a = ap.parse_args()
    AX, AL, rows = load_attacks()
    if a.p1_sample:
        p1 = np.sort(np.random.default_rng(0).choice(rows["P1_http_flood"], a.p1_sample, replace=False))
        keep = np.sort(np.concatenate([p1] + [rows[f] for f in W.FOLDS if f != "P1_http_flood"]))
        rows = {f: np.searchsorted(keep, p1 if f == "P1_http_flood" else rows[f]) for f in W.FOLDS}
        AX, AL = AX[keep], AL[keep]
    VX, VL = load_attack_val()
    for model in a.models:
        for bset in a.sets:
            bv, bt = W.benign(bset, "val", "S0").X, W.benign(bset, "test", "S0").X
            for seed in a.seeds:
                out = {f: OUT / model / bset / f"seed_{seed}" / f"{f}.npz" for f in W.FOLDS}
                todo = [f for f in W.FOLDS if not out[f].exists()]
                if not todo:
                    continue
                t0 = time.perf_counter()
                if model in BENIGN_ONLY:
                    fn = scorer(model, bset, seed)
                    s_bv, s_bt, s_va, s_all = fn(bv), fn(bt), fn(VX), fn(AX)
                for fold in todo:
                    keep = ~np.isin(VL, list(W.held_out(fold)))
                    if model in SUPERVISED:
                        fn = scorer(model, bset, seed, fold)
                        s_bv, s_bt, known, withheld = fn(bv), fn(bt), fn(VX[keep]), fn(AX[rows[fold]])
                    else:
                        known, withheld = s_va[keep], s_all[rows[fold]]
                    val_y = np.concatenate([np.zeros(len(bv), np.int8), np.ones(int(keep.sum()), np.int8)])
                    save(out[fold], val_y, np.concatenate([s_bv, known]), len(bt), s_bt, withheld, AL[rows[fold]],
                         {"model": model, "feature_set": "S0", "p1_sample": a.p1_sample or None})
                    tau = np.quantile(s_bv, 0.995, method="higher")
                    print(f"{model} {bset} seed {seed} {fold:14s} withheld recall {np.mean(withheld >= tau):.4f} "
                          f"FPR {np.mean(s_bt >= tau):.4%}  ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
