"""KNN baseline: distance-weighted vote of 100 neighbours in the standardized features (needs a CUDA GPU).

  python train_knn.py [--sets B1 B2 B3] [--seeds 0 1 2] [--folds ...]   -> <ZETA_ARTIFACTS>/baselines/scores/knn/

The reference set is a stratified sample of 50,000 training flows, fixed across seeds. Existing score files are skipped.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wf_data as W  # noqa: E402

OUT = W.Z.BASELINE_SCORES / "knn"
N_NEIGHBORS = 100
MAX_REF, SAMPLE_SEED = 50_000, 42
GPU_BATCH = 512


class KNN:
    def __init__(self, X, y, device="cuda"):
        self.device = device
        self.x = torch.as_tensor(X, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(y, dtype=torch.float32, device=device)

    def score(self, X):
        out = []
        with torch.inference_mode():
            for i in range(0, len(X), GPU_BATCH):
                x = torch.as_tensor(X[i:i + GPU_BATCH], dtype=torch.float32, device=self.device)
                d, nn = torch.topk(torch.cdist(x, self.x), k=N_NEIGHBORS, largest=False)
                w = 1 / (d + 1e-6)
                out.append(((w * self.y[nn]).sum(1) / w.sum(1)).cpu().numpy())
        return np.concatenate(out)


def run_one(bset, fold, seed):
    target = OUT / bset / f"seed_{seed}" / f"{fold}.npz"
    if target.exists():
        print(f"skip {bset} seed {seed} {fold}")
        return
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.perf_counter()
    parts = W.load_fold(bset, fold, fs="S0")
    train, val = parts["train"], parts["val"]
    scaler = W.Scaler(train.X[train.y == 0])
    _, ref = train_test_split(np.arange(len(train)), test_size=MAX_REF, stratify=train.y, random_state=SAMPLE_SEED)
    x, y = scaler(train.X[ref]), train.y[ref]
    model = KNN(x, y)
    fit_s = time.perf_counter() - start

    val_score = model.score(scaler(val.X))
    test_y, test_label, test_score = [], [], []
    for part in W.iter_test(bset, fold, fs="S0", batch_size=30_000):
        test_y.append(part.y)
        test_label.append(part.label.astype(str))
        test_score.append(model.score(scaler(part.X)))
    W.save_scores(target, val, val_score, np.concatenate(test_y), np.concatenate(test_score), np.concatenate(test_label))

    # latency of the same model on CPU, scaling included
    cpu = KNN(x, y, device="cpu")
    latency = W.measure_latency(lambda z: cpu.score(scaler(z)), val.X)
    W.save_meta(target, model="knn", feature_set="S0", kind="supervised", n_neighbors=N_NEIGHBORS, weights="distance",
                fit_s=fit_s, seed=seed, sample_seed=SAMPLE_SEED, n_train=len(x), train_benign=int((y == 0).sum()),
                train_attack=int((y == 1).sum()), device="CUDA", latency_device="CPU", **latency)
    print(f"{bset} seed {seed} {fold}: {time.perf_counter() - start:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", choices=W.SETS, default=list(W.SETS))
    ap.add_argument("--folds", nargs="+", choices=W.FOLDS, default=list(W.FOLDS))
    ap.add_argument("--seeds", nargs="+", type=int, choices=W.SEEDS, default=list(W.SEEDS))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("train_knn.py needs a CUDA GPU")
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for bset in args.sets:
            for fold in args.folds:
                for seed in args.seeds:
                    run_one(bset, fold, seed)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
