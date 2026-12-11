"""
Benign-only components, trained once per (seed, feature set) and cached under
<ART>/encoders/seed_<s>/<fs>/<name>/. Benign train is the same for every fold of a seed, so the
10 folds share them.

  scaler  signed log  x -> sign(x) * ln(1 + |x|)  on every column with max|x| > 10 on benign_train,
          then StandardScaler fit on benign_train; no clipping. Every XGBoost variant (XGBoost-only
          included) uses this same input, so the hybrids differ from XGBoost-only only by the
          encoder columns. (Signed log + standardisation as in the leakage-free R-GCN study and
          "Adversarial Robustness Is Not Zero-Day Generalization", arXiv 2026; the max criterion
          replaces their 99th-percentile one because the bulk columns are >99% zeros.)
  ae      models/autoencoder.BenignAutoencoder (bottleneck 16). Features: 16 latent (free) +
          reconstruction error (monotone +1).
  svdd    models/svdd.MixtureSVDD on benign clusters (KMeans, K chosen by silhouette among K > 6,
          largest cluster split in 3, clusters < 2048 rows dropped). Features: K_in sphere
          distances + d_min (all monotone +1).

Hyperparameters are those of the original-release scripts (03_training/train_ae_only.py,
train_svdd_only.py); only the data and the seed change.
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import data
from common import FEATURE_SETS, encoder_dir, ensure, set_seed, torch_device, use_layer1_models

LOG_MIN_ABS_MAX = 10.0   # signed log on a column when max|x| on benign_train exceeds this

AE_CFG = dict(bottleneck=16, epochs=100, batch=2048, lr=1e-2, weight_decay=1e-5, patience=7,
              grad_clip=1.0, val_share=0.1)
SVDD_CFG = dict(max_elbow=100_000, k_range=range(2, 11), min_k_allowed=6, k_split=3, min_size=2048,
                nu=0.01, lr=1e-3, epochs=50, batch=2048, embed=64)


# ------------------------------------------------------------------ scaler
class Scaler:
    def __init__(self, log_idx: np.ndarray, ss: StandardScaler):
        self.log_idx, self.ss = log_idx, ss

    def __call__(self, X: np.ndarray, batch: int = 200_000) -> np.ndarray:
        out = np.empty(X.shape, dtype=np.float32)
        for i in range(0, len(X), batch):          # chunks keep the float64 temporaries small
            Z = X[i:i + batch].astype(np.float64)
            Z[:, self.log_idx] = np.sign(Z[:, self.log_idx]) * np.log1p(np.abs(Z[:, self.log_idx]))
            out[i:i + batch] = self.ss.transform(Z)
        return out


def get_scaler(seed: int, fs: str) -> Scaler:
    d = encoder_dir("scaler", fs, seed)
    f = d / "scaler.pkl"
    if not f.exists():
        Xb = data.benign(seed, "train", fs).X.astype(np.float64)
        log_idx = np.flatnonzero(np.abs(Xb).max(axis=0) > LOG_MIN_ABS_MAX)
        Xb[:, log_idx] = np.sign(Xb[:, log_idx]) * np.log1p(np.abs(Xb[:, log_idx]))
        ss = StandardScaler().fit(Xb)
        ensure(d)
        joblib.dump({"log_idx": log_idx, "ss": ss}, f)
        cols = FEATURE_SETS[fs]
        (d / "meta.json").write_text(json.dumps({
            "rule": f"signed log on columns with max|x| > {LOG_MIN_ABS_MAX} on benign_train, then StandardScaler; no clip",
            "log_columns": [cols[i] for i in log_idx],
            "plain_columns": [c for i, c in enumerate(cols) if i not in set(log_idx)],
            "zero_std_columns": [c for c, s in zip(cols, ss.scale_) if s == 1.0 and ss.var_[cols.index(c)] == 0],
        }, indent=2), encoding="utf-8")
    obj = joblib.load(f)
    return Scaler(obj["log_idx"], obj["ss"])


# ------------------------------------------------------------------ autoencoder
class AEEncoder:
    name = "ae"

    def __init__(self, model, device):
        self.model, self.device = model, device

    @property
    def n_free(self):
        return AE_CFG["bottleneck"]

    @property
    def n_mono(self):
        return 1

    def features(self, Xs: np.ndarray, batch: int = 8192) -> np.ndarray:
        import torch
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xs), batch):
                xb = torch.from_numpy(Xs[i:i + batch]).to(self.device)
                x_hat, z = self.model(xb)
                err = ((x_hat - xb) ** 2).mean(dim=1, keepdim=True)
                out.append(torch.cat([z, err], dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def _train_ae(Xs: np.ndarray, seed: int, device: str, d):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    use_layer1_models()
    from models.autoencoder import BenignAutoencoder

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xs))
    n_val = int(len(Xs) * AE_CFG["val_share"])
    Xv, Xf = torch.from_numpy(Xs[idx[:n_val]]), torch.from_numpy(Xs[idx[n_val:]])
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(TensorDataset(Xf), batch_size=AE_CFG["batch"], shuffle=True, drop_last=True, generator=g)
    vl = DataLoader(TensorDataset(Xv), batch_size=AE_CFG["batch"], shuffle=False)

    model = BenignAutoencoder(input_dim=Xs.shape[1], bottleneck_dim=AE_CFG["bottleneck"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=AE_CFG["lr"], weight_decay=AE_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    crit = nn.MSELoss()
    best, bad, hist = float("inf"), 0, []
    ckpt = d / "ae_best.pt"
    for ep in range(1, AE_CFG["epochs"] + 1):
        model.train()
        tr = 0.0
        for (xb,) in tl:
            xb = xb.to(device)
            loss = crit(model(xb)[0], xb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), AE_CFG["grad_clip"])
            opt.step()
            tr += loss.item()
        model.eval()
        with torch.no_grad():
            va = sum(crit(model(xb.to(device))[0], xb.to(device)).item() for (xb,) in vl) / len(vl)
        sched.step(va)
        hist.append({"epoch": ep, "train": tr / len(tl), "val": va})
        if va < best:
            best, bad = va, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= AE_CFG["patience"]:
                break
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model, {"best_val_loss": best, "epochs_run": len(hist), "history": hist}


def get_ae(seed: int, fs: str, device: str | None = None) -> AEEncoder:
    import torch
    use_layer1_models()
    from models.autoencoder import BenignAutoencoder
    device = torch_device(device)
    d = encoder_dir("ae", fs, seed)
    meta_f = d / "meta.json"
    if not meta_f.exists():
        set_seed(seed)
        ensure(d)
        Xs = get_scaler(seed, fs)(data.benign(seed, "train", fs).X)
        t0 = time.perf_counter()
        model, info = _train_ae(Xs, seed, device, d)
        info.update({"seconds": round(time.perf_counter() - t0, 1), "device": device, "input_dim": Xs.shape[1],
                     "cfg": dict(AE_CFG)})
        meta_f.write_text(json.dumps(info, indent=2), encoding="utf-8")
    meta = json.loads(meta_f.read_text(encoding="utf-8"))
    model = BenignAutoencoder(input_dim=meta["input_dim"], bottleneck_dim=AE_CFG["bottleneck"]).to(device)
    model.load_state_dict(torch.load(d / "ae_best.pt", map_location=device))
    return AEEncoder(model, device)


# ------------------------------------------------------------------ mixture deep SVDD
class SVDDEncoder:
    name = "svdd"

    def __init__(self, svdd):
        self.svdd = svdd

    @property
    def n_free(self):
        return 0

    @property
    def n_mono(self):
        return self.svdd.K + 1

    def features(self, Xs: np.ndarray) -> np.ndarray:
        dist = self.svdd.all_sphere_distances(Xs)
        return np.concatenate([dist, dist.min(axis=1, keepdims=True)], axis=1).astype(np.float32)


def _benign_clusters(Xs: np.ndarray, seed: int) -> tuple[list[np.ndarray], dict]:
    rng = np.random.default_rng(seed)
    Xe = Xs[rng.choice(len(Xs), min(SVDD_CFG["max_elbow"], len(Xs)), replace=False)]
    sil = {}
    for k in SVDD_CFG["k_range"]:
        lab = KMeans(n_clusters=k, random_state=seed, n_init=5, max_iter=200).fit_predict(Xe)
        si = rng.choice(len(Xe), min(10_000, len(Xe)), replace=False)
        sil[k] = float(silhouette_score(Xe[si], lab[si]))
    k_chosen = max((k for k in sil if k > SVDD_CFG["min_k_allowed"]), key=sil.get)
    assign = KMeans(n_clusters=k_chosen, random_state=seed, n_init=10).fit_predict(Xs)
    sizes = np.bincount(assign, minlength=k_chosen)
    largest = int(sizes.argmax())
    Xl = Xs[assign == largest]
    sub = KMeans(n_clusters=SVDD_CFG["k_split"], random_state=seed, n_init=10).fit_predict(Xl)
    clusters = [Xs[assign == k] for k in range(k_chosen) if k != largest] + \
               [Xl[sub == j] for j in range(SVDD_CFG["k_split"])]
    kept = [c for c in clusters if len(c) >= SVDD_CFG["min_size"]]
    info = {"silhouette": sil, "k_chosen": k_chosen,
            "cluster_sizes": sorted([len(c) for c in clusters], reverse=True), "k_in": len(kept)}
    return kept, info


def get_svdd(seed: int, fs: str, device: str | None = None) -> SVDDEncoder:
    use_layer1_models()
    from models.svdd import MixtureSVDD
    device = torch_device(device)
    d = encoder_dir("svdd", fs, seed)
    meta_f = d / "meta.json"

    def make(k_in, dim):
        return MixtureSVDD(K=k_in, input_dim=dim, embed_dim=SVDD_CFG["embed"], nu=SVDD_CFG["nu"],
                           lr=SVDD_CFG["lr"], epochs=SVDD_CFG["epochs"], batch_size=SVDD_CFG["batch"], device=device)

    if not meta_f.exists():
        set_seed(seed)
        ensure(d)
        Xs = get_scaler(seed, fs)(data.benign(seed, "train", fs).X)
        t0 = time.perf_counter()
        clusters, info = _benign_clusters(Xs, seed)
        t1 = time.perf_counter()
        svdd = make(info["k_in"], Xs.shape[1])
        svdd.fit(clusters)
        svdd.save(str(d / "svdd_model"))
        info.update({"seconds_kmeans": round(t1 - t0, 1), "seconds_svdd": round(time.perf_counter() - t1, 1),
                     "device": device, "input_dim": Xs.shape[1],
                     "cfg": {k: (list(v) if isinstance(v, range) else v) for k, v in SVDD_CFG.items()}})
        meta_f.write_text(json.dumps(info, indent=2), encoding="utf-8")
    meta = json.loads(meta_f.read_text(encoding="utf-8"))
    svdd = make(meta["k_in"], meta["input_dim"])
    svdd.load(str(d / "svdd_model"))
    return SVDDEncoder(svdd)


def get_encoder(name: str, seed: int, fs: str, device: str | None = None):
    return {"ae": get_ae, "svdd": get_svdd}[name](seed, fs, device)
