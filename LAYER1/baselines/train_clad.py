"""CLAD baseline (Wilkie et al., IEEE TNSM 2026), following the official code github.com/jackwilkie/CLOSR.

  python train_clad.py [--sets B1 B2 B3] [--seeds 0 1 2] [--folds ...]
  python train_clad.py --self-test        # checks the loss against the official formulation

  Architecture   ContrastiveMLP, 83 -> 4 x 1024 -> 8, no dropout
  Loss           CLADLoss(m=1.0, squared, alpha=0.5, eps=1e-8) on benign anchors
  Optimizer      AdamW (lr 1e-6, betas 0.9/0.999, weight decay 3e-7), warm-up and cosine schedule (peak 4.4e-6)
  Training       200 epochs, batch 4096, class-balanced sampling over the multiclass training labels
  Score          s(x) = -(z @ mu), mu = normalised mean embedding of the benign training flows

Output: <ZETA_ARTIFACTS>/baselines/{checkpoints,scores}/clad/<set>/seed_<s>/<campaign>.{pt,npz}
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Per-kernel defaults (can be overridden by CLI flags)
DEFAULT_SETS = ["B1", "B2", "B3"]
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_EPOCHS = 200
FS = "S0"

CLAD_CONFIG = {
    "neurons": [1024, 1024, 1024, 1024],
    "d_out": 8,
    "dropout": 0.0,
    "residual": False,
    "block_norm": False,
    "margin": 1.0,
    "squared": True,
    "alpha": 0.5,
    "eps": 1e-8,
    "batch_size": 4096,
    "init_lr": 1e-6,
    "peak_lr": 4.4e-6,
    "min_lr": 1e-6,
    "weight_decay": 3e-7,
    "betas": [0.9, 0.999],
    "warmup_fraction": 0.1,  # epochs // 10
    "epochs": DEFAULT_EPOCHS,
    "precision": "fp32",
    "scaler": "wf_data.Scaler(benign_train)",
}


def _detect_nvidia_gpus_without_torch() -> int:
    """Count GPUs via nvidia-smi before importing torch (fork-safe)."""
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        lines = [ln for ln in out.strip().splitlines() if ln.strip().startswith("GPU ")]
        return len(lines)
    except Exception:
        return 0


def _build_clad_modules():
    """Import torch and define exact CLAD model, loss, and LR scheduler."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ContrastiveMLP(nn.Module):
        def __init__(self, d_in: int, neurons=(1024, 1024, 1024, 1024), d_out: int = 8, dropout: float = 0.0):
            super().__init__()
            dims = [d_in] + list(neurons)
            blocks = []
            for i in range(len(dims) - 1):
                is_last = i == (len(dims) - 2)
                blocks.append(nn.Sequential(
                    nn.Linear(dims[i], dims[i + 1], bias=True),
                    nn.Identity() if is_last else nn.ReLU(),
                    nn.Identity(),
                    nn.Identity() if is_last else nn.Dropout(dropout),
                ))
            self.mlp = nn.Sequential(*blocks)
            self.proj = nn.Linear(dims[-1], d_out, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.mlp(x)
            return F.normalize(self.proj(h), p=2.0, dim=-1)

    class WarmupCosineSchedule:
        def __init__(self, optimizer, start_val: float, end_val: float, ref_val: float,
                     T_max: int, warmup_steps: int, plateau: bool = True):
            self.optimizer = optimizer
            self.start_val = start_val
            self.end_val = end_val
            self.ref_val = ref_val
            self.T_max = T_max
            self.warmup_steps = warmup_steps
            self.plateau = plateau
            self._steps = 0
            self._set_lr(start_val)

        def _set_lr(self, lr: float) -> None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

        def step(self) -> float:
            self._steps += 1
            if self.plateau and self._steps > self.T_max:
                val = self.end_val
            elif self._steps < self.warmup_steps:
                progress = float(self._steps) / float(max(1, self.warmup_steps))
                val = self.start_val + progress * (self.ref_val - self.start_val)
            else:
                denom = float(max(1, self.T_max - self.warmup_steps))
                progress = float(self._steps - self.warmup_steps) / denom
                val = self.end_val + (self.ref_val - self.end_val) * 0.5 * (1.0 + math.cos(progress * math.pi))
                val = min(self.end_val, val) if self.ref_val <= self.end_val else max(self.end_val, val)
            self._set_lr(val)
            return val

    def clad_loss_fast(z: torch.Tensor, y: torch.Tensor, target_class: int = 0,
                       margin: float = 1.0, alpha: float = 0.5, squared: bool = True, eps: float = 1e-8):
        zn = F.normalize(z, p=2.0, dim=-1)
        is_b = (y == target_class)
        if not is_b.any():
            return torch.tensor(0.0, device=z.device, requires_grad=True), 0.0
        dists = (1.0 - torch.mm(zn[is_b], zn.T)) * 0.5
        sim_mask = is_b.unsqueeze(0).expand_as(dists)
        sim_dists = dists * sim_mask
        n_sim = (sim_dists > eps).float().sum()
        sim_term = sim_dists.pow(2) if squared else sim_dists
        sim_loss = sim_term.sum() / (n_sim + eps)

        margin_t = torch.full_like(dists, margin)
        dissim_dists = torch.where(~sim_mask, dists, margin_t)
        dissim_loss = F.relu(margin - dissim_dists)
        if squared:
            dissim_loss = dissim_loss.pow(2)
        n_dissim = (dissim_loss > eps).float().sum()
        dissim_loss = dissim_loss.sum() / (n_dissim + eps)

        n_dissim_mask = (~sim_mask).sum().float()
        frac_pos = float((n_dissim / (n_dissim_mask + eps)).item())
        return alpha * sim_loss + (1.0 - alpha) * dissim_loss, frac_pos

    return ContrastiveMLP, WarmupCosineSchedule, clad_loss_fast


def _encode_multiclass_labels(labels: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    uniq_att = sorted(set(labels.tolist()) - {"BENIGN"})
    mapping = {"BENIGN": 0, **{lbl: i + 1 for i, lbl in enumerate(uniq_att)}}
    y_mc = np.fromiter((mapping[lbl] for lbl in labels), dtype=np.int64, count=len(labels))
    return y_mc, mapping


def _seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _embed_numpy(model, scaler, X_raw: np.ndarray, device, batch_size: int = 16384):
    import torch
    model.eval()
    X_s = scaler(X_raw)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X_s), batch_size):
            xb = torch.from_numpy(X_s[i:i + batch_size]).to(device, non_blocking=False)
            chunks.append(model(xb).cpu())
    return torch.cat(chunks, dim=0)


def _run_worker(gpu_id: int | None, tasks: list[tuple[str, int, str]], fs: str, epochs: int,
                scores_root: Path, ckpt_root: Path) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import torch
    import torch.nn.functional as F
    import wf_data as W

    ContrastiveMLP, WarmupCosineSchedule, clad_loss_fast = _build_clad_modules()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    d_in = len(W.FEATURES[fs])
    scaler_cache: dict[str, W.Scaler] = {}

    for bset, seed, fold in tasks:
        npz_path = scores_root / bset / f"seed_{seed}" / f"{fold}.npz"
        pt_path = ckpt_root / bset / f"seed_{seed}" / f"{fold}.pt"
        if npz_path.exists() and pt_path.exists():
            print(f"[GPU{gpu_id if gpu_id is not None else '-'}] skip {bset}/seed_{seed}/{fold}", flush=True)
            continue

        if bset not in scaler_cache:
            scaler_cache[bset] = W.Scaler(W.benign(bset, "train", fs).X)
        scaler = scaler_cache[bset]

        parts = W.load_fold(bset, fold, fs, with_test=False)
        X_tr_np = scaler(parts["train"].X)
        y_mc_np, label_map = _encode_multiclass_labels(parts["train"].label)

        _seed_everything(seed)
        model = ContrastiveMLP(
            d_in=d_in,
            neurons=tuple(CLAD_CONFIG["neurons"]),
            d_out=CLAD_CONFIG["d_out"],
            dropout=CLAD_CONFIG["dropout"],
        ).to(device)

        X_tr = torch.from_numpy(X_tr_np).to(device)
        y_mc = torch.from_numpy(y_mc_np).to(device)
        order = torch.argsort(y_mc)
        X_s = X_tr[order]
        y_s = y_mc[order]
        del X_tr, y_mc, order

        num_classes = len(label_map)
        counts = torch.bincount(y_s, minlength=num_classes)
        starts = torch.cumsum(counts, 0) - counts
        active_cls = torch.nonzero(counts > 0, as_tuple=False).squeeze(1)
        n_active = int(active_cls.numel())

        bsz = CLAD_CONFIG["batch_size"]
        steps_per_epoch = len(X_s) // bsz
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=CLAD_CONFIG["init_lr"],
            betas=tuple(CLAD_CONFIG["betas"]),
            weight_decay=CLAD_CONFIG["weight_decay"],
        )
        scheduler = WarmupCosineSchedule(
            optimizer,
            start_val=CLAD_CONFIG["init_lr"],
            end_val=CLAD_CONFIG["min_lr"],
            ref_val=CLAD_CONFIG["peak_lr"],
            T_max=epochs * steps_per_epoch,
            warmup_steps=max(1, (epochs // 10) * steps_per_epoch),
            plateau=True,
        )

        t_fit0 = time.perf_counter()
        last_loss, last_frac = 0.0, 0.0
        for ep in range(1, epochs + 1):
            model.train()
            ep_loss, ep_frac = 0.0, 0.0
            for _ in range(steps_per_epoch):
                cls_idx = active_cls[torch.randint(0, n_active, (bsz,), device=device)]
                off = (torch.rand(bsz, device=device) * counts[cls_idx].float()).long()
                idx = starts[cls_idx] + off
                xb, yb = X_s[idx], y_s[idx]

                z = model(xb)
                loss, frac_pos = clad_loss_fast(
                    z, yb,
                    target_class=0,
                    margin=CLAD_CONFIG["margin"],
                    alpha=CLAD_CONFIG["alpha"],
                    squared=CLAD_CONFIG["squared"],
                    eps=CLAD_CONFIG["eps"],
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                ep_loss += float(loss.item())
                ep_frac += frac_pos
            last_loss = ep_loss / steps_per_epoch
            last_frac = ep_frac / steps_per_epoch
            if ep == 1 or ep % 50 == 0 or ep == epochs:
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"[GPU{gpu_id if gpu_id is not None else '-'}] {bset} s={seed} {fold} "
                    f"ep={ep}/{epochs} loss={last_loss:.5f} frac_pos={last_frac:.3f} lr={lr_now:.2e}",
                    flush=True,
                )

        # Benign centroid over all benign train flows
        model.eval()
        with torch.no_grad():
            b_count = int(counts[0].item())
            z_sum = torch.zeros(CLAD_CONFIG["d_out"], dtype=torch.float64, device=device)
            for i in range(0, b_count, 16384):
                z_sum += model(X_s[i:min(i + 16384, b_count)]).double().sum(dim=0)
            centroid = F.normalize(z_sum.float(), p=2.0, dim=0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fit_s = time.perf_counter() - t_fit0
        del X_s, y_s, counts, starts

        # Score val + test (higher score = more anomalous = -(z @ centroid))
        t_score0 = time.perf_counter()
        val_z = _embed_numpy(model, scaler, parts["val"].X, device)
        val_score = -(val_z.double() @ centroid.cpu().double()).numpy()

        ys, ss, ls = [], [], []
        for tp in W.iter_test(bset, fold, fs, batch_size=200_000):
            tz = _embed_numpy(model, scaler, tp.X, device)
            ts = -(tz.double() @ centroid.cpu().double()).numpy()
            ys.append(tp.y)
            ss.append(ts)
            ls.append(tp.label)
        test_y = np.concatenate(ys)
        test_score = np.concatenate(ss)
        test_label = np.concatenate(ls)
        score_s = time.perf_counter() - t_score0

        W.save_scores(npz_path, parts["val"], val_score, test_y, test_score, test_label)

        pt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "centroid": centroid.cpu(),
            "d_in": d_in,
            "scaler_log_idx": scaler.log_idx,
            "scaler_mean": scaler.ss.mean_,
            "scaler_scale": scaler.ss.scale_,
            "label_map": label_map,
            "config": {**CLAD_CONFIG, "epochs": epochs, "fs": fs},
            "fit_s": float(fit_s),
            "score_s": float(score_s),
            "n_scored": int(len(test_y) + len(val_score)),
            "final_loss": float(last_loss),
            "final_frac_pos": float(last_frac),
            "gpu_name": gpu_name,
        }, pt_path)
        print(
            f"[GPU{gpu_id if gpu_id is not None else '-'}] DONE {bset}/seed_{seed}/{fold}: "
            f"fit={fit_s:.1f}s score={score_s:.1f}s loss={last_loss:.5f}",
            flush=True,
        )


def _measure_cpu_latencies(tasks: list[tuple[str, int, str]], fs: str,
                           scores_root: Path, ckpt_root: Path) -> None:

    import torch
    import wf_data as W

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    ContrastiveMLP, _, _ = _build_clad_modules()

    for bset, seed, fold in tasks:
        npz_path = scores_root / bset / f"seed_{seed}" / f"{fold}.npz"
        json_path = npz_path.with_suffix(".json")
        pt_path = ckpt_root / bset / f"seed_{seed}" / f"{fold}.pt"
        if not npz_path.exists() or not pt_path.exists() or json_path.exists():
            continue

        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        model = ContrastiveMLP(
            d_in=ckpt["d_in"],
            neurons=tuple(ckpt["config"]["neurons"]),
            d_out=ckpt["config"]["d_out"],
            dropout=ckpt["config"]["dropout"],
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        centroid = ckpt["centroid"].double()
        log_idx = ckpt["scaler_log_idx"]
        mean = ckpt["scaler_mean"]
        scale = ckpt["scaler_scale"]

        @torch.no_grad()
        def score_cpu(x_raw: np.ndarray) -> np.ndarray:
            x = x_raw.astype(np.float64, copy=True)
            x[:, log_idx] = np.sign(x[:, log_idx]) * np.log1p(np.abs(x[:, log_idx]))
            x = ((x - mean) / scale).astype(np.float32)
            z = model(torch.from_numpy(x))
            return -(z.double() @ centroid).numpy()

        parts = W.load_fold(bset, fold, fs, with_test=False)
        lat = W.measure_latency(score_cpu, parts["val"].X)
        W.save_meta(
            npz_path,
            model="clad",
            kind="supervised",
            fit_s=ckpt["fit_s"],
            score_s=ckpt["score_s"],
            n_scored=ckpt["n_scored"],
            gpu=ckpt["gpu_name"],
            **lat,
        )
        print(f"[CPU latency] clad {bset}/seed_{seed}/{fold}: {lat['latency_ms_median']:.4f} ms/flow", flush=True)


def run_self_test() -> None:
    import torch
    import torch.nn.functional as F

    ContrastiveMLP, WarmupCosineSchedule, clad_loss_fast = _build_clad_modules()
    model = ContrastiveMLP(d_in=83, neurons=(1024, 1024, 1024, 1024), d_out=8, dropout=0.0)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 3_243_016, f"Expected 3,243,016 params, got {n_params}"

    x = torch.randn(16, 83)
    z = model(x)
    assert z.shape == (16, 8)
    assert torch.allclose(z.norm(dim=-1), torch.ones(16), atol=1e-5)

    # Exact equivalence between full [B, B] official clad_calc and benign-sliced clad_loss_fast
    torch.manual_seed(0)
    z0 = F.normalize(torch.randn(128, 8), dim=-1)
    y0 = torch.randint(0, 14, (128,))
    y0[0] = 0

    def official_clad(z_in, y_in, margin=1.0, alpha=0.5, eps=1e-8):
        eq_pairs = torch.eq(y_in.unsqueeze(0), y_in.unsqueeze(1))
        sim_mask = torch.logical_and(eq_pairs, y_in.unsqueeze(0) == 0)
        dissim_mask = torch.logical_and(~eq_pairs, y_in.unsqueeze(1) == 0)
        zn = F.normalize(z_in, p=2.0, dim=-1)
        dists = (1.0 - torch.mm(zn, zn.T)) / 2.0
        sim_dists = dists * sim_mask
        margin_t = torch.full(dists.shape, margin, dtype=dists.dtype)
        dissim_dists = torch.where(dissim_mask, dists, margin_t)
        n_sim = (sim_dists > eps).float().sum()
        sim_loss = (sim_dists ** 2).sum() / (n_sim + eps)
        dissim_loss = F.relu(margin - dissim_dists) ** 2
        n_dissim = (dissim_loss > eps).float().sum()
        dissim_loss = dissim_loss.sum() / (n_dissim + eps)
        return alpha * sim_loss + (1.0 - alpha) * dissim_loss

    z1 = z0.clone().requires_grad_(True)
    z2 = z0.clone().requires_grad_(True)
    l1 = official_clad(z1, y0)
    l1.backward()
    l2, _ = clad_loss_fast(z2, y0)
    l2.backward()
    assert (l1 - l2).abs().item() < 1e-6
    assert (z1.grad - z2.grad).abs().max().item() < 1e-6

    # Schedule check
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    sched = WarmupCosineSchedule(opt, start_val=1e-6, end_val=1e-6, ref_val=4.4e-6, T_max=200, warmup_steps=20)
    assert math.isclose(opt.param_groups[0]["lr"], 1e-6, rel_tol=1e-9)
    for _ in range(20):
        lr_w = sched.step()
    assert math.isclose(lr_w, 4.4e-6, rel_tol=1e-6)
    for _ in range(180):
        lr_end = sched.step()
    assert math.isclose(lr_end, 1e-6, rel_tol=1e-6)
    print("SELF-TEST PASSED: architecture, loss/grad equivalence, and LR schedule verified.")


def main() -> None:
    import wf_data as W
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    scores_root, ckpt_root = W.Z.BASELINE_SCORES / "clad", W.Z.BASELINE_CKPTS / "clad"
    tasks = [(s, seed, f) for s in args.sets for seed in args.seeds for f in args.folds or W.FOLDS]
    n_gpus = _detect_nvidia_gpus_without_torch() if sys.platform.startswith("linux") else 0
    print(f"CLAD: {len(tasks)} cells, {args.epochs} epochs", flush=True)
    if n_gpus > 1 and len(tasks) > 1:
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=_run_worker, args=(g, tasks[g::n_gpus], FS, args.epochs, scores_root, ckpt_root))
                 for g in range(min(n_gpus, len(tasks)))]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise SystemExit(f"worker exited with code {p.exitcode}")
    else:
        _run_worker(None, tasks, FS, args.epochs, scores_root, ckpt_root)
    _measure_cpu_latencies(tasks, FS, scores_root, ckpt_root)


if __name__ == "__main__":
    main()
