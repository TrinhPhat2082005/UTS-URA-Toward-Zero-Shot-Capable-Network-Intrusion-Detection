"""Seed-0 RF depth ablation with frozen parameters; all outputs are separate.

Default max_depth=8 bounds each binary tree to at most 256 leaves. This is a
predeclared speed/capacity diagnostic, not a depth selected on held-out recall.
The unrestricted RF pilot remains the comparison baseline.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

LAYER1 = Path(__file__).resolve().parents[1]
CODE = LAYER1 / "03_training_improved"
ART = LAYER1 / "artifacts_temporal"
FOLDS = ["Web", "SSH", "Slowloris", "LOIC-UDP", "Bot", "Infiltration", "P1_http_flood"]


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


@contextmanager
def pause_baseline(output):
    import psutil
    suspended = []
    try:
        status = json.loads((ART / "pilot_seed0" / "status.json").read_text())
        if status.get("state") == "running":
            parent = psutil.Process(status["pid"])
            if "pilot_temporal_seed.py" not in " ".join(parent.cmdline()):
                raise RuntimeError("baseline PID mismatch")
            parent.suspend()
            suspended.append(parent)
            for child in parent.children(recursive=True):
                try:
                    child.suspend()
                    suspended.append(child)
                except psutil.NoSuchProcess:
                    pass
        save(output / "baseline_pause.json", {"state": "paused", "pids": [p.pid for p in suspended],
                                               "started_at_utc": now()})
        yield
    finally:
        for proc in reversed(suspended):
            try:
                if proc.is_running():
                    proc.resume()
            except psutil.NoSuchProcess:
                pass
        save(output / "baseline_pause.json", {"state": "resumed", "pids": [p.pid for p in suspended],
                                               "resumed_at_utc": now()})


def latency(est, samples):
    import numpy as np
    import shap
    from threadpoolctl import threadpool_limits
    old_jobs = est.n_jobs
    est.set_params(n_jobs=1)
    with threadpool_limits(limits=1):
        explainer = shap.TreeExplainer(est, feature_perturbation="tree_path_dependent", model_output="raw")
        first = np.asarray(explainer.shap_values(samples[:1], approximate=False, check_additivity=False))
        err = float(np.max(np.abs(first.sum(axis=1) + explainer.expected_value - est.predict_proba(samples[:1]))))
        if err > 1e-5:
            raise RuntimeError(f"SHAP additivity failure: {err}")
        for i in range(2):
            explainer.shap_values(samples[i:i+1], approximate=False, check_additivity=False)
        times = []
        for row in samples:
            start = time.perf_counter()
            explainer.shap_values(row[None, :], approximate=False, check_additivity=False)
            times.append((time.perf_counter() - start) * 1000)
    est.set_params(n_jobs=old_jobs)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)),
            "calls": len(times), "warmup": 2, "threads": 1, "additivity_error": err, "raw_ms": times}


def worker(args):
    import joblib
    import numpy as np
    sys.path.insert(0, str(CODE))
    import data
    import encoders
    import tree_configs as TC
    from common import SPLITS
    min_leaf = getattr(args, "min_leaf", None)
    name = f"rf_minleaf{min_leaf}_fixedcfg" if min_leaf is not None else f"rf_depth{args.depth}_fixedcfg"
    out = ART / "scores" / name / "S1" / "seed_0" / f"{args.fold}.npz"
    md = ART / "models" / name / "S1" / "seed_0" / args.fold
    if out.exists():
        print(f"SKIP {args.fold}: committed scores exist", flush=True)
        return
    cfg_file = LAYER1 / "artifacts_improved" / "tuning" / "S1" / "seed_0" / args.fold / "best.json"
    cfg = json.loads(cfg_file.read_text())["rf"]["cfg"]
    if not (ART / "encoders" / "seed_0" / "S1" / "scaler" / "scaler.pkl").exists():
        raise RuntimeError("missing temporal seed-0 scaler")
    parts = data.fold_a(0, args.fold, "S1", include_test=False)
    scaler = encoders.get_scaler(0, "S1")
    Xtr, Xva = scaler(parts["train"].X), scaler(parts["val"].X)
    ytr, yva = parts["train"].y, parts["val"].y
    val_label = parts["val"].label.astype(str)
    rows = {k: len(v) for k, v in parts.items()}
    est = TC.make_model("rf", cfg, 0, ytr, Xtr.shape[1], final=True)
    est.set_params(max_depth=None if min_leaf is not None else args.depth)
    if min_leaf is not None:
        est.set_params(min_samples_leaf=min_leaf)
    print(f"FIT {args.fold} depth={est.max_depth} min_samples_leaf={est.min_samples_leaf} params={est.get_params()}", flush=True)
    start = time.perf_counter()
    est.fit(Xtr, ytr)
    fit_s = time.perf_counter() - start
    del Xtr, parts, ytr
    data.clear_cache()
    gc.collect()
    start = time.perf_counter()
    val_s = est.predict_proba(Xva)[:, 1].astype(np.float32)
    scores, ys, labels = [], [], []
    for part in data.iter_test_a(0, args.fold, "S1", 100_000):
        scores.append(est.predict_proba(scaler(part.X))[:, 1].astype(np.float32))
        ys.append(part.y)
        labels.append(part.label.astype(str))
    test_s, test_y, test_label = np.concatenate(scores), np.concatenate(ys), np.concatenate(labels)
    score_s = time.perf_counter() - start
    for arr in (val_s, test_s):
        if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
            raise RuntimeError("invalid probabilities")
    md.mkdir(parents=True, exist_ok=True)
    joblib.dump(est, md / "model.joblib", compress=3)
    check = joblib.load(md / "model.joblib")
    np.testing.assert_allclose(check.predict_proba(Xva[:128])[:, 1], val_s[:128], atol=1e-7, rtol=1e-5)
    del check
    sample_ids = np.random.default_rng(20261123).choice(np.flatnonzero(yva == 1), 12, replace=False)
    samples = Xva[sample_ids]
    timings = {"capped": latency(est, samples)}
    base_file = ART / "models" / "rf_pilot_fixedcfg" / "S1" / "seed_0" / args.fold / "model.joblib"
    if base_file.exists():
        baseline = joblib.load(base_file)
        timings["unrestricted_same_samples"] = latency(baseline, samples)
        del baseline
    meta = {"model": name, "seed": 0, "fold": args.fold, "max_depth": est.max_depth,
            "only_changed_parameter": "min_samples_leaf" if min_leaf is not None else "max_depth", "cfg": cfg, "cfg_source": str(cfg_file),
            "params": est.get_params(), "seconds": {"fit": fit_s, "score": score_s},
            "rows": {**rows, "test": len(test_y)}, "split_root": str(SPLITS),
            "leaves_mean": float(np.mean([t.tree_.n_leaves for t in est.estimators_])),
            "depth_mean": float(np.mean([t.tree_.max_depth for t in est.estimators_])),
            "shap_timing": timings, "checkpoint_prediction_check": "passed"}
    if min_leaf is not None:
        counts = np.concatenate([t.tree_.n_node_samples[t.tree_.children_left == -1] for t in est.estimators_])
        impurities = np.concatenate([t.tree_.impurity[t.tree_.children_left == -1] for t in est.estimators_])
        meta["leaf_support"] = {"definition": "unique bootstrap training samples per terminal leaf; leaves pooled without traffic weighting",
                                "quantiles": {str(q): float(np.quantile(counts, q)) for q in [0, .1, .5, .9, 1]},
                                "pure_leaf_fraction": float((impurities < 1e-12).mean())}
    save(md / "meta.json", meta)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, val_score=val_s, val_y=yva, val_label=val_label,
                        test_score=test_s, test_y=test_y, test_label=test_label)
    tmp.replace(out)
    print(f"DONE {args.fold}: fit={fit_s:.1f}s SHAP={timings['capped']['median_ms']:.3f}ms", flush=True)


def report(depth, output):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_curve
    rows = []

    def metrics(path):
        with np.load(path) as z:
            tau = np.quantile(z["val_score"][z["val_y"] == 0], .995, method="higher")
            fpr, tpr, _ = roc_curve(z["test_y"], z["test_score"], drop_intermediate=False)
            return {"recall": float((z["test_score"][z["test_y"] == 1] >= tau).mean()),
                    "fpr_test": float((z["test_score"][z["test_y"] == 0] >= tau).mean()),
                    "known_val_recall": float((z["val_score"][z["val_y"] == 1] >= tau).mean()),
                    "matched_test_fpr_le_0.5pct_recall": float(tpr[fpr <= .005].max())}

    for fold in FOLDS:
        p = ART / "scores" / f"rf_depth{depth}_fixedcfg" / "S1" / "seed_0" / f"{fold}.npz"
        if not p.exists():
            continue
        m = json.loads((ART / "models" / f"rf_depth{depth}_fixedcfg" / "S1" / "seed_0" / fold / "meta.json").read_text())
        row = {"fold": fold, "seed": 0, "max_depth": depth, **{f"capped_{k}": v for k,v in metrics(p).items()},
               "capped_fit_seconds": m["seconds"]["fit"], "capped_shap_ms": m["shap_timing"]["capped"]["median_ms"]}
        base = ART / "scores" / "rf_pilot_fixedcfg" / "S1" / "seed_0" / f"{fold}.npz"
        if base.exists():
            with np.load(base) as b, np.load(p) as c:
                for key in ("val_y", "val_label", "test_y", "test_label"):
                    np.testing.assert_array_equal(b[key], c[key])
            bm = json.loads((ART / "models" / "rf_pilot_fixedcfg" / "S1" / "seed_0" / fold / "meta.json").read_text())
            row.update({f"unrestricted_{k}": v for k,v in metrics(base).items()})
            row["delta_recall_percentage_points"] = 100 * (row["capped_recall"] - row["unrestricted_recall"])
            row["unrestricted_fit_seconds"] = bm["seconds"]["fit"]
            row["fit_speedup"] = bm["seconds"]["fit"] / row["capped_fit_seconds"]
            if "unrestricted_same_samples" in m["shap_timing"]:
                row["unrestricted_shap_ms"] = m["shap_timing"]["unrestricted_same_samples"]["median_ms"]
                row["shap_speedup"] = row["unrestricted_shap_ms"] / row["capped_shap_ms"]
        rows.append(row)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output / "comparison.csv", index=False)
        print(df.to_string(index=False), flush=True)
        save(output / "results.json", rows)


def driver(args):
    import psutil
    output = ART / f"rf_depth{args.depth}_pilot_seed0"
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    if status_path.exists():
        old = json.loads(status_path.read_text())
        if old.get("state") == "running" and psutil.pid_exists(old["pid"]):
            raise RuntimeError("depth pilot already running")
    save(output / "plan.json", {"depth": args.depth, "seed": 0, "folds": args.folds,
         "only_changed_model_parameter": "max_depth", "trees": 500,
         "rationale": "predeclared binary-tree depth bound: depth8 => at most256 leaves, reduced TreeSHAP cost; validate actual latency",
         "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "started_at_utc": now()})
    env = dict(os.environ)
    env.update({"UTS_IMPROVED_SPLITS": str(LAYER1 / "data_temporal"), "UTS_L1I_ART": str(ART),
                "UTS_L1I_THREADS": "4", "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    state = {"state": "running", "pid": os.getpid(), "max_depth": args.depth, "seed": 0,
             "completed_folds": [], "total_folds": len(args.folds), "started_at_utc": now()}
    try:
        with pause_baseline(output):
            for fold in args.folds:
                state.update(task=fold, task_started_at_utc=now(), log=str(output / f"{fold}.log"))
                with Path(state["log"]).open("a", encoding="utf-8") as log:
                    child = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "--worker",
                        "--depth", str(args.depth), "--fold", fold], cwd=LAYER1.parent, env=env,
                        stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    state["child_pid"] = child.pid
                    while child.poll() is None:
                        state["updated_at_utc"] = now()
                        save(status_path, state)
                        time.sleep(10)
                    if child.returncode:
                        raise RuntimeError(f"{fold} failed: {state['log']}")
                state["completed_folds"].append(fold)
                report(args.depth, output)
                print(f"{now()} DONE {fold}", flush=True)
        state.update(state="complete", task="complete", child_pid=None, completed_at_utc=now())
        save(status_path, state)
    except BaseException as exc:
        state.update(state="failed", error=str(exc), updated_at_utc=now())
        save(status_path, state)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--folds", nargs="+", choices=FOLDS, default=FOLDS)
    ap.add_argument("--fold", choices=FOLDS)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--min-leaf", type=int, help="worker only: vary min_samples_leaf with max_depth=None")
    args = ap.parse_args()
    if args.min_leaf is not None and (not args.worker or args.min_leaf < 1):
        ap.error("--min-leaf requires --worker and a positive value")
    if not 1 <= args.depth <= 32:
        raise ValueError("depth must be 1..32")
    worker(args) if args.worker else driver(args)


if __name__ == "__main__":
    main()
