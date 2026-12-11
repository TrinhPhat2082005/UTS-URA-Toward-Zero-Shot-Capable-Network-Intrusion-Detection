"""Fixed seed-0 RF depth sweep; sequential workers, no tuning or encoder fitting."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts_temporal"
OUT = ART / "rf_capacity_sweep_seed0"
FOLDS = ["Web", "SSH", "Slowloris", "LOIC-UDP"]
DEPTHS = [8, 12, 16, 24, None]
AXIS = "depth"
AXIS_PARAMETER = "max_depth"
WORKER = Path(__file__).with_name("run_rf_depth_pilot.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def paths(depth, fold):
    name = "rf_pilot_fixedcfg" if depth is None else f"rf_depth{depth}_fixedcfg"
    return (ART / "scores" / name / "S1" / "seed_0" / f"{fold}.npz",
            ART / "models" / name / "S1" / "seed_0" / fold)


def validate(depth, fold):
    import numpy as np
    score, model = paths(depth, fold)
    base_score, base_model = paths(None, fold)
    m = json.loads((model / "meta.json").read_text())
    b = json.loads((base_model / "meta.json").read_text())
    assert m["cfg"] == b["cfg"], (depth, fold, "cfg mismatch")
    assert Path(m["split_root"]).resolve() == (ROOT / "data_temporal").resolve()
    assert str(m["params"]["max_depth"]) == str(depth)
    for key, value in b["params"].items():
        if key != "max_depth":
            assert str(m["params"][key]) == str(value), (depth, fold, key)
    assert (model / "model.joblib").exists()
    with np.load(score, allow_pickle=False) as z, np.load(base_score, allow_pickle=False) as ref:
        for k in ("val_y", "test_y", "val_label", "test_label"):
            np.testing.assert_array_equal(z[k], ref[k])
        for role in ("val", "test"):
            a = z[f"{role}_score"]
            assert len(a) == len(z[f"{role}_y"])
            assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
    return {"depth": depth, "fold": fold, "score_sha256": digest(score),
            "model_sha256": digest(model / "model.joblib"), "validated_at_utc": now()}


def report():
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_curve
    days = pd.read_parquet(ROOT / "data_temporal/seed_0/benign_test.parquet", columns=["day"])["day"].to_numpy()
    rows, daily, quantiles = [], [], []
    for depth in DEPTHS:
        for fold in FOLDS:
            score, folder = paths(depth, fold)
            if not score.exists():
                continue
            meta = json.loads((folder / "meta.json").read_text())
            with np.load(score, allow_pickle=False) as z:
                vb = z["val_score"][z["val_y"] == 0]
                tb = z["test_score"][z["test_y"] == 0]
                attack = z["test_score"][z["test_y"] == 1]
                known = z["val_score"][z["val_y"] == 1]
                assert len(tb) == len(days)
                fpr, tpr, _ = roc_curve(z["test_y"], z["test_score"], drop_intermediate=False)
            label = "None" if depth is None else str(depth)
            for population, scores in [("benign_val", vb), ("benign_test", tb), ("unseen_attack_test", attack)]:
                for q in [0, .01, .1, .5, .9, .99, .995, 1]:
                    quantiles.append(dict(**{AXIS: label}, fold=fold, population=population, quantile=q,
                                          score=float(np.quantile(scores, q))))
            for alpha in [.001, .005, .01]:
                tau = float(np.quantile(vb, 1-alpha, method="higher"))
                rows.append(dict(**{AXIS: label}, fold=fold, alpha=alpha, tau=tau,
                    calibration_fp=int((vb >= tau).sum()), calibration_n=len(vb), calibration_fpr=float((vb >= tau).mean()),
                    test_fp=int((tb >= tau).sum()), test_n=len(tb), test_fpr=float((tb >= tau).mean()),
                    zero_shot_recall=float((attack >= tau).mean()), known_validation_recall=float((known >= tau).mean()),
                    retrospective_test_roc_recall=float(tpr[fpr <= alpha].max()),
                    fit_seconds=meta["seconds"]["fit"], batch_score_seconds=meta["seconds"]["score"],
                    mean_depth=meta["depth_mean"], mean_leaves=meta["leaves_mean"],
                    model_bytes=(folder / "model.joblib").stat().st_size,
                    shap_ms=meta.get("shap_timing", {}).get("capped", {}).get("median_ms")))
                for day in np.unique(days):
                    mask = days == day
                    daily.append(dict(**{AXIS: label}, fold=fold, alpha=alpha, source_capture_day=str(day),
                                      fp=int((tb[mask] >= tau).sum()), n=int(mask.sum()), fpr=float((tb[mask] >= tau).mean())))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(daily).to_csv(OUT / "fpr_by_day.csv", index=False)
    pd.DataFrame(quantiles).to_csv(OUT / "score_quantiles.csv", index=False)
    from evaluate_frozen_threshold_drift import table
    view = frame[frame.alpha == .005][["fold", AXIS, "zero_shot_recall", "test_fpr", "calibration_fpr", "retrospective_test_roc_recall", "mean_depth", "mean_leaves"]]
    (OUT / "summary.md").write_text(f"# RF {AXIS} sweep, seed 0\n\nUpdated " + now() + "\n\n"
        f"Exploratory mechanism analysis, not configuration selection. Frozen per-fold hyperparameters except {AXIS_PARAMETER}.\n"
        "Primary tau is q99.5 of benign validation (higher), rule >=, unchanged from the pilot. Rates below are fractions.\n"
        "Retrospective test ROC is a diagnostic only. Known recall is validation, not independent testing.\n"
        "Existing baseline checkpoints reused. SHAP medians are diagnostic 12-call timings; missing baseline timings are not zero.\n\n"
        + table(view) + "\n", encoding="utf-8")


def main():
    import argparse
    import psutil
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    state_path = OUT / "status.json"
    if state_path.exists():
        old = json.loads(state_path.read_text())
        if old.get("state") == "running" and psutil.pid_exists(old["pid"]):
            raise RuntimeError("sweep already running")
    for file in [ART / "status.json", ART / "pilot_seed0/status.json"]:
        s = json.loads(file.read_text())
        if s.get("state") == "running" and psutil.pid_exists(s["pid"]):
            raise RuntimeError(f"another training run is active: {file}")
    config = json.loads((ART / "pilot_seed0/config.json").read_text())
    manifest_path = ROOT / "data_temporal/manifest.json"
    assert digest(manifest_path) == config["split_manifest_sha256"]
    manifest = json.loads(manifest_path.read_text())
    for rel, info in manifest["seeds"]["0"]["files"].items():
        if digest(ROOT / "data_temporal" / rel) != info["sha256"]:
            raise RuntimeError(f"split changed: {rel}")
    reused = [validate(depth, fold) for depth in [8, None] for fold in FOLDS]
    print("PREFLIGHT_OK: split checksums and 8 reused model/score pairs verified", flush=True)
    if args.preflight:
        return
    env = dict(os.environ)
    env.update(UTS_IMPROVED_SPLITS=str(ROOT / "data_temporal"), UTS_L1I_ART=str(ART),
               UTS_L1I_THREADS="4", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    save(OUT / "plan.json", dict(depths=DEPTHS, folds=FOLDS, seed=0, trees=500,
        only_changed_parameter="max_depth", threshold="q99.5 higher, >=; no test recalibration",
        new_fit_count=12, worker_sha256=digest(WORKER), controller_sha256=digest(Path(__file__)),
        split_manifest_sha256=digest(manifest_path), reused=reused, created_at_utc=now()))
    state = dict(state="running", pid=os.getpid(), started_at_utc=now(), completed=[], expected_new_fits=12)
    save(state_path, state)
    try:
        report()
        for depth in [12, 16, 24]:
            for fold in FOLDS:
                score, _ = paths(depth, fold)
                if not score.exists():
                    logpath = OUT / f"depth{depth}_{fold}.log"
                    with logpath.open("a", encoding="utf-8") as log:
                        proc = subprocess.Popen([sys.executable, "-u", str(WORKER), "--worker", "--depth", str(depth), "--fold", fold],
                            cwd=ROOT.parent, env=env, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                        state.update(depth=depth, fold=fold, child_pid=proc.pid, log=str(logpath), task_started_at_utc=now())
                        while proc.poll() is None:
                            state.update(updated_at_utc=now(), available_ram_gb=round(psutil.virtual_memory().available/2**30, 2))
                            save(state_path, state)
                            time.sleep(10)
                        if proc.returncode:
                            raise RuntimeError(f"worker failed: {logpath}")
                state["completed"].append(validate(depth, fold))
                report()
                save(state_path, state)
                print(f"DONE depth={depth} {fold}", flush=True)
        state.update(state="complete", child_pid=None, completed_at_utc=now())
        save(state_path, state)
    except BaseException as exc:
        state.update(state="failed", error=str(exc), updated_at_utc=now())
        save(state_path, state)
        raise


if __name__ == "__main__":
    main()
