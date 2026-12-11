"""Seed-0 RF leaf-support sweep: 1 (reused), 10, 100; depth None, all else frozen."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_rf_capacity_sweep as shared

ROOT, ART = shared.ROOT, shared.ART
OUT = ART / "rf_minleaf_sweep_seed0"
FOLDS = shared.FOLDS
LEVELS = [1, 10, 100]
WORKER = Path(__file__).with_name("run_rf_depth_pilot.py")
save, digest, now = shared.save, shared.digest, shared.now


def paths(level, fold):
    name = "rf_pilot_fixedcfg" if level == 1 else f"rf_minleaf{level}_fixedcfg"
    return (ART / "scores" / name / "S1/seed_0" / f"{fold}.npz",
            ART / "models" / name / "S1/seed_0" / fold)


def validate(level, fold):
    import numpy as np
    score, model = paths(level, fold)
    base_score, base_model = paths(1, fold)
    m = json.loads((model / "meta.json").read_text())
    b = json.loads((base_model / "meta.json").read_text())
    if m["cfg"] != b["cfg"] or Path(m["split_root"]).resolve() != (ROOT / "data_temporal").resolve():
        raise RuntimeError("configuration/split mismatch")
    if str(m["params"]["min_samples_leaf"]) != str(level) or str(m["params"]["max_depth"]) != "None":
        raise RuntimeError("leaf/depth mismatch")
    for key, value in b["params"].items():
        if key != "min_samples_leaf" and str(m["params"][key]) != str(value):
            raise RuntimeError(f"unexpected changed parameter: {key}")
    with np.load(score, allow_pickle=False) as z, np.load(base_score, allow_pickle=False) as ref:
        for key in ("val_y", "test_y", "val_label", "test_label"):
            np.testing.assert_array_equal(z[key], ref[key])
        for role in ("val", "test"):
            a = z[f"{role}_score"]
            if len(a) != len(z[f"{role}_y"]) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                raise RuntimeError("invalid probabilities")
    return dict(min_samples_leaf=level, fold=fold, score_sha256=digest(score),
                model_sha256=digest(model / "model.joblib"), validated_at_utc=now())


def report():
    shared.OUT, shared.DEPTHS, shared.paths = OUT, LEVELS, paths
    shared.AXIS = shared.AXIS_PARAMETER = "min_samples_leaf"
    shared.report()


def main():
    import psutil
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    state_path = OUT / "status.json"
    for file in [state_path, ART / "status.json", ART / "pilot_seed0/status.json", ART / "rf_capacity_sweep_seed0/status.json"]:
        if file.exists():
            state = json.loads(file.read_text())
            if state.get("state") == "running" and psutil.pid_exists(state["pid"]):
                raise RuntimeError(f"training already running: {file}")
    manifest_path = ROOT / "data_temporal/manifest.json"
    config = json.loads((ART / "pilot_seed0/config.json").read_text())
    if digest(manifest_path) != config["split_manifest_sha256"]:
        raise RuntimeError("manifest changed")
    manifest = json.loads(manifest_path.read_text())
    for rel, info in manifest["seeds"]["0"]["files"].items():
        if digest(ROOT / "data_temporal" / rel) != info["sha256"]:
            raise RuntimeError(f"split changed: {rel}")
    reused = [validate(1, fold) for fold in FOLDS]
    print("PREFLIGHT_OK: split hashes, 4 baseline checkpoints/scores, and fixed parameters", flush=True)
    if args.preflight:
        return
    env = dict(os.environ)
    env.update(UTS_IMPROVED_SPLITS=str(ROOT / "data_temporal"), UTS_L1I_ART=str(ART),
               UTS_L1I_THREADS="4", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    save(OUT / "plan.json", dict(min_samples_leaf=LEVELS, max_depth=None, folds=FOLDS, seed=0, trees=500,
        only_changed_parameter="min_samples_leaf", threshold="q99.5 higher, >=; no test recalibration",
        new_fit_count=8, worker_sha256=digest(WORKER), controller_sha256=digest(Path(__file__)),
        report_source_sha256=digest(Path(shared.__file__)), split_manifest_sha256=digest(manifest_path),
        reused=reused, created_at_utc=now()))
    state = dict(state="running", pid=os.getpid(), started_at_utc=now(), completed=[], expected_new_fits=8)
    save(state_path, state)
    try:
        report()
        for level in [10, 100]:
            for fold in FOLDS:
                score, _ = paths(level, fold)
                if not score.exists():
                    logpath = OUT / f"minleaf{level}_{fold}.log"
                    with logpath.open("a", encoding="utf-8") as log:
                        proc = subprocess.Popen([sys.executable, "-u", str(WORKER), "--worker", "--min-leaf", str(level), "--fold", fold],
                            cwd=ROOT.parent, env=env, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                        state.update(min_samples_leaf=level, fold=fold, child_pid=proc.pid,
                                     log=str(logpath), task_started_at_utc=now())
                        while proc.poll() is None:
                            state.update(updated_at_utc=now(), available_ram_gb=round(psutil.virtual_memory().available/2**30, 2))
                            save(state_path, state)
                            time.sleep(10)
                        if proc.returncode:
                            raise RuntimeError(f"worker failed: {logpath}")
                state["completed"].append(validate(level, fold))
                report()
                save(state_path, state)
                print(f"DONE min_samples_leaf={level} {fold}", flush=True)
        state.update(state="complete", child_pid=None, completed_at_utc=now())
        save(state_path, state)
    except BaseException as exc:
        state.update(state="failed", error=str(exc), updated_at_utc=now())
        save(state_path, state)
        raise


if __name__ == "__main__":
    main()
