"""Fit only P1_http_flood seed0 using the exact selected Web RF hyperparameters."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_rf_range_tuning as runner

ROOT, ART = runner.ROOT, runner.ART
OUT = ART / "rf_webcfg_p1_seed0"
SOURCE = ART / "rf_range_tuning_seed0/Web/best.json"
FOLD = "P1_http_flood"
save, now, digest = runner.save, runner.now, runner.digest


def report():
    import numpy as np
    import pandas as pd
    from evaluate_frozen_threshold_drift import table
    score = OUT / "scores/rf_range_tuned/S1/seed_0" / f"{FOLD}.npz"
    model = OUT / "models/rf_range_tuned/S1/seed_0" / FOLD
    meta = json.loads((model / "meta.json").read_text())
    days = pd.read_parquet(ROOT / "data_temporal/seed_0/benign_test.parquet", columns=["day"])["day"].to_numpy()
    rows, daily = [], []
    with np.load(score, allow_pickle=False) as z:
        vb = z["val_score"][z["val_y"] == 0]
        known = z["val_score"][z["val_y"] == 1]
        tb = z["test_score"][z["test_y"] == 0]
        target = z["test_score"][z["test_y"] == 1]
        if len(tb) != len(days):
            raise RuntimeError("test benign count mismatch")
        for alpha in [.001, .005, .01]:
            tau = float(np.quantile(vb, 1-alpha, method="higher"))
            rows.append(dict(alpha=alpha, threshold=tau, calibration_n=len(vb), calibration_fp=int((vb >= tau).sum()),
                calibration_fpr=float((vb >= tau).mean()), test_benign_n=len(tb), test_fp=int((tb >= tau).sum()),
                test_fpr=float((tb >= tau).mean()), heldout_attack_n=len(target), heldout_attack_tp=int((target >= tau).sum()),
                heldout_attack_recall=float((target >= tau).mean()), known_validation_recall=float((known >= tau).mean())))
            for day in np.unique(days):
                q = days == day
                daily.append(dict(alpha=alpha, source_capture_day=str(day), benign_n=int(q.sum()),
                                  fp=int((tb[q] >= tau).sum()), fpr=float((tb[q] >= tau).mean())))
    df, dd = pd.DataFrame(rows), pd.DataFrame(daily)
    df.to_csv(OUT / "metrics.csv", index=False)
    dd.to_csv(OUT / "fpr_by_day.csv", index=False)
    view = df.copy()
    for key in ["alpha", "calibration_fpr", "test_fpr", "heldout_attack_recall", "known_validation_recall"]:
        view[key] *= 100
    (OUT / "summary.md").write_text("# RF frozen Web configuration → P1_http_flood, seed 0\n\n"
        "Only P1 is fitted. Same temporal split/scaler, no RF retuning, no XGB or encoder fitting. "
        "All rates in the table are %. Threshold: existing benign-val quantile higher, >=. "
        "Known recall is validation recall.\n\n"
        "IMPORTANT INTERPRETATION: Web configuration selection used P1 as an inner target. "
        "P1 is excluded from this model's fitting, but this is not a hyperparameter-selection-independent zero-shot test. "
        "Treat this as the requested exploratory transfer of a frozen configuration.\n\n"
        + table(view) + "\n\nFit seconds: " + str(meta["seconds"]["fit"]) + "\n\n"
        "Diagnostic exact SHAP median (12 calls): " + str(meta["shap_timing"]["median_ms"]) + " ms\n", encoding="utf-8")
    print(view.to_string(index=False), flush=True)


def worker():
    plan = json.loads((OUT / "plan.json").read_text())
    runner.ART = OUT  # Output isolation only; common/data/encoder roots remain the original temporal roots.
    runner.refit(FOLD, plan["cfg"])
    path = OUT / "models/rf_range_tuned/S1/seed_0" / FOLD / "meta.json"
    meta = json.loads(path.read_text())
    source_meta = json.loads((ART / "models/rf_range_tuned/S1/seed_0/Web/meta.json").read_text())
    if meta["params"] != source_meta["params"]:
        raise RuntimeError("fitted estimator parameters differ from selected Web RF")
    meta.update(configuration_source=str(SOURCE), configuration_source_sha256=plan["source_sha256"],
                experiment="frozen_Web_config_to_P1_only", retuned_on_P1=False,
                selection_independent_of_P1=False)
    save(path, meta)
    report()


def driver():
    import psutil
    OUT.mkdir(parents=True, exist_ok=True)
    for path in [ART / "rf_range_tuning_seed0/status.json", OUT / "status.json"]:
        if path.exists():
            s = json.loads(path.read_text())
            if s.get("state") == "running" and psutil.pid_exists(s["pid"]):
                raise RuntimeError(f"training is already active: {path}")
    source = json.loads(SOURCE.read_text())
    cfg = source["selected"]["cfg"]
    wm = json.loads((ART / "models/rf_range_tuned/S1/seed_0/Web/meta.json").read_text())
    if cfg != wm["cfg"]:
        raise RuntimeError("selected configuration vs Web checkpoint mismatch")
    manifest = ROOT / "data_temporal/manifest.json"
    previous_plan = json.loads((ART / "rf_range_tuning_seed0/plan.json").read_text())
    if digest(manifest) != previous_plan["split_manifest_sha256"]:
        raise RuntimeError("split manifest changed")
    for rel, info in json.loads(manifest.read_text())["seeds"]["0"]["files"].items():
        if digest(ROOT / "data_temporal" / rel) != info["sha256"]:
            raise RuntimeError(f"split changed: {rel}")
    scaler = ART / "encoders/seed_0/S1/scaler/scaler.pkl"
    if digest(scaler) != previous_plan["scaler_sha256"]:
        raise RuntimeError("scaler changed")
    save(OUT / "plan.json", dict(fold=FOLD, seed=0, cfg=cfg, exact_params=wm["params"], source=str(SOURCE),
         source_sha256=digest(SOURCE), split_manifest_sha256=digest(manifest), scaler_sha256=digest(scaler),
         script_sha256=digest(Path(__file__)), refit_source_sha256=digest(Path(runner.__file__)),
         only_one_full_training_fit=True, retuning=False, selection_independent_of_P1=False, created_at_utc=now()))
    status = dict(state="running", pid=os.getpid(), fold=FOLD, seed=0, cfg=cfg, started_at_utc=now())
    status_path = OUT / "status.json"
    save(status_path, status)
    try:
        logpath = OUT / "P1_http_flood.log"
        with logpath.open("a", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "--worker"], cwd=ROOT.parent,
                stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            status.update(child_pid=proc.pid, log=str(logpath))
            while proc.poll() is None:
                status.update(updated_at_utc=now(), available_ram_gb=round(psutil.virtual_memory().available/2**30, 2))
                save(status_path, status)
                time.sleep(10)
            if proc.returncode:
                raise RuntimeError(f"P1 worker failed: {logpath}")
        status.update(state="complete", child_pid=None, completed_at_utc=now())
        save(status_path, status)
    except BaseException as exc:
        status.update(state="failed", error=str(exc), updated_at_utc=now())
        save(status_path, status)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true")
    args = ap.parse_args()
    worker() if args.worker else driver()
