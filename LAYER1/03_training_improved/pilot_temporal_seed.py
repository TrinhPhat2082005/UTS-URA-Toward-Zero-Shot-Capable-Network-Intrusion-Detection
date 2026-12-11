"""Run only one temporal seed with already-selected tree configurations.

Reuses existing temporal encoders. Does not start or resume the five-seed batch.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from run_temporal import HERE, LAYER1, MODELS, FOLDS, digest, now, save

SUFFIX = "_pilot_fixedcfg"


def main():
    import psutil
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    root, splits = LAYER1 / "artifacts_temporal", LAYER1 / "data_temporal"
    configs = LAYER1 / "artifacts_improved" / "tuning" / "S1" / "seed_0"
    output = root / f"pilot_seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "status.json"
    if state_path.exists():
        old = json.loads(state_path.read_text())
        if old.get("state") == "running" and psutil.pid_exists(old["pid"]):
            raise RuntimeError("this pilot is already running")
    full = json.loads((root / "status.json").read_text())
    if full.get("state") == "running" and psutil.pid_exists(full["pid"]):
        raise RuntimeError("the five-seed batch must be stopped first")
    manifest = splits / "manifest.json"
    manifest_sha = digest(manifest)
    split_record = json.loads(manifest.read_text())["seeds"][str(args.seed)]
    for rel, rec in split_record["files"].items():
        if digest(splits / rel) != rec["sha256"]:
            raise RuntimeError(f"split checksum changed: {rel}")
    for name in ("scaler", "ae", "svdd"):
        p = root / "encoders" / f"seed_{args.seed}" / "S1" / name / "meta.json"
        if not p.exists():
            raise RuntimeError(f"missing cached temporal encoder: {name}")
        if name != "scaler" and json.loads(p.read_text()).get("split_manifest_sha256") != manifest_sha:
            raise RuntimeError(f"encoder split mismatch: {name}")
    for fold in FOLDS:
        best = json.loads((configs / fold / "best.json").read_text())
        if not all(fam in best for fam in ("xgb", "rf", "lgbm")):
            raise RuntimeError(f"missing frozen configuration: {fold}")
    settings = {"seed": args.seed, "folds": FOLDS, "models": MODELS, "suffix": SUFFIX,
                "threads": args.threads, "split_manifest_sha256": manifest_sha,
                "config_source": str(configs), "retuning": False,
                "configuration_hashes": {f: digest(configs / f / "best.json") for f in FOLDS},
                "source_sha256": {p.name: digest(p) for p in [Path(__file__), HERE / "refit_tuned.py",
                    HERE / "pilot_temporal_report.py", HERE / "tree_configs.py", HERE / "data.py", HERE / "encoders.py"]}}
    plan = output / "config.json"
    if plan.exists() and json.loads(plan.read_text()) != settings:
        raise RuntimeError("pilot settings changed; do not mix score sets")
    save(plan, settings)
    env = dict(os.environ)
    env.update({"UTS_IMPROVED_SPLITS": str(splits), "UTS_L1I_ART": str(root),
                "UTS_L1I_THREADS": str(args.threads), "UTS_L1I_STREAM_TEST": "1",
                "UTS_L1I_BATCH_ROWS": "100000", "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"})
    state = {"state": "running", "pid": os.getpid(), "seed": args.seed,
             "started_at_utc": now(), "completed_tasks": [], "expected_primary_scores": 35}
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    tasks = []
    for fold in FOLDS:
        tasks.append((f"refit_{fold}", [str(HERE / "refit_tuned.py"), "--seeds", str(args.seed),
            "--folds", fold, "--models", *MODELS, "--config-root", str(configs), "--suffix", SUFFIX, "--skip-report"]))
        tasks.append((f"check_{fold}", [str(HERE / "pilot_temporal_report.py"), "--seed", str(args.seed), "--verify-fold", fold]))
    state["total_tasks"] = len(tasks)

    def heartbeat():
        state["updated_at_utc"] = now()
        state["completed_primary_scores"] = sum(1 for m in MODELS for p in
            (root / "scores" / (m + SUFFIX) / "S1" / f"seed_{args.seed}").glob("*.npz") if ".tmp." not in p.name)
        state["available_ram_gb"] = round(psutil.virtual_memory().available / 1e9, 2)
        save(state_path, state)

    try:
        for name, command in tasks:
            done = logs / (name + ".done.json")
            if done.exists():
                state["completed_tasks"].append(name)
                continue
            state.update(task=name, task_started_at_utc=now(), log=str(logs / (name + ".log")))
            print(f"{now()} START {name}", flush=True)
            with Path(state["log"]).open("a", encoding="utf-8") as log:
                log.write(f"\n{now()} COMMAND {json.dumps(command)}\n")
                log.flush()
                child = subprocess.Popen([sys.executable, "-u", *command], cwd=LAYER1.parent, env=env,
                    stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                state["child_pid"] = child.pid
                while child.poll() is None:
                    heartbeat()
                    time.sleep(10)
                if child.returncode:
                    raise RuntimeError(f"{name} failed with exit code {child.returncode}: {state['log']}")
            save(done, {"completed_at_utc": now()})
            state["completed_tasks"].append(name)
            heartbeat()
            print(f"{now()} DONE {name}", flush=True)
        state.update(state="complete", task="complete", child_pid=None, completed_at_utc=now())
        heartbeat()
    except BaseException as exc:
        state.update(state="failed", error=str(exc))
        heartbeat()
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
