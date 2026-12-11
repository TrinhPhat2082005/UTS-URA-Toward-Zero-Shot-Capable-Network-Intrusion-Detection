"""Resume the temporal-benign experiment: encoders, nested tuning, five-model refits, evaluation.

One heavy child process at a time. All outputs and progress are local, separate
from artifacts_improved. Run this with the project's ai_env Python.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
LAYER1 = HERE.parent
MODELS = ["xgb", "ae_xgb_mono", "svdd_xgb_mono", "rf", "lgbm"]
FOLDS = ["Web", "SSH", "Slowloris", "LOIC-UDP", "Bot", "Infiltration", "P1_http_flood"]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def encoder_worker(seed):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    import data
    import encoders
    from common import SPLITS, encoder_dir
    print(f"ENCODERS seed={seed} splits={SPLITS} cuda={torch.cuda.is_available()}", flush=True)
    scaler = encoders.get_scaler(seed, "S1")
    for name in ("ae", "svdd"):
        started = time.monotonic()
        print(f"START {name} seed={seed}", flush=True)
        encoder = encoders.get_encoder(name, seed, "S1")
        sample = data.benign(seed, "val", "S1").X[:128]
        features = encoder.features(scaler(sample))
        if not np.isfinite(features).all():
            raise RuntimeError(f"non-finite {name} validation features")
        meta_path = encoder_dir(name, "S1", seed) / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["split_manifest_sha256"] = digest(SPLITS / "manifest.json")
        meta["split_root"] = str(SPLITS)
        save(meta_path, meta)
        print(f"DONE {name} seed={seed} features={features.shape[1]} seconds={time.monotonic()-started:.1f}", flush=True)
        del encoder


def progress(root, state):
    import psutil
    state["updated_at_utc"] = now()
    state["available_ram_gb"] = round(psutil.virtual_memory().available / 1e9, 2)
    score_root = root / "scores"
    state["completed_primary_scores"] = sum(
        1 for model in MODELS for p in (score_root / (model + "_tuned") / "S1").glob("seed_*/*.npz")
        if ".tmp." not in p.name)
    state["expected_primary_scores"] = len(MODELS) * len(FOLDS) * len(state["seeds"])
    save(root / "status.json", state)


def train(args):
    import psutil
    root = args.artifacts.resolve()
    splits = args.splits.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if root == LAYER1 / "artifacts_improved" or splits == LAYER1 / "data":
        raise RuntimeError("temporal run must use separate split/artifact roots")
    manifest_path = splits / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("benign_split_mode") != "temporal":
        raise RuntimeError("not a temporal split manifest")
    for seed in args.seeds:
        record = manifest["seeds"][str(seed)]
        if any(record["checks"].values()):
            raise RuntimeError("benign groups overlap")
        for rel, rec in record["files"].items():
            if digest(splits / rel) != rec["sha256"]:
                raise RuntimeError(f"split checksum changed: {rel}")
    lock = root / "run.lock.json"
    if lock.exists():
        old = json.loads(lock.read_text())
        if psutil.pid_exists(old["pid"]):
            raise RuntimeError(f"run already active with PID {old['pid']}")
    save(lock, {"pid": os.getpid(), "started_at_utc": now()})
    config = {"seeds": args.seeds, "folds": FOLDS, "models": MODELS, "feature_set": "S1",
              "split_manifest_sha256": digest(manifest_path), "split_root": str(splits),
              "artifacts_root": str(root), "threads": args.threads,
              "tuning": "12 configurations/family, 2 inner patterns/fold, seed 0; hybrids inherit xgb",
              "script_sha256": {p.name: digest(p) for p in [HERE / "run_temporal.py", HERE / "tune.py",
                  HERE / "tree_configs.py", HERE / "data.py", HERE / "encoders.py", HERE / "refit_tuned.py",
                  HERE / "detectors.py", HERE / "latency.py", HERE / "common.py"]}}
    config_path = root / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("run configuration/code changed; use a new artifact root")
    save(config_path, config)
    env = dict(os.environ)
    env.update({"UTS_IMPROVED_SPLITS": str(splits), "UTS_L1I_ART": str(root),
                "UTS_L1I_OUT": str(root / "evaluation"), "UTS_L1I_THREADS": str(args.threads),
                "UTS_L1I_STREAM_TEST": "1", "UTS_L1I_BATCH_ROWS": "100000",
                "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"})
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    state = {"state": "running", "pid": os.getpid(), "started_at_utc": now(), "seeds": args.seeds,
             "task": "initializing", "completed_tasks": []}
    tasks = []
    for seed in args.seeds:
        tasks.append((f"encoders_seed{seed}", [str(HERE / "run_temporal.py"), "--worker-encoders", str(seed)]))
    for fold in FOLDS:
        tasks.append((f"tune_{fold}", [str(HERE / "tune.py"), "--folds", fold]))
        for seed in args.seeds:
            tasks.append((f"refit_{fold}_seed{seed}", [str(HERE / "refit_tuned.py"),
                "--folds", fold, "--seeds", str(seed), "--models", *MODELS]))
    tasks.append(("evaluate", [str(LAYER1 / "04_experiments_improved" / "evaluate.py"),
        "--models", *[m + "_tuned" for m in MODELS], "--fs", "S1", "--folds", *FOLDS,
        "--base", "xgb_tuned", "--alpha", "0.001", "0.005", "0.01"]))
    state["total_tasks"] = len(tasks)
    try:
        for name, command in tasks:
            marker = logs / (name + ".done.json")
            if marker.exists():
                state["completed_tasks"].append(name)
                continue
            state.update(task=name, task_started_at_utc=now(), log=str(logs / (name + ".log")))
            print(f"{now()} START {name}", flush=True)
            with (logs / (name + ".log")).open("a", encoding="utf-8") as log:
                log.write(f"\n{now()} COMMAND {json.dumps(command)}\n")
                log.flush()
                child = subprocess.Popen([sys.executable, "-u", *command], env=env, cwd=LAYER1.parent,
                    stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                state["child_pid"] = child.pid
                while child.poll() is None:
                    progress(root, state)
                    time.sleep(15)
                if child.returncode:
                    raise RuntimeError(f"{name} failed, exit code {child.returncode}; see {state['log']}")
            if name.startswith("tune_"):
                fold_name = name.removeprefix("tune_")
                best = json.loads((root / "tuning" / "S1" / "seed_0" / fold_name / "best.json").read_text())
                if any(len(best[f]["ranking"]) != 12 or best[f]["n_inner"] != 2 for f in ("xgb", "rf", "lgbm")):
                    raise RuntimeError(f"incomplete tuning grid: {fold_name}")
            save(marker, {"completed_at_utc": now(), "returncode": child.returncode})
            state["completed_tasks"].append(name)
            progress(root, state)
            print(f"{now()} DONE {name}", flush=True)
        state.update(state="complete", task="complete", completed_at_utc=now(), child_pid=None)
        progress(root, state)
    except BaseException as error:
        state.update(state="failed", error=str(error))
        progress(root, state)
        traceback.print_exc()
        raise
    finally:
        if lock.exists():
            lock.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", type=Path, default=LAYER1 / "data_temporal")
    ap.add_argument("--artifacts", type=Path, default=LAYER1 / "artifacts_temporal")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--worker-encoders", type=int)
    args = ap.parse_args()
    if args.worker_encoders is not None:
        encoder_worker(args.worker_encoders)
    else:
        train(args)


if __name__ == "__main__":
    main()
