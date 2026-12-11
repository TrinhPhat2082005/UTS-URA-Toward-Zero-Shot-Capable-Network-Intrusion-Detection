"""RF-first exploratory range tuning, seed 0, seven outer folds; old XGBs are read-only references."""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts_temporal"
OUT = ART / "rf_range_tuning_seed0"
FOLDS = ["Web", "SSH", "Slowloris", "LOIC-UDP", "Bot", "Infiltration", "P1_http_flood"]
AXES = {"max_depth": [8, 12, 16, 24, None], "min_samples_leaf": [1, 2, 5, 10, 20, 50],
        "max_features": ["sqrt", 0.25, 0.5], "max_leaf_nodes": [255, 1023, None],
        "class_weight": [None, "balanced_subsample"]}
os.environ.setdefault("UTS_IMPROVED_SPLITS", str(ROOT / "data_temporal"))
os.environ.setdefault("UTS_L1I_ART", str(ART))
for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[name] = "2"
sys.path.insert(0, str(ROOT / "03_training_improved"))


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def cfg_id(cfg):
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def grid():
    candidates = []
    def add(c):
        if c not in candidates:
            candidates.append(c)
    # Include every distinct original per-fold RF setting as a strong anchor.
    for fold in FOLDS:
        old = json.loads((ROOT / "artifacts_improved/tuning/S1/seed_0" / fold / "best.json").read_text())["rf"]["cfg"]
        add(dict(max_depth=None, min_samples_leaf=1, max_features=old["max_features"],
                 max_leaf_nodes=old["max_leaf_nodes"], class_weight="balanced_subsample" if old["class_weight"] == "balanced" else None))
    # Coverage anchors ensure every marginal value is represented, before random sampling.
    for i in range(6):
        add({k: values[i % len(values)] for k, values in AXES.items()})
    all_cfg = [dict(zip(AXES, v)) for v in itertools.product(*AXES.values())]
    rng = random.Random(20261124)
    rng.shuffle(all_cfg)
    for c in all_cfg:
        if len(candidates) == 36:
            break
        add(c)
    if len(candidates) != 36:
        raise RuntimeError("grid count")
    for key, values in AXES.items():
        if set(c[key] for c in candidates) != set(values):
            raise RuntimeError(f"grid coverage {key}")
    return candidates


def estimator(cfg):
    from sklearn.ensemble import RandomForestClassifier
    params = dict(cfg)
    if isinstance(params["max_features"], float):
        params["max_features"] = math.ceil(params["max_features"] * 71)
    return RandomForestClassifier(**params, n_estimators=500, random_state=0, n_jobs=4,
                                  bootstrap=True, criterion="gini")


def prepare_inner(fold, inner, scaler):
    import numpy as np
    import pandas as pd
    import data
    from common import FEATURE_SETS, C
    from tune import pattern_labels
    held = pattern_labels(fold) | pattern_labels(inner)
    atr = data._seed_file(0, "protocol_a/attack_train.parquet", "S1")
    ava = data._seed_file(0, "protocol_a/attack_val.parquet", "S1")
    tr_att = atr[~atr.label.isin(held)].groupby("label", group_keys=False).sample(frac=.2, random_state=0)
    btr = data._seed_file(0, "benign_train.parquet", "S1").sample(frac=.2, random_state=0)
    bva = data._seed_file(0, "benign_val.parquet", "S1")
    target = pd.concat([atr[atr.label.isin(pattern_labels(inner))], ava[ava.label.isin(pattern_labels(inner))]], ignore_index=True)
    tr = pd.concat([btr, tr_att], ignore_index=True)
    if set(tr.label) & held or len(target) == 0:
        raise RuntimeError("inner target leakage or empty target")
    cols = FEATURE_SETS["S1"]
    return dict(Xtr=scaler(tr[cols].to_numpy(np.float32)),
                ytr=(tr.label.to_numpy() != C.BENIGN_LABEL).astype(np.int8),
                Xvb=scaler(bva[cols].to_numpy(np.float32)), Xg=scaler(target[cols].to_numpy(np.float32)),
                rows=dict(train=len(tr), benign_train=len(btr), attack_train=len(tr_att), calibration=len(bva), proxy_unseen=len(target)))


def select(fold, configs):
    import numpy as np
    import tree_configs as TC
    trial_path = OUT / fold / "trials.jsonl"
    records = [json.loads(line) for line in trial_path.read_text().splitlines() if line]
    ranking = []
    for i, cfg in enumerate(configs):
        r = [r for r in records if r["candidate"] == i]
        if len(r) != len(TC.INNER[fold]) or {x["inner"] for x in r} != set(TC.INNER[fold]):
            raise RuntimeError("incomplete or duplicated trials")
        ranking.append(dict(candidate=i, cfg=cfg, recall=float(np.mean([v["rec@0.005"] for v in r])),
                            pauc=float(np.mean([v["pauc_1pct"] for v in r])), nodes=float(np.mean([v["nodes"] for v in r]))))
    top = max(r["recall"] for r in ranking)
    eligible = [r for r in ranking if r["recall"] >= top-.01]
    best = sorted(eligible, key=lambda r: (-r["pauc"], r["nodes"], r["candidate"]))[0]
    save(OUT / fold / "best.json", dict(fold=fold, selected=best, ranking=sorted(ranking, key=lambda r: -r["recall"]),
         selection="mean inner recall at nominal calibration FPR .5%; within 1pp: pAUC then nodes; no test access"))
    return best


def refit(fold, cfg):
    import joblib
    import numpy as np
    import data
    import encoders
    from common import SPLITS
    from run_rf_depth_pilot import latency
    folder = ART / "models/rf_range_tuned/S1/seed_0" / fold
    score = ART / "scores/rf_range_tuned/S1/seed_0" / f"{fold}.npz"
    if score.exists():
        m = json.loads((folder / "meta.json").read_text())
        if m["cfg"] != cfg:
            raise RuntimeError("existing refit config mismatch")
        return
    parts = data.fold_a(0, fold, "S1", include_test=False)
    scaler = encoders.get_scaler(0, "S1")
    Xtr, Xva = scaler(parts["train"].X), scaler(parts["val"].X)
    ytr, yva, val_label = parts["train"].y, parts["val"].y, parts["val"].label.astype(str)
    est = estimator(cfg)
    print(f"REFIT {fold} {cfg}", flush=True)
    start = time.perf_counter()
    est.fit(Xtr, ytr)
    fit_seconds = time.perf_counter()-start
    del Xtr, ytr, parts
    data.clear_cache()
    gc.collect()
    start = time.perf_counter()
    vs = est.predict_proba(Xva)[:, 1].astype(np.float32)
    scores, ys, labels = [], [], []
    for part in data.iter_test_a(0, fold, "S1", 100000):
        scores.append(est.predict_proba(scaler(part.X))[:, 1].astype(np.float32))
        ys.append(part.y)
        labels.append(part.label.astype(str))
    ts, ty, tl = np.concatenate(scores), np.concatenate(ys), np.concatenate(labels)
    score_seconds = time.perf_counter()-start
    for a in [vs, ts]:
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise RuntimeError("invalid refit probabilities")
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(est, folder / "model.joblib", compress=3)
    check = joblib.load(folder / "model.joblib")
    np.testing.assert_allclose(check.predict_proba(Xva[:128])[:, 1], vs[:128], atol=1e-7, rtol=1e-5)
    del check
    ids = np.random.default_rng(20261123).choice(np.flatnonzero(yva == 1), 12, replace=False)
    timing = latency(est, Xva[ids])
    save(folder / "meta.json", dict(model="rf_range_tuned", seed=0, fold=fold, cfg=cfg, params=est.get_params(),
         split_root=str(SPLITS), seconds=dict(fit=fit_seconds, score=score_seconds),
         leaves_mean=float(np.mean([t.tree_.n_leaves for t in est.estimators_])),
         depth_mean=float(np.mean([t.tree_.max_depth for t in est.estimators_])),
         checkpoint_prediction_check="passed", shap_timing=timing))
    score.parent.mkdir(parents=True, exist_ok=True)
    tmp = score.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, val_score=vs, val_y=yva, val_label=val_label, test_score=ts, test_y=ty, test_label=tl)
    tmp.replace(score)
    print(f"REFIT_DONE {fold} fit={fit_seconds:.1f}s", flush=True)


def worker(fold):
    import numpy as np
    import data
    import encoders
    import tree_configs as TC
    from tune import zs_metrics
    configs = json.loads((OUT / "plan.json").read_text())["candidates"]
    scaler_path = ART / "encoders/seed_0/S1/scaler/scaler.pkl"
    if not scaler_path.exists():
        raise RuntimeError("cached temporal scaler missing; no encoder fitting allowed")
    scaler = encoders.get_scaler(0, "S1")
    trial_path = OUT / fold / "trials.jsonl"
    trial_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if trial_path.exists():
        done = {(r["inner"], r["candidate"]) for r in map(json.loads, trial_path.read_text().splitlines()) if r}
    for inner in TC.INNER[fold]:
        todo = [(i, cfg) for i, cfg in enumerate(configs) if (inner, i) not in done]
        if not todo:
            continue
        d = prepare_inner(fold, inner, scaler)
        print(f"INNER {fold} / {inner} rows={d['rows']}", flush=True)
        for i, cfg in todo:
            save(OUT / fold / "progress.json", dict(phase="tuning", fold=fold, inner=inner, candidate=i,
                 completed_tuning_fits=len(done), expected_tuning_fits=72, cfg=cfg, started_at_utc=now()))
            est = estimator(cfg)
            print(f"FIT {fold} inner={inner} candidate={i+1}/36 cfg={cfg}", flush=True)
            start = time.perf_counter()
            est.fit(d["Xtr"], d["ytr"])
            fit_seconds = time.perf_counter()-start
            vb, target = est.predict_proba(d["Xvb"])[:, 1], est.predict_proba(d["Xg"])[:, 1]
            tau = np.quantile(vb, .995, method="higher")
            r = dict(fold=fold, inner=inner, candidate=i, cfg=cfg, **zs_metrics(vb, target),
                 calibration_fpr=float((vb >= tau).mean()), nodes=sum(t.tree_.node_count for t in est.estimators_),
                 fit_seconds=fit_seconds, score_seconds=time.perf_counter()-start-fit_seconds, rows=d["rows"], completed_at_utc=now())
            with trial_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r)+"\n")
                f.flush()
                os.fsync(f.fileno())
            done.add((inner, i))
            print(f"TRIAL_DONE {fold} {inner} {i} recall={r['rec@0.005']:.4f} fit={fit_seconds:.1f}s", flush=True)
            del est
            gc.collect()
        del d
        data.clear_cache()
        gc.collect()
    best = select(fold, configs)
    save(OUT / fold / "progress.json", dict(phase="full_refit", fold=fold, completed_tuning_fits=72, selected=best, started_at_utc=now()))
    refit(fold, best["cfg"])
    save(OUT / fold / "progress.json", dict(phase="complete", fold=fold, completed_tuning_fits=72, completed_at_utc=now()))


def report():
    import numpy as np
    import pandas as pd
    from evaluate_frozen_threshold_drift import table
    checks = json.loads((ART / "pilot_seed0/checkpoint_checks.json").read_text())
    verified = {(r["model"], r["fold"]) for r in checks if r.get("passed")}
    rows = []
    names = {"RF-range-tuned": "rf_range_tuned", "RF-old": "rf_pilot_fixedcfg", "XGB-old": "xgb_pilot_fixedcfg",
             "AE-XGB-old": "ae_xgb_mono_pilot_fixedcfg", "SVDD-XGB-old": "svdd_xgb_mono_pilot_fixedcfg"}
    days = pd.read_parquet(ROOT / "data_temporal/seed_0/benign_test.parquet", columns=["day"])["day"].to_numpy()
    for fold in FOLDS:
        p = ART / "scores/rf_range_tuned/S1/seed_0" / f"{fold}.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            ref = {k: z[k] for k in ["val_y", "test_y", "val_label", "test_label"]}
        for label, name in names.items():
            path = ART / "scores" / name / "S1/seed_0" / f"{fold}.npz"
            if not path.exists():
                rows.append(dict(fold=fold, model=label, status="missing_old_checkpoint_scores"))
                continue
            checked = name == "rf_range_tuned" or (name.removesuffix("_pilot_fixedcfg"), fold) in verified
            if not checked:
                rows.append(dict(fold=fold, model=label, status="old_scores_present_reload_check_not_verified"))
                continue
            with np.load(path, allow_pickle=False) as z:
                for key, values in ref.items():
                    np.testing.assert_array_equal(z[key], values)
                vb, tb, target = z["val_score"][z["val_y"] == 0], z["test_score"][z["test_y"] == 0], z["test_score"][z["test_y"] == 1]
                for alpha in [.001, .005, .01]:
                    tau = float(np.quantile(vb, 1-alpha, method="higher"))
                    rows.append(dict(fold=fold, model=label, status="verified", alpha=alpha,
                        zero_shot_recall=float((target >= tau).mean()), test_fpr=float((tb >= tau).mean()),
                        worst_day_fpr=float(max((tb[days == day] >= tau).mean() for day in np.unique(days))),
                        calibration_fpr=float((vb >= tau).mean())))
    if not rows:
        (OUT / "summary.md").write_text("# RF range tuning\n\nTuning in progress. No completed selected full-data RF refit yet. Seven folds scheduled.\n", encoding="utf-8")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "comparison.csv", index=False)
    view = df[(df.alpha == .005) | (df.status != "verified")].copy()
    for c in ["zero_shot_recall", "test_fpr", "worst_day_fpr", "calibration_fpr"]:
        view[c] *= 100
    (OUT / "summary.md").write_text("# RF-first range tuning, seed 0\n\nRates in %. Same temporal splits and old quantile-higher >= rule. "
        "RF selection uses inner validation only. Test FPR is reported, not used to choose configurations. "
        "Old augmentation checkpoints are frozen, not retrained. Missing/unverified references stay explicit. "
        "This is exploratory unequal-tuning-effort RF-versus-existing-checkpoints analysis, not a final equal-budget comparison.\n\n"
        + table(view) + "\n", encoding="utf-8")


def driver(preflight):
    import psutil
    import tree_configs as TC
    configs = grid()
    OUT.mkdir(parents=True, exist_ok=True)
    state_path = OUT / "status.json"
    for path in [state_path, ART / "status.json", ART / "pilot_seed0/status.json", ART / "rf_capacity_sweep_seed0/status.json", ART / "rf_minleaf_sweep_seed0/status.json"]:
        if path.exists():
            s = json.loads(path.read_text())
            if s.get("state") == "running" and psutil.pid_exists(s["pid"]):
                raise RuntimeError(f"another training run is active: {path}")
    split_manifest = ROOT / "data_temporal/manifest.json"
    conf = json.loads((ART / "pilot_seed0/config.json").read_text())
    if digest(split_manifest) != conf["split_manifest_sha256"]:
        raise RuntimeError("split manifest changed")
    for rel, info in json.loads(split_manifest.read_text())["seeds"]["0"]["files"].items():
        if digest(ROOT / "data_temporal" / rel) != info["sha256"]:
            raise RuntimeError(f"split file changed: {rel}")
    scaler = ART / "encoders/seed_0/S1/scaler/scaler.pkl"
    if not scaler.exists():
        raise RuntimeError("missing scaler")
    for cfg in configs:
        estimator(cfg)  # API validation without fitting.
    print("PREFLIGHT_OK: 36 candidates, 7 folds, 2 inner folds each, 500 trees; same temporal split/scaler", flush=True)
    if preflight:
        return
    plan = dict(seed=0, folds=FOLDS, axes=AXES, candidates=configs, sample_seed=20261124,
        inner_schedule={f: TC.INNER[f] for f in FOLDS}, tuning_subset_fraction=.2, n_estimators=500,
        expected_tuning_fits=504, expected_full_refits=7, primary_selection="mean inner recall at nominal FPR .5%; within 1pp pAUC then nodes",
        threshold="existing quantile higher, >=; same as frozen XGB augmentation references",
        data_root=str(ROOT / "data_temporal"), split_manifest_sha256=digest(split_manifest),
        scaler_sha256=digest(scaler), script_sha256=digest(Path(__file__)), created_at_utc=now())
    planpath = OUT / "plan.json"
    if planpath.exists():
        old = json.loads(planpath.read_text())
        for key in ["candidates", "inner_schedule", "split_manifest_sha256", "scaler_sha256", "script_sha256"]:
            if old[key] != plan[key]:
                raise RuntimeError(f"cannot resume altered plan: {key}")
    else:
        save(planpath, plan)
    state = dict(state="running", pid=os.getpid(), completed_folds=[], expected_folds=7,
                 expected_tuning_fits=504, expected_full_refits=7, started_at_utc=now())
    save(state_path, state)
    try:
        report()
        for fold in FOLDS:
            logpath = OUT / f"{fold}.log"
            with logpath.open("a", encoding="utf-8") as log:
                proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "--worker", fold],
                    cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                state.update(fold=fold, child_pid=proc.pid, log=str(logpath), task_started_at_utc=now())
                while proc.poll() is None:
                    progress_path = OUT / fold / "progress.json"
                    if progress_path.exists():
                        state["progress"] = json.loads(progress_path.read_text())
                    state.update(updated_at_utc=now(), available_ram_gb=round(psutil.virtual_memory().available/2**30, 2))
                    save(state_path, state)
                    time.sleep(10)
                if proc.returncode:
                    raise RuntimeError(f"worker failed: {logpath}")
            state["completed_folds"].append(fold)
            report()
            save(state_path, state)
        state.update(state="complete", child_pid=None, completed_at_utc=now())
        save(state_path, state)
    except BaseException as exc:
        state.update(state="failed", error=str(exc), updated_at_utc=now())
        save(state_path, state)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", choices=FOLDS)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    worker(args.worker) if args.worker else driver(args.preflight)
