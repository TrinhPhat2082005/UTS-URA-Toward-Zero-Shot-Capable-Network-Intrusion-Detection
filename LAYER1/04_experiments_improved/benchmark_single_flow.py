"""Batch-1 CPU latency: preprocessing, prediction, exact TreeSHAP, complete alert path.

Same Web seed-0 validation flows, 20 warmups and 300 measured calls per model.
Model loading / network capture / flow extraction / retrieval / VLM are excluded.
The active training controller is suspended only during this benchmark.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

LAYER1 = Path(__file__).resolve().parents[1]
ART = LAYER1 / "artifacts_temporal"
OUT = ART / "inference_seed0_web"
sys.path.insert(0, str(LAYER1 / "03_training_improved"))


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


@contextmanager
def pause_training():
    import psutil
    suspended = []
    chosen = None
    try:
        candidates = [ART / "rf_depth8_pilot_seed0" / "status.json", ART / "pilot_seed0" / "status.json"]
        for candidate in candidates:
            if not candidate.exists():
                continue
            state = json.loads(candidate.read_text())
            if state.get("state") != "running" or not psutil.pid_exists(state["pid"]):
                continue
            proc = psutil.Process(state["pid"])
            cmd = " ".join(proc.cmdline())
            if not any(name in cmd for name in ("run_rf_depth_pilot.py", "pilot_temporal_seed.py")):
                raise RuntimeError("training PID identity mismatch")
            if proc.status() == psutil.STATUS_STOPPED:
                continue
            proc.suspend()
            suspended.append(proc)
            chosen = str(candidate)
            for child in proc.children(recursive=True):
                try:
                    child.suspend()
                    suspended.append(child)
                except psutil.NoSuchProcess:
                    pass
            break  # The depth controller already owns the paused baseline controller.
        save(OUT / "training_pause.json", {"state": "paused", "status_file": chosen,
             "pids": [p.pid for p in suspended], "started_at_utc": now()})
        print(f"TRAINING_PAUSED {[p.pid for p in suspended]}", flush=True)
        yield
    finally:
        for proc in reversed(suspended):
            try:
                if proc.is_running():
                    proc.resume()
            except psutil.NoSuchProcess:
                pass
        save(OUT / "training_pause.json", {"state": "resumed", "status_file": chosen,
             "pids": [p.pid for p in suspended], "resumed_at_utc": now()})
        print("TRAINING_RESUMED", flush=True)


def main():
    import numpy as np
    import pandas as pd
    import joblib
    import torch
    import xgboost as xgb
    import lightgbm as lgb
    from threadpoolctl import threadpool_limits
    from common import C, FEATURE_SETS
    import encoders
    from detectors import XGBDetector, XGB_MODELS

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    names = ["xgb_pilot_fixedcfg", "ae_xgb_mono_pilot_fixedcfg", "svdd_xgb_mono_pilot_fixedcfg",
             "lgbm_pilot_fixedcfg", "rf_pilot_fixedcfg", "rf_depth8_fixedcfg"]
    cols = FEATURE_SETS["S1"]
    rows = []
    with pause_training(), threadpool_limits(limits=1):
        root = LAYER1 / "data_temporal" / "seed_0"
        benign = pd.read_parquet(root / "benign_val.parquet", columns=cols + ["label"])
        attack = pd.read_parquet(root / "protocol_a" / "attack_val.parquet", columns=cols + ["label"])
        attack = attack[~attack.label.isin(C.FOLD_GROUPS["Web"])]
        raw = pd.concat([benign, attack], ignore_index=True)
        rng = np.random.default_rng(20261123)
        b_ids = rng.choice(len(benign), 160, replace=False)
        a_ids = len(benign) + rng.choice(len(attack), 160, replace=False)
        warm = np.r_[b_ids[:10], a_ids[:10]]
        measured = np.r_[b_ids[10:], a_ids[10:]]
        rng.shuffle(warm)
        rng.shuffle(measured)
        selected = np.r_[warm, measured]
        X = raw.iloc[selected][cols].to_numpy(np.float32)
        labels = raw.iloc[selected].label.to_numpy()
        del raw, benign, attack
        scaler_file = ART / "encoders" / "seed_0" / "S1" / "scaler" / "scaler.pkl"
        if not scaler_file.exists():
            raise RuntimeError("cached scaler missing")
        scaler = encoders.get_scaler(0, "S1")
        save(OUT / "plan.json", {"started_at_utc": now(), "seed": 0, "fold": "Web", "device": "CPU",
             "threads": 1, "batch_size": 1, "warmup": 20, "measured_calls": 300,
             "measured_mix": "150 benign + 150 retained attacks", "sample_indices_in_val": selected.tolist(),
             "model_names": names, "notes": "Includes scaler and CPU encoder in full gate; no model loading or capture/extraction/retrieval/VLM."
                         " Exact SHAP is computed on every measured flow for a comparable diagnostic, regardless of alert flag."})

        def summary(values):
            return {"median_ms": float(np.median(values)), "p95_ms": float(np.quantile(values, .95)),
                    "mean_ms": float(np.mean(values)), "min_ms": float(np.min(values)), "max_ms": float(np.max(values))}

        for name in names:
            md = ART / "models" / name / "S1" / "seed_0" / "Web"
            with np.load(ART / "scores" / name / "S1" / "seed_0" / "Web.npz") as z:
                np.testing.assert_array_equal(z["val_label"][selected], labels)
                reference = z["val_score"][selected]
            base = name.removesuffix("_pilot_fixedcfg")
            encoder = None
            if base in ("xgb", "ae_xgb_mono", "svdd_xgb_mono"):
                spec = XGB_MODELS[base]
                if spec["encoder"]:
                    ep = ART / "encoders" / "seed_0" / "S1" / spec["encoder"] / "meta.json"
                    if not ep.exists():
                        raise RuntimeError("missing encoder; benchmark must not train")
                    encoder = encoders.get_encoder(spec["encoder"], 0, "S1", device="cpu")
                det = XGBDetector(base, scaler, encoder, seed=0)
                prep = det.inputs
                model = xgb.XGBClassifier(n_jobs=1, device="cpu")
                model.load_model(str(md / "model.ubj"))
                model.set_params(n_jobs=1, device="cpu")
                booster = model.get_booster()
                booster.set_param({"nthread": 1})
                predict = lambda a: float(model.predict_proba(a)[0, 1])
                explain = lambda a: booster.predict(xgb.DMatrix(a), pred_contribs=True, approx_contribs=False)
                explanation_output = "attack log odds"
                api = "XGBClassifier.predict_proba"
            elif base == "lgbm":
                model = lgb.Booster(model_file=str(md / "model.txt"))
                prep = scaler
                predict = lambda a: float(model.predict(a, num_threads=1)[0])
                explain = lambda a: model.predict(a, pred_contrib=True, num_threads=1)
                explanation_output = "attack log odds"
                api = "LightGBM native Booster.predict"
            else:
                import shap
                model = joblib.load(md / "model.joblib")
                model.set_params(n_jobs=1)
                prep = scaler
                predict = lambda a: float(model.predict_proba(a)[0, 1])
                explainer = shap.TreeExplainer(model, model_output="raw", feature_perturbation="tree_path_dependent")
                explain = lambda a: explainer.shap_values(a, approximate=False, check_additivity=False)
                explanation_output = "both class probabilities"
                api = "RandomForestClassifier.predict_proba"
            print(f"BENCHMARK_START {name}", flush=True)
            times, predictions = [], []
            for i, raw_row in enumerate(X):
                start = time.perf_counter()
                inputs = prep(raw_row[None, :])
                prepped = time.perf_counter()
                probability = predict(inputs)
                predicted = time.perf_counter()
                contributions = explain(inputs)
                explained = time.perf_counter()
                predictions.append(probability)
                if i >= 20:
                    times.append([(prepped-start)*1000, (predicted-prepped)*1000,
                                  (predicted-start)*1000, (explained-predicted)*1000,
                                  (explained-start)*1000])
                if i == 0:
                    phi = np.asarray(contributions)
                    if base.startswith("rf"):
                        check = phi.sum(axis=1) + np.asarray(explainer.expected_value)
                        np.testing.assert_allclose(check, model.predict_proba(inputs), atol=1e-5)
                    elif base == "lgbm":
                        np.testing.assert_allclose(phi.sum(axis=1), model.predict(inputs, raw_score=True, num_threads=1), atol=1e-5)
                    else:
                        np.testing.assert_allclose(phi.sum(axis=1), booster.predict(xgb.DMatrix(inputs), output_margin=True), atol=1e-3)
            values = np.array(times)
            fields = ["preprocess", "predict_only", "full_gate", "shap_only", "gate_plus_shap"]
            error = float(np.max(np.abs(np.array(predictions) - reference)))
            if error > .01:
                raise RuntimeError(f"CPU prediction mismatch with stored checkpoint scores: {name}: {error}")
            result = {"model": name, "device": "CPU", "threads": 1, "batch_size": 1,
                      "warmup": 20, "n": len(times), "prediction_api": api,
                      "shap_output": explanation_output, "max_prediction_difference_from_saved_scores": error,
                      **{field: summary(values[:, j]) for j, field in enumerate(fields)}}
            rows.append(result)
            np.savez_compressed(OUT / (name + "_raw.npz"), times_ms=values,
                                predictions=np.array(predictions), stored_predictions=reference)
            save(OUT / "results.json", {"updated_at_utc": now(), "models": rows})
            flat = [{"model": row["model"], **{f"{field}_{stat}": row[field][stat]
                    for field in fields for stat in ("median_ms", "p95_ms")}} for row in rows]
            pd.DataFrame(flat).to_csv(OUT / "summary.csv", index=False)
            print("BENCHMARK_DONE " + json.dumps(result), flush=True)
            del prep, predict, explain, model, inputs, contributions
            if base in ("xgb", "ae_xgb_mono", "svdd_xgb_mono"):
                del booster, det
            if base.startswith("rf"):
                del explainer
            del encoder
            gc.collect()
    save(OUT / "status.json", {"state": "complete", "completed_at_utc": now(), "models": len(rows)})
    print(f"COMPLETE {OUT}", flush=True)


if __name__ == "__main__":
    main()
