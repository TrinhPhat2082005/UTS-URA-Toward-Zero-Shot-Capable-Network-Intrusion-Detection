"""Small inference-only timing audit, same Web validation alerts for all gates.

Native exact XGBoost pred_contribs and exact sklearn-RF TreeExplainer are timed
on precomputed model inputs. Encoder execution and explainer construction are
excluded. This is a 12-alert diagnostic, not the final 300-call benchmark.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_benign_overlap import ART, COLS, OUT, LAYER1, now, paused_pilot, save
from common import C
import encoders
from detectors import XGBDetector, XGB_MODELS


def main():
    import xgboost as xgb
    with paused_pilot(True), threadpool_limits(limits=1):
        raw = pd.read_parquet(LAYER1 / "data_temporal" / "seed_0" / "protocol_a" / "attack_val.parquet",
                              columns=COLS + ["label"])
        raw = raw[~raw.label.isin(C.FOLD_GROUPS["Web"])]
        with np.load(ART / "scores" / "xgb_pilot_fixedcfg" / "S1" / "seed_0" / "Web.npz") as z:
            np.testing.assert_array_equal(raw.label.to_numpy(), z["val_label"][z["val_y"] == 1])
            tau = np.quantile(z["val_score"][z["val_y"] == 0], .995, method="higher")
            eligible = np.flatnonzero(z["val_score"][z["val_y"] == 1] >= tau)
        selected = np.random.default_rng(20261123).choice(eligible, 12, replace=False)
        raw = raw.iloc[selected][COLS].to_numpy(np.float32)
        scaler_obj = joblib.load(ART / "encoders" / "seed_0" / "S1" / "scaler" / "scaler.pkl")
        scaler = encoders.Scaler(scaler_obj["log_idx"], scaler_obj["ss"])
        rows = []
        for model in ("xgb", "ae_xgb_mono", "svdd_xgb_mono", "rf"):
            md = ART / "models" / (model + "_pilot_fixedcfg") / "S1" / "seed_0" / "Web"
            if model == "rf":
                import shap
                est = joblib.load(md / "model.joblib")
                est.set_params(n_jobs=1)
                inputs = scaler(raw)
                explainer = shap.TreeExplainer(est, model_output="raw", feature_perturbation="tree_path_dependent")

                def explain(i):
                    return explainer.shap_values(inputs[i % len(inputs):i % len(inputs)+1],
                                                 approximate=False, check_additivity=False)

                values = np.asarray(explain(0))
                reconstructed = values.sum(axis=1) + np.asarray(explainer.expected_value)
                error = float(np.max(np.abs(reconstructed - est.predict_proba(inputs[:1]))))
                if error > 1e-5:
                    raise RuntimeError(f"RF additivity check failed: {error}")
                extra = {"trees": len(est.estimators_), "implementation": "shap.TreeExplainer exact path dependent",
                         "output": "both class probabilities", "shap_version": shap.__version__}
            else:
                enc_name = XGB_MODELS[model]["encoder"]
                encoder = encoders.get_encoder(enc_name, 0, "S1") if enc_name else None
                det = XGBDetector(model, scaler, encoder, seed=0)
                inputs = det.inputs(raw)
                bst = xgb.Booster()
                bst.load_model(str(md / "model.ubj"))
                bst.set_param({"nthread": 1})

                def explain(i):
                    return bst.predict(xgb.DMatrix(inputs[i % len(inputs):i % len(inputs)+1]),
                                       pred_contribs=True, approx_contribs=False)

                values = explain(0)
                margin = bst.predict(xgb.DMatrix(inputs[:1]), output_margin=True)
                error = float(np.max(np.abs(values.sum(axis=1) - margin)))
                if error > 1e-3:
                    raise RuntimeError(f"XGBoost additivity check failed: {error}")
                extra = {"trees": bst.num_boosted_rounds(), "implementation": "XGBoost native exact pred_contribs",
                         "output": "attack log odds", "xgboost_version": xgb.__version__}
            for i in range(2):
                explain(i)
            times = []
            for i in range(12):
                start = time.perf_counter()
                explain(i)
                times.append((time.perf_counter() - start) * 1000)
            row = {"model": model, "fold": "Web", "seed": 0, "threads": 1,
                   "warmup_calls": 2, "measured_calls": 12,
                   "input_features": int(inputs.shape[1]), "median_ms": float(np.median(times)),
                   "p95_ms": float(np.quantile(times, .95)), "min_ms": min(times), "max_ms": max(times),
                   "additivity_max_abs_error": error, "raw_times_ms": times, **extra}
            rows.append(row)
            save(OUT / "tree_shap_cost_seed0.json", {"measured_at_utc": now(), "models": rows,
                 "note": "Precomputed inputs; no encoder/model-loading/explainer-construction time. Same 12 known alerts."
                         " Different output spaces and implementation backends; exploratory timing only."})
            print("SHAP_COST " + json.dumps(row), flush=True)
            del inputs, explain
            if model == "rf":
                del explainer, est
            else:
                del bst, encoder, det
            gc.collect()
        pd.DataFrame([{k: v for k, v in row.items() if k != "raw_times_ms"} for row in rows]).to_csv(
            OUT / "tree_shap_cost_seed0.csv", index=False)


if __name__ == "__main__":
    main()
