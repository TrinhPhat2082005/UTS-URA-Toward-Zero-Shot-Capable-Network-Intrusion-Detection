"""CPU time of AE-XGBoost and TreeSHAP for one flow per call, on the 70 alerts of the report experiment.

  python measure_cpu_latency.py      -> results/rq3_reports/latency_cpu.json

Four threads, 20 warm-up calls and 300 measured calls, time.perf_counter. Run it on an idle machine.
  layer1  scaler + autoencoder features + XGBoost probability        shap  exact TreeSHAP of the prepared input
"""
from __future__ import annotations

import json
import os
import platform
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd

import settings as S

THREADS, WARMUP, CALLS = 4, 20, 300


def measure(fn, inputs, rng):
    idx, ms = rng.choice(len(inputs), WARMUP + CALLS), []
    for i in idx[:WARMUP]:
        fn(inputs[i])
    for i in idx[WARMUP:]:
        t0 = time.perf_counter()
        fn(inputs[i])
        ms.append((time.perf_counter() - t0) * 1e3)
    return {"mean_ms": float(np.mean(ms)), "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "n": CALLS, "warmup": WARMUP}


def main():
    import torch
    torch.set_num_threads(THREADS)
    eng = S.Layer1Engine(S.SET, S.SEED, S.CAMPAIGN, threads=THREADS)
    samples = pd.read_parquet(S.Z.RQ3_RUN / "samples.parquet")
    flows = [x[None, :] for x in samples[eng.base_names].to_numpy(dtype="float64")]
    inputs = [eng.build_input(x) for x in flows]
    if np.abs([eng.predict(a)[0] for a in inputs] - samples["score"].to_numpy()).max() > 1e-5:
        raise ValueError("Layer 1 does not reproduce the scores in samples.parquet")
    rng = np.random.default_rng(0)
    res = {"cpu": platform.processor(), "threads": THREADS,
           "stages": {"layer1": measure(lambda x: eng.predict(eng.build_input(x)), flows, rng),
                      "shap": measure(eng.shap_values, inputs, rng)}}
    (S.Z.out_dir("rq3_reports") / "latency_cpu.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
