"""GPU part of the report experiment: the 70 reports, written by Qwen3-VL-32B-Instruct (bfloat16) on one A100 80 GB.

  modal run 03_run_vlm_modal.py                                   all alerts; finished ones are skipped on a rerun
  modal run 03_run_vlm_modal.py --ids kn_01,zs_01                 a few alerts first
  modal volume get zeta-rq3-reports <run name> results/rq3_reports/run

Needs a Modal account. The code of the repository and the released checkpoint, reference set and alerts are mounted read-only;
reports are written to the Modal volume zeta-rq3-reports. Without Modal, run write_reports() on any GPU with 80 GB of memory.
"""
import os
import sys
from pathlib import Path

if sys.platform == "win32":                             # use certifi, the Windows certificate store breaks some clients
    import ssl
    import certifi
    ssl.SSLContext.load_default_certs = lambda self, purpose=None: self.load_verify_locations(certifi.where())

import modal

HERE = Path(__file__).resolve().parent
CODE, DATA = "/repo", "/zeta"

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "torchvision==0.26.0", "transformers==5.20.2", "accelerate", "qwen-vl-utils",
                      "xgboost==3.2.0", "shap==0.51.0", "scikit-learn==1.8.0", "numpy==2.1.3", "pandas==2.3.3",
                      "pyarrow", "matplotlib", "joblib", "pillow")
         .env({"HF_HOME": "/hf", "ZETA_ARTIFACTS": DATA, "PYTHONDONTWRITEBYTECODE": "1"}))

if modal.is_local():
    sys.path.insert(0, str(HERE.parents[2]))
    import zeta_paths as Z
    CELL = "B1/seed_0/P1_http_flood"
    MOUNTS = ["layer1/B1/encoders/seed_0/S0/scaler", "layer1/B1/encoders/seed_0/S0/ae",
              "layer1/B1/models/ae_xgb/S0/seed_0/P1_http_flood", f"reference_sets/{CELL}"]
    FILES = ["reference_sets/B1/seed_0/benign_bounds_S0.json", "results/rq3_reports/samples.parquet"]
    image = image.add_local_file(Z.REPO / "zeta_paths.py", f"{CODE}/zeta_paths.py")
    for d in ("LAYER1", "LAYER2"):
        image = image.add_local_dir(Z.REPO / d, f"{CODE}/{d}", ignore=["**/__pycache__/**"])
    for d in MOUNTS:
        image = image.add_local_dir(Z.ARTIFACTS / d, f"{DATA}/{d}")
    for f in FILES:
        image = image.add_local_file(Z.ARTIFACTS / f, f"{DATA}/{f}")

reports = modal.Volume.from_name("zeta-rq3-reports", create_if_missing=True)
weights = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("zeta-rq3-reports", image=image)


def write_reports(out, ids=(), after_each=lambda: None):
    """Evidence, prompt and report of every alert into `out`/<sample_id>/ (pipeline.py describes the files)."""
    import json
    import tempfile
    import pandas as pd
    import torch
    import transformers
    import settings as S
    import config
    import pipeline
    from vlm.runner import VLMRunner

    os.makedirs(out, exist_ok=True)
    samples = pd.read_parquet(S.Z.RQ3_RUN / "samples.parquet")
    if ids:
        samples = samples[samples.sample_id.isin(ids)]
    eb, vlm = S.evidence_builder(), VLMRunner()
    after_each()
    pipeline.warmup(eb, samples)                        # neither warm-up is recorded in latency.csv
    with tempfile.TemporaryDirectory() as tmp:
        pipeline.run_sample(samples.iloc[0], eb, vlm, tmp)
    meta = {"set": S.SET, "seed": S.SEED, "campaign": S.CAMPAIGN, "tau": eb.l1.threshold, "tau_zd": eb.store.tau_zd,
            "kb_sha256": eb.kb.index["kb_sha256"], "vlm_model": config.VLM_MODEL_ID, "dtype": "bfloat16",
            "max_new_tokens": config.VLM_MAX_NEW_TOKENS, "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "transformers": transformers.__version__}
    Path(out, "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    todo = samples[~samples.sample_id.isin(pipeline.done_ids(out))]
    for i, (_, row) in enumerate(todo.iterrows(), 1):
        rec = pipeline.run_sample(row, eb, vlm, out)
        print(f"[{i}/{len(todo)}] {rec['sample_id']} sections={rec.get('n_sections')} flagged={rec.get('flagged')} "
              f"{rec['latency_total']:.1f} s error={rec['run_error']}", flush=True)
        after_each()


@app.function(gpu="A100-80GB", timeout=5 * 3600, volumes={"/out": reports, "/hf": weights})
def remote(run_name, ids):
    sys.path.insert(0, f"{CODE}/LAYER2/experiments/rq3_reports")

    def commit():                                       # a crash loses at most the current report
        reports.commit()
        weights.commit()
    write_reports(f"/out/{run_name}", ids, commit)


@app.local_entrypoint()
def main(run_name: str = "run", ids: str = ""):
    remote.remote(run_name, [i for i in ids.split(",") if i])
