"""CPU part of the report experiment: evidence, five images and the final prompt of every alert, without the VLM.

  python 02_build_evidence.py                     released alerts -> results/rq3_reports/evidence/<sample_id>/
  python 02_build_evidence.py --check             also compare every prompt with the one stored in the released run
  python 02_build_evidence.py --prepared DIR      alerts and reference set written by 01_prepare_alerts.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pandas as pd

import settings as S


def same_prompt(new, old):
    return all((new / "text" / f).read_bytes() == (old / "text" / f).read_bytes()
               for f in ("system_prompt.txt", "user_prompt.txt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", type=Path)
    ap.add_argument("--ids", nargs="*", help="only these sample ids")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    import pipeline
    samples = pd.read_parquet((a.prepared or S.Z.RQ3_RUN) / "samples.parquet")
    if a.ids:
        samples = samples[samples.sample_id.isin(a.ids)]
    out = S.Z.out_dir("rq3_reports") / "evidence"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    eb = S.evidence_builder(a.prepared)
    pipeline.warmup(eb, samples)                        # first calls load libraries; keep them out of latency.csv
    failed, different = [], []
    for _, row in samples.iterrows():
        rec = pipeline.run_sample(row, eb, None, str(out))
        sid = rec["sample_id"]
        if rec["run_error"]:
            failed.append(sid)
        elif a.check and not same_prompt(out / sid, S.Z.RQ3_RUN / sid):
            different.append(sid)
        print(f"{sid} {row['kind']:8s} {row['Label_Text']:30s} -> {rec.get('pred_label')} "
              f"flagged={rec.get('flagged')} error={rec['run_error']}", flush=True)
    print(f"{len(samples)} alerts, {len(failed)} errors -> {out}")
    if a.check:
        print(f"prompts identical to the released run: {len(samples) - len(different) - len(failed)}/{len(samples)}"
              + (f"; different: {different}" if different else ""))
    sys.exit(bool(failed or different))


if __name__ == "__main__":
    main()
