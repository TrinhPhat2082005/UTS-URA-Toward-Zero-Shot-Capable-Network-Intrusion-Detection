"""Table 8: time per flow and per alert of each stage.

  python table_latency.py                      from the released measurements (ZETA_artifacts/results/rq3_latency)
  python table_latency.py --dir results/rq3_reports --evidence results/rq3_reports/evidence/latency.csv

  AE-XGBoost, TreeSHAP   latency_cpu.json       (measure_cpu_latency.py)
  Evidence               latency_evidence.csv   (02_build_evidence.py on the same laptop): lookup, contrast table,
                                                passage selection, five plots and prompt
  VLM report             latency.csv of the GPU run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import settings as S

EVIDENCE = ["lookup", "contrast", "kb_select", "images", "prompt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=S.Z.ARTIFACTS / "results" / "rq3_latency")
    ap.add_argument("--evidence", type=Path)
    ap.add_argument("--run", type=Path, default=S.Z.RQ3_RUN)
    a = ap.parse_args()
    cpu = json.loads((a.dir / "latency_cpu.json").read_text(encoding="utf-8"))["stages"]
    evidence = pd.read_csv(a.evidence or a.dir / "latency_evidence.csv")[EVIDENCE].sum(axis=1)
    vlm = pd.read_csv(a.run / "latency.csv")["vlm"]
    rows = [{"stage": n, "unit": "ms", "mean": cpu[k]["mean_ms"], "median": cpu[k]["median_ms"], "p95": cpu[k]["p95_ms"]}
            for n, k in (("AE-XGBoost", "layer1"), ("TreeSHAP", "shap"))]
    rows += [{"stage": n, "unit": "s", "mean": s.mean(), "median": s.median(), "p95": s.quantile(0.95)}
             for n, s in (("Evidence", evidence), ("VLM report", vlm))]
    table = pd.DataFrame(rows)
    table.to_csv(S.Z.out_dir("rq3_reports") / "table8.csv", index=False)
    print(table.to_string(index=False, float_format="%.1f"))


if __name__ == "__main__":
    main()
