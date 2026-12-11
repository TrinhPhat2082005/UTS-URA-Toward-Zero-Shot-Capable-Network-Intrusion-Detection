"""
Chang A (CPU, khong VLM) cho cac alert da chon boi wf_prepare.py: bang chung + 5 anh + prompt cua moi mau,
dung chung pipeline.run_sample(vlm=None). Moi fold mot Layer 1 (WFEngine) va mot tap R (pool cua fold);
KB profile "cicids2018_corrected" (bang anh xa cicids2018_corrected + H1 DistriNet, khong H3);
dong bat thuong manh [A#] tu benign_bounds_S0.json.

    UTS_WS=<workspace> UTS_DATA=<workspace>/LAYER2 python experiments/rq4_vlm/wf_build_evidence.py [--ids kn_40 zs_03 ...]

Ket qua: <UTS_RESULTS>/rq4_vlm_wf/run/<sample_id>/{evidence,text}/ + results.jsonl (giong pipeline.py), run_meta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wf_setup as W                                   # noqa: E402
from experiments import paths                          # noqa: E402

paths.use_layer2_code()
OUT = paths.OUT / W.RUN_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=None, help="chi chay cac sample_id nay")
    ap.add_argument("--out", default=str(OUT / "run"))
    a = ap.parse_args()

    import pipeline
    import prompts
    from evidence.build import ANOM_Q, EvidenceBuilder
    from knowledge_base.retrieve import KnowledgeBase

    df = pd.read_parquet(OUT / "samples.parquet")
    if a.ids:
        df = df[df.sample_id.isin(a.ids)]
    bounds, q = W.benign_bounds()
    if tuple(q) != tuple(ANOM_Q):
        raise ValueError(f"benign_bounds q {q} khac ANOM_Q {ANOM_Q}")
    kb = KnowledgeBase(strict=True, profile=W.PROFILE)
    os.makedirs(a.out, exist_ok=True)
    folds_meta = {}
    for fold in [f for f in W.RUN_FOLDS if f in set(df.fold)]:
        eng = W.WFEngine(fold)
        store = W.load_store(fold, feature_names=eng.feature_names)
        eb = EvidenceBuilder(l1=eng, store=store, kb=kb, exclude_labels=[], anomaly_bounds=bounds)
        folds_meta[fold] = {"tau_alpha": eng.threshold, "tau_zd": store.tau_zd, "n_reference": len(store),
                            "model_sha256": eng.meta["model_sha256"]}
        for _, row in df[df.fold == fold].iterrows():
            rec = pipeline.run_sample(row, eb, None, a.out)
            print(f"{rec['sample_id']} {fold:14s} {row['kind']:8s} {row['Label_Text']:45s} -> "
                  f"{rec.get('pred_label')} flagged={rec.get('flagged')} err={rec.get('run_error')}", flush=True)
    meta = {"set": W.SET, "seed": W.SEED, "feature_set": W.FS, "model": W.MODEL, "kb_profile": W.PROFILE,
            "kb_sha256": kb.index.get("kb_sha256"), "anomaly_q": list(ANOM_Q), "folds": folds_meta,
            "system_prompt": prompts.SYSTEM_PROMPT}
    Path(a.out, "run_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
