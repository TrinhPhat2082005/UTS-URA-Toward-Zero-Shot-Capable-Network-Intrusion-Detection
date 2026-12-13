"""
One alert through the whole explanation layer, and everything written to disk for it.

    flow -> EvidenceBuilder.build        layer1, shap, lookup, contrast, kb_select, images   (evidence/build.py)
         -> prompts.build_report_prompt  prompt
         -> VLMRunner.generate           vlm      (skipped when vlm is None)
         -> prompts.parse_report         parse

    <out>/<sample_id>/evidence/    shap_waterfall.png, 4 chart_*.png, evidence.json
    <out>/<sample_id>/text/        system_prompt.txt, user_prompt.txt, contexts.json (what the report may cite)
    <out>/<sample_id>/output/      report.md (VLM output, unedited), report.json (parsed sections and citations)
    <out>/<sample_id>/record.json  summary and seconds per stage
    <out>/results.jsonl, ragas.jsonl, latency.csv   one row per sample, written at once so that a run can be resumed
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import traceback

import prompts
from utils.timing import StageTimer

STAGES = ("layer1", "shap", "lookup", "contrast", "kb_select", "images", "prompt", "vlm", "parse")


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def _append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def done_ids(out_root):
    """Samples finished without an error in an earlier run."""
    p = os.path.join(out_root, "results.jsonl")
    if not os.path.exists(p):
        return set()
    with open(p, encoding="utf-8") as f:
        return {r["sample_id"] for r in map(json.loads, filter(str.strip, f)) if not r.get("run_error")}


def warmup(eb, rows, n=3):
    """Run the CPU stages on n flows without recording them, before latency is measured."""
    tmp = tempfile.mkdtemp(prefix="warmup_")
    try:
        for _, row in rows.head(n).iterrows():
            eb.build(row, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _latency_row(out_root, rec):
    p = os.path.join(out_root, "latency.csv")
    new, lat = not os.path.exists(p), rec["latency"]
    with open(p, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["sample_id", "label_true", "alert", "flagged", *STAGES, "total"])
        w.writerow([rec["sample_id"], rec.get("label_true"), rec.get("alert"), rec.get("flagged"),
                    *[f"{lat[s]:.6f}" if s in lat else "" for s in STAGES], f"{rec['latency_total']:.6f}"])


def _format_scores(ev, parsed, allowed_ids):
    """Checks that need no judge: citations that exist in the prompt, complete sections, mitigations and techniques
    that belong to the retrieved label."""
    flagged, cites, bad = ev["lookup"]["flagged"], parsed["citations"], set(parsed["unknown_citations"])
    chosen, written = parsed["mitigations_chosen"], set(parsed["technique_ids"])
    techniques = ev["kb"]["techniques"] or [p["pid"][2:] for p in ev["kb"]["passages"] if p["pid"].startswith("B-T")]
    allowed = set(techniques) | {t.split(".")[0] for t in techniques}
    return {"n_citations": len(cites), "n_unknown_citations": len(bad),
            "citation_precision": sum(c not in bad for c in cites) / len(cites) if cites else None,
            "citation_coverage": parsed["n_cited_units"] / parsed["n_units"] if parsed["n_units"] else None,
            "all_sections": parsed["n_sections"] == prompts.N_SECTIONS and not parsed["extra_sections"],
            "n_mitigations": len(chosen),
            "mitigations_valid": not chosen if flagged else all(c in allowed_ids for c in chosen),
            "technique_consistent": written <= allowed if flagged else bool(written) and written <= allowed}


def run_sample(row, eb, vlm, out_root):
    """row: sample_id, Label_Text and the 83 raw features. vlm=None stops after the prompt."""
    sid = str(row["sample_id"])
    d, t = os.path.join(out_root, sid), StageTimer()
    os.makedirs(d, exist_ok=True)
    rec = {"sample_id": sid, "label_true": row.get("Label_Text"), "run_error": None}
    try:
        ev = eb.build(row, os.path.join(d, "evidence"), timer=t)
        rec.update({"p": ev["p"], "tau_alpha": ev["tau_alpha"], "alert": ev["alert"]})
        if ev["alert"]:
            look = ev["lookup"]
            rec.update({"pred_label": look["label"], "flagged": look["flagged"], "novelty": look["novelty"],
                        "votes": look["votes"], "techniques": ev["kb"]["techniques"],
                        "kb_pids": [p["pid"] for p in ev["kb"]["passages"]],
                        "top_features": [f["name"] for f in ev["top_features"]]})
            _write(os.path.join(d, "evidence", "evidence.json"),
                   {**ev, "images": [os.path.relpath(p, d).replace("\\", "/") for p in ev["images"]]})
            with t("prompt"):
                pr = prompts.build_report_prompt(ev)
            _write(os.path.join(d, "text", "system_prompt.txt"), pr["system"])
            _write(os.path.join(d, "text", "user_prompt.txt"), pr["user"])
            _write(os.path.join(d, "text", "contexts.json"),
                   {"contexts": pr["contexts"], "allowed_ids": pr["allowed_ids"]})
            if vlm is not None:
                with t("vlm"):
                    raw, seconds = vlm.generate(pr["system"], pr["user"], ev["images"])
                with t("parse"):
                    parsed = prompts.parse_report(raw, pr["allowed_ids"])
                score = _format_scores(ev, parsed, pr["allowed_ids"])
                _write(os.path.join(d, "output", "report.md"), raw)
                _write(os.path.join(d, "output", "report.json"), {**parsed, "score": score})
                rec.update({"n_sections": parsed["n_sections"], "parse_error": parsed["parse_error"],
                            "technique_ids": parsed["technique_ids"], "vlm_generate_s": seconds, **score})
                _append_jsonl(os.path.join(out_root, "ragas.jsonl"),
                              {"sample_id": sid, "user_input": pr["user"],
                               "retrieved_contexts": [c["text"] for c in pr["contexts"]],
                               "context_ids": [c["id"] for c in pr["contexts"]], "response": raw,
                               "system_prompt": pr["system"]})
    except Exception as e:                           # record the error and go on with the next sample
        rec.update({"run_error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]})
    rec["latency"], rec["latency_total"] = t.as_dict(), t.total()
    _write(os.path.join(d, "record.json"), rec)
    _append_jsonl(os.path.join(out_root, "results.jsonl"), rec)
    _latency_row(out_root, rec)
    return rec
