"""Judge every report with Gemini 3.5 Flash-Lite (temperature 0), which sees the same evidence and images as the writer.

  faithfulness   share of the atomic claims of a report rated 2 (fully supported)
  groundedness   share of its sentences rated 1 or 2

  GEMINI_API_KEY=... python 04_judge_reports.py [--run DIR]      -> results/rq3_reports/judge/eval_checkpoint.jsonl

Needs google-genai. One JSON row per report is appended at once, so an interrupted run continues where it stopped.
The scores behind the paper are in ZETA_artifacts/results/rq3_judge and are read by table_reports.py.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
from pathlib import Path

import judge_prompts as P
import settings as S

MODEL = "gemini-3.5-flash-lite"
IMAGES = ("shap_waterfall.png", "chart_pkt_length_profile.png", "chart_flag_composition.png", "chart_iat_timing.png",
          "chart_directional_balance.png")                                  # [I1] .. [I5]
QUESTION = ("Layer 1 (an XGBoost gate) raised this alert. "
            "Its SHAP attribution vector was looked up in a reference set of known attack flows. "
            "Write the forensic report for this alert.")


def split_into_sentences(text):
    """Sentences of a report without heading and list markers; decimals, IP addresses, e.g. and i.e. are not split."""
    lines = [re.sub(r"^[-*\d.]+\s*", "", re.sub(r"^#+\s*", "", ln.strip())) for ln in text.strip().splitlines()]
    s = re.sub(r"(\d+)\.(\d+)", r"\1<DOT>\2", " ".join(ln for ln in lines if ln))
    s = re.sub(r"e\.g\.", "eg<DOT>", s, flags=re.IGNORECASE)
    s = re.sub(r"i\.e\.", "ie<DOT>", s, flags=re.IGNORECASE)
    out = [p.replace("<DOT>", ".").strip() for p in re.split(r"(?<=[.!?])\s+", s)]
    return [p for p in out if len(p) > 5] or ([text.strip()] if text.strip() else [])


def parse_json(text):
    """JSON of a judge answer; tolerates code fences, text around it, trailing commas and a truncated end."""
    text = text.strip()
    block = re.search(r"```(?:json[a-zA-Z0-9_-]*)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    text = block.group(1).strip() if block else text
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    text = text[min(starts):] if starts else text
    end = max(text.rfind("}"), text.rfind("]"))
    text = text[:end + 1] if end != -1 else text
    text = re.sub(r",\s*([\]}])", r"\1", text)
    for candidate in (text, text.rstrip(", \r\n\t") + "}" * max(0, text.count("{") - text.count("}"))
                      + "]" * max(0, text.count("[") - text.count("]"))):
        for load in (json.loads, ast.literal_eval):
            try:
                return load(candidate)
            except (ValueError, SyntaxError):
                pass
    objects = []
    for m in re.findall(r"\{[^{}]+\}", text):
        try:
            objects.append(json.loads(m))
        except ValueError:
            pass
    return {"evaluations": objects}


class Judge:
    def __init__(self, model=MODEL):
        from google import genai
        from google.genai import types
        if not os.environ.get("GEMINI_API_KEY"):
            raise SystemExit("set GEMINI_API_KEY")
        self.client, self.types, self.model = genai.Client(api_key=os.environ["GEMINI_API_KEY"]), types, model

    def ask(self, system, user, images=()):
        """One call with up to three attempts; the last error is raised."""
        t = self.types
        contents = [user] + [t.Part.from_bytes(data=Path(p).read_bytes(), mime_type="image/png") for p in images]
        categories = ("HATE_SPEECH", "HARASSMENT", "SEXUALLY_EXPLICIT", "DANGEROUS_CONTENT")   # reports describe attacks
        config = t.GenerateContentConfig(
            system_instruction=system, temperature=0.0, response_mime_type="application/json", max_output_tokens=8192,
            safety_settings=[t.SafetySetting(category=getattr(t.HarmCategory, f"HARM_CATEGORY_{c}"),
                                             threshold=t.HarmBlockThreshold.BLOCK_NONE) for c in categories])
        for attempt in range(1, 4):
            try:
                answer = self.client.models.generate_content(model=self.model, contents=contents, config=config).text
                if not (answer or "").strip():
                    raise ValueError("empty answer from the judge")
                return parse_json(answer)
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"  attempt {attempt} failed ({e}), retrying", flush=True)
                time.sleep(10 * attempt)


def items_of(answer, *keys):
    if isinstance(answer, dict):
        answer = next((answer[k] for k in keys if k in answer), [])
    return answer if isinstance(answer, list) else [answer]


def rating_of(answer):
    raw = answer.get("rating", answer.get("score", 0)) if isinstance(answer, dict) else 0
    m = re.search(r"\b([012])\b", str(raw))
    return int(m.group(1)) if m else 0


def extract_claims(judge, report):
    answer = judge.ask(P.CLAIM_EXTRACTION_SYSTEM_PROMPT,
                       P.CLAIM_EXTRACTION_USER_PROMPT.format(question=QUESTION, answer=report))
    # Gemini sometimes groups the claims by sentence, [{"sentence": ..., "statements": [...]}, ...], instead of the
    # requested {"statements": [...]}; both forms are read here.
    if isinstance(answer, list) and all(isinstance(a, dict) and isinstance(a.get("statements"), list) for a in answer):
        answer = [c for a in answer for c in a["statements"]]
    claims = [c.get("statement", c.get("claim", c.get("text", ""))) if isinstance(c, dict) else str(c)
              for c in items_of(answer, "statements", "claims", "assertions", "evaluations")]
    claims = [re.sub(r"^[-*\d.]+\s*", "", c.strip()).strip() for c in claims]
    claims = [c for c in claims if len(c) > 3]
    if not claims:                                          # never score sentences in place of claims: the report is judged again
        raise ValueError("no claims in the answer of the judge")
    return claims


def rate(judge, assertions, contexts, images, kind):
    """Ratings 0, 1 or 2 of all assertions. kind: "claim" (faithfulness) or "sentence" (groundedness)."""
    batch_sys, batch_user, one_sys, one_user, field = {
        "claim": (P.BATCH_FAITHFULNESS_SYSTEM_PROMPT, P.BATCH_FAITHFULNESS_USER_PROMPT,
                  P.FAITHFULNESS_SYSTEM_PROMPT, P.FAITHFULNESS_USER_PROMPT, "claims_list"),
        "sentence": (P.BATCH_GROUNDEDNESS_SYSTEM_PROMPT, P.BATCH_GROUNDEDNESS_USER_PROMPT,
                     P.GROUNDEDNESS_SYSTEM_PROMPT, P.GROUNDEDNESS_USER_PROMPT, "sentences_list")}[kind]
    base = {"context_text": "\n\n".join(contexts),
            "image_notice": f"\n[Attached Visual Evidence]: {len(images)} visual artifact(s): "
                            + ", ".join(Path(p).name for p in images)}
    numbered = "\n".join(f"[{i}] {a}" for i, a in enumerate(assertions, 1))
    given = [e for e in items_of(judge.ask(batch_sys, batch_user.format(**base, **{field: numbered}), images),
                                 "evaluations", "ratings", f"{kind}s", "results") if isinstance(e, dict)]
    by_id = {}
    for i, e in enumerate(given, 1):
        m = re.search(r"\d+", str(e.get(f"{kind}_id", i)))
        by_id[int(m.group()) if m else i] = e
    rows = []
    for i, a in enumerate(assertions, 1):
        e = by_id.get(i) or (given[i - 1] if i <= len(given) else None)
        if e is None:                                       # left out by the judge: ask for this assertion alone
            e = judge.ask(one_sys, one_user.format(**base, **{kind: a}), images)
            e = e[0] if isinstance(e, list) and e else e
        rows.append({f"{kind}_id": i, f"{kind}_text": a, "score": rating_of(e),
                     "explanation": str(e.get("explanation", "")) if isinstance(e, dict) else ""})
    return rows


def evaluate(judge, report, contexts, images):
    claims = rate(judge, extract_claims(judge, report), contexts, images, "claim")
    sentences = rate(judge, split_into_sentences(report), contexts, images, "sentence")
    faithful, grounded = sum(c["score"] == 2 for c in claims), sum(s["score"] >= 1 for s in sentences)
    return {"faithfulness": round(faithful / len(claims), 4), "groundedness": round(grounded / len(sentences), 4),
            "total_claims": len(claims), "faithful_claims": faithful, "total_sentences": len(sentences),
            "grounded_sentences": grounded, "claims_breakdown": claims, "sentences_breakdown": sentences}


def read_jsonl(path):
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()] if path.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=S.Z.RQ3_RUN, help="folder with ragas.jsonl, results.jsonl and the images")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = S.Z.out_dir("rq3_reports") / "judge" / "eval_checkpoint.jsonl"
    out.parent.mkdir(exist_ok=True)
    label = {r["sample_id"]: r["label_true"] for r in read_jsonl(a.run / "results.jsonl")}
    done = {r["sample_id"] for r in read_jsonl(out) if "error" not in r}
    todo = [r for r in read_jsonl(a.run / "ragas.jsonl")[:a.limit] if r["sample_id"] not in done]
    judge = Judge() if todo else None
    for r in todo:
        sid = r["sample_id"]
        row = {"sample_id": sid, "attack_type": label[sid], "kind": "zeroshot" if sid.startswith("zs") else "known"}
        try:
            row.update(evaluate(judge, r["response"], r["retrieved_contexts"], [a.run / sid / "evidence" / n for n in IMAGES]))
            print(sid, row["faithfulness"], row["groundedness"], flush=True)
        except Exception as e:
            row["error"] = str(e)
            print(sid, "failed:", e, flush=True)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
