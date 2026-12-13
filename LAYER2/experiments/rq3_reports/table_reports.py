"""Table 7: judge scores of the 70 reports and the sources cited by their sentences.

  python table_reports.py [--judge FILE]      -> results/rq3_reports/table7.csv

Faithfulness and groundedness are means over reports. Source use is counted on the sentences the judge rated, pooled over
the reports of a group; a sentence that cites several kinds of source counts once for each:
  Image [I1]..[I5]    KB [K:<passage>]    Text [X], [C<n>], [A<n>], [Reference Lookup]    None: no citation at all
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

import settings as S

CITES = {"image": r"\[I[1-5]\]", "kb": r"\[K:[^\]]+\]",
         "text": r"\[X\]|\[C\d+(?:\s*,\s*C\d+)*\]|\[A\d+\]|\[reference lookup\]"}
CITES = {k: re.compile(v, re.IGNORECASE if k == "text" else 0) for k, v in CITES.items()}


def load(path):
    """Last successful row per report; failed API attempts are skipped."""
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return list({r["sample_id"]: r for r in rows if "error" not in r}.values())


def summarize(rows):
    cited = [{k: bool(p.search(s["sentence_text"])) for k, p in CITES.items()}
             for r in rows for s in r["sentences_breakdown"]]
    share = {k: 100 * sum(c[k] for c in cited) / len(cited) for k in CITES}
    return {"reports": len(rows), "faithfulness": sum(r["faithfulness"] for r in rows) / len(rows),
            "groundedness": sum(r["groundedness"] for r in rows) / len(rows), "sentences": len(cited), **share,
            "none": 100 * sum(not any(c.values()) for c in cited) / len(cited)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", type=Path, default=S.Z.RQ3_JUDGE / "eval_checkpoint.jsonl")
    rows = load(ap.parse_args().judge)
    table = pd.DataFrame([{"group": name, **summarize([r for r in rows if kind in (None, r["kind"])])}
                          for name, kind in (("Known attack", "known"), ("Withheld", "zeroshot"), ("All", None))])
    table.to_csv(S.Z.out_dir("rq3_reports") / "table7.csv", index=False)
    print(table.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
