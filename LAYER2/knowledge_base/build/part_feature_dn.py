"""H1 used in the paper: the 83 columns of the DistriNet extractor (13a061520b) that produced the corrected release.

  column in `defined`    text written from the code of the fork, with the quoted lines                       defined
  other columns          sentence of the CICFlowMeter ReadMe, matched by the column name in FlowFeature.java  rendered
  H1-DN-DIRECTION        forward and backward as decided by the code of the fork                             defined

Source: definitions/extractors/cicflowmeter-distrinet.yaml. Passage ids are H1-DN-<column>.
"""
from __future__ import annotations

import re

import common as C

EXTRACTOR = "cicflowmeter-distrinet"
DEF_FILE = C.DEFINITIONS_DIR / "extractors" / f"{EXTRACTOR}.yaml"
ENTRY = re.compile(r'^\s*(\w+)\("([^"]+)",\s*"([^"]+)"[^)]*\),?')


def load():
    return C.load_yaml(DEF_FILE)


def fork_entries():
    """{column: its enum line} of FlowFeature.java in the fork."""
    out = {}
    raw = C.source_path(EXTRACTOR, "FlowFeature.java").read_text(encoding="utf-8", errors="replace")
    for line in raw.splitlines():
        m = ENTRY.match(line)
        if m:
            out[m.group(2)] = line.strip().split("//")[0].strip()
    return out


def master_readme(ctx):
    """{column name in the master branch: entry of feature_names.yaml}, e.g. "Total Fwd Packet"."""
    out = {}
    for f in ctx["feature_names"]:
        m = re.search(r'\("([^"]+)"', f["code_master"]["quote"])
        if m:
            out[m.group(1)] = f
    return out


def build(ctx):
    d = ctx["dn"]
    prefix = d["pid_prefix"]
    defined = {c: e for e in d["defined"] for c in e["applies_to"]}
    fork, master = fork_entries(), master_readme(ctx)
    out = []
    for col in d["columns"]:
        if col not in fork:
            raise KeyError(f"column {col!r} is not in FlowFeature.java of {EXTRACTOR}")
        name_ref = {"src": EXTRACTOR, "locator": "FlowFeature.java", "quote": fork[col]}
        m = master.get(col)
        group = d["groups"].get(col) or (m["group"] if m else "other")
        if col in defined:
            e = defined[col]
            text, support, kind = f"{col}: {e['text']}", e["support"] + [name_ref], "defined"
        elif m and m["readme"]:
            dd = m["definition"].rstrip()
            text = f"{col}: {dd}" + ("" if dd.endswith((".", ")")) else ".")
            support, kind = [m["readme"], name_ref], "rendered"
        else:
            raise KeyError(f"column {col!r} has neither a ReadMe sentence nor an entry in `defined`")
        out.append(C.passage(f"{prefix}{C.pid_safe(col)}", "H1",
                             {"feature": col, "group": group, "extractor": EXTRACTOR}, kind, text,
                             title=col, support=support))
    dr = d["direction"]
    out.append(C.passage(f"{prefix}DIRECTION", "H1", {"feature": "_direction", "group": "direction", "extractor": EXTRACTOR},
                         "defined", dr["text"], title="Forward and backward direction", support=dr["support"]))
    return out
