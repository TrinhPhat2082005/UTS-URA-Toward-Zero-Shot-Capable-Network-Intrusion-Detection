"""
H1 cua profile cicids2018_corrected: dinh nghia 83 cot cua bo trich xuat DistriNet @13a061520b
(definitions/extractors/cicflowmeter-distrinet.yaml). Khoa theo bo trich xuat, khong theo nhan hay dataset.

  - Cot co trong `defined`: text viet tu ma nguon cua fork (defined, kem trich dan ma).
  - Cot con lai: cau ReadMe CICFlowMeter, noi qua ten cot trong FlowFeature.java @master
    (feature_names.yaml, code_master); kem trich dan ten cot trong FlowFeature.java cua fork (rendered).
  - Khong co ghi chu nao ve loi, artefact hay chat luong du lieu (profile nay khong co H3).

    pid H1-DN-<cot>   khoa {"feature": <cot>, "extractor": "cicflowmeter-distrinet"}
Feature cua autoencoder (H1-ae_*) dung chung voi profile goc (part_feature.py); chieu forward/backward
la H1-DN-DIRECTION (muc `direction` cua yaml, viet tu ma fork), khong dung H1-DIRECTION cua ReadMe.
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
    """{ten cot: dong enum nguyen van} doc tu FlowFeature.java cua fork (nguon da khoa)."""
    out = {}
    raw = C.source_path(EXTRACTOR, "FlowFeature.java").read_text(encoding="utf-8", errors="replace")
    for line in raw.splitlines():
        m = ENTRY.match(line)
        if m:
            out[m.group(2)] = line.strip().split("//")[0].strip()
    return out


def master_readme(ctx):
    """{ten cot @master: muc feature_names.yaml} (code_master la ten cot @master, vd "Total Fwd Packet")."""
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
            raise KeyError(f"cot {col!r} khong co trong FlowFeature.java cua {EXTRACTOR}")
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
            raise KeyError(f"cot {col!r}: khong co cau ReadMe va khong co trong `defined`")
        out.append(C.passage(f"{prefix}{C.pid_safe(col)}", "H1",
                             {"feature": col, "group": group, "extractor": EXTRACTOR}, kind, text,
                             title=col, support=support))
    # chieu forward/backward theo ma cua fork (thay H1-DIRECTION cua ReadMe trong profile nay)
    dr = d["direction"]
    out.append(C.passage(f"{prefix}DIRECTION", "H1", {"feature": "_direction", "group": "direction", "extractor": EXTRACTOR},
                         "defined", dr["text"], title="Forward and backward direction", support=dr["support"]))
    return out
