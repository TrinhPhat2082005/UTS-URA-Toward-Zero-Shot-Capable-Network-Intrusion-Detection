"""H3: conditional artefacts of the 2018 extractor (definitions/artefacts.yaml).

They are stored for the original release and never selected for the corrected release used in the paper.
"""
from __future__ import annotations

import common as C


def build(ctx):
    known = {f["csv"] for f in ctx["feature_names"]}
    out = []
    for a in ctx["artefacts"]:
        when = a["when"] or {}
        bad = [c for c, _, _ in when.get("all", []) + when.get("any", []) if c not in known]
        if bad:
            raise ValueError(f"{a['pid']}: unknown columns {bad}")
        out.append(C.passage(a["pid"], "H3", {"artefact": a["pid"]}, "defined", a["text"],
                             title=a["pid"], support=a["support"], when=a["when"]))
    return out
