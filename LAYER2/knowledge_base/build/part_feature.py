"""H1 for the original release: definitions of the CICFlowMeter-V3 (50d668db) columns, and of the Layer 1 input features.

  no `replaces` note     "<column>: <ReadMe definition>."                                                   rendered
  with `replaces` notes  the ReadMe does not match the code of this version: the notes are the definition   defined
                         (definitions/feature_notes.yaml, with the source lines)
  `adds` notes           follow the definition (unit, payload, ...)
  Dst Port, Protocol, ae_recon_error, ae_latent     definitions/model_features.yaml
  H1-DIRECTION           ReadMe sentence that defines forward and backward                                  verbatim

Only H1-ae_* is selected under the profile of the paper; its other features come from part_feature_dn.py.
"""
from __future__ import annotations

import common as C
from flag_order import FLAG_OF_NAME, flag_column_holds

DIRECTION_QUOTE = ("It can be used to generate bidirectional flows, where the first packet determines the forward "
                   "(source to destination) and backward (destination to source) directions, hence the statistical "
                   "time-related features can be calculated separately in the forward and backward directions.")
RELATIONS = ("replaces", "adds")


def _notes_for(col, ctx, holds):
    """Notes of a column (definitions/feature_notes.yaml): relation `replaces` or `adds`, see above."""
    notes = []
    for n in ctx["feature_notes"]:
        if col not in n["applies_to"]:
            continue
        if n.get("relation") not in RELATIONS:
            raise ValueError(f"{n['id']}: relation must be one of {RELATIONS}")
        text = n["text"]
        if "{holds}" in text or "{named}" in text:
            held = holds.get(col)
            if n["id"] == "XN-FLAG-ORDER" and held == FLAG_OF_NAME.get(col):
                continue                                   # this column holds the flag in its name
            text = text.format(holds=held, named=FLAG_OF_NAME.get(col, held))
        notes.append({"id": n["id"], "text": text, "support": n["support"], "relation": n["relation"]})
    return notes


def build(ctx):
    out, holds = [], flag_column_holds()
    model = {f: e for e in ctx["model_features"] for f in e["applies_to"]}
    csv_cols = {f["csv"] for f in ctx["feature_names"]}
    for f in ctx["feature_names"]:
        col = f["csv"]
        notes = _notes_for(col, ctx, holds)
        replaces = [n for n in notes if n["relation"] == "replaces"]
        if f["readme"] and replaces:
            text = f"{col}: " + " ".join(n["text"] for n in replaces)
            support = [s for n in replaces for s in n["support"]] + [f["code_2018"]]
            notes = [n for n in notes if n["relation"] != "replaces"]
            kind = "defined"
        elif f["readme"]:
            d = f["definition"].rstrip()
            text = f"{col}: {d}" + ("" if d.endswith((".", ")")) else ".")   # the ReadMe has no full stop
            support = [f["readme"], f["code_2018"]]
            kind = "rendered"
        else:
            e = model[col]
            text, support, kind = e["text"], e["support"] + [f["code_2018"]], "defined"
        out.append(C.passage(f"H1-{C.pid_safe(col)}", "H1", {"feature": col, "group": f["group"]}, kind, text,
                             title=col, support=support, notes=notes))
    for e in ctx["model_features"]:
        if e["applies_to"][0] in csv_cols:
            continue                                   # done above
        key = "ae_latent" if e["pid"] == "H1-ae_latent" else e["applies_to"][0]
        out.append(C.passage(e["pid"], "H1", {"feature": key, "group": "model"}, "defined", e["text"],
                             title=key, support=e["support"]))
    out.append(C.passage("H1-DIRECTION", "H1", {"feature": "_direction", "group": "direction"}, "verbatim",
                         DIRECTION_QUOTE, title="Forward and backward direction",
                         source={"src": "cicflowmeter-readme", "locator": "ReadMe.txt, introduction"}))
    return out
