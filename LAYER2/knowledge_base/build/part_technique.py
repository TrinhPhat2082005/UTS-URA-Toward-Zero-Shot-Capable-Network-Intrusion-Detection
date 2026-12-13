"""M and B: what the label of an alert means, keyed by ATT&CK technique.

  M-<label>         the mapping sentence: technique ids from Borisenko et al. (2022), Table II, names from ATT&CK  rendered
  M-<adapter>-<l>   the same for the labels of the corrected release (mapping/adapters/), with the source named    rendered
  B-<T>             ATT&CK description of the technique                                                            verbatim
  B-DET-<T>         its analytics that use network data components                                                 rendered
  B-CAPEC-<n>       description of every CAPEC entry linked to the technique, at most 120 words                    verbatim

An entry stands for its sub-technique if it has one, otherwise for its technique.
"""
from __future__ import annotations

import common as C
import mitre


def technique_ids(table):
    """{label: [technique ids]} in the order of Table II."""
    return {lab: [e["sub_technique"] or e["technique"] for e in row["entries"]] for lab, row in table["labels"].items()}


def _mapping_text(label, row):
    parts = []
    for e in row["entries"]:
        s = f"tactic {mitre.tactic_name(e['tactic'])} ({e['tactic']}), technique {mitre.technique(e['technique'])['name']} ({e['technique']})"
        if e["sub_technique"]:
            s += f", sub-technique {mitre.technique(e['sub_technique'])['name']} ({e['sub_technique']})"
        parts.append(s)
    return f"Reference label {label} is mapped by Borisenko et al. (2022), Table II, to " + "; and to ".join(parts) + "."


def adapter_technique_ids(adapter):
    """The same for the labels of an adapter."""
    return {lab: [e["sub_technique"] or e["technique"] for e in row["entries"]] for lab, row in adapter["labels"].items()}


SOURCE_NAME = {"borisenko-2022": "Borisenko et al. (2022)"}
KIND_TEXT = {"published": "Source of this mapping: {name}, {locator}.",
             "emulation": "Source of this mapping: attack emulation of the technique ({locator}).",
             "analyst": "Source of this mapping: analyst assignment."}


def _adapter_text(label, row):
    parts = []
    for e in row["entries"]:
        s = f"tactic {mitre.tactic_name(e['tactic'])} ({e['tactic']}), technique {mitre.technique(e['technique'])['name']} ({e['technique']})"
        if e["sub_technique"]:
            s += f", sub-technique {mitre.technique(e['sub_technique'])['name']} ({e['sub_technique']})"
        parts.append(s)
    pv = row["provenance"]
    tail = KIND_TEXT[pv["kind"]].format(name=SOURCE_NAME.get(pv.get("src"), pv.get("src")), locator=pv.get("locator", ""))
    return f"Reference label {label} is mapped to " + "; and to ".join(parts) + ". " + tail


def adapter_pid(adapter_id, label):
    return f"M-{adapter_id}-{C.pid_safe(label)}"


def build(ctx):
    table = ctx["mapping"]
    out = []
    for label, row in table["labels"].items():
        out.append(C.passage(f"M-{label}", "M", {"label": label}, "rendered", _mapping_text(label, row),
                             title=f"ATT&CK mapping of {label}", support=[row["row"]]))
    for ad in ctx.get("adapters", {}).values():
        for label, row in ad["labels"].items():
            pv = row["provenance"]
            support = [{k: pv[k] for k in ("src", "locator", "quote") if k in pv}]
            out.append(C.passage(adapter_pid(ad["id"], label), "M", {"label": label, "adapter": ad["id"]}, "rendered",
                                 _adapter_text(label, row), title=f"ATT&CK mapping of {label}", support=support))
    tids = sorted({t for ts in technique_ids(table).values() for t in ts}
                  | {t for ad in ctx.get("adapters", {}).values() for ts in adapter_technique_ids(ad).values() for t in ts})
    for tid in tids:
        t = mitre.technique(tid)
        out.append(C.passage(f"B-{tid}", "B", {"technique": tid}, "verbatim", t["description"],
                             title=f"ATT&CK {tid} {t['name']}",
                             source={"src": "attack-20.1", "locator": f"{tid} description"}))
        an = mitre.network_analytics(tid)
        if an:
            text = ("ATT&CK detection analytics of this technique that use network data sources: "
                    + " ".join(f"{a['id']} ({', '.join(a['components'])}): {C.normalize(a['description'])}" for a in an))
            out.append(C.passage(f"B-DET-{tid}", "B", {"technique": tid, "detection": True}, "rendered", text,
                                 title=f"ATT&CK detection analytics for {tid}",
                                 support=[{"src": "attack-20.1", "locator": f"analytic {a['id']} (detection strategy of {tid})",
                                           "quote": a["description"]} for a in an]))
        for c in mitre.capec_linked(tid):
            out.append(C.passage(f"B-{c['id']}", "B", {"capec": c["id"], "technique": tid}, "verbatim",
                                 mitre.clip_sentences(c["description"]), title=f"{c['id']} {c['name']}",
                                 source={"src": "capec-3.9", "locator": f"{c['id']} Description (CAPEC maps it to {tid})"}))
    # a CAPEC entry may be linked to several techniques: keep one passage
    seen, uniq = set(), []
    for p in out:
        if p["pid"] not in seen:
            seen.add(p["pid"])
            uniq.append(p)
    return uniq
