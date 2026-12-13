"""G: mitigation candidates of a technique, along the links that MITRE itself declares.

  G-<T>-<M-id>          ATT&CK "<M-id> mitigates <T>": mitigation name and description of the relationship    rendered
  G-<T>-<CAPEC-n>-<k>   k-th Mitigation of every CAPEC entry linked to <T>                                    verbatim

Texts end at a sentence border, after at most 80 words. The VLM chooses among these candidates; a flagged alert gets none.
"""
from __future__ import annotations

import common as C
import mitre
from part_technique import adapter_technique_ids, technique_ids


def build(ctx):
    out = []
    tids = sorted({t for ts in technique_ids(ctx["mapping"]).values() for t in ts}
                  | {t for ad in ctx.get("adapters", {}).values() for ts in adapter_technique_ids(ad).values() for t in ts})
    for tid in tids:
        for mid, name, desc in mitre.mitigations(tid):
            quote = mitre.clip_sentences(desc, max_words=80)
            out.append(C.passage(f"G-{tid}-{mid}", "G", {"technique": tid, "mitigation": mid, "source": "attack"},
                                 "rendered", f"{mid} {name}: {quote}", title=f"{mid} {name} (for {tid})",
                                 support=[{"src": "attack-20.1", "locator": f"relationship {mid} mitigates {tid}",
                                           "quote": quote}]))
        for c in mitre.capec_linked(tid):
            for k, m in enumerate(c["mitigations"], 1):
                out.append(C.passage(f"G-{tid}-{c['id']}-{k}", "G",
                                     {"technique": tid, "mitigation": f"{c['id']}#{k}", "source": "capec"},
                                     "verbatim", mitre.clip_sentences(m, max_words=80),
                                     title=f"{c['id']} {c['name']}, mitigation {k} (for {tid})",
                                     source={"src": "capec-3.9", "locator": f"{c['id']} Mitigations, item {k}"}))
    return out
