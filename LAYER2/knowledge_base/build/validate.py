"""Check the knowledge base; called at the end of build_kb.py, or alone:

  python validate.py                  mapping/, definitions/ and store/passages.jsonl
  python validate.py --definitions    only mapping/ and definitions/

  1. Every source file matches its sha256 in sources.lock.json.
  2. Every quotation {src, locator, quote} is verbatim in its source, and in the file its locator names.
  3. No evidence of another kind (statistics of the dataset, decisions of the authors).
  4. Table II: 14 labels; every ATT&CK id of an entry is in the quoted row and exists in ATT&CK v20.1. Same for adapters.
  5. No percentage in a sentence written for the knowledge base.
  6. Passage ids are unique; verbatim passages are verbatim; all others have support.
  7. Every label, technique, column, model feature, protocol and flag has its passage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import common as C
import mitre
from flag_order import FLAG_KEYS, flag_column_holds
from part_technique import adapter_pid, adapter_technique_ids, technique_ids

KINDS = {"verbatim", "rendered", "defined"}
FORBIDDEN_KEYS = ("data", "decision", "frequency_key")
PERCENT = re.compile(r"\d+(?:[.,]\d+)?\s*%")
ID_RE = re.compile(r"^(TA\d{4}|T\d{4}(?:\.\d{3})?)$")

# Quotations of fewer than five words are valid if verbatim; build_report.md lists them for review.
SHORT_QUOTES = {}          # {(src, quote): first locator}
REGISTRY_SOURCES = {"iana-ports", "iana-protocols"}   # rows copied by code


def _walk(node, path=""):
    """(path, dict) of every dict inside a nested structure."""
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f"{path}[{i}]")


def _percent(text, where, errors):
    for m in PERCENT.findall(text or ""):
        errors.append(f"{where}: percentage '{m}' in a defined sentence")


def check_evidence(node, where, sources, errors):
    for path, d in _walk(node):
        for k in FORBIDDEN_KEYS:
            if k in d:
                errors.append(f"{where}:{path}: key '{k}' is not allowed, evidence is quotations only")
        if "quote" in d:                       # {src, locator} alone is a reference, not a quotation
            if "src" not in d:
                errors.append(f"{where}:{path}: quotation without src")
            elif d["src"] not in sources:
                errors.append(f"{where}:{path}: source '{d['src']}' is not in sources.yaml")
            elif not C.quote_ok(d["src"], d["quote"], d.get("locator")):
                scope = C.locator_file(d["src"], d.get("locator")) or d["src"]
                errors.append(f"{where}:{path}: quotation is not verbatim in {scope}: {d['quote'][:90]!r}")
            elif len(d["quote"].split()) < 5 and d["src"] not in REGISTRY_SOURCES:
                SHORT_QUOTES.setdefault((d["src"], d["quote"]), d.get("locator", ""))


def check_lock(errors):
    lock = C.load_lock()
    for sid, spec in C.load_sources().items():
        for f in spec.get("files", []) + spec.get("local", []):
            p = C.source_path(sid, f["name"])
            want = lock.get(sid, {}).get("files", {}).get(f["name"], {}).get("sha256")
            if not p.exists():
                errors.append(f"lock: missing file {p}")
            elif C.sha256_source(sid, f["name"]) != want:
                errors.append(f"lock: {sid}/{f['name']} differs from sources.lock.json")


def check_mapping(table, errors):
    labels = table.get("labels", {})
    if len(labels) != 14:
        errors.append(f"mapping: Table II has 14 labels, the file has {len(labels)}")
    for label, row in labels.items():
        quote = row["row"]["quote"]
        if not row.get("entries"):
            errors.append(f"mapping {label}: no entry")
        for e in row.get("entries", []):
            for k in ("tactic", "technique", "sub_technique"):
                v = e.get(k)
                if v is None:
                    if k != "sub_technique":
                        errors.append(f"mapping {label}: missing {k}")
                    continue
                if not ID_RE.match(v):
                    errors.append(f"mapping {label}: {k} '{v}' is not an ATT&CK id")
                elif f"({v})" not in C.normalize(quote):
                    errors.append(f"mapping {label}: {k} {v} is not in the quoted row of Table II")
            try:
                mitre.tactic_name(e["tactic"])
                mitre.technique(e["technique"])
                if e.get("sub_technique"):
                    mitre.technique(e["sub_technique"])
            except KeyError as ex:
                errors.append(f"mapping {label}: id not in ATT&CK v20.1: {ex}")


PROVENANCE_KINDS = ("published", "emulation", "analyst")


def check_adapter(doc, name, errors):
    """Every label has entries and a provenance; for `published` the ids must be in the quoted row."""
    for label, row in doc.get("labels", {}).items():
        pv = row.get("provenance") or {}
        if pv.get("kind") not in PROVENANCE_KINDS:
            errors.append(f"adapter {name} {label}: provenance.kind must be one of {PROVENANCE_KINDS}")
        if not row.get("entries"):
            errors.append(f"adapter {name} {label}: no entry")
        for e in row.get("entries", []):
            for k in ("tactic", "technique", "sub_technique"):
                v = e.get(k)
                if v is None:
                    if k != "sub_technique":
                        errors.append(f"adapter {name} {label}: missing {k}")
                    continue
                if not ID_RE.match(v):
                    errors.append(f"adapter {name} {label}: {k} '{v}' is not an ATT&CK id")
                elif pv.get("kind") == "published" and f"({v})" not in C.normalize(pv.get("quote", "")):
                    errors.append(f"adapter {name} {label}: {k} {v} is not in the quoted row")
            try:
                mitre.tactic_name(e["tactic"])
                mitre.technique(e["technique"])
                if e.get("sub_technique"):
                    mitre.technique(e["sub_technique"])
            except KeyError as ex:
                errors.append(f"adapter {name} {label}: id not in ATT&CK v20.1: {ex}")


def check_definitions(sources, errors):
    files = sorted(C.MAPPING_DIR.glob("*.yaml")) + sorted(C.DEFINITIONS_DIR.glob("*.yaml"))
    for path in files:
        doc = C.load_yaml(path)
        check_evidence(doc, path.name, sources, errors)
        if path.parent == C.DEFINITIONS_DIR and path.name != "feature_names.yaml":
            for p, d in _walk(doc):
                if isinstance(d.get("text"), str):
                    _percent(d["text"], f"{path.name}:{p}.text", errors)
    check_mapping(C.load_yaml(C.MAPPING_DIR / "borisenko2022_table2.yaml"), errors)
    for path in sorted((C.MAPPING_DIR / "adapters").glob("*.yaml")):
        doc = C.load_yaml(path)
        check_evidence(doc, f"adapters/{path.name}", sources, errors)
        check_adapter(doc, path.name, errors)
    for path in sorted((C.DEFINITIONS_DIR / "extractors").glob("*.yaml")):
        doc = C.load_yaml(path)
        check_evidence(doc, f"extractors/{path.name}", sources, errors)
        for p, d in _walk(doc):
            if isinstance(d.get("text"), str):
                _percent(d["text"], f"extractors/{path.name}:{p}.text", errors)
    holds = flag_column_holds()
    for a in C.load_yaml(C.DEFINITIONS_DIR / "artefacts.yaml"):
        if a["pid"] == "H3-WINSCALE" and holds.get("PSH Flag Cnt") != "SYN":
            errors.append("H3-WINSCALE: column 'PSH Flag Cnt' no longer holds SYN")


def check_passages(sources, errors):
    if not C.PASSAGES_JSONL.exists():
        errors.append("missing store/passages.jsonl (run build_kb.py)")
        return []
    ps = [json.loads(line) for line in C.PASSAGES_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = set()
    for p in ps:
        pid = p.get("pid")
        if pid in seen:
            errors.append(f"passage {pid}: repeated id")
        seen.add(pid)
        if p.get("kind") not in KINDS:
            errors.append(f"passage {pid}: invalid kind '{p.get('kind')}'")
        if not p.get("text"):
            errors.append(f"passage {pid}: empty text")
        if p.get("kind") == "verbatim":
            src = p.get("source") or {}
            if not C.quote_ok(src.get("src", ""), p["text"], src.get("locator")):
                errors.append(f"passage {pid}: text is not verbatim in {src.get('src')}")
        elif not p.get("support"):
            errors.append(f"passage {pid}: {p.get('kind')} passage without support")
        if p.get("kind") == "defined":
            _percent(p.get("text"), f"passage {pid}", errors)
        for n in p.get("notes", []):
            _percent(n.get("text"), f"passage {pid} note {n.get('id')}", errors)
        check_evidence({"support": p.get("support"), "notes": p.get("notes")}, f"passage {pid}", sources, errors)
    return ps


def check_coverage(ps, errors):
    pids = {p["pid"] for p in ps}
    want = []
    table = C.load_yaml(C.MAPPING_DIR / "borisenko2022_table2.yaml")
    for label, tids in technique_ids(table).items():
        want.append((f"M-{label}", f"label {label}"))
        want += [(f"B-{t}", f"technique {t} ({label})") for t in tids]
    want += [(f"H1-{C.pid_safe(f['csv'])}", f"column {f['csv']}")
             for f in C.load_yaml(C.DEFINITIONS_DIR / "feature_names.yaml")]
    want += [(e["pid"], "model feature") for e in C.load_yaml(C.DEFINITIONS_DIR / "model_features.yaml")]
    want += [(f"H2-PROTO-{v}", f"protocol {v} (2018 extractor)")
             for e in C.load_yaml(C.DEFINITIONS_DIR / "model_features.yaml") for v in e.get("protocol_iana_values", [])]
    want += [("H2-PORT-NOTE", "port note")]
    want += [(f"H2-FLAG-{f}", f"flag {f}") for f in FLAG_KEYS]
    want += [(a["pid"], "artefact") for a in C.load_yaml(C.DEFINITIONS_DIR / "artefacts.yaml")]
    for path in sorted((C.MAPPING_DIR / "adapters").glob("*.yaml")):
        ad = C.load_yaml(path)
        for label, tids in adapter_technique_ids(ad).items():
            want.append((adapter_pid(ad["id"], label), f"adapter {ad['id']} label {label}"))
            want += [(f"B-{t}", f"technique {t} ({ad['id']} {label})") for t in tids]
    for path in sorted((C.DEFINITIONS_DIR / "extractors").glob("*.yaml")):
        dn = C.load_yaml(path)
        want += [(f"{dn['pid_prefix']}{C.pid_safe(c)}", f"column {c} ({dn['extractor']})") for c in dn["columns"]]
        want += [(f"H2-FLAG-{f}", f"flag {f} ({dn['extractor']})") for f in set(dn["flag_columns"].values())]
        want += [(f"H2-PROTO-{v}", f"protocol {v} ({dn['extractor']})") for v in dn.get("protocol_iana_values", [])]
    for pid, what in want:
        if pid not in pids:
            errors.append(f"coverage: {what} has no passage {pid}")


def run(definitions_only=False):
    errors = []
    SHORT_QUOTES.clear()
    sources = C.load_sources()
    check_lock(errors)
    check_definitions(sources, errors)
    if not definitions_only:
        ps = check_passages(sources, errors)
        if ps:
            check_coverage(ps, errors)
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--definitions", action="store_true")
    args = ap.parse_args()
    errors = run(args.definitions)
    for e in errors:
        print("  ERROR", e)
    print(f"\n{len(errors)} errors" if errors else "\nvalid: every quotation is verbatim, the mapping matches Table II, coverage is complete")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
