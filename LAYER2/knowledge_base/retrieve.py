"""
Select the knowledge passages of ONE alert from store/passages.jsonl and store/index.json (no network, no YAML).

    kb = KnowledgeBase()
    sel = kb.select(label="DoS Hulk", flagged=False, features=["Fwd Seg Size Min", "Dst Port"],
                    x_raw={"Protocol": 6, "Dst Port": 80})

  M, B  by label: the mapping sentence of the label, then for each technique its ATT&CK description (B-<T>), network
        analytics (B-DET-<T>, if any) and linked CAPEC patterns (B-CAPEC-n). Role "attack_type_background".
        Flagged alert: no M; B has role "nearest_background", a point of comparison only.
  H1    definition of every feature given, plus the rows of table C when flagged; the 16 latent dimensions share one
        passage; H1-..DIRECTION is added when a forward or backward feature is selected.
  H2    protocol, destination port if registered at IANA (with the caveat H2-PORT-NOTE), and the RFC definition of each
        TCP flag whose counter is among the features.
  G     mitigation candidates of each technique (ATT&CK "mitigates" relations and CAPEC Mitigations). Not for flagged alerts.

A passage that should exist but does not raises KeyError; an unregistered port is only listed in `missing`. Protocol and
port values that are not finite numbers select nothing.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from config import KB_PROFILE

STORE = Path(__file__).resolve().parent / "store"


def pid_safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name.replace("/", "_per_")).strip("_")


def _finite_int(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if math.isfinite(f) else None


@dataclass
class Selection:
    passages: list = field(default_factory=list)      # [{pid, cite, part, role, reason, title, text}] in prompt order
    mitigations: list = field(default_factory=list)   # [{pid, title, text}] the G candidates, also in passages
    missing: list = field(default_factory=list)       # [{pid, reason}]
    techniques: list = field(default_factory=list)    # techniques of the label; empty when flagged
    kb_sha256: str = ""

    def pids(self):
        return [p["pid"] for p in self.passages]


class KnowledgeBase:
    def __init__(self, store_dir=STORE, profile=KB_PROFILE):
        lines = (Path(store_dir) / "passages.jsonl").read_text(encoding="utf-8").splitlines()
        self.passages = {p["pid"]: p for p in map(json.loads, filter(str.strip, lines))}
        self.index = json.loads((Path(store_dir) / "index.json").read_text(encoding="utf-8"))
        prof = self.index["profiles"][profile]
        self.labels, self.flag_of, self.h1_prefix = prof["labels"], prof["flag_column_holds"], prof["h1_prefix"]
        self.discrete, self.protocols = prof["discrete_features"], set(prof["protocol_iana_values"])
        self.map_source = f"mapping table {prof['adapter']}"
        self.mitigations_of = {}
        for p in self.passages.values():
            if p["part"] == "G":
                self.mitigations_of.setdefault(p["keys"]["technique"], []).append(p)

    @staticmethod
    def _text(p):
        parts = [p["text"]] + [n["text"] for n in p.get("notes", [])]
        return " ".join(s if s.rstrip().endswith((".", ")", "?", "!")) else s.rstrip() + "." for s in parts)

    def _add(self, sel, pid, role, reason):
        if pid in sel.pids():
            return False
        if pid not in self.passages:
            if not pid.startswith("H2-PORT-"):
                raise KeyError(f"no passage {pid} ({reason})")
            sel.missing.append({"pid": pid, "reason": reason})
            return False
        p = self.passages[pid]
        sel.passages.append({"pid": pid, "cite": pid, "part": p["part"], "role": role, "reason": reason,
                             "title": p.get("title"), "text": self._text(p)})
        return True

    def _h1_pid(self, feature):
        if feature.startswith("ae_latent"):
            return "H1-ae_latent"
        return ("H1-" if feature.startswith("ae_") else self.h1_prefix) + pid_safe(feature)

    def select(self, label, flagged, features, x_raw, contrast_features=()):
        sel = Selection(kb_sha256=self.index["kb_sha256"])
        info = self.labels[label]
        role = "nearest_background" if flagged else "attack_type_background"

        # M, B: label -> techniques
        if not flagged:
            sel.techniques = list(info["techniques"])
            self._add(sel, info["m_pid"], role, f"ATT&CK mapping of reference label {label}")
        for tid in info["techniques"]:
            why = f"technique of reference label {label} ({self.map_source})"
            self._add(sel, f"B-{tid}", role, why)
            if info["detection"].get(tid):
                self._add(sel, f"B-DET-{tid}", role, f"network detection analytics of {why}")
            for cid in info["capec"].get(tid, []):
                self._add(sel, f"B-{cid}", role, f"CAPEC pattern linked to {why}")

        # H1: features of the explanation, then the rows of table C
        feats = list(features) + (list(contrast_features) if flagged else [])
        for i, f in enumerate(feats):
            self._add(sel, self._h1_pid(f), "definition",
                      "top-|phi| feature" if i < len(features) else "row of contrast table C")
        if any("fwd" in f.lower() or "bwd" in f.lower() for f in feats):
            self._add(sel, f"{self.h1_prefix}DIRECTION", "definition", "a selected feature is directional")

        # H2: protocol, port, TCP flags
        proto, port = _finite_int(x_raw.get("Protocol")), _finite_int(x_raw.get("Dst Port"))
        if proto in self.protocols:
            self._add(sel, f"H2-PROTO-{proto}", "definition", f"Protocol = {proto}")
        if port is not None and self._add(sel, f"H2-PORT-{port}", "definition", f"Dst Port = {port}"):
            self._add(sel, "H2-PORT-NOTE", "caveat", "a port passage was selected")
        for f in feats:
            flag = self.flag_of.get(f)
            if flag:
                self._add(sel, f"H2-FLAG-{flag}", "definition", f"column '{f}' holds the {flag} flag")
                if flag in ("ECE", "CWR"):
                    self._add(sel, "H2-FLAG-ECN-SETUP", "definition", f"column '{f}' holds the {flag} flag")

        # G: mitigation candidates
        if not flagged:
            for tid in info["techniques"]:
                for p in self.mitigations_of.get(tid, []):
                    self._add(sel, p["pid"], "mitigation_option",
                              f"mitigation candidate for technique {tid} of reference label {label}")
                    sel.mitigations.append({"pid": p["pid"], "title": p["title"], "text": p["text"]})
        return sel
