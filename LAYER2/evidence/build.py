"""
Evidence of ONE flow, on CPU and without the VLM.

    raw flow (83 features) -> Layer 1: p(x)                            stage "layer1"
                           -> p(x) < tau_alpha: stop, no report
                           -> TreeSHAP vector (100 contributions)      stage "shap"
                           -> reference lookup: label, s(q), flag      stage "lookup"     retrieval/store.py
                           -> contrast table C (flagged alerts only)   stage "contrast"   evidence/contrast.py
                           -> knowledge passages                       stage "kb_select"  knowledge_base/retrieve.py
                           -> SHAP waterfall + 4 flow charts           stage "images"     utils/

Strong deviations [A1].. are continuous features whose value lies outside the [0.1%, 99.9%] range of the benign training
flows AND whose SHAP contribution pushes towards attack; at most 5, largest contribution first.

The result is a JSON-ready dict, which pipeline.py writes to <sample_id>/evidence/.
"""
from __future__ import annotations

import math
import os

import numpy as np

from utils.timing import StageTimer

N_TOP = 5                                 # contributions listed as top features
N_ANOM = 5                                # strong deviations listed at most
ANOM_Q = (0.001, 0.999)                   # benign range used for them
FACT_COLUMNS = ("Protocol", "Dst Port")   # always part of the flow record
N_WATERFALL = 11                          # features visible on the SHAP waterfall (utils/plot_shap.py)


def unit_of(name):
    """Unit of a raw CICFlowMeter value, or None for counts and codes."""
    n = name.lower()
    if n.endswith("bytes/s"):
        return "bytes/s"
    if n.endswith("packets/s"):
        return "packets/s"
    if any(k in n for k in ("iat", "duration", "active", "idle", "flow time")):
        return "microseconds"
    if "variance" in n:
        return "bytes squared"
    if any(k in n for k in ("length", "seg size", "segment size", "packet size", "init win", "bytes")):
        return "bytes"
    return None


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _json_num(v):
    return v if v is None or math.isfinite(v) else str(v)


class EvidenceBuilder:
    """Holds Layer 1, the reference set and the knowledge base; build() runs once per flow."""

    def __init__(self, l1, store, kb, anomaly_bounds):
        """anomaly_bounds: {feature: (low, high)} of the benign training flows."""
        self.l1, self.store, self.kb, self.bounds = l1, store, kb, anomaly_bounds
        self.names = list(l1.feature_names)
        self.base = self.names[: l1.n_base]
        if store.feature_names != self.names:
            raise ValueError("the reference set and Layer 1 do not have the same feature space")

    def build(self, row, out_dir, timer=None):
        t = timer or StageTimer()
        x_raw = {c: _num(row[c]) for c in self.base}
        X = np.array([[np.nan if x_raw[c] is None else x_raw[c] for c in self.base]], dtype="float64")

        with t("layer1"):
            A = self.l1.build_input(X)
            p = float(self.l1.predict(A)[0])
        rec = {"p": p, "tau_alpha": float(self.l1.threshold), "alert": bool(p >= self.l1.threshold)}
        if not rec["alert"]:
            return rec

        with t("shap"):
            phi = np.asarray(self.l1.shap_values(A)[0], dtype="float64")
        with t("lookup"):
            look = self.store.lookup(phi)

        shown = [self.names[i] for i in np.argsort(-np.abs(phi))[:N_WATERFALL]]
        contrast = None
        if look.flagged:
            from evidence.contrast import contrast_table
            with t("contrast"):
                contrast = contrast_table(phi, x_raw, self.store, look.winners, look.label, self.kb.discrete)
        with t("kb_select"):
            sel = self.kb.select(look.label, look.flagged, shown, x_raw,
                                 contrast_features=[r["feature_key"] for r in contrast["rows"]] if contrast else ())
        with t("images"):
            images = self._images(row, phi, A[0], p, out_dir)

        rec.update({
            "top_features": [{"name": self.names[i], "phi": float(phi[i]), "model_value": float(A[0, i]),
                              "raw_value": _json_num(x_raw[self.names[i]]) if self.names[i] in x_raw else None}
                             for i in np.argsort(-np.abs(phi))[:N_TOP]],
            "flow_record": self._flow_record(shown, x_raw),
            "anomalies": self._anomalies(phi, x_raw),
            "anomaly_q": list(ANOM_Q),
            "lookup": {
                "label": look.label, "votes": look.votes, "novelty": look.novelty, "tau_zd": look.tau_zd,
                "flagged": look.flagged, "n_winners": int(len(look.winners)),
                "neighbours": [{"label": str(self.store.labels[i]), "distance": float(d)}
                               for i, d in zip(look.neighbours, look.distances)],
            },
            "contrast": contrast,
            "kb": {"sha256": sel.kb_sha256, "techniques": sel.techniques, "passages": sel.passages,
                   "mitigations": sel.mitigations, "missing": sel.missing},
            "images": images,
        })
        return rec

    def _flow_record(self, shown, x_raw):
        """[X]: raw values of protocol, destination port and the traffic features on the waterfall."""
        cols = list(FACT_COLUMNS) + [n for n in shown if n in x_raw and n not in FACT_COLUMNS]
        return [{"name": c, "unit": unit_of(c), "raw_value": _json_num(x_raw.get(c))} for c in cols]

    def _anomalies(self, phi, x_raw):
        skip, hits = set(self.kb.discrete), []
        for i, n in enumerate(self.base):
            v = x_raw.get(n)
            if n in skip or n not in self.bounds or v is None or not math.isfinite(v) or phi[i] <= 0:
                continue
            lo, hi = self.bounds[n]
            if v > hi:
                hits.append((float(phi[i]), n, v, "above", hi))
            elif v < lo:
                hits.append((float(phi[i]), n, v, "below", lo))
        hits.sort(key=lambda h: -h[0])
        return [{"id": f"A{k}", "name": n, "raw_value": v, "side": side, "bound": float(b), "phi": p}
                for k, (p, n, v, side, b) in enumerate(hits[:N_ANOM], 1)]

    def _images(self, row, phi, a, p, out_dir):
        from utils import plot_flow, plot_shap
        os.makedirs(out_dir, exist_ok=True)
        shap_png = plot_shap.save_waterfall(phi, a, self.names, p, os.path.join(out_dir, "shap_waterfall.png"),
                                            base_value=self.l1.base_value)
        return [shap_png] + plot_flow.generate_flow_charts(row, out_dir)
