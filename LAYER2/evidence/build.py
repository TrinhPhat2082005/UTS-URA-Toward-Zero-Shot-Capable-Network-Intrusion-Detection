"""
Chang A cua Layer 2 cho MOT flow (CPU, khong goi VLM): dong flow tho -> bang chung day du de dung prompt.

    row (78 cot tho) -> Layer 1: p(x)                     chang "layer1"   (scale + AE + XGBoost)
                     -> p(x) >= tau_alpha ? (alert)        neu khong: dung, khong co bao cao
                     -> TreeSHAP phi (95 chieu)            chang "shap"
                     -> tra tap R: vote 5-NN, s(q), co      chang "lookup"   (retrieval/store.py)
                     -> bang C (chi khi bat co)             chang "contrast" (evidence/contrast.py)
                     -> chon doan KB                        chang "kb_select" (knowledge_base/retrieve.py)
                     -> 5 anh: SHAP waterfall + 4 chart     chang "images"

Profile KB (knowledge_base/retrieve.py): profile=None la ban phat hanh goc (cot co = co cua goi dau, ten cot bi hoan vi);
profile "cicids2018_corrected" dung bo trich xuat DistriNet (cot co = so goi mang co do tren ca flow, ten dung co).
Bat thuong manh [A1].. (khi co anomaly_bounds): cot lien tuc co gia tri ngoai [q0.1%, q99.9%] cua benign train
cung tap thuc nghiem VA phi > 0 (day ve tan cong); sap theo phi, toi da N_ANOM dong.

Ket qua la dict thuan JSON (pipeline.py ghi ra <sample_id>/evidence/). Thoi gian tung chang do bang
utils.timing.StageTimer (time.perf_counter), moi lan goi mot flow.
"""
from __future__ import annotations

import math
import os

import numpy as np

import config
from utils.timing import StageTimer

N_TOP = 5                       # so chieu |phi| lon nhat dua vao prompt ([E1]..[E5])
N_ANOM = 5                      # so dong bat thuong manh toi da ([A1]..[A5])
ANOM_Q = (0.001, 0.999)         # muc phan vi cua anomaly_bounds (benign train)
FACT_COLUMNS = ("Protocol", "Dst Port")   # luon dua vao prompt ([E6], [E7]) neu khong nam trong top
N_I1 = 11                       # so feature hien tren SHAP waterfall I1 (utils/plot_shap.py max_display=12, tru dong "other")


def unit_of(name):
    """Don vi cua gia tri tho (CICFlowMeter: thoi gian tinh bang microsecond, kich thuoc bang byte). None: dem / ma."""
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
    """Gia tri tho cua mot o: float neu doc duoc (NaN/Inf giu nguyen de KB tu bo qua), None neu khong phai so."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _json_num(v):
    return v if v is None or math.isfinite(v) else str(v)


class EvidenceBuilder:
    """Nap mot lan Layer 1, tap R va KB; build() chay cho tung flow."""

    def __init__(self, l1=None, store=None, kb=None, exclude_labels=None, anomaly_bounds=None):
        """anomaly_bounds: {cot: (q_lo, q_hi)} tu benign train cua cung tap thuc nghiem (None: khong co dong [A])."""
        from gate.engine import Layer1Engine
        from knowledge_base.retrieve import KnowledgeBase
        from retrieval.store import ReferenceStore

        self.l1 = l1 or Layer1Engine(config.VARIANT)
        self.exclude = list(config.RAG_EXCLUDE_LABELS if exclude_labels is None else exclude_labels)
        self.store = store or ReferenceStore.load(config.REFERENCE_SET_NPZ, exclude_labels=self.exclude)
        self.kb = kb or KnowledgeBase(strict=config.KB_STRICT)
        self.bounds = anomaly_bounds
        self.names = list(self.l1.feature_names)
        self.base = self.names[: self.l1.n_base]
        if self.store.feature_names != self.names:
            raise ValueError("Ten chieu cua tap R khac Layer 1: tap R phai build tu cung checkpoint")
        if self.store.x is None:
            raise ValueError("Tap R chua co gia tri tho (x__): chay retrieval/reference_set.py --add-raw")

    # ------------------------------------------------------------------------------------------
    def build(self, row, out_dir, timer=None, with_images=True):
        """with_images=False: bo chang ve 5 anh (demo live mode 2 chi can tra cuu + KB)."""
        t = timer or StageTimer()
        x_raw = {c: _num(row[c]) for c in self.base}
        X = np.array([[np.nan if x_raw[c] is None else x_raw[c] for c in self.base]], dtype="float64")

        with t("layer1"):
            A = self.l1.build_input(X)
            p = float(self.l1.model.predict_proba(A)[0, 1])
        rec = {"p": p, "tau_alpha": float(self.l1.threshold), "alert": bool(p >= self.l1.threshold)}
        if not rec["alert"]:
            return rec

        with t("shap"):
            phi = np.asarray(self.l1.shap_values(A)[0], dtype="float64")
        with t("lookup"):
            look = self.store.lookup(phi)

        top = self._top_features(phi, A[0], x_raw)
        i1 = [self.names[i] for i in np.argsort(-np.abs(phi))[:N_I1]]     # feature hien tren anh I1
        contrast = None
        if look.flagged:
            from evidence.contrast import contrast_table
            with t("contrast"):
                contrast = contrast_table(phi, x_raw, self.store, look.winners, look.label, self.kb.discrete)
        with t("kb_select"):
            sel = self.kb.select(look.label, look.flagged, i1, x_raw,
                                 contrast_features=[r["feature_key"] for r in contrast["rows"]] if contrast else (),
                                 exclude_labels=self.exclude)
        images = []
        if with_images:
            with t("images"):
                images = self._images(row, phi, A[0], p, out_dir)

        rec.update({
            "top_features": top,
            "x_facts": self._facts(x_raw, top),       # Protocol, Dst Port, co TCP
            "i1_features": i1,
            "flow_record": self._flow_record(i1, x_raw),   # [X]: gia tri tho cua feature tren I1 + Protocol, Dst Port
            "anomalies": self._anomalies(phi, x_raw),
            "anomaly_q": list(ANOM_Q),
            "profile": self.kb.profile,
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

    # ------------------------------------------------------------------------------------------
    def _top_features(self, phi, a, x_raw):
        """N_TOP chieu |phi| lon nhat: [E1]..[E5] voi phi, gia tri model thay (da scale) va gia tri tho.
        Cot co kem `holds` = co ma cot do THUC SU chua (ten cot bi hoan vi), de prompt noi ro ngay tai dong
        bang chung chu khong doi VLM doc dinh nghia H1 o cuoi."""
        # chi ban goc can `holds` (ten cot co bi hoan vi); profile da sua: cot chua dung co mang ten
        holds = self.kb.holds if self.kb.profile is None else {}
        idx = np.argsort(-np.abs(phi))[:N_TOP]
        out = []
        for k, i in enumerate(idx, 1):
            n = self.names[i]
            f = {"id": f"E{k}", "name": n, "phi": float(phi[i]), "model_value": float(a[i]),
                 "raw_value": _json_num(x_raw[n]) if n in x_raw else None}
            if n in holds:
                f["holds"] = holds[n]
            out.append(f)
        return out

    def _facts(self, x_raw, top):
        """Protocol, Dst Port va cac co cua goi dau (flow TCP) luon co trong prompt ([E6]...), ke ca khi khong
        nam trong top-|phi|: VLM can chung de doc dung anh va cac doan H2."""
        have = {f["name"] for f in top}
        out, k = [], len(top)
        for c in FACT_COLUMNS:
            if c not in have:
                k += 1
                out.append({"id": f"E{k}", "name": c, "raw_value": _json_num(x_raw.get(c))})
        if x_raw.get("Protocol") == 6:
            holds = self.kb.holds
            k += 1
            if self.kb.profile is None:
                on = sorted({flag for col, flag in holds.items() if x_raw.get(col)})
                out.append({"id": f"E{k}", "name": "TCP flags of the first packet",
                            "raw_value": ", ".join(on) if on else "none set"})
            else:
                # bo trich xuat da sua: moi cot "<co> Flag Count" dem so goi co co do tren ca flow
                cnt = {flag: x_raw.get(col) for col, flag in holds.items() if col.endswith("Flag Count")}
                on = [f"{flag} {int(v)}" for flag, v in cnt.items() if v and math.isfinite(v)]
                out.append({"id": f"E{k}", "name": "TCP packets carrying each flag over the flow",
                            "raw_value": ", ".join(on) if on else "no flag set"})
        return out

    def _flow_record(self, i1, x_raw):
        """[X] (ban v8): [{name, unit, raw_value}] cho Protocol, Dst Port roi cac feature luong tren I1 theo thu tu
        |phi| (bo ae_*: khong co gia tri tho). SHAP doc tu anh I1, khong ghi lai o day."""
        cols = list(FACT_COLUMNS) + [n for n in i1 if n in x_raw and n not in FACT_COLUMNS]
        return [{"name": c, "unit": unit_of(c), "raw_value": _json_num(x_raw.get(c))} for c in cols]

    def _anomalies(self, phi, x_raw):
        """Bat thuong manh: cot lien tuc nam ngoai [q_lo, q_hi] cua benign train va phi > 0."""
        if not self.bounds:
            return []
        skip = set(self.kb.discrete)
        hits = []
        for i, n in enumerate(self.names[: self.l1.n_base]):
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
        """5 anh: SHAP waterfall (gia tri model thay, khop SHAP) + 4 bieu do luong tu gia tri tho."""
        from utils import plot_flow, plot_shap
        os.makedirs(out_dir, exist_ok=True)
        shap_png = plot_shap.save_waterfall(phi, a, self.names, p, os.path.join(out_dir, "shap_waterfall.png"),
                                            base_value=float(getattr(self.l1, "base_value", 0.0)))
        return [shap_png] + list(plot_flow.generate_flow_charts(row, out_dir, profile=self.kb.profile))
