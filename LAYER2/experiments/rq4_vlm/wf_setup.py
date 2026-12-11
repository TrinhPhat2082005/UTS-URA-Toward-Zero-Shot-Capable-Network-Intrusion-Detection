"""
Walk-forward Layer 1 (thi nghiem S0 tren ban CSE-CIC-IDS2018 da sua) cho lan chay VLM cua RQ3.

Mot "tap thuc nghiem" = (tap benign, fold); o day: tap B1, seed 0, bo cot S0 (83 cot), mo hinh ae_xgb_mono_wf, 7 fold.
Moi thu chi DOC checkpoint va pool da co, khong bao gio train lai:

  WFEngine(fold)        giao dien giong gate/engine.Layer1Engine (feature_names, n_base, threshold, model.predict_proba,
                        build_input, shap_values, base_value) de evidence/build.EvidenceBuilder dung truc tiep.
                        X tho (83) -> scaler cua LAYER1 improved (signed log + StandardScaler) -> [83 | 16 latent AE |
                        e(x)] -> XGBoost MODEL_FILE (model_nocut.ubj: cung model voi bang RQ1). SHAP = pred_contribs, bo cot bias.
  load_store(fold)      retrieval.store.ReferenceStore tu pool <wf2018>/<set>/seed_<s>/<fold>/ (retrieval_pool.py):
                        R_shap, R_label, gia tri tho R_x (wf_prepare.py), tau_zd (meta.json, wf_prepare.py).
  benign_bounds()       {cot: (q0.1%, q99.9%)} cua benign train cua tap (dung cho dong bat thuong manh [A#]).

Duong dan (khong co duong dan tuyet doi):
  UTS_WF_ROOT    goc thi nghiem walk-forward (chua <set>/data va <set>/artifacts)   mac dinh <UTS_WS>/LAYER1_wf2018
  UTS_WF_POOLS   goc pool SHAP                                                        mac dinh <UTS_DATA>/artifacts/reference_sets/wf2018
Code LAYER1 improved (encoders, data, common) lay tu repo: paths.L1_REPO/{02_splits_improved, 03_training_improved}.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))           # LAYER2: experiments.paths, retrieval, evidence, ...
from experiments import paths                         # noqa: E402

SET, SEED, FS, MODEL, ALPHA = "B1", 0, "S0", "ae_xgb_mono_wf", 0.005
FOLDS = ["P1_http_flood", "Slowloris", "LOIC-UDP", "SSH", "Web", "Bot", "Infiltration"]
# Lan chay VLM chi dung MOT bo (B1, seed 0, fold P1_http_flood): R = luong tan cong train cua fold nay,
# alert da biet tu val cua fold, alert chua biet tu test cua fold (cac nhan bi giu lai).
RUN_FOLDS = ["P1_http_flood"]
PROFILE = "cicids2018_corrected"
AE_DIM = 16
# 2026-12-03: mo hinh cua RQ1 la ban KHONG cat cay (model_nocut.ubj = moi cay den diem dung som); pool tuong ung do
# retrieval_pool.py WF_NOCUT=1 ghi vao reference_sets/wf2018_nocut. Dat UTS_WF_MODEL_FILE=model.ubj + UTS_WF_POOLS=.../wf2018
# de chay lai ban cat cu.
MODEL_FILE = os.environ.get("UTS_WF_MODEL_FILE", "model_nocut.ubj")
SCORE_MODEL = MODEL + ("_nocut" if MODEL_FILE == "model_nocut.ubj" else "")   # thu muc tep diem cua mo hinh
RUN_DIR = "rq4_vlm_wf_nocut" if MODEL_FILE == "model_nocut.ubj" else "rq4_vlm_wf"   # thu muc ket qua duoi paths.OUT
TAU_ZD_Q = 0.95                                      # Q_0.95 cua s(q) tren alert da biet cua val, tru mau da chon

WF_ROOT = Path(os.environ.get("UTS_WF_ROOT", paths.WS / "LAYER1_wf2018"))
POOLS = Path(os.environ.get("UTS_WF_POOLS", paths.ARTIFACTS / "reference_sets" /
                            ("wf2018_nocut" if MODEL_FILE == "model_nocut.ubj" else "wf2018")))


def pool_dir(fold, set_name=SET, seed=SEED):
    return POOLS / set_name / f"seed_{seed}" / fold


def use_layer1_improved(set_name=SET):
    """Dat bien moi truong + sys.path cho code LAYER1 improved; goi truoc moi import encoders/data/common."""
    os.environ.setdefault("UTS_IMPROVED_SPLITS", str(WF_ROOT / set_name / "data"))
    os.environ.setdefault("UTS_L1I_ART", str(WF_ROOT / set_name / "artifacts"))
    for sub in ("03_training_improved", "02_splits_improved"):
        p = str(paths.L1_REPO / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


class _Proba:
    """Boc xgboost.Booster thanh .predict_proba (n, 2) cho EvidenceBuilder."""

    def __init__(self, bst):
        self.bst = bst

    def predict_proba(self, A):
        import xgboost as xgb
        p = self.bst.predict(xgb.DMatrix(np.asarray(A, dtype=np.float32)))
        return np.column_stack([1.0 - p, p])


class WFEngine:
    def __init__(self, fold, set_name=SET, seed=SEED, fs=FS, model=MODEL):
        use_layer1_improved(set_name)
        import xgboost as xgb
        import encoders
        from common import FEATURE_SETS, encoder_dir, model_dir

        # chi doc checkpoint co san: get_scaler / get_ae se TRAIN neu thieu file, nen kiem truoc
        for name, f in (("scaler", "scaler.pkl"), ("ae", "meta.json"), ("ae", "ae_best.pt")):
            if not (encoder_dir(name, fs, seed) / f).exists():
                raise FileNotFoundError(f"thieu {encoder_dir(name, fs, seed) / f}: khong train lai o day")
        mf = model_dir(model, fs, seed, fold) / MODEL_FILE
        meta = json.loads((pool_dir(fold, set_name, seed) / "meta.json").read_text(encoding="utf-8"))
        if hashlib.sha256(mf.read_bytes()).hexdigest() != meta["model_sha256"]:
            raise ValueError(f"{mf} khac model cua pool ({meta['model_sha256'][:12]})")

        self.fold, self.set, self.seed, self.fs = fold, set_name, seed, fs
        self.scaler = encoders.get_scaler(seed, fs)
        self.ae = encoders.get_ae(seed, fs, "cpu")
        bst = xgb.Booster()
        bst.load_model(str(mf))
        bst.set_param({"nthread": 4})
        self.bst, self.model = bst, _Proba(bst)
        self.base_names = list(FEATURE_SETS[fs])
        self.feature_names = self.base_names + [f"ae_latent_{i}" for i in range(AE_DIM)] + ["ae_recon_error"]
        self.n_base, self.n_features = len(self.base_names), len(self.feature_names)
        self.threshold = float(meta["tau"])           # Q_{1-alpha} cua diem benign val (retrieval_pool.py)
        self.meta = meta
        self.base_value = 0.0

    def build_input(self, X):
        Xs = self.scaler(np.asarray(X, dtype=np.float32))
        return np.concatenate([Xs, self.ae.features(Xs)], axis=1)

    def shap_values(self, A):
        import xgboost as xgb
        c = self.bst.predict(xgb.DMatrix(np.asarray(A, dtype=np.float32)), pred_contribs=True)
        self.base_value = float(c[0, -1])
        return c[:, :-1].astype(np.float64)


def load_store(fold, set_name=SET, seed=SEED, fs=FS, model=MODEL, feature_names=None):
    """Tap R cua lan chay VLM: moi tan cong train + val cua fold (R_vlm_<fs>.npz, wf_prepare.py); tau_zd tu meta.json."""
    from retrieval.store import ReferenceStore
    d = pool_dir(fold, set_name, seed)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if "R_vlm" not in meta:
        raise KeyError(f"{d / 'meta.json'} chua co R_vlm / tau_zd: chay wf_prepare.py truoc")
    z = np.load(d / meta["R_vlm"], allow_pickle=False)
    base = [str(c) for c in z["columns"][: z["R_x"].shape[1]]]
    names = feature_names or base + [f"ae_latent_{i}" for i in range(AE_DIM)] + ["ae_recon_error"]
    if len(names) != z["R_shap"].shape[1] or len(z["R_label"]) != meta["n_R_vlm"]:
        raise ValueError("R_vlm lech so chieu SHAP hoac so dong voi meta.json")
    return ReferenceStore(z["R_shap"], z["R_label"], x=z["R_x"], row_ids=np.arange(len(z["R_label"])),
                          feature_names=names, base_feature_names=base, tau_zd=float(meta["tau_zd"]),
                          source=str(d / meta["R_vlm"]))


def bounds_file(set_name=SET, seed=SEED, fs=FS):
    return POOLS / set_name / f"seed_{seed}" / f"benign_bounds_{fs}.json"


def benign_bounds(set_name=SET, seed=SEED, fs=FS):
    obj = json.loads(bounds_file(set_name, seed, fs).read_text(encoding="utf-8"))
    return {c: (v[0], v[1]) for c, v in obj["bounds"].items()}, tuple(obj["q"])
