"""Layer 1 as used by the explanation layer: p(x) and exact TreeSHAP of one trained AE-XGBoost checkpoint.

  eng = Layer1Engine("B1", 0, "P1_http_flood")
  A = eng.build_input(X)            # X: raw flows (83 features) -> [83 scaled | 16 AE latent | reconstruction error]
  eng.predict(A)                    # attack probability
  eng.shap_values(A)                # 100 additive contributions in log-odds (XGBoost pred_contribs, bias dropped)

Nothing is trained here: a missing scaler, autoencoder or booster raises an error.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import zeta_paths as Z  # noqa: E402

FS, MODEL, AE_DIM = "S0", "ae_xgb", 16


def use_layer1(bset):
    """Select the benign set and make the Layer 1 modules (data, encoders, common) importable. One set per process."""
    if os.environ.setdefault("ZETA_SET", bset) != bset:
        raise RuntimeError(f"this process already uses benign set {os.environ['ZETA_SET']}")
    p = str(Z.LAYER1_CODE / "training")
    if p not in sys.path:
        sys.path.insert(0, p)


class Layer1Engine:
    def __init__(self, bset, seed, campaign, threads=4):
        use_layer1(bset)
        import xgboost as xgb
        import encoders
        from common import FEATURE_SETS, encoder_dir, model_dir

        for name, f in (("scaler", "scaler.pkl"), ("ae", "meta.json"), ("ae", "ae_best.pt")):
            if not (encoder_dir(name, FS, seed) / f).exists():
                raise FileNotFoundError(encoder_dir(name, FS, seed) / f)
        self.model_file = model_dir(MODEL, FS, seed, campaign) / "model.ubj"
        self.scaler = encoders.get_scaler(seed, FS)
        self.ae = encoders.get_ae(seed, FS)
        self.bst = xgb.Booster()
        self.bst.load_model(str(self.model_file))
        self.bst.set_param({"nthread": threads})
        self.base_names = list(FEATURE_SETS[FS])
        self.feature_names = self.base_names + [f"ae_latent_{i}" for i in range(AE_DIM)] + ["ae_recon_error"]
        self.n_base = len(self.base_names)
        self.threshold = None                         # tau_alpha, set by retrieval.store.load_cell
        self.base_value = 0.0

    def build_input(self, X):
        Xs = self.scaler(np.asarray(X, dtype=np.float32))
        return np.concatenate([Xs, self.ae.features(Xs)], axis=1)

    def predict(self, A):
        import xgboost as xgb
        return self.bst.predict(xgb.DMatrix(np.asarray(A, dtype=np.float32)))

    def shap_values(self, A):
        import xgboost as xgb
        c = self.bst.predict(xgb.DMatrix(np.asarray(A, dtype=np.float32)), pred_contribs=True)
        self.base_value = float(c[0, -1])
        return c[:, :-1].astype(np.float64)
