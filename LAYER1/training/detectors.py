"""
Inputs and monotone constraints of the XGBoost family.

  xgb       scaler(X)
  ae_xgb    scaler(X) | AE latent (free) | reconstruction error (monotone +1)        proposed
  svdd_xgb  scaler(X) | K sphere distances | d_min (all monotone +1)                 proposed
"""
from __future__ import annotations

import numpy as np

ENCODER = {"xgb": None, "ae_xgb": "ae", "svdd_xgb": "svdd"}


class DetectorInput:
    def __init__(self, name: str, scaler, encoder=None):
        if (ENCODER[name] is None) != (encoder is None):
            raise ValueError(f"{name}: encoder mismatch")
        self.scaler, self.encoder = scaler, encoder

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler(X)
        return Xs if self.encoder is None else np.concatenate([Xs, self.encoder.features(Xs)], axis=1)

    def monotone(self, n_base: int) -> tuple[int, ...] | None:
        if self.encoder is None:
            return None
        return tuple([0] * n_base + [0] * self.encoder.n_free + [1] * self.encoder.n_mono)
