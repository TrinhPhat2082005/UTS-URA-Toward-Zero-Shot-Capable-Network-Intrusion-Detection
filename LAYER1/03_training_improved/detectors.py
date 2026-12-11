"""
Per-fold detectors. Interface: fit(train: Part) then score(X) -> float array, higher = attack.

XGBoost family (the gate and its variants), input = scaler(X) [+ encoder features]:
  xgb            XGBoost-only
  ae_xgb_mono    + AE latent (free) + reconstruction error (monotone +1)       <- ours
  svdd_xgb_mono  + K sphere distances + d_min (all monotone +1)                <- ours
  ae_xgb         as ae_xgb_mono without monotone constraints                   (ablation)
  svdd_xgb       as svdd_xgb_mono without monotone constraints                 (ablation)
  ae_err_xgb_mono  + AE reconstruction error only (monotone +1), latent dropped (ablation)

XGBoost settings: 03_training/common/xgb_config_mono.py with early stopping removed (fixed 500
trees, no use of val during training) and random_state = seed. scale_pos_weight =
(#benign / #attack in train) / 2, as in the original-release runs.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb

XGB_PARAMS = dict(
    objective="binary:logistic", eval_metric="aucpr", n_estimators=500, learning_rate=0.03, max_depth=6,
    gamma=0.2, min_child_weight=3, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, reg_alpha=0.1,
    tree_method="hist", n_jobs=-1,
)
SCALE_POS_DIVISOR = 2.0

XGB_MODELS = {
    "xgb": {"encoder": None, "monotone": False},
    "ae_xgb_mono": {"encoder": "ae", "monotone": True},
    "svdd_xgb_mono": {"encoder": "svdd", "monotone": True},
    "ae_xgb": {"encoder": "ae", "monotone": False},
    "svdd_xgb": {"encoder": "svdd", "monotone": False},
    # latent dropped: only the anomaly signal (reconstruction error, monotone +1) is added
    "ae_err_xgb_mono": {"encoder": "ae", "monotone": True, "latent": False},
    # test 2026-11-21 (Protocol A'): reconstruction error only, without the monotone constraint
    "ae_err_xgb": {"encoder": "ae", "monotone": False, "latent": False},
    # --- test 2026-11-21: XGBoost in random-forest mode (one round of 200 parallel deep trees, row
    # subsampling, sqrt(d) features per split), to test whether the gap to RF comes from bagging +
    # random subspace rather than from the classifier family. Same inputs as xgb / ae_xgb_mono.
    "xgbrf": {"encoder": None, "monotone": False, "forest": True},
    "ae_xgbrf_mono": {"encoder": "ae", "monotone": True, "forest": True},
    "svdd_xgbrf_mono": {"encoder": "svdd", "monotone": True, "forest": True},
}

# Random-forest mode (XGBoost docs "Random Forests in XGBoost"), set close to the sklearn RF baseline
# (200 trees, unlimited depth, sqrt features). colsample_bynode "sqrt" is resolved at fit time.
# --- pilot (2026-11-21, one fold): reg_lambda 1.0, min_child_weight 1.0 -> ~210 leaves/tree, a third of
#     the sklearn RF trees (~570 leaves, depth ~27 on Web seed 0), because lambda shrinks small leaves:
# XGB_FOREST_PARAMS = dict(
#     objective="binary:logistic", eval_metric="aucpr", n_estimators=1, num_parallel_tree=200, learning_rate=1.0,
#     max_depth=0, grow_policy="lossguide", max_leaves=0, min_child_weight=1.0, gamma=0.0,
#     subsample=0.632, colsample_bytree=1.0, colsample_bynode="sqrt", reg_lambda=1.0, reg_alpha=0.0,
#     tree_method="hist", n_jobs=-1,
# )
# Tree size matched to the sklearn RF (no leaf shrinkage, small leaves allowed: ~630 leaves/tree). Chosen
# by tree size, not by zero-shot recall. Class weight keeps the XGBoost-family rule
# scale_pos_weight = (#benign/#attack)/2 (SCALE_POS_DIVISOR), shared with xgb and the hybrids.
XGB_FOREST_PARAMS = dict(
    objective="binary:logistic", eval_metric="aucpr", n_estimators=1, num_parallel_tree=200, learning_rate=1.0,
    max_depth=0, grow_policy="lossguide", max_leaves=0, min_child_weight=0.1, gamma=0.0,
    subsample=0.632, colsample_bytree=1.0, colsample_bynode="sqrt", reg_lambda=0.0, reg_alpha=0.0,
    tree_method="hist", n_jobs=-1,
)


class XGBDetector:
    def __init__(self, name: str, scaler, encoder=None, seed: int = 0, device: str = "cpu"):
        spec = XGB_MODELS[name]
        if (spec["encoder"] is None) != (encoder is None):
            raise ValueError(f"{name}: encoder mismatch")
        self.name, self.spec, self.scaler, self.encoder = name, spec, scaler, encoder
        self.seed, self.device = seed, device
        self.model = None
        self.n_base = None

    def inputs(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler(X)
        if self.encoder is None:
            return Xs
        # --- original (before the latent-ablation test, 2026-11-20); same result when latent kept:
        # return np.concatenate([Xs, self.encoder.features(Xs)], axis=1)
        # --- test: ae_err_xgb_mono drops the free latent columns, keeps only the monotone ones
        F = self.encoder.features(Xs)                # [free columns | monotone columns]
        if not self.keep_latent:
            F = F[:, self.encoder.n_free:]
        return np.concatenate([Xs, F], axis=1)

    @property
    def keep_latent(self) -> bool:
        return self.spec.get("latent", True)

    def monotone(self) -> tuple[int, ...] | None:
        if not self.spec["monotone"]:
            return None
        # --- original (before the latent-ablation test, 2026-11-20):
        # return tuple([0] * self.n_base + [0] * self.encoder.n_free + [1] * self.encoder.n_mono)
        # --- test: no free latent columns when the model drops them
        n_free = self.encoder.n_free if self.keep_latent else 0
        return tuple([0] * self.n_base + [0] * n_free + [1] * self.encoder.n_mono)

    def fit(self, train) -> "XGBDetector":
        self.n_base = train.X.shape[1]
        A = self.inputs(train.X)
        y = train.y
        scale_pos = float((y == 0).sum()) / float((y == 1).sum()) / SCALE_POS_DIVISOR
        mono = self.monotone()
        if mono is not None and len(mono) != A.shape[1]:
            raise RuntimeError(f"monotone length {len(mono)} != {A.shape[1]} columns")
        # --- original (before the forest-mode test, 2026-11-21):
        # self.model = xgb.XGBClassifier(**XGB_PARAMS, random_state=self.seed, device=self.device,
        #                                scale_pos_weight=scale_pos, monotone_constraints=mono)
        self.model = xgb.XGBClassifier(**self.params(A.shape[1]), random_state=self.seed, device=self.device,
                                       scale_pos_weight=scale_pos, monotone_constraints=mono)
        self.model.fit(A, y, verbose=False)
        self.model.set_params(device="cpu")       # score on CPU: same numbers whatever the train device
        return self

    def params(self, n_inputs: int) -> dict:
        if not self.spec.get("forest", False):
            return dict(XGB_PARAMS)
        p = dict(XGB_FOREST_PARAMS)
        if p["colsample_bynode"] == "sqrt":
            p["colsample_bynode"] = float(np.sqrt(n_inputs) / n_inputs)
        return p

    def score(self, X: np.ndarray, batch: int = 500_000) -> np.ndarray:
        out = [self.model.predict_proba(self.inputs(X[i:i + batch]))[:, 1] for i in range(0, len(X), batch)]
        return np.concatenate(out).astype(np.float32)

    def info(self) -> dict:
        mono = self.monotone()
        # --- original (before the forest-mode test, 2026-11-21): {**XGB_PARAMS, ...}
        return {"params": {**self.params(int(self.model.n_features_in_)), "random_state": self.seed, "device": self.device,
                           "scale_pos_weight": float(self.model.get_params()["scale_pos_weight"])},
                "n_base": self.n_base, "n_inputs": int(self.model.n_features_in_),
                "n_monotone": int(sum(mono)) if mono else 0}

    def save(self, d):
        # --- original: self.model.save_model(str(d / "model.json"))
        # forest mode: 200 deep trees -> binary UBJSON (much smaller than JSON)
        self.model.save_model(str(d / ("model.ubj" if self.spec.get("forest", False) else "model.json")))
