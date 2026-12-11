"""
Shared tuning configuration of the tree models (RF, XGBoost gate + hybrids, LightGBM), Protocol A'.
Reasoning, sources and limits: TUNING.md (same folder). Used by tune.py, refit_tuned.py and latency.py.

Fairness rule: every model is tuned over its own capacity parameters with the same number of
configurations (12), the same nested leave-one-pattern-out criterion, the same data subset and seed, and
no access to the test campaign. A deployment constraint is set per role: the gate (XGBoost and the
hybrids) must meet the exact-TreeSHAP budget below; equal max_depth is NOT the fairness rule.
"""
from __future__ import annotations

import itertools
import math
import os

FS = "S1"
TUNE_SEED = 0
OUTER_FOLDS = ["P1_http_flood", "Slowloris", "LOIC-UDP", "SSH", "Web", "Bot", "Infiltration"]

# Inner selection patterns per outer fold: fixed, the same for every model. Infiltration is never an
# inner target (42% of its flows are identical to benign vectors on S1; every model is capped near 0.45).
INNER = {
    "P1_http_flood": ["Slowloris", "LOIC-UDP"],
    "Slowloris": ["LOIC-UDP", "SSH"],
    "LOIC-UDP": ["SSH", "Web"],
    "SSH": ["Web", "Bot"],
    "Web": ["Bot", "P1_http_flood"],
    "Bot": ["P1_http_flood", "Slowloris"],
    "Infiltration": ["SSH", "Bot"],
}

# Tuning subset (same for every model): the same fixed share of benign train and of every attack label, so the
# benign/attack ratio (and with it the class-weight factor of the grid) is the one of the full fold data.
# --- first version (2026-11-22, stopped after 6 trials): 20% benign + at most 20K flows per attack label. The cap
#     never binds (<= 16K per label in attack_train), so the subset had benign/attack ~1.07 instead of ~5.3 and the
#     class-weight axis was degenerate (scale_pos_weight 1 vs 1.07).
# SUBSET_ATTACK_CAP = 20_000
SUBSET_BENIGN_FRAC = 0.20
SUBSET_ATTACK_FRAC = 0.20
SUBSET_SEED = 0

# Objective: mean inner zero-shot recall at these FPR budgets (tau = (1 - a) quantile, 'higher', of benign val);
# tie-break (|delta| < TIE) by pAUC[0, 1%], then by the cheaper model.
OBJ_ALPHAS = (0.001, 0.005, 0.01)
TIE = 0.01

# ---- exact-TreeSHAP budget of the gate (TUNING.md section 2) -----------------------------------------
# Median single-flow pred_contribs time, 1 thread, this laptop: ms ~= A + B * T + C * U / 1e6, with
# U = sum_t L_t * D_t^2 (leaves and max leaf depth of each tree). Fitted on 13 tree slices of two saved gates
# (old 500 x depth 6: 3.6 ms; Probst 4168 x depth 13: 46.9 ms). Re-fit with latency.py --fit on other hardware.
SHAP_COST = {"A": 0.55, "B": 0.0030, "C": 2.25}
SHAP_BUDGET_MS = 10.0

# ---- boosting rounds ------------------------------------------------------------------------------------
MAX_ROUNDS = 1000
EARLY_STOP = 50              # rounds without improvement of logloss on the fold (or inner) val split

# ---- grids (12 configurations per model; config 0 = the default point) ---------------------------------
# v2 (2026-11-22): one capacity axis shared by the three families -- the leaf budget per tree {63, 255, 1023} with
# free depth (XGBoost grows leaf-wise, grow_policy lossguide, as LightGBM) -- plus one leaf-size floor per family
# (RF leaf 1 fixed / XGB min_child_weight / LightGBM min_child_samples) and the class-weight factor. Reason: v1 gave
# RF unlimited depth and pure leaves while XGBoost was capped at depth 6-10 with min_child_weight 1, which in
# hessian units blocks splits in near-pure regions (TUNING.md section 1).
# --- v1 (stopped after 2 of 7 outer folds; trials kept as *_v1_depth_grid.bak):
# XGB_FIXED = dict(objective="binary:logistic", eval_metric="logloss", min_child_weight=1.0, gamma=0.0,
#                  reg_lambda=1.0, reg_alpha=0.0, subsample=0.8, colsample_bytree=0.8, tree_method="hist")
# LGBM_FIXED = dict(objective="binary", min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
#                   max_depth=-1)
# RF_FIXED = dict(max_depth=None, bootstrap=True, criterion="gini")
LEARNING_RATE = 0.1          # fixed for both boosting families (common NIDS value; chosen by both v1 folds)
XGB_FIXED = dict(objective="binary:logistic", eval_metric="logloss", grow_policy="lossguide", max_depth=0,
                 learning_rate=LEARNING_RATE, gamma=0.0, reg_lambda=1.0, reg_alpha=0.0, subsample=0.8,
                 colsample_bytree=0.8, tree_method="hist")
LGBM_FIXED = dict(objective="binary", learning_rate=LEARNING_RATE, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, max_depth=-1)
RF_FIXED = dict(max_depth=None, min_samples_leaf=1, bootstrap=True, criterion="gini")
RF_TREES_TUNE, RF_TREES_FINAL = 250, 500


def _grid(default: dict, axes: dict) -> list[dict]:
    """Full grid over axes, with the default point first."""
    keys = list(axes)
    out = [dict(zip(keys, v)) for v in itertools.product(*axes.values())]
    out.sort(key=lambda c: c != default)
    assert out[0] == default and len(out) == len({tuple(sorted(c.items())) for c in out})
    return out


# class weight: "balanced" = negatives / positives (scale_pos_weight) or sklearn balanced_subsample; "none" = 1
# --- v1 grids:
# GRIDS = {
#     "xgb": _grid({"max_depth": 8, "learning_rate": 0.1, "class_weight": "balanced"},
#                  {"max_depth": [6, 8, 10], "learning_rate": [0.05, 0.1], "class_weight": ["none", "balanced"]}),
#     "rf": _grid({"max_features": "sqrt", "min_samples_leaf": 1, "class_weight": "balanced"},
#                 {"max_features": ["sqrt", 0.25], "min_samples_leaf": [1, 2, 5], "class_weight": ["none", "balanced"]}),
#     "lgbm": _grid({"num_leaves": 255, "learning_rate": 0.1, "class_weight": "balanced"},
#                   {"num_leaves": [63, 255, 1023], "learning_rate": [0.05, 0.1], "class_weight": ["none", "balanced"]}),
# }
LEAVES = [63, 255, 1023]
GRIDS = {
    "xgb": _grid({"max_leaves": 255, "min_child_weight": 1.0, "class_weight": "balanced"},
                 {"max_leaves": LEAVES, "min_child_weight": [0.1, 1.0], "class_weight": ["none", "balanced"]}),
    "rf": _grid({"max_leaf_nodes": 1023, "max_features": "sqrt", "class_weight": "balanced"},
                {"max_leaf_nodes": LEAVES, "max_features": ["sqrt", 0.25], "class_weight": ["none", "balanced"]}),
    "lgbm": _grid({"num_leaves": 255, "min_child_samples": 20, "class_weight": "balanced"},
                  {"num_leaves": LEAVES, "min_child_samples": [5, 20], "class_weight": ["none", "balanced"]}),
}
assert all(len(g) == 12 for g in GRIDS.values())

# the hybrids are not tuned separately: they inherit the XGBoost choice of the same outer fold
INHERITS = {"ae_xgb_mono": "xgb", "svdd_xgb_mono": "xgb"}


def cfg_id(cfg: dict) -> str:
    return ",".join(f"{k}={cfg[k]}" for k in sorted(cfg))


def rf_max_features(v, n_features: int):
    """0.25 -> ceil(0.25 p) (Probst et al. 2019 mtry as a fraction of p, rounded up); 'sqrt' unchanged."""
    return v if isinstance(v, str) else max(1, math.ceil(v * n_features))


def make_model(family: str, cfg: dict, seed: int, y, n_features: int, final: bool = False, monotone=None):
    """Unfitted estimator of a tree family for one grid configuration."""
    pos = float((y == 1).sum())
    neg_pos = float((y == 0).sum()) / max(pos, 1.0)
    threads = int(os.environ["UTS_L1I_THREADS"]) if "UTS_L1I_THREADS" in os.environ else None
    # --- v1: xgb max_depth=cfg["max_depth"], learning_rate=cfg["learning_rate"]; lgbm learning_rate=cfg[...];
    #     rf min_samples_leaf=cfg["min_samples_leaf"]
    if family == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(**XGB_FIXED, n_estimators=MAX_ROUNDS, early_stopping_rounds=EARLY_STOP,
                                 max_leaves=cfg["max_leaves"], min_child_weight=cfg["min_child_weight"],
                                 scale_pos_weight=neg_pos if cfg["class_weight"] == "balanced" else 1.0,
                                 monotone_constraints=monotone, n_jobs=threads if threads is not None else -1, random_state=seed)
    if family == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(**LGBM_FIXED, n_estimators=MAX_ROUNDS, num_leaves=cfg["num_leaves"],
                                  min_child_samples=cfg["min_child_samples"],
                                  scale_pos_weight=neg_pos if cfg["class_weight"] == "balanced" else 1.0,
                                  n_jobs=threads if threads is not None else 12, random_state=seed, verbose=-1)
    if family == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**RF_FIXED, n_estimators=RF_TREES_FINAL if final else RF_TREES_TUNE,
                                      max_leaf_nodes=cfg["max_leaf_nodes"],
                                      max_features=rf_max_features(cfg["max_features"], n_features),
                                      class_weight="balanced_subsample" if cfg["class_weight"] == "balanced" else None,
                                      n_jobs=threads if threads is not None else 12, random_state=seed)
    raise ValueError(family)
