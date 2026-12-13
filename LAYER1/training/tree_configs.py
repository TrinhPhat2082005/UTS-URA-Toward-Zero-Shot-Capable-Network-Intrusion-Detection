"""
Fixed configuration of the tree models: one setting for every benign set, seed and withheld campaign, chosen before
any result was seen. The hybrids use the XGBoost setting. ZETA_THREADS sets the CPU threads of Random Forest (default 4).
"""
from __future__ import annotations

import os

MAX_ROUNDS = 1000
XGB_THREADS = 2              # part of the configuration: the rows drawn by `subsample` depend on the number of threads
EARLY_STOP = 50              # rounds without improvement of the log loss on the fold's validation split

XGB = dict(objective="binary:logistic", eval_metric="logloss", grow_policy="lossguide", max_depth=0, max_leaves=255,
           min_child_weight=1.0, learning_rate=0.1, gamma=0.0, reg_lambda=1.0, reg_alpha=0.0, subsample=0.8,
           colsample_bytree=0.8, tree_method="hist")
RF = dict(n_estimators=500, criterion="gini", max_depth=None, max_leaf_nodes=None, min_samples_leaf=1,
          max_features="sqrt", bootstrap=True, class_weight="balanced_subsample")


def threads() -> int:
    return int(os.environ.get("ZETA_THREADS", "4"))


def make_xgb(seed: int, y, monotone=None):
    import xgboost as xgb
    neg_pos = float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)
    return xgb.XGBClassifier(**XGB, n_estimators=MAX_ROUNDS, early_stopping_rounds=EARLY_STOP,
                             scale_pos_weight=neg_pos, monotone_constraints=monotone, n_jobs=XGB_THREADS,
                             random_state=seed)


def make_rf(seed: int):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(**RF, n_jobs=threads(), random_state=seed)
