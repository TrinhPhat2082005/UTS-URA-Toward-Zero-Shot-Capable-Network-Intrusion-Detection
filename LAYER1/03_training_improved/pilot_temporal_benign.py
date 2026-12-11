"""
Pilot (2026-11-22): does the random benign split flatter the tree gates? Benign by capture day instead.

  benign train  Wed 14/02 - Thu 22/02 (6 days)   560,000 sampled from the pool
  benign val    Fri 23/02, Wed 28/02             70,000   (tau_alpha)
  benign test   Thu 01/03, Fri 02/03             70,000   (FPR on later, unseen days)
A vector group (group_id) seen in an earlier set is removed from the later sets, as in build_splits.py.
Attack parts are the seed's Protocol A' parts (unchanged). Models: rf and xgb with the tuned configuration of
the fold (best.json), XGBoost with early stopping on val and the SHAP-budget cut, exactly as refit_tuned.py.
Reference: the existing random-split scores <ART>/scores/{rf,xgb}_tuned/S1/seed_<s>.
No existing file is changed. Results: <ART>/pilot_temporal/<fold>_seed<s>.json

  python pilot_temporal_benign.py --folds Web SSH --seed 1
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data  # noqa: E402
import encoders  # noqa: E402
import latency  # noqa: E402
import tree_configs as TC  # noqa: E402
from common import ART, C, FEATURE_SETS, SPLITS, ensure, score_file, set_seed  # noqa: E402
from refit_tuned import best_cfg  # noqa: E402

DAYS = {
    "train": ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018", "Tuesday-20-02-2018",
              "Wednesday-21-02-2018", "Thursday-22-02-2018"],
    "val": ["Friday-23-02-2018", "Wednesday-28-02-2018"],
    "test": ["Thursday-01-03-2018", "Friday-02-03-2018"],
}
SIZES = {"train": 560_000, "val": 70_000, "test": 70_000}


def temporal_benign(seed: int, fs: str) -> tuple[dict, dict]:
    pool = pd.read_parquet(SPLITS / "pools" / "benign_pool.parquet", columns=FEATURE_SETS[fs] + ["group_id", "day"])
    rng = np.random.default_rng(seed)
    seen, out, info = set(), {}, {}
    for k in ("train", "val", "test"):
        d = pool[pool["day"].isin(DAYS[k])]
        n_day = len(d)
        d = d[~d["group_id"].isin(seen)]
        n_new = len(d)
        d = d.iloc[np.sort(rng.choice(len(d), SIZES[k], replace=False))]
        seen |= set(d["group_id"].unique())
        out[k] = d[FEATURE_SETS[fs]].to_numpy(np.float32)
        info[k] = {"days": DAYS[k], "pool_rows": n_day, "rows_after_group_filter": n_new, "rows": len(d)}
    del pool
    return out, info


def metrics(val_s, val_y, test_s, test_y) -> dict:
    vb = val_s[val_y == 0]
    r = {}
    for a in TC.OBJ_ALPHAS:
        t = float(np.quantile(vb, 1 - a, method="higher"))
        r[f"tau@{a:g}"] = t
        r[f"zs_rec@{a:g}"] = float((test_s[test_y == 1] >= t).mean())
        r[f"test_fpr@{a:g}"] = float((test_s[test_y == 0] >= t).mean())
        r[f"known_rec@{a:g}"] = float((val_s[val_y == 1] >= t).mean())
    r["benign_val_at_min"] = float((vb <= vb.min()).mean())
    return r


def run(fold: str, seed: int, fs: str, ben: dict) -> dict:
    members = getattr(C, "PATTERN_FOLDS", {}).get(fold, [fold])
    held = {lab for g in members for lab in C.FOLD_GROUPS[g]}
    atr = data._seed_file(seed, "protocol_a/attack_train.parquet", fs)
    ava = data._seed_file(seed, "protocol_a/attack_val.parquet", fs)
    allatt = data._attack_all(fs)
    Atr = atr.loc[~atr["label"].isin(held), FEATURE_SETS[fs]].to_numpy(np.float32)
    Ava = ava.loc[~ava["label"].isin(held), FEATURE_SETS[fs]].to_numpy(np.float32)
    Ate = allatt.loc[allatt["fold_group"].isin(members), FEATURE_SETS[fs]].to_numpy(np.float32)
    sc = encoders.get_scaler(seed, fs)          # trees are invariant to the per-feature monotone scaling
    Xtr = sc(np.vstack([ben["train"], Atr]))
    ytr = np.r_[np.zeros(len(ben["train"])), np.ones(len(Atr))].astype(np.int8)
    Xva = sc(np.vstack([ben["val"], Ava]))
    yva = np.r_[np.zeros(len(ben["val"])), np.ones(len(Ava))].astype(np.int8)
    Xte = sc(np.vstack([ben["test"], Ate]))
    yte = np.r_[np.zeros(len(ben["test"])), np.ones(len(Ate))].astype(np.int8)
    res = {}
    for fam in ("rf", "xgb"):
        cfg, _ = best_cfg(fold, fam)
        set_seed(seed)
        est = TC.make_model(fam, cfg, seed, ytr, Xtr.shape[1], final=True)
        if fam == "xgb":
            est.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            k_es = int(est.best_iteration) + 1
            k = latency.budget_k(est.get_booster(), k_es)["k"]
            vs = est.predict_proba(Xva, iteration_range=(0, k))[:, 1]
            ts = est.predict_proba(Xte, iteration_range=(0, k))[:, 1]
            extra = {"k": k, "k_early_stop": k_es}
        else:
            est.fit(Xtr, ytr)
            vs, ts = est.predict_proba(Xva)[:, 1], est.predict_proba(Xte)[:, 1]
            extra = {"leaves_mean": float(np.mean([t.tree_.n_leaves for t in est.estimators_])),
                     "depth_mean": float(np.mean([t.tree_.max_depth for t in est.estimators_]))}
        m_new = metrics(vs, yva, ts, yte)
        z = np.load(score_file(fam + "_tuned", fs, seed, fold))
        m_old = metrics(z["val_score"], z["val_y"], z["test_score"], z["test_y"])
        res[fam] = {"cfg": cfg, "temporal": m_new, "random_split": m_old, **extra}
        print(f"  {fold:10s} {fam:4s} {TC.cfg_id(cfg)} {extra}", flush=True)
        for a in TC.OBJ_ALPHAS:
            print(f"     @{a:<6g} zs_rec  random {m_old[f'zs_rec@{a:g}']:.3f} -> temporal {m_new[f'zs_rec@{a:g}']:.3f}"
                  f" | test FPR {m_old[f'test_fpr@{a:g}']:.4f} -> {m_new[f'test_fpr@{a:g}']:.4f}"
                  f" | tau {m_old[f'tau@{a:g}']:.4g} -> {m_new[f'tau@{a:g}']:.4g}"
                  f" | known {m_old[f'known_rec@{a:g}']:.3f} -> {m_new[f'known_rec@{a:g}']:.3f}", flush=True)
        print(f"     benign val at min score: {m_old['benign_val_at_min']:.3f} -> {m_new['benign_val_at_min']:.3f}",
              flush=True)
        del est
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["Web", "SSH"], choices=TC.OUTER_FOLDS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fs", default=TC.FS)
    args = ap.parse_args()
    ben, info = temporal_benign(args.seed, args.fs)
    print("benign:", json.dumps(info), flush=True)
    out = ensure(ART / "pilot_temporal")
    for f in args.folds:
        res = run(f, args.seed, args.fs, ben)
        (out / f"{f}_seed{args.seed}.json").write_text(json.dumps({"benign": info, **res}, indent=1))


if __name__ == "__main__":
    main()
