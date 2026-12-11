"""
Nested leave-one-pattern-out tuning of RF, XGBoost and LightGBM (Protocol A', feature set S1, seed 0).
Settings, grids and the SHAP budget: tree_configs.py; reasoning and sources: TUNING.md.

For outer fold F (never seen here: its flows are not in F's train/val) and each inner pattern G of INNER[F]:
  train  = SUBSET_BENIGN_FRAC of benign_train + SUBSET_ATTACK_FRAC of every label of attack_train without F
           and G (fixed samples; same benign/attack ratio as the full fold)
  val    = benign_val + attack_val without F and G          -> early stopping of the boosting models
  target = every flow of G in attack_train + attack_val       -> inner zero-shot recall
  tau(a) = (1 - a) quantile ('higher') of the scores of benign_val, a in OBJ_ALPHAS
Objective of a configuration = mean over G of mean_a recall_G(a); tie-break pAUC[0, 1%]. The XGBoost gate is
cut to the exact-TreeSHAP budget (latency.budget_k) after early stopping and before scoring.

Outputs (resumable; a finished trial is skipped):
  <ART>/tuning/S1/seed_0/<F>/trials.jsonl   one line per (family, inner pattern, configuration)
  <ART>/tuning/S1/seed_0/<F>/best.json      selected configuration per family (+ the full ranking)

  python tune.py --folds Web                       # one outer fold (one process per fold keeps RAM low)
  python tune.py --select-only                     # recompute best.json from trials.jsonl
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import pandas as pd

import data
import encoders
import latency
import tree_configs as TC
from common import ART, C, FEATURE_SETS, ensure, environment, write_json


def pattern_labels(p: str) -> set[str]:
    members = getattr(C, "PATTERN_FOLDS", {}).get(p, [p])
    return {lab for g in members for lab in C.FOLD_GROUPS[g]}


def zs_metrics(vb: np.ndarray, att: np.ndarray, alphas=TC.OBJ_ALPHAS) -> dict:
    """Recall of attack scores att at the benign-val thresholds, and pAUC over FPR (0, 1%] (normalised)."""
    out = {}
    for a in alphas:
        out[f"rec@{a:g}"] = float((att >= np.quantile(vb, 1 - a, method="higher")).mean())
    grid = np.linspace(1e-4, 0.01, 100)
    taus = np.quantile(vb, 1 - grid, method="higher")
    s = np.sort(att)
    out["pauc_1pct"] = float(np.mean(1.0 - np.searchsorted(s, taus, side="left") / len(s)))
    out["obj"] = float(np.mean([out[f"rec@{a:g}"] for a in alphas]))
    return out


def tuning_dir(fold: str) -> "Path":  # noqa: F821
    return ART / "tuning" / TC.FS / f"seed_{TC.TUNE_SEED}" / fold


def _done(path) -> set[tuple]:
    if not path.exists():
        return set()
    return {(r["family"], r["inner"], r["cfg_id"]) for r in map(json.loads, path.read_text().splitlines()) if r}


def inner_data(seed: int, fold: str, inner: str, fs: str, scaler) -> dict:
    cols = FEATURE_SETS[fs]
    held_f, held_g = pattern_labels(fold), pattern_labels(inner)
    btr = data._seed_file(seed, "benign_train.parquet", fs)
    btr = btr.sample(frac=TC.SUBSET_BENIGN_FRAC, random_state=TC.SUBSET_SEED)
    bva = data._seed_file(seed, "benign_val.parquet", fs)
    atr = data._seed_file(seed, "protocol_a/attack_train.parquet", fs)
    ava = data._seed_file(seed, "protocol_a/attack_val.parquet", fs)
    atr, ava = atr[~atr["label"].isin(held_f)], ava[~ava["label"].isin(held_f)]
    tr_att = atr[~atr["label"].isin(held_g)]
    # --- first version: d.sample(n=min(len(d), TC.SUBSET_ATTACK_CAP), ...) (cap never binds, see tree_configs)
    tr_att = tr_att.groupby("label", group_keys=False).apply(
        lambda d: d.sample(frac=TC.SUBSET_ATTACK_FRAC, random_state=TC.SUBSET_SEED))
    tr = pd.concat([btr, tr_att], ignore_index=True)
    va = pd.concat([bva, ava[~ava["label"].isin(held_g)]], ignore_index=True)
    tg = pd.concat([atr[atr["label"].isin(held_g)], ava[ava["label"].isin(held_g)]], ignore_index=True)
    if len(tg) == 0:
        raise RuntimeError(f"inner pattern {inner} has no flows in the train/val of outer fold {fold}")
    f = lambda d: scaler(d[cols].to_numpy(np.float32))  # noqa: E731
    y = lambda d: (d["label"].to_numpy() != C.BENIGN_LABEL).astype(np.int8)  # noqa: E731
    return {"Xtr": f(tr), "ytr": y(tr), "Xva": f(va), "yva": y(va), "Xvb": f(bva), "Xg": f(tg),
            "rows": {"train": len(tr), "train_attack": int(y(tr).sum()), "val": len(va), "target": len(tg)}}


def fit_score(family: str, cfg: dict, d: dict, seed: int) -> dict:
    est = TC.make_model(family, cfg, seed, d["ytr"], d["Xtr"].shape[1])
    t0 = time.perf_counter()
    info = {}
    if family == "xgb":
        est.fit(d["Xtr"], d["ytr"], eval_set=[(d["Xva"], d["yva"])], verbose=False)
        k_es = int(est.best_iteration) + 1
        bud = latency.budget_k(est.get_booster(), k_es)
        k = bud["k"]
        pred = lambda X: est.predict_proba(X, iteration_range=(0, k))[:, 1]  # noqa: E731
        info = {"k_early_stop": k_es, "k_used": k, "pred_shap_ms": bud["pred_ms"], "U": bud["U"],
                "leaves_mean": bud["leaves_mean"], "cost": bud["U"]}
    elif family == "lgbm":
        import lightgbm as lgb
        est.fit(d["Xtr"], d["ytr"], eval_set=[(d["Xva"], d["yva"])], eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(TC.EARLY_STOP, verbose=False)])
        k = int(est.best_iteration_ or TC.MAX_ROUNDS)
        pred = lambda X: est.predict_proba(X)[:, 1]  # noqa: E731
        info = {"k_early_stop": k, "k_used": k, "cost": k * cfg["num_leaves"]}
    else:
        est.fit(d["Xtr"], d["ytr"])
        pred = lambda X: est.predict_proba(X)[:, 1]  # noqa: E731
        leaves = int(sum(t.tree_.n_leaves for t in est.estimators_))
        info = {"leaves_mean": round(leaves / len(est.estimators_), 1), "cost": leaves}
    t_fit = time.perf_counter() - t0
    vb, g = pred(d["Xvb"]), pred(d["Xg"])
    m = zs_metrics(vb, g)
    return {**m, **info, "fit_s": round(t_fit, 1), "score_s": round(time.perf_counter() - t0 - t_fit, 1)}


def select(fold: str) -> dict:
    """best.json of one outer fold from its trials (mean over the inner patterns; tie-break pAUC, then cost)."""
    d = tuning_dir(fold)
    rows = [json.loads(r) for r in (d / "trials.jsonl").read_text().splitlines() if r]
    df = pd.DataFrame(rows)
    out = {"fold": fold, "inner": TC.INNER[fold], "rule": "mean inner obj; |delta|<TIE -> pAUC, then cost"}
    for fam, g in df.groupby("family"):
        n_inner = g["inner"].nunique()
        agg = g.groupby("cfg_id").agg(obj=("obj", "mean"), pauc=("pauc_1pct", "mean"), cost=("cost", "mean"),
                                      n=("inner", "nunique")).reset_index()
        agg = agg[agg["n"] == len(TC.INNER[fold])]
        if agg.empty:
            continue
        top = agg["obj"].max()
        cand = agg[agg["obj"] >= top - TC.TIE].sort_values(["pauc", "cost"], ascending=[False, True])
        best_id = cand.iloc[0]["cfg_id"]
        cfg = next(c for c in TC.GRIDS[fam] if TC.cfg_id(c) == best_id)
        ranking = agg.sort_values("obj", ascending=False).round(4).to_dict("records")
        out[fam] = {"cfg": cfg, "cfg_id": best_id, "is_default": cfg == TC.GRIDS[fam][0],
                    "obj": round(float(cand.iloc[0]["obj"]), 4), "pauc": round(float(cand.iloc[0]["pauc"]), 4),
                    "n_inner": int(n_inner), "ranking": ranking}
    write_json(d / "best.json", out)
    return out


def consensus(folds: list[str]) -> bool:
    """Do the outer folds pick the same configuration for every family? Writes <tuning root>/consensus.json,
    used by refit_tuned.py for the folds that were not tuned (user rule 2026-11-22: if the first 3 tuned folds
    agree, the common choice is used for all folds). Returns True only if every family agrees."""
    bests = {f: json.loads((tuning_dir(f) / "best.json").read_text()) for f in folds}
    out = {"folds": folds, "agree": {}, "cfg": {}}
    ok = True
    for fam in TC.GRIDS:
        ids = [bests[f].get(fam, {}).get("cfg_id") for f in folds]
        agree = ids[0] is not None and len(set(ids)) == 1
        out["agree"][fam] = {"agree": agree, "choices": dict(zip(folds, ids))}
        if agree:
            out["cfg"][fam] = bests[folds[0]][fam]["cfg"]
        ok = ok and agree
    out["all_agree"] = ok
    write_json(tuning_dir(folds[0]).parent / "consensus.json", out)
    for fam, a in out["agree"].items():
        print(f"  {fam:4s} {'AGREE' if a['agree'] else 'differ'}: {a['choices']}", flush=True)
    print("CONSENSUS", "ALL_AGREE" if ok else "NOT_ALL", flush=True)
    return ok


def run_fold(fold: str, families: list[str]):
    seed, fs = TC.TUNE_SEED, TC.FS
    d_out = ensure(tuning_dir(fold))
    log = d_out / "trials.jsonl"
    done = _done(log)
    scaler = encoders.get_scaler(seed, fs)
    for inner in TC.INNER[fold]:
        todo = [(f, c) for f in families for c in TC.GRIDS[f] if (f, inner, TC.cfg_id(c)) not in done]
        if not todo:
            continue
        t0 = time.perf_counter()
        d = inner_data(seed, fold, inner, fs, scaler)
        print(f"[{fold} | inner {inner}] rows {d['rows']}  ({time.perf_counter() - t0:.0f} s)", flush=True)
        for fam, cfg in todo:
            r = fit_score(fam, cfg, d, seed)
            rec = {"family": fam, "inner": inner, "cfg_id": TC.cfg_id(cfg), "cfg": cfg, "fold": fold,
                   "seed": seed, "fs": fs, "rows": d["rows"], **r}
            with log.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"  {fam:4s} {TC.cfg_id(cfg):58s} obj {r['obj']:.3f}  rec@.5% {r['rec@0.005']:.3f}  "
                  f"pauc {r['pauc_1pct']:.3f}  fit {r['fit_s']:6.1f}s"
                  + (f"  k {r['k_used']}/{r['k_early_stop']} shap {r['pred_shap_ms']}ms" if fam == "xgb" else ""),
                  flush=True)
            gc.collect()
        del d
        gc.collect()
    write_json(d_out / "env.json", environment())
    best = select(fold)
    print(f"[{fold}] best: " + "; ".join(f"{f}: {best[f]['cfg_id']} (obj {best[f]['obj']})"
                                          for f in families if f in best), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=TC.OUTER_FOLDS, choices=TC.OUTER_FOLDS)
    ap.add_argument("--families", nargs="+", default=["xgb", "lgbm", "rf"], choices=list(TC.GRIDS))
    ap.add_argument("--select-only", action="store_true")
    ap.add_argument("--consensus", nargs="+", default=None, metavar="FOLD",
                    help="check that these tuned folds agree; exit code 0 if every family agrees, else 3")
    args = ap.parse_args()
    if args.consensus:
        raise SystemExit(0 if consensus(args.consensus) else 3)
    for fold in args.folds:
        if args.select_only:
            if (tuning_dir(fold) / "trials.jsonl").exists():
                select(fold)
            continue
        run_fold(fold, args.families)
        data.clear_cache()
        gc.collect()


if __name__ == "__main__":
    main()
