"""
Chuan bi lan chay VLM tren mo hinh walk-forward: chi doc, khong train. Thi nghiem chon MOT bo:
tap B1, seed 0, S0, fold P1_http_flood (wf_setup.RUN_FOLDS).

  1. R (tri thuc da biet) = MOI luong tan cong train + val cua fold (10 nhan). SHAP lay tu pool (train: R_shap,
                        val: known_shap), gia tri tho tu fold train/val -> <pool>/R_vlm_S0.npz.
  2. tau_alpha          = nguong da luu trong fold (meta.json "tau"), khong tinh lai.
  3. tau_zd             = Q_0.95 cua s(r) tren R, s(r) = trung binh L2 toi 10 lang gieng gan nhat trong R, KHONG tinh
                        chinh r (leave-one-out) -> meta.json.
  4. 35 alert da biet   luong cua cac nhan trong R KHONG nam trong train/val cua seed (phan vuot muc cat 20.000 moi nhan,
                        pools/attack_all.parquet), bo luong trung vector 83 cot voi R; Layer 1 cham, chi giu p >= tau;
                        chia deu cho cac nhan con luong nhu vay (phan du cho nhan rng chon).
     35 alert chua biet test zero-shot cua fold (pool zs: luong cua nhom bi giu lai da bao dong), chia deu cho cac nhan.
                        rng = default_rng(SAMPLE_SEED).
  5. Benign bounds      q0.1% / q99.9% moi cot tren benign train -> benign_bounds_S0.json (chi tinh neu chua co).

    UTS_WS=<workspace> UTS_DATA=<workspace>/LAYER2 python experiments/rq4_vlm/wf_prepare.py [--plan-only]

Ket qua: <UTS_RESULTS>/rq4_vlm_wf/samples.parquet (sample_id, fold, kind, Label_Text, row_ref, score, 83 cot)
         + sample_plan.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wf_setup as W                                   # noqa: E402
from experiments import paths                          # noqa: E402

SAMPLE_SEED = 2026
N_KNOWN, N_ZS = 35, 35
N_CAND = 3000                                          # ung vien moi nhan da biet dua qua Layer 1
K_NOV = 10
ANOM_Q = (0.001, 0.999)
OUT = paths.OUT / W.RUN_DIR


def spread(labels, n, rng):
    """n mau chia deu cho cac nhan; phan du (n mod so nhan) cho cac nhan dau theo thu tu rng xao."""
    order = list(labels)
    rng.shuffle(order)
    base, extra = divmod(n, len(order))
    return {l: base + (1 if i < extra else 0) for i, l in enumerate(order)}


def build_R(fold):
    """R = tan cong train + val cua fold: SHAP, nhan, gia tri tho, nguon (train/val) va chi so dong trong fold."""
    W.use_layer1_improved()
    import data
    z = np.load(W.pool_dir(fold) / f"{W.MODEL}_{W.FS}.npz", allow_pickle=False)
    parts = data.fold_a(W.SEED, fold, W.FS, include_test=False)
    tr, va = parts["train"], parts["val"]
    ia, iv = z["R_row_in_fold_train"], z["known_row_in_fold_val"]
    if not (np.array_equal(np.flatnonzero(tr.y == 1), ia) and (tr.label[ia].astype(str) == z["R_label"]).all()):
        raise ValueError(f"{fold}: dong tan cong train khac pool")
    if not (np.array_equal(np.flatnonzero(va.y == 1), np.sort(iv))
            and (va.label[iv].astype(str) == z["known_label"]).all()):
        raise ValueError(f"{fold}: alert da biet cua pool khong phai toan bo tan cong val")
    return {"R_shap": np.concatenate([z["R_shap"], z["known_shap"]]),
            "R_label": np.concatenate([z["R_label"], z["known_label"]]).astype(str),
            "R_x": np.concatenate([tr.X[ia], va.X[iv]]).astype(np.float32),
            "R_src": np.array(["train"] * len(ia) + ["val"] * len(iv)),
            "R_row_in_fold": np.concatenate([ia, iv]).astype(np.int64),
            "columns": z["columns"]}


def loo_novelty(phi, k=K_NOV, chunk=256):
    """s(r) = trung binh L2 toi k lang gieng gan nhat trong R, bo chinh r."""
    phi = np.asarray(phi, dtype=np.float64)
    sq = (phi ** 2).sum(1)
    out = np.empty(len(phi))
    for i0 in range(0, len(phi), chunk):
        q = phi[i0:i0 + chunk]
        d2 = sq[i0:i0 + chunk, None] + sq[None, :] - 2.0 * q @ phi.T
        np.maximum(d2, 0.0, out=d2)
        d2[np.arange(len(q)), np.arange(i0, i0 + len(q))] = np.inf
        nn = np.partition(d2, k - 1, axis=1)[:, :k]
        out[i0:i0 + len(q)] = np.sqrt(nn).mean(1)
    return out


def _rows_key(X):
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
    return X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()


def known_candidates(R, rng):
    """Luong chua dung cua cac nhan trong R (ngoai train/val cua seed), khong trung vector voi R."""
    import pyarrow.parquet as pq
    W.use_layer1_improved()
    import data
    from common import FEATURE_SETS
    cols = list(FEATURE_SETS[W.FS])
    pa = data.SPLITS / f"seed_{W.SEED}" / "protocol_a"
    pool_f = data.SPLITS / "pools" / "attack_all.parquet"
    used = np.concatenate([pq.read_table(pa / f"attack_{s}.parquet", columns=["pool_row"]).column(0).to_numpy()
                           for s in ("train", "val")])
    lab = pq.read_table(pool_f, columns=["label"]).column(0).to_numpy(zero_copy_only=False).astype(str)
    free = np.ones(len(lab), bool)
    free[used] = False
    rkeys = set(_rows_key(R["R_x"]).tolist())
    out, stats = {}, {}
    for l in sorted(set(R["R_label"].tolist())):
        rows = np.flatnonzero((lab == l) & free)
        if not len(rows):
            stats[l] = {"unused": 0}
            continue
        take = np.sort(rng.choice(rows, min(len(rows), N_CAND * 2), replace=False))
        t = pq.read_table(pool_f, columns=cols, filters=[("label", "=", l)])   # giu thu tu file
        pos = np.searchsorted(np.flatnonzero(lab == l), take)
        X = np.column_stack([t.column(c).to_numpy(zero_copy_only=False)[pos] for c in cols]).astype(np.float32)
        dup = np.array([k in rkeys for k in _rows_key(X).tolist()])
        X, take = X[~dup], take[~dup]
        stats[l] = {"unused": int(len(rows)), "drawn": int(len(dup)), "dup_with_R": int(dup.sum())}
        out[l] = (take[:N_CAND], X[:N_CAND])
        del t
    return out, stats, cols


def plan_and_rows(fold, R, eng, rng):
    import pyarrow.parquet as pq
    import data
    from common import C, score_file
    z = np.load(W.pool_dir(fold) / f"{W.MODEL}_{W.FS}.npz", allow_pickle=False)
    rows = []
    # da biet: Layer 1 cham ung vien, chi giu alert
    cand, stats, cols = known_candidates(R, rng)
    alerted = {}
    for l, (take, X) in cand.items():
        p = eng.model.predict_proba(eng.build_input(X))[:, 1]
        ok = p >= eng.threshold
        stats[l].update({"scored": int(len(p)), "alerted": int(ok.sum())})
        if ok.any():
            alerted[l] = (take[ok], X[ok], p[ok])
    need = spread(sorted(alerted), N_KNOWN, rng)
    for l in sorted(need):
        take, X, p = alerted[l]
        if len(take) < need[l]:
            raise ValueError(f"{l}: chi {len(take)} alert, can {need[l]}")
        for j in np.sort(rng.choice(len(take), need[l], replace=False)):
            rows.append({"fold": fold, "kind": "known", "label": l, "row_ref": f"attack_unused:{int(take[j])}",
                         "score": float(p[j]), "x": X[j]})
    # chua biet: pool zs (test cua fold)
    zl = z["zs_label"].astype(str)
    need_z = spread(sorted(set(zl.tolist())), N_ZS, rng)
    sc = np.load(score_file(W.SCORE_MODEL, W.FS, W.SEED, fold), allow_pickle=True)
    nb = int((sc["test_y"] == 0).sum())
    members = C.PATTERN_FOLDS.get(fold, [fold])
    att = pq.read_table(data.SPLITS / "pools" / "attack_all.parquet", columns=cols + ["label", "fold_group"],
                        filters=[("fold_group", "in", members)])
    lab_all = att.column("label").to_numpy(zero_copy_only=False).astype(str)
    zs_rows = []
    for l in sorted(need_z):
        for j in np.sort(rng.choice(np.flatnonzero(zl == l), need_z[l], replace=False)):
            r = int(z["zs_row_in_attack_test"][j])
            assert lab_all[r] == l
            x = np.array([att.column(c)[r].as_py() for c in cols], dtype=np.float32)
            zs_rows.append({"fold": fold, "kind": "zeroshot", "label": l, "row_ref": f"attack_test:{r}",
                            "score": float(sc["test_score"][nb + r]), "x": x, "shap_pool": z["zs_shap"][j]})
    del att
    # kiem: model tai tao diem + SHAP cua pool (zero-shot), moi mau la alert
    X = np.stack([r["x"] for r in rows + zs_rows])
    A = eng.build_input(X)
    p = eng.model.predict_proba(A)[:, 1]
    phi = eng.shap_values(A)
    dp = float(np.abs(p - np.array([r["score"] for r in rows + zs_rows])).max())
    dphi = float(np.abs(phi[len(rows):] - np.stack([r["shap_pool"] for r in zs_rows])).max())
    if dp > 1e-5 or dphi > 1e-4 or (p < eng.threshold).any():
        raise ValueError(f"{fold}: p lech {dp:.2e}, SHAP lech {dphi:.2e}, duoi tau {(p < eng.threshold).sum()}")
    print(f"  {fold}: {len(rows)} da biet + {len(zs_rows)} chua biet, max|dp| {dp:.1e}, max|dphi| {dphi:.1e}",
          flush=True)
    return rows + zs_rows, phi, stats


def benign_bounds():
    W.use_layer1_improved()
    import data
    from common import FEATURE_SETS
    cols = list(FEATURE_SETS[W.FS])
    X = data.benign(W.SEED, "train", W.FS).X
    q = np.quantile(X, ANOM_Q, axis=0)
    obj = {"set": W.SET, "seed": W.SEED, "feature_set": W.FS, "split": "benign train", "n": int(len(X)),
           "q": list(ANOM_Q), "bounds": {c: [float(q[0, i]), float(q[1, i])] for i, c in enumerate(cols)},
           "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    W.bounds_file().write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print(f"  benign bounds: {len(cols)} cot, n = {len(X)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-only", action="store_true", help="tinh R, tau_zd va chon mau nhung khong ghi file")
    a = ap.parse_args()
    from retrieval.store import ReferenceStore
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, info = [], {}
    for fold in W.RUN_FOLDS:
        rng = np.random.default_rng(SAMPLE_SEED)
        R = build_R(fold)
        s = loo_novelty(R["R_shap"])
        tau_zd = float(np.quantile(s, W.TAU_ZD_Q))
        print(f"{fold}: |R| = {len(R['R_label'])} ({dict(pd.Series(R['R_src']).value_counts())}), "
              f"tau_zd (LOO tren R) = {tau_zd:.4f}", flush=True)
        eng = W.WFEngine(fold)
        rows, phi, stats = plan_and_rows(fold, R, eng, rng)
        store = ReferenceStore(R["R_shap"], R["R_label"], tau_zd=tau_zd)
        for r, lk in zip(rows, store.lookup_batch(phi)):
            r.update({"lookup_label": lk.label, "novelty": float(lk.novelty), "flagged": bool(lk.novelty > tau_zd)})
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("x", "shap_pool")} for r in rows])
        print(pd.DataFrame(stats).T.to_string())
        df["lookup_ok"] = df.lookup_label == df.label
        print(df.groupby(["kind", "label"]).agg(n=("flagged", "size"), flagged=("flagged", "sum"),
                                                 lookup_ok=("lookup_ok", "sum")).to_string())
        info[fold] = {"tau": eng.threshold, "tau_zd": tau_zd, "n_R": int(len(R["R_label"])), "candidates": stats}
        if a.plan_only:
            continue
        d = W.pool_dir(fold)
        np.savez_compressed(d / f"R_vlm_{W.FS}.npz", **R)
        meta_f = d / "meta.json"
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        meta.update({"tau_zd": tau_zd, "R_vlm": f"R_vlm_{W.FS}.npz", "n_R_vlm": int(len(R["R_label"])),
                     "R_vlm_rule": "every attack flow of the fold train and val (known knowledge)",
                     "tau_zd_rule": f"Q_{W.TAU_ZD_Q} of s(r) over R_vlm, s(r) = mean L2 to the {K_NOV} nearest "
                                    f"neighbours in R_vlm excluding r itself (SHAP space)"})
        meta.pop("n_known_calibration", None)
        meta_f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        cols = list(R["columns"])
        all_rows += [{k: v for k, v in r.items() if k not in ("x", "shap_pool")} | dict(zip(cols, r["x"].tolist()))
                     for r in rows]
    if a.plan_only:
        return
    if not W.bounds_file().exists():
        benign_bounds()
    df = pd.DataFrame(all_rows)
    df.insert(0, "sample_id", [f"{'zs' if k == 'zeroshot' else 'kn'}_{i:02d}"
                               for k, i in zip(df["kind"], df.groupby("kind").cumcount() + 1)])
    df = df.rename(columns={"label": "Label_Text"})
    df.to_parquet(OUT / "samples.parquet", index=False)
    (OUT / "sample_plan.json").write_text(json.dumps({
        "set": W.SET, "seed": W.SEED, "feature_set": W.FS, "model": W.MODEL, "folds": W.RUN_FOLDS,
        "sample_seed": SAMPLE_SEED, "n": len(df),
        "by_kind_label": {k: g.groupby("Label_Text").size().to_dict() for k, g in df.groupby("kind")},
        "folds_info": info, "rule": __doc__.split("Ket qua:")[0].strip()}, indent=1, default=str), encoding="utf-8")
    print("->", OUT / "samples.parquet", len(df))


if __name__ == "__main__":
    main()
