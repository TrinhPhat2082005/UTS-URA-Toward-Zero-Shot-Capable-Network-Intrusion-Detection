"""Choose the 70 alerts of the report experiment and fix its reference set and novelty threshold.

  1. Reference set R   every known attack flow of the fold (train and validation): SHAP vector, label, raw values.
  2. tau_zd            95% quantile of s(r) over R, where s(r) is the mean L2 distance to the 10 nearest other flows of R.
  3. 35 known alerts   flows of the known labels outside the train and validation attacks (those beyond the cap of
                       20,000 per label), not identical to a flow of R, alerted by Layer 1.
     35 withheld       alerts of the withheld campaign, from the SHAP vectors of the RQ2 reference set.
                       Both groups are spread evenly over their labels, rng = default_rng(2026).
  4. Benign bounds     0.1% and 99.9% quantiles of every feature over the benign training flows.

  python 01_prepare_alerts.py      -> results/rq3_reports/prepared/{samples.parquet, R_vlm_S0.npz, meta.json,
                                      benign_bounds_S0.json, sample_plan.json}

Reads the released data, checkpoints and reference set; about 10 minutes on a laptop CPU.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import settings as S

SAMPLE_SEED, N_KNOWN, N_WITHHELD = 2026, 35, 35
N_CAND = 3000                                          # candidates per known label scored by Layer 1
TAU_ZD_Q = 0.95


def spread(labels, n, rng):
    """n alerts divided evenly over the labels; the remainder goes to the first labels of a shuffled order."""
    order = list(labels)
    rng.shuffle(order)
    base, extra = divmod(n, len(order))
    return {lab: base + (i < extra) for i, lab in enumerate(order)}


def build_reference(data, z):
    """Attack rows of fold train and fold validation, in the row order of the RQ2 reference set."""
    parts = data.fold_a(S.SEED, S.CAMPAIGN, "S0", include_test=False)
    tr, va = parts["train"], parts["val"]
    ia, iv = z["R_row_in_fold_train"], z["known_row_in_fold_val"]
    if not (np.array_equal(np.flatnonzero(tr.y == 1), ia) and (tr.label[ia].astype(str) == z["R_label"]).all()):
        raise ValueError("the training attack rows differ from the RQ2 reference set")
    if not (np.array_equal(np.flatnonzero(va.y == 1), np.sort(iv)) and (va.label[iv].astype(str) == z["known_label"]).all()):
        raise ValueError("the known alerts of RQ2 are not all validation attacks of this fold")
    return {"R_shap": np.concatenate([z["R_shap"], z["known_shap"]]),
            "R_label": np.concatenate([z["R_label"], z["known_label"]]).astype(str),
            "R_x": np.concatenate([tr.X[ia], va.X[iv]]).astype(np.float32),
            "R_src": np.array(["train"] * len(ia) + ["val"] * len(iv)),
            "R_row_in_fold": np.concatenate([ia, iv]).astype(np.int64),
            "columns": z["columns"]}


def leave_one_out_novelty(phi, k, chunk=256):
    """s(r) of every flow of R against the other flows of R."""
    phi = np.asarray(phi, dtype=np.float64)
    sq, out = (phi ** 2).sum(1), np.empty(len(phi))
    for i in range(0, len(phi), chunk):
        q = phi[i:i + chunk]
        d2 = sq[i:i + chunk, None] + sq[None, :] - 2.0 * q @ phi.T
        np.maximum(d2, 0.0, out=d2)
        d2[np.arange(len(q)), np.arange(i, i + len(q))] = np.inf
        out[i:i + len(q)] = np.sqrt(np.partition(d2, k - 1, axis=1)[:, :k]).mean(1)
    return out


def row_keys(X):
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
    return X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel().tolist()


def known_candidates(data, R, cols, rng):
    """Up to N_CAND flows per known label that are in neither the training nor the validation attacks."""
    pool = data.path_of("attack_all")
    used = np.concatenate([pq.read_table(data.path_of(f"attack_{s}"), columns=["pool_row"]).column(0).to_numpy()
                           for s in ("train", "val")])
    lab = pq.read_table(pool, columns=["label"]).column(0).to_numpy(zero_copy_only=False).astype(str)
    free = np.ones(len(lab), bool)
    free[used] = False
    in_R, out, stats = set(row_keys(R["R_x"])), {}, {}
    for name in sorted(set(R["R_label"].tolist())):
        rows = np.flatnonzero((lab == name) & free)
        if not len(rows):
            stats[name] = {"unused": 0}
            continue
        take = np.sort(rng.choice(rows, min(len(rows), N_CAND * 2), replace=False))
        t = pq.read_table(pool, columns=cols, filters=[("label", "=", name)])          # keeps the file order
        pos = np.searchsorted(np.flatnonzero(lab == name), take)
        X = np.column_stack([t.column(c).to_numpy(zero_copy_only=False)[pos] for c in cols]).astype(np.float32)
        dup = np.array([k in in_R for k in row_keys(X)])
        stats[name] = {"unused": int(len(rows)), "drawn": int(len(dup)), "dup_with_R": int(dup.sum())}
        out[name] = (take[~dup][:N_CAND], X[~dup][:N_CAND])
    return out, stats


def choose_known(data, R, eng, rng):
    cand, stats = known_candidates(data, R, eng.base_names, rng)
    alerted = {}
    for name, (take, X) in cand.items():
        p = eng.predict(eng.build_input(X))
        ok = p >= eng.threshold
        stats[name].update({"scored": int(len(p)), "alerted": int(ok.sum())})
        if ok.any():
            alerted[name] = (take[ok], X[ok], p[ok])
    need, rows = spread(sorted(alerted), N_KNOWN, rng), []
    for name in sorted(need):
        take, X, p = alerted[name]
        for j in np.sort(rng.choice(len(take), need[name], replace=False)):
            rows.append({"kind": "known", "Label_Text": name, "row_ref": f"attack_unused:{int(take[j])}",
                         "score": float(p[j]), "x": X[j]})
    return rows, stats


def choose_withheld(data, z, cols, rng):
    from common import score_file
    labels = z["zs_label"].astype(str)
    need, rows = spread(sorted(set(labels.tolist())), N_WITHHELD, rng), []
    sc = np.load(score_file("ae_xgb", "S0", S.SEED, S.CAMPAIGN), allow_pickle=True)
    n_benign = int((sc["test_y"] == 0).sum())
    att = pq.read_table(data.path_of("attack_all"), columns=cols + ["label"],
                        filters=[("fold_group", "in", data.members_of(S.CAMPAIGN))])
    for name in sorted(need):
        for j in np.sort(rng.choice(np.flatnonzero(labels == name), need[name], replace=False)):
            r = int(z["zs_row_in_attack_test"][j])
            if str(att.column("label")[r].as_py()) != name:
                raise ValueError("the order of the withheld flows differs from the RQ2 reference set")
            rows.append({"kind": "zeroshot", "Label_Text": name, "row_ref": f"attack_test:{r}",
                         "score": float(sc["test_score"][n_benign + r]),
                         "x": np.array([att.column(c)[r].as_py() for c in cols], dtype=np.float32)})
    return rows


def main():
    import hashlib
    from evidence.build import ANOM_Q
    from retrieval.store import K_NOVELTY, ReferenceStore
    out = S.Z.out_dir("rq3_reports") / "prepared"
    out.mkdir(exist_ok=True)
    eng = S.Layer1Engine(S.SET, S.SEED, S.CAMPAIGN)
    import data
    z = np.load(S.cell_dir() / "ae_xgb_S0.npz", allow_pickle=False)
    eng.threshold = float(z["tau"])
    rng = np.random.default_rng(SAMPLE_SEED)

    R = build_reference(data, z)
    tau_zd = float(np.quantile(leave_one_out_novelty(R["R_shap"], K_NOVELTY), TAU_ZD_Q))
    print(f"|R| = {len(R['R_label'])}, tau_zd = {tau_zd:.6f}", flush=True)
    known, stats = choose_known(data, R, eng, rng)
    rows = known + choose_withheld(data, z, eng.base_names, rng)

    X = np.stack([r.pop("x") for r in rows])
    A = eng.build_input(X)
    p = eng.predict(A)
    if np.abs(p - [r["score"] for r in rows]).max() > 1e-5 or (p < eng.threshold).any():
        raise ValueError("Layer 1 does not reproduce the stored scores of the chosen alerts")
    store = ReferenceStore(R["R_shap"], R["R_label"], tau_zd=tau_zd)
    for r, look in zip(rows, store.lookup_batch(eng.shap_values(A))):
        r.update({"lookup_label": look.label, "novelty": look.novelty, "flagged": look.flagged})
    df = pd.DataFrame(rows)
    df.insert(0, "sample_id", [f"{'zs' if k == 'zeroshot' else 'kn'}_{i:02d}"
                               for k, i in zip(df["kind"], df.groupby("kind").cumcount() + 1)])
    df.insert(1, "fold", S.CAMPAIGN)
    print(df.groupby(["kind", "Label_Text"]).agg(n=("flagged", "size"), flagged=("flagged", "sum")).to_string())

    pd.concat([df, pd.DataFrame(X, columns=eng.base_names)], axis=1).to_parquet(out / "samples.parquet", index=False)
    np.savez_compressed(out / "R_vlm_S0.npz", **R)
    (out / "meta.json").write_text(json.dumps({
        "set": S.SET, "seed": S.SEED, "fold": S.CAMPAIGN, "tau": eng.threshold, "tau_zd": tau_zd, "R_vlm": "R_vlm_S0.npz",
        "n_R_vlm": len(R["R_label"]), "model_sha256": hashlib.sha256(eng.model_file.read_bytes()).hexdigest()}, indent=1),
        encoding="utf-8")
    benign = data.benign(S.SEED, "train", "S0").X
    q = np.quantile(benign, ANOM_Q, axis=0)
    (out / "benign_bounds_S0.json").write_text(json.dumps({
        "set": S.SET, "split": "benign train", "n": len(benign), "q": ANOM_Q,
        "bounds": {c: [float(q[0, i]), float(q[1, i])] for i, c in enumerate(eng.base_names)}}, indent=1), encoding="utf-8")
    (out / "sample_plan.json").write_text(json.dumps({
        "sample_seed": SAMPLE_SEED, "candidates": stats,
        "by_kind_label": {k: g.groupby("Label_Text").size().to_dict() for k, g in df.groupby("kind")}}, indent=1),
        encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
