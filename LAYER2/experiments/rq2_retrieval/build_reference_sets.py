"""Reference set, query SHAP vectors and novelty scores of one cell (benign set x seed x withheld campaign).

  python build_reference_sets.py B1 0 SSH      -> results/reference_sets/B1/seed_0/SSH/
  bash run_all.sh                              all 63 cells (about 10 minutes each on a laptop CPU)

  ae_xgb_S0.npz           R_shap       TreeSHAP vectors of every attack flow of the fold's training split
                          known_shap   vectors of the validation attacks alerted at tau (alpha = 0.5%)
                          zs_shap      vectors of the alerted withheld flows, at most 5,000 per label
                          plus their labels, row numbers, tau and the names of the 100 dimensions
  novelty_scores_S0.npz   s(q) = mean L2 distance to the 10 nearest flows of R for every query, in SHAP space (shap_*) and
                          on the standardized 83 features of the same flows (raw_*)
  meta.json               checkpoint hash, tau and counts

The checkpoint must reproduce the stored detector scores (difference below 1e-5); nothing is trained.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import K_NOVELTY                    # noqa: E402
from layer1_engine import Layer1Engine, Z       # noqa: E402

ALPHA, MAX_WITHHELD = 0.005, 5000


def novelty(R, Q):
    import faiss
    index = faiss.IndexFlatL2(R.shape[1])
    index.add(np.ascontiguousarray(R, dtype=np.float32))
    d2, _ = index.search(np.ascontiguousarray(Q, dtype=np.float32), K_NOVELTY)
    return np.sqrt(np.maximum(d2, 0)).mean(1).astype(np.float32)


def withheld_flows(data, score, campaign, tau, columns):
    """Alerted flows of the withheld campaign: (features, labels, row numbers among the campaign's flows, scores)."""
    n_benign = int((score["test_y"] == 0).sum())
    labels, scores = score["test_label"][n_benign:].astype(str), score["test_score"][n_benign:]
    rng, pick = np.random.default_rng(0), []
    for name in sorted(set(labels)):
        rows = np.flatnonzero((labels == name) & (scores >= tau))
        pick.append(np.sort(rng.choice(rows, min(MAX_WITHHELD, len(rows)), replace=False)))
    pick = np.sort(np.concatenate(pick))
    t = pq.read_table(data.path_of("attack_all"), columns=columns + ["label"],
                      filters=[("fold_group", "in", data.members_of(campaign))])
    if not (t.column("label").to_numpy(zero_copy_only=False).astype(str) == labels).all():
        raise ValueError("attack_all.parquet and the score file list the withheld flows in a different order")
    X = np.column_stack([t.column(c).to_numpy()[pick] for c in columns]).astype(np.float32)
    return X, labels[pick], pick, scores[pick]


def shap_in_batches(eng, A, batch=20_000):
    return np.concatenate([eng.shap_values(A[i:i + batch]) for i in range(0, len(A), batch)]).astype(np.float32)


def main(bset, seed, campaign):
    eng = Layer1Engine(bset, seed, campaign)
    import data
    from common import score_file
    score = np.load(score_file("ae_xgb", "S0", seed, campaign), allow_pickle=True)
    tau = float(np.quantile(score["val_score"][score["val_y"] == 0], 1 - ALPHA, method="higher"))
    parts = data.fold_a(seed, campaign, "S0", include_test=False)
    train, val = parts["train"], parts["val"]

    rows_R = np.flatnonzero(train.y == 1)
    rows_k = np.flatnonzero((val.y == 1) & (score["val_score"] >= tau))
    X_z, label_z, rows_z, score_z = withheld_flows(data, score, campaign, tau, eng.base_names)
    inputs = {"R": eng.build_input(train.X[rows_R]), "known": eng.build_input(val.X[rows_k]), "zs": eng.build_input(X_z)}
    for q, stored in (("known", score["val_score"][rows_k]), ("zs", score_z)):
        if np.abs(eng.predict(inputs[q]) - stored).max() > 1e-5:
            raise ValueError("the checkpoint does not reproduce the stored scores")
    phi = {k: shap_in_batches(eng, A) for k, A in inputs.items()}
    labels = {"R": train.label[rows_R].astype(str), "known": val.label[rows_k].astype(str), "zs": label_z}

    out = Z.OUT / "reference_sets" / bset / f"seed_{seed}" / campaign
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "ae_xgb_S0.npz", **{f"{k}_shap": v for k, v in phi.items()},
                        **{f"{k}_label": v for k, v in labels.items()}, R_row_in_fold_train=rows_R,
                        known_row_in_fold_val=rows_k, zs_row_in_attack_test=rows_z, tau=np.float64(tau),
                        columns=np.array(eng.base_names + [f"ae_z{i}" for i in range(16)] + ["ae_err"]))
    raw = {k: A[:, :eng.n_base] for k, A in inputs.items()}
    s = {f"{space}_{q}": novelty(V["R"], V[q]) for space, V in (("shap", phi), ("raw", raw)) for q in ("known", "zs")}
    (out / "meta.json").write_text(json.dumps({
        "set": bset, "seed": seed, "fold": campaign, "model": "ae_xgb", "alpha": ALPHA, "tau": tau,
        "model_sha256": hashlib.sha256(eng.model_file.read_bytes()).hexdigest(),
        "n_R": len(rows_R), "n_known": len(rows_k), "n_zeroshot": len(rows_z)}, indent=1), encoding="utf-8")
    np.savez_compressed(out / "novelty_scores_S0.npz", known_label=labels["known"], zs_label=labels["zs"], **s)
    print(f"{bset} seed {seed} {campaign}: |R| {len(rows_R)}, known alerts {len(rows_k)}, withheld alerts {len(rows_z)}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
