"""Table 6: known-attack identification and novelty detection, standardized features against SHAP vectors.

  python table_retrieval.py            -> results/rq2/{table6.csv, novelty_by_cell.csv, known_by_cell.csv}

Known attacks   label of every known alert by the vote of its 5 nearest flows of R (tie: label of the nearest).
Novelty flag    s(q) above the (1 - beta) quantile of 80% of the known alerts of the cell; false flags are measured on the
                other 20%, recall on the alerts of the withheld campaign.
Values are means over the 63 cells; SD (ddof = 1) of the three per-seed means.
ZETA_REFERENCE_SETS=results/reference_sets uses reference sets rebuilt with run_all.sh instead of the released ones.
"""
from __future__ import annotations

import multiprocessing
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import K_NOVELTY, K_VOTE            # noqa: E402
from layer1_engine import Z, use_layer1         # noqa: E402

BETAS, SPACES = (0.001, 0.003, 0.005), ("raw", "shap")
CELLS = [(b, s, c) for b in Z.SETS for s in Z.SEEDS for c in Z.CAMPAIGNS]


def cell_file(bset, seed, campaign, name):
    return Z.REFERENCE_SETS / bset / f"seed_{seed}" / campaign / name


def novelty_rows(bset, seed, campaign):
    z = np.load(cell_file(bset, seed, campaign, "novelty_scores_S0.npz"))
    n = len(z["shap_known"])
    order = np.random.default_rng(1).permutation(n)
    calibration, test = order[:round(0.8 * n)], order[round(0.8 * n):]
    for space in SPACES:
        known, withheld = z[f"{space}_known"], z[f"{space}_zs"]
        for beta in BETAS:
            t = np.quantile(known[calibration], 1 - beta)
            yield {"set": bset, "seed": seed, "campaign": campaign, "space": space, "beta": beta,
                   "false_flag": float((known[test] > t).mean()), "withheld_recall": float((withheld > t).mean())}


def vote(R, y, Q):
    import faiss
    index = faiss.IndexFlatL2(R.shape[1])
    index.add(np.ascontiguousarray(R, dtype=np.float32))
    d, nn = index.search(np.ascontiguousarray(Q, dtype=np.float32), K_NOVELTY)
    out = []
    for di, ni in zip(d[:, :K_VOTE], nn[:, :K_VOTE]):
        labels = y[ni[np.lexsort((ni, di))]].tolist()           # nearest first, equal distances by row number
        votes = Counter(labels)
        out.append(next(lab for lab in labels if votes[lab] == max(votes.values())))
    return np.array(out)


def known_rows(bset):
    """All cells of one benign set; runs in its own process because the Layer 1 modules hold one set per process."""
    from sklearn.metrics import f1_score
    use_layer1(bset)
    import data
    import encoders
    rows = []
    for _, seed, campaign in [c for c in CELLS if c[0] == bset]:
        z = np.load(cell_file(bset, seed, campaign, "ae_xgb_S0.npz"))
        parts, scaler = data.fold_a(seed, campaign, "S0", include_test=False), encoders.get_scaler(seed, "S0")
        rows_R, rows_k = z["R_row_in_fold_train"], z["known_row_in_fold_val"]
        y, true = z["R_label"].astype(str), z["known_label"].astype(str)
        if not ((parts["train"].label[rows_R] == y).all() and (parts["val"].label[rows_k] == true).all()):
            raise ValueError(f"{bset}/{seed}/{campaign}: row numbers do not match the data")
        for space, R, Q in (("raw", scaler(parts["train"].X[rows_R]), scaler(parts["val"].X[rows_k])),
                            ("shap", z["R_shap"], z["known_shap"])):
            pred = vote(R, y, Q)
            rows.append({"set": bset, "seed": seed, "campaign": campaign, "space": space,
                         "accuracy": float((pred == true).mean()),
                         "macro_f1": f1_score(true, pred, labels=np.unique(true), average="macro", zero_division=0)})
        print(f"{bset} seed {seed} {campaign}: {len(true)} known alerts", flush=True)
    return rows


def summary(df, by, metrics):
    out = df.groupby(by)[metrics].mean()
    sd = df.groupby(by + ["seed"])[metrics].mean().groupby(by).std(ddof=1)
    return pd.concat([out, sd.add_suffix("_sd")], axis=1)


def main():
    out = Z.out_dir("rq2")
    novelty = pd.DataFrame([r for c in CELLS for r in novelty_rows(*c)])
    known = []
    for bset in Z.SETS:
        os.environ["ZETA_SET"] = bset
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            known += pool.apply(known_rows, (bset,))
    known = pd.DataFrame(known)
    novelty.to_csv(out / "novelty_by_cell.csv", index=False)
    known.to_csv(out / "known_by_cell.csv", index=False)

    k = summary(known, ["space"], ["macro_f1", "accuracy"])
    n = summary(novelty, ["space", "beta"], ["false_flag", "withheld_recall"])
    rows = [("Macro-F1", None, k, "macro_f1", 1, 3), ("Accuracy (%)", None, k, "accuracy", 100, 2)]
    for beta in BETAS:
        rows += [("False flags (%)", beta, n, "false_flag", 100, 2), ("Withheld recall (%)", beta, n, "withheld_recall", 100, 2)]
    table = []
    for name, beta, src, col, scale, digits in rows:
        r = {"metric": name, "beta": beta}
        for space in SPACES:
            key = space if beta is None else (space, beta)
            mean, sd = (scale * src.loc[key, c] + 1e-9 for c in (col, col + "_sd"))      # 1e-9: round halves up
            r[space] = f"{mean:.{digits}f} ± {sd:.{digits}f}"
        table.append(r)
    table = pd.DataFrame(table)
    table.to_csv(out / "table6.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
