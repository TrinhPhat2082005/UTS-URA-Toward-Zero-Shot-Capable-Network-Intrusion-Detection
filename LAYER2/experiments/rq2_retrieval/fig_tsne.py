"""Figure 7: the same attack flows (B1, seed 0, SSH withheld) embedded in standardized-feature and in SHAP space.

  python fig_tsne.py      -> results/rq2/fig7_tsne.{png,pdf}

At most 350 reference flows per known label and 1,200 withheld alerts per label; one t-SNE per panel.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from layer1_engine import Z, use_layer1         # noqa: E402

SET, SEED, CAMPAIGN = "B1", 0, "SSH"
MAX_KNOWN, MAX_WITHHELD = 350, 1200
SAMPLE_SEED, TSNE_SEED = 20261206, 42


def sample(labels, cap, rng):
    rows = [rng.choice(np.flatnonzero(labels == lab), min(cap, int((labels == lab).sum())), replace=False)
            for lab in sorted(np.unique(labels))]
    return np.sort(np.concatenate(rows))


def main():
    use_layer1(SET)
    import data
    import encoders
    z = np.load(Z.REFERENCE_SETS / SET / f"seed_{SEED}" / CAMPAIGN / "ae_xgb_S0.npz")
    parts, scaler = data.fold_a(SEED, CAMPAIGN, "S0"), encoders.get_scaler(SEED, "S0")
    y_R, y_z = z["R_label"].astype(str), z["zs_label"].astype(str)
    rng = np.random.default_rng(SAMPLE_SEED)
    i_R, i_z = sample(y_R, MAX_KNOWN, rng), sample(y_z, MAX_WITHHELD, rng)

    rows_R = z["R_row_in_fold_train"][i_R]
    rows_z = int((parts["test"].y == 0).sum()) + z["zs_row_in_attack_test"][i_z]
    if not ((parts["train"].label[rows_R] == y_R[i_R]).all() and (parts["test"].label[rows_z] == y_z[i_z]).all()):
        raise ValueError("row numbers of the reference set do not match the data")
    panels = {"Raw features": np.concatenate([scaler(parts["train"].X[rows_R]), scaler(parts["test"].X[rows_z])]),
              "SHAP vectors": np.concatenate([z["R_shap"][i_R], z["zs_shap"][i_z]])}
    y, n = y_R[i_R], len(i_R)
    labels, cmap = sorted(np.unique(y)), plt.get_cmap("tab20")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), constrained_layout=True)
    for ax, (title, X) in zip(axes, panels.items()):
        xy = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", max_iter=1500,
                  random_state=TSNE_SEED).fit_transform(X.astype(np.float32))
        for i, lab in enumerate(labels):
            m = np.flatnonzero(y == lab)
            ax.scatter(xy[m, 0], xy[m, 1], s=7, alpha=0.58, color=cmap(i), linewidths=0, rasterized=True, label=lab)
        ax.scatter(xy[n:, 0], xy[n:, 1], s=14, marker="x", color="black", alpha=0.68, linewidths=0.7, rasterized=True,
                   label="Withheld campaign")
        ax.set(title=title, xticks=[], yticks=[], xlabel="t-SNE coordinate (not metrically interpretable)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8,
               title="Training-reference attack label; × = withheld test flow")
    fig.suptitle("Same B1–SSH flows embedded in raw-feature and SHAP spaces (seed 0)")
    out = Z.out_dir("rq2")
    fig.savefig(out / "fig7_tsne.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "fig7_tsne.pdf", bbox_inches="tight")
    print(f"{n} reference flows, {len(i_z)} withheld alerts -> {out}")


if __name__ == "__main__":
    main()
