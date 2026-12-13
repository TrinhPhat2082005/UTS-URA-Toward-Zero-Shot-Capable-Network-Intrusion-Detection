"""Figure 6: withheld recall against benign FPR for false-alarm targets from 0.1% to 1.0%.

  python fig_sensitivity.py       -> results/rq1/{sensitivity.csv, fig6_sensitivity.pdf}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scores as S

ALPHAS = np.round(np.arange(1, 11) * 0.001, 3)
SHOWN, LABELED = (0.002, 0.004, 0.005, 0.006, 0.008, 0.01), (0.002, 0.005, 0.01)
STYLE = {"XGBoost": ("#D4A017", "^", (4, -9)), "AE-XGBoost": ("#C0392B", "s", (-20, 4)),
         "Random Forest": ("#4A7C59", "o", (4, -9))}


def main():
    out = S.Z.out_dir("rq1")
    table = S.summarize(S.collect(STYLE, ALPHAS), ("withheld_recall", "fpr"))
    table.to_csv(out / "sensitivity.csv", index=False)
    print(table.round(4).to_string(index=False))

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    for target in LABELED:
        ax.axvline(100 * target, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    for name, (color, marker, offset) in STYLE.items():
        g = table[(table.detector == name) & table.alpha.round(3).isin(SHOWN)].sort_values("alpha")
        ax.errorbar(100 * g.fpr, g.withheld_recall, xerr=100 * g.fpr_sd, yerr=g.withheld_recall_sd, color=color,
                    marker=marker, ms=3, lw=1, elinewidth=0.6, capsize=1.5, label=name.replace("-", "–"))
        for r in g[g.alpha.round(3).isin(LABELED)].itertuples():
            ax.annotate(f"{100 * r.alpha:.1f}%", (100 * r.fpr, r.withheld_recall), textcoords="offset points",
                        xytext=offset, fontsize=6, color=color)
    ax.set_xscale("log")
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("Later-day benign FPR (%)")
    ax.set_ylabel("Withheld recall")
    ax.grid(True, which="major", lw=0.3, color="#E5E5E5")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig6_sensitivity.pdf")


if __name__ == "__main__":
    main()
