"""Table 5: known F1, withheld recall and FPR of the ten detectors at a 0.5% benign false-alarm target.

  python table_layer1.py          -> results/rq1/{table5_runs.csv, table5.csv}
"""
import scores as S

ALPHA = 0.005


def main():
    runs = S.collect(S.DETECTORS, [ALPHA])
    table = S.summarize(runs)
    out = S.Z.out_dir("rq1")
    runs.to_csv(out / "table5_runs.csv", index=False)
    table.to_csv(out / "table5.csv", index=False)
    print(f"{'Detector':14s} {'Known F1':>15s} {'Withheld recall':>17s} {'FPR (%)':>13s}  runs")
    for r in table.itertuples():
        print(f"{r.detector:14s} {r.known_f1:8.3f} ± {r.known_f1_sd:.3f} {r.withheld_recall:9.3f} ± {r.withheld_recall_sd:.3f} "
              f"{100 * r.fpr:6.2f} ± {100 * r.fpr_sd:.2f}  {r.runs}")


if __name__ == "__main__":
    main()
