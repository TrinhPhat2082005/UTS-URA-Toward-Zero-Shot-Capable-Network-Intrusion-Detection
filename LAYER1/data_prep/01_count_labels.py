"""Step 1: count flows per day, label and Attempted category in the corrected release.

  python 01_count_labels.py        -> <ZETA_OUT>/data_prep/label_counts_by_day.csv (read by step 4)
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import zeta_paths as Z  # noqa: E402

KEYS = ["Label", "Attempted Category"]


def main():
    rows = []
    zf = zipfile.ZipFile(Z.RAW_ZIP)
    for name in sorted(n for n in zf.namelist() if n.endswith(".csv")):
        with zf.open(name) as fh:
            for ch in pd.read_csv(fh, usecols=KEYS, chunksize=1_000_000, low_memory=False):
                rows.append(ch.groupby(KEYS).size().rename("n").reset_index().assign(day=name.removesuffix(".csv")))
        print("done", name, flush=True)
    d = pd.concat(rows).groupby(["day", *KEYS])["n"].sum().reset_index()
    d.to_csv(Z.out_dir("data_prep") / "label_counts_by_day.csv", index=False)
    print(d.to_string())


if __name__ == "__main__":
    main()
