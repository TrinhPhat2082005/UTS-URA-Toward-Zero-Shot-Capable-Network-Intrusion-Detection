"""Step 2: every clean attack flow of the corrected release -> <ZETA_WF_DATA>/attacks/attack_all.parquet.

Dropped and counted: flows with Attempted Category != -1, FTP-BruteForce, and rows with NaN or infinity in any S0
feature. Duplicates are kept. Columns: the 83 S0 features (float32), label, group_id (hash of the 83 values: identical
vectors share it), day, Src IP, Dst IP, Timestamp, fold_group.
"""
from __future__ import annotations

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import dataset_config as C  # noqa: E402
import zeta_paths as Z      # noqa: E402


def main():
    parts, dropped = [], {"attempted": Counter(), "label_prefix": Counter(), "nan_inf": Counter()}
    zf = zipfile.ZipFile(Z.RAW_ZIP)
    for name in sorted(n for n in zf.namelist() if n.endswith(".csv")):
        with zf.open(name) as fh:
            for ch in pd.read_csv(fh, chunksize=500_000, low_memory=False):
                ch = ch.loc[ch[C.LABEL_COL] != C.BENIGN_LABEL]
                att = ch[C.ATTEMPTED_COL] != -1
                dropped["attempted"].update(ch.loc[att, C.LABEL_COL])
                ch = ch.loc[~att]
                pref = ch[C.LABEL_COL].astype(str).str.startswith(tuple(C.DROPPED_LABEL_PREFIXES))
                dropped["label_prefix"].update(ch.loc[pref, C.LABEL_COL])
                ch = ch.loc[~pref]
                ch = ch.loc[ch[C.LABEL_COL].isin(C.ATTACK_LABELS)]
                if ch.empty:
                    continue
                feat = ch[C.S0].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                bad = feat.isna().any(axis=1).to_numpy()
                dropped["nan_inf"].update(ch.loc[bad, C.LABEL_COL])
                part = feat.loc[~bad].astype(np.float32).reset_index(drop=True)
                ch = ch.loc[~bad].reset_index(drop=True)
                gid = hash_pandas_object(part[C.S0], index=False).to_numpy(dtype=np.uint64)
                part["label"] = ch[C.LABEL_COL].to_numpy()
                part["group_id"] = gid
                part["day"] = name.removesuffix(".csv")
                for m in C.META_KEEP:
                    part[m] = ch[m].astype(str).to_numpy()
                parts.append(part)
        print("done", name, flush=True)
    attack = pd.concat(parts, ignore_index=True)
    attack["fold_group"] = attack["label"].map(C.LABEL_TO_GROUP)
    out = Z.WF_DATA / "attacks"
    out.mkdir(parents=True, exist_ok=True)
    attack.to_parquet(out / "attack_all.parquet", index=False)
    report = {"rows": attack["label"].value_counts().sort_index().to_dict(),
              "dropped": {k: dict(sorted(v.items())) for k, v in dropped.items()}}
    (Z.out_dir("data_prep") / "attack_pool.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
