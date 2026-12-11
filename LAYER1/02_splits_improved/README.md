# 02_splits_improved: splits on the DistriNet improved CSE-CIC-IDS2018

Output: `LAYER1/data/` (structure and counts in `LAYER1/data/README.md`).

Source: `CSECICIDS2018_improved.zip` (Liu et al., IEEE CNS 2022; release of 03/04/2023), fixed
CICFlowMeter (flags counted on every packet, ICMP recognised, TCP termination fixed), labels rebuilt
from the PCAPs with an `Attempted Category`. The original-release splits (`../02_splits/build_splits.py`,
`zeroshot_benchmark/03_splits_v2`) are untouched.

## Run

```
python build_pools.py     # one pass over the zip (~33 min) -> data/pools/ + data_report.json
python build_splits.py    # 5 seeds (~3 min) -> data/seed_<s>/ + data/manifest.json
```

Paths: `improved_config.py` (env `UTS_BENCH` for the zip under `01_raw_data/improved_distrinet/`,
`UTS_IMPROVED_ZIP`, `UTS_IMPROVED_SPLITS`; output defaults to `LAYER1/data`).

## Decisions

| Item | Rule |
|---|---|
| Dropped rows | every `Attempted Category != -1` flow; FTP-BruteForce (all attempted); rows with NaN/Inf in a feature |
| Not in the data | DoS-SlowHTTPTest, Heartbleed |
| Duplicates | kept; all copies of a feature vector stay in one split (benign, and per attack sub-label) |
| Attack flows identical to a benign flow | kept (a limit of flow-level detection); rate reported in `data_report.json` |
| Benign | 3M uniform pool; per seed 560K / 70K / 70K (train / val / test), the same for every fold |
| tau_alpha | (1 - alpha) quantile of benign **val** scores; FPR reported on benign test |
| Attacks | <= 20,000 per sub-label; Protocol A 80/20 train/val, Protocol B 70/15/15 |
| Protocol A folds | 10 campaigns: SSH, Hulk, GoldenEye, Slowloris, LOIC-HTTP, LOIC-UDP, HOIC, Web (3 labels), Infiltration (3 labels), Bot; test = all flows of the held-out campaign |
| Seeds | 0-4; a seed changes benign sample, attack sample and split (and model init at training) |
| Feature sets | S0 = 83 features (78 mapped + 5 new); S1 = S0 minus shortcut, dead, duplicate groups (71, the paper's proposed set); S2 = keep group (33). Groups, reasons and decisions: `FEATURE_SETS.md` |

## Dead group (decided 2026-11-20)

On this release only `Bwd URG Flags` is constant; `Bwd PSH Flags` is non-zero in 75% of flows and the 6
bulk columns in 0.6-3% (`data/pools/data_report.json` -> `dead_group_check`). Only `Bwd URG Flags` is
dropped as dead; `Bwd PSH Flags` moved to KEEP and the bulk columns to CAUTION (see `FEATURE_SETS.md`).
