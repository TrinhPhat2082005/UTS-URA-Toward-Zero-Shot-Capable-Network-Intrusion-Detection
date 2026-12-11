"""
Config for the splits built on the DistriNet "improved" CSE-CIC-IDS2018
(Liu, Engelen, Lynar, Essam, Joosen, IEEE CNS 2022; CSECICIDS2018_improved.zip, 03/04/2023).

Every path comes from an environment variable; the defaults assume the repo sits inside the
workspace (workspace/UTS_URA):

  UTS_WS               workspace root                        (default: parent of the repo)
  UTS_BENCH            zeroshot_benchmark/                   (default: <UTS_WS>/zeroshot_benchmark)
  UTS_IMPROVED_ZIP     the downloaded zip                    (default: <UTS_BENCH>/01_raw_data/improved_distrinet/CSECICIDS2018_improved.zip)
  UTS_IMPROVED_SPLITS  output root                           (default: LAYER1/data of this repo)

Feature groups follow the team's feature table (5 shortcut, 8 dead, 8 duplicate, 29 caution,
28 keep = the 78 CICFlowMeter-V3 columns of the original release). The improved release names
the same columns differently and adds 5 columns; ORIGINAL_TO_IMPROVED maps the names and
NEW_FEATURES places the 5 new columns. The dead group was decided on the original release and
must be re-checked on this release (build_pools.py reports it); S1 is not final until then.
"""
from __future__ import annotations

import os
from pathlib import Path

LAYER1 = Path(__file__).resolve().parents[1]
REPO = LAYER1.parent
WS = Path(os.environ.get("UTS_WS", REPO.parent))
BENCH = Path(os.environ.get("UTS_BENCH", WS / "zeroshot_benchmark"))
RAW_ZIP = Path(os.environ.get(
    "UTS_IMPROVED_ZIP", BENCH / "01_raw_data" / "improved_distrinet" / "CSECICIDS2018_improved.zip"))
OUT_DIR = Path(os.environ.get("UTS_IMPROVED_SPLITS", LAYER1 / "data"))   # parquet files are git-ignored
POOLS_DIR = OUT_DIR / "pools"

# ---------------------------------------------------------------- columns
LABEL_COL = "Label"
ATTEMPTED_COL = "Attempted Category"          # -1 = not attempted (a real attack flow or benign)
META_KEEP = ["Src IP", "Dst IP", "Timestamp"]  # kept next to the features for later checks, never a feature
META_DROP = ["id", "Flow ID", "Src Port"]      # dropped
BENIGN_LABEL = "BENIGN"

# original release name -> improved release name (the 78 features of the original split files)
ORIGINAL_TO_IMPROVED = {
    "Dst Port": "Dst Port",
    "Protocol": "Protocol",
    "Flow Duration": "Flow Duration",
    "Tot Fwd Pkts": "Total Fwd Packet",
    "Tot Bwd Pkts": "Total Bwd packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packet",
    "TotLen Bwd Pkts": "Total Length of Bwd Packet",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Flow IAT Mean": "Flow IAT Mean",
    "Flow IAT Std": "Flow IAT Std",
    "Flow IAT Max": "Flow IAT Max",
    "Flow IAT Min": "Flow IAT Min",
    "Fwd IAT Tot": "Fwd IAT Total",
    "Fwd IAT Mean": "Fwd IAT Mean",
    "Fwd IAT Std": "Fwd IAT Std",
    "Fwd IAT Max": "Fwd IAT Max",
    "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Bwd IAT Mean": "Bwd IAT Mean",
    "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max",
    "Bwd IAT Min": "Bwd IAT Min",
    "Fwd PSH Flags": "Fwd PSH Flags",
    "Bwd PSH Flags": "Bwd PSH Flags",
    "Fwd URG Flags": "Fwd URG Flags",
    "Bwd URG Flags": "Bwd URG Flags",
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Packet Length Min",
    "Pkt Len Max": "Packet Length Max",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "CWE Flag Count": "CWR Flag Count",       # misspelt in the original release
    "ECE Flag Cnt": "ECE Flag Count",
    "Down/Up Ratio": "Down/Up Ratio",
    "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Fwd Segment Size Avg",
    "Bwd Seg Size Avg": "Bwd Segment Size Avg",
    "Fwd Byts/b Avg": "Fwd Bytes/Bulk Avg",
    "Fwd Pkts/b Avg": "Fwd Packet/Bulk Avg",
    "Fwd Blk Rate Avg": "Fwd Bulk Rate Avg",
    "Bwd Byts/b Avg": "Bwd Bytes/Bulk Avg",
    "Bwd Pkts/b Avg": "Bwd Packet/Bulk Avg",
    "Bwd Blk Rate Avg": "Bwd Bulk Rate Avg",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "FWD Init Win Bytes",
    "Init Bwd Win Byts": "Bwd Init Win Bytes",
    "Fwd Act Data Pkts": "Fwd Act Data Pkts",
    "Fwd Seg Size Min": "Fwd Seg Size Min",
    "Active Mean": "Active Mean",
    "Active Std": "Active Std",
    "Active Max": "Active Max",
    "Active Min": "Active Min",
    "Idle Mean": "Idle Mean",
    "Idle Std": "Idle Std",
    "Idle Max": "Idle Max",
    "Idle Min": "Idle Min",
}

# columns that only the improved release has, with the group the team table would give them
NEW_FEATURES = {
    "Fwd RST Flags": "keep",
    "Bwd RST Flags": "keep",
    "ICMP Code": "keep",
    "ICMP Type": "keep",
    "Total TCP Flow Time": "caution",   # a timing column, like Flow Duration
}

# ---------------------------------------------------------------- team feature table (original names)
GROUP_SHORTCUT = ["Dst Port", "Fwd Header Len", "Init Fwd Win Byts", "Init Bwd Win Byts", "Fwd Seg Size Min"]
# Decision 2026-11-20 (D1): on the improved release only Bwd URG Flags is constant (all zero), so it is the
# only dead column. The original table's other 7 "dead" columns are non-zero here: Bwd PSH Flags (75% of
# flows) goes to KEEP (mirror of Fwd PSH Flags), the 6 bulk columns (0.6-3% non-zero) go to CAUTION.
GROUP_DEAD = ["Bwd URG Flags"]
# 4 exact duplicates (checked: Pkt Len Var = Pkt Len Std^2, Pkt Size Avg = Pkt Len Mean, Fwd/Bwd Seg Size Avg =
# Fwd/Bwd Pkt Len Mean) + the 2 Subflow Packets columns (D2, 2026-11-20): on this release the Subflow columns
# are NOT copies of the totals; Subflow Fwd/Bwd Packets take only 2 values and carry no information, so they
# are dropped. Subflow Fwd/Bwd Bytes (465 / 928 values) depend on 1-second idle gaps and go to CAUTION.
GROUP_DUPLICATE = ["Pkt Len Var", "Pkt Size Avg", "Fwd Seg Size Avg", "Bwd Seg Size Avg",
                   "Subflow Fwd Pkts", "Subflow Bwd Pkts"]
GROUP_CAUTION = ["Flow Duration", "TotLen Fwd Pkts", "Fwd Pkt Len Max", "Fwd Pkt Len Min", "Fwd Pkt Len Mean",
                 "Fwd Pkt Len Std", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
                 "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Fwd URG Flags",
                 "Bwd Header Len", "Pkt Len Min", "Pkt Len Max", "Pkt Len Mean", "Pkt Len Std",
                 "Active Mean", "Active Std", "Active Max", "Active Min",
                 "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
                 "Fwd Byts/b Avg", "Fwd Pkts/b Avg", "Fwd Blk Rate Avg",            # bulk: moved from dead (D1)
                 "Bwd Byts/b Avg", "Bwd Pkts/b Avg", "Bwd Blk Rate Avg",
                 "Subflow Fwd Byts", "Subflow Bwd Byts"]                             # moved from duplicate (D2)
# keep = the 78 columns minus the four groups above (29 columns, incl. Bwd PSH Flags); computed and checked


def _improved(names):
    return [ORIGINAL_TO_IMPROVED[n] for n in names]


_assigned = set(GROUP_SHORTCUT) | set(GROUP_DEAD) | set(GROUP_DUPLICATE) | set(GROUP_CAUTION)
GROUP_KEEP = [n for n in ORIGINAL_TO_IMPROVED if n not in _assigned]
assert len(ORIGINAL_TO_IMPROVED) == 78
assert (len(GROUP_SHORTCUT), len(GROUP_DEAD), len(GROUP_DUPLICATE), len(GROUP_CAUTION), len(GROUP_KEEP)) \
    == (5, 1, 6, 37, 29), "feature table counts changed"

# improved-name groups (new columns added to their group)
SHORTCUT = _improved(GROUP_SHORTCUT)
DEAD = _improved(GROUP_DEAD)
DUPLICATE = _improved(GROUP_DUPLICATE)
CAUTION = _improved(GROUP_CAUTION) + [c for c, g in NEW_FEATURES.items() if g == "caution"]
KEEP = _improved(GROUP_KEEP) + [c for c, g in NEW_FEATURES.items() if g == "keep"]

# S0: the mapped 78 columns followed by the 5 new ones.
S0 = list(ORIGINAL_TO_IMPROVED.values()) + list(NEW_FEATURES)
_drop_s1 = set(SHORTCUT) | set(DEAD) | set(DUPLICATE)
S1 = [c for c in S0 if c not in _drop_s1]
S2 = [c for c in S0 if c in set(KEEP)]
FEATURE_SETS = {"S0": S0, "S1": S1, "S2": S2}
assert (len(S0), len(S1), len(S2)) == (83, 71, 33)

# ---------------------------------------------------------------- labels and folds
# Leave-one-campaign-out: a held-out group removes all its sub-labels from train and val.
FOLD_GROUPS = {
    "SSH": ["SSH-BruteForce"],
    "Hulk": ["DoS Hulk"],
    "GoldenEye": ["DoS GoldenEye"],
    "Slowloris": ["DoS Slowloris"],
    "LOIC-HTTP": ["DDoS-LOIC-HTTP"],
    "LOIC-UDP": ["DDoS-LOIC-UDP"],
    "HOIC": ["DDoS-HOIC"],
    "Web": ["Web Attack - Brute Force", "Web Attack - XSS", "Web Attack - SQL"],
    "Infiltration": ["Infiltration - NMAP Portscan", "Infiltration - Communication Victim Attacker",
                     "Infiltration - Dropbox Download"],
    "Bot": ["Botnet Ares"],
}
LABEL_TO_GROUP = {lab: g for g, labs in FOLD_GROUPS.items() for lab in labs}
ATTACK_LABELS = list(LABEL_TO_GROUP)

# Protocol A' (2026-11-21): folds by behaviour pattern. A pattern fold holds out several campaigns at
# once (every label of every member campaign leaves train/val; test = all their flows). The other six
# A' folds equal the Protocol A folds Slowloris, LOIC-UDP, SSH, Web, Bot, Infiltration unchanged.
PATTERN_FOLDS = {
    "P1_http_flood": ["Hulk", "GoldenEye", "HOIC", "LOIC-HTTP"],   # application-layer HTTP floods
}
PATTERN7 = ["P1_http_flood", "Slowloris", "LOIC-UDP", "SSH", "Web", "Bot", "Infiltration"]
# FTP-BruteForce has no successful flow in this release (all "Attempted"); SlowHTTPTest and
# Heartbleed have no rows at all. Every Attempted flow is dropped.
DROPPED_LABEL_PREFIXES = ["FTP-BruteForce"]

# ---------------------------------------------------------------- sizes
BENIGN_POOL_SIZE = 3_000_000
BENIGN_SPLIT = {"train": 560_000, "val": 70_000, "test": 70_000}     # 8:1:1 of 700K
ATTACK_CAP = 20_000                                                  # per sub-label
PROTOCOL_A_SHARES = {"train": 0.80, "val": 0.20}                    # retained labels; the held-out group is tested on all its flows
PROTOCOL_B_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
SEEDS = [0, 1, 2, 3, 4]
POOL_SEED = 0
