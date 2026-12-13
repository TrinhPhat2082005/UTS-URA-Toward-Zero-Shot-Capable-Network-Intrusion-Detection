"""
Columns, feature set, campaigns and split sizes of the walk-forward benchmark, built on the corrected
CSE-CIC-IDS2018 (Liu, Engelen, Lynar, Essam, Joosen, IEEE CNS 2022; CSECICIDS2018_improved.zip, 03/04/2023).

S0, the feature set of the paper, holds 83 columns: the 78 CICFlowMeter-V3 columns of the original release under
their new names, then the 5 columns that only the corrected release has.
"""
from __future__ import annotations

# ---------------------------------------------------------------- columns
LABEL_COL = "Label"
ATTEMPTED_COL = "Attempted Category"          # -1 = not attempted (a real attack flow or benign)
META_KEEP = ["Src IP", "Dst IP", "Timestamp"]  # kept next to the features for later checks, never a feature
BENIGN_LABEL = "BENIGN"

# original release name -> corrected release name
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

# columns that only the corrected release has
NEW_FEATURES = ["Fwd RST Flags", "Bwd RST Flags", "ICMP Code", "ICMP Type", "Total TCP Flow Time"]

S0 = list(ORIGINAL_TO_IMPROVED.values()) + NEW_FEATURES
FEATURE_SETS = {"S0": S0}
assert len(ORIGINAL_TO_IMPROVED) == 78 and len(S0) == 83

# ---------------------------------------------------------------- labels and withheld campaigns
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

# The four HTTP floods are withheld together; every other campaign is its own fold. A withheld campaign removes all
# its labels from training and validation, and all its flows form the withheld test set.
PATTERN_FOLDS = {"P1_http_flood": ["Hulk", "GoldenEye", "HOIC", "LOIC-HTTP"]}
CAMPAIGNS = ["P1_http_flood", "Slowloris", "LOIC-UDP", "SSH", "Web", "Bot", "Infiltration"]
# FTP-BruteForce has no successful flow in this release (all "Attempted"). Every Attempted flow is dropped.
DROPPED_LABEL_PREFIXES = ["FTP-BruteForce"]

# ---------------------------------------------------------------- walk-forward benign sets and sizes
DAYS = {"14": "Wednesday-14-02-2018", "15": "Thursday-15-02-2018", "16": "Friday-16-02-2018",
        "20": "Tuesday-20-02-2018", "21": "Wednesday-21-02-2018", "22": "Thursday-22-02-2018",
        "23": "Friday-23-02-2018", "28": "Wednesday-28-02-2018", "01": "Thursday-01-03-2018",
        "02": "Friday-02-03-2018"}
BENIGN_SETS = {"B1": {"train": ["14", "15"], "val": ["16"], "test": ["20", "21"]},
               "B2": {"train": ["20", "21"], "val": ["22"], "test": ["23", "28"]},
               "B3": {"train": ["23", "28"], "val": ["01"], "test": ["02"]}}
N_TRAIN, N_VAL, N_TEST_DAY = 560_000, 70_000, 100_000
ATTACK_CAP = 20_000                                    # flows per attack label
ATTACK_SHARES = {"train": 0.80, "val": 0.20}
ATTACK_SPLIT_SEED = 0
