"""Which TCP flag each flag column of the original CSE-CIC-IDS2018 release holds (CICFlowMeter-V3 source at 50d668db).

That version keeps its flag counters in a java.util.HashMap and writes the CSV by iterating over keySet(), while the column
names have a fixed order. The iteration order of OpenJDK 8 (bucket = (h ^ (h >>> 16)) & (n - 1), h = String.hashCode) is not
the insertion order, so values appear under other names. The evidence is quoted in definitions/feature_notes.yaml
(XN-FLAG-ORDER). The corrected release used in the paper does not have this problem.
"""
from __future__ import annotations

FLAG_KEYS = ["FIN", "SYN", "RST", "PSH", "ACK", "URG", "CWR", "ECE"]          # order of put() in initFlags()
FLAG_COLUMNS = ["FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt",  # order of the CSV header
                "ACK Flag Cnt", "URG Flag Cnt", "CWE Flag Count", "ECE Flag Cnt"]
FLAG_OF_NAME = {"FIN Flag Cnt": "FIN", "SYN Flag Cnt": "SYN", "RST Flag Cnt": "RST", "PSH Flag Cnt": "PSH",
                "ACK Flag Cnt": "ACK", "URG Flag Cnt": "URG", "CWE Flag Count": "CWR", "ECE Flag Cnt": "ECE"}
DIRECTIONAL = {"Fwd PSH Flags": "PSH", "Fwd URG Flags": "URG"}                  # written by name


def java_hashmap_order(keys, capacity=16):
    """Iteration order of java.util.HashMap (OpenJDK 8); 8 keys stay below the resize limit of capacity 16."""
    def jhash(s):
        h = 0
        for ch in s:
            h = (31 * h + ord(ch)) & 0xFFFFFFFF
        return h
    buckets = {}
    for k in keys:
        h = jhash(k)
        buckets.setdefault((h ^ (h >> 16)) & (capacity - 1), []).append(k)
    return [k for b in sorted(buckets) for k in buckets[b]]


def flag_column_holds():
    """{CSV column: TCP flag it holds}."""
    return {**dict(zip(FLAG_COLUMNS, java_hashmap_order(FLAG_KEYS))), **DIRECTIONAL}


if __name__ == "__main__":
    for col, flag in flag_column_holds().items():
        print(f"{col:16s} -> {flag}")
