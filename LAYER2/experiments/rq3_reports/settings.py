"""The one configuration of the report experiment (RQ3) and the objects every script of this folder needs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))         # LAYER2

from layer1_engine import Layer1Engine, Z                            # noqa: E402

SET, SEED, CAMPAIGN = "B1", 0, "P1_http_flood"                       # benign set, model seed, withheld campaign


def cell_dir():
    """Released reference set of this configuration, with tau, tau_zd and the 71,589 precedents."""
    return Z.REFERENCE_SETS / SET / f"seed_{SEED}" / CAMPAIGN


def bounds_file():
    return Z.REFERENCE_SETS / SET / f"seed_{SEED}" / "benign_bounds_S0.json"


def benign_bounds(path=None):
    """{feature: (0.1% quantile, 99.9% quantile)} of the benign training flows, used for strong deviations [A#]."""
    from evidence.build import ANOM_Q
    obj = json.loads((path or bounds_file()).read_text(encoding="utf-8"))
    if tuple(obj["q"]) != ANOM_Q:
        raise ValueError(f"benign bounds were computed for {obj['q']}, expected {ANOM_Q}")
    return {c: tuple(v) for c, v in obj["bounds"].items()}


def evidence_builder(prepared=None):
    """Layer 1 + reference set + knowledge base. `prepared`: output folder of 01_prepare_alerts.py (default: released)."""
    from evidence.build import EvidenceBuilder
    from knowledge_base.retrieve import KnowledgeBase
    from retrieval.store import load_cell
    eng = Layer1Engine(SET, SEED, CAMPAIGN)
    store = load_cell(eng, prepared or cell_dir())
    return EvidenceBuilder(eng, store, KnowledgeBase(),
                           benign_bounds(prepared / "benign_bounds_S0.json" if prepared else None))
