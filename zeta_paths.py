"""Every path used by the repository. Nothing else in the code holds an absolute path.

  ZETA_ARTIFACTS   released data, checkpoints, scores and SHAP vectors   (default: ZETA_artifacts next to the repo)
  ZETA_RAW_ZIP     CSECICIDS2018_improved.zip, only for LAYER1/data_prep (default: <ZETA_ARTIFACTS>/raw/CSECICIDS2018_improved.zip)
  ZETA_OUT         tables, figures and logs written by the scripts       (default: results/ in the repo)
  ZETA_KB_SOURCES  downloaded knowledge-base sources, only to rebuild    (default: <ZETA_ARTIFACTS>/kb_sources/raw)

Finer overrides, used by the Modal run and by tests: ZETA_WF_DATA, ZETA_LAYER1, ZETA_REFERENCE_SETS.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
LAYER1_CODE = REPO / "LAYER1"
LAYER2_CODE = REPO / "LAYER2"


def _env(name, default):
    return Path(os.environ.get(name, default))


ARTIFACTS = _env("ZETA_ARTIFACTS", REPO.parent / "ZETA_artifacts")
WF_DATA = _env("ZETA_WF_DATA", ARTIFACTS / "data" / "wf2018")                    # B1..B3/benign_*.parquet, attacks/, splits.json
LAYER1 = _env("ZETA_LAYER1", ARTIFACTS / "layer1")                               # <set>/{encoders,models,scores}/...
REFERENCE_SETS = _env("ZETA_REFERENCE_SETS", ARTIFACTS / "reference_sets")       # <set>/seed_<s>/<campaign>/
BASELINE_CKPTS = ARTIFACTS / "baselines" / "checkpoints"                         # <model>/<set>/...
BASELINE_SCORES = ARTIFACTS / "baselines" / "scores"                             # <model>/<set>/seed_<s>/<campaign>.npz
RQ3_RUN = ARTIFACTS / "results" / "rq3_reports"                                  # 70 alerts: evidence, prompts, reports
RQ3_JUDGE = ARTIFACTS / "results" / "rq3_judge"                                  # judge scores of those reports
RAW_ZIP = _env("ZETA_RAW_ZIP", ARTIFACTS / "raw" / "CSECICIDS2018_improved.zip")
KB_SOURCES = _env("ZETA_KB_SOURCES", ARTIFACTS / "kb_sources" / "raw")
OUT = _env("ZETA_OUT", REPO / "results")

SETS = ("B1", "B2", "B3")
SEEDS = (0, 1, 2)
CAMPAIGNS = ("P1_http_flood", "Slowloris", "LOIC-UDP", "SSH", "Web", "Bot", "Infiltration")


def out_dir(name):
    """<ZETA_OUT>/<name>, created on demand."""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d
