"""
Reference set R: SHAP vector, raw feature values and label of every known attack flow, searched by exact L2 distance.

  label    vote of the 5 nearest precedents; a tie goes to the label of the nearest flow
  winners  the precedents among those 5 that carry the winning label (used by the contrast table)
  s(q)     novelty score, mean distance to the 10 nearest precedents
  flag     s(q) > tau_zd: no close precedent
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

from config import K_NOVELTY, K_VOTE


@dataclass
class Lookup:
    label: str
    votes: dict              # {label: votes} among the 5 nearest
    winners: np.ndarray      # rows of R, nearest first
    neighbours: np.ndarray   # rows of the 10 nearest, nearest first
    distances: np.ndarray
    novelty: float
    tau_zd: float | None
    flagged: bool


class ReferenceStore:
    def __init__(self, phi, labels, x=None, feature_names=None, base_feature_names=None, tau_zd=None):
        self.phi = np.asarray(phi, dtype="float64")
        self.labels = np.asarray(labels)
        self.x = None if x is None else np.asarray(x, dtype="float64")
        self.feature_names = feature_names
        self.base_feature_names = base_feature_names
        self.tau_zd = tau_zd
        self._sq = (self.phi ** 2).sum(axis=1)

    def __len__(self):
        return len(self.labels)

    def lookup(self, q):
        q = np.asarray(q, dtype="float64").ravel()
        return self._decide(np.sqrt(np.maximum(self._sq - 2.0 * (self.phi @ q) + q @ q, 0.0)))

    def lookup_batch(self, Q, chunk=128):
        """lookup() for many alerts, in chunks that fit in memory."""
        Q, out = np.asarray(Q, dtype="float64"), []
        for i in range(0, len(Q), chunk):
            q = Q[i:i + chunk]
            d2 = self._sq[None, :] - 2.0 * (q @ self.phi.T) + (q ** 2).sum(axis=1)[:, None]
            out += [self._decide(d) for d in np.sqrt(np.maximum(d2, 0.0))]
        return out

    def _decide(self, d):
        nn = np.argpartition(d, K_NOVELTY - 1)[:K_NOVELTY]
        nn = nn[np.lexsort((nn, d[nn]))]                 # nearest first; equal distances by row number
        votes = Counter(self.labels[nn[:K_VOTE]].tolist())
        tied = {lab for lab, c in votes.items() if c == max(votes.values())}
        label = next(self.labels[i] for i in nn[:K_VOTE] if self.labels[i] in tied)
        s = float(d[nn].mean())
        return Lookup(label=str(label), votes=dict(votes),
                      winners=np.array([i for i in nn[:K_VOTE] if self.labels[i] == label]), neighbours=nn,
                      distances=d[nn], novelty=s, tau_zd=self.tau_zd,
                      flagged=bool(self.tau_zd is not None and s > self.tau_zd))


def load_cell(eng, cell_dir):
    """Reference set of the report experiment (R_vlm_S0.npz, written by 01_prepare_alerts.py) for engine `eng`.
    Checks that R was built from the same checkpoint and sets the detection threshold of the engine."""
    meta = json.loads((cell_dir / "meta.json").read_text(encoding="utf-8"))
    if hashlib.sha256(eng.model_file.read_bytes()).hexdigest() != meta["model_sha256"]:
        raise ValueError(f"{eng.model_file} is not the checkpoint behind {cell_dir}")
    eng.threshold = float(meta["tau"])
    z = np.load(cell_dir / meta["R_vlm"], allow_pickle=False)
    return ReferenceStore(z["R_shap"], z["R_label"], x=z["R_x"], feature_names=eng.feature_names,
                          base_feature_names=eng.base_names, tau_zd=float(meta["tau_zd"]))
