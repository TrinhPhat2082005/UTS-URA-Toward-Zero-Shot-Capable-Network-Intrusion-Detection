"""
Contrast table C, built only for alerts that carry the novelty flag.

The alert is compared with the MEAN of the precedents that won the vote of the same lookup:

    | ID | Feature | phi alert | phi precedents | x alert | x precedents | contribution | value | kind |

The comparison columns are computed here, so the VLM never compares numbers itself.
  contribution  "similar" when |phi_alert - phi_ref| < max(PHI_ABS, PHI_REL * max(|phi_alert|, |phi_ref|)),
                otherwise "higher" / "lower"
  value         continuous feature: "same" (relative gap <= X_SAME), "close" (<= X_CLOSE), else "higher" / "lower";
                discrete feature (port, protocol, flags, window): "same", "same in k/n" or "different";
                autoencoder features have no raw value: "n/a"

A row is a "similarity" when its value is same or close, or same in at least half of the precedents (autoencoder rows:
when the contribution is similar); otherwise a "difference". The table keeps the N_DIFF differences with the largest
|delta phi|, then the N_SIM similarities with the largest |phi_alert| + |phi_ref|. The 16 latent dimensions form one row
(SHAP values are additive, so their contributions are summed).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

LATENT = "ae_latent"
N_DIFF, N_SIM = 5, 3
PHI_ABS, PHI_REL = 0.1, 0.1
X_SAME, X_CLOSE = 0.05, 0.25


def _groups(names):
    """[(row name, [dimensions])]: one row per feature, all ae_latent_* dimensions in one."""
    out, latent = [], []
    for i, n in enumerate(names):
        if n.startswith(LATENT + "_"):
            latent.append(i)
        else:
            out.append((n, [i]))
    if latent:
        out.append((f"{LATENT} ({len(latent)} dims, summed)", latent))
    return out


def _fmt_counts(values):
    c = Counter(values.tolist())
    n = len(values)
    return ", ".join(f"{v:g} ({k}/{n})" for v, k in c.most_common())


def cmp_phi(a, r):
    if abs(a - r) < max(PHI_ABS, PHI_REL * max(abs(a), abs(r))):
        return "similar"
    return "higher" if a > r else "lower"


def cmp_value(xa, vals, discrete):
    """(comparison, share of precedents equal to the alert or None). vals: raw values of the precedents."""
    if xa is None or not np.isfinite(xa):
        return "n/a", None
    vals = np.asarray(vals, dtype="float64")
    if discrete:
        k = int(np.sum(vals == xa))
        if k == len(vals):
            return "same", 1.0
        return (f"same in {k}/{len(vals)}", k / len(vals)) if k else ("different", 0.0)
    xr = float(vals.mean())
    den = max(abs(xa), abs(xr))
    rel = 0.0 if den == 0 else abs(xa - xr) / den
    if rel <= X_SAME:
        return "same", None
    if rel <= X_CLOSE:
        return "close", None
    return ("higher" if xa > xr else "lower"), None


def contrast_table(phi_q, x_q, store, winners, label, discrete, n_diff=N_DIFF, n_sim=N_SIM):
    """x_q: {feature: raw value} of the alert; winners: rows of the store."""
    phi_q = np.asarray(phi_q, dtype="float64").ravel()
    winners = np.asarray(winners)
    phi_ref = store.phi[winners].mean(axis=0)
    base = store.base_feature_names
    col_of = {n: j for j, n in enumerate(base)}
    discrete = set(discrete)

    cand = []
    for name, dims in _groups(store.feature_names):
        a, r = float(phi_q[dims].sum()), float(phi_ref[dims].sum())
        row = {"feature": name, "feature_key": LATENT if name.startswith(LATENT + " (") else name,
               "phi_alert": a, "phi_ref": r, "delta_phi": a - r, "cmp_phi": cmp_phi(a, r),
               "x_alert": None, "x_ref": None, "cmp_x": "n/a"}
        if name in col_of:
            vals = store.x[winners, col_of[name]]
            xa = x_q.get(name)
            row["x_alert"] = xa
            row["x_ref"] = _fmt_counts(vals) if name in discrete else float(vals.mean())
            row["cmp_x"], share = cmp_value(xa, vals, name in discrete)
            similar = row["cmp_x"] in ("same", "close") or (share is not None and share >= 0.5)
        else:
            similar = row["cmp_phi"] == "similar"
        row["kind"] = "similarity" if similar else "difference"
        cand.append(row)

    diff = sorted((r for r in cand if r["kind"] == "difference"), key=lambda r: -abs(r["delta_phi"]))[:n_diff]
    sim = sorted((r for r in cand if r["kind"] == "similarity"),
                 key=lambda r: -(abs(r["phi_alert"]) + abs(r["phi_ref"])))[:n_sim]
    rows = [{"id": f"C{k}", **r} for k, r in enumerate(diff + sim, 1)]
    return {"label": label, "n_precedents": int(len(winners)), "rows": rows}
