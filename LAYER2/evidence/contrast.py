"""
Bang doi chieu C (chi dung khi alert BI BAT CO "khong co tien le gan").

So alert voi TRUNG BINH cac tien le cung nhan thang trong lan tra cuu do (cac lang gieng trong 5-NN mang nhan l*):

    | ID | Feature | phi alert | phi tien le | x alert | x tien le | contribution: alert vs tien le | value: alert vs tien le |

Hai cot cuoi do CODE tinh (ban v8, 2026-12-08), VLM khong phai tu so sanh so:
  - contribution: "higher" / "lower" / "similar" theo delta phi = phi_alert - phi_ref
    (similar khi |delta| < max(PHI_ABS, PHI_REL * max(|phi_alert|, |phi_ref|))).
  - value: cot lien tuc -> "same" (lech tuong doi <= X_SAME), "close" (<= X_CLOSE), con lai "higher"/"lower";
    cot roi rac (cong, giao thuc, co, Init Win) -> "same" (moi tien le bang alert), "same in k/n", "different";
    dong khong co gia tri tho (ae_*) -> "n/a".

Chon dong: moi nhom duoc xep "similarity" (gia tri same/close, hoac same in k/n voi k/n >= 1/2; nhom khong co x thi
theo contribution similar) hoac "difference". Lay toi da N_DIFF dong difference co |delta phi| lon nhat, roi toi da
N_SIM dong similarity co |phi_alert| + |phi_ref| lon nhat; dong difference dung truoc. 16 chieu ae_latent gop thanh
1 dong (SHAP cong tinh nen phi nhom = tong phi). x tien le: cot lien tuc -> trung binh; cot roi rac -> cac gia tri
kem so lan, vd "80 (3/4), 443 (1/4)". Danh sach cot roi rac lay tu KB (index.json). x lay tu R (retrieval/store.py).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

LATENT = "ae_latent"
N_DIFF, N_SIM = 5, 3
PHI_ABS, PHI_REL = 0.1, 0.1
X_SAME, X_CLOSE = 0.05, 0.25


def _groups(names):
    """[(ten dong, [chi so chieu])]: moi feature mot dong, rieng ae_latent_* gop lam mot."""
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
    """(nhan so sanh, ti le tien le bang alert hoac None). vals: gia tri tho cua cac tien le."""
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
    """Bang C cho mot alert. x_q: {ten cot: gia tri tho} cua alert."""
    if store.x is None:
        raise ValueError("tap R chua co gia tri tho (x__): chay reference_set.py --add-raw")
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
