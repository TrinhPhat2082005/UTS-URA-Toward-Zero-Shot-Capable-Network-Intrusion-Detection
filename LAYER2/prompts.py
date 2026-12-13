"""
Prompt and parser of the incident report.

The VLM writes four sections: 1 SUMMARY, 2 WHY THE ALERT, 3 ATTACK ANALYSIS, 4 RECOMMENDED RESPONSE. The label, the novelty
flag and the techniques are decided before the VLM is called; the VLM explains, analyses and recommends.

  SYSTEM  role; the four kinds of material (facts, definitions, background, suggestions) and how to treat each; how to
          read the SHAP waterfall; citation rule; rule for flagged alerts
  USER    IMAGES -> FLOW RECORD [X] with strong deviations [A] -> REFERENCE LOOKUP (with table C when flagged)
          -> DEFINITIONS -> CAVEATS -> BACKGROUND -> SUGGESTED MITIGATIONS (unflagged only) -> REPORT FORMAT

  flag off  the summary names the reference label and its technique, the analysis checks the evidence against the
            technique and the closest CAPEC pattern, the response chooses among the mitigation candidates [K:G-..]
  flag on   the nearest precedents are a point of comparison, never a classification; the analysis goes through the
            similarities and differences of table C; the response lists investigation steps and no mitigation

Citations: [I1]..[I5] images, [X] flow record, [A1].. strong deviations, [C1].. rows of table C, [K:<id>] passages.
"""
from __future__ import annotations

import math
import re

from config import KB_PARTS

IMAGES = (
    ("I1", "SHAP waterfall of Layer 1. Each row is one feature; the number on its bar is the feature's contribution "
           "to the attack score in log-odds (red, positive: towards attack; blue, negative: towards benign). The grey "
           "number left of each feature name is the scaled value the model receives, not the raw value; raw values "
           "are in [X]. The title gives p_attack; the axis runs from the model's average score E[f(X)] to this "
           "flow's score f(x)."),
    ("I2", "Packet length profile (forward vs backward, min / mean / max, bytes)"),
    ("I3", "TCP flags: number of packets of the flow carrying each flag"),
    ("I4", "Inter-arrival timing by direction (microseconds, mean and standard deviation)"),
    ("I5", "Directional balance of packets and bytes (forward vs backward)"),
)

# --------------------------------------------------------------------------------------------------
# System prompt
# --------------------------------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are a Tier-3 SOC analyst writing the forensic report for one network intrusion alert. The report explains
why Layer 1 raised the alert, analyses the attack and recommends what to do next.

Write the entire report in English only. Do not use any other language or script.

The task gives four kinds of material. Treat each kind as stated:
- FACTS about this alert: the images [I1]-[I5], the flow record [X], strong deviations from benign traffic
  [A1], [A2], ... (when given), the reference lookup and the rows of table C [C1], [C2], ... (when given).
  They are true for this alert.
- DEFINITIONS [K:H1-..], [K:H2-..]: the meaning of each feature, protocol, port and TCP flag for the extractor
  that produced this data. Use these meanings exactly, even where a feature name suggests something else.
- BACKGROUND [K:M-..], [K:B-..]: the ATT&CK mapping, ATT&CK techniques, detection analytics and CAPEC attack
  patterns. They describe a type of attack in general, not this alert, and may not fit it.
- SUGGESTIONS [K:G-..]: possible mitigations of a technique. They are optional; use only those that the
  evidence of this alert supports.

Reading the SHAP waterfall [I1]: the number on each bar is the feature's contribution to the attack score in
log-odds. A positive (red) contribution pushes towards attack, a negative (blue) one towards benign. A
contribution is not the feature's value; take raw values from [X]. ae_recon_error is the autoencoder's
reconstruction error and can only raise the attack score as it grows, so a positive contribution means the
error is above its typical level (the autoencoder finds the flow hard to reconstruct) and a negative one means
it is below. ae_latent_* are internal autoencoder coordinates with no direct traffic meaning.

Every statement of fact must end with the identifiers of what supports it, in square brackets, for example
[I1][X][K:H1-..] or [I3]. Cite only identifiers that appear in the task. If a detail is not in the material,
write "not available" instead of inventing it. Where the evidence and a background passage disagree, say so
and cite both, rather than making them agree.

When the alert carries the novelty flag, the nearest known type is a point of comparison, not a
classification. Refer to it only as "the nearest precedents (<type>)". Never write that this alert is, or is
likely to be, that type or any other named attack, technique or tactic.

Use the exact section headings given in the task. Do not add, omit or reorder sections.\
"""

# --------------------------------------------------------------------------------------------------
# Flagged alerts: notice
# --------------------------------------------------------------------------------------------------
FLAGGED_NOTICE = """\
NOVELTY FLAG: this alert is unusual with respect to the reference set of known attack flows.
Its mean distance to its {k} nearest reference flows (s = {novelty:.4f}) is above the threshold
(tau = {tau:.4f}) that {pct:.0f}% of known alerts fall under. The reference set holds no close
precedent; this does not establish that the attack type is new.
Nearest known type (a point of comparison, not a classification of this alert): {label} ({n} of the {k_vote}
nearest precedents).\
"""

# --------------------------------------------------------------------------------------------------
# Knowledge blocks: DEFINITIONS / CAVEATS / BACKGROUND (four parts) / SUGGESTED MITIGATIONS
# --------------------------------------------------------------------------------------------------
DEFINITIONS_HEAD = ("### DEFINITIONS\nMeaning of the features, protocol, port and TCP flags in this task, for the CICFlowMeter "
                    "version that produced this data. Use these meanings exactly.")
CAVEATS_HEAD = "### CAVEATS\nLimits of what a flow record can show."
BACKGROUND_HEAD_KNOWN = ("### BACKGROUND\nBackground on {label}, the label of this alert's close precedents. It "
                         "describes that type of attack in general, not this alert, and may not fit it.")
BACKGROUND_HEAD_FLAGGED = ("### BACKGROUND\nBackground on {label}, the attack type of this alert's nearest "
                           "precedents, for comparison only. It describes that type of attack in general, not this "
                           "alert. Do not attribute its techniques or patterns to this alert.")
SUB_MAPPING = "#### mapping\nThe ATT&CK technique(s) that the mapping table assigns to {label}."
SUB_TECHNIQUE = "#### technique\nATT&CK description of the technique(s) of {label}."
SUB_DETECTION = ("#### detection\nATT&CK analytics that detect this technique from network data. They say what "
                 "defenders look for; they do not show that it happened here.")
SUB_PATTERNS_KNOWN = (
    "#### attack_patterns\nCAPEC attack patterns: documented ways in which attacks of this technique have been "
    "carried out. They describe earlier attacks of this kind, not this alert. Choose the ONE pattern whose "
    "description best matches the evidence of this alert and build the attack analysis on it. If only one pattern "
    "is given, judge how well it matches; if none matches, say so.")
SUB_PATTERNS_FLAGGED = (
    "#### attack_patterns\nCAPEC attack patterns: documented ways in which attacks of {label} have been carried "
    "out. They describe earlier attacks of that kind, not this alert. Choose the ONE pattern whose description is "
    "closest to the evidence of this alert and compare the alert with it; this is a comparison, not a "
    "classification.")
MITIGATIONS_HEAD = (
    "### SUGGESTED MITIGATIONS\nBelow are some possible mitigations for the technique(s) of {label}, from ATT&CK and "
    "CAPEC. They address the technique in general, not this flow, and a flow record may not show the behaviour a "
    "mitigation targets. Choose only those that the evidence of this alert supports, or state that none applies.")

# --------------------------------------------------------------------------------------------------
# Report format
# --------------------------------------------------------------------------------------------------
_WHY = """\
## 2. WHY THE ALERT
Bullets, starting with the largest contributions in [I1]. Each bullet takes one feature or observation, gives its
contribution and direction from [I1] and its raw value from [X]{anom_hint}, and states what it means for this flow
using its definition [K:H1-..]. For protocol and port cite [K:H2-..]; for TCP flags cite [I3], and the flag's
definition [K:H2-FLAG-..] when it is given."""

_SCHEMA_KNOWN = """\
The report explains the alert, analyses the attack and recommends a response. Produce it in exactly this form.

## 1. SUMMARY
Two or three sentences: what Layer 1 detected in this flow; that the reference set holds close precedents
labelled {label}{tech_hint}; and whether the evidence is consistent with that label.

{why}

## 3. ATTACK ANALYSIS
{analysis}

## 4. RECOMMENDED RESPONSE
{mitig}
Then one or two sentences on the limits of the evidence and what the analyst should check next{caveat_hint}.\
"""

_SCHEMA_FLAGGED = """\
The reference set holds no close precedent for this alert, so no attack type, technique or mitigation is
assigned to it. Its nearest precedents are {label}; the report compares the alert with them and recommends how to
investigate it. Produce it in exactly this form.

## 1. SUMMARY
Two or three sentences: what Layer 1 detected in this flow; that the reference set holds no close precedent, so
no attack type is assigned; that its nearest precedents are {label}; and, in one clause each, the main way it
resembles them and the main way it departs from them.

{why}

## 3. ATTACK ANALYSIS
{analysis}

## 4. RECOMMENDED RESPONSE
Bullets: two or three investigation steps for the analyst, each tied to a similarity or difference above [C..] or
to the evidence [X], [I..], with citations. Do not propose a mitigation. Then one or two sentences on the limits of
the evidence{caveat_hint}.\
"""


def _fmt(v, nd=6):
    if v is None:
        return "not available"
    if isinstance(v, str):
        return v
    return f"{v:.{nd}g}"


def _num(v):
    """Number as shown to the VLM, without scientific notation (6.6e+06 -> 6602570)."""
    return f"{v:.0f}" if abs(v) >= 1e5 else f"{v:.6g}"


def _json_val(v):
    if v is None:
        return "null"
    if isinstance(v, str):
        return f'"{v}"'
    if not math.isfinite(v):
        return f'"{v}"'
    return _num(v)


def render_flagged_notice(lookup, k_vote=5, quantile=0.95):
    return FLAGGED_NOTICE.format(k=len(lookup["neighbours"]), novelty=lookup["novelty"], tau=lookup["tau_zd"],
                                 pct=100 * quantile, label=lookup["label"], n=lookup["n_winners"], k_vote=k_vote)


def render_contrast_table(table):
    """Table C (evidence/contrast.py) as markdown, one ID per row."""
    def num(v):
        return "-" if v is None else (v if isinstance(v, str) else _num(v))
    n, lab = table["n_precedents"], table["label"]
    lines = [f"Table C: this alert vs the mean of its {n} nearest {lab} precedents. phi = SHAP contribution in "
             "log-odds; x = raw flow value. The columns contribution and value compare the alert with the "
             "precedents; they are computed, not estimated. The column kind marks each row as a difference or a similarity "
             "(similarity: the values are the same or close; for autoencoder rows, the contributions are similar).",
             "| ID | Feature | phi alert | phi precedents | x alert | x precedents | contribution: alert vs "
             "precedents | value: alert vs precedents | kind |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in table["rows"]:
        lines.append(f"| {r['id']} | {r['feature']} | {r['phi_alert']:+.3f} | {r['phi_ref']:+.3f} | "
                     f"{num(r['x_alert'])} | {num(r['x_ref'])} | {r.get('cmp_phi', '-')} | {r.get('cmp_x', '-')} | "
                     f"{r.get('kind', '-')} |")
    return "\n".join(lines)


def render_flow_record(ev):
    """[X]: p(x) and the raw values, as JSON with the unit in the key."""
    rec = ev.get("flow_record") or []

    def key(f):        # no unit when the name already states it ("Bwd Init Win Bytes", "Flow Bytes/s")
        u = f.get("unit")
        return f'{f["name"]} ({u})' if u and u.split("/")[0].split()[0] not in f["name"].lower() else f["name"]
    items = [f'  "{key(f)}": {_json_val(f["raw_value"])}' for f in rec]
    return (f"Layer 1 attack probability p(x) = {ev['p']:.4f} (alert threshold {ev['tau_alpha']:.4f}).\n"
            "Raw values of this flow for the traffic features shown in [I1], with its protocol and destination port "
            "(units in brackets):\n{\n" + ",\n".join(items) + "\n}")


def _body(sel, contexts, cites):
    out = []
    for p in sel:
        out.append(f"[K:{p['cite']}] {p['title']}\n{p['text']}")
        cites.append(f"K:{p['cite']}")
        contexts.append({"id": f"K:{p['cite']}", "kind": f"kb_{p['part']}", "text": p["text"]})
    return "\n\n".join(out)


def _kb_blocks(ps, label, flagged, contexts, cites):
    """Knowledge blocks in prompt order. Returns (texts, whether a CAPEC pattern is among them)."""
    defs = [p for p in ps if p["role"] == "definition"]
    cav = [p for p in ps if p["role"] == "caveat"]
    bg = [p for p in ps if p["role"] in ("attack_type_background", "nearest_background")]
    mit = [p for p in ps if p["role"] == "mitigation_option"]
    blocks = []
    if defs:
        blocks.append(DEFINITIONS_HEAD + "\n\n" + _body(defs, contexts, cites))
    if cav:
        blocks.append(CAVEATS_HEAD + "\n\n" + _body(cav, contexts, cites))
    patterns = [p for p in bg if p["pid"].startswith("B-CAPEC-")]
    if bg:
        subs = []
        for head, sel in ((SUB_MAPPING, [p for p in bg if p["part"] == "M"]),
                          (SUB_TECHNIQUE, [p for p in bg if p["part"] == "B" and not
                                           p["pid"].startswith(("B-DET-", "B-CAPEC-"))]),
                          (SUB_DETECTION, [p for p in bg if p["pid"].startswith("B-DET-")]),
                          (SUB_PATTERNS_FLAGGED if flagged else SUB_PATTERNS_KNOWN, patterns)):
            if sel:
                subs.append(head.format(label=label) + "\n\n" + _body(sel, contexts, cites))
        blocks.append((BACKGROUND_HEAD_FLAGGED if flagged else BACKGROUND_HEAD_KNOWN).format(label=label)
                      + "\n\n" + "\n\n".join(subs))
    if mit and not flagged:
        blocks.append(MITIGATIONS_HEAD.format(label=label) + "\n\n" + _body(mit, contexts, cites))
    return blocks, bool(patterns)


# --------------------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------------------
def build_report_prompt(ev, kb_parts=KB_PARTS):
    """Prompt of one alert (evidence/build.py, alert = True).
    Returns {"system", "user", "contexts": [{"id", "kind", "text"}], "allowed_ids", "flagged", "label"}."""
    look = ev["lookup"]
    flagged, label = bool(look["flagged"]), look["label"]
    images_list = IMAGES
    contexts, allowed = [], [i for i, _ in images_list] + ["X"]

    # --- flow record [X] and strong deviations [A]
    record_text = render_flow_record(ev)
    anom = ev.get("anomalies") or []
    if anom:
        lo, hi = (100 * q for q in ev.get("anomaly_q", (0.001, 0.999)))
        lines = [f"Strong deviations from benign traffic (value outside the {lo:g}-{hi:g} percentile range of the "
                 "benign training flows, on a feature whose SHAP contribution pushes towards attack):"]
        for a in anom:
            pct = hi if a["side"] == "above" else lo
            lines.append(f"[{a['id']}] {a['name']} = {_fmt(a['raw_value'])}, {a['side']} the {pct:g}th percentile "
                         f"of benign training flows ({_fmt(a['bound'])}); SHAP {a['phi']:+.3f}")
        record_text += "\n\n" + "\n".join(lines)
        allowed += [a["id"] for a in anom]
    contexts.append({"id": "X", "kind": "evidence", "text": record_text})

    # --- reference lookup
    if flagged:
        lookup_text = render_flagged_notice(look)
        if ev.get("contrast"):
            table_text = render_contrast_table(ev["contrast"])
            lookup_text += "\n\n" + table_text
            allowed += [r["id"] for r in ev["contrast"]["rows"]]
            contexts.append({"id": "TABLE_C", "kind": "contrast", "text": table_text})
    else:
        n_lab = look["votes"].get(label, 0)
        lookup_text = (f"Nearest reference label: {label} ({n_lab} of the 5 nearest known attack flows). "
                       f"Novelty s = {look['novelty']:.4f}, below the threshold tau = {look['tau_zd']:.4f}: "
                       "the reference set holds close precedents of this alert.")
    contexts.append({"id": "LOOKUP", "kind": "lookup", "text": lookup_text})

    # --- knowledge passages
    cites = []
    ps = [p for p in ev["kb"]["passages"] if p["part"] in kb_parts]
    blocks, has_capec = _kb_blocks(ps, label, flagged, contexts, cites)
    allowed += cites
    has = {c.split("-")[0] for c in cites}       # "K:M", "K:B", "K:H1", "K:G"

    # --- report format
    caveat_hint = " (cite [K:H2-PORT-NOTE] where it applies)" if "K:H2-PORT-NOTE" in cites else ""
    why = _WHY.format(anom_hint=" or [A..]" if anom else "")
    if flagged:
        rows = ["Compare this alert with its nearest precedents ({label}) using table C.",
                "- Similarities: bullets for the rows of kind \"similarity\". Give the value and what the feature "
                "means; where the contributions differ, say so [C..][K:H1-..].",
                "- Differences: bullets for the rows of kind \"difference\", in table order. Give both values (or "
                "both contributions) and say which side is higher [C..]. If table C has no such rows, say that the "
                "alert matches its precedents on every feature in the table."]
        if has_capec:
            rows.append("- Closest attack pattern of {label}: name the one CAPEC pattern [K:B-CAPEC-..] whose "
                        "description is closest to this alert's evidence; say which observations match it and which "
                        "depart from it.")
        elif "K:B" in has:
            rows.append("- Background: one or two bullets on whether these similarities and differences agree with "
                        "the background of {label} [K:B-..].")
        rows.append("- Assessment: one sentence of the form \"The alert resembles its nearest precedents ({label}) "
                    "in ..., but departs from them in ...; the flow record alone cannot show whether it is a variant "
                    "of {label} or a different attack.\"")
        analysis = "\n".join(rows).format(label=label)
        schema = _SCHEMA_FLAGGED.format(label=label, why=why, analysis=analysis, caveat_hint=caveat_hint)
    else:
        bg = [x for x, pre in (("[K:M-..]", "K:M"), ("[K:B-..]", "K:B")) if pre in has]
        bg_ids = ", ".join(bg) if bg else "not available"
        rows = [f"- Technique: one or two bullets on how the evidence fits the ATT&CK technique of {label} as "
                f"described in the background ({bg_ids})."]
        if has_capec:
            rows += ["- Closest attack pattern: name the one CAPEC pattern that best matches the evidence, with its "
                     "ID [K:B-CAPEC-..], and say in one sentence why it was chosen.",
                     "- Then bullets: which observations fit that pattern, and which do not fit it or cannot be "
                     "shown by a flow record."]
        else:
            rows.append("- Then bullets: where the evidence and the background agree, and where they disagree or "
                        "the flow record cannot show it.")
        analysis = "\n".join(rows)
        g_ex = next((c for c in cites if c.startswith("K:G-")), None)
        mitig = ("Bullets: choose among the suggested mitigations [K:G-..] those that the evidence supports, at most "
                 f"four. Each bullet starts with the identifier of the option, for example [{g_ex}], then one "
                 "sentence on why it fits this alert, citing the evidence. If none applies, write one bullet saying "
                 "so and why.") \
            if g_ex else "Mitigations: not available (no mitigation options are given for this label)."
        m_cite = next((c for c in cites if c.startswith("K:M-")), None)
        tech_hint = (f" (name the ATT&CK technique, with its ID, that [{m_cite}] maps this label to)"
                     if m_cite else "")
        schema = _SCHEMA_KNOWN.format(label=label, tech_hint=tech_hint, why=why, analysis=analysis, mitig=mitig,
                                      caveat_hint=caveat_hint)

    head = ("Layer 1 (an XGBoost gate) raised this alert. Its SHAP attribution vector was looked up in a "
            "reference set of known attack flows. Write the forensic report for this alert.")
    images = "### IMAGES\n" + "\n".join(f"[{i}] {d}" for i, d in images_list)
    user = "\n\n".join(s for s in (head, images, "### FLOW RECORD [X]\n" + record_text,
                                   "### REFERENCE LOOKUP\n" + lookup_text, *blocks,
                                   "### REPORT FORMAT\n" + schema) if s)
    return {"system": SYSTEM_PROMPT, "user": user, "contexts": contexts, "allowed_ids": allowed,
            "flagged": flagged, "label": label}


# --------------------------------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------------------------------
_MITRE_RE = re.compile(r"\b(T\d{4}(?:\.\d{3})?)\b")
_BRACKET_RE = re.compile(r"\[([^\[\]\n]{1,200})\]")
_KCITE_RE = re.compile(r"\[\s*K:[^\[\]\n]*\]")
_TOKEN_RE = re.compile(r"^(?:K:\s*[A-Za-z0-9_.\-]+|[IECA]\d{1,2}|X)$")
SECTION_NAMES = {1: "summary", 2: "why_the_alert", 3: "attack_analysis", 4: "recommended_response"}
N_SECTIONS = len(SECTION_NAMES)
_HEAD_RE = re.compile(r"^#{1,4}\s*(\d+)\.", re.MULTILINE)


def _section(text, num):
    """Body of the section headed '## <num>.'."""
    m = re.search(rf"^#{{1,4}}\s*{num}\.\s*[^\n]*\n(.*?)(?=^#{{1,4}}\s*\d+\.|\Z)",
                  text or "", re.MULTILINE | re.DOTALL)
    return m.group(1).strip() if m else ""


def citations(text):
    """Every cited id in order of appearance; several ids may share one bracket, as in [X, K:H1-X]."""
    out = []
    for m in _BRACKET_RE.finditer(text or ""):
        for tok in re.split(r"[,;]", m.group(1)):
            tok = tok.strip()
            if _TOKEN_RE.match(tok):
                out.append(re.sub(r"^K:\s*", "K:", tok))
    return out


# "Mitigations: not available ..." and similar field lines do not count towards citation coverage
_FIELD_RE = re.compile(r"^\s*[-*]?\s*\**\s*(mitigations?|technique|tactic)\s*:", re.IGNORECASE)


def cited_units(text):
    """(sentences, sentences with at least one citation) of a section; field lines and fragments are skipped."""
    n = cited = 0
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or _FIELD_RE.match(line):
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z*(\[])", line):
            if len(re.sub(r"\[[^\]]*\]", "", s).strip(" -*")) < 25:
                continue
            n += 1
            cited += bool(citations(s))
    return n, cited


def parse_report(raw, allowed_ids=None):
    """Machine-readable parts of a report: sections, citations (and those absent from the prompt), citation coverage of
    sections 2-4, mitigations cited in section 4, technique IDs written in the text, and format errors."""
    out = {"sections": {}, "n_sections": 0, "extra_sections": [], "n_units": 0, "n_cited_units": 0,
           "citations": [], "citations_by_section": {}, "mitigations_chosen": [], "unknown_citations": [],
           "technique_ids": [], "parse_error": None}
    if not raw or not raw.strip():
        out["parse_error"] = "empty_output"
        return out

    for i, name in SECTION_NAMES.items():
        s = _section(raw, i)
        if s:
            out["sections"][name] = s
            out["citations_by_section"][name] = citations(s)
            if name != "summary":           # coverage is counted on sections 2-4
                n, c = cited_units(s)
                out["n_units"] += n
                out["n_cited_units"] += c
    out["n_sections"] = len(out["sections"])
    out["extra_sections"] = sorted({int(x) for x in _HEAD_RE.findall(raw)} - set(SECTION_NAMES))
    errs = []
    if out["n_sections"] < N_SECTIONS:
        errs.append(f"only_{out['n_sections']}_sections")
    if out["extra_sections"]:
        errs.append("extra_sections_" + "_".join(map(str, out["extra_sections"])))
    out["parse_error"] = "|".join(errs) or None

    out["citations"] = citations(raw)
    out["technique_ids"] = list(dict.fromkeys(_MITRE_RE.findall(_KCITE_RE.sub(" ", raw))))
    out["mitigations_chosen"] = list(dict.fromkeys(
        c for c in out["citations_by_section"].get("recommended_response", []) if c.startswith("K:G-")))
    if allowed_ids is not None:
        ok = set(allowed_ids)
        out["unknown_citations"] = sorted({c for c in out["citations"] if c not in ok})
    return out
