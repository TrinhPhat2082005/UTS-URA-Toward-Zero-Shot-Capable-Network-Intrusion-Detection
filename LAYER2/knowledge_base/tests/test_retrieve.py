"""Selection rules of knowledge_base/retrieve.py on made-up flows.

  python test_retrieve.py      or      python -m pytest LAYER2/knowledge_base/tests
"""
import hashlib
import re
import sys
from pathlib import Path

import yaml

KB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KB_DIR.parent))

from knowledge_base.retrieve import KnowledgeBase  # noqa: E402

KB = KnowledgeBase()
WEB = {"Protocol": 6, "Dst Port": 80}


def parts(sel, *names):
    return [p for p in sel.passages if p["part"] in names]


# --- label -> technique ------------------------------------------------------------------------------------------------
def test_techniques_follow_the_mapping_file():
    adapter = yaml.safe_load((KB_DIR / "mapping/adapters/cicids2018_corrected.yaml").read_text(encoding="utf-8"))
    assert set(adapter["labels"]) == set(KB.labels)
    for label, row in adapter["labels"].items():
        assert KB.labels[label]["techniques"] == [e["sub_technique"] or e["technique"] for e in row["entries"]], label
    assert KB.labels["Botnet Ares"]["techniques"] == ["T1583.005", "T1113"]


def test_every_label_has_its_passages():
    for label, info in KB.labels.items():
        assert info["m_pid"] in KB.passages
        for t in info["techniques"]:
            assert f"B-{t}" in KB.passages and (f"B-DET-{t}" in KB.passages) == info["detection"][t]
            assert all(f"B-{c}" in KB.passages for c in info["capec"][t])


def test_only_one_label_is_an_analyst_assignment():
    kinds = {label: v["provenance_kind"] for label, v in KB.labels.items()}
    label = "Infiltration - Communication Victim Attacker"
    assert [k for k, v in kinds.items() if v != "published"] == [label]
    m = parts(KB.select(label, False, ["Flow Duration"], WEB), "M")
    assert len(m) == 1 and m[0]["text"].endswith("Source of this mapping: analyst assignment.")


# --- alerts with and without a close precedent -------------------------------------------------------------------------
def test_known_alert_gets_mapping_background_and_mitigations():
    s = KB.select("Web Attack - SQL", False, ["Dst Port"], WEB)
    assert s.pids()[:3] == ["M-cicids2018_corrected-Web_Attack_-_SQL", "B-T1190", "B-DET-T1190"]
    assert s.techniques == ["T1190"] and {p["role"] for p in parts(s, "M", "B")} == {"attack_type_background"}
    assert [p["pid"] for p in parts(s, "G")] == [m["pid"] for m in s.mitigations] != []
    assert all(m["pid"].startswith("G-T1190-") for m in s.mitigations)


def test_flagged_alert_gets_no_mapping_and_no_mitigations():
    s = KB.select("DoS Hulk", True, ["Dst Port"], WEB, contrast_features=["Flow Duration", "ae_latent"])
    assert not parts(s, "M", "G") and s.mitigations == [] and s.techniques == []
    assert {p["role"] for p in parts(s, "B")} == {"nearest_background"}
    assert "H1-DN-Flow_Duration" in s.pids() and "H1-ae_latent" in s.pids(), "rows of the contrast table are defined"
    assert "H1-DN-Flow_Duration" not in KB.select("DoS Hulk", False, ["Dst Port"], WEB, ["Flow Duration"]).pids()


def test_capec_mitigations_belong_to_linked_patterns():
    linked = {(t, c) for v in KB.labels.values() for t, cs in v["capec"].items() for c in cs}
    for p in KB.passages.values():
        if p["part"] == "G" and p["keys"]["source"] == "capec":
            assert (p["keys"]["technique"], p["keys"]["mitigation"].split("#")[0]) in linked, p["pid"]


# --- features ----------------------------------------------------------------------------------------------------------
def test_latent_dimensions_share_one_definition():
    pids = KB.select("Botnet Ares", False, ["ae_latent_3", "ae_latent_7", "ae_recon_error"], WEB).pids()
    assert pids.count("H1-ae_latent") == 1 and "H1-ae_recon_error" in pids


def test_directional_feature_adds_the_direction_passage():
    assert "H1-DN-DIRECTION" in KB.select("DoS Hulk", False, ["FWD Init Win Bytes"], WEB).pids()
    assert "H1-DN-DIRECTION" not in KB.select("DoS Hulk", False, ["Flow Duration"], WEB).pids()


def test_definitions_follow_the_distrinet_code():
    assert "not counting the flow's first packet" in KB.passages["H1-DN-Fwd_RST_Flags"]["text"]
    for col in ("Total_Length_of_Fwd_Packet", "Packet_Length_Mean", "Fwd_Act_Data_Pkts"):
        assert "payload" in KB.passages[f"H1-DN-{col}"]["text"], col


# --- protocol, port, TCP flags -----------------------------------------------------------------------------------------
def test_port_passage_comes_with_its_caveat():
    pids = KB.select("Web Attack - SQL", False, ["Dst Port"], WEB).pids()
    assert pids[pids.index("H2-PORT-80") + 1] == "H2-PORT-NOTE"


def test_unregistered_port_is_reported_as_missing():
    s = KB.select("Web Attack - SQL", False, ["Dst Port"], {"Protocol": 6, "Dst Port": 65535})
    assert [m["pid"] for m in s.missing] == ["H2-PORT-65535"] and "H2-PORT-NOTE" not in s.pids()


def test_protocol_passage_only_for_protocols_of_the_extractor():
    for proto, want in ((1, ["H2-PROTO-1"]), (6, ["H2-PROTO-6"]), (17, ["H2-PROTO-17"]), (0, [])):
        pids = KB.select("DoS Hulk", False, ["Flow Duration"], {"Protocol": proto, "Dst Port": 80}).pids()
        assert [p for p in pids if p.startswith("H2-PROTO-")] == want


def test_flag_column_adds_the_flag_definition():
    pids = KB.select("DoS Hulk", False, ["SYN Flag Count", "ECE Flag Count"], WEB).pids()
    assert {"H2-FLAG-SYN", "H2-FLAG-ECE", "H2-FLAG-ECN-SETUP"} <= set(pids)


# --- errors and integrity ----------------------------------------------------------------------------------------------
def test_non_finite_raw_values():
    s = KB.select("DoS Hulk", False, ["Flow Duration"], {"Protocol": float("nan"), "Dst Port": float("inf")})
    assert not any(p.startswith(("H2-PROTO-", "H2-PORT-")) for p in s.pids())


def test_unknown_feature_raises():
    try:
        KB.select("DoS Hulk", False, ["no_such_feature"], WEB)
    except KeyError:
        return
    raise AssertionError("a feature without a definition must raise KeyError")


def test_no_percentages_in_written_definitions():
    for p in KB.passages.values():
        if p["kind"] == "defined" or p["notes"]:
            assert not re.search(r"\d\s*%", KB._text(p)), p["pid"]


def test_index_belongs_to_the_passages_file():
    assert KB.index["kb_sha256"] == hashlib.sha256((KB_DIR / "store/passages.jsonl").read_bytes()).hexdigest()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("  ok", t.__name__)
    print(f"{len(tests)} tests passed")
