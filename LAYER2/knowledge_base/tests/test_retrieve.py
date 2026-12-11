"""
Kiem luat chon doan cua knowledge_base/retrieve.py tren cac flow GIA LAP (khong dung du lieu that).

    python -m pytest LAYER2/knowledge_base/tests -q
    python LAYER2/knowledge_base/tests/test_retrieve.py        # chay khong can pytest
"""
import hashlib
import re
import sys
import warnings
from pathlib import Path

import yaml

LAYER2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAYER2))

from knowledge_base.retrieve import KnowledgeBase  # noqa: E402

KB_DIR = LAYER2 / "knowledge_base"
KB = KnowledgeBase()
TCP_WEB = {"Protocol": 6, "Dst Port": 80, "TotLen Fwd Pkts": 120, "TotLen Bwd Pkts": 900,
           "Init Fwd Win Byts": 8192, "Init Bwd Win Byts": 26883, "Flow Duration": 5000, "PSH Flag Cnt": 1}


def _table():
    return yaml.safe_load((KB_DIR / "mapping" / "borisenko2022_table2.yaml").read_text(encoding="utf-8"))


# --- khoa nhan -> technique (Borisenko 2022, Table II) ------------------------------------------
def test_index_follows_borisenko_table():
    for label, row in _table()["labels"].items():
        want = [e["sub_technique"] or e["technique"] for e in row["entries"]]
        assert KB.index["labels"][label]["techniques"] == want, label
    assert KB.index["labels"]["Infiltration"]["techniques"] == ["T1204.002", "T1046"]
    assert KB.index["labels"]["Bot"]["techniques"] == ["T1583.005", "T1113"]
    assert KB.index["labels"]["DDOS_attack_LOIC_UDP"]["techniques"] == ["T1499.002"]


def test_every_label_has_mapping_and_technique_passages():
    for label, info in KB.index["labels"].items():
        assert f"M-{label}" in KB.passages
        for t in info["techniques"]:
            assert f"B-{t}" in KB.passages
            assert (f"B-DET-{t}" in KB.passages) == info["detection"][t]
            assert all(f"B-{c}" in KB.passages for c in info["capec"][t])


def test_label_passages_and_mitigations():
    s = KB.select("SQL_Injection", False, ["Fwd Seg Size Min", "Dst Port"], TCP_WEB)
    assert s.pids()[:3] == ["M-SQL_Injection", "B-T1190", "B-DET-T1190"]
    assert s.techniques == ["T1190"]
    assert all(p["role"] == "attack_type_background" for p in s.passages if p["part"] in ("M", "B"))
    assert "Borisenko et al. (2022), Table II" in s.passages[0]["text"]
    assert s.mitigations and all(m["pid"].startswith("G-T1190-") for m in s.mitigations)
    g = [p for p in s.passages if p["part"] == "G"]
    assert [p["pid"] for p in g] == [m["pid"] for m in s.mitigations], "G la ung vien gui VLM, cung danh sach cham"
    assert all(p["role"] == "mitigation_option" for p in g)


def test_g_from_attack_mitigates_and_linked_capec():
    s = KB.select("DoS_attacks_Slowloris", False, ["Flow Duration"], TCP_WEB)
    pids = [m["pid"] for m in s.mitigations]
    assert "G-T1499.002-M1037" in pids, "ATT&CK mitigates"
    capec = [p for p in pids if "-CAPEC-" in p]
    assert len(capec) == 10 and "G-T1499.002-CAPEC-469-1" in capec
    assert "waiting period" in KB.passages["G-T1499.002-CAPEC-469-1"]["text"]
    assert KB.passages["G-T1499.002-CAPEC-469-1"]["kind"] == "verbatim"
    # moi G CAPEC thuoc mot muc CAPEC ma CAPEC tu lien ket toi technique (index.labels[..]["capec"])
    linked = {(t, c) for v in KB.index["labels"].values() for t, cs in v["capec"].items() for c in cs}
    for p in KB.passages.values():
        if p["part"] == "G" and p["keys"]["source"] == "capec":
            assert (p["keys"]["technique"], p["keys"]["mitigation"].split("#")[0]) in linked, p["pid"]
    # nhan dung chung technique -> cung danh sach ung vien (ghi nhan cho phan danh gia)
    assert pids == [m["pid"] for m in KB.select("DDOS_attack_LOIC_UDP", False, [], TCP_WEB).mitigations]


def test_two_technique_label_gets_both():
    s = KB.select("Infiltration", False, ["Dst Port"], TCP_WEB)
    for pid in ("M-Infiltration", "B-T1204.002", "B-T1046", "B-DET-T1046", "B-CAPEC-300"):
        assert pid in s.pids(), pid
    assert {m["pid"].split("-")[1] for m in s.mitigations} <= {"T1204.002", "T1046"}


def test_flagged_alert_background_of_precedent():
    # ban v8: khi bat co khong co M / G, B la nen cua tien le gan nhat voi ID that (prompt cam gan cho alert)
    s = KB.select("DoS_attacks_Hulk", True, ["Fwd Seg Size Min"], TCP_WEB, contrast_features=["Flow Duration"])
    assert "M-DoS_attacks_Hulk" not in s.pids() and s.techniques == []
    assert all(p["role"] == "nearest_background" for p in s.passages if p["part"] == "B")
    assert "H1-Flow_Duration" in s.pids()
    assert s.mitigations == [] and not any(p["part"] == "G" for p in s.passages)
    b = [p for p in s.passages if p["part"] == "B"]
    assert len(b) >= 2 and all(p["cite"] == p["pid"] for p in b)


def test_protocol_a_excludes_held_out_label():
    s = KB.select("Infiltration", False, ["Dst Port"], TCP_WEB, exclude_labels=["Infiltration"])
    assert not any(p["part"] in ("M", "B") for p in s.passages) and s.mitigations == []


# --- H1 -------------------------------------------------------------------------------------------
def test_replaced_columns_drop_readme_definition():
    readme = {f["csv"]: f["definition"] for f in yaml.safe_load(
        (KB_DIR / "definitions" / "feature_names.yaml").read_text(encoding="utf-8")) if f["readme"]}
    replaced = [p for p in KB.passages.values() if p["part"] == "H1" and p["kind"] == "defined"
                and p["keys"]["feature"] in readme]
    assert len(replaced) >= 20
    for p in replaced:
        col = p["keys"]["feature"]
        assert readme[col].rstrip(".") not in KB._text(p), col
    rst = KB._text(KB.passages["H1-RST_Flag_Cnt"])
    assert "ECE flag" in rst and "Number of packets with RST" not in rst


def test_ae_features_have_generic_definitions():
    s = KB.select("Bot", False, ["ae_latent_3", "ae_latent_7", "ae_recon_error"], TCP_WEB)
    assert s.pids().count("H1-ae_latent") == 1 and "H1-ae_recon_error" in s.pids()
    assert "mean squared error" in KB.passages["H1-ae_recon_error"]["text"]
    assert "bottleneck (latent) output" in KB.passages["H1-ae_latent"]["text"]
    for pid in ("H1-ae_latent", "H1-ae_recon_error"):
        assert KB.passages[pid]["text"].startswith("Additional input feature of the Layer 1 model"), pid


def test_contrast_latent_row_maps_to_latent_passage():
    s = KB.select("DoS_attacks_Hulk", True, ["Fwd Seg Size Min"], TCP_WEB, contrast_features=["ae_latent"])
    assert "H1-ae_latent" in s.pids() and not s.missing


# --- H2 -------------------------------------------------------------------------------------------
def test_every_iana_registered_port_has_passage_and_note():
    ports = [p for p in KB.passages.values() if p["pid"].startswith("H2-PORT-") and p["pid"] != "H2-PORT-NOTE"]
    assert len(ports) > 5000, "moi cong co dang ky IANA (khong chon loc)"
    s = KB.select("SQL_Injection", False, ["Dst Port"], TCP_WEB)
    i = s.pids().index("H2-PORT-80")
    assert s.pids()[i + 1] == "H2-PORT-NOTE" and "does not mean" in s.passages[i + 1]["text"]


def test_unregistered_port_is_quiet_missing():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = KB.select("SQL_Injection", False, ["Dst Port"], dict(TCP_WEB, **{"Dst Port": 65535}))
    assert any(m["pid"] == "H2-PORT-65535" for m in s.missing)
    assert "H2-PORT-NOTE" not in s.pids()
    assert not any("H2-PORT" in str(x.message) for x in w)


def test_flag_column_maps_to_flag_it_actually_holds():
    s = KB.select("DoS_attacks_Hulk", False, ["SYN Flag Cnt", "RST Flag Cnt"], TCP_WEB)
    assert "H2-FLAG-PSH" in s.pids(), "cot 'SYN Flag Cnt' chua co PSH (ma nguon 2018)"
    assert "H2-FLAG-SYN" not in s.pids()
    assert "H2-FLAG-ECE" in s.pids() and "H2-FLAG-ECN-SETUP" in s.pids()


# --- H3 -------------------------------------------------------------------------------------------
def test_zero_payload_adds_caveat():
    x = dict(TCP_WEB, **{"TotLen Fwd Pkts": 0, "TotLen Bwd Pkts": 0})
    assert "H3-NOPAYLOAD" in KB.select("SQL_Injection", False, ["Fwd Seg Size Min"], x).pids()
    assert "H3-NOPAYLOAD" not in KB.select("SQL_Injection", False, ["Fwd Seg Size Min"], TCP_WEB).pids()


def test_udp_flow():
    x = {"Protocol": 17, "Dst Port": 53, "TotLen Fwd Pkts": 10, "TotLen Bwd Pkts": 0,
         "Init Fwd Win Byts": -1, "Init Bwd Win Byts": -1, "Flow Duration": 119_999_000}
    s = KB.select("DDOS_attack_LOIC_UDP", False, ["Init Fwd Win Byts"], x)
    for pid in ("H2-PROTO-17", "H2-PORT-53", "H3-UDP", "H3-NOWIN", "H3-TIMEOUT", "B-T1499.002"):
        assert pid in s.pids(), pid


def test_protocol_passage_only_for_extractor_values():
    assert "H2-PROTO-0" not in KB.passages, "0 cua bo trich xuat khong phai so IANA 0 (HOPOPT)"
    assert KB.index["protocol_iana_values"] == [6, 17]
    s = KB.select("SQL_Injection", False, ["Fwd Seg Size Min"], dict(TCP_WEB, Protocol=0))
    assert not any(p.startswith("H2-PROTO-") for p in s.pids()) and not s.missing
    dn = KnowledgeBase(profile="cicids2018_corrected")
    assert dn.index["profiles"]["cicids2018_corrected"]["protocol_iana_values"] == [1, 6, 17]
    for proto, want in ((1, "H2-PROTO-1"), (6, "H2-PROTO-6"), (17, "H2-PROTO-17"), (0, None)):
        pids = dn.select("DoS Hulk", False, ["Flow Duration"], {"Protocol": proto, "Dst Port": 80}).pids()
        got = [p for p in pids if p.startswith("H2-PROTO-")]
        assert got == ([want] if want else []), (proto, got)
    t = KB.passages["H2-PROTO-17"]["text"]
    assert t.startswith("IANA Protocol Numbers registry: decimal 17, keyword UDP"), t
    assert len(KB.passages["H2-PROTO-17"]["support"]) == 1, "chi dong IANA, khong trich ma bo trich xuat"


def test_analyst_mapping_states_source_only():
    dn = KnowledgeBase(profile="cicids2018_corrected")
    s = dn.select("Infiltration - Communication Victim Attacker", False, ["Flow Duration"], {"Protocol": 6, "Dst Port": 80})
    m = [p for p in s.passages if p["part"] == "M"]
    assert len(m) == 1 and m[0]["text"].endswith("Source of this mapping: analyst assignment."), m
    kinds = [v["provenance_kind"] for v in dn.labels.values()]
    assert kinds.count("analyst") == 1 and kinds.count("published") == len(kinds) - 1


def test_profile_direction_and_payload_definitions_from_fork_code():
    dn = KnowledgeBase(profile="cicids2018_corrected")
    pids = dn.select("DoS Hulk", False, ["FWD Init Win Bytes"], {"Protocol": 6, "Dst Port": 80}).pids()
    assert "H1-DN-DIRECTION" in pids and "H1-DIRECTION" not in pids, pids
    assert "H1-DIRECTION" in KB.select("DoS_attacks_Hulk", False, ["Init Fwd Win Byts"], TCP_WEB).pids()
    p = dn.passages
    assert "keeps the earlier flow's source and destination" in p["H1-DN-DIRECTION"]["text"]
    assert "first packet is backward" in p["H1-DN-FWD_Init_Win_Bytes"]["text"]
    assert "not counting the flow's first packet" in p["H1-DN-Fwd_RST_Flags"]["text"]
    for col in ("Total_Length_of_Fwd_Packet", "Fwd_Packet_Length_Max", "Packet_Length_Mean", "Average_Packet_Size",
                "Fwd_Act_Data_Pkts", "Flow_Bytes_per_s"):
        assert p[f"H1-DN-{col}"]["kind"] == "defined" and "payload" in p[f"H1-DN-{col}"]["text"], col


def test_non_syn_tcp_first_packet_adds_winscale():
    assert KB.index["flag_column_holds"]["PSH Flag Cnt"] == "SYN"
    s = KB.select("DoS_attacks_Hulk", False, ["Init Fwd Win Byts"], dict(TCP_WEB, **{"PSH Flag Cnt": 0}))
    assert "H3-WINSCALE" in s.pids()
    s = KB.select("DoS_attacks_Hulk", False, ["Init Fwd Win Byts"], dict(TCP_WEB, **{"PSH Flag Cnt": 1}))
    assert "H3-WINSCALE" not in s.pids()


# --- loi va tinh toan ven --------------------------------------------------------------------------
def test_nan_inf_raw_values_do_not_crash():
    x = dict(TCP_WEB, **{"Protocol": float("nan"), "Dst Port": float("inf"), "TotLen Fwd Pkts": float("inf")})
    s = KB.select("SQL_Injection", False, ["Fwd Seg Size Min"], x)
    assert not any(p.startswith(("H2-PROTO-", "H2-PORT-")) for p in s.pids())
    assert "H3-NOPAYLOAD" not in s.pids(), "Inf khong duoc lam dieu kien dung"


def test_missing_passage_is_reported():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = KB.select("SQL_Injection", False, ["no_such_feature"], TCP_WEB)
    assert {"pid": "H1-no_such_feature", "reason": "top-|phi| feature"} in s.missing
    assert any("H1-no_such_feature" in str(x.message) for x in w)
    try:
        KnowledgeBase(strict=True).select("SQL_Injection", False, ["no_such_feature"], TCP_WEB)
        raise AssertionError("strict=True phai raise")
    except KeyError:
        pass


def test_no_percent_in_defined_text():
    for p in KB.passages.values():
        if p["kind"] == "defined" or p["notes"]:
            assert not re.findall(r"\d+(?:[.,]\d+)?\s*%", KB._text(p)), p["pid"]


def test_no_dataset_numbers_or_author_decisions_in_support():
    for p in KB.passages.values():
        for e in p["support"] + [s for n in p["notes"] for s in n["support"]]:
            assert set(e) <= {"src", "locator", "quote"}, (p["pid"], e)


def test_index_matches_passages_file():
    sha = hashlib.sha256((KB_DIR / "store" / "passages.jsonl").read_bytes()).hexdigest()
    assert KB.index["kb_sha256"] == sha, "index.json cu: chay lai build_kb.py"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("  ok", t.__name__)
    print(f"{len(tests)} test qua")
