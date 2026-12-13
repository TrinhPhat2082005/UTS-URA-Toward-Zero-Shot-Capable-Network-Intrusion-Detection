"""Shared helpers of the knowledge-base build: paths, hash-locked sources, text normalization, passage format.

Every statement of the knowledge base rests on quotations {"src": <source id>, "locator": <place>, "quote": <verbatim text>}
that validate.py looks up in the locked source files.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

KB_DIR = Path(__file__).resolve().parents[1]          # LAYER2/knowledge_base
LAYER2_DIR = KB_DIR.parent
REPO_DIR = LAYER2_DIR.parent
MAPPING_DIR = KB_DIR / "mapping"                      # label -> technique (Borisenko et al. 2022, Table II)
DEFINITIONS_DIR = KB_DIR / "definitions"              # features, TCP flags, autoencoder features
STORE_DIR = KB_DIR / "store"
SOURCES_YAML = Path(__file__).resolve().parent / "sources.yaml"
LOCK_JSON = STORE_DIR / "sources.lock.json"
PASSAGES_JSONL = STORE_DIR / "passages.jsonl"

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
import zeta_paths  # noqa: E402

SOURCES_DIR = zeta_paths.KB_SOURCES                   # downloaded files, and the one placed by hand (`manual`)


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def load_sources():
    """{id: entry of sources.yaml}, read once."""
    return {s["id"]: s for s in load_yaml(SOURCES_YAML)}


def load_lock():
    return json.loads(LOCK_JSON.read_text(encoding="utf-8")) if LOCK_JSON.exists() else {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_lf(path):
    """sha256 after CRLF -> LF, for files of this repository: the same lock on Windows and Linux."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def is_local(src_id, name):
    return any(item["name"] == name for item in load_sources()[src_id].get("local", []))


def sha256_source(src_id, name):
    """Hash stored in the lock: raw bytes of a downloaded file, sha256_lf of a file of this repository."""
    p = source_path(src_id, name)
    return sha256_lf(p) if is_local(src_id, name) else sha256_file(p)


def source_path(src_id, name):
    """raw/<id>/<name>, or the file of this repository for a `local` source."""
    spec = load_sources()[src_id]
    for item in spec.get("local", []):
        if item["name"] == name:
            return REPO_DIR / item["path"]
    return SOURCES_DIR / src_id / name


def source_files(src_id):
    spec = load_sources()[src_id]
    return [source_path(src_id, f["name"]) for f in spec.get("files", []) + spec.get("local", [])]


# --- text of the sources, compared with the quotations -------------------------------------------
_CITATION = re.compile(r"\(Citation:[^)]*\)")
_MDLINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_TAGS = re.compile(r"<[^>]+>")
CELL_SEP = " ¦ "      # border of an HTML table cell; no quotation may cross it


def normalize(text):
    """Normalization applied to both the quotation and its source: NFKC; "(Citation: ...)", markdown links and <code> tags of
    ATT&CK removed; whitespace collapsed; a space before punctuation removed unless a word follows (" .doc" is kept)."""
    text = unicodedata.normalize("NFKC", text)
    text = _CITATION.sub("", text)
    text = _MDLINK.sub(r"\1", text)
    text = re.sub(r"</?code>", "", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r" ([,.;:)])(?=[\s,.;:)]|$)", r"\1", text).strip()


def _html_text(raw):
    raw = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"</t[dh]\s*>", CELL_SEP, raw, flags=re.I)
    return html.unescape(_TAGS.sub(" ", raw))


def _stix_text(path):
    """Name and description of every object of a STIX bundle."""
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    return "\n".join(f"{o.get('name', '')}\n{o.get('description', '')}" for o in bundle["objects"])


def _xml_text(path):
    import xml.etree.ElementTree as ET
    return " ".join(ET.parse(path).getroot().itertext())


def _pdf_text(path):
    from pypdf import PdfReader
    return " ".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def _file_text(p):
    if not p.exists():
        raise FileNotFoundError(f"missing source file {p}; run build/fetch_sources.py (a `manual` file is copied by hand)")
    if p.suffix == ".json":
        return _stix_text(p)
    if p.suffix == ".xml":
        return _xml_text(p)
    if p.suffix == ".html":
        return _html_text(p.read_text(encoding="utf-8", errors="replace"))
    if p.suffix == ".pdf":
        return _pdf_text(p)
    return p.read_text(encoding="utf-8", errors="replace")


@lru_cache(maxsize=None)
def source_text(src_id):
    """Normalized text of all files of a source."""
    return normalize("\n".join(_file_text(p) for p in source_files(src_id)))


@lru_cache(maxsize=None)
def file_text(src_id, name):
    """Normalized text of one file of a source."""
    return normalize(_file_text(source_path(src_id, name)))


def locator_file(src_id, locator):
    """File named at the start of a locator ("BasicFlow.java, firstPacket()" -> "BasicFlow.java"), or None."""
    if not locator:
        return None
    head = re.split(r"[,(]", locator, maxsplit=1)[0].strip()
    spec = load_sources()[src_id]
    names = [f["name"] for f in spec.get("files", []) + spec.get("local", [])]
    return head if head in names else None


def quote_ok(src_id, quote, locator=None):
    """Is the quotation verbatim in the source (after normalization)? Only the file named by the locator is searched, if any."""
    name = locator_file(src_id, locator)
    hay = file_text(src_id, name) if name else source_text(src_id)
    return normalize(quote) in hay


# --- passages --------------------------------------------------------------------------------------
# M  label -> technique                B  technique (ATT&CK, CAPEC)             G  mitigations (ATT&CK, CAPEC)
# H1 features                          H2 protocols, ports, TCP flags           H3 artefacts of the 2018 extractor (unused)
PART_ORDER = ["M", "B", "H1", "H2", "H3", "G"]


def passage(pid, part, keys, kind, text, *, title=None, source=None, support=None, notes=None,
            when=None, for_vlm=True):
    """One line of store/passages.jsonl. kind:
      verbatim  `text` is copied from `source` ({src, locator});
      rendered  `text` is assembled by code from the verbatim fields in `support`, e.g. an IANA row;
      defined   `text` is a definition from definitions/*.yaml that rests on the quotations in `support`.
    notes: [{id, text, support, relation}] added to a feature definition."""
    assert kind in ("verbatim", "rendered", "defined"), kind
    assert part in PART_ORDER, part
    if kind == "verbatim":
        assert source and "src" in source, f"{pid}: a verbatim passage needs a source"
        text = normalize(text)
    return {"pid": pid, "part": part, "title": title, "keys": keys, "kind": kind, "text": text,
            "source": source, "support": support or [], "notes": notes or [], "when": when,
            "for_vlm": for_vlm}


def pid_safe(name):
    """Column name as part of a passage id: "Flow Byts/s" -> "Flow_Byts_per_s"."""
    name = name.replace("/", "_per_")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
