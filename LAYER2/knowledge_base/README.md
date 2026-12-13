# Knowledge base

Passages that the VLM may cite in a report. For one alert, `retrieve.py` takes the label of the closest known attacks, the
flag for alerts without a close precedent, the features with the largest SHAP values and the raw flow values, and returns
the passages in prompt order. Nothing is ranked by text similarity: every passage is found by a key.

## Rules

1. **One key from label to attack knowledge.** A label is mapped to ATT&CK technique IDs by Table II of Borisenko et al.
   (2022), DOI 10.1109/SYNCHROINFO55067.2022.9840920. The label *Infiltration - Communication Victim Attacker* of the
   corrected release has no row of its own and is marked as an analyst assignment. Everything else about an attack comes
   from MITRE by technique ID (ATT&CK v20.1, CAPEC v3.9).
2. **Every passage is backed by quotes.** Each one lists `{src, locator, quote}`; `build/validate.py` checks that the quote
   occurs verbatim in a source file locked by sha256. No number is computed from the dataset.
3. **Feature definitions follow the extractor of the data**, the CICFlowMeter fork of DistriNet (commit 13a0615). Where its
   ReadMe and its code differ, the code is used.

## Parts

| Part | Content | Key | Source |
|---|---|---|---|
| M | technique(s) of the label | label | Borisenko et al. 2022, Table II; names from ATT&CK |
| B | technique description, network detection analytics, linked CAPEC patterns | technique ID | ATT&CK v20.1, CAPEC v3.9 |
| H1 | what a feature measures | feature name | CICFlowMeter ReadMe and code, Engelen et al. 2021, Liu et al. 2022; `LAYER1/models/autoencoder.py` |
| H2 | protocol, destination port, TCP flag | raw values, flag columns | IANA registries, RFC 9293, RFC 3168, RFC 6335 |
| G | mitigation candidates, the VLM picks among them | technique ID | ATT&CK `mitigates` relations, CAPEC mitigations |

Without the flag an alert gets M, B, H1, H2 and G. With the flag it gets B (as background on the nearest attack type), H1
and H2, but no M and no G. A port without an IANA registration is listed in `Selection.missing`; any other missing passage
raises `KeyError`.

The store has 6,336 passages, 6,065 of them one per registered port. The paper uses the profile `cicids2018_corrected`.
The store also holds the passages for the labels and the extractor of the original 2018 release, including part H3. This
profile never selects them; they are kept so that the sha256 of the store stays the one recorded with the released reports.

## Files

```
knowledge_base/
├── retrieve.py                      selects the passages of one alert
├── store/                           the built knowledge base, all that is needed at run time
│   ├── passages.jsonl, index.json
│   ├── sources.lock.json            sha256 of every source file
│   └── build_report.md              mapping table, gaps, and each definition next to its evidence
├── mapping/
│   ├── borisenko2022_table2.yaml    Table II, quoted row by row
│   └── adapters/cicids2018_corrected.yaml   labels of the corrected release -> technique; the only dataset-specific file
├── definitions/                     feature definitions with their quotes (extractors/ holds the DistriNet fork)
├── build/                           sources -> store; sources.yaml lists the sources with version, URL and licence
└── tests/test_retrieve.py
```

## Rebuild

```bash
export ZETA_KB_SOURCES=/path/to/kb_sources
python build/fetch_sources.py            # download the sources once; --verify compares them with the lock
python build/build_kb.py                 # writes store/ and validates it
python tests/test_retrieve.py
```

The source files are not part of this repository. The PDF of Borisenko et al. is under IEEE copyright and cannot be
downloaded by the script: copy it to `$ZETA_KB_SOURCES/borisenko-2022/borisenko2022.pdf`. A rebuild from the locked sources
gives the same `passages.jsonl` and `index.json`, byte for byte.

ATT&CK and CAPEC content is © The MITRE Corporation and is reproduced under their terms of use.
