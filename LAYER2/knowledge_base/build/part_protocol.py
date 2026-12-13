"""H2: protocols, ports and TCP flags, from IANA and the IETF.

  H2-PROTO-<n>        row of the IANA Protocol Numbers registry, for the numbers the extractors write         rendered
                      (their value 0 means "not identified", not IANA 0)
  H2-PORT-<p>         every tcp or udp port with a service name in the IANA registry, without selection       rendered
  H2-PORT-NOTE        RFC 6335, Section 9: a registered port does not tell which service is used              verbatim
  H2-FLAG-<F>         the eight flags of RFC 9293, Section 3.1                                                verbatim
  H2-FLAG-ECN-SETUP   RFC 3168: a SYN with ECE and CWR                                                        verbatim
"""
from __future__ import annotations

import csv
import io
from collections import defaultdict

import common as C

FLAG_QUOTES = {
    "CWR": "CWR: 1 bit Congestion Window Reduced (see [6]).",
    "ECE": "ECE: 1 bit ECN-Echo (see [6]).",
    "URG": "URG: 1 bit Urgent pointer field is significant.",
    "ACK": "ACK: 1 bit Acknowledgment field is significant.",
    "PSH": "PSH: 1 bit Push function (see the Send Call description in Section 3.9.1).",
    "RST": "RST: 1 bit Reset the connection.",
    "SYN": "SYN: 1 bit Synchronize sequence numbers.",
    "FIN": "FIN: 1 bit No more data from sender.",
}
ECN_SETUP_QUOTE = ('We call a SYN packet with the ECE and CWR flags set an "ECN-setup SYN packet", and we call a SYN '
                   'packet with at least one of the ECE and CWR flags not set a "non-ECN-setup SYN packet".')
PORT_NOTE_QUOTE = ("the fact that network traffic is flowing to or from an assigned port number does not mean that it "
                   "is \"good\" traffic, or even that it is used by the assigned service.")


def _iana_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def _row_quote(fields):
    """The first cells of an IANA row, quoted exactly as in the CSV file."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow(fields)
    return buf.getvalue()


def _port_passages():
    rows = [r for r in _iana_rows(C.source_path("iana-ports", "service-names-port-numbers.csv"))[1:]
            if len(r) > 3 and r[0] and r[1].isdigit() and r[2] in ("tcp", "udp")]
    by_port = defaultdict(list)
    for r in rows:
        by_port[int(r[1])].append(r)
    out = []
    for port in sorted(by_port):
        names = {}                                    # service -> transports and description, in registry order
        for r in by_port[port]:
            entry = names.setdefault(r[0], {"transports": [], "desc": r[3]})
            if r[2] not in entry["transports"]:
                entry["transports"].append(r[2])
        services = "; ".join(f"'{n}' ({', '.join(e['transports'])})"
                             + (f": {C.normalize(e['desc']).rstrip('.')}" if e["desc"] else "")
                             for n, e in names.items())
        out.append(C.passage(f"H2-PORT-{port}", "H2", {"port": port}, "rendered",
                             f"Port {port} is registered by IANA as {services}.",
                             title=f"Port {port} ({next(iter(names))})",
                             support=[{"src": "iana-ports", "locator": f"service-names-port-numbers.csv, {r[0]} {port}/{r[2]}",
                                       "quote": _row_quote(r[:4])} for r in by_port[port]]))
    return out


def protocol_values(ctx):
    """IANA protocol numbers that the extractors write."""
    vals = {v for e in ctx["model_features"] for v in e.get("protocol_iana_values", [])}
    vals |= set(ctx["dn"].get("protocol_iana_values", []))
    if 0 in vals:
        raise ValueError("protocol_iana_values must not contain 0, the default value of the extractors")
    return sorted(vals)


def build(ctx):
    out = []
    want = {str(v) for v in protocol_values(ctx)}
    for row in _iana_rows(C.source_path("iana-protocols", "protocol-numbers-1.csv")):
        if row and row[0] in want:
            num, kw, name, ref = row[0], row[1], row[2], row[4]
            want.discard(num)
            text = (f"IANA Protocol Numbers registry: decimal {num}, keyword {kw}, protocol {name}"
                    + (f", reference {ref}." if ref else "."))
            out.append(C.passage(f"H2-PROTO-{num}", "H2", {"protocol": int(num)}, "rendered", text,
                                 title=f"Protocol {num} ({kw})",
                                 support=[{"src": "iana-protocols", "locator": f"protocol-numbers-1.csv, row {num}",
                                           "quote": _row_quote(row[:5])}]))
    if want:
        raise KeyError(f"protocol numbers {sorted(want)} are not in protocol-numbers-1.csv")
    out += _port_passages()
    out.append(C.passage("H2-PORT-NOTE", "H2", {"port": "note"}, "verbatim", PORT_NOTE_QUOTE,
                         title="What a registered port does not tell",
                         source={"src": "rfc6335", "locator": "Section 9, Security Considerations"}))
    for flag, quote in FLAG_QUOTES.items():
        out.append(C.passage(f"H2-FLAG-{flag}", "H2", {"flag": flag}, "verbatim", quote, title=f"TCP flag {flag}",
                             source={"src": "rfc9293", "locator": "Section 3.1, Header Format, Control bits"}))
    out.append(C.passage("H2-FLAG-ECN-SETUP", "H2", {"flag": "ECE+CWR"}, "verbatim", ECN_SETUP_QUOTE,
                         title="ECN-setup SYN (ECE and CWR set together)",
                         source={"src": "rfc3168", "locator": "Section 6.1.1"}))
    return out
