"""Download every source of sources.yaml into <ZETA_KB_SOURCES>/<id>/ and lock it by sha256.

  python fetch_sources.py              download what is missing and write store/sources.lock.json
  python fetch_sources.py --verify     no download: compare the files with the lock

The lock is part of the repository, the source files are not (size and licences). A `manual` source cannot be downloaded
automatically and is copied by hand into its folder.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import urllib.request

import common as C

UA = "Mozilla/5.0 (research knowledge-base builder)"


def _ssl_context():
    """Use certifi when it is installed; some Windows certificate stores cannot be parsed by OpenSSL."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120, context=_ssl_context()) as r, open(dest, "wb") as f:
        f.write(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="compare the files with the lock, download nothing")
    ap.add_argument("--refresh", action="store_true", help="download existing files again")
    args = ap.parse_args()

    sources, lock = C.load_sources(), C.load_lock()
    today = dt.date.today().isoformat()
    bad = 0
    for sid, spec in sources.items():
        entry = lock.get(sid, {"version": spec["version"], "files": {}})
        for f in spec.get("files", []):
            path = C.source_path(sid, f["name"])
            if args.verify:
                ok = path.exists() and C.sha256_file(path) == entry["files"].get(f["name"], {}).get("sha256")
                bad += not ok
                print(f"  [{'ok ' if ok else 'BAD'}] {sid}/{f['name']}")
                continue
            if f.get("manual"):
                if not path.exists():
                    raise SystemExit(f"copy this file by hand: {path}: {f.get('note', '')}")
                if f["name"] not in entry["files"]:
                    entry["retrieved"] = today
                entry["files"][f["name"]] = {"manual": True, "sha256": C.sha256_file(path),
                                             "bytes": path.stat().st_size}
                continue
            if args.refresh or not path.exists():
                print(f"  downloading {sid}/{f['name']} ...", flush=True)
                download(f["url"], path)
                entry["retrieved"] = today
            entry["files"][f["name"]] = {"url": f["url"], "sha256": C.sha256_file(path),
                                         "bytes": path.stat().st_size}
        for f in spec.get("local", []):
            path = C.source_path(sid, f["name"])
            sha = C.sha256_lf(path)
            if args.verify:
                ok = sha == entry["files"].get(f["name"], {}).get("sha256")
                bad += not ok
                print(f"  [{'ok ' if ok else 'CHANGED'}] {sid}/{f['name']} (file of this repository)")
                continue
            entry["files"][f["name"]] = {"path": f["path"], "sha256": sha,
                                         "bytes": len(path.read_bytes().replace(b"\r\n", b"\n"))}
            entry["retrieved"] = today
        entry["version"] = spec["version"]
        lock[sid] = entry
    if args.verify:
        print(f"\n{bad} files differ from the lock" if bad else "\nevery file matches the lock")
        sys.exit(1 if bad else 0)
    C.write_json(C.LOCK_JSON, lock)
    print(f"-> {C.LOCK_JSON} ({len(lock)} sources); files in {C.SOURCES_DIR}")


if __name__ == "__main__":
    main()
