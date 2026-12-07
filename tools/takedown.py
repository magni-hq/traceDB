#!/usr/bin/env python3
"""takedown.py: remove a pinned list of keys from a traceDB store (D7, the user's 2026-12-06 decision: client names,
client patterns and secrets are not allowed in traceDB). This revision is the DRY RUN only: it reads the catalog and
prints the plan; it writes nothing to the store.

  python3 tools/takedown.py --store SPEC --keys LIST --keys-sha SHA256 [--json]

- The ONLY input is LIST: one key per line, pinned by its full sha256 (--keys-sha). A mismatch, an empty list or a
  duplicate key refuses (rc 1). Nothing outside the list is ever selected: exact path equality, no glob, no prefix.
- BLIND: a key is printed as its index in the list + the first 12 hex of sha256(key). A key's text never reaches
  stdout, stderr or the plan (key names carry the names being taken down).
- The plan: per key, present / absent, size, the packs holding its extents; per pack, the OTHER rows that live in it
  (count + bytes): those are re-put into fresh packs before the old pack can go.
rc 0 = plan printed; rc 1 = refused (input), the reason on stderr."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracedb.store import open_store  # noqa: E402


def key_id(i: int, key: str) -> str:
    return f"#{i} {hashlib.sha256(key.encode()).hexdigest()[:12]}"


def load_keys(path: str, want_sha: str) -> list[str]:
    raw = open(path, "rb").read()
    got = hashlib.sha256(raw).hexdigest()
    if got != want_sha:
        raise SystemExit(f"REFUSED: key list sha256 {got[:16]}... != --keys-sha {want_sha[:16]}...")
    keys = [ln for ln in raw.decode().splitlines() if ln.strip()]
    if not keys:
        raise SystemExit("REFUSED: the key list is empty")
    if len(set(keys)) != len(keys):
        dup = sorted({i for i, k in enumerate(keys) if keys.index(k) != i})
        raise SystemExit(f"REFUSED: duplicate keys in the list at index {dup}")
    return keys


def plan(st, keys: list[str]) -> dict:
    db = st.db
    per_key, packs = [], {}
    for i, k in enumerate(keys):
        r = db.execute("SELECT size, exts FROM entries WHERE path=?", (k,)).fetchone()
        if r is None:
            per_key.append({"id": key_id(i, k), "present": False})
            continue
        ks = sorted({x["k"] for x in json.loads(r[1])})
        per_key.append({"id": key_id(i, k), "present": True, "size": r[0], "packs": [p[:12] for p in ks]})
        for p in ks:
            packs.setdefault(p, set()).add(k)
    listed = set(keys)
    pack_rows = []
    for p, mine in sorted(packs.items()):
        others = [(path, size) for path, size, exts in db.execute(
            "SELECT path, size, exts FROM entries WHERE exts LIKE ?", (f'%"k":"{p}"%',))
            if path not in listed and any(x["k"] == p for x in json.loads(exts))]
        pack_rows.append({"pack": p[:12], "takedown_rows": len(mine), "other_rows": len(others),
                          "other_bytes": sum(s for _, s in others)})
    present = [x for x in per_key if x["present"]]
    return {"keys": len(keys), "present": len(present), "absent": len(keys) - len(present),
            "packs": len(pack_rows), "other_rows_to_reput": sum(x["other_rows"] for x in pack_rows),
            "other_bytes_to_reput": sum(x["other_bytes"] for x in pack_rows), "per_key": per_key, "per_pack": pack_rows,
            "mode": "dry-run (nothing written)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--store", default=os.environ.get("TRACEDB_STORE"))
    ap.add_argument("--keys", required=True)
    ap.add_argument("--keys-sha", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not a.store:
        raise SystemExit("REFUSED: no --store and no TRACEDB_STORE")
    keys = load_keys(a.keys, a.keys_sha)
    st = open_store(a.store)
    st.sync()
    p = plan(st, keys)
    if a.json:
        print(json.dumps(p, indent=1))
    else:
        print(f"takedown DRY RUN: {p['keys']} keys ({p['present']} present, {p['absent']} absent) in {p['packs']} packs; "
              f"{p['other_rows_to_reput']} other rows ({p['other_bytes_to_reput']} bytes) to re-put first")
        for x in p["per_key"]:
            print(f"  key {x['id']}: " + (f"present, {x['size']} B, packs {x['packs']}" if x["present"] else "ABSENT"))
        for x in p["per_pack"]:
            print(f"  pack {x['pack']}: {x['takedown_rows']} listed, {x['other_rows']} other rows, {x['other_bytes']} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
