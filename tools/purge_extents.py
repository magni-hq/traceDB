"""Purge superseded extents from shared packs: the bytes of an old version that must not stay in the store.

Packs are create-only and other entries share them, so a pack is never edited. For each pack named in the extent list:
  1. plan (always): the pack's live rows (catalog entries with an extent in it). Refuses when a live extent overlaps a
     span to purge: that span is still the content of a current entry.
  2. --run: copy the pack with the purge spans zero-filled (same length, so every live offset stays valid), write it
     under its new sha, and append one segment that repoints every live row of the old pack to the copy. The segment
     is built from the catalog as of one HEAD etag and committed with CAS on that etag, so an entry put meanwhile is
     never reverted: a conflict re-reads the catalog and rebuilds the segment. Every repointed entry is then read back
     and checked against its sha. A pack without live rows is only listed for deletion.
  3. --delete (with --run): compact, then delete each old pack that no HEAD segment and no catalog row names, and
     drop its blocks from this host's block cache.

Extent list: JSON [[pack, off, clen], ...] (extra leading fields are ignored). Prints counts only, never paths or bytes.
"""
from __future__ import annotations

import argparse, glob, json, os, sys, zlib
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracedb.backend import CASConflict  # noqa: E402
from tracedb.store import _sha, open_store  # noqa: E402


def load_extents(rows) -> dict:
    """[[..., pack, off, clen]] -> {pack: [(off, clen)]}, spans sorted, duplicates dropped."""
    out = defaultdict(set)
    for r in rows:
        k, o, c = r[-3:]
        if not (isinstance(k, str) and len(k) == 64 and isinstance(o, int) and isinstance(c, int) and o >= 0 and c > 0):
            raise SystemExit(f"purge: bad extent {r[-3:]!r}")
        out[k].add((o, c))
    return {k: sorted(v) for k, v in out.items()}


def _live(st, k):
    """(path, sha, size, meta, exts) of every catalog entry with an extent in pack k."""
    q = "SELECT path,sha,size,meta,exts FROM entries WHERE pack=? OR exts LIKE ?"
    return [r for r in st.db.execute(q, (k, f'%"{k}"%')) if any(x["k"] == k for x in json.loads(r[4]))]


def plan(st, extents: dict) -> dict:
    st.sync()
    out = {}
    for k, spans in extents.items():
        size = st.b.size(f"packs/{k}.pack")
        if size is None:
            raise SystemExit(f"purge: pack {k[:12]} not found")
        if any(o + c > size for o, c in spans):
            raise SystemExit(f"purge: pack {k[:12]}: a span ends past the pack ({size} bytes)")
        rows = _live(st, k)
        for _, _, _, _, ex in rows:
            for x in json.loads(ex):
                if x["k"] == k and any(x["o"] < o + c and o < x["o"] + x["c"] for o, c in spans):
                    raise SystemExit(f"purge: pack {k[:12]}: a span to purge is still live content; refused")
        out[k] = {"size": size, "spans": spans, "purge_bytes": sum(c for _, c in spans), "live_rows": len(rows)}
    return out


def rewrite(st, k: str, spans: list) -> str:
    """Write the zero-filled copy of pack k. -> its pack id."""
    data = bytearray(st.b.get(f"packs/{k}.pack"))
    for o, c in spans:
        data[o:o + c] = bytes(c)
    nk = _sha(bytes(data))
    if not st.b.put_if_absent(f"packs/{nk}.pack", bytes(data)):
        st.b.touch(f"packs/{nk}.pack")
    return nk


def repoint(st, moves: dict, retries: int = 20) -> dict:
    """One segment moving every live extent in pack old -> moves[old]; CAS on the etag the catalog was read at."""
    for _ in range(retries):
        with st._lock:
            st.sync()
            etag, segs = st._head_etag, list(st._head_ids)
            rows = {}
            for old in moves:
                for p, h, n, m, ex in _live(st, old):
                    rows[p] = {"p": p, "h": h, "n": n, "m": json.loads(m), "e": json.loads(ex)}
        if not rows:
            return {"rows": 0, "segment": None}
        for r in rows.values():
            r["e"] = [dict(x, k=moves.get(x["k"], x["k"])) for x in r["e"]]
        seg = zlib.compress("\n".join(json.dumps(st._wire_row(r), separators=(",", ":")) for r in rows.values()).encode(), 1)
        sid = _sha(seg)
        if not st.b.put_if_absent(f"segments/{sid}.seg", seg):
            st.b.touch(f"segments/{sid}.seg")
        try:
            st.b.cas_head(json.dumps({"v": 1, "segments": segs + [sid], "ts": __import__("time").time()}).encode(), etag)
        except CASConflict:
            continue  # someone committed: re-read the catalog at the new HEAD and rebuild
        st.sync()
        return {"rows": len(rows), "segment": sid, "paths": sorted(rows)}
    raise SystemExit("purge: HEAD kept changing; nothing committed")


def verify(st, paths) -> int:
    """Read every repointed entry back in full; -> how many do not match their sha."""
    bad = 0
    for p in paths:
        loc = st.locate(p)
        if loc is None or _sha(st.read(p, max_bytes=-1)) != loc["sha"]:
            bad += 1
    return bad


def head_names(st, k: str) -> bool:
    raw, _ = st.b.get_head()
    for s in (json.loads(raw)["segments"] if raw else []):
        if f'"{k}"'.encode() in zlib.decompress(st.b.get(f"segments/{s}.seg")):
            return True
    return False


def delete_old(st, olds) -> dict:
    st.compact()
    done, kept = [], []
    for k in olds:
        if head_names(st, k) or _live(st, k):
            kept.append(k)
            continue
        st.b.delete(f"packs/{k}.pack")
        for f in glob.glob(os.path.join(st.dir, "blocks", k[:2], f"{k}.*")):
            os.remove(f)
        done.append(k)
    return {"deleted": len(done), "kept_still_named": len(kept)}


def purge(st, extents: dict, run: bool = False, delete: bool = False) -> dict:
    p = plan(st, extents)
    rep = {"packs": len(p), "spans": sum(len(v["spans"]) for v in p.values()),
           "purge_bytes": sum(v["purge_bytes"] for v in p.values()),
           "live_rows": sum(v["live_rows"] for v in p.values()), "run": run}
    rep["per_pack"] = [{"pack": k[:12], **{x: v[x] for x in ("size", "purge_bytes", "live_rows")}, "spans": len(v["spans"])}
                       for k, v in p.items()]
    if not run:
        return rep
    moves = {k: rewrite(st, k, v["spans"]) for k, v in p.items() if v["live_rows"]}
    r = repoint(st, moves)
    rep.update(repointed=r["rows"], segment=r["segment"], bad_reads=verify(st, r.get("paths", [])))
    rep["still_live"] = sum(len(_live(st, k)) for k in p)
    if delete:
        if rep["bad_reads"] or rep["still_live"]:
            raise SystemExit(f"purge: not deleting: {rep['bad_reads']} bad read(s), {rep['still_live']} row(s) still on old packs")
        rep.update(delete_old(st, list(p)))
    return rep


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--store", default=os.environ.get("TRACEDB_STORE"))
    a.add_argument("--extents", required=True, help="JSON file: [[pack, off, clen], ...]")
    a.add_argument("--run", action="store_true", help="rewrite and repoint (default: plan only)")
    a.add_argument("--delete", action="store_true", help="with --run: compact, then delete the old packs")
    o = a.parse_args(argv)
    if o.delete and not o.run:
        raise SystemExit("purge: --delete needs --run")
    with open(o.extents) as f:
        ext = load_extents(json.load(f))
    print(json.dumps(purge(open_store(o.store), ext, o.run, o.delete), indent=1))


if __name__ == "__main__":
    main()
