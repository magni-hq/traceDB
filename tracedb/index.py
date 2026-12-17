"""v3 search index: sharded, incremental, contentless FTS5, readable lazily over S3.

Why (measured on a 208k-entry / 87 GB store, see bench/results/opt-*.txt): the v1 index (search.py) is ONE 4 GB sqlite
file that every new machine had to download whole, and it was rebuilt from scratch. v3 changes four things:

* contentless FTS5 (content=''): only the inverted index is stored, not a second copy of every chunk.
  Snippets are produced at query time by re-reading the hit's bytes from the store (path + offset are exact).
* repeated text (system prompts / tool boilerplate repeated in every trace record, identical chunks) is indexed once.
* the index is a set of *generations* (shards) in the store under index/v3/: MANIFEST.json lists them with the path range
  each covers, so `search --prefix traces/codex/` opens only the generations that can contain it, and `update` adds a small
  delta generation (new/changed files + tombstones for removed ones) instead of rebuilding everything.
* a generation is read lazily with range reads (an apsw VFS over Store.read: only the 1 MiB blocks sqlite touches are
  fetched). Without apsw it falls back to a bounded-memory download of just the needed generations.

    build_index(src_store, dest_store, prefixes=[""], jobs=4)    # full build of the covered prefixes
    update_index(src_store, dest_store, ...)                      # incremental: only new/changed/removed entries
    IndexSet.open(dest_store, data_store).search("vllm oom", prefix="traces/")
Index covers every catalog entry: text files by content (head+tail capped), everything else (incl. blobs) by path.
Stdlib only; apsw is optional.
"""
from __future__ import annotations
import tempfile
import hashlib, json, os, re, sqlite3, threading, time, uuid, zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

from .search import TEXT_EXT, HEAD_CAP, TAIL_CAP, CHUNK
from .store import Store, open_store
from . import codec as C

PREFIX_KEY = "index/v3/"
MANIFEST = PREFIX_KEY + "MANIFEST.json"
DEDUP_MIN = 160          # strings/chunks shorter than this are never deduplicated
BLOB_HEAD = 64 << 10     # text blobs: index only this much of the head
SNIP_FETCH = 256 << 10   # max raw bytes re-read per hit to build a snippet
BATCH_RAW = 48 << 20     # raw bytes per read batch while building
# logs over BIG_LOG bytes: index a short head+tail only (their numbers live in run summaries); a 50 MB vLLM log is noise
BIG_LOG = int(os.environ.get("TRACEDB_IDX_BIG_LOG", 1 << 20))
BIG_LOG_HEAD, BIG_LOG_TAIL = 32 << 10, 16 << 10
LOG_EXT = {".log", ".out", ".err"}
# a build splits into shards of at least this much text (bytes): an update of 200 files is one generation, not 8
SHARD_MIN = int(os.environ.get("TRACEDB_IDX_SHARD_MIN", 256 << 20))
_TOK = "unicode61 remove_diacritics 2 tokenchars '_'"

SCHEMA = f"""
CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE files(id INTEGER PRIMARY KEY, path TEXT UNIQUE, size INTEGER, sha TEXT, note TEXT, first INTEGER, last INTEGER, nchunks INTEGER);
CREATE TABLE cm(id INTEGER PRIMARY KEY, fid INTEGER, off INTEGER, rl INTEGER);
CREATE TABLE dups(orig INTEGER, fid INTEGER, off INTEGER, rl INTEGER);
CREATE INDEX dups_orig ON dups(orig);
CREATE VIRTUAL TABLE chunks USING fts5(text, content='', detail=full, tokenize="{_TOK}");
CREATE VIRTUAL TABLE paths USING fts5(path, content='', tokenize="unicode61 remove_diacritics 2");
"""


# ---------------------------------------------------------------- chunking (with dedupe)
def _dup(s: str, seen) -> bool:
    if seen is None or len(s) < DEDUP_MIN:
        return False
    h = hash(s[:4000])
    if h in seen:
        return True
    seen.add(h)
    return False


def _flat(o, out, seen, depth=0):
    if depth > 8:
        return
    if isinstance(o, str):
        if len(o) >= 3 and not _dup(o, seen):
            out.append(o[:4000])
    elif isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)):
                _flat(v, out, seen, depth + 1)
            elif isinstance(v, str) and len(v) >= 3:
                if _dup(v, seen):
                    continue
                out.append(f"{k}: {v[:4000]}" if len(k) <= 24 and len(v) < 200 else v[:4000])
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and len(k) <= 40:
                out.append(f"{k}={v}")
    elif isinstance(o, list):
        for v in o[:200]:
            _flat(v, out, seen, depth + 1)


def chunks_of(path: str, data: bytes, base: int, seen=None, dedupe_chunks=True):
    """Yield (byte_offset, text, raw_len, hash): ~CHUNK-char line-aligned chunks; raw_len = bytes of the stored file the chunk spans;
    hash identifies identical chunks (the writer indexes the text once and records the other places in `dups`).
    JSONL is indexed on text-bearing values. `seen` (a set) enables dedupe of repeated long values inside records."""
    def emit(boff, end, parts):
        t = "\n".join(parts)[: CHUNK * 4]
        return boff, t, end - boff, (hash(t) if dedupe_chunks and len(t) >= DEDUP_MIN else None)
    if path.endswith(".jsonl"):
        parts, boff, blen, off, last_end = [], None, 0, base, base
        for line in data.split(b"\n"):
            n = len(line) + 1
            if line.strip():
                try:
                    p: list = []
                    _flat(json.loads(line), p, seen)
                    t = "\n".join(p)
                except Exception:
                    t = line.decode("utf8", "replace")[:4000]
                if t:
                    if boff is None:
                        boff = off
                    parts.append(t); blen += len(t); last_end = off + n
                    if blen >= CHUNK:
                        r = emit(boff, last_end, parts)
                        if r:
                            yield r
                        parts, boff, blen = [], None, 0
            off += n
        if parts:
            r = emit(boff, last_end, parts)
            if r:
                yield r
        return
    off = base
    parts, boff, blen = [], base, 0
    for line in data.split(b"\n"):
        n = len(line) + 1
        s = line.decode("utf8", "replace")[:2000]
        if blen + len(s) > CHUNK and parts:
            r = emit(boff, off, parts)
            if r:
                yield r
            parts, boff, blen = [], off, 0
        parts.append(s); blen += len(s) + 1
        off += n
    if parts:
        r = emit(boff, min(off, base + len(data)), parts)
        if r:
            yield r


def is_text(path: str, head: bytes) -> bool:
    return os.path.splitext(path)[1].lower() in TEXT_EXT and b"\0" not in head[:2048]


def text_ext(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in TEXT_EXT


# ---------------------------------------------------------------- generation writer
class GenWriter:
    def __init__(self, path: str):
        if os.path.exists(path):
            os.remove(path)
        self.path = path
        # An empty filename requests a private SQLite temporary database.
        # Set SQLITE_TMPDIR before launch to place spills on fast scratch.
        # VACUUM INTO still stages the finished shard next to its destination.
        source = "" if os.getenv("INDEX_TEMP_WRITER") == "1" else path
        self.c = sqlite3.connect(source, isolation_level=None)
        self.c.execute("PRAGMA page_size=4096"); self.c.execute("PRAGMA journal_mode=OFF"); self.c.execute("PRAGMA synchronous=OFF")
        self.c.execute("PRAGMA cache_size=-262144")
        self.c.executescript(SCHEMA)
        self.c.execute("BEGIN")
        self.fid = 0
        self.rid = 0
        self.seen: set = set()
        self.chunk_rows: dict = {}
        self.ndups = 0
        self.nfiles = self.nchunks = 0

    def add_file(self, path, size, sha, note, chunks=()):
        self.fid += 1
        first = self.rid + 1
        n = 0
        for off, text, rl, h in chunks:
            if h is not None:
                o = self.chunk_rows.get(h)
                if o is not None:  # identical chunk already indexed: remember where else it occurs
                    self.c.execute("INSERT INTO dups VALUES (?,?,?,?)", (o, self.fid, off, rl)); self.ndups += 1
                    continue
            self.rid += 1
            if h is not None:
                self.chunk_rows[h] = self.rid
            self.c.execute("INSERT INTO chunks(rowid,text) VALUES (?,?)", (self.rid, text))
            self.c.execute("INSERT INTO cm VALUES (?,?,?,?)", (self.rid, self.fid, off, rl))
            n += 1
        self.c.execute("INSERT INTO files VALUES (?,?,?,?,?,?,?,?)",
                       (self.fid, path, size, sha, note, first if n else None, self.rid if n else None, n))
        self.c.execute("INSERT INTO paths(rowid,path) VALUES (?,?)", (self.fid, path))
        self.nfiles += 1; self.nchunks += n
        if self.nfiles % 2000 == 0:
            self.c.execute("COMMIT"); self.c.execute("BEGIN")
        return n

    def close(self, meta: dict):
        for k, v in meta.items():
            self.c.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, json.dumps(v)))
        self.c.execute("COMMIT")
        self.c.execute("INSERT INTO chunks(chunks) VALUES('optimize')")
        self.c.execute("INSERT INTO paths(paths) VALUES('optimize')")
        # Plain VACUUM copies the compacted database back over the original.
        # A shard is private until publish, so move the finished copy instead.
        with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(self.path))) as stage:
            compact = os.path.join(stage, "compact.sqlite")
            try:
                self.c.execute("VACUUM INTO ?", (compact,))
            finally:
                self.c.close()
            os.replace(compact, self.path)


def _included(path):
    return not path.startswith((PREFIX_KEY, "index/fts"))


def catalog_rows(st: Store, prefixes=("",)) -> list[tuple]:
    """(path, sha, size, meta_json) of every entry under the prefixes, sorted by path, excluding the index itself."""
    out = {}
    for pf in prefixes:
        hi = pf + "\U0010ffff"
        for p, h, n, m in st.db.execute("SELECT path,sha,size,meta FROM entries WHERE path>=? AND path<? ORDER BY path", (pf, hi)):
            if _included(p):
                out[p] = (p, h, n, m)
    return [out[k] for k in sorted(out)]


def _digest_count(rows):
    h = hashlib.sha256()
    count = 0
    for count, (p, sha, *_) in enumerate(rows, 1):
        h.update(p.encode() + b"\0" + sha.encode() + b"\n")
    return h.hexdigest(), count


def digest(rows) -> str:
    value, _ = _digest_count(rows)
    return value


def catalog_digest(st: Store, prefixes=("",)) -> tuple[str, int]:
    """Digest and entry count from one read-only snapshot. Keep overlapping scopes deduplicated."""
    from contextlib import closing
    from pathlib import Path
    scope = tuple(prefixes)
    if scope != ("",):
        return _digest_count(catalog_rows(st, scope))
    uri = (Path(st.dir) / "catalog.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        # On I/O-bound hosts the SHA index also contains the primary key.
        # Opt in only with RAM for a full path sort on this private connection.
        source = "entries"
        if os.environ.get("INDEX_DIGEST_COVER") == "1" and any(
                row[1] == "entries_sha" for row in db.execute("PRAGMA index_list(entries)")):
            db.execute("PRAGMA temp_store=MEMORY")
            source = "entries INDEXED BY entries_sha"
        rows = db.execute(f"SELECT path,sha FROM {source} WHERE path>=? AND path<? ORDER BY path", ("", chr(0x10ffff)))
        return _digest_count((p, sha) for p, sha in rows if _included(p))


def _caps(path: str, size: int, head_cap: int, tail_cap: int):
    if size > BIG_LOG and os.path.splitext(path)[1].lower() in LOG_EXT:
        return min(head_cap, BIG_LOG_HEAD), min(tail_cap, BIG_LOG_TAIL)
    return head_cap, tail_cap


def _cost(r) -> int:
    """Raw text bytes a build reads for catalog row r."""
    if not text_ext(r[0]):
        return 0
    h, t = _caps(r[0], r[2], HEAD_CAP, TAIL_CAP)
    return min(r[2], h + t)


def _read_text_parts(st: Store, rows: list, head_cap: int, tail_cap: int):
    """For text-ext rows: {path: (head, tail, tail_start, is_blob)}; reads only head+tail ranges. Blob pointers: the blob head."""
    reqs, kinds = [], {}
    for p, sha, size, m in rows:
        meta = json.loads(m) if isinstance(m, str) else m
        if not text_ext(p) or size == 0:
            continue
        if meta.get("blob"):
            kinds[p] = ("blob", meta.get("blob_size", 0), 0, 0); continue
        hc, tc = _caps(p, size, head_cap, tail_cap)
        if size <= hc + tc:
            reqs.append((p, 0, size)); kinds[p] = ("whole", size, hc, tc)
        else:
            reqs.append((p, 0, hc)); reqs.append((p, size - tc, size)); kinds[p] = ("split", size, hc, tc)
    got = st.read_many(reqs, max_bytes=-1) if reqs else {}
    out = {}
    for p, (k, size, head_cap, tail_cap) in kinds.items():
        if k == "whole":
            out[p] = (got[(p, 0, size)], b"", 0, False)
        elif k == "split":
            head = got[(p, 0, head_cap)]
            nl = head.rfind(b"\n")
            head = head[: nl + 1] if nl > 0 else head
            t = got[(p, size - tail_cap, size)]
            ts = size - tail_cap
            nl = t.find(b"\n")
            if nl != -1:
                t, ts = t[nl + 1:], ts + nl + 1
            out[p] = (head, t, ts, False)
        else:
            try:
                from .blob import get_blob
                out[p] = (get_blob(st, p, 0, min(size, BLOB_HEAD), max_bytes=-1), b"", 0, True)
            except Exception:
                pass
    return out


def build_shard(args) -> dict:
    """Build one generation file from `rows` (already sorted). Runs in a worker process."""
    spec, cache_root, rows, out = args
    st = open_store(spec, cache_dir=cache_root) if cache_root else open_store(spec)
    try:
        return _build_shard(st, rows, out)
    finally:
        st.close()


def _build_shard(st, rows, out):
    st.sync_if_stale(ttl=3600)
    w = GenWriter(out)
    t0 = time.time()
    batches, cur, raw = [], [], 0
    for r in rows:
        cost = _cost(r)
        if cur and raw + cost > BATCH_RAW:
            batches.append(cur); cur, raw = [], 0
        cur.append(r); raw += cost
    if cur:
        batches.append(cur)
    ex = ThreadPoolExecutor(1)
    nxt = ex.submit(_read_text_parts, st, batches[0], HEAD_CAP, TAIL_CAP) if batches else None
    for i, b in enumerate(batches):
        try:
            parts = nxt.result()
        except Exception:
            parts = {}
        nxt = ex.submit(_read_text_parts, st, batches[i + 1], HEAD_CAP, TAIL_CAP) if i + 1 < len(batches) else None
        for p, sha, size, m in b:
            d = parts.get(p)
            if d is None:
                w.add_file(p, size, sha, "path-only")
                continue
            head, tail, ts, isblob = d
            if not is_text(p, head):
                w.add_file(p, size, sha, "non-text"); continue

            def gen(p=p, head=head, tail=tail, ts=ts):
                yield from chunks_of(p, head, 0, w.seen)
                if tail:
                    yield from chunks_of(p, tail, ts, w.seen)
            w.add_file(p, size, sha, "blob-head" if isblob else ("head+tail" if tail else "full"), gen())
    ex.shutdown()
    meta = {"lo": rows[0][0] if rows else "", "hi": rows[-1][0] if rows else "", "built": time.time()}
    w.close(meta)
    return {"file": out, "files": w.nfiles, "chunks": w.nchunks, "dups": w.ndups, "bytes": os.path.getsize(out),
            "secs": round(time.time() - t0, 1), "lo": meta["lo"], "hi": meta["hi"]}


def _shards(rows, n: int, min_bytes: int = 0):
    """Split sorted rows into at most n contiguous parts of roughly equal indexing cost, each >= min_bytes of text."""
    cost = [1 + _cost(r) // 64 for r in rows]
    if min_bytes:
        n = min(n, max(1, sum(cost) // max(1, min_bytes // 64)))
    if n <= 1 or len(rows) < 2:
        return [rows] if rows else []
    tot, acc, out, cur = sum(cost), 0, [], []
    for r, c in zip(rows, cost):
        cur.append(r); acc += c
        if acc >= tot / n and len(out) < n - 1:
            out.append(cur); cur, acc = [], 0
    if cur:
        out.append(cur)
    return out


def _load_manifest(dest: Store):
    dest.sync()
    if not dest.locate(MANIFEST):
        return None
    return json.loads(dest.read(MANIFEST, max_bytes=1 << 26))


def _load_state(dest: Store, gen: dict) -> dict:
    d = zlib.decompress(dest.read(gen["files_key"], max_bytes=-1)).decode()
    return dict(l.split("\t") for l in d.splitlines() if l)


def _stage_dir(work):
    d = work or os.path.join(os.path.expanduser("~/.cache/tracedb"), "index-build")
    os.makedirs(d, exist_ok=True)
    return d


def _run_build(spec, cache_root, rows, jobs, work, tag, min_bytes=SHARD_MIN):
    parts = _shards(rows, jobs, min_bytes)
    argl = [(spec, cache_root, p, os.path.join(work, f"{tag}-{i}.sqlite")) for i, p in enumerate(parts)]
    if len(argl) == 1:
        return [build_shard(argl[0])]
    with ProcessPoolExecutor(len(argl)) as ex:
        return list(ex.map(build_shard, argl))


def is_cold(path: str, cold) -> bool:
    return any(path.startswith(c) for c in cold)


def _seed_cache(dest, key, path, digest, original):
    """Keep the closed build on the publishing host until the next prefetch prunes it."""
    if os.environ.get("INDEX_CYCLE_CACHE") != "1":
        return False
    try:
        entry = dest.locate(key)
        # Never expose the local build if the stored bytes differ.
        current = os.lstat(path)
        if (entry and entry["sha"] == digest and os.path.samestat(original, current)
                and current.st_ctime_ns == original.st_ctime_ns):
            os.replace(path, os.path.join(dest.dir, "idx-" + digest[:16] + ".sqlite"))
            return True
    except OSError:
        # Cross-device builds still use the normal prefetch path.
        pass
    return False


def _publish(dest: Store, res: list, state: dict, tag: str, kind: str, dead: list, manifest, scope, cat_digest, cold=None):
    """Protect seeded generations until the new manifest is visible locally."""
    if os.environ.get("INDEX_CYCLE_CACHE") != "1":
        return _publish_gens(dest, res, state, tag, kind, dead, manifest, scope, cat_digest, cold)
    import fcntl
    with open(os.path.join(dest.dir, ".index-prune.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        return _publish_gens(dest, res, state, tag, kind, dead, manifest, scope, cat_digest, cold)


def _publish_gens(dest: Store, res: list, state: dict, tag: str, kind: str, dead: list, manifest, scope, cat_digest, cold=None):
    """cold: path prefixes left out of default search (manifest "cold"); a result with r["cold"] is a cold generation."""
    cold = list((manifest or {}).get("cold", []) if cold is None else cold)
    gens = list((manifest or {}).get("gens", [])) if kind == "delta" else []
    first_new = len(gens)
    for r in res:
        with open(r["file"], "rb") as handle:
            original = os.fstat(handle.fileno())
            sha = hashlib.sha256(handle.read()).hexdigest()
        key = f"{PREFIX_KEY}g-{tag}-{sha[:12]}.sqlite"
        fkey = key[:-len(".sqlite")] + ".files"
        sub = ({p: s for p, s in state.items() if r["lo"] <= p <= r["hi"] and is_cold(p, cold) == bool(r.get("cold"))}
               if kind == "base" else state)
        blob = zlib.compress("".join(f"{p}\t{s}\n" for p, s in sorted(sub.items())).encode(), 6)
        dest.put([(key, r["file"], {"kind": "index-gen"}), (fkey, blob, {"kind": "index-state"})])
        gens.append({"key": key, "files_key": fkey, "kind": kind, "lo": r["lo"], "hi": r["hi"], "files": r["files"],
                     "chunks": r["chunks"], "bytes": r["bytes"], "dead": []})
        if r.get("cold"):
            gens[-1]["cold"] = True
        if not _seed_cache(dest, key, r["file"], sha, original):
            os.remove(r["file"])
    if dead:  # on the FIRST new generation: a tombstone hides copies in older generations only, never this
        # publish's own other shards (on the last one it hid changed files re-indexed into an earlier shard)
        gens[first_new]["dead"] = sorted(set(gens[first_new].get("dead", [])) | set(dead))
    man = {"v": 3, "built": time.time(), "scope": list(scope), "catalog_digest": cat_digest, "gens": gens}
    # Folding generations republishes the same catalog snapshot. A slow
    # merge must not make a stale snapshot look newly indexed.
    if manifest is not None and manifest["catalog_digest"] == cat_digest:
        man["built"] = manifest["built"]
    if cold:
        man["cold"] = cold
    dest.put([(MANIFEST, json.dumps(man).encode(), {"kind": "index-manifest"})])
    return man


def build_index(src: Store, dest: Store | None = None, prefixes=("",), jobs: int = 4, work=None, cold=None,
                hot_gens: int = 0) -> dict:
    """Full build of the covered prefixes: new base generations replace the manifest (old gens become orphan entries).
    cold: path prefixes built into their own generations that a search skips unless asked (None: keep the current
    manifest's list). hot_gens: number of non-cold generations (0: `jobs`); fewer, bigger ones mean fewer per query."""
    dest = dest or src
    src.sync()
    if cold is None:
        cold = ((_load_manifest(dest) or {}).get("cold") or [])
    cold = sorted(set(cold))
    rows = catalog_rows(src, prefixes)
    t0 = time.time()
    work = _stage_dir(work)
    tag = "b%d" % int(time.time())
    hot = [r for r in rows if not is_cold(r[0], cold)]
    cr = [r for r in rows if is_cold(r[0], cold)]
    res = _run_build(src.spec, os.path.dirname(src.dir), hot, hot_gens or jobs, work, tag + "h", 0)
    if cr:
        cres = _run_build(src.spec, os.path.dirname(src.dir), cr, jobs, work, tag + "c")
        for r in cres:
            r["cold"] = True
        res += cres
    state = {p: s for p, s, *_ in rows}
    _publish(dest, res, state, tag, "base", [], None, prefixes, digest(rows), cold)
    return {"mode": "full", "entries": len(rows), "gens": len(res), "cold_gens": len(res) - len([r for r in res if not r.get("cold")]),
            "chunks": sum(r["chunks"] for r in res), "index_bytes": sum(r["bytes"] for r in res), "secs": round(time.time() - t0, 1)}


def _first_fold_size(deltas):
    """Only a marked tiered fold can have multiple retained shards."""
    if not deltas:
        return 0
    tag = deltas[0]["key"].rsplit("-", 1)[0]
    if not tag.startswith(PREFIX_KEY + "g-mt"):
        return 1
    count = 1
    for shard in deltas[1:]:
        if shard["key"].rsplit("-", 1)[0] != tag:
            break
        count += 1
    return count


def _retained_size(deltas, small):
    """Optionally keep one oversized tail until its successor also fills.

    No manifest changes. Both writers recompute the same boundary, so
    switching back to two tiers simply rebuilds the original tail.
    """
    keep = _first_fold_size(deltas)
    if os.getenv("MERGE_RETAIN_TAIL") == "1" and keep < len(deltas) and deltas[keep]["files"] > small:
        return keep + 1
    return keep


def update_index(src: Store, dest: Store | None = None, prefixes=("",), jobs: int = 2, work=None, small: int = 0) -> dict:
    """Index changes since the manifest, or since the first delta when replacing
    a tiered tail (small > 0). MERGE_RETAIN_TAIL=1 also retains one oversized
    tail after the first fold. Tombstone removed/changed entries. Fall back to full."""
    dest = dest or src
    src.sync()
    man = _load_manifest(dest)
    if man is None:
        return build_index(src, dest, prefixes, jobs, work)
    scope = tuple(man["scope"] or prefixes)
    # On frequently changing stores, skip the preliminary checksum scan.
    # This loads metadata even for an unchanged index, so keep it opt-in.
    if os.getenv("INDEX_SINGLE_PASS") != "1":
        current, count = catalog_digest(src, scope)
        if current == man["catalog_digest"]:
            return {"mode": "noop", "entries": count, "gens": len(man["gens"])}
    # A writer can commit between reads. Publish the digest of the rows actually used.
    rows = catalog_rows(src, scope)
    cd = digest(rows)
    if cd == man["catalog_digest"]:
        return {"mode": "noop", "entries": len(rows), "gens": len(man["gens"])}
    if small:
        # Diff against the bases and retained deltas. This replaces the tail in
        # the same publish, including its tombstones, without exposing a
        # partial tail. Counts are relative to the retained generations.
        jobs = 1
        kinds = [g["kind"] for g in man["gens"]]
        if "delta" in kinds:
            first = kinds.index("delta")
            keep = _retained_size(man["gens"][first:], small)
            man = dict(man, gens=man["gens"][:first + keep])
    state: dict = {}
    for g in man["gens"]:  # oldest first: a gen's tombstones remove older entries, then its own files are added
        for p in g.get("dead", ()):
            state.pop(p, None)
        # A sharded delta repeats the whole batch in every state file.
        # A retained shard only covers its own inclusive path range.
        state.update((p, sha) for p, sha in _load_state(dest, g).items() if g["lo"] <= p <= g["hi"])
    cur = {p: s for p, s, *_ in rows}
    gone = {p for p in state if p not in cur}
    changed = {p for p in cur if p in state and state[p] != cur[p]}
    todo = [r for r in rows if r[0] not in state or state[r[0]] != r[1]]
    work = _stage_dir(work)
    t0 = time.time()
    tag = "d%d" % int(time.time())
    res = _run_build(src.spec, os.path.dirname(src.dir), todo, jobs, work, tag) if todo else []
    if not res:  # only removals: publish an empty delta so the tombstones live somewhere
        ep = os.path.join(work, tag + "-e.sqlite")
        w = GenWriter(ep); w.close({"lo": "", "hi": ""})
        res = [{"file": ep, "files": 0, "chunks": 0, "bytes": os.path.getsize(ep), "lo": "", "hi": ""}]
    _publish(dest, res, {p: cur[p] for p, *_ in todo}, tag, "delta", sorted(gone | changed), man, man["scope"], cd)
    return {"mode": "incremental", "new_or_changed": len(todo), "removed": len(gone), "gens": len(man["gens"]) + len(res),
            "chunks": sum(r["chunks"] for r in res), "secs": round(time.time() - t0, 1)}


def merge_deltas(src: Store, dest: Store | None = None, jobs: int = 2, work=None, min_deltas: int = 2,
                 small: int = 0) -> dict:
    """Fold every delta generation into one or `jobs` new ones; base generations stay. A search opens every
    generation, and update_index adds one or more per run (124 after 15 days), so query time and cold downloads grow
    without this. The files whose current version lives in a delta are re-indexed from the catalog; every tombstone
    the deltas carried moves to the new generation (it hides old copies in base generations).
    Not compare-and-swap, like update_index: if an update publishes meanwhile and this overwrites its manifest, the
    next update finds those files missing from the manifest's state and indexes them again.
    small > 0 (tiered): while the deltas after the first merged batch hold <= `small` files together, fold only those into one
    generation and keep all shards of the first fold: each cycle then re-indexes a few thousand files, not every delta file,
    and the index stays at base + the first fold + a tail. With MERGE_RETAIN_TAIL=1 keep one additional
    oversized tail until the next tail exceeds the same limit. Each query then opens at most one extra generation.
    Folding a tail is safe: its tombstones only hide older copies."""
    dest = dest or src
    src.sync()
    man = _load_manifest(dest)
    if man is None:
        return {"mode": "none"}
    gens = man["gens"]
    nb = 0
    while nb < len(gens) and gens[nb]["kind"] == "base":
        nb += 1
    deltas = gens[nb:]
    if len(deltas) < min_deltas:
        return {"mode": "noop", "deltas": len(deltas)}
    start = nb
    if small:
        keep = _retained_size(deltas, small)
        tail = deltas[keep:]
        if sum(g["files"] for g in tail) <= small:
            if len(tail) < 2:
                return {"mode": "noop", "deltas": len(deltas)}
            start = nb + keep
    deltas = gens[start:]
    owner: dict = {}  # path -> index of the generation holding its live copy
    for i, g in enumerate(gens):
        for q in g.get("dead", ()):
            owner.pop(q, None)
        # Delta shards share a state file. Only this inclusive range belongs to this shard.
        for q in _load_state(dest, g):
            if g["lo"] <= q <= g["hi"]:
                owner[q] = i
    paths = {q for q, i in owner.items() if i >= start}
    dead = sorted({q for g in deltas for q in g.get("dead", ())})
    rows = [r for r in catalog_rows(src, man["scope"] or ("",)) if r[0] in paths]
    t0 = time.time()
    work = _stage_dir(work)
    tag = "m%d" % int(time.time())
    # Opt in only for oversized full folds. Updates and tail folds
    # always produce one delta, even after the setting is turned off.
    if small:
        if start == nb and os.getenv("MERGE_PARALLEL") == "1":
            tag = f"mt{time.time_ns()}"
        else:
            jobs = 1
    res = _run_build(src.spec, os.path.dirname(src.dir), rows, jobs, work, tag, 4 * SHARD_MIN) if rows else []
    base_man = dict(man, gens=gens[:start])
    state = {q: sh for q, sh, *_ in rows}
    if not res:
        ep = os.path.join(work, tag + "-e.sqlite")
        w = GenWriter(ep); w.close({"lo": "", "hi": ""})
        res = [{"file": ep, "files": 0, "chunks": 0, "bytes": os.path.getsize(ep), "lo": "", "hi": ""}]
    new = _publish(dest, res, state, tag, "delta", dead, base_man, man["scope"], man["catalog_digest"])
    return {"mode": "merged" if start == nb else "merged-tail", "deltas_before": len(gens) - nb, "folded": len(deltas),
            "gens_after": len(new["gens"]), "files": len(rows),
            "tombstones": len(dead), "secs": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- reading
class _Lazy:
    """Read-only sqlite file over Store.read: only the touched 1 MiB blocks are fetched (and disk-cached by Store)."""
    BS = C.BLOCK

    def __init__(self, st: Store, key: str, nblocks_cache: int = 48):
        self.st, self.key = st, key
        self.size = st.locate(key)["size"]
        self.cache: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        self.n = nblocks_cache
        self.fetches = 0

    def block(self, i: int) -> bytes:
        with self.lock:
            b = self.cache.get(i)
            if b is not None:
                self.cache.move_to_end(i)
                return b
        a = i * self.BS
        b = self.st.read(self.key, a, min(a + self.BS, self.size), max_bytes=-1)
        with self.lock:
            self.fetches += 1
            self.cache[i] = b
            while len(self.cache) > self.n:
                self.cache.popitem(last=False)
        return b

    def read(self, amount: int, offset: int) -> bytes:
        end = min(offset + amount, self.size)
        out, pos = [], offset
        while pos < end:
            i = pos // self.BS
            b = self.block(i)
            s = pos - i * self.BS
            e = min(end - i * self.BS, len(b))
            out.append(b[s:e]); pos += e - s
        return b"".join(out)


def _open_lazy_conn(st: Store, key: str):
    import apsw
    lz = _Lazy(st, key)
    name = "tdb_" + uuid.uuid4().hex[:8]

    class F:
        def xRead(s, amount, offset): return lz.read(amount, offset)
        def xFileSize(s): return lz.size
        def xClose(s): pass
        def xLock(s, level): pass
        def xUnlock(s, level): pass
        def xCheckReservedLock(s): return False
        def xFileControl(s, op, ptr): return False
        def xSectorSize(s): return 4096
        def xDeviceCharacteristics(s): return 0
        def xSync(s, flags): pass
        def xWrite(s, data, offset): raise IOError("read-only")
        def xTruncate(s, size): raise IOError("read-only")

    class V(apsw.VFS):
        def __init__(s): super().__init__(name, base="")
        def xAccess(s, pathname, flags): return False
        def xFullPathname(s, n): return n
        def xOpen(s, n, flags): return F()
    v = V()
    c = apsw.Connection(key, flags=apsw.SQLITE_OPEN_READONLY, vfs=name)
    c.cursor().execute("PRAGMA temp_store=MEMORY")
    lz.vfs = v  # keep the VFS alive as long as the connection
    return c, lz


def _have_apsw() -> bool:
    if os.environ.get("TRACEDB_INDEX_LAZY", "1") == "0":
        return False
    try:
        import apsw  # noqa
        return True
    except ImportError:
        return False


class NotCached(Exception):
    """A generation too big to download inside a query and not prefetched yet: the query skips it."""


def _open_gen(st: Store, key: str):
    """-> (connection, lazy-or-None). Lazy via apsw if available, else the prefetched copy cached by content hash.
    A query downloads a missing generation itself only up to TRACEDB_INDEX_INLINE_MAX bytes (default 64 MB): after a
    merge, 0.2-1 GB generations over a slow link stalled every query for minutes (2026-12-02); prefetch owns those."""
    if _have_apsw():
        return _open_lazy_conn(st, key)
    e = st.locate(key)
    local = os.path.join(st.dir, "idx-" + e["sha"][:16] + ".sqlite")
    if not os.path.exists(local):
        if e["size"] > int(os.environ.get("TRACEDB_INDEX_INLINE_MAX", 64 << 20)):
            raise NotCached(key)
        _download(st, key, local)
    # check_same_thread=False: IndexSet queries generations from a thread pool (one connection per gen, never shared)
    return sqlite3.connect(f"file:{local}?mode=ro", uri=True, check_same_thread=False), None


def _download(st: Store, key: str, local: str) -> None:
    tmp = f"{local}.{os.getpid()}.tmp"  # per process: a query and the prefetch timer never truncate each other's file
    try:
        st.read_to_file(key, tmp)
        os.replace(tmp, local)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def prefetch(st: Store, index_store: Store | None = None) -> dict:
    """Download every generation of the current manifest that is not cached yet and delete cached generations the
    manifest no longer lists. Run from a timer (ontology-sync) so a query never pays for a merge's new generations:
    on the laptop the first query after one merge took 55 s, and stale generations had piled up to 4.2 GB."""
    ist = index_store or st
    ist.sync()
    man = _load_manifest(ist)
    if man is None:
        return {"mode": "none"}
    keep, got = set(), 0
    for g in man["gens"]:
        e = ist.locate(g["key"])
        if not e:
            continue
        local = os.path.join(ist.dir, "idx-" + e["sha"][:16] + ".sqlite")
        keep.add(os.path.basename(local))
        if not os.path.exists(local):
            _download(ist, g["key"], local)
            got += 1
    # Never hold the prune lock during downloads. A publisher may have
    # seeded files for a manifest it has not committed yet, or completed
    # a publication while we fetched the previous generation.
    import fcntl
    freed = 0
    with open(os.path.join(ist.dir, ".index-prune.lock"), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass  # Leave cleanup to the next prefetch.
        else:
            if _load_manifest_cached(ist) == man:
                for f in os.listdir(ist.dir):
                    if f.startswith("idx-") and f.endswith(".sqlite") and f not in keep:
                        fp = os.path.join(ist.dir, f)
                        freed += os.path.getsize(fp)
                        os.remove(fp)
    return {"gens": len(man["gens"]), "downloaded": got, "freed_mb": freed >> 20}


def _terms(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+", text)


MAX_LIMIT = 1000        # hard ceiling for --limit (0 = this)
_POOL_MULT = 20         # candidate chunks fetched per wanted hit (was 6; one big file used to eat the pool)
_DUP_POOL_MULT = 40     # candidate chunks scanned for identical-copy lookups under a prefix (was 8)
_DUP_ROWS_MULT = 50     # copies returned per generation per wanted hit (was 4)
_BATCH = 500            # ids per IN (...) query


def _q(text: str) -> str:
    if re.search(r'["*]|\b(AND|OR|NOT|NEAR)\b', text):
        return text
    ws = _terms(text)
    if not ws:
        return '""'
    return " ".join(f'"{w}"' for w in ws[:-1]) + (" " if len(ws) > 1 else "") + f'"{ws[-1]}"*'


def _or_noise(w: str) -> bool:
    """A token too common to OR on its own: one character, or a number of at most 3 digits ("v0.34.0" splits into
    v0, 34, 0). FTS5 ranks every chunk an OR term matches; "0" alone matched millions and one ask took 38 s (2026-12-09)."""
    return len(w) < 2 or (w.isdigit() and len(w) <= 3)


def _or_q(text: str) -> str:
    """The OR fallback of an auto-built query, without noise tokens; '' when only noise is left (the AND query stands)."""
    ws = [w for w in _terms(text) if not _or_noise(w)]
    if len(ws) < 1:
        return ""
    return " OR ".join(f'"{w}"' for w in ws[:-1]) + (" OR " if len(ws) > 1 else "") + f'"{ws[-1]}"*'


def make_snippet(text: str, terms: list[str], width: int = 160) -> str:
    low = text.lower()
    pos = -1
    for t in terms:
        i = low.find(t.lower())
        if i != -1 and (pos == -1 or i < pos):
            pos = i
    if pos == -1:
        return text[:width].replace("\n", " ⏎ ")
    a = max(0, pos - width // 3)
    s = text[a:a + width]
    for t in sorted(set(terms), key=len, reverse=True):
        s = re.sub(re.escape(t), lambda m: "[" + m.group(0) + "]", s, count=3, flags=re.I)
    return (("… " if a else "") + s + (" …" if a + width < len(text) else "")).replace("\n", " ⏎ ")


_SEARCH_THREADS = int(os.environ.get("TRACEDB_SEARCH_THREADS", 8))


class _After:
    """`path in _After(d, i)`: some generation after i tombstones path (d: path -> last tombstoning gen)."""
    __slots__ = ("d", "i")

    def __init__(self, d, i):
        self.d, self.i = d, i

    def __contains__(self, p):
        return self.d.get(p, -1) > self.i


class IndexSet:
    def __init__(self, manifest: dict, index_store: Store, data_store: Store):
        self.man, self.ist, self.dst = manifest, index_store, data_store
        self._conns: dict = {}
        self.skipped: set = set()  # generations this query left out: not prefetched and too big to fetch inline
        self._dead_idx: dict | None = None

    @classmethod
    def open(cls, index_store: Store, data_store: Store | None = None) -> "IndexSet | None":
        man = _load_manifest_cached(index_store)
        return cls(man, index_store, data_store or index_store) if man else None

    @property
    def gens_opened(self) -> int:
        return len(self._conns)

    @property
    def block_fetches(self) -> int:
        return sum(c[1].fetches for c in self._conns.values() if c[1])

    def _conn(self, g):
        c = self._conns.get(g["key"])
        if c is None:
            c = self._conns[g["key"]] = _open_gen(self.ist, g["key"])
        return c[0]

    def cold_skipped(self, prefix: str, cold) -> list:
        """The cold prefixes a search of `prefix` leaves out ([] when cold is on or prefix lies inside one)."""
        cp = self.man.get("cold") or []
        if cold or not cp or is_cold(prefix, cp):
            return []
        return [c for c in cp if c.startswith(prefix)]

    def _gens_for(self, prefix: str, cold=None):
        hi = prefix + "\U0010ffff"
        skip_cold = not cold and not is_cold(prefix, self.man.get("cold") or [])
        return [(i, g) for i, g in enumerate(self.man["gens"]) if g["files"] and g["lo"] < hi and g["hi"] >= prefix
                and not (skip_cold and g.get("cold"))]

    def _dead_after(self, i: int):
        """Paths a later generation tombstones (or holds a newer copy of): one path->last-tombstoning-gen map, built once."""
        if self._dead_idx is None:
            d: dict = {}
            for j, g in enumerate(self.man["gens"]):
                for p in g.get("dead", ()):
                    d[p] = j
            self._dead_idx = d
        d = self._dead_idx
        return _After(d, i)

    def _gen_hits(self, g, q, prefix, n):
        try:
            c = self._conn(g)
        except NotCached:
            self.skipped.add(g["key"])
            return []
        lo, hi, flo, fhi = 1, 1 << 62, 0, 1 << 62
        if prefix:
            r = c.execute("SELECT min(first), max(last), min(id), max(id) FROM files WHERE path>=? AND path<?",
                          (prefix, prefix + "\U0010ffff")).fetchall()[0]
            if r[2] is None:
                return []
            lo, hi, flo, fhi = (r[0] or 1), (r[1] or 0), r[2], r[3]
        out = []
        try:
            # Unary + preserves the FTS score but lets SQLite use its bounded LIMIT
            # sorter instead of asking FTS5 to sort every match before the cutoff.
            rows = c.execute("SELECT rowid, rank FROM chunks WHERE chunks MATCH ? AND rowid BETWEEN ? AND ? ORDER BY +rank LIMIT ?",
                             (q, lo, hi, n)).fetchall() if hi >= lo else []
            if rows:
                meta = {}
                for b in range(0, len(rows), _BATCH):  # batched: a long IN (...) list can exceed SQLITE_MAX_SQL_LENGTH
                    ids = ",".join(str(r[0]) for r in rows[b:b + _BATCH])
                    meta.update({r[0]: r[1:] for r in c.execute(
                        f"SELECT cm.id, f.path, cm.off, cm.rl, f.note FROM cm JOIN files f ON f.id=cm.fid WHERE cm.id IN ({ids})").fetchall()})
                out = [(sc, *meta[rid]) for rid, sc in rows if rid in meta]
            # identical chunks: files holding a copy of an indexed chunk score like the indexed one (restricted to the prefix's files)
            drows = rows if not prefix else c.execute(  # prefix: the indexed copy may live outside it
                "SELECT rowid, rank FROM chunks WHERE chunks MATCH ? ORDER BY +rank LIMIT ?", (q, n * _DUP_POOL_MULT)).fetchall()
        except Exception:
            return out
        if drows:
            sc_of = dict(drows)
            for b in range(0, len(drows), _BATCH):
                ids = ",".join(str(r[0]) for r in drows[b:b + _BATCH])
                for orig, path, off, rl, note in c.execute(
                        f"SELECT d.orig, f.path, d.off, d.rl, f.note FROM dups d JOIN files f ON f.id=d.fid "
                        f"WHERE d.orig IN ({ids}) AND d.fid BETWEEN {int(flo)} AND {int(fhi)} LIMIT {n * _DUP_ROWS_MULT}").fetchall():
                    out.append((sc_of[orig], path, off, rl, note))
        return out

    def _collect(self, gens, q, prefix, pool, drop=()):
        for _, g in gens:  # open serially (download/NotCached bookkeeping), query in parallel: sqlite3 drops the GIL
            try:
                self._conn(g)
            except NotCached:
                self.skipped.add(g["key"])
        lazy = any(self._conns.get(g["key"], (None, None))[1] for _, g in gens)
        if len(gens) > 1 and not lazy:
            with ThreadPoolExecutor(min(len(gens), _SEARCH_THREADS)) as ex:
                per = list(ex.map(lambda ig: self._gen_hits(ig[1], q, prefix, pool), gens))
        else:
            per = [self._gen_hits(g, q, prefix, pool) for _, g in gens]
        hits = []
        for (i, g), gh in zip(gens, per):
            dead = self._dead_after(i)
            for sc, path, off, rl, note in gh:
                if path not in dead and not (drop and is_cold(path, drop)):
                    hits.append((sc, path, off, rl, note))
        hits.sort(key=lambda h: h[0])
        return hits

    def search(self, text: str, prefix: str = "", limit: int = 10, paths_only: bool = False, snippets: bool = True,
               per_file: int = 1, cold: bool | None = None) -> list[dict]:
        """limit <= 0 means MAX_LIMIT. per_file = max hits (distinct chunks) returned per file.
        All terms are ANDed first; if that yields fewer than `limit` hits the same query ORed
        fills the remainder (ranked after every AND hit).
        cold: also search the manifest's cold prefixes (default: env TRACEDB_SEARCH_COLD=1, or a prefix inside one)."""
        limit = MAX_LIMIT if limit <= 0 else min(limit, MAX_LIMIT)
        per_file = max(1, per_file)
        if cold is None:
            cold = os.environ.get("TRACEDB_SEARCH_COLD") == "1"
        drop = self.cold_skipped(prefix, cold)
        gens = self._gens_for(prefix, cold)
        if paths_only:
            return self._search_paths(text, prefix, limit, gens, drop)
        q = _q(text)
        pool = limit * per_file * _POOL_MULT
        queries = [q]
        if q is not text and len(_terms(text)) > 1:  # auto-built AND query: OR version is the fallback/filler
            orq = _or_q(text)
            if orq:
                queries.append(orq)
        out, seen_chunk, per = [], set(), {}
        for qq in queries:
            for sc, path, off, rl, note in self._collect(gens, qq, prefix, pool, drop):
                if (path, off) in seen_chunk or per.get(path, 0) >= per_file:
                    continue
                seen_chunk.add((path, off)); per[path] = per.get(path, 0) + 1
                cmd = (f"tracedb blob-get {path} --start {off} --end {off + 4096}" if note == "blob-head"
                       else f"tracedb get {path} --start {off} --end {off + 4096}")
                out.append({"path": path, "offset": off, "score": round(-sc, 3), "snippet": "", "cmd": cmd, "_rl": rl, "_blob": note == "blob-head"})
                if len(out) >= limit:
                    break
            if len(out) >= limit:
                break
        if snippets:
            self._fill_snippets(out, _terms(text))
        for o in out:
            o.pop("_rl"); o.pop("_blob")
        return out

    def _fill_snippets(self, out, terms):
        """Re-read each hit's bytes (one parallel read_many for the whole page of hits) and cut a snippet around the terms."""
        reqs, raws = {}, {}
        for i, o in enumerate(out):
            n = min(max(o["_rl"], 1), SNIP_FETCH)
            if o["_blob"]:
                try:
                    from .blob import get_blob
                    raws[i] = get_blob(self.dst, o["path"], o["offset"], o["offset"] + n, max_bytes=-1)
                except Exception:
                    pass
            else:
                e = self.dst.locate(o["path"])
                if e:
                    reqs[i] = (o["path"], o["offset"], min(o["offset"] + n, e["size"]))
        if reqs:
            try:
                got = self.dst.read_many(list(reqs.values()), max_bytes=-1)
            except Exception:
                got = {}
            for i, rq in reqs.items():
                if rq in got:
                    raws[i] = got[rq]
        for i, o in enumerate(out):
            raw = raws.get(i)
            if raw is None:
                continue
            txt = "\n".join(t for _, t, _, _ in chunks_of(o["path"], raw, o["offset"], None, False)) or raw.decode("utf8", "replace")
            o["snippet"] = make_snippet(txt, terms)

    def _search_paths(self, text, prefix, limit, gens, drop=()):
        q = _q(text)
        out, seen = [], set()
        for i, g in reversed(gens):
            dead = self._dead_after(i)
            c = self._conn(g)
            try:
                rows = c.execute("SELECT f.path FROM paths JOIN files f ON f.id=paths.rowid WHERE paths MATCH ? "
                                 "AND f.path>=? AND f.path<? ORDER BY rank LIMIT ?",
                                 (q, prefix, prefix + "\U0010ffff", limit * _POOL_MULT)).fetchall()
            except Exception:
                rows = []
            for (p,) in rows:
                if p not in dead and p not in seen and not (drop and is_cold(p, drop)):
                    seen.add(p); out.append({"path": p, "cmd": f"tracedb get {p} --head 4096"})
        return out[:limit]

    def describe(self) -> dict:
        g = self.man["gens"]
        return {"gens": len(g), "files": sum(x["files"] for x in g), "chunks": sum(x["chunks"] for x in g),
                "bytes": sum(x["bytes"] for x in g), "scope": self.man["scope"], "built": self.man["built"]}


_MANI_CACHE: dict = {}


def _load_manifest_cached(st: Store):
    e = st.locate(MANIFEST)
    if not e:
        return None
    k = (id(st), e["sha"])
    if k not in _MANI_CACHE:
        _MANI_CACHE[k] = json.loads(st.read(MANIFEST, max_bytes=1 << 26))
    return _MANI_CACHE[k]
