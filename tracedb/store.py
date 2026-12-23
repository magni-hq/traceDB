"""traceDB: packs + immutable catalog segments + CAS HEAD, with a local SQLite catalog.

Write path (all-git's ordering, minus the multi-writer machinery):
  1. pack(s)    packs/<sha256>.pack   create-only PUT   (invisible until a segment names them)
  2. segment    segments/<sha256>.seg create-only PUT   (immutable catalog delta)
  3. HEAD       compare-and-swap       (the commit point; crash before it leaves harmless orphans)
Read path: local catalog (SQLite, point lookup ~10-50us) -> coalesced ranged GETs of only the blocks needed.
Every read is byte-budgeted so an agent can never accidentally pull a huge amount.
"""
from __future__ import annotations
import hashlib, json, logging, os, random, re, sqlite3, threading, time, zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Iterable, Optional

from .backend import Backend, CASConflict, LocalBackend, S3Backend
from . import codec as C
from . import redact as _redact

log = logging.getLogger("tracedb.store")

PACK_TARGET = 32 << 20
SEG_COMPACT_AT = 64
# HEAD CAS under contention: retry with exponential backoff + full jitter until BOTH the attempt count and the time budget
# are spent. A fixed 10 ms x 20 gave up after ~200 ms, so 8 parallel writers on one box raised 'HEAD CAS kept conflicting'.
CAS_BACKOFF_BASE_S, CAS_BACKOFF_CAP_S = 0.01, 1.0
_sleep = time.sleep          # tests replace it to run many tries without waiting


def _parse_cas_budget(raw: Optional[str]) -> float:
    """TRACEDB_CAS_BUDGET_S, read once at import: a malformed value fails here, by name, not mid-put under contention."""
    if raw is None or raw == "":
        return 60.0
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"TRACEDB_CAS_BUDGET_S={raw!r} is not a number of seconds") from None
    if not (v >= 0 and v != float("inf")):
        raise ValueError(f"TRACEDB_CAS_BUDGET_S={raw!r} must be a finite number >= 0")
    return v


CAS_BUDGET_S = _parse_cas_budget(os.environ.get("TRACEDB_CAS_BUDGET_S"))


def _cas_backoff(attempt: int, t0: float, retries: int) -> None:
    """Sleep before the next HEAD CAS try, or raise once `retries` tries AND the time budget are both used up."""
    if attempt + 1 >= retries and time.monotonic() - t0 >= CAS_BUDGET_S:
        raise RuntimeError(f"HEAD CAS kept conflicting ({attempt + 1} tries, {time.monotonic() - t0:.1f} s)")
    _sleep(random.uniform(0, min(CAS_BACKOFF_CAP_S, CAS_BACKOFF_BASE_S * 2 ** min(attempt, 20))))
MAX_EXTENTS = 64  # past this an append rewrites the file as one extent (bounds per-read request fan-out)
DEFAULT_BUDGET = int(os.environ.get("TRACEDB_MAX_BYTES", 8 << 20))
COALESCE_GAP = int(os.environ.get("TRACEDB_GAP", 64 << 10))


class BudgetExceeded(Exception):
    def __init__(self, plan: "Plan", budget: int):
        self.plan, self.budget = plan, budget
        super().__init__(f"read would fetch {plan.raw_bytes} raw bytes ({plan.fetch_bytes} on the wire, "
                         f"{plan.requests} requests) over budget {budget}; narrow with start/end, head/tail, "
                         f"or pass max_bytes=")


class NotFound(KeyError):
    pass


class CorruptBlock(IOError):
    pass


@dataclass
class Plan:
    paths: int = 0
    raw_bytes: int = 0
    fetch_bytes: int = 0
    requests: int = 0
    items: list = field(default_factory=list)  # (path, start, end)

    def as_dict(self):
        return {"paths": self.paths, "raw_bytes": self.raw_bytes, "fetch_bytes": self.fetch_bytes,
                "requests": self.requests}


SCHEMA = """
CREATE TABLE IF NOT EXISTS entries(
  path TEXT PRIMARY KEY, sha TEXT, size INTEGER, pack TEXT, off INTEGER, clen INTEGER,
  blocks TEXT, codecs TEXT, meta TEXT, exts TEXT) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS entries_sha ON entries(sha);
CREATE TABLE IF NOT EXISTS segs(id TEXT PRIMARY KEY, ord INTEGER);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
"""


# segment line -> (path as JSON, sha, first extent's pack, first extent's offset); flat and multi-extent ("e") rows
_ROW_KEY = re.compile(rb'\{"p":("(?:[^"\\]|\\.)*"),"h":"([0-9a-f]*)","n":\d+,(?:"e":\[\{)?"k":"([^"]*)","o":(\d+)')


# a flat row exactly as _wire_row writes it: its columns are cut out of the line instead of parsed and re-encoded
_FLAT_ROW = re.compile(
    r'\{"p":("(?:[^"\\]|\\.)*"),"h":"([0-9a-f]*)","n":(\d+),"k":"([0-9a-f]*)","o":(\d+),"c":(\d+),'
    r'"b":(\[[\d,]*\]),"x":"([^"\\]*)","m":(\{.*\})\}')

# A reader this many segments behind replays them after a compaction; further behind, it reads the merged segment.
REPLAY_MAX = 5000
_LINEAGE_STEPS = 200  # compactions a reader looks back through to find the catalog it holds

_APPLY_ROWS = 2000  # rows parsed and written at a time while applying a segment


def _seg_lines(blob: bytes):
    """Yield a segment's rows without expanding it whole: the merged segment of a store with millions of rows is
    gigabytes of JSON, and holding it plus its parsed rows could exhaust memory on the first read after a compaction."""
    d, carry, view = zlib.decompressobj(), b"", memoryview(blob)
    for a in range(0, len(blob), 65536):
        data = view[a:a + 65536]
        while data:  # at most 1 MiB out per step, however well the input compresses
            lines = (carry + d.decompress(data, 1 << 20)).split(b"\n")
            data = d.unconsumed_tail
            carry = lines.pop()
            yield from (l for l in lines if l)
    tail = carry + d.flush()
    lines = tail.split(b"\n")
    carry = lines.pop()
    yield from (l for l in lines if l)
    if not d.eof:
        raise IOError("segment incomplete")
    if carry:
        yield carry


def _line_path(quoted: bytes) -> str:
    return json.loads(quoted) if b"\\" in quoted else quoted[1:-1].decode()


class _Unsorted(Exception):
    """A segment whose paths are not strictly ascending cannot be merged against the catalog in one pass."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# env name of a reader's wait for the catalog write lock (seconds) before it answers from the catalog it holds
_READ_LOCK_WAIT = __name__.split(".")[0].upper() + "_READ_LOCK_WAIT"
READ_LOCK_WAIT_S = 5.0


def read_lock_wait() -> float:
    """Seconds a reader waits for the catalog write lock (env, default READ_LOCK_WAIT_S). Invalid values
    and waits outside SQLite's signed 32-bit millisecond range fall back to the default."""
    try:
        v = float(os.environ.get(_READ_LOCK_WAIT, READ_LOCK_WAIT_S))
    except ValueError:
        return READ_LOCK_WAIT_S
    return v if 0 <= v <= (2**31 - 1) / 1000 else READ_LOCK_WAIT_S


class _Rows(list):
    def fetchone(self):
        return self[0] if self else None

    def fetchall(self):
        return list(self)


class _DB:
    """sqlite3 connections abort the process when queried from several threads at once (found by the parallel
    verify). Serialize every call behind one lock and fetch eagerly so no cursor outlives the lock."""

    def __init__(self, conn):
        self._c, self._l = conn, threading.RLock()

    def execute(self, sql, args=()):
        with self._l:
            cur = self._c.execute(sql, args)
            return _Rows(cur.fetchall() if cur.description else [])

    def executemany(self, sql, seq):
        with self._l:
            self._c.executemany(sql, seq)

    def executescript(self, sql):
        with self._l:
            self._c.executescript(sql)

    def commit(self):
        with self._l:
            self._c.commit()

    def close(self):
        with self._l:
            self._c.close()

    def rollback(self):
        with self._l:
            self._c.rollback()

    def begin_write(self, wait_s: Optional[float] = None):
        """Take the catalog's write lock now (BEGIN IMMEDIATE), waiting up to the connection's busy timeout (or wait_s)
        for another process to finish its write. A pending implicit transaction is committed first."""
        with self._l:
            if self._c.in_transaction:
                self._c.commit()
            if wait_s is None:
                self._c.execute("BEGIN IMMEDIATE")
                return
            (prev,), = self._c.execute("PRAGMA busy_timeout").fetchall()
            self._c.execute(f"PRAGMA busy_timeout={int(wait_s * 1000)}")
            try:
                self._c.execute("BEGIN IMMEDIATE")
            finally:
                self._c.execute(f"PRAGMA busy_timeout={int(prev)}")


class Store:
    def __init__(self, backend: Backend, cache_dir: Optional[str] = None, name: str = "default",
                 cache_bytes: int = 2 << 30, workers: int = 64):
        self.b = backend
        self.name = name
        self.workers = workers
        root = cache_dir or os.environ.get("TRACEDB_CACHE") or os.path.expanduser("~/.cache/tracedb")
        self.dir = os.path.join(root, name)
        os.makedirs(os.path.join(self.dir, "blocks"), exist_ok=True)
        self.cache_bytes = cache_bytes
        self._csize: Optional[int] = None  # running cache size; lazily initialised, persisted lazily
        self._cdirty = 0
        # Several processes share this catalog. A full rebuild after a compaction holds the write lock for a while, so a
        # writer waits for it (busy timeout) instead of failing with "database is locked" after sqlite's default 5 s.
        self.db = _DB(sqlite3.connect(os.path.join(self.dir, "catalog.sqlite"), check_same_thread=False,
                                      timeout=float(os.environ.get("TRACEDB_LOCK_WAIT", 600))))
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(entries)")]
        if cols and "exts" not in cols:  # catalog cache from before multi-extent: rebuildable from segments
            self.db.executescript("DROP TABLE entries; DROP TABLE segs;")
        self.db.executescript(SCHEMA)
        self.db.execute("PRAGMA journal_mode=WAL")
        # A rebuild after a compaction writes ~1M rows in one transaction; the WAL file kept that size (300 MB) after
        # every later checkpoint. Truncate it back to 64 MiB once a checkpoint has copied it.
        self.db.execute("PRAGMA journal_size_limit=67108864")
        self.db.execute("PRAGMA synchronous=OFF")  # catalog is a rebuildable cache of immutable segments
        self.db.execute("PRAGMA mmap_size=268435456")
        self._pool = ThreadPoolExecutor(workers)
        self._head_etag: Optional[str] = None
        self._head_ids: list[str] = []
        self._stamp = os.path.join(self.dir, "last_sync")
        self._warmed = False
        self._lock = threading.RLock()
        self._merged_from: dict = {}  # merged segment id -> ids it merged (immutable)
        self.stats = {"requests": 0, "bytes": 0, "cache_hits": 0}

    def close(self):
        """Release the catalog connection and the fetch pool (an unclosed sqlite connection warns at exit)."""
        self._pool.shutdown(wait=True)
        self.db.close()

    # ------------------------------------------------------------------ sync
    def _segment_ids(self) -> list[str]:
        raw, etag = self.b.get_head()
        ids = json.loads(raw)["segments"] if raw else []
        self._head_etag, self._head_ids = etag, list(ids)
        return ids

    def sync_if_stale(self, ttl: Optional[float] = None) -> Optional[dict]:
        """Skip the ~70 ms HEAD round trip if anything (this or another process) synced within ttl seconds
        (env TRACEDB_SYNC_TTL, default 0 = always). The stamp is a file in the cache dir, so separate CLI calls share it."""
        ttl = float(os.environ.get("TRACEDB_SYNC_TTL", 0)) if ttl is None else ttl
        if ttl > 0:
            try:
                last = max(getattr(self, "_last_sync", 0), os.path.getmtime(self._stamp))
            except OSError:
                last = getattr(self, "_last_sync", 0)
            if time.time() - last < ttl:
                return None
        return self.sync(count=False, lock_wait=read_lock_wait())

    def sync(self, count: bool = False, *, lock_wait: Optional[float] = None) -> dict:
        """Pull only segments we do not have. One HEAD GET when nothing changed. Returns {"segments", "new"} and, when
        count, "entries".

        The full COUNT(*) runs after the write lock is released, and only when asked for: on a ~2M-row catalog under IO
        pressure it took minutes cold, and every put paid it under the lock (put -> _append_segment -> sync) only to
        drop the result. Default off: only the sync command, which prints it, asks.

        Several processes share the catalog. Segments are downloaded and verified before the write lock is taken, and
        what is missing is decided again under the lock, so a process that waited for another's sync (or its full
        rebuild after a compaction) applies only what is still missing, usually nothing."""
        res = self._sync_locked(lock_wait)
        if count:
            res["entries"] = self.count()
        return res

    def sync_incremental(self, *, lock_wait: float) -> dict:
        """Apply deltas only. A positive behind count requires a separate full sync
        before the caller can certify freshness. Never stamp a deferred rebuild."""
        return self._sync_locked(lock_wait, defer_rebuild=True)

    def _sync_locked(self, lock_wait: Optional[float], *, defer_rebuild: bool = False) -> dict:
        with self._lock:
            ids = self._segment_ids()
            plan = self._missing(ids)
            if plan is None:
                self._touch_stamp()
                return {"segments": len(ids), "new": 0}
            # A local compactor may have published HEAD but not yet renamed
            # the catalog segments. This hint only affects prefetch. Recheck
            # under the write lock before trusting any of the cached rows.
            replacing, missing = plan
            pending = replacing and self._local_merge(ids)
            replay = self._replay(ids) if replacing and not pending else None
            if replay is not None:
                try:
                    blobs = self._fetch_segments(replay)
                except Exception as e:  # gc removed a merged segment: the merge itself still has every row
                    log.info("sync: cannot replay the segments a compaction merged (%s)", e)
                    replay = None
            if defer_rebuild and replacing and replay is None:
                return {"segments": len(ids), "new": 0, "behind": len(missing)}
            if replay is None:
                blobs = self._fetch_segments(ids[1:] if pending else missing)
            try:
                self.db.begin_write(lock_wait)
            except sqlite3.OperationalError as e:
                # A reader (lock_wait set) whose catalog another process is writing, often a ~1M-row rebuild after a
                # compaction, answers from the catalog it holds instead of queueing behind that write for minutes.
                if lock_wait is None or "locked" not in str(e):
                    raise
                if self.db.execute("SELECT 1 FROM segs LIMIT 1"):
                    log.info("sync: catalog write lock busy for %.0f s, answering from the catalog held", lock_wait)
                    return {"segments": len(ids), "new": 0, "behind": len(plan[1])}
                # A catalog never synced has nothing to answer from: wait the full busy timeout, like a writer.
                self.db.begin_write(None)
            try:
                plan = self._missing(ids)
                if plan and plan[0]:
                    # ids were read before the lock: a process sharing this catalog may have applied a newer segment
                    # meanwhile, which looks like a compaction. Re-read HEAD so only a real one rebuilds; a stale
                    # rebuild cost minutes under the lock and dropped that segment's rows until the next sync.
                    ids = self._segment_ids()
                    plan = self._missing(ids)
                rebuild, new = plan or (False, [])
                if rebuild and replay is not None:  # decided again: another process may have moved the catalog
                    replay = self._replay(ids)
                    if replay is not None and all(i in blobs or i in ids for i in replay):
                        rebuild, new = False, replay
                    else:
                        replay = None
                else:
                    replay = None
                if rebuild and defer_rebuild:
                    # Another process may have changed the local catalog during the fetch.
                    self.db.rollback()
                    return {"segments": len(ids), "new": 0, "behind": len(new)}
                if rebuild and self._local_merge(ids):
                    self.db.execute("DELETE FROM segs")
                    self.db.execute("INSERT INTO segs VALUES(?,0)", (ids[0],))
                    rebuild, new = False, ids[1:]
                late = [i for i in dict.fromkeys(new) if i not in blobs]  # a plan built before another process's rebuild
                blobs.update(self._fetch_segments(late))
                if replay is not None:
                    log.info("sync: replaying %d segment(s) a compaction merged", len(new))
                    for i in new:
                        self._apply_lines(_seg_lines(blobs[i]))
                    self.db.execute("DELETE FROM segs")
                    self.db.executemany("INSERT INTO segs VALUES(?,?)", [(i, n) for n, i in enumerate(ids)])
                elif rebuild:
                    self._rebuild(new, blobs)
                else:
                    for i in new:
                        self._apply_lines(_seg_lines(blobs.pop(i)))
                        self.db.execute("INSERT OR REPLACE INTO segs VALUES(?,?)", (i, ids.index(i)))
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise
            self._touch_stamp()
            return {"segments": len(ids), "new": len(new)}

    def _rebuild(self, ids: list, blobs: dict) -> None:
        """Bring the catalog to exactly what the segments ids hold, writing only rows it does not hold yet.

        HEAD is only appended to or compacted, so the first segment is (nearly) the whole catalog, in path order like
        the catalog itself: one pass over both finds the changed rows and the paths HEAD no longer has, and keeps
        nothing per path. DELETE + re-insert took minutes per reader after every compaction. The segments after it
        are applied as usual: they may restore a path the merge lacks or hold a newer row than the merge."""
        log.info("sync: compaction replaced segments, merging changed rows from %d segment(s)", len(ids))
        self.db.execute("DELETE FROM segs")
        fresh = not self.db.execute("SELECT 1 FROM entries LIMIT 1")
        if fresh:  # sorting the index once at the end beats millions of inserts at random places
            self.db.execute("DROP INDEX IF EXISTS entries_sha")
        for n, i in enumerate(ids):
            blob = blobs.pop(i)
            if n or fresh:
                self._apply_lines(_seg_lines(blob))
            else:
                self.db.execute("SAVEPOINT merge_base")
                try:
                    gone = self._merge_base(blob)
                except _Unsorted:  # only a segment nobody compacted yet, so a small one
                    self.db.execute("ROLLBACK TO merge_base")
                    self.db.execute("DELETE FROM entries")
                    self._apply_lines(_seg_lines(blob))
                else:
                    if gone:
                        log.info("sync: %d entr(ies) not in the merged segment removed", gone)
                self.db.execute("RELEASE merge_base")
            self.db.execute("INSERT OR REPLACE INTO segs VALUES(?,?)", (i, n))
        if fresh:
            self.db.execute("CREATE INDEX entries_sha ON entries(sha)")
        self.db.execute("INSERT OR REPLACE INTO kv VALUES('gone_sweep','1')")

    def _merge_base(self, blob: bytes) -> int:
        """Merge-join a path-ordered segment with the catalog; -> paths dropped. The catalog side is read through its
        own connection: it sees the state before this transaction, and the caller's write lock keeps that current."""
        reader = sqlite3.connect(os.path.join(self.dir, "catalog.sqlite"))
        try:
            held = iter(reader.execute("SELECT path,sha,pack,off FROM entries ORDER BY path"))
            cur, prev, gone, batch, dropped = next(held, None), None, 0, [], []

            def drop(row):
                nonlocal gone
                gone += 1
                dropped.append((row[0],))
                if len(dropped) >= _APPLY_ROWS:
                    self.db.executemany("DELETE FROM entries WHERE path=?", dropped)
                    dropped.clear()

            for l in _seg_lines(blob):
                m = _ROW_KEY.match(l)
                p = _line_path(m.group(1)) if m else json.loads(l)["p"]
                if prev is not None and p <= prev:
                    raise _Unsorted
                prev = p
                while cur is not None and cur[0] < p:
                    drop(cur)
                    cur = next(held, None)
                if cur is not None and cur[0] == p:
                    # (path, sha) is not enough: the same content put again after a change lands in a new pack
                    same = m is not None and (cur[1].encode(), (cur[2] or "").encode(), cur[3]) == \
                        (m.group(2), m.group(3), int(m.group(4)))
                    cur = next(held, None)
                    if same:
                        continue
                batch.append(l)
                if len(batch) >= _APPLY_ROWS:
                    self._apply_lines(batch)
                    batch = []
            while cur is not None:
                drop(cur)
                cur = next(held, None)
            self._apply_lines(batch)
            self.db.executemany("DELETE FROM entries WHERE path=?", dropped)
            return gone
        finally:
            reader.close()

    def _lineage(self, sid: str) -> Optional[list]:
        """The segments a compaction merged into sid, in order, or None when it did not record them."""
        if sid not in self._merged_from:
            try:
                self._merged_from[sid] = json.loads(self.b.get(f"segments/{sid}.from"))
            except Exception:  # each backend has its own "no such key"; without the record the merge is read instead
                return None
            self.stats["requests"] += 1
        return self._merged_from[sid]

    def _replay(self, ids: list) -> Optional[list]:
        """After a compaction: the segments to apply to the catalog held to reach HEAD, or None to rebuild.

        HEAD [merge, tail...] holds the same rows as [what it merged..., tail...]. Expanding the first segment back
        until it is the one this catalog starts with shows which segments it lacks: usually a few small ones, where
        the merge is hundreds of megabytes."""
        have = [sid for sid, in self.db.execute("SELECT id FROM segs ORDER BY ord")]
        if not have or not self.db.execute("SELECT 1 FROM kv WHERE k='gone_sweep' AND v='1'"):
            return None
        log_ids = list(ids)
        for _ in range(_LINEAGE_STEPS):
            if log_ids[:len(have)] == have:
                return log_ids[len(have):]
            merged = self._lineage(log_ids[0])
            if not merged or len(merged) + len(log_ids) - 1 - len(have) > REPLAY_MAX:
                return None
            log_ids = merged + log_ids[1:]
        return None

    def _local_merge(self, ids):
        """Match the exact ordered catalog used to encode this HEAD's first segment."""
        if not ids:
            return False
        proof = self.db.execute("SELECT v FROM kv WHERE k='local_merge'").fetchone()
        if not proof:
            return False
        (encoded,) = proof
        have = [sid for sid, in self.db.execute("SELECT id FROM segs ORDER BY ord")]
        return bool(have and encoded == json.dumps([ids[0], have]) and
                    self.db.execute("SELECT 1 FROM kv WHERE k='gone_sweep' AND v='1'").fetchone())

    def _missing(self, ids: list) -> "Optional[tuple[bool, list]]":
        """(rebuild?, segment ids to apply) against the catalog as it is now, or None when it is current."""
        have = {r[0] for r in self.db.execute("SELECT id FROM segs")}
        rebuild = bool(ids) and not have.issubset(ids)  # compaction replaced segments
        if ids and not rebuild:
            # a catalog synced by code without the gone sweep can hold rows a delete removed from HEAD: one rebuild pass
            swept = self.db.execute("SELECT v FROM kv WHERE k='gone_sweep'").fetchone()
            rebuild = swept is None or swept[0] != "1"
        new = [i for i in ids if rebuild or i not in have]
        return (rebuild, new) if rebuild or new else None

    def _fetch_segments(self, ids: list) -> dict:
        blobs = dict(zip(ids, self._pool.map(lambda i: self.b.get(f"segments/{i}.seg"), ids)))
        self.stats["requests"] += len(ids) + 1
        for i, blob in blobs.items():
            if _sha(blob) != i:
                raise IOError(f"segment {i} corrupt")
        return blobs

    def _latest_row(self, path, ids):
        """Find the last write for one path without changing the shared catalog."""
        needle = json.dumps(path).encode()
        for segment in reversed(ids):
            blob = self._fetch_segments([segment])[segment]
            decoder = zlib.decompressobj()
            carry = b""
            last = None
            # A compacted base can expand to gigabytes. Keep one chunk plus
            # the unfinished row, and check the stream before trusting a hit.
            for offset in range(0, len(blob), 65536):
                data = carry + decoder.decompress(blob[offset:offset + 65536])
                lines = data.split(b"\n")
                if not decoder.eof:
                    carry = lines.pop()
                for line in lines:
                    if not line:
                        continue
                    if needle not in line and b"\\" not in line:
                        continue
                    row = json.loads(line)
                    if row["p"] == path:
                        last = row
            if not decoder.eof:
                raise IOError(f"segment {segment} incomplete")
            if last is not None:
                return last
        return None

    def published_row(self, path):
        """Resample HEAD once after a busy sync and a potentially slow segment scan."""
        ids = self._segment_ids()
        row = self._latest_row(path, ids)
        current = self._segment_ids()
        if ids != current:
            if current[:len(ids)] == ids:
                row = self._latest_row(path, current[len(ids):]) or row
            else:
                row = self._latest_row(path, current)
        if not row or row.get("d"):
            raise NotFound(path)
        return row

    def _touch_stamp(self):
        self._last_sync = time.time()
        try:
            with open(self._stamp, "a"):
                os.utime(self._stamp)
        except OSError:
            pass

    @staticmethod
    def _exts_of(r) -> list:
        """Segment row -> extent list. Old rows (flat k/o/c/b/x) are one extent; new multi-extent rows carry "e"."""
        if "e" in r:
            return r["e"]
        return [{"k": r["k"], "o": r["o"], "c": r["c"], "b": r["b"], "x": r["x"], "r": r["n"]}]

    @staticmethod
    def _wire_row(r) -> dict:
        """Internal row {p,h,n,m,e} -> segment JSON. One extent stays in the original flat format (old readers work)."""
        if len(r["e"]) == 1:
            x = r["e"][0]
            return {"p": r["p"], "h": r["h"], "n": r["n"], "k": x["k"], "o": x["o"], "c": x["c"],
                    "b": x["b"], "x": x["x"], "m": r["m"]}
        return {"p": r["p"], "h": r["h"], "n": r["n"], "e": r["e"], "m": r["m"]}

    def _apply_lines(self, lines) -> None:
        """Apply segment lines in order, a bounded batch at a time."""
        flat, other = [], []
        for l in lines:
            m = _FLAT_ROW.fullmatch(l.decode())
            if m:
                if other:
                    self._apply(other)
                    other = []
                p, h, n, k, o, c, b, x, meta = m.groups()
                flat.append((json.loads(p) if "\\" in p else p[1:-1], h, int(n), k, int(o), int(c), b, x, meta,
                             f'[{{"k":"{k}","o":{o},"c":{c},"b":{b},"x":"{x}","r":{n}}}]'))
            else:
                if flat:
                    self._insert(flat)
                    flat = []
                other.append(json.loads(l))
            if len(flat) + len(other) >= _APPLY_ROWS:
                self._insert(flat)
                self._apply(other)
                flat, other = [], []
        self._insert(flat)
        self._apply(other)

    def _insert(self, rows) -> None:
        self.db.executemany("INSERT OR REPLACE INTO entries VALUES(?,?,?,?,?,?,?,?,?,?)", rows)

    def _apply(self, rows):
        out = []
        for r in rows:
            if r.get("d"):  # tombstone (Store.delete): rows before it in this batch are written first
                if out:
                    self._insert(out)
                    out = []
                self.db.execute("DELETE FROM entries WHERE path=?", (r["p"],))
                continue
            ex = self._exts_of(r)
            f = ex[0]
            out.append((r["p"], r["h"], r["n"], f["k"], f["o"], f["c"], json.dumps(f["b"], separators=(",", ":")),
                        f["x"], json.dumps(r.get("m") or {}, separators=(",", ":")),
                        json.dumps(ex, separators=(",", ":"))))
        self._insert(out)

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM entries").fetchone()[0]

    # ----------------------------------------------------------------- write
    def redactor(self):
        """redact.for_store for this store (a Store built directly has no .spec: its backend's is used)."""
        return _redact.for_store(getattr(self, "spec", None) or getattr(self.b, "spec", None))

    def put(self, items: Iterable[tuple[str, "bytes | str", Optional[dict]]], retries: int = 20,
            compact: bool = True) -> dict:
        """items: (path, bytes | local-file-path, meta). Idempotent: same path+content is a no-op.
        compact=False: never merge the segments here, even past SEG_COMPACT_AT. A merge reads the whole catalog and,
        on a busy store, can lose its CAS for minutes; a writer on a deadline (a timer) leaves it to other writers."""
        # None when off or for the vault store (credentials are stored byte-exact); raises (nothing written) when
        # configured but broken, or when off and this is the main store (opened by spec or built on its backend)
        red = self.redactor()
        rstat = {"items": 0, "terms": 0, "binary_kept": 0}
        extra = {"redact": rstat} if red else {}
        self.sync(count=False)
        known = {}
        todo = []
        for path, data, meta in items:
            if isinstance(data, str):
                with open(data, "rb") as f:
                    data = f.read()
            if red and _redact.applies(path):
                path, kp = red.text(path)
                data, kd = red.data(data)
                rstat["terms"] += kp + kd
                rstat["items"] += bool(kp or kd)
                if b"\0" in data[:_redact.SNIFF]:
                    rstat["binary_kept"] += 1  # bytes left as is: logged in the result, never silent
            h = _sha(data)
            row = self.db.execute("SELECT sha,size,exts,meta FROM entries WHERE path=?", (path,)).fetchone()
            if row and row[0] == h:
                continue
            base = None  # (old_size, old_exts, old_meta) when data strictly extends the stored content
            if row and 0 < row[1] < len(data) and len(json.loads(row[2])) < MAX_EXTENTS \
                    and _sha(memoryview(data)[:row[1]]) == row[0]:
                base = (row[1], json.loads(row[2]), json.loads(row[3]))
            todo.append((path, data, h, meta, base))
        if not todo:
            return {"added": 0, "packs": 0, "bytes": 0, **extra}
        todo.sort(key=lambda t: t[0])  # path order = locality (same dir adjacent in a pack)
        rows, packs, cur, cur_len, wire = [], [], [], 0, 0
        pack_rows: list[dict] = []

        def flush():
            nonlocal cur, cur_len, pack_rows
            if not cur:
                return
            blob = b"".join(cur)
            pid = _sha(blob)
            for r in pack_rows:
                r.pop("_new")["k"] = pid
            packs.append((pid, blob)); rows.extend(pack_rows)
            cur, cur_len, pack_rows = [], 0, []

        for path, data, h, meta, base in todo:
            skip = base[0] if base else 0  # append: only the new tail is encoded and stored
            blocks, codecs, parts = [], [], []
            mv = memoryview(data)
            for i in range(skip, max(len(data), 1), C.BLOCK):
                cdc, cb = C.compress(bytes(mv[i:i + C.BLOCK]))
                blocks.append(len(cb)); codecs.append(cdc); parts.append(cb)
            enc = b"".join(parts)
            if cur and cur_len + len(enc) > PACK_TARGET:
                flush()
            ext = {"k": "", "o": cur_len, "c": len(enc), "b": blocks,
                   "x": ",".join(sorted(set(codecs))) if len(set(codecs)) == 1 else "|".join(codecs),
                   "r": len(data) - skip}
            pack_rows.append({"p": path, "h": h, "n": len(data), "m": meta if meta is not None or not base else base[2],
                              "e": (base[1] if base else []) + [ext], "_new": ext})
            cur.append(enc); cur_len += len(enc)
        flush()
        def up(pb):  # already-existing pack (dedup / old orphan): refresh its age so GC grace protects it
            k = f"packs/{pb[0]}.pack"
            if not self.b.put_if_absent(k, pb[1]):
                self.b.touch(k)
        list(self._pool.map(up, packs))
        wire = sum(len(b) for _, b in packs)
        sid, segs = self._append_segment([self._wire_row(r) for r in rows], retries)
        if compact and len(segs) >= SEG_COMPACT_AT:
            try:
                self.compact()
            except CASConflict:
                pass  # someone committed meanwhile; a later put will compact
        if red and rstat["binary_kept"]:
            log.info("redact: %d binary item(s) kept unredacted", rstat["binary_kept"])
        return {"added": len(rows), "packs": len(packs), "bytes": wire, "segment": sid, **extra}

    def _append_segment(self, wire_rows: list, retries: int) -> tuple:
        """Write one segment of wire rows, append it to HEAD (CAS, retried), sync. -> (segment id, HEAD segments)."""
        seg = zlib.compress("\n".join(json.dumps(r, separators=(",", ":")) for r in wire_rows).encode(), 1)
        sid = _sha(seg)
        if not self.b.put_if_absent(f"segments/{sid}.seg", seg):
            self.b.touch(f"segments/{sid}.seg")
        t0, attempt = time.monotonic(), 0
        while True:
            raw, etag = self.b.get_head()
            segs = json.loads(raw)["segments"] if raw else []
            if sid not in segs:
                segs.append(sid)
            try:
                self.b.cas_head(json.dumps({"v": 1, "segments": segs, "ts": time.time()}).encode(), etag)
                break
            except CASConflict:
                _cas_backoff(attempt, t0, retries)
                attempt += 1
        self.sync(count=False)
        return sid, segs

    def delete(self, paths: Iterable[str], compact: bool = True, retries: int = 20) -> dict:
        """Remove entries. Appends one segment of tombstone rows, then (by default) compacts, so HEAD no longer
        names the deleted paths. Their bytes and the old segments stay in the bucket as orphans until gc.
        A tombstone is a valid empty flat row plus "d": a reader from before this change applies it as an empty
        entry instead of failing, and drops it once it runs this code."""
        self.sync(count=False)
        want = sorted(set(paths))
        have = [p for p in want if self.db.execute("SELECT 1 FROM entries WHERE path=?", (p,)).fetchone()]
        if not have:
            return {"deleted": 0, "missing": len(want)}
        sid, _ = self._append_segment([{"p": p, "h": "", "n": 0, "k": "", "o": 0, "c": 0, "b": [], "x": "", "m": {},
                                        "d": 1} for p in have], retries)
        out = {"deleted": len(have), "missing": len(want) - len(have), "segment": sid}
        if compact:
            out["compacted"] = self.compact(retries).get("segment")  # None: another compaction on this host
        return out

    def compact(self, retries: int = 20) -> dict:
        """Merge all segments into one. Old segments stay (orphans) until GC; HEAD flip is atomic.

        The merge covers the segments HEAD named at the sync that built it (the snapshot). When the CAS loses to an
        append, HEAD still starts with the snapshot, so the new HEAD is the merged segment plus the segments appended
        since, in order: no re-merge. A merge of ~1.7M rows costs ~25 s of CPU and ~4 GB, and puts land every few
        seconds, so re-merging on every conflict never won the CAS and pinned a core per compacting put for minutes.
        Only when HEAD no longer starts with the snapshot (another compaction replaced it) is the merge rebuilt.
        One compaction per cache dir at a time: a second one on this host skips (the first covers its segments)."""
        import fcntl
        claim = open(os.path.join(self.dir, "compact.lock"), "a")
        try:
            try:
                fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log.info("compact: another process on this host is compacting this store; skipped")
                return {"skipped": "compacting elsewhere on this host"}
            return self._compact(retries)
        finally:
            claim.close()

    # _apply writes compact JSON. Only splice the exact single-block shape.
    # Other layouts, including escaped codec names, use the general encoder.
    _single_block = re.compile(
        r'\[\{("k":"[0-9a-f]{64}","o":(?:0|[1-9][0-9]*),"c":(?:0|[1-9][0-9]*),'
        r'"b":\[(?:0|[1-9][0-9]*)\],"x":"[a-z0-9]+"),"r":(?:0|[1-9][0-9]*)\}\]')

    def _encode_catalog(self, rows):
        """Encode the ordered snapshot in one pass, retaining only compressed output."""
        encode = json.JSONEncoder(separators=(",", ":")).encode
        quote = json.encoder.encode_basestring_ascii

        @lru_cache(maxsize=512)
        def metadata(value):
            return encode(json.loads(value))

        compressor = zlib.compressobj(1)
        out = bytearray()
        count = 0
        chunk = bytearray()
        for path, sha, size, meta, exts in rows:
            match = self._single_block.fullmatch(exts)
            if match and len(meta) <= 4096:
                line = '{"p":%s,"h":%s,"n":%s,%s,"m":%s}' % (
                    quote(path), quote(sha), size, match[1], metadata(meta))
            else:
                line = encode(self._wire_row({"p": path, "h": sha, "n": size,
                                              "m": json.loads(meta), "e": json.loads(exts)}))
            chunk.extend((("\n" if count else "") + line).encode())
            if len(chunk) >= 65536:
                out.extend(compressor.compress(chunk))
                chunk.clear()
            count += 1
        if chunk:
            out.extend(compressor.compress(chunk))
        out.extend(compressor.flush())
        return count, bytes(out)

    def _compact(self, retries: int) -> dict:
        t0, attempt = time.monotonic(), 0
        while True:
            # Pin one WAL snapshot before releasing the store lock. A private
            # cursor avoids both shared-connection races and _DB's fetchall.
            reader = sqlite3.connect(os.path.join(self.dir, "catalog.sqlite"))
            try:
                with self._lock:
                    self.sync(count=False)
                    etag, snap = self._head_etag, list(self._head_ids)
                    reader.execute("BEGIN")
                    exact = [sid for sid, in reader.execute("SELECT id FROM segs ORDER BY ord")] == snap
                    cursor = reader.execute("SELECT path,sha,size,meta,exts FROM entries ORDER BY path")
                count, seg = self._encode_catalog(cursor)
            finally:
                reader.close()
            sid = _sha(seg)
            self.b.put_if_absent(f"segments/{sid}.seg", seg)
            if exact:
                # Before HEAD names the merge, so every reader that sees it can replay instead of rebuilding.
                self.b.put_if_absent(f"segments/{sid}.from", json.dumps(snap).encode())
                # Publish the local mapping before the remote swap, never
                # holding the catalog writer across the network request.
                with self._lock:
                    self.db.begin_write()
                    try:
                        self.db.execute("INSERT OR REPLACE INTO kv VALUES('local_merge',?)",
                                        (json.dumps([sid, snap]),))
                        self.db.commit()
                    except BaseException:
                        self.db.rollback()
                        raise
            tail: Optional[list] = []
            while tail is not None:
                try:
                    self.b.cas_head(json.dumps({"v": 1, "segments": [sid] + tail, "ts": time.time()}).encode(), etag)
                    break
                except CASConflict:
                    _cas_backoff(attempt, t0, retries)
                    attempt += 1
                    raw, etag = self.b.get_head()
                    cur = json.loads(raw)["segments"] if raw else []
                    # appended to since the snapshot: keep the merge, carry the new segments after it
                    tail = cur[len(snap):] if cur[:len(snap)] == snap else None
            if tail is not None:
                break
        self._adopt_merge(sid, snap, tail)
        self.sync(count=False)
        return {"entries": count, "segment": sid, "spliced": len(tail)}

    def _adopt_merge(self, sid: str, snap: list, tail: list) -> bool:
        """The merged segment holds the rows this catalog held for snap, so a catalog still on snap (plus any of the
        spliced tail) only renames its segments. Without this the compactor's own sync rebuilt the shared catalog
        (~1.7M rows, minutes under the write lock) and every writer on the host waited. False = catalog moved on."""
        with self._lock:
            self.db.begin_write()
            try:
                have = {r[0] for r in self.db.execute("SELECT id FROM segs")}
                if not set(snap) <= have <= set(snap) | set(tail):
                    self.db.rollback()
                    return False
                ids = [sid] + tail
                self.db.executemany("DELETE FROM segs WHERE id=?", [(i,) for i in snap])
                self.db.executemany("INSERT OR REPLACE INTO segs VALUES(?,?)",
                                    [(i, n) for n, i in enumerate(ids) if n == 0 or i in have])
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise
        return True

    # ------------------------------------------------------------------ read
    def locate(self, path: str) -> Optional[dict]:
        r = self.db.execute("SELECT path,sha,size,pack,off,clen,blocks,codecs,meta,exts FROM entries WHERE path=?",
                            (path,)).fetchone()
        return self._row(r) if r else None

    def locate_sha(self, sha: str) -> list[dict]:
        return [self._row(r) for r in self.db.execute(
            "SELECT path,sha,size,pack,off,clen,blocks,codecs,meta,exts FROM entries WHERE sha=?", (sha,))]

    @staticmethod
    def _row(r):
        return {"path": r[0], "sha": r[1], "size": r[2], "pack": r[3], "off": r[4], "clen": r[5],
                "blocks": json.loads(r[6]), "codecs": r[7], "meta": json.loads(r[8]), "exts": json.loads(r[9])}

    def ls(self, prefix: str = "", limit: int = 1000, glob: Optional[str] = None) -> list[dict]:
        hi = prefix + "\U0010ffff"
        q = "SELECT path,size,sha,meta FROM entries WHERE path>=? AND path<?"
        a = [prefix, hi]
        if glob:
            q += " AND path GLOB ?"; a.append(glob)
        q += " ORDER BY path LIMIT ?"; a.append(limit)
        return [{"path": p, "size": s, "sha": h, "meta": json.loads(m)} for p, s, h, m in self.db.execute(q, a)]

    def summary(self, prefix: str = "", depth: int = 1) -> list[dict]:
        """Subtree aggregates (files, bytes, newest meta ts) at `depth` path segments below prefix."""
        out: dict[str, list] = {}
        hi = prefix + "\U0010ffff"
        for p, n in self.db.execute("SELECT path,size FROM entries WHERE path>=? AND path<?", (prefix, hi)):
            rest = p[len(prefix):].lstrip("/")
            parts = rest.split("/")
            key = prefix + ("/" if prefix and not prefix.endswith("/") else "") + "/".join(parts[:depth]) \
                if len(parts) > depth else p
            e = out.setdefault(key, [0, 0]); e[0] += 1; e[1] += n
        return [{"prefix": k, "files": v[0], "bytes": v[1]} for k, v in sorted(out.items())]

    def plan(self, reqs: list, ) -> Plan:
        """reqs: list of path | (path, start, end). Computes cost without fetching."""
        pl = Plan()
        spans = []  # (pack, a, b) wire spans
        for rq in reqs:
            path, start, end = (rq, 0, None) if isinstance(rq, str) else (rq[0], rq[1] or 0, rq[2] if len(rq) > 2 else None)
            e = self.locate(path)
            if e is None:
                raise NotFound(path)
            if end is None or end > e["size"]:
                end = e["size"]
            if start < 0:
                start = max(0, e["size"] + start)
            start = min(start, end)
            pl.paths += 1; pl.raw_bytes += end - start
            pl.items.append((path, start, end))
            for pk, off, cl, *_ in self._blocks_for(e, start, end):
                spans.append((pk, off, off + cl))
        pl.fetch_bytes, pl.requests = self._coalesce_stats(spans)
        return pl

    @staticmethod
    def _blocks_for(e, start, end):
        """yield (pack, abs_pack_offset, clen, extent_idx, block_idx) for every block covering raw [start,end).
        An entry is a list of extents laid end to end in raw space; blocks are per extent (1 MiB from the extent's
        own start), so an extent boundary need not be block aligned."""
        if e["size"] == 0 or end <= start:
            return
        rb = 0
        for xi, x in enumerate(e["exts"]):
            rl = x["r"]
            s, t = max(start, rb) - rb, min(end, rb + rl) - rb
            rb += rl
            if t <= s:
                continue
            offs, o = [], x["o"]
            for cl in x["b"]:
                offs.append((o, cl)); o += cl
            for bi in range(s // C.BLOCK, min((t - 1) // C.BLOCK, len(offs) - 1) + 1):
                yield x["k"], offs[bi][0], offs[bi][1], xi, bi

    @staticmethod
    def _merge(spans):
        spans = sorted(set(spans))
        merged: list[list] = []
        for pk, a, b in spans:
            if merged and merged[-1][0] == pk and a - merged[-1][2] <= COALESCE_GAP:
                merged[-1][2] = max(merged[-1][2], b)
            else:
                merged.append([pk, a, b])
        return merged

    def _coalesce_stats(self, spans):
        m = self._merge(spans)
        uncached = [x for x in m if not self._cached(x)]
        return sum(b - a for _, a, b in uncached), len(uncached)

    # block-range cache: key = pack/off-end
    def _cpath(self, pk, a, b):
        return os.path.join(self.dir, "blocks", pk[:2], f"{pk}.{a}-{b}")

    def _cached(self, x):
        return os.path.exists(self._cpath(*x))

    def _fetch_span(self, x, *, populate=True):
        pk, a, b = x
        cp = self._cpath(pk, a, b)
        try:
            with open(cp, "rb") as f:
                self.stats["cache_hits"] += 1
                d = f.read()
            try:
                os.utime(cp, None)  # LRU: refresh atime explicitly (noatime/relatime mounts)
            except OSError:
                pass
            return d
        except FileNotFoundError:
            pass
        data = self.b.get(f"packs/{pk}.pack", a, b)
        self.stats["requests"] += 1; self.stats["bytes"] += len(data)
        if not populate:
            return data
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        tmp = cp + f".{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, cp)
        self._cache_added(len(data))
        return data

    # ---- bounded block cache: running counter + batch LRU eviction (no directory walk per read)
    def _csize_file(self):
        return os.path.join(self.dir, "blocks", ".size")

    def _cache_walk(self):
        out = []
        for dp, _, fs in os.walk(os.path.join(self.dir, "blocks")):
            for f in fs:
                if f.startswith(".") or f.endswith(".tmp"):
                    continue
                full = os.path.join(dp, f)
                try:
                    st = os.stat(full)
                except FileNotFoundError:
                    continue
                out.append((max(st.st_atime, st.st_mtime), st.st_size, full))
        return out

    def _cache_added(self, n: int) -> None:
        if not self.cache_bytes or self.cache_bytes < 0:
            return
        with self._lock:
            if self._csize is None:
                try:
                    with open(self._csize_file()) as f:
                        self._csize = int(f.read()) + n
                except (OSError, ValueError):
                    self._csize = sum(x[1] for x in self._cache_walk())
            else:
                self._csize += n
            self._cdirty += 1
            if self._csize > self.cache_bytes * 1.1:
                self.evict_cache()
            elif self._cdirty >= 256:
                self._cache_persist()

    def _cache_persist(self):
        self._cdirty = 0
        try:
            with open(self._csize_file(), "w") as f:
                f.write(str(self._csize or 0))
        except OSError:
            pass

    def evict_cache(self, target: float = 0.8) -> int:
        """Delete least-recently-used cached ranges until size <= target*cache_bytes. Returns bytes freed."""
        with self._lock:
            files = sorted(self._cache_walk())
            total = sum(x[1] for x in files)
            goal = int(self.cache_bytes * target)
            freed = 0
            for _, sz, full in files:
                if total - freed <= goal:
                    break
                try:
                    os.unlink(full); freed += sz
                except FileNotFoundError:
                    pass
            self._csize = total - freed
            self._cache_persist()
            return freed

    def read_files(self, entries, max_bytes: Optional[int] = None):
        """Yield (path, bytes) for a listing in batches. Each read enforces its own raw byte budget."""
        budget = DEFAULT_BUDGET if max_bytes is None else max_bytes

        def fetch(paths):
            for (path, _, _), data in self.read_many(paths, max_bytes).items():
                yield path, data

        batch = []
        size = 0
        for e in entries:
            if batch and budget >= 0 and size + e["size"] > budget:
                yield from fetch(batch)
                batch = []
                size = 0
            batch.append(e["path"])
            size += e["size"]
        if batch:
            yield from fetch(batch)

    def read_many(self, reqs: list, max_bytes: Optional[int] = None, *, populate=True) -> dict:
        """Parallel, coalesced, budgeted read. Returns {(path,start,end)->bytes}. Budget applies to raw bytes.

        Set populate=False to reuse hits without storing new ranges in the block cache.
        """
        budget = DEFAULT_BUDGET if max_bytes is None else max_bytes
        pl = self.plan(reqs)
        if budget >= 0 and pl.raw_bytes > budget:
            raise BudgetExceeded(pl, budget)
        spans = []
        per_item = []
        for path, start, end in pl.items:
            e = self.locate(path)
            bl = list(self._blocks_for(e, start, end))
            per_item.append((e, start, end, bl))
            spans += [(pk, off, off + cl) for pk, off, cl, _, _ in bl]
        merged = self._merge(spans)
        if len(merged) >= 8 and not self._warmed:  # parallel TLS handshakes once; metadata-only commands never pay for them
            self._warmed = True
            self.b.warm(min(self.workers, len(merged)))
        fetch = self._fetch_span if populate else partial(self._fetch_span, populate=False)
        blobs = dict(zip(map(tuple, merged), self._pool.map(fetch, map(tuple, merged))))

        import bisect
        by_pack: dict = {}
        for (mp, ma, mb), d in blobs.items():
            by_pack.setdefault(mp, []).append((ma, mb, d))
        for v in by_pack.values():
            v.sort(key=lambda t: t[0])
        starts = {k: [t[0] for t in v] for k, v in by_pack.items()}

        def cut(pk, a, b):
            v = by_pack.get(pk, [])
            i = bisect.bisect_right(starts.get(pk, []), a) - 1
            if i >= 0 and v[i][0] <= a and b <= v[i][1]:
                return v[i][2][a - v[i][0]:b - v[i][0]]
            raise AssertionError("span missing")
        out = {}
        for e, start, end, bl in per_item:
            raw = {}  # (extent, block) -> decompressed
            for pk, off, cl, xi, bi in bl:
                x = e["exts"][xi]
                cdc = x["x"].split("|") if "|" in x["x"] else [x["x"]] * len(x["b"])
                try:
                    blk = C.decompress(cdc[bi], cut(pk, off, off + cl))
                    want = min(C.BLOCK, x["r"] - bi * C.BLOCK)
                    if len(blk) != want:
                        raise CorruptBlock(f"block {bi} of {e['path']}: {len(blk)} bytes, expected {want}")
                except Exception as ex:
                    self._evict(pk, off, off + cl)
                    if isinstance(ex, CorruptBlock):
                        raise
                    raise CorruptBlock(f"block {bi} of {e['path']} does not decompress: {ex}") from ex
                raw[(xi, bi)] = blk
            buf, rb = bytearray(), 0
            for xi, x in enumerate(e["exts"]):
                s, t = max(start, rb) - rb, min(end, rb + x["r"]) - rb
                rb += x["r"]
                if t <= s:
                    continue
                piece = b"".join(raw[(xi, bi)] for bi in range(s // C.BLOCK, (t - 1) // C.BLOCK + 1))
                base = (s // C.BLOCK) * C.BLOCK
                buf += piece[s - base:t - base]
            data = bytes(buf)
            if start == 0 and end == e["size"] and _sha(data) != e["sha"]:  # whole file: content hash is cheap
                for pk, off, cl, _, _ in bl:
                    self._evict(pk, off, off + cl)
                raise CorruptBlock(f"{e['path']}: content hash mismatch")
            out[(e["path"], start, end)] = data
        return out

    def _evict(self, pk, a, b):
        """Drop cached ranges overlapping a bad block so a repaired pack is re-fetched."""
        d = os.path.join(self.dir, "blocks", pk[:2])
        try:
            for f in os.listdir(d):
                if f.startswith(pk + ".") and f.endswith(tuple("0123456789")):
                    x, y = f[len(pk) + 1:].split("-")
                    if int(x) < b and a < int(y):
                        os.unlink(os.path.join(d, f))
        except (OSError, ValueError):
            pass

    def read(self, path: str, start: int = 0, end: Optional[int] = None, max_bytes: Optional[int] = None) -> bytes:
        r = self.read_many([(path, start, end)], max_bytes)
        return next(iter(r.values()))

    def read_to_file(self, path: str, out: str, workers: int = 12, piece: int = 16 << 20) -> int:
        """Stream a (possibly multi-GB) entry to a local file with bounded memory (~workers x piece), parallel ranges.
        `read()` of a 4 GB entry holds ~3 copies in RAM; this holds a few pieces. Returns bytes written."""
        from concurrent.futures import ThreadPoolExecutor
        e = self.locate(path)
        if e is None:
            raise NotFound(path)
        size = e["size"]
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd, size)

            def one(a):
                b = min(a + piece, size)
                d = self.read_many([(path, a, b)], max_bytes=-1)[(path, a, b)]
                os.pwrite(fd, d, a)
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(one, range(0, size, piece)))
        finally:
            os.close(fd)
        return size

    def head(self, path: str, n: int = 4096) -> bytes:
        return self.read(path, 0, n, max_bytes=max(n, 1))

    def tail(self, path: str, n: int = 4096) -> bytes:
        return self.read(path, -n, None, max_bytes=max(n, 1))

    # ---------------------------------------------------------------- verify
    def verify(self, deep: bool = False) -> dict:
        """Every catalog entry's pack exists and is large enough; deep also re-hashes content."""
        self.sync(count=False)
        packs = {}
        for (ex,) in self.db.execute("SELECT exts FROM entries"):
            for x in json.loads(ex):
                packs[x["k"]] = max(packs.get(x["k"], 0), x["o"] + x["c"])
        missing, short = [], []
        for pk, need in packs.items():
            sz = self.b.size(f"packs/{pk}.pack")
            if sz is None:
                missing.append(pk)
            elif sz < need:
                short.append(pk)
        bad, errors = [], []
        if deep:
            rows = list(self.db.execute("SELECT path,sha FROM entries"))

            def check(row):
                p, h = row
                for attempt in range(4):
                    try:
                        return ("ok" if _sha(self.read(p, max_bytes=-1)) == h else "bad", p, None)
                    except CorruptBlock as ex:  # real integrity failure: never retried away
                        return ("bad", p, str(ex))
                    except Exception as ex:  # network/transient: retry, then report as an ERROR, not as corruption
                        err = f"{type(ex).__name__}: {ex}"
                        time.sleep(0.2 * (attempt + 1))
                return ("error", p, err)
            with ThreadPoolExecutor(16) as ex:  # own pool: read_many uses self._pool, nesting would deadlock
                for kind, p, why in ex.map(check, rows):
                    if kind == "bad":
                        bad.append(p)
                    elif kind == "error":
                        errors.append({"path": p, "error": why})
        return {"entries": self.count(), "packs": len(packs), "missing_packs": missing, "short_packs": short,
                "bad_content": bad, "errors": errors, "ok": not (missing or short or bad or errors)}

    def gc(self, grace_seconds: float = 3600, dry_run: bool = True) -> dict:
        """Delete unreferenced packs/segments older than grace. See tracedb/gc.py."""
        from .gc import gc
        return gc(self, grace_seconds, dry_run)

    def export_catalog(self) -> Iterable[dict]:
        """Plain listing for siloed consumers (ontolagni): path, sha, size, meta. No tracedb code needed to read."""
        for p, h, n, m in self.db.execute("SELECT path,sha,size,meta FROM entries ORDER BY path"):
            yield {"path": p, "sha": h, "size": n, "meta": json.loads(m)}


def open_store(spec: str, name: Optional[str] = None, **kw) -> Store:
    """spec: local dir path, or s3://bucket/prefix[?profile=x&region=y]."""
    if spec.startswith("s3://"):
        rest, _, q = spec[5:].partition("?")
        bucket, _, prefix = rest.partition("/")
        opts = dict(x.split("=", 1) for x in q.split("&") if x)
        be = S3Backend(bucket, prefix, profile=opts.get("profile"), region=opts.get("region"))
        nm = name or f"s3-{bucket}-{prefix.strip('/').replace('/', '_')}"
    else:
        be = LocalBackend(spec)
        nm = name or "local-" + hashlib.sha256(os.path.abspath(spec).encode()).hexdigest()[:10]
    st = Store(be, name=nm, **kw)
    st.spec = spec
    return st
