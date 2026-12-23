import json, os, random, sys, threading, time
import pytest
from tracedb import Store, LocalBackend, BudgetExceeded, NotFound
from tracedb.backend import CASConflict


@pytest.fixture(autouse=True)
def _close_stores(monkeypatch):
    """Close each catalog a test opened; under -W error a leaked sqlite handle fails the test."""
    made = []
    orig_init = Store.__init__

    def recording_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        made.append(self)
    monkeypatch.setattr(Store, "__init__", recording_init)
    yield
    for st_ in made:
        st_.close()


@pytest.fixture
def st(tmp_path):
    return Store(LocalBackend(tmp_path / "bucket"), cache_dir=str(tmp_path / "cache"), name="t")


def mk(n=50, seed=0):
    r = random.Random(seed)
    return {f"c/seat{i%5}/job{i}.jsonl": ("".join(f'{{"i":{j},"t":"{r.random()}"}}\n' for j in range(30))).encode()
            for i in range(n)}


def test_roundtrip_and_ls(st):
    d = mk()
    st.put((p, b, {"k": "x"}) for p, b in d.items())
    for p, b in d.items():
        assert st.read(p) == b
    assert [x["path"] for x in st.ls("c/seat1/")] == sorted(p for p in d if p.startswith("c/seat1/"))
    assert st.locate("c/seat0/job0.jsonl")["meta"] == {"k": "x"}


def test_idempotent_put(st):
    d = mk(10)
    r1 = st.put((p, b, None) for p, b in d.items())
    r2 = st.put((p, b, None) for p, b in d.items())
    assert r1["added"] == 10 and r2["added"] == 0
    assert len(list(st.b.list("segments/"))) == 1


def test_budget_blocks_big_pull_and_plan_is_free(st):
    big = os.urandom(3 << 20)
    st.put([("big.bin", big, None)])
    before = st.stats["requests"]
    pl = st.plan(["big.bin"])
    assert pl.raw_bytes == 3 << 20 and st.stats["requests"] == before
    with pytest.raises(BudgetExceeded):
        st.read("big.bin", max_bytes=1 << 20)
    with pytest.raises(BudgetExceeded):
        list(st.read_files(st.ls(), max_bytes=1 << 20))
    assert st.stats["requests"] == before
    assert st.read("big.bin", max_bytes=-1) == big


def test_range_reads_fetch_only_needed_blocks(st):
    big = os.urandom(6 << 20)
    st.put([("big.bin", big, None)])
    b0 = st.stats["bytes"]
    got = st.read("big.bin", 4_500_000, 4_500_100)
    assert got == big[4_500_000:4_500_100]
    assert st.stats["bytes"] - b0 <= (1 << 20) + 16  # one block, not 6 MiB
    assert st.tail("big.bin", 10) == big[-10:]
    assert st.head("big.bin", 10) == big[:10]


def test_cache_serves_repeat(st):
    d = mk(5); st.put((p, b, None) for p, b in d.items())
    p = next(iter(d)); st.read(p); r = st.stats["requests"]
    st.read(p)
    assert st.stats["requests"] == r


def test_empty_and_missing(st):
    st.put([("e", b"", None)])
    assert st.read("e") == b""
    with pytest.raises(NotFound):
        st.read("nope")


def test_orphan_pack_invisible_until_head_flip(st):
    st.b.put_if_absent("packs/" + "a" * 64 + ".pack", b"junk")
    st.b.put_if_absent("segments/" + "b" * 64 + ".seg", b"junk")  # crash after seg, before HEAD
    st.sync()
    assert st.count() == 0
    st.put([("x", b"hello" * 100, None)])
    assert st.read("x") == b"hello" * 100


def test_second_client_syncs_incrementally(tmp_path):
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b")
    a.put([("one", b"1" * 1000, None)])
    assert b.sync()["new"] == 1
    a.put([("two", b"2" * 1000, None)])
    r = b.sync(count=True)
    assert r["new"] == 1 and r["entries"] == 2
    assert b.read("two") == b"2" * 1000


def test_concurrent_writers_lose_nothing(tmp_path):
    be = LocalBackend(tmp_path / "b")
    stores = [Store(be, cache_dir=str(tmp_path / f"c{i}"), name=f"w{i}") for i in range(8)]
    def w(i):
        for j in range(5):
            stores[i].put([(f"w{i}/f{j}", f"{i}-{j}".encode() * 50, None)])
    errs = []                                       # a writer whose put raised must fail the test, not vanish
    old, threading.excepthook = threading.excepthook, lambda a: errs.append(f"{a.exc_type.__name__}: {a.exc_value}")
    try:
        ts = [threading.Thread(target=w, args=(i,)) for i in range(8)]
        [t.start() for t in ts]; [t.join() for t in ts]
    finally:
        threading.excepthook = old
    assert errs == []
    chk = Store(be, cache_dir=str(tmp_path / "chk"), name="chk"); chk.sync()
    assert chk.count() == 40
    assert all(chk.read(f"w{i}/f{j}") == f"{i}-{j}".encode() * 50 for i in range(8) for j in range(5))


def test_compact_segment_metadata_cache_boundary(st):
    from unittest.mock import patch

    block = dict(k="a" * 64, o=0, c=1, b=[1], x="raw", r=1)
    extents = json.dumps([block], separators=(",", ":"))
    values = [json.dumps({"id": i}) for i in range(513)]
    # Fill 512 slots, refresh the oldest, overflow, then revisit the evicted key.
    keys = [*range(512), 0, 512, 1]
    rows = [(str(i), "b" * 64, 1, values[key], extents) for i, key in enumerate(keys)]
    with patch("tracedb.store.json.loads", wraps=json.loads) as parse:
        st._encode_catalog(rows)
        assert [call.args[0] for call in parse.call_args_list] == values + [values[1]]
        st._encode_catalog(rows[:1])
        assert parse.call_count == 515  # separate merges do not retain metadata


@pytest.mark.parametrize("first,split", [(65535, False), (65536, True), (65537, True)])
def test_catalog_compression_batches_complete_rows(st, monkeypatch, first, split):
    import zlib

    compressor = zlib.compressobj(1)
    sizes = []

    class Recorder:
        def compress(self, data):
            sizes.append(len(data))
            return compressor.compress(data)

        def flush(self):
            return compressor.flush()

    monkeypatch.setattr(zlib, "compressobj", lambda level: Recorder())
    overhead = len(json.dumps({"p": "", "h": "x", "n": 0, "e": [], "m": {}}, separators=(",", ":")))
    paths = ["a" * (first - overhead), "b" * 70000, "c", "d"]
    lines = [json.dumps({"p": p, "h": "x", "n": 0, "e": [], "m": {}}, separators=(",", ":")).encode()
             for p in paths]
    expected = zlib.compress(b"\n".join(lines), 1)
    assert st._encode_catalog((p, "x", 0, "{}", "[]") for p in paths) == (len(paths), expected)
    chunks = [first, 1 + len(lines[1])] if split else [first + 1 + len(lines[1])]
    assert sizes == chunks + [2 + len(lines[2]) + len(lines[3])]


def test_compact_segment_exact_bytes(st, monkeypatch):
    import zlib
    from unittest.mock import Mock

    block = dict(k="a" * 64, o=0, c=12, b=[12], x="zstd", r=40)
    rows = []
    expected = []
    def add(extents, meta):
        path = 'dir/"\\\n\u2603' + str(len(rows))
        raw = dict(p=path, h="b" * 64, n=40, e=extents, m=meta)
        expected.append(json.dumps(Store._wire_row(raw), separators=(",", ":")))
        rows.append((path, raw["h"], 40, json.dumps(meta, separators=(",", ":")),
                     json.dumps(extents, separators=(",", ":"))))

    for i in range(1000):
        add([dict(block, o=i)], {"tag": 'quoted "\u00e9\n'})
    add([block], {"v": "a" * 4088})  # 4096 bytes with JSON framing
    add([block], {"v": "a" * 4089})
    add([block, block], {"multi": True})
    add([dict(block, b=[4, 8], x="raw|zstd")], {})
    add([dict(block, x='"escaped')], {})
    add([dict(reversed(list(block.items())))], {})
    fallback = Mock(wraps=st._wire_row)
    monkeypatch.setattr(st, "_wire_row", fallback)
    count, segment = st._encode_catalog(iter(rows))
    assert count == len(rows)
    assert segment == zlib.compress("\n".join(expected).encode(), 1)
    assert fallback.call_count == 5
    assert st._encode_catalog(iter(())) == (0, zlib.compress(b"", 1))


@pytest.mark.parametrize("meta,exts", [
    ('{"tag":1}\n{"tag":2}', '[{"k":"' + 'b' * 64 + '","o":0,"c":1,"b":[1],"x":"raw","r":1}]'),
    ("{}", '[{"k":"' + 'b' * 64 + '","o":01,"c":1,"b":[1],"x":"raw","r":1}]'),
])
def test_compact_segment_rejects_invalid_json(st, meta, exts):
    with pytest.raises(json.JSONDecodeError):
        st._encode_catalog([("file", "a" * 64, 1, meta, exts)])


def test_compact_segment_published_count_and_order(st):
    import zlib
    st.put([("z", b"one", {}), ("a", b"two", {"tag": "value"})])
    st.put([("z", b"three", {})])
    result = st.compact()
    assert result["entries"] == 2
    blob = st.b.get("segments/" + result["segment"] + ".seg")
    assert [json.loads(line)["p"] for line in zlib.decompress(blob).splitlines()] == ["a", "z"]


def test_compact_preserves_everything(st):
    d = mk(20)
    for i, (p, b) in enumerate(d.items()):
        st.put([(p, b, None)])
    n = len(json.loads(st.b.get("HEAD"))["segments"])
    assert n == 20
    st.compact()
    assert len(json.loads(st.b.get("HEAD"))["segments"]) == 1
    assert st.verify(deep=True)["ok"]
    assert all(st.read(p) == b for p, b in d.items())


def test_verify_detects_missing_pack(st):
    st.put([("x", os.urandom(5000), None)])
    pk = st.locate("x")["pack"]
    os.unlink(os.path.join(st.b.root, f"packs/{pk}.pack"))
    r = st.verify()
    assert not r["ok"] and r["missing_packs"] == [pk]


def test_lookup_is_fast(st):
    paths = [f"d{i%100}/f{i}" for i in range(5000)]
    st.put((p, b"x" * 200, None) for p in paths)
    t = time.perf_counter()
    for i in range(2000):
        assert st.locate(paths[(i * 7) % 5000]) is not None
    per = (time.perf_counter() - t) / 2000
    assert per < 0.001  # <1 ms (typically ~20us)


def test_corrupt_segment_rejected(tmp_path):
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    a.put([("one", b"1" * 100, None)])
    sid = json.loads(be.get("HEAD"))["segments"][0]
    with open(os.path.join(be.root, f"segments/{sid}.seg"), "ab") as f:
        f.write(b"x")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b")
    with pytest.raises(IOError):
        b.sync()


def test_sync_after_foreign_compaction_upserts_only_changes(tmp_path):
    """Another process compacts while this one holds a synced catalog: sync must keep every entry, pick up the
    rows it had not seen, and rewrite none of the rows it already holds (no DELETE + full rebuild)."""
    b = LocalBackend(tmp_path / "bucket")
    a = Store(b, cache_dir=str(tmp_path / "ca"), name="t")
    c = Store(b, cache_dir=str(tmp_path / "cc"), name="t")
    d = mk(12)
    items = list(d.items())
    for p, x in items[:8]:
        a.put([(p, x, None)])
    a.sync()
    for p, x in items[8:]:          # rows `a` has not seen yet
        c.put([(p, x, None)])
    c.compact()
    applied = []
    orig = a._insert
    a._insert = lambda rows: (applied.extend(r[0] for r in rows), orig(rows))
    a.sync()
    assert sorted(applied) == sorted(p for p, _ in items[8:])
    assert a.count() == 12 and all(a.read(p) == x for p, x in items)
    assert {r[0] for r in a.db.execute("SELECT id FROM segs")} == set(json.loads(b.get("HEAD"))["segments"])


class _ConflictingBackend(LocalBackend):
    """cas_head conflicts the first `n` times, then behaves."""
    def __init__(self, root, n):
        super().__init__(root); self.left, self.tries = n, 0

    def cas_head(self, data, etag):
        self.tries += 1
        if self.left > 0:
            self.left -= 1
            raise CASConflict()
        return super().cas_head(data, etag)


def test_put_outlasts_more_than_twenty_cas_conflicts(tmp_path, monkeypatch):
    import tracedb.store as S
    waits = []
    monkeypatch.setattr(S, "_sleep", waits.append)
    be = _ConflictingBackend(str(tmp_path / "b"), 45)
    st = Store(be, cache_dir=str(tmp_path / "c"), name="w")
    st.put([("a", b"x" * 100, None)])                 # the old loop raised after 20 conflicts
    assert be.tries == 46 and len(waits) == 45
    assert all(0 <= w <= S.CAS_BACKOFF_CAP_S for w in waits) and max(waits) > S.CAS_BACKOFF_BASE_S
    assert st.read("a") == b"x" * 100


def test_put_raises_once_tries_and_budget_are_spent(tmp_path, monkeypatch):
    import tracedb.store as S
    monkeypatch.setattr(S, "_sleep", lambda s: None)
    monkeypatch.setattr(S, "CAS_BUDGET_S", 0.0)
    be = _ConflictingBackend(str(tmp_path / "b"), 10 ** 9)
    st = Store(be, cache_dir=str(tmp_path / "c"), name="w")
    with pytest.raises(RuntimeError, match="HEAD CAS kept conflicting"):
        st.put([("a", b"x", None)], retries=7)
    assert be.tries == 7                              # the retry count still bounds it when the budget is 0


def test_compact_outlasts_more_than_twenty_cas_conflicts(tmp_path, monkeypatch):
    import tracedb.store as S
    monkeypatch.setattr(S, "_sleep", lambda s: None)
    be = _ConflictingBackend(str(tmp_path / "b"), 0)
    st = Store(be, cache_dir=str(tmp_path / "c"), name="w")
    for i in range(3):
        st.put([(f"p{i}", b"y" * 50, None)])
    be.left, be.tries = 30, 0
    st.compact()
    assert be.tries == 31 and len(json.loads(be.get("HEAD"))["segments"]) == 1
    assert all(st.read(f"p{i}") == b"y" * 50 for i in range(3))


def test_compact_raises_once_tries_and_budget_are_spent_and_keeps_the_head(tmp_path, monkeypatch):
    S = sys.modules[Store.__module__]
    monkeypatch.setattr(S, "_sleep", lambda s: None)
    monkeypatch.setattr(S, "CAS_BUDGET_S", 0.0)
    be = _ConflictingBackend(str(tmp_path / "b"), 0)
    st = Store(be, cache_dir=str(tmp_path / "c"), name="w")
    for i in range(3):
        st.put([(f"p{i}", b"y" * 50, None)])
    head = be.get("HEAD")
    be.left, be.tries = 10 ** 9, 0
    with pytest.raises(RuntimeError, match="HEAD CAS kept conflicting"):
        st.compact(retries=5)
    assert be.tries == 5 and be.get("HEAD") == head    # bounded by the retry count; the head is untouched
    assert all(st.read(f"p{i}") == b"y" * 50 for i in range(3))


@pytest.mark.parametrize("raw,ok", [(None, 60.0), ("", 60.0), ("5", 5.0), ("0", 0.0), ("abc", None), ("-1", None),
                                    ("inf", None), ("nan", None)])
def test_cas_budget_is_parsed_once_and_named_when_malformed(raw, ok):
    import tracedb.store as S
    if ok is None:
        with pytest.raises(ValueError, match="TRACEDB_CAS_BUDGET_S"):
            S._parse_cas_budget(raw)
    else:
        assert S._parse_cas_budget(raw) == ok


def test_delete_removes_entries_and_survives_compaction_and_rebuild(tmp_path):
    b = LocalBackend(tmp_path / "bucket")
    a = Store(b, cache_dir=str(tmp_path / "ca"), name="t")
    c = Store(b, cache_dir=str(tmp_path / "cc"), name="t")
    d = mk(10)
    a.put((p, x, None) for p, x in d.items())
    c.sync()                                   # c holds all 10 before the delete
    gone = sorted(d)[:3]
    r = a.delete(gone + ["no/such/path"])
    assert (r["deleted"], r["missing"]) == (3, 1)
    assert a.count() == 7 and all(a.locate(p) is None for p in gone)
    head = json.loads(b.get("HEAD"))["segments"]
    assert len(head) == 1                      # compacted: HEAD's only segment no longer names the deleted paths
    seg = __import__("zlib").decompress(b.get(f"segments/{head[0]}.seg"))
    assert not any(p.encode() in seg for p in gone)
    c.sync()                                   # c rebuilds from the compacted segment: stale rows are dropped
    assert c.count() == 7 and all(c.locate(p) is None for p in gone)
    assert all(c.read(p) == d[p] for p in sorted(d)[3:])
    assert a.delete(gone) == {"deleted": 0, "missing": 3}


def test_delete_without_compact_applies_tombstone_and_later_put_restores(tmp_path):
    b = LocalBackend(tmp_path / "bucket")
    a = Store(b, cache_dir=str(tmp_path / "ca"), name="t")
    c = Store(b, cache_dir=str(tmp_path / "cc"), name="t")
    a.put([("x/1", b"one", None), ("x/2", b"two", None)])
    c.sync()
    a.delete(["x/1"], compact=False)
    c.sync()                                   # incremental: the tombstone segment is applied
    assert [e["path"] for e in c.ls("x/")] == ["x/2"]
    a.put([("x/1", b"back", None)])
    c.sync()
    assert c.read("x/1") == b"back" and c.count() == 2
    e = Store(b, cache_dir=str(tmp_path / "ce"), name="t")   # fresh reader replays put, tombstone, put
    e.sync()
    assert e.read("x/1") == b"back" and e.count() == 2


def test_tombstone_row_is_readable_by_the_flat_row_parser(tmp_path):
    st = Store(LocalBackend(tmp_path / "b"), cache_dir=str(tmp_path / "c"), name="t")
    st.put([("x/1", b"one", None)])
    st.delete(["x/1"], compact=False)
    head = json.loads(st.b.get("HEAD"))["segments"]
    row = json.loads(__import__("zlib").decompress(st.b.get(f"segments/{head[-1]}.seg")))
    assert row["d"] == 1 and Store._exts_of(row) == [{"k": "", "o": 0, "c": 0, "b": [], "x": "", "r": 0}]


def test_reader_that_synced_a_delete_on_old_code_drops_stale_rows_once(tmp_path):
    b = LocalBackend(tmp_path / "bucket")
    a = Store(b, cache_dir=str(tmp_path / "ca"), name="t")
    c = Store(b, cache_dir=str(tmp_path / "cc"), name="t")
    a.put([("x/1", b"one", None), ("x/2", b"two", None)])
    c.sync()
    row = c.db.execute("SELECT * FROM entries WHERE path='x/1'").fetchone()
    a.delete(["x/1"])
    c.sync()
    assert c.locate("x/1") is None
    # old code: segs match HEAD, the stale row stayed, no sweep marker
    c.db.execute(f"INSERT INTO entries VALUES({','.join('?' * len(row))})", row)
    c.db.execute("DELETE FROM kv WHERE k='gone_sweep'"); c.db.commit()
    assert c.locate("x/1") is not None
    c.sync()
    assert c.locate("x/1") is None and [e["path"] for e in c.ls("x/")] == ["x/2"]
    assert c._missing(json.loads(b.get("HEAD"))["segments"]) is None   # swept once: later syncs are no-ops


def test_put_without_compact_never_merges_past_the_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[Store.__module__], "SEG_COMPACT_AT", 3)
    st = Store(LocalBackend(tmp_path / "b"), cache_dir=str(tmp_path / "c"), name="t")
    for i in range(5):
        st.put([(f"x/{i}", f"v{i}".encode(), None)], compact=False)
    assert len(json.loads(st.b.get("HEAD"))["segments"]) == 5      # no merge: one segment per put
    st.put([("x/5", b"v5", None)])                                  # default still compacts
    assert len(json.loads(st.b.get("HEAD"))["segments"]) == 1
    assert [st.read(f"x/{i}") for i in range(6)] == [f"v{i}".encode() for i in range(6)]


def test_put_and_sync_skip_full_count_unless_asked(tmp_path, monkeypatch):
    """A put (put -> _append_segment -> sync) never runs the full COUNT(*): on a ~2M-row catalog under IO pressure it
    took minutes cold, under the write lock. Only sync(count=True) reports entries."""
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b")
    calls = []
    monkeypatch.setattr(Store, "count", lambda self: calls.append(1) or 7)
    a.put([("one", b"1" * 1000, None)])
    a.put([("two", b"2" * 1000, None)])
    assert b.sync() == {"segments": 2, "new": 2}
    assert b.sync_if_stale(ttl=0) == {"segments": 2, "new": 0}
    assert calls == []
    assert b.sync(count=True)["entries"] == 7 and calls == [1]


def test_catalog_wal_has_a_size_limit(tmp_path):
    st = Store(LocalBackend(tmp_path / "b"), cache_dir=str(tmp_path / "c"), name="a")
    assert st.db.execute("PRAGMA journal_size_limit").fetchone()[0] == 67108864


def test_sync_counts_only_when_asked_and_after_the_lock(st, monkeypatch):
    st.put([("one", b"1" * 100, None), ("two", b"2" * 100, None)])
    seen = []
    real = Store.count

    def counting(self):
        seen.append(self._lock._is_owned())
        return real(self)
    monkeypatch.setattr(Store, "count", counting)
    assert st.sync(count=True) == {"segments": 1, "new": 0, "entries": 2}
    assert seen == [False]                                  # counted once, with the sync lock released
    assert st.sync() == {"segments": 1, "new": 0}
    assert st.sync_if_stale(0) == {"segments": 1, "new": 0}
    st.put([("three", b"3" * 100, None)])
    assert seen == [False]                                  # neither put nor the stale sync paid the full count


def test_sync_that_applies_a_segment_omits_entries_unless_asked(tmp_path):
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b")
    a.put([("one", b"1" * 100, None)])
    assert b.sync() == {"segments": 1, "new": 1}


def test_catalog_caps_the_wal_at_64_mib(st):
    assert st.db.execute("PRAGMA journal_size_limit").fetchone()[0] == 64 * 1024 * 1024


def test_close_releases_the_catalog_and_the_fetch_pool(st):
    import sqlite3
    st.put([("one", b"1" * 100, None)])
    st.close()
    with pytest.raises(sqlite3.ProgrammingError):
        st.db.execute("SELECT 1")
    with pytest.raises(RuntimeError):
        st._pool.submit(int)


def test_put_delete_compact_and_verify_never_pay_an_extra_count(st, monkeypatch):
    calls = []
    real = Store.count
    monkeypatch.setattr(Store, "count", lambda self: (calls.append(1), real(self))[1])
    st.put([("one", b"1" * 100, None), ("two", b"2" * 100, None)])
    assert st.delete(["one"], compact=True)["deleted"] == 1
    assert st.compact()["entries"] == 1
    assert calls == []
    assert st.verify()["entries"] == 1
    assert calls == [1]                                     # verify's own figure, no sync count on top


def test_delete_compact_and_verify_first_catch_up_with_other_writers(tmp_path, monkeypatch):
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b")
    b.sync()
    a.put([("x", b"x" * 100, None)])
    assert b.delete(["x"], compact=False)["deleted"] == 1    # b had never seen x
    a.put([("y", b"y" * 100, None)])
    assert b.verify()["entries"] == 1                       # y, written after b's last sync
    a.put([("z", b"z" * 100, None)])
    real_put = be.put_if_absent
    late = []

    def put_then_race(key, data):
        out = real_put(key, data)
        if not late:                                        # another writer lands between the merge and the HEAD flip
            late.append(1)
            a.put([("w", b"w" * 100, None)])
        return out
    monkeypatch.setattr(be, "put_if_absent", put_then_race)
    assert b.compact()["entries"] == 2                      # y and z: b caught up before merging
    monkeypatch.setattr(be, "put_if_absent", real_put)
    assert sorted(x["path"] for x in b.ls("")) == ["w", "y", "z"]   # w adopted without another sync


def test_close_waits_for_a_fetch_in_flight(st):
    import threading
    started, done = threading.Event(), []

    def slow():
        started.set()
        time.sleep(0.3)
        done.append(1)
    st._pool.submit(slow)
    started.wait(5)
    st.close()
    assert done == [1]


def test_put_of_what_another_writer_already_stored_is_a_no_op(tmp_path):
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b")
    b.sync()
    a.put([("x", b"x" * 100, None)])
    assert b.put([("x", b"x" * 100, None)])["added"] == 0   # b catches up first, so it sees x already there


def test_cli_put_and_sync_count_only_where_shown(tmp_path, monkeypatch, capsys):
    """The cli put syncs under the ingest lock: it must not pay the full COUNT(*); only the sync command prints entries."""
    import importlib, json
    main = importlib.import_module(Store.__module__.rpartition(".")[0] + ".cli").main
    calls = []
    real = Store.count
    monkeypatch.setattr(Store, "count", lambda self: calls.append(1) or real(self))
    f = tmp_path / "f.txt"
    f.write_text("hello\n")
    S = sys.modules[Store.__module__]
    opened, real_open = [], S.open_store
    monkeypatch.setattr(S, "open_store", lambda *a, **k: opened.append(real_open(*a, **k)) or opened[-1])
    s = str(tmp_path / "s")
    try:
        assert main(["--store", s, "put", str(f), "--prefix", "p/"]) == 0
        assert calls == []
        capsys.readouterr()
        assert main(["--store", s, "sync"]) == 0
        assert calls == [1] and json.loads(capsys.readouterr().out)["entries"] == 1
    finally:
        for o in opened:
            o.close()


def test_sync_if_stale_skips_the_count(tmp_path, monkeypatch):
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b")
    a.put([("one", b"1" * 1000, None)])
    calls = []
    real = Store.count
    monkeypatch.setattr(Store, "count", lambda self: calls.append(1) or real(self))
    assert "entries" not in b.sync_if_stale(ttl=0)            # applies a new segment, no count
    assert b.read("one") == b"1" * 1000
    assert "entries" not in b.sync_if_stale(ttl=0)            # nothing new, no count
    assert calls == []
    assert b.sync(count=True)["entries"] == 1 and calls == [1]




def test_close_serializes_catalog_and_drains_pending_work(st, monkeypatch):
    conn, shutdown, observed = st.db._c, st._pool.shutdown, []

    class Probe:
        def close(self):
            observed.append(("db", st.db._l._is_owned()))
            conn.close()

    def drain(wait=True, *, cancel_futures=False):
        observed.append(("pool", wait, cancel_futures))
        return shutdown(wait=wait, cancel_futures=cancel_futures)

    with monkeypatch.context() as mp:
        mp.setattr(st.db, "_c", Probe())
        mp.setattr(st._pool, "shutdown", drain)
        st.close()
    assert observed == [("pool", True, False), ("db", True)]


def test_sync_reports_total_segments_after_incremental_pull(tmp_path):
    backend = LocalBackend(tmp_path / "bucket")
    a = Store(backend, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(backend, cache_dir=str(tmp_path / "cb"), name="b")
    a.put([("first", b"1", None)])
    assert b.sync() == {"segments": 1, "new": 1}
    a.put([("second", b"2", None)])
    assert b.sync() == {"segments": 2, "new": 1}
ENV = Store.__module__.split(".")[0].upper() + "_"


def test_a_reader_answers_from_its_catalog_while_another_process_holds_the_write_lock(tmp_path, monkeypatch, caplog):
    """Replay of 2026-12-15: every get/ls synced and queued on the catalog write lock behind a compaction rebuild, so
    reads hung for minutes. A reader gives up the lock after its read lock wait and answers from what it holds;
    a writer (plain sync) still waits, and the next reader sync once the lock is free applies what it missed."""
    import sqlite3
    monkeypatch.setenv(ENV + "READ_LOCK_WAIT", "0.2")
    monkeypatch.setenv(ENV + "LOCK_WAIT", "0.5")
    monkeypatch.delenv(ENV + "SYNC_TTL", raising=False)
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b", workers=2)
    a.put([("one", b"1" * 1000, None)])
    assert b.sync()["new"] == 1
    a.put([("two", b"2" * 1000, None)])
    other = sqlite3.connect(str(tmp_path / "cb" / "b" / "catalog.sqlite"), timeout=0)
    other.execute("BEGIN IMMEDIATE")
    caplog.set_level("INFO", logger=Store.__module__)
    with monkeypatch.context() as check:
        check.setattr(b, "count", lambda: pytest.fail("busy reader counted the catalog"))
        t0 = time.time()
        r = b.sync_if_stale()
        assert time.time() - t0 < 5
    assert any("catalog write lock busy" in rec.getMessage() and rec.args == (0.2,) for rec in caplog.records)
    assert r == {"segments": 2, "new": 0, "behind": 1}
    assert b.sync(count=True, lock_wait=0) == dict(r, entries=1)
    assert b.read("one") == b"1" * 1000
    assert b.locate("two") is None
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        b.sync()  # a writer (put, summary) still waits its full busy timeout and fails loud, never a silent skip
    (prev,), = b.db.execute("PRAGMA busy_timeout")
    assert prev == 500  # the reader's short wait does not leak into the connection's busy timeout
    other.rollback(); other.close()
    r = b.sync_if_stale()
    assert r == {"segments": 2, "new": 1}
    assert b.read("two") == b"2" * 1000


def test_a_never_synced_reader_waits_for_the_lock_instead_of_answering_empty(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV + "SYNC_TTL", "60")
    import sqlite3
    monkeypatch.setenv(ENV + "READ_LOCK_WAIT", "0.1")
    monkeypatch.setenv(ENV + "LOCK_WAIT", "0.3")
    be = LocalBackend(tmp_path / "b")
    Store(be, cache_dir=str(tmp_path / "ca"), name="a").put([("one", b"1" * 1000, None)])
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b", workers=2)
    other = sqlite3.connect(str(tmp_path / "cb" / "b" / "catalog.sqlite"), timeout=0)
    other.execute("BEGIN IMMEDIATE")
    calls = []
    begin = b.db.begin_write
    monkeypatch.setattr(b.db, "begin_write", lambda w: (calls.append(w), begin(w))[1])
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        b.sync_if_stale()  # held past the full busy timeout (0.3 s): it fails loud, never answers empty
    assert calls == [0.1, None]
    other.rollback(); other.close()
    assert b.sync_if_stale() == {"segments": 1, "new": 1}


def test_a_never_synced_reader_gets_the_rows_when_the_lock_frees_after_its_read_wait(tmp_path, monkeypatch):
    """A fresh cache must wait the full busy timeout, not raise after the short read wait."""
    import sqlite3
    import threading
    monkeypatch.setenv(ENV + "READ_LOCK_WAIT", "0.2")
    monkeypatch.setenv(ENV + "LOCK_WAIT", "5")
    be = LocalBackend(tmp_path / "b")
    Store(be, cache_dir=str(tmp_path / "ca"), name="a").put([("one", b"1" * 1000, None)])
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b", workers=2)
    other = sqlite3.connect(str(tmp_path / "cb" / "b" / "catalog.sqlite"), timeout=0, check_same_thread=False)
    other.execute("BEGIN IMMEDIATE")
    t = threading.Timer(1.0, lambda: (other.rollback(), other.close()))
    t.start()
    t0 = time.time()
    try:
        r = b.sync_if_stale()
    finally:
        t.join()
    assert time.time() - t0 >= 0.9
    assert r == {"segments": 1, "new": 1}
    assert b.read("one") == b"1" * 1000


def test_a_reader_waits_5_s_for_the_lock_by_default(tmp_path, monkeypatch):
    """Pin the default read wait the reader hands begin_write."""
    st = sys.modules[Store.__module__]
    monkeypatch.delenv(ENV + "READ_LOCK_WAIT", raising=False)
    monkeypatch.delenv(ENV + "SYNC_TTL", raising=False)
    be = LocalBackend(tmp_path / "b")
    Store(be, cache_dir=str(tmp_path / "ca"), name="a").put([("one", b"1", None)])
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b", workers=2)
    seen, real = [], b.db.begin_write
    monkeypatch.setattr(b.db, "begin_write", lambda w=None: (seen.append(w), real(w))[1])
    assert b.sync_if_stale() == {"segments": 1, "new": 1}
    assert seen == [5.0] and st.READ_LOCK_WAIT_S == 5.0


@pytest.mark.parametrize("raw,want", [("7", 7.0), ("0", 0.0), ("0.001", 0.001), ("-0.001", 5.0), ("-1", 5.0),
                                      ("", 5.0), ("x", 5.0), ("nan", 5.0), ("inf", 5.0), ("1e7", 5.0),
                                      ("2147483.647", 2147483.647), ("2147483.648", 5.0), (None, 5.0)])
def test_read_lock_wait_falls_back_to_the_default_on_a_bad_env(monkeypatch, raw, want):
    st = sys.modules[Store.__module__]
    if raw is None:
        monkeypatch.delenv(ENV + "READ_LOCK_WAIT", raising=False)
    else:
        monkeypatch.setenv(ENV + "READ_LOCK_WAIT", raw)
    assert st.read_lock_wait() == want


def test_begin_write_with_a_wait_gives_up_after_it_and_restores_the_busy_timeout(tmp_path, monkeypatch):
    import sqlite3
    monkeypatch.setenv(ENV + "LOCK_WAIT", "2")
    s = Store(LocalBackend(tmp_path / "b"), cache_dir=str(tmp_path / "c"), name="s")
    s.put([("one", b"1", None)])
    path = str(tmp_path / "c" / "s" / "catalog.sqlite")
    other = sqlite3.connect(path, timeout=0)
    other.execute("BEGIN IMMEDIATE")
    t0 = time.time()
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        s.db.begin_write(0.1)
    assert time.time() - t0 < 1.5  # the short wait, not the 2 s busy timeout
    (prev,), = s.db.execute("PRAGMA busy_timeout")
    assert prev == 2000
    other.rollback()
    s.db.begin_write(0.1)  # free: it takes the lock and holds it
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        other.execute("BEGIN IMMEDIATE")
    s.db.rollback()
    other.close()


def test_a_reader_reraises_a_catalog_error_that_is_not_the_lock(tmp_path, monkeypatch):
    import sqlite3
    be = LocalBackend(tmp_path / "b")
    a = Store(be, cache_dir=str(tmp_path / "ca"), name="a")
    b = Store(be, cache_dir=str(tmp_path / "cb"), name="b")
    a.put([("one", b"1", None)])
    b.sync()
    a.put([("two", b"2", None)])
    def boom(wait_s=None):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(b.db, "begin_write", boom)
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        b.sync_if_stale(0)


def test_begin_write_uses_exact_milliseconds_and_restores_original(st):
    calls = []
    st.db._c.set_trace_callback(calls.append)
    try:
        st.db.begin_write(1.25)
        assert "PRAGMA busy_timeout=1250" in calls
        assert calls.index("PRAGMA busy_timeout=1250") < calls.index("BEGIN IMMEDIATE")
    finally:
        st.db._c.set_trace_callback(None)
        st.db.rollback()


def test_compact_stream_wire_and_empty(st):
    import zlib
    extent = {"k": "pack", "o": 10, "c": 11, "b": [1], "x": 2, "r": 4}
    rows = [("a/é", "one", 4, '{"a":"b"}', json.dumps([extent])),
            ("b", "two", 8, '{}', json.dumps([extent, extent]))]
    flat = dict(p="a/é", h="one", n=4, k="pack", o=10, c=11, b=[1], x=2, m={"a": "b"})
    multi = dict(p="b", h="two", n=8, e=[extent, extent], m={})
    for size in (0, 1, 2):
        expected = b"\n".join(json.dumps(r, separators=(",", ":")).encode()
                              for r in [flat, multi][:size])
        count, blob = st._encode_catalog(iter(rows[:size]))
        assert count == size
        assert type(blob) is bytes
        assert blob == zlib.compress(expected, 1)


def test_compact_stream_snapshot(st, monkeypatch):
    import sqlite3
    import zlib
    st.put([("z", b"old", None), ("a", b"a", None)])
    encode = st._encode_catalog
    cursors = []

    def append_after_snapshot(cursor):
        assert isinstance(cursor, sqlite3.Cursor)
        cursors.append(cursor)
        st.put([("z", b"new", None), ("x", b"x", None)], compact=False)
        return encode(cursor)

    monkeypatch.setattr(st, "_encode_catalog", append_after_snapshot)
    result = st.compact()
    assert result["entries"] == 2 and result["spliced"] == 1
    data = zlib.decompress(st.b.get("segments/" + result["segment"] + ".seg"))
    assert [json.loads(line)["p"] for line in data.splitlines()] == ["a", "z"]
    with pytest.raises(sqlite3.ProgrammingError):
        cursors[0].connection.execute("SELECT 1")
    assert st.read("z") == b"new" and st.read("x") == b"x"


def test_compact_stream_failure_closes_snapshot(st, monkeypatch):
    import sqlite3
    st.put([("a", b"a", None)])
    before = st.b.get_head()
    readers = []

    def fail(cursor):
        readers.append(cursor.connection)
        raise ValueError("encoding failed")

    monkeypatch.setattr(st, "_encode_catalog", fail)
    with pytest.raises(ValueError, match="encoding failed"):
        st.compact()
    assert st.b.get_head() == before
    with pytest.raises(sqlite3.ProgrammingError):
        readers[0].execute("SELECT 1")


def test_compact_consumes_rows_lazily(st, monkeypatch):
    wire = st._wire_row
    seen = []

    def record(row):
        seen.append(row["p"])
        return wire(row)

    def rows():
        yield ("a", "one", 0, "{}", "[]")
        assert seen == ["a"]
        yield ("b", "two", 0, "{}", "[]")

    monkeypatch.setattr(st, "_wire_row", record)
    assert st._encode_catalog(rows())[0] == 2
    assert seen == ["a", "b"]


def test_compact_pins_under_lock_and_encodes_outside(st, monkeypatch):
    import sqlite3
    st.put([("a", b"a", None)], compact=False)
    connect = sqlite3.connect
    encode = st._encode_catalog
    lock = st._lock
    events = []

    class Lock:
        depth = 0

        def __enter__(self):
            lock.acquire()
            self.depth += 1

        def __exit__(self, *exc):
            self.depth -= 1
            lock.release()

    class Reader(sqlite3.Connection):
        def execute(self, sql, *args):
            if "FROM entries" in sql:
                events.append(("select", st._lock.depth))
            return super().execute(sql, *args)

    def stream(cursor):
        events.append(("encode", st._lock.depth))
        return encode(cursor)

    monkeypatch.setattr(st, "_lock", Lock())
    monkeypatch.setattr(st, "_encode_catalog", stream)
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, factory=Reader, **k))
    st.compact()
    assert events == [("select", 1), ("encode", 0)]


def _forget_lineage(backend):
    for k, _ in list(backend.list("segments/")):
        if k.endswith(".from"):
            backend.delete(k)


def test_incremental_reader_defers_compaction(tmp_path, monkeypatch):
    backend = LocalBackend(tmp_path / "bucket")
    a = Store(backend, cache_dir=str(tmp_path / "a"), name="t")
    b = Store(backend, cache_dir=str(tmp_path / "b"), name="t")
    a.put([("x", b"x", None)])
    b.sync()
    a.put([("y", b"y", None)])
    assert b.sync_incremental(lock_wait=0) == {"segments": 2, "new": 1}
    assert b.read("y") == b"y"
    a.compact()
    a.put([("z", b"z", None)])
    _forget_lineage(backend)  # a compaction that did not record what it merged
    with monkeypatch.context() as m:
        m.setattr(b, "_fetch_segments", lambda ids: pytest.fail("downloaded rebuild"))
        m.setattr(b, "_touch_stamp", lambda: pytest.fail("marked fresh"))
        assert b.sync_incremental(lock_wait=0) == {"segments": 2, "new": 0, "behind": 2}
    assert b.locate("z") is None
    assert b.sync() == {"segments": 2, "new": 2}
    assert b.read("z") == b"z"
    assert b.sync_incremental(lock_wait=1) == {"segments": 2, "new": 0}


def test_incremental_reader_rechecks_plan_under_lock(tmp_path, monkeypatch):
    from unittest.mock import Mock
    st = Store(LocalBackend(tmp_path / "bucket"), cache_dir=str(tmp_path / "a"), name="t")
    st.put([("x", b"x", None)])
    plans = Mock(side_effect=[(False, ["x"]), (True, ["x"]), (True, ["x", "y"])])
    monkeypatch.setattr(st, "_missing", plans)
    monkeypatch.setattr(st, "_segment_ids", Mock(side_effect=[["x"], ["x", "y", "z"]]))
    monkeypatch.setattr(st, "_fetch_segments", lambda ids: {})
    monkeypatch.setattr(st, "_touch_stamp", lambda: pytest.fail("marked fresh"))
    assert st.sync_incremental(lock_wait=0) == {"segments": 3, "new": 0, "behind": 2}
    st.db.execute("BEGIN IMMEDIATE")
    st.db.rollback()


def test_incremental_reader_lock_contract(st, monkeypatch):
    from unittest.mock import Mock
    with pytest.raises(TypeError):
        st.sync_incremental()
    with pytest.raises(TypeError):
        st._sync_locked(0, True)
    with pytest.raises(TypeError):
        st.sync_incremental(0)
    assert st._sync_locked(lock_wait=0, defer_rebuild=True) == {"segments": 0, "new": 0}
    result = {"segments": 3, "new": 0, "behind": 2}
    run = Mock(return_value=result)
    monkeypatch.setattr(st, "_sync_locked", run)
    assert st.sync_incremental(lock_wait=1.25) is result
    run.assert_called_once_with(1.25, defer_rebuild=True)


def test_foreign_merge_sweeps_missing_paths_without_second_catalog_scan(tmp_path):
    backend = LocalBackend(tmp_path / "bucket")
    source = Store(backend, cache_dir=str(tmp_path / "source"), name="t")
    replica = Store(backend, cache_dir=str(tmp_path / "replica"), name="t")
    missing = ['docs/a"b', 'docs/café']
    source.put((p, b"initial", None) for p in missing + ["keep", "edit", "restore"])
    replica.sync()
    source.delete(missing + ["restore"])
    source.put([("edit", b"changed", None), ("restore", b"back", None), ("new", b"added", None)])
    _forget_lineage(backend)
    statements = []
    replica.db._c.set_trace_callback(statements.append)
    try:
        replica.sync()
    finally:
        replica.db._c.set_trace_callback(None)
    scans = [q for q in statements if " from entries" in q.lower() and " where " not in q.lower()
             and " limit " not in q.lower()]
    assert scans == []  # the one pass over the catalog runs on its own connection
    assert replica.count() == 4
    assert all(replica.locate(p) is None for p in missing)
    assert [replica.read(p) for p in ("keep", "edit", "restore", "new")] == [
        b"initial", b"changed", b"back", b"added"]


# A compacted store must be caught up with without expanding the merged segment in memory.
def _lm_store(tmp_path, name):
    return Store(LocalBackend(str(tmp_path / "bucket")), cache_dir=str(tmp_path / name))


def _rows(st):
    return sorted(tuple(r) for r in st.db.execute("SELECT path,sha,size FROM entries"))


def _big_segment(st, n):
    """One merged segment of n rows that expands far beyond its compressed size."""
    import zlib
    pad = "m" * 2000
    raw = b"\n".join(json.dumps({"p": f"d/{i:06d}", "h": f"{i:064x}", "n": 1, "k": "a" * 64, "o": i, "c": 1, "b": [1],
                                 "x": "raw", "m": {"pad": pad}}, separators=(",", ":")).encode() for i in range(n))
    blob = zlib.compress(raw, 1)
    sid = sys.modules[Store.__module__]._sha(blob)
    st.b.put_if_absent(f"segments/{sid}.seg", blob)
    _, etag = st.b.get_head()
    st.b.cas_head(json.dumps({"v": 1, "segments": [sid], "ts": 0}).encode(), etag)
    return len(raw)


@pytest.mark.parametrize("held", [False, True])
def test_merged_segment_is_applied_in_bounded_memory(tmp_path, held):
    import tracemalloc
    st = _lm_store(tmp_path, "c")
    if held:  # a catalog that already holds other segments: the rebuild after a compaction
        st.put([("old/x", b"x", None)])
        st.sync()
    size = _big_segment(st, 40000)
    tracemalloc.start()
    try:
        st.sync()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert st.count() == 40000
    assert st.locate("d/039999")["sha"] == f"{39999:064x}"
    assert st.locate("old/x") is None
    assert size > 80e6 and peak < size / 2
    st.close()


def test_rebuild_keeps_newest_rows_and_drops_deleted(tmp_path):
    w, r = _lm_store(tmp_path, "w"), _lm_store(tmp_path, "r")
    w.put([("a", b"1", None), ("b", b"1", None), ("gone \u00e9", b"1", None)])
    r.sync()
    w.put([("a", b"2", None)])
    w.delete(["gone \u00e9"])       # tombstone + compact
    w.put([("b", b"3", None), ("c", b"1", None)])
    r.sync()
    fresh = _lm_store(tmp_path, "f")
    fresh.sync()
    assert _rows(r) == _rows(fresh)
    assert [p for p, *_ in _rows(r)] == ["a", "b", "c"]
    assert (r.read("a"), r.read("b")) == (b"2", b"3")
    for s in (w, r, fresh):
        s.close()


def test_truncated_segment_is_refused():
    import zlib
    blob = zlib.compress(b"\n".join(b"row %d" % i for i in range(1000)))
    assert len(list(sys.modules[Store.__module__]._seg_lines(blob))) == 1000
    with pytest.raises(IOError):
        list(sys.modules[Store.__module__]._seg_lines(blob[:-20]))


# After a compaction a reader applies only the segments it lacks, and every route gives the same catalog.
def _table(st):
    return [tuple(r) for r in st.db.execute("SELECT * FROM entries ORDER BY path")]


def _fetched(st, monkeypatch):
    got, real = [], st._fetch_segments
    monkeypatch.setattr(st, "_fetch_segments", lambda ids: (got.extend(ids), real(ids))[1])
    return got


def test_reader_replays_small_segments_instead_of_reading_the_merge(tmp_path, monkeypatch):
    w, r = _lm_store(tmp_path, "w"), _lm_store(tmp_path, "r")
    w.put([(f"a/{i}", b"%d" % i, None) for i in range(50)])
    r.sync()
    merges = []
    for n in range(3):  # several compactions behind
        w.put([(f"b/{n}", b"new", None), ("a/1", b"v%d" % n, None)])
        w.delete([f"a/{n + 10}"], compact=False)
        merges.append(w.compact()["segment"])
    w.put([("tail", b"t", None)])
    got = _fetched(r, monkeypatch)
    r.sync()
    assert len(got) == 7 and not set(got) & set(merges)
    assert _table(r) == _table(w) == _table(_synced(tmp_path, "fresh"))
    assert r.read("a/1") == b"v2" and r.locate("a/11") is None and r.read("tail") == b"t"
    assert r.sync() == {"segments": 2, "new": 0}


def _synced(tmp_path, name):
    st = _lm_store(tmp_path, name)
    st.sync()
    return st


def test_reader_reads_the_merge_when_a_merged_segment_is_gone(tmp_path):
    w, r = _lm_store(tmp_path, "w"), _lm_store(tmp_path, "r")
    w.put([("a", b"1", None), ("b", b"1", None)])
    r.sync()
    lost = w.put([("a", b"2", None)])["segment"]
    w.delete(["b"])
    w.b.delete(f"segments/{lost}.seg")
    r.sync()
    assert _table(r) == _table(w) and r.read("a") == b"2"


def test_random_histories_give_one_catalog_by_every_route(tmp_path):
    import random
    rnd = random.Random(5)
    w = _lm_store(tmp_path, "w")
    names = [f"d/{i}" for i in range(25)] + ["q\"uote", "caf\u00e9/\U0001f600", "back\\slash", "\uffee", "z"]
    replaying, merging = _lm_store(tmp_path, "r"), _lm_store(tmp_path, "m")
    merging._lineage = lambda sid: None
    for step in range(60):
        for _ in range(rnd.randint(1, 4)):
            if rnd.random() < 0.25:
                w.delete(rnd.sample(names, 3), compact=False)
            else:  # few distinct contents: the same bytes come back under a path that changed in between
                w.put([(n, b"x" * rnd.randint(0, 3), rnd.choice([None, {"k": "a,\"d\":1}", "f": 1.5}]))
                       for n in rnd.sample(names, 4)], compact=False)
        if rnd.random() < 0.5:
            w.compact()
        for st in (replaying, merging):
            if rnd.random() < 0.4:
                st.sync()
                assert _table(st) == _table(w), step
    assert _table(_synced(tmp_path, "fresh")) == _table(w)


def test_unsorted_first_segment_is_still_applied_exactly(tmp_path):
    w, r = _lm_store(tmp_path, "w"), _lm_store(tmp_path, "r")
    r.put([("old", b"o", None)])
    w.put([("b", b"1", None), ("a", b"1", None), ("b", b"2", None)])  # one path twice in one segment
    sid = w._segment_ids()[-1]
    _, etag = w.b.get_head()
    w.b.cas_head(json.dumps({"v": 1, "segments": [sid], "ts": 0}).encode(), etag)
    r.sync()
    assert [x[0] for x in _table(r)] == ["a", "b"]
    assert _table(r) == _table(_synced(tmp_path, "fresh"))


def test_gc_keeps_what_the_live_merge_merged(tmp_path):
    w = _lm_store(tmp_path, "w")
    w.put([("a", b"1", None)])
    w.put([("b", b"1", None)])
    sid = w.compact()["segment"]
    w.gc(grace_seconds=-1, dry_run=False)
    assert sorted(k for k, _ in w.b.list("segments/")) == [f"segments/{sid}.from", f"segments/{sid}.seg"]


def test_fetch_span_population_is_per_request(st):
    span = ("sample", 1, 4)
    st.b.put_if_absent("packs/sample.pack", b"01234")
    assert st._fetch_span(span, populate=False) == b"123"
    assert not st._cached(span)
    assert st._fetch_span(span) == b"123"
    assert st._cached(span)
    assert st._fetch_span(span, populate=False) == b"123"
    assert st.stats["requests"] == 2
    assert st.stats["cache_hits"] == 1
