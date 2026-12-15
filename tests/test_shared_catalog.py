"""Several processes on one machine share one catalog cache. A sync that must rebuild after a compaction elsewhere
waits for another process's write instead of failing with "database is locked" (sqlite's default wait is 5 s), and a
process that waited applies only what is still missing."""
import multiprocessing as mp
import sqlite3, time

from tracedb import Store, LocalBackend


def _hold_write_lock(catalog, seconds, ready):
    c = sqlite3.connect(catalog, isolation_level=None)
    c.execute("BEGIN IMMEDIATE")
    ready.set()
    time.sleep(seconds)
    c.execute("COMMIT")


def _sync(bucket, cache, q):
    try:
        st = Store(LocalBackend(bucket), cache_dir=cache, name="t")
        q.put(("ok", st.sync(count=True)["entries"]))
    except Exception as e:  # the failure tonight: sqlite3.OperationalError: database is locked
        q.put(("err", repr(e)))


def _setup(tmp_path):
    bucket, cache = str(tmp_path / "bucket"), str(tmp_path / "cache")
    writer = Store(LocalBackend(bucket), cache_dir=str(tmp_path / "writer"), name="t")
    for i in range(3):
        writer.put([(f"a/{i}.txt", f"v{i}".encode(), None)])
    reader = Store(LocalBackend(bucket), cache_dir=cache, name="t")
    assert reader.count() == 0 and reader.sync(count=True)["entries"] == 3
    writer.put([("a/3.txt", b"v3", None)])
    writer.compact()  # every segment the reader holds is replaced: its next sync rebuilds
    return bucket, cache, reader._stamp.replace("last_sync", "catalog.sqlite")


def test_rebuild_waits_for_another_writer(tmp_path):
    bucket, cache, catalog = _setup(tmp_path)
    ctx = mp.get_context("spawn")
    ready, q = ctx.Event(), ctx.Queue()
    holder = ctx.Process(target=_hold_write_lock, args=(catalog, 15, ready))
    holder.start(); assert ready.wait(30)
    syncer = ctx.Process(target=_sync, args=(bucket, cache, q))
    syncer.start(); syncer.join(60); holder.join(30)
    assert q.get(timeout=5) == ("ok", 4)


def test_concurrent_rebuilds_all_succeed(tmp_path):
    bucket, cache, _ = _setup(tmp_path)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_sync, args=(bucket, cache, q)) for _ in range(6)]
    [p.start() for p in ps]; [p.join(60) for p in ps]
    assert sorted(q.get(timeout=5) for _ in ps) == [("ok", 4)] * 6


def test_sync_with_a_stale_head_read_does_not_rebuild_or_drop_newer_rows(tmp_path):
    """sync reads HEAD before it takes the catalog write lock. A writer sharing the catalog that appends and applies
    a newer segment in between leaves the catalog holding a segment this HEAD view lacks. That is not a compaction:
    sync must not do the full rebuild (minutes and ~2 GB on a 1.7M-row catalog) or drop the newer segment's rows."""
    import json
    bucket, cache = str(tmp_path / "bucket"), str(tmp_path / "cache")
    p = Store(LocalBackend(bucket), cache_dir=cache, name="t")
    q = Store(LocalBackend(bucket), cache_dir=cache, name="t")
    p.put([("a/0.txt", b"v0", None)], compact=False)
    stale = json.loads(LocalBackend(bucket).get("HEAD"))["segments"]
    q.put([("a/1.txt", b"v1", None)], compact=False)  # appends and applies the newer segment to the shared catalog
    real, calls = p._segment_ids, []

    def first_call_stale():
        calls.append(1)
        if len(calls) == 1:
            real()  # keep the etag bookkeeping, then answer with the view from before q's segment
            p._head_ids = list(stale)
            return list(stale)
        return real()
    p._segment_ids = first_call_stale
    applied = []
    orig = p._apply
    p._apply = lambda rows: (applied.extend(r["p"] for r in rows), orig(rows))
    p.sync()
    assert applied == []  # nothing re-applied: no rebuild
    assert p.read("a/1.txt") == b"v1" and p.count() == 2
    head = set(json.loads(LocalBackend(bucket).get("HEAD"))["segments"])
    assert {r[0] for r in p.db.execute("SELECT id FROM segs")} == head


def test_compaction_renames_the_catalog_segments_instead_of_rebuilding(tmp_path):
    """The merged segment is built from this catalog, so after the HEAD flip the catalog only swaps its segment ids.
    A process sharing the catalog then finds it current: nothing is applied and nothing is rebuilt."""
    bucket, cache = str(tmp_path / "bucket"), str(tmp_path / "cache")
    p = Store(LocalBackend(bucket), cache_dir=cache, name="t")
    for i in range(5):
        p.put([(f"a/{i}.txt", f"v{i}".encode(), None)], compact=False)
    p.delete(["a/0.txt"], compact=False)
    q = Store(LocalBackend(bucket), cache_dir=cache, name="t")
    rebuilds = []
    real = Store._missing

    def spy(self, ids):
        plan = real(self, ids)
        rebuilds.append(bool(plan and plan[0]))
        return plan
    Store._missing = spy
    try:
        out = p.compact()
        assert q.sync()["new"] == 0
    finally:
        Store._missing = real
    assert not any(rebuilds) and out["segment"]
    assert [r[0] for r in q.db.execute("SELECT id FROM segs")] == [out["segment"]]
    assert q.count() == 4 and q.read("a/4.txt") == b"v4"
    fresh = Store(LocalBackend(bucket), cache_dir=str(tmp_path / "fresh"), name="t")
    fresh.sync()
    assert sorted(r["path"] for r in fresh.ls("a/")) == sorted(r["path"] for r in q.ls("a/"))


def test_compaction_does_not_adopt_a_catalog_that_moved_on(tmp_path):
    bucket, cache = str(tmp_path / "bucket"), str(tmp_path / "cache")
    p = Store(LocalBackend(bucket), cache_dir=cache, name="t")
    for i in range(3):
        p.put([(f"a/{i}.txt", f"v{i}".encode(), None)], compact=False)
    snap = [r[0] for r in p.db.execute("SELECT id FROM segs ORDER BY ord")]
    assert not p._adopt_merge("x" * 64, snap[:1], [])  # catalog holds segments outside snap + tail
    assert [r[0] for r in p.db.execute("SELECT id FROM segs ORDER BY ord")] == snap
