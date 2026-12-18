"""Exercise sync in the interval between the HEAD flip and local adoption."""
import json
import sqlite3

import pytest
from tracedb import Store, LocalBackend


def test_sync_during_flip(tmp_path, monkeypatch):
    bucket = str(tmp_path / "bucket")
    def client(cache="cache"):
        return Store(LocalBackend(bucket), cache_dir=str(tmp_path / cache), name="test")
    p, q = client(), client()
    for i in range(4):
        p.put([(f"a/{i}", b"body", None)], compact=False)
    p.delete(["a/0"], compact=False)
    fetched = []
    original = q._fetch_segments
    def track(ids):
        fetched.extend(ids)
        return original(ids)
    monkeypatch.setattr(q, "_fetch_segments", track)
    cas = p.b.cas_head
    def flip(data, etag):
        result = cas(data, etag)
        merged, = json.loads(data)["segments"]
        info = q.sync()
        assert merged not in fetched
        assert info == {"segments": 1, "new": 0}
        assert [r[0] for r in q.db.execute("SELECT id FROM segs")] == [merged]
        assert q.count() == 3
        assert q.locate("a/0") is None
        return result
    monkeypatch.setattr(p.b, "cas_head", flip)
    assert p.compact()["entries"] == 3
    assert q.sync()["new"] == 0
    for st in (p, q):
        st.close()


def test_handoff_replays_tail_and_respects_incremental(tmp_path, monkeypatch):
    bucket = str(tmp_path / "bucket")
    def client(cache):
        return Store(LocalBackend(bucket), cache_dir=str(tmp_path / cache), name="test")
    p, q, remote = client("one"), client("one"), client("other")
    p.put([("a", b"old", None), ("b", b"gone", None)], compact=False)
    p.put([("c", b"unchanged", None)], compact=False)
    cas = p.b.cas_head
    def flip(data, etag):
        result = cas(data, etag)
        remote.put([("a", b"new", None)], compact=False)
        remote.delete(["b"], compact=False)
        assert q.sync_incremental(lock_wait=0)["behind"] == 3
        fetch = q._fetch_segments
        calls = []
        def track(ids):
            calls.append(len(ids))
            return fetch(ids)
        monkeypatch.setattr(q, "_fetch_segments", track)
        assert q.sync() == {"segments": 3, "new": 2}
        assert calls == [2, 0]
        assert q.read("a") == b"new" and q.locate("b") is None
        return result
    monkeypatch.setattr(p.b, "cas_head", flip)
    p.compact()
    assert p.read("a") == b"new" and p.read("c") == b"unchanged"
    assert p.locate("b") is None
    for st in (p, q, remote):
        st.close()


def test_changed_catalog_during_prefetch_falls_back(tmp_path, monkeypatch):
    bucket, cache = str(tmp_path / "bucket"), str(tmp_path / "cache")
    p, q = [Store(LocalBackend(bucket), cache_dir=cache, name="test") for _ in range(2)]
    for name in ("a", "b"):
        p.put([(name, b"value", None)], compact=False)
    cas = p.b.cas_head
    def flip(data, etag):
        result = cas(data, etag)
        merged, = json.loads(data)["segments"]
        fetch = q._fetch_segments
        calls = []
        def invalidate(ids):
            calls.append(ids)
            if len(calls) == 1:
                p.db.execute("DELETE FROM segs WHERE ord=0")
                p.db.execute("DELETE FROM entries WHERE path='a'")
                p.db.commit()
            return fetch(ids)
        monkeypatch.setattr(q, "_fetch_segments", invalidate)
        assert q.sync()["new"] == 1
        assert calls == [[], [merged]]
        assert q.read("a") == b"value"
        return result
    monkeypatch.setattr(p.b, "cas_head", flip)
    p.compact()
    p.close()
    q.close()


def test_proof_requires_ordered_snapshot_and_sweep(tmp_path):
    p = Store(LocalBackend(str(tmp_path / "bucket")), cache_dir=str(tmp_path / "cache"), name="test")
    for name in ("a", "b"):
        p.put([(name, b"value", None)], compact=False)
    snap = [r[0] for r in p.db.execute("SELECT id FROM segs ORDER BY ord")]
    assert p._local_merge([]) is False
    assert p._local_merge(["new"]) is False
    def proof(ids):
        p.db.execute("INSERT OR REPLACE INTO kv VALUES('local_merge',?)", (json.dumps(["new", ids]),))
        p.db.commit()
    proof(snap[::-1])
    assert p._local_merge(["new"]) is False
    proof(snap)
    assert p._local_merge(["new", "tail"])
    assert not p._local_merge(["other", "new"])
    p.db.execute("DELETE FROM segs")
    proof([])
    assert p._local_merge(["new"]) is False
    p.db.executemany("INSERT INTO segs VALUES(?,?)", [(k, i) for i, k in enumerate(snap)])
    proof(snap)
    p.db.execute("DELETE FROM kv WHERE k='gone_sweep'")
    p.db.commit()
    assert p._local_merge(["new"]) is False
    p.close()


def test_plain_append_never_checks_proof(tmp_path, monkeypatch):
    bucket = str(tmp_path / "bucket")
    p, q = [Store(LocalBackend(bucket), cache_dir=str(tmp_path / k), name="test") for k in ("p", "q")]
    p.put([("a", b"a", None)], compact=False)
    q.sync()
    p.put([("b", b"b", None)], compact=False)
    monkeypatch.setattr(q, "_local_merge", lambda ids: pytest.fail("unexpected proof lookup"))
    fetch = q._fetch_segments
    def track(ids):
        assert not q.db._c.in_transaction or not ids
        return fetch(ids)
    monkeypatch.setattr(q, "_fetch_segments", track)
    assert q.sync()["new"] == 1
    p.close()
    q.close()


def test_marker_failure_rolls_back_before_flip(tmp_path, monkeypatch):
    p = Store(LocalBackend(str(tmp_path / "bucket")), cache_dir=str(tmp_path / "cache"), name="test")
    p.put([("a", b"a", None)], compact=False)
    head = p.b.get("HEAD")
    connect = sqlite3.connect
    class Reader(sqlite3.Connection):
        def execute(self, sql, *args):
            if "FROM segs" in sql:
                assert self.in_transaction
            return super().execute(sql, *args)
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, factory=Reader, **kw))
    execute = p.db.execute
    def fail(sql, *args):
        if "INTO kv VALUES('local_merge'" in sql:
            assert p.db._c.in_transaction
            raise sqlite3.OperationalError("injected")
        return execute(sql, *args)
    monkeypatch.setattr(p.db, "execute", fail)
    with pytest.raises(sqlite3.OperationalError, match="injected"):
        p.compact()
    assert not p.db._c.in_transaction
    assert p.b.get("HEAD") == head
    p.close()


def test_remote_merge_prefetched_before_write_lock(tmp_path, monkeypatch):
    bucket = str(tmp_path / "bucket")
    p, q = [Store(LocalBackend(bucket), cache_dir=str(tmp_path / k), name="test") for k in ("p", "q")]
    for name in ("a", "b"):
        p.put([(name, b"old", None)], compact=False)
    q.sync()
    p.put([("a", b"new", None)], compact=False)
    p.delete(["b"], compact=False)
    merged = p.compact()["segment"]
    p.b.delete(f"segments/{merged}.from")  # not recorded what it merged: q must read the merge itself
    fetch = q._fetch_segments
    calls = []
    def track(ids):
        if ids:
            calls.append((ids, q.db._c.in_transaction))
        return fetch(ids)
    monkeypatch.setattr(q, "_fetch_segments", track)
    assert q.sync() == {"segments": 1, "new": 1}
    assert calls == [([merged], False)]
    assert q.read("a") == b"new" and q.locate("b") is None
    p.close()
    q.close()
