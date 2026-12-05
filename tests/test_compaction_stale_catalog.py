"""Regression (2026-12-04 lost put): a put read back correct, then a compaction ~2 min later merged the OLD rows for
the same keys. Several processes share one SQLite catalog. A process whose HEAD list was read before another process
applied a newer HEAD took the "compaction replaced segments" path with that stale list and turned rows back in the
shared catalog; a compaction that built its segment from that catalog then wrote the old rows into HEAD."""
import json

from tracedb import Store, LocalBackend


class StaleHeadOnce(LocalBackend):
    """Returns a recorded (old) HEAD on the next get_head call only: a slow process that read HEAD long ago."""

    def __init__(self, root):
        super().__init__(root)
        self.stale = None

    def get_head(self):
        if self.stale is not None:
            h, self.stale = self.stale, None
            return h
        return super().get_head()


def _setup(tmp_path):
    """HEAD_old = [s1, s2] with k = v1; then k = v2 is put and compacted. Returns (bucket, shared cache, HEAD_old)."""
    bucket, shared = str(tmp_path / "bucket"), str(tmp_path / "shared")
    w = Store(LocalBackend(bucket), cache_dir=str(tmp_path / "w"), name="t")
    w.put([("k", b"v1", None)])
    w.put([("other", b"x", None)])
    old_head = LocalBackend(bucket).get_head()
    assert len(json.loads(old_head[0])["segments"]) == 2
    w.put([("k", b"v2", None)])
    w.compact()
    return bucket, shared, old_head


def test_stale_head_sync_does_not_roll_back_shared_catalog(tmp_path):
    bucket, shared, old_head = _setup(tmp_path)
    r = Store(LocalBackend(bucket), cache_dir=shared, name="t")
    r.sync()
    assert r.read("k") == b"v2"
    slow = Store(StaleHeadOnce(bucket), cache_dir=shared, name="t")  # same catalog.sqlite as r
    slow.b.stale = old_head
    slow.sync()
    assert r.read("k") == b"v2"  # the shared catalog still holds the newest row


def test_compaction_merges_head_not_catalog(tmp_path):
    """Whatever the shared catalog holds when the compactor builds its segment, HEAD keeps the newest row."""
    bucket, shared, _ = _setup(tmp_path)
    w = Store(LocalBackend(bucket), cache_dir=str(tmp_path / "w2"), name="t")
    w.put([("k", b"v3", None)])
    c = Store(LocalBackend(bucket), cache_dir=shared, name="t")
    c.sync()
    v3 = c.db.execute("SELECT * FROM entries WHERE path='k'").fetchone()
    orig = c.sync

    def sync_then_turn_back():  # another process turns the row back right after the compactor's sync
        out = orig()
        c.db.execute("UPDATE entries SET sha='0'||sha WHERE path='k'")
        c.db.commit()
        return out
    c.sync = sync_then_turn_back
    c.compact()
    fresh = Store(LocalBackend(bucket), cache_dir=str(tmp_path / "fresh"), name="t")
    fresh.sync()
    assert fresh.db.execute("SELECT * FROM entries WHERE path='k'").fetchone() == v3
    assert fresh.read("k") == b"v3" and fresh.read("other") == b"x"
    assert fresh.verify(deep=True)["ok"]


def test_stale_reader_between_compactor_sync_and_merge_keeps_newest(tmp_path):
    """The production interleaving: a stale reader on the shared catalog runs while a compaction is in progress."""
    bucket, shared, old_head = _setup(tmp_path)
    c = Store(LocalBackend(bucket), cache_dir=shared, name="t")
    c.sync()
    slow = Store(StaleHeadOnce(bucket), cache_dir=shared, name="t")
    orig = c.sync
    fired = []

    def sync_then_stale_reader():
        out = orig()
        if not fired:
            fired.append(1)
            slow.b.stale = old_head
            slow.sync()
        return out
    c.sync = sync_then_stale_reader
    c.compact()
    assert fired
    fresh = Store(LocalBackend(bucket), cache_dir=str(tmp_path / "fresh"), name="t")
    fresh.sync()
    assert fresh.read("k") == b"v2" and fresh.read("other") == b"x"
    c.sync = orig
    c.sync()
    assert c.read("k") == b"v2"
