"""Exercise _seed_cache through the publisher and local store."""
import os

import pytest

from test_index import mk, build_index, update_index, IndexSet, prefetch


@pytest.mark.parametrize("enabled,downloads", [("1", 0), ("0", 1), ("2", 1)])
def test_seed_cache_base_delta(tmp_path, monkeypatch, enabled, downloads):
    import hashlib
    from pathlib import Path
    monkeypatch.setenv("INDEX_CYCLE_CACHE", enabled)
    st, work = mk(tmp_path)
    try:
        build_index(st, jobs=1, work=work)
        for term in ("nccl", "sparrow"):
            if term == "sparrow":
                st.put([("repos/news.md", b"sparrow migration", {})])
                update_index(st, jobs=1, work=work, small=1)
            ix = IndexSet.open(st)
            key = ix.man["gens"][-1]["key"]
            digest = st.locate(key)["sha"]
            assert key.endswith("-" + digest[:12] + ".sqlite")
            local = Path(st.dir) / ("idx-" + digest[:16] + ".sqlite")
            assert local.exists() == (downloads == 0)
            assert not list(Path(work).glob("*.sqlite"))
            if not downloads:
                try:
                    assert ix.search(term) and not ix.skipped
                finally:
                    for conn, _ in ix._conns.values():
                        conn.close()
            assert prefetch(st)["downloaded"] == downloads
            assert hashlib.sha256(local.read_bytes()).hexdigest() == digest
    finally:
        st.close()


@pytest.mark.parametrize("fault", ["missing", "digest", "modified", "symlink", "unset"])
def test_seed_cache_rejects_stale_or_missing(tmp_path, monkeypatch, fault):
    from pathlib import Path
    st, work = mk(tmp_path)
    put, locate = st.put, st.locate
    monkeypatch.delenv("INDEX_CYCLE_CACHE", raising=False)
    if fault != "unset":
        monkeypatch.setenv("INDEX_CYCLE_CACHE", "1")

    def publish(items):
        result = put(items)
        key, path, meta = items[0]
        if meta.get("kind") == "index-gen":
            stage = Path(path)
            if fault == "modified":
                stage.write_bytes(b"changed")
            elif fault == "symlink":
                target = stage.rename(tmp_path / "target")
                stage.symlink_to(target)
            elif fault in ("missing", "digest"):
                entry = locate(key)
                bad = None if fault == "missing" else dict(entry, sha=entry["sha"][:16] + "0"*48)
                patch.setattr(st, "locate", lambda k: bad if k == key else locate(k))
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(st, "put", publish)
            build_index(st, jobs=1, work=work)
        assert not list(Path(st.dir).glob("idx-*.sqlite"))
        assert prefetch(st)["downloaded"] == 1
    finally:
        st.close()


def test_seed_cache_cross_device(tmp_path, monkeypatch):
    import errno
    monkeypatch.setenv("INDEX_CYCLE_CACHE", "1")
    st, work = mk(tmp_path)
    replace = os.replace
    attempts = []

    def cross_device(src, dst):
        if os.path.basename(dst).startswith("idx-"):
            attempts.append(dst)
            raise OSError(errno.EXDEV, "cross device")
        return replace(src, dst)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", cross_device)
            build_index(st, jobs=1, work=work)
        assert len(attempts) == 1 and not os.path.exists(attempts[0])
        assert prefetch(st)["downloaded"] == 1
        assert os.path.exists(attempts[0])
    finally:
        st.close()


def test_seed_cache_identity_and_result(tmp_path, monkeypatch):
    import hashlib
    import inspect
    from types import SimpleNamespace

    index = inspect.getmodule(build_index)
    stage = tmp_path / "stage"
    stage.write_bytes(b"abc")
    digest = hashlib.sha256(stage.read_bytes()).hexdigest()
    dest = SimpleNamespace(dir=tmp_path, locate=lambda key: {"sha": digest})
    original = stage.stat()
    monkeypatch.delenv("INDEX_CYCLE_CACHE", raising=False)
    assert index._seed_cache(dest, "key", stage, digest, original) is False
    monkeypatch.setenv("INDEX_CYCLE_CACHE", "1")
    # Coarse clocks can give a replacement file the same change time.
    other = SimpleNamespace(st_dev=original.st_dev, st_ino=original.st_ino + 1,
                            st_ctime_ns=original.st_ctime_ns)
    assert index._seed_cache(dest, "key", stage, digest, other) is False
    assert stage.exists()
    assert index._seed_cache(dest, "key", stage, digest, original) is True
    assert not stage.exists()


@pytest.mark.parametrize("overlap", ["publishing", "download"])
def test_prefetch_preserves_concurrent_seed(tmp_path, monkeypatch, overlap):
    from pathlib import Path

    st, work = mk(tmp_path)
    try:
        monkeypatch.delenv("INDEX_CYCLE_CACHE", raising=False)
        build_index(st, jobs=1, work=work)
        monkeypatch.setenv("INDEX_CYCLE_CACHE", "1")
        st.put([("repos/new.txt", b"new content", {})])
        stale = Path(st.dir) / "idx-unused.sqlite"
        stale.write_bytes(b"unused")
        events = []
        with monkeypatch.context() as patch:
            if overlap == "publishing":
                put = st.put

                def publish(items):
                    if items[0][2].get("kind") == "index-manifest":
                        events.append(prefetch(st))
                    return put(items)

                patch.setattr(st, "put", publish)
                update_index(st, jobs=1, work=work)
            else:
                download = st.read_to_file

                def fetch(*args):
                    result = download(*args)
                    patch.undo()
                    events.append(update_index(st, jobs=1, work=work))
                    return result

                patch.setattr(st, "read_to_file", fetch)
                prefetch(st)
        assert len(events) == 1
        assert stale.exists()
        if overlap == "publishing":
            assert events[0] == {"gens": 1, "downloaded": 1, "freed_mb": 0}
        keep = [Path(st.dir) / name for name in ("idx-unused.tmp", "idxother.sqlite")]
        for item in keep:
            item.write_bytes(b"keep")
        assert prefetch(st)["downloaded"] == 0
        assert all(item.read_bytes() == b"keep" for item in keep)
        stale.write_bytes(b"x" * (1 << 20))
        with monkeypatch.context() as patch:
            listdir = os.listdir
            patch.setattr(os, "listdir", lambda path: [stale.name] if path == st.dir else listdir(path))
            assert prefetch(st)["freed_mb"] == 1
        assert not stale.exists()
    finally:
        st.close()
