"""Integration tests for repeated tiered index merges."""
import json

import pytest

from test_index import IndexSet, build_index, merge_deltas, mk, update_index


@pytest.mark.parametrize("small,expected", [(0, 2), (1, 1), (2, 1)])
def test_large_fold_keeps_tiered_deltas_single_shard(tmp_path, monkeypatch, small, expected):
    import hashlib
    import sys
    from unittest.mock import Mock
    st, work = mk(tmp_path)
    ix = None
    try:
        build_index(st, st, jobs=1, work=work)

        def add(i):
            st.put([(f"traces/n{i}.jsonl", json.dumps({"content": f"testword{i}"}).encode() + b"\n", {})])
            update_index(st, st, jobs=1, work=work)
        for i in range(4):
            add(i)
        # Force the size threshold that splits large merges, even on this tiny store.
        monkeypatch.setattr(f"{merge_deltas.__module__}.SHARD_MIN", 1)
        module = sys.modules[merge_deltas.__module__]
        build = Mock(wraps=module._run_build)
        monkeypatch.setattr(module, "_run_build", build)
        result = merge_deltas(st, st, jobs=2, work=work, min_deltas=3, small=small)
        assert build.call_args.args[3] == expected
        assert result["mode"] == "merged"
        assert result["gens_after"] == 1 + expected
        if small == 2:
            add(4)
            add(5)
            result = merge_deltas(st, st, jobs=2, work=work, min_deltas=3, small=small)
            assert result["mode"] == "merged-tail"
            assert result["files"] == 2 and result["gens_after"] == 3
        st.sync()
        ix = IndexSet.open(st)
        for gen in ix.man["gens"]:
            sha = hashlib.sha256(st.read(gen["key"], max_bytes=-1)).hexdigest()[:12]
            assert gen["key"].endswith(f"-{sha}.sqlite")
        for i in range(6 if small == 2 else 4):
            assert ix.search(f"testword{i}")[0]["path"] == f"traces/n{i}.jsonl"
    finally:
        if ix is not None:
            for conn, _ in ix._conns.values():
                conn.close()
        st.close()


@pytest.mark.parametrize("fail", [False, True])
def test_worker_closes_catalog_even_on_failure(monkeypatch, fail):
    import sys
    from unittest.mock import Mock
    module = sys.modules[merge_deltas.__module__]
    store = Mock()
    opener = Mock(return_value=store)
    worker = Mock(return_value={"files": 1})
    if fail:
        worker.side_effect = OSError("read failed")
    monkeypatch.setattr(module, "open_store", opener)
    monkeypatch.setattr(module, "_build_shard", worker)
    args = ("test", "cache", ["row"], "out")
    if fail:
        with pytest.raises(OSError, match="read failed"):
            module.build_shard(args)
    else:
        assert module.build_shard(args) == {"files": 1}
    opener.assert_called_once_with("test", cache_dir="cache")
    worker.assert_called_once_with(store, ["row"], "out")
    store.close.assert_called_once_with()


@pytest.mark.parametrize("cold", [[], ["traces/archive-x/"]])
def test_manifest_clock_tracks_catalog_changes(monkeypatch, tmp_path, cold):
    from inspect import getmodule
    from types import SimpleNamespace
    from unittest.mock import Mock
    ix = getmodule(merge_deltas)
    dest = Mock()
    clock = Mock(side_effect=[100.25, 220.5, 370, 450.5])
    monkeypatch.setattr(ix, "time", SimpleNamespace(time=clock))

    shard = tmp_path / "chunk.sqlite"
    shard.write_bytes(b"data")
    parts = [dict(file=str(shard), lo="x", hi="x", files=1, chunks=1, bytes=4)]

    def publish(previous, digest, expected, fold=False):
        kind = "base" if previous is None else "delta"
        result = ix._publish(dest, parts if fold else [], {"x": "abc"} if fold else {},
                             "batch", kind, ["old"] if fold else [], previous, [""], digest,
                             cold=cold if previous is None else None)
        key, body, _ = dest.put.call_args.args[0][0]
        assert key == ix.MANIFEST
        assert json.loads(body) == result
        assert result.get("cold", []) == cold
        assert result["built"] == expected
        assert result["catalog_digest"] == digest
        return result

    digest = "a" * 64
    base = publish(None, digest, 100.25)
    first = publish(base, digest, 100.25, fold=True)
    second = publish(first, digest, 100.25)
    publish(second, digest[:-1] + "b", 450.5)
