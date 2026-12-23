"""A bounded third tier must preserve replacements across changes of policy."""
import pytest
from test_index import IndexSet, build_index, merge_deltas, mk, update_index


@pytest.mark.parametrize("disable", [True, False])
def test_retained_tail(tmp_path, monkeypatch, disable):
    monkeypatch.setenv("MERGE_RETAIN_TAIL", "1")
    st, work = mk(tmp_path)
    try:
        build_index(st, st, jobs=1, work=work)

        def write(**values):
            st.put([(f"repos/{k}.md", v.encode(), {}) for k, v in values.items()])
            return update_index(st, work=work, small=1)

        def merge():
            return merge_deltas(st, work=work, small=1, jobs=1)

        write(a="firstversion")
        write(a="secondversion", b="stableword")
        assert merge() == {"mode": "noop", "deltas": 2}
        assert write(a="thirdversion")["new_or_changed"] == 1
        assert merge() == {"mode": "noop", "deltas": 3}
        if disable:
            monkeypatch.delenv("MERGE_RETAIN_TAIL")
        assert write(c="addedword")["new_or_changed"] == (3 if disable else 2)
        assert merge()["mode"] == "merged"
        st.sync()
        ix = IndexSet.open(st)
        try:
            assert len(ix.man["gens"]) == 2
            for word in ["firstversion", "secondversion"]:
                assert not ix.search(word)
            for word in ["thirdversion", "stableword", "addedword"]:
                assert len(ix.search(word)) == 1
        finally:
            for conn, _ in ix._conns.values():
                conn.close()
    finally:
        st.close()


@pytest.mark.parametrize("flag,files,want", [("0", 3, 2), ("yes", 3, 2), ("10", 3, 2), (" 1 ", 3, 2), ("1", 2, 2), ("1", 3, 3)])
def test_retained_tail_boundary(monkeypatch, flag, files, want):
    from inspect import getmodule
    index = getmodule(merge_deltas)
    monkeypatch.setenv("MERGE_RETAIN_TAIL", flag)
    shards = [dict(key=index.PREFIX_KEY + f"g-mt123-{i}.sqlite", files=10) for i in range(2)]
    assert index._retained_size([], 2) == 0
    assert index._retained_size(shards, 2) == 2
    tail = [dict(key="other-0", files=files), dict(key="more-1", files=10)]
    assert index._retained_size(shards + tail, 2) == want


@pytest.mark.parametrize("flag,mode,count", [("0", "merged", 8), ("1", "merged-tail", 2)])
def test_unmarked_shards_only_own_their_inclusive_ranges(tmp_path, monkeypatch, flag, mode, count):
    from inspect import getmodule
    index = getmodule(merge_deltas)

    monkeypatch.setenv("MERGE_RETAIN_TAIL", flag)
    monkeypatch.setattr(index, "SHARD_MIN", 1)
    st, work = mk(tmp_path)
    try:
        build_index(st, st, jobs=1, work=work)

        def add(keys):
            st.put([(f"repos/p{k}.md", f"sample{k}".encode(), {}) for k in keys])
            update_index(st, work=work, jobs=1)

        add(range(3))
        add(range(3, 7))
        merge_deltas(st, work=work, jobs=3)
        add([7])
        shards = index._load_manifest(st)["gens"][1:]
        assert [g["files"] for g in shards] == [3, 3, 1, 1]
        result = merge_deltas(st, work=work, jobs=1, small=2)
        assert (result["mode"], result["files"]) == (mode, count)
        last = index._load_manifest(st)["gens"][-1]
        assert set(index._load_state(st, last)) == {f"repos/p{k}.md" for k in range(8 - count, 8)}
    finally:
        st.close()


@pytest.mark.parametrize("writer", ["update", "merge"])
def test_tail_writers_use_configured_limit(tmp_path, monkeypatch, writer):
    monkeypatch.setenv("MERGE_RETAIN_TAIL", "1")
    st, work = mk(tmp_path)
    try:
        build_index(st, st, jobs=1, work=work)
        for names in ("a", "bc"):
            st.put([(f"repos/{k}.md", b"sample", {}) for k in names])
            update_index(st, work=work, jobs=1, small=2)
        st.put([("repos/d.md", b"sample", {})])
        if writer == "update":
            assert update_index(st, work=work, jobs=1, small=2)["new_or_changed"] == 3
        else:
            update_index(st, work=work, jobs=1)
            assert merge_deltas(st, work=work, jobs=1, small=2)["mode"] == "merged"
    finally:
        st.close()


@pytest.mark.parametrize("size, flag, mode", [(4, "1", "merged"), (5, "1", "merged-tail"), (5, "0", "merged")])
def test_oversized_tail_preserves_larger_first_fold(tmp_path, monkeypatch, size, flag, mode):
    monkeypatch.setenv("MERGE_RETAIN_TAIL", "1")
    st, work = mk(tmp_path)
    try:
        build_index(st, st, jobs=1, work=work)
        for keys, word in [("abcde"[:size], "original"), ("af", "middle"), ("fg", "latest")]:
            st.put([(f"repos/{k}.md", word.encode(), {}) for k in keys])
            update_index(st, work=work, small=1)
        monkeypatch.setenv("MERGE_RETAIN_TAIL", flag)
        result = merge_deltas(st, work=work, jobs=1, small=1)
        assert result["mode"] == mode
        assert result["folded"] == (2 if mode == "merged-tail" else 3)
        st.sync()
        ix = IndexSet.open(st)
        try:
            assert len(ix.man["gens"]) == (3 if mode == "merged-tail" else 2)
            assert len(ix.search("original")) == size - 1
            assert len(ix.search("middle")) == 1
            assert len(ix.search("latest")) == 2
        finally:
            for conn, _ in ix._conns.values():
                conn.close()
        assert update_index(st, work=work, small=1)["mode"] == "noop"
    finally:
        st.close()
