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


@pytest.mark.parametrize("original,partial", [(3, False), (4, True), (5, True)])
def test_compact_two_full_tails(tmp_path, monkeypatch, original, partial):
    """Keep a larger first fold intact while replacing and deleting its rows."""
    monkeypatch.setenv("MERGE_RETAIN_TAIL", "1")
    st, work = mk(tmp_path)
    try:
        build_index(st, st, jobs=1, work=work)

        def write(values):
            st.put([(f"repos/{k}.md", v.encode(), {}) for k, v in values.items()])
            update_index(st, work=work, jobs=1, small=1)

        write({str(i): f"original{i}" for i in range(original)})
        write({"0": "replacement", "b": "discarded"})
        st.delete(["repos/1.md", "repos/b.md"])
        write({"c": "addedfirst", "d": "addedsecond"})
        result = merge_deltas(st, work=work, jobs=1, small=1)
        assert result["mode"] == ("merged-tail" if partial else "merged")
        assert result["folded"] == (2 if partial else 3)
        assert result["files"] == (3 if partial else original + 1)
        assert result["gens_after"] == (3 if partial else 2)
        write({"c": "nextversion"})
        st.sync()
        ix = IndexSet.open(st)
        try:
            for term in ("original0", "original1", "discarded", "addedfirst"):
                assert not ix.search(term)
            for term in ("replacement", "original2", "nextversion", "addedsecond"):
                assert len(ix.search(term)) == 1
        finally:
            for conn, _ in ix._conns.values():
                conn.close()
    finally:
        st.close()


@pytest.mark.parametrize("retain,folded", [("0", 4), ("1", 2)])
def test_tail_compaction_respects_all_first_shards(tmp_path, monkeypatch, retain, folded):
    from inspect import getmodule
    index = getmodule(merge_deltas)
    monkeypatch.setattr(index, "SHARD_MIN", 1)
    monkeypatch.setenv("MERGE_PARALLEL", "1")
    st, work = mk(tmp_path)
    try:
        build_index(st, st, jobs=1, work=work)
        for keys in ("abcd", "efgh"):
            st.put([(f"repos/{k}.md", f"item{k}".encode(), {}) for k in keys])
            update_index(st, work=work, jobs=1)
        # Create the initial sharded fold without a retained tail.
        monkeypatch.setenv("MERGE_RETAIN_TAIL", "0")
        assert merge_deltas(st, work=work, small=1, jobs=2)["gens_after"] == 3
        first = index._load_manifest(st)["gens"][1:]
        for keys in ("ijk", "lmn"):
            st.put([(f"repos/{k}.md", f"item{k}".encode(), {}) for k in keys])
            update_index(st, work=work, jobs=1)
        monkeypatch.setenv("MERGE_RETAIN_TAIL", retain)
        result = merge_deltas(st, work=work, small=1, jobs=1)
        assert result["folded"] == folded
        if retain == "1":
            assert index._load_manifest(st)["gens"][1:3] == first
            assert result["files"] == 6
    finally:
        st.close()
