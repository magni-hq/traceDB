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


@pytest.mark.parametrize("flag,files,want", [("0", 3, 2), ("yes", 3, 2), ("1", 2, 2), ("1", 3, 3)])
def test_retained_tail_boundary(monkeypatch, flag, files, want):
    from inspect import getmodule
    index = getmodule(merge_deltas)
    monkeypatch.setenv("MERGE_RETAIN_TAIL", flag)
    shards = [dict(key=index.PREFIX_KEY + f"g-mt123-{i}.sqlite", files=10) for i in range(2)]
    assert index._retained_size([], 2) == 0
    assert index._retained_size(shards, 2) == 2
    tail = [dict(key="other-0", files=files), dict(key="more-1", files=10)]
    assert index._retained_size(shards + tail, 2) == want
