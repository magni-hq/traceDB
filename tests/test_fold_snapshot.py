"""A fold can see catalog edits that the last update did not index."""
import pytest

from test_index import build_index, mk
import sys


@pytest.mark.parametrize("remove", [False, True])
@pytest.mark.parametrize("small", [0, 100])
def test_fold_digest_tracks_served_rows_after_revert(tmp_path, remove, small):
    index = sys.modules[build_index.__module__]
    st, work = mk(tmp_path)
    opts = dict(jobs=1, work=work)
    try:
        index.build_index(st, **opts)
        for name in ("first", "second", "third"):
            path = f"repos/{name}.md"
            st.put([(path, b"oldversion", {})])
            index.update_index(st, **opts)
        previous = index._load_manifest(st)
        if remove:
            st.delete([path])
        else:
            st.put([(path, b"temporaryversion", {})])
        st.sync()
        expected = index.digest(index.catalog_rows(st))
        # Outside the folded set. A full live digest would claim this is served.
        st.put([("repos/extra.md", b"unindexed", {})])
        index.merge_deltas(st, small=small, **opts)
        folded = index._load_manifest(st)
        assert folded["catalog_digest"] == expected
        assert folded["catalog_digest"] != previous["catalog_digest"]
        st.delete(["repos/extra.md"])
        st.put([(path, b"oldversion", {})])
        result = index.update_index(st, **opts)
        assert result["mode"] == "incremental"
        assert result["new_or_changed"] == 1
        assert index._load_manifest(st)["catalog_digest"] == previous["catalog_digest"]
    finally:
        st.close()


def test_fold_excludes_removed_and_shadowed_versions(tmp_path, monkeypatch):
    from unittest.mock import Mock
    index = sys.modules[build_index.__module__]
    store = Mock(dir=str(tmp_path))
    gens = [
        dict(kind="base", lo="a", hi="z", state={"a": "old", "b": "old", "c": "stable"}),
        dict(kind="delta", lo="b", hi="d", state={"b": "new", "d": "added"}, dead=["a"]),
        dict(kind="delta", lo="e", hi="e", state={"e": "added"}, dead=["d"]),
    ]
    manifest = dict(scope=[""], gens=gens, catalog_digest="before")
    monkeypatch.setattr(index, "_load_manifest", lambda dest: manifest)
    monkeypatch.setattr(index, "_load_state", lambda dest, gen: gen["state"])
    # b vanished after the overwrite, d was recreated after the tombstone.
    rows = [("c", "stable"), ("d", "recreated"), ("e", "added")]
    monkeypatch.setattr(index, "catalog_rows", lambda *args: rows)
    monkeypatch.setattr(index, "_run_build", lambda *args: [object()])
    publish = Mock(return_value={"gens": []})
    monkeypatch.setattr(index, "_publish", publish)
    index.merge_deltas(store, work=str(tmp_path))
    args = publish.call_args.args
    assert args[2] == {"e": "added"}
    assert args[5] == ["a", "d"]
    assert args[8] == index.digest([("c", "stable"), ("e", "added")])
