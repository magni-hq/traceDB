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
