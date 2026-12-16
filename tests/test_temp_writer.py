"""Exercise private SQLite shard construction and final search visibility."""
from contextlib import closing
from inspect import getmodule
from unittest.mock import Mock
import sqlite3

import pytest

from test_index import IndexSet, build_index, merge_deltas, mk, update_index


@pytest.mark.parametrize("flag", [None, "0", "yes", "10", "01", " 1 ", "1", ""])
def test_temp_writer(tmp_path, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("INDEX_TEMP_WRITER", raising=False)
    else:
        monkeypatch.setenv("INDEX_TEMP_WRITER", flag)
    path = tmp_path / "stage" / "shard.sqlite"
    path.parent.mkdir()
    connect = Mock(wraps=sqlite3.connect)
    monkeypatch.setattr(sqlite3, "connect", connect)
    writer = getmodule(merge_deltas).GenWriter(str(path))
    try:
        connect.assert_called_once_with("" if flag == "1" else str(path), isolation_level=None)
        assert path.exists() == (flag != "1")
        writer.add_file("sample.md", 6, "abc", "full", [(0, "orchid", 6, None)])
        writer.close({})
    finally:
        writer.c.close()
    assert list(path.parent.iterdir()) == [path]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT rowid FROM chunks WHERE chunks MATCH 'orchid'").fetchall() == [(1,)]


def test_temp_writer_search(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_TEMP_WRITER", "1")
    st, work = mk(tmp_path)
    with closing(st):
        build_index(st, st, jobs=1, work=work)
        for name in ("lavender", "rosemary"):
            st.put([("repos/test.md", name.encode(), {})])
            update_index(st, work=work, jobs=1)
        assert merge_deltas(st, work=work, jobs=1)["mode"] == "merged"
        st.sync()
        ix = IndexSet.open(st)
        try:
            assert not ix.search("lavender")
            assert ix.search("rosemary")[0]["path"] == "repos/test.md"
        finally:
            for conn, _ in ix._conns.values():
                conn.close()
