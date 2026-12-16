"""A busy index can trade the unchanged-store shortcut for one catalog read."""
from contextlib import closing
from inspect import getmodule
from unittest.mock import Mock

import pytest

from test_index import mk, build_index, update_index


@pytest.mark.parametrize("setting", [None, "", "0", "01", "1 ", "true", "1"])
def test_update_scan_count(tmp_path, monkeypatch, setting):
    ix = getmodule(update_index)
    source = Mock()
    if setting is None:
        monkeypatch.delenv("INDEX_SINGLE_PASS", raising=False)
    else:
        monkeypatch.setenv("INDEX_SINGLE_PASS", setting)
    data = [("notes/fresh.md", "abc", 8, "{}")]
    value = ix.digest(data)
    manifest = dict(scope=[""], catalog_digest=value, gens=[{}])
    monkeypatch.setattr(ix, "_load_manifest", lambda store: manifest)
    probe = Mock(return_value=(value, 1))
    rows = Mock(return_value=data)
    monkeypatch.setattr(ix, "catalog_digest", probe)
    monkeypatch.setattr(ix, "catalog_rows", rows)
    single = setting == "1"
    assert update_index(source, work=tmp_path) == dict(mode="noop", entries=1, gens=1)
    assert probe.call_count == int(not single)
    assert rows.call_count == int(single)


def test_single_pass_respects_manifest_scope(tmp_path, monkeypatch):
    source, work = mk(tmp_path)
    with closing(source):
        build_index(source, prefixes=("repos/", "repos/x/"), jobs=1, work=work)
        monkeypatch.setenv("INDEX_SINGLE_PASS", "1")
        source.put([("notes/new.md", b"outside", {})])
        assert update_index(source, work=work) == dict(mode="noop", entries=2, gens=1)
        ix = getmodule(update_index)
        probe = Mock(wraps=ix.catalog_digest)
        rows = Mock(wraps=ix.catalog_rows)
        monkeypatch.setattr(ix, "catalog_digest", probe)
        monkeypatch.setattr(ix, "catalog_rows", rows)
        source.put([("repos/x/new.md", b"inside", {})])
        assert update_index(source, jobs=1, work=work)["new_or_changed"] == 1
        rows.assert_called_once_with(source, ("repos/", "repos/x/"))
        probe.assert_not_called()
        source.sync()
        assert ix._load_manifest(source)["catalog_digest"] == ix.digest(ix.catalog_rows(source, ("repos/",)))
