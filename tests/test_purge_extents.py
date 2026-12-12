import json, os, sys

import pytest

from tracedb import LocalBackend, Store

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import purge_extents as P  # noqa: E402


def mkstore(tmp_path, name="t"):
    st = Store(LocalBackend(tmp_path / "bucket"), cache_dir=str(tmp_path / f"cache-{name}"), name=name)
    st.sync()
    return st


def setup(tmp_path):
    """Three entries in one pack, then 'b' re-put: its old extent is the span to purge."""
    st = mkstore(tmp_path)
    d = {"a": os.urandom(3000), "b": b"SECRET-OLD " * 300, "c": os.urandom(4000)}
    st.put([(p, v, None) for p, v in d.items()], compact=False)
    old = st.locate("b")
    st.put([("b", b"masked new body", None)], compact=False)
    return st, d, old


def raw_pack(st, k):
    return st.b.get(f"packs/{k}.pack")


def test_plan_lists_without_writing(tmp_path):
    st, d, old = setup(tmp_path)
    heads = st.b.get_head()[0]
    rep = P.purge(st, P.load_extents([[old["pack"], old["off"], old["clen"]]]))
    assert rep["packs"] == 1 and rep["spans"] == 1 and rep["purge_bytes"] == old["clen"] and rep["live_rows"] == 2
    assert "repointed" not in rep and st.b.get_head()[0] == heads


def test_run_zeroes_span_keeps_others_and_new_body(tmp_path):
    st, d, old = setup(tmp_path)
    rep = P.purge(st, P.load_extents([[old["pack"], old["off"], old["clen"]]]), run=True)
    assert rep["repointed"] == 2 and rep["bad_reads"] == 0 and rep["still_live"] == 0
    assert st.read("a") == d["a"] and st.read("c") == d["c"] and st.read("b") == b"masked new body"
    new = st.locate("a")["pack"]
    assert new != old["pack"] and st.locate("c")["pack"] == new
    blob = raw_pack(st, new)
    assert len(blob) == len(raw_pack(st, old["pack"]))
    assert blob[old["off"]:old["off"] + old["clen"]] == bytes(old["clen"])
    # another process's catalog sees the repoint too
    assert mkstore(tmp_path, "other").read("a") == d["a"]


def test_delete_removes_old_pack_and_cache(tmp_path):
    st, d, old = setup(tmp_path)
    st.read("a")  # populate this host's block cache for the old pack
    k = old["pack"]
    assert os.listdir(os.path.join(st.dir, "blocks", k[:2]))
    rep = P.purge(st, P.load_extents([[k, old["off"], old["clen"]]]), run=True, delete=True)
    assert rep["deleted"] == 1 and rep["kept_still_named"] == 0
    assert st.b.size(f"packs/{k}.pack") is None
    assert not [f for f in os.listdir(os.path.join(st.dir, "blocks", k[:2])) if f.startswith(k)]
    assert st.read("a") == d["a"] and st.read("c") == d["c"]
    assert mkstore(tmp_path, "fresh").read("c") == d["c"]


def test_refuses_live_span(tmp_path):
    st, d, old = setup(tmp_path)
    a = st.locate("a")
    with pytest.raises(SystemExit, match="still live content"):
        P.purge(st, P.load_extents([[a["pack"], a["off"], a["clen"]]]), run=True)
    assert st.read("a") == d["a"]


def test_refuses_span_past_end_and_bad_rows(tmp_path):
    st, d, old = setup(tmp_path)
    size = st.b.size(f"packs/{old['pack']}.pack")
    with pytest.raises(SystemExit, match="past the pack"):
        P.purge(st, P.load_extents([[old["pack"], size - 1, 2]]))
    with pytest.raises(SystemExit, match="bad extent"):
        P.load_extents([["x", 0, 1]])
    with pytest.raises(SystemExit, match="bad extent"):
        P.load_extents([[old["pack"], 0, 0]])


def test_pack_without_live_rows_is_only_deleted(tmp_path):
    st = mkstore(tmp_path)
    st.put([("z", b"only version " * 50, None)], compact=False)
    old = st.locate("z")
    st.put([("z", b"replacement", None)], compact=False)
    rep = P.purge(st, P.load_extents([[0, old["pack"], old["off"], old["clen"]]]), run=True, delete=True)
    assert rep["live_rows"] == 0 and rep["repointed"] == 0 and rep["deleted"] == 1
    assert st.read("z") == b"replacement"


def test_concurrent_put_is_not_reverted(tmp_path, monkeypatch):
    """A put lands between reading the catalog and the CAS: the repoint is rebuilt, the new body stays."""
    st, d, old = setup(tmp_path)
    other = mkstore(tmp_path, "w")
    real, fired = st.b.cas_head, []

    def cas(data, etag):
        if not fired:
            fired.append(1)
            other.put([("a", b"a changed meanwhile", None)], compact=False)
        return real(data, etag)

    monkeypatch.setattr(st.b, "cas_head", cas)
    rep = P.purge(st, P.load_extents([[old["pack"], old["off"], old["clen"]]]), run=True)
    assert fired and rep["repointed"] == 1 and rep["bad_reads"] == 0
    assert st.read("a") == b"a changed meanwhile" and st.read("c") == d["c"]
    assert mkstore(tmp_path, "fresh").read("a") == b"a changed meanwhile"


def test_put_between_catalog_read_and_cas_is_kept(tmp_path, monkeypatch):
    """Another writer commits after the catalog was read but before the CAS: its segment must stay in HEAD."""
    st, d, old = setup(tmp_path)
    other = mkstore(tmp_path, "w")
    real, fired = st.b.put_if_absent, []

    def put(key, data):
        if key.startswith("segments/") and not fired:
            fired.append(1)
            other.put([("a", b"a changed meanwhile", None)], compact=False)
        return real(key, data)

    monkeypatch.setattr(st.b, "put_if_absent", put)
    rep = P.purge(st, P.load_extents([[old["pack"], old["off"], old["clen"]]]), run=True)
    assert fired and rep["bad_reads"] == 0
    fresh = mkstore(tmp_path, "fresh")
    assert fresh.read("a") == b"a changed meanwhile" and fresh.read("c") == d["c"]


def test_bad_readback_is_counted_and_blocks_delete(tmp_path, monkeypatch):
    st, d, old = setup(tmp_path)
    real = st.read
    monkeypatch.setattr(st, "read", lambda p, *a, **k: b"damaged" if p == "c" else real(p, *a, **k))
    with pytest.raises(SystemExit, match="not deleting: 1 bad read"):
        P.purge(st, P.load_extents([[old["pack"], old["off"], old["clen"]]]), run=True, delete=True)
    assert st.b.size(f"packs/{old['pack']}.pack") is not None
    monkeypatch.setattr(st, "read", real)
    assert P.verify(st, ["a", "c"]) == 0


def test_delete_old_keeps_a_pack_a_live_row_names(tmp_path):
    st, d, old = setup(tmp_path)
    rep = P.delete_old(st, [old["pack"]])
    assert rep == {"deleted": 0, "kept_still_named": 1}
    assert st.b.size(f"packs/{old['pack']}.pack") is not None and st.read("a") == d["a"]
