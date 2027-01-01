import json, os, shutil, socket, sys, tempfile, threading, time, types

import pytest

from tracedb import ask as A, serve as S


@pytest.fixture
def sockdir():
    d = tempfile.mkdtemp(prefix="tas", dir="/tmp")  # AF_UNIX paths are limited to ~107 bytes: tmp_path can be longer
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def server(sockdir, monkeypatch):
    """A running AskServer for store "mem://s" whose ask returns a canned answer naming the question."""
    path = os.path.join(sockdir, "ask.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", path)
    calls = []

    def fake_ask(st, question, limit=8, page=True, index_store=None):
        calls.append((st, question, limit, page))
        if question == "boom":
            raise RuntimeError("bad")
        return {"question": question, "query": question, "hits": [], "timing": {"total": 0.01}}

    monkeypatch.setattr(A, "ask", fake_ask)
    with open(os.devnull, "w") as log:
        srv = S.AskServer(path, "mem://s", "STORE", log=log)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        srv.calls, srv.thread = calls, t
        yield srv
        srv.shutdown()
        srv.server_close()


def test_answers_over_the_socket_rendered_and_json(server):
    assert S.ask_via_server("mem://s", "where is alpha", 5, False, False) == A.render(
        {"question": "where is alpha", "query": "where is alpha", "hits": [], "timing": {"total": 0.01}})
    out = S.ask_via_server("mem://s", "where is beta", 3, True, True)
    assert json.loads(out)["question"] == "where is beta"
    assert server.calls == [("STORE", "where is alpha", 5, False), ("STORE", "where is beta", 3, True)]


def test_socket_is_private(server):
    assert oct(os.stat(server.path).st_mode & 0o777) == "0o600"


def test_another_store_or_settings_fall_back(server, monkeypatch):
    assert S.ask_via_server("mem://other", "q", 8, True, False) is None
    monkeypatch.setenv("TRACEDB_ASK_FACTS", "0")  # a client setting the server does not share
    assert S.ask_via_server("mem://s", "q", 8, True, False) is None
    monkeypatch.setenv("TRACEDB_ASK_SOCK_TIMEOUT", "30")  # client-only knobs never refuse
    monkeypatch.delenv("TRACEDB_ASK_FACTS")
    assert S.ask_via_server("mem://s", "q", 8, True, False) is not None
    assert [c[1] for c in server.calls] == ["q"]


def test_a_failing_ask_falls_back(server):
    assert S.ask_via_server("mem://s", "boom", 8, True, False) is None
    assert S.ask_via_server("mem://s", "fine", 8, True, False) is not None  # the server lives on


def test_no_server_or_switched_off(sockdir, monkeypatch):
    monkeypatch.setenv("TRACEDB_ASK_SOCK", os.path.join(sockdir, "none.sock"))
    assert S.ask_via_server("mem://s", "q", 8, True, False) is None
    stale = os.path.join(sockdir, "stale.sock")  # a socket file nobody listens on
    s = socket.socket(socket.AF_UNIX); s.bind(stale); s.close()
    monkeypatch.setenv("TRACEDB_ASK_SOCK", stale)
    assert S.ask_via_server("mem://s", "q", 8, True, False) is None
    monkeypatch.setenv("TRACEDB_ASK_SOCK", "0")
    assert S.sock_path() is None and S.ask_via_server("mem://s", "q", 8, True, False) is None


def test_default_socket_under_the_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("TRACEDB_ASK_SOCK")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert S.sock_path() == str(tmp_path / "tracedb" / "ask.sock")


def test_exits_after_its_code_changed(server, monkeypatch):
    monkeypatch.setattr(S, "code_sig", lambda: (("changed", 1, 1),))
    assert S.ask_via_server("mem://s", "last", 8, True, False) is not None  # answers, then shuts down
    server.thread.join(5)
    assert not server.thread.is_alive()


def test_close_leaves_a_successors_socket(sockdir, monkeypatch):
    path = os.path.join(sockdir, "ask.sock")
    old = S.AskServer(path, "mem://s", "STORE")
    new = S.AskServer(path, "mem://s", "STORE")  # takes the path over atomically
    old.server_close()
    assert os.path.exists(path)
    new.server_close()
    assert not os.path.exists(path)


def test_cli_prints_the_servers_answer_without_opening_the_store(server, capsys, monkeypatch):
    from tracedb import cli
    import tracedb.store as store_mod
    monkeypatch.setattr(store_mod, "open_store", lambda *a, **k: pytest.fail("opened the store"))
    assert cli.main(["--store", "mem://s", "ask", "--json", "gamma", "delta"]) == 0
    assert json.loads(capsys.readouterr().out)["question"] == "gamma delta"


def test_cli_asks_in_process_without_a_server(sockdir, monkeypatch, capsys):
    from tracedb import cli
    import tracedb.store as store_mod
    monkeypatch.setenv("TRACEDB_ASK_SOCK", os.path.join(sockdir, "none.sock"))
    monkeypatch.setattr(store_mod, "open_store", lambda url: "LOCAL")
    seen = []
    monkeypatch.setattr(A, "ask", lambda st, q, limit, page, ist: seen.append((st, q)) or
                        {"question": q, "query": q, "hits": [], "timing": {"total": 0}})
    assert cli.main(["--store", "mem://s", "ask", "--json", "epsilon"]) == 0
    assert seen == [("LOCAL", "epsilon")]
    assert json.loads(capsys.readouterr().out)["question"] == "epsilon"


def test_cli_keeps_open_store_importable():
    from tracedb.cli import open_store, NotFound  # noqa: F401  (older tools import it from here)
    import tracedb.store as store_mod
    assert open_store is store_mod.open_store


def _onto_dir(tmp_path):
    d = tmp_path / "onto"
    d.mkdir()
    (d / "ontology.jsonl").write_text('{"id": "a"}\n')
    (d / "meta.json").write_text("{}")
    return d


def test_ontology_loads_once_until_its_files_change(tmp_path, monkeypatch):
    d = _onto_dir(tmp_path)
    monkeypatch.setenv("ONTOLAGNI_DIR", str(d))
    loads = []
    fake = types.ModuleType("ontolagni.query")
    fake.Onto = lambda path: loads.append(path) or object()
    monkeypatch.setitem(sys.modules, "ontolagni", types.ModuleType("ontolagni"))
    monkeypatch.setitem(sys.modules, "ontolagni.query", fake)
    monkeypatch.setattr(A, "_ONTO", {})
    first = A._load_onto()
    assert A._load_onto() is first and len(loads) == 1
    (d / "ontology.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n')  # ontology-sync rewrote it
    second = A._load_onto()
    assert second is not first and len(loads) == 2
    assert A._load_onto() is second and len(loads) == 2
    os.utime(d / "meta.json", ns=(1, 1))  # an mtime-only change counts too
    assert A._load_onto() is not second and len(loads) == 3


def test_no_ontology_dir_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("ONTOLAGNI_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("ONTOLOGY_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(A, "_ONTO", {})
    assert A._load_onto() is None and A._ONTO == {}


def test_ontology_settings_refuse_and_client_only_knobs_do_not(server, monkeypatch):
    for k in ("ONTOLAGNI_X", "ONTOLOGY_X"):  # the ontology the answer reads
        monkeypatch.setenv(k, "1")
        assert S.ask_via_server("mem://s", "q", 8, True, False) is None
        monkeypatch.delenv(k)
    assert server.calls == []


def test_ontology_dir_aliases_and_symlinks_match_while_different_dirs_refuse(sockdir, tmp_path, monkeypatch):
    (tmp_path / "real").mkdir()
    (tmp_path / "other").mkdir()
    real = _onto_dir(tmp_path / "real")
    other = _onto_dir(tmp_path / "other")
    home = tmp_path / "home"
    home.mkdir()
    link = home / "ontology"
    os.symlink(real, link)
    path = os.path.join(sockdir, "ask.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ONTOLAGNI_DIR", str(real))
    monkeypatch.setenv("ONTOLOGY_DIR", str(real))
    calls = []
    monkeypatch.setattr(A, "ask", lambda st, q, limit=8, page=True: calls.append(q) or
                        {"question": q, "query": q, "hits": [], "timing": {"total": 0}})
    with open(os.devnull, "w") as log:
        srv = S.AskServer(path, "mem://s", "STORE", log=log)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            # Symlinked ONTOLAGNI_DIR -> same real ontology: served
            monkeypatch.setenv("ONTOLAGNI_DIR", str(link))
            assert S.ask_via_server("mem://s", "sym", 8, True, True) is not None
            # Trailing slash -> same real ontology: served
            monkeypatch.setenv("ONTOLAGNI_DIR", str(real) + os.sep)
            assert S.ask_via_server("mem://s", "slash", 8, True, True) is not None
            # ONTOLAGNI_DIR unset, ONTOLOGY_DIR points to same ontology: served
            monkeypatch.delenv("ONTOLAGNI_DIR")
            assert S.ask_via_server("mem://s", "fallback-env", 8, True, True) is not None
            # Both unset, ~/ontology symlink resolves to same ontology: served
            monkeypatch.delenv("ONTOLOGY_DIR")
            assert S.ask_via_server("mem://s", "fallback-home", 8, True, True) is not None
            # Different real ontology directory: refused
            monkeypatch.setenv("ONTOLAGNI_DIR", str(other))
            assert S.ask_via_server("mem://s", "other", 8, True, True) is None
            # No ontology available on client while server has one: refused
            monkeypatch.setenv("ONTOLAGNI_DIR", str(tmp_path / "missing"))
            monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
            assert S.ask_via_server("mem://s", "missing", 8, True, True) is None
        finally:
            srv.shutdown(); srv.server_close()
            t.join(5)
    assert calls == ["sym", "slash", "fallback-env", "fallback-home"]


def test_ontology_dir_relative_paths_and_none_vs_present_refuse(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    onto_a = _onto_dir(tmp_path / "a")
    _onto_dir(tmp_path / "b")
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    monkeypatch.delenv("ONTOLOGY_DIR", raising=False)
    monkeypatch.setenv("ONTOLAGNI_DIR", "onto")
    monkeypatch.chdir(tmp_path / "a")
    sa = S.settings()
    assert S._effective_onto_dir() == os.path.realpath(str(onto_a))
    monkeypatch.chdir(tmp_path / "b")
    sb = S.settings()
    assert sa["ONTOLAGNI_DIR"] != sb["ONTOLAGNI_DIR"]
    # ONTOLOGY_DIR fallback works even when ONTOLAGNI_DIR is unset and ~/ontology is absent
    monkeypatch.delenv("ONTOLAGNI_DIR")
    monkeypatch.setenv("ONTOLOGY_DIR", str(onto_a))
    assert S._effective_onto_dir() == os.path.realpath(str(onto_a))
    assert S.settings()["ONTOLAGNI_DIR"] == os.path.realpath(str(onto_a))
    monkeypatch.delenv("ONTOLOGY_DIR")
    monkeypatch.setenv("ONTOLAGNI_DIR", str(tmp_path / "missing"))
    assert S._effective_onto_dir() is None
    assert "ONTOLAGNI_DIR" not in S.settings()


def test_ontology_dir_symlink_dotdot_not_collapsed_and_refuses_parent(sockdir, tmp_path, monkeypatch):
    """`p/link/..` where `p/link -> p/B/child` resolves to `p/B` (not `p`), refusing a server on `p`."""
    from io import StringIO

    p = tmp_path / "p"
    p.mkdir()
    (p / "ontology.jsonl").write_text('{"id": "P"}\n')
    b = p / "B"
    (b / "child").mkdir(parents=True)
    (b / "ontology.jsonl").write_text('{"id": "B"}\n')
    os.symlink(b / "child", p / "link")
    os.symlink(b / "nonexistent_child", p / "dangling")
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()

    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.delenv("ONTOLOGY_DIR", raising=False)

    abs_dotdot = f"{p}/link/.."
    monkeypatch.setenv("ONTOLAGNI_DIR", abs_dotdot)
    assert S._onto_candidates()[0] == abs_dotdot
    assert S._effective_onto_dir() == os.path.realpath(str(b)) == os.path.realpath(A._onto_dir())

    # Non-existent intermediate and dangling symlink before `..` must not collapse to `p`.
    for bad in (f"{p}/missing/..", f"{p}/dangling/.."):
        monkeypatch.setenv("ONTOLAGNI_DIR", bad)
        assert S._effective_onto_dir() is None
        assert A._onto_dir() is None

    # Relative `link/..` is anchored without normpath and still resolves to `p/B` even after chdir.
    monkeypatch.chdir(p)
    monkeypatch.setenv("ONTOLAGNI_DIR", "link/..")
    assert S._onto_candidates()[0] == os.path.join(os.getcwd(), "link/..")
    assert S._effective_onto_dir() == os.path.realpath(str(b)) == os.path.realpath(A._onto_dir())

    calls = []
    monkeypatch.setattr(A, "ask", lambda st, q, limit=8, page=True: calls.append(q) or
                        {"question": q, "query": q, "hits": [], "timing": {"total": 0}})

    # Server on `p`: client on `p/link/..` (absolute or relative) must be refused.
    path_p = os.path.join(sockdir, "p.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", path_p)
    monkeypatch.setenv("ONTOLAGNI_DIR", str(p))
    log_p = StringIO()
    srv_p = S.AskServer(path_p, "mem://s", "STORE", log=log_p)
    t_p = threading.Thread(target=srv_p.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t_p.start()
    try:
        monkeypatch.setenv("ONTOLAGNI_DIR", abs_dotdot)
        assert S.ask_via_server("mem://s", "abs-mismatch", 8, True, True) is None
        monkeypatch.chdir(p)
        monkeypatch.setenv("ONTOLAGNI_DIR", "link/..")
        assert S.ask_via_server("mem://s", "rel-mismatch", 8, True, True) is None
        assert calls == []
    finally:
        srv_p.shutdown(); srv_p.server_close()
        t_p.join(5)
    assert "ask-serve: refused, settings differ: ONTOLAGNI_DIR" in log_p.getvalue()

    # Server started with relative `link/..` (resolving to `p/B`): refuses `p`, serves `p/B` and `p/link/..` even after chdir.
    path_b = os.path.join(sockdir, "b.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", path_b)
    monkeypatch.chdir(p)
    monkeypatch.setenv("ONTOLAGNI_DIR", "link/..")
    with open(os.devnull, "w") as log_b:
        srv_b = S.AskServer(path_b, "mem://s", "STORE", log=log_b)
        monkeypatch.chdir(tmp_path)
        assert srv_b._current_settings()["ONTOLAGNI_DIR"] == os.path.realpath(str(b))
        t_b = threading.Thread(target=srv_b.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_b.start()
        try:
            monkeypatch.setenv("ONTOLAGNI_DIR", str(p))
            assert S.ask_via_server("mem://s", "parent-refused", 8, True, True) is None
            monkeypatch.setenv("ONTOLAGNI_DIR", str(b))
            assert S.ask_via_server("mem://s", "exact-b", 8, True, True) is not None
            monkeypatch.setenv("ONTOLAGNI_DIR", abs_dotdot)
            assert S.ask_via_server("mem://s", "dotdot-b", 8, True, True) is not None
        finally:
            srv_b.shutdown(); srv_b.server_close()
            t_b.join(5)
    assert calls == ["exact-b", "dotdot-b"]


def test_ontology_dir_precedence_matches_ask_onto_dir(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    onto_a = _onto_dir(tmp_path / "a")
    onto_b = _onto_dir(tmp_path / "b")
    onto_c = _onto_dir(tmp_path / "c")
    home = tmp_path / "home"
    home.mkdir()
    os.symlink(onto_c, home / "ontology")
    monkeypatch.setenv("HOME", str(home))
    # All three valid and distinct: ONTOLAGNI_DIR wins over ONTOLOGY_DIR and ~/ontology
    monkeypatch.setenv("ONTOLAGNI_DIR", str(onto_a))
    monkeypatch.setenv("ONTOLOGY_DIR", str(onto_b))
    assert S._effective_onto_dir() == os.path.realpath(str(onto_a)) == os.path.realpath(A._onto_dir())
    assert S.settings()["ONTOLAGNI_DIR"] == os.path.realpath(str(onto_a))
    # ONTOLAGNI_DIR unset, empty (even with cwd holding ontology.jsonl), or missing: ONTOLOGY_DIR wins over ~/ontology
    monkeypatch.delenv("ONTOLAGNI_DIR")
    assert S._effective_onto_dir() == os.path.realpath(str(onto_b)) == os.path.realpath(A._onto_dir())
    assert S.settings()["ONTOLAGNI_DIR"] == os.path.realpath(str(onto_b))
    monkeypatch.chdir(onto_a)
    monkeypatch.setenv("ONTOLAGNI_DIR", "")
    assert S._effective_onto_dir() == os.path.realpath(str(onto_b)) == os.path.realpath(A._onto_dir())
    monkeypatch.setenv("ONTOLAGNI_DIR", str(tmp_path / "missing"))
    assert S._effective_onto_dir() == os.path.realpath(str(onto_b)) == os.path.realpath(A._onto_dir())
    # Both env vars unset: ~/ontology wins
    monkeypatch.delenv("ONTOLAGNI_DIR")
    monkeypatch.delenv("ONTOLOGY_DIR")
    assert S._effective_onto_dir() == os.path.realpath(str(onto_c)) == os.path.realpath(A._onto_dir())
    assert S.settings()["ONTOLAGNI_DIR"] == os.path.realpath(str(onto_c))


def test_server_rechecks_ontology_alias_and_fallback_drift(tmp_path, sockdir, monkeypatch):
    """Retargeting an alias, creating a higher-precedence dir after fallback, or removing it must refuse pinned clients."""
    import types
    from pathlib import Path

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    onto_a = _onto_dir(tmp_path / "a")
    onto_b = _onto_dir(tmp_path / "b")
    for p, tag in ((onto_a, "A"), (onto_b, "B")):
        (p / "ontology.jsonl").write_text(json.dumps({"id": tag}) + "\n")
        (p / "meta.json").write_text("{}\n")
    # Make A and B share identical mtime/size to verify _onto_key distinguishes realpaths.
    st_a = os.stat(onto_a / "ontology.jsonl")
    for name in ("ontology.jsonl", "meta.json"):
        os.utime(onto_b / name, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))

    seen_dirs = []

    class FakeOnto:
        def __init__(self, d):
            seen_dirs.append(d)
            row = json.loads((Path(d) / "ontology.jsonl").read_text())
            self.nodes = {row["id"]: row}
            self.df = {}

        def find(self, *args, **kwargs):
            return list(self.nodes.values())

    fake_pkg = types.ModuleType("ontolagni")
    fake_q = types.SimpleNamespace(Onto=FakeOnto, __file__=A.__file__)
    monkeypatch.setitem(sys.modules, "ontolagni", fake_pkg)
    monkeypatch.setitem(sys.modules, "ontolagni.query", fake_q)
    monkeypatch.setattr(A, "also", lambda *a: None)
    monkeypatch.setattr(A, "facts_numbers", lambda *a: None)
    monkeypatch.setattr(A, "facts_claims", lambda *a: None)
    monkeypatch.setattr(A, "_ONTO", {})

    def _ask_as(pinned_dir):
        req_settings = {k: v for k, v in S.settings().items() if k != "ONTOLAGNI_DIR"}
        if pinned_dir is not None:
            req_settings["ONTOLAGNI_DIR"] = os.path.realpath(str(pinned_dir))
        req = {"store": "mem://s", "text": "q", "limit": 8, "page": True, "json": True, "settings": req_settings}
        return srv.answer(req)

    # 1. Symlink alias A -> B, then removed (and fallback also removed -> None)
    alias = tmp_path / "active"
    os.symlink(onto_a, alias)
    home = tmp_path / "empty_home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ONTOLAGNI_DIR", str(alias))
    monkeypatch.setenv("ONTOLOGY_DIR", str(onto_a))
    assert A._onto_key(str(alias)) == A._onto_key(str(onto_a)) != A._onto_key(str(onto_b))

    path = os.path.join(sockdir, "alias.sock")
    log_path = os.path.join(sockdir, "alias.log")
    with open(log_path, "w+") as log:
        srv = S.AskServer(path, "mem://s", None, log=log)
        try:
            r1 = _ask_as(onto_a)
            assert json.loads(r1["out"])["hits"][0]["id"] == "A"
            assert seen_dirs[-1] == os.path.realpath(str(onto_a))
            assert not hasattr(A._ONTO_EXPECT, "expected")

            # Atomically retarget alias -> B: client pinned to A must be refused; client pinned to B gets B.
            nxt = tmp_path / "active_next"
            os.symlink(onto_b, nxt)
            os.replace(nxt, alias)
            r_refused = _ask_as(onto_a)
            assert r_refused == {"error": "settings differ"}
            r_b = _ask_as(onto_b)
            assert json.loads(r_b["out"])["hits"][0]["id"] == "B"
            assert seen_dirs[-1] == os.path.realpath(str(onto_b))

            # Remove alias and fallback ontology.jsonl: effective onto becomes None; client pinned to B is refused.
            os.unlink(alias)
            (onto_a / "ontology.jsonl").unlink()
            assert _ask_as(onto_b) == {"error": "settings differ"}
            assert "out" in _ask_as(None)
        finally:
            srv.server_close()
    assert "settings differ: ONTOLAGNI_DIR" in Path(log_path).read_text()

    # 2. Fallback: ONTOLAGNI_DIR absent at startup (uses ONTOLOGY_DIR=A), then ONTOLAGNI_DIR appears pointing to B.
    (onto_a / "ontology.jsonl").write_text(json.dumps({"id": "A"}) + "\n")
    fallback_alias = tmp_path / "late_primary"
    monkeypatch.setenv("ONTOLAGNI_DIR", str(fallback_alias))
    monkeypatch.setenv("ONTOLOGY_DIR", str(onto_a))
    path2 = os.path.join(sockdir, "fallback.sock")
    with open(os.devnull, "w") as log:
        srv = S.AskServer(path2, "mem://s", None, log=log)
        try:
            assert json.loads(_ask_as(onto_a)["out"])["hits"][0]["id"] == "A"
            os.symlink(onto_b, fallback_alias)
            assert _ask_as(onto_a) == {"error": "settings differ"}
            assert json.loads(_ask_as(onto_b)["out"])["hits"][0]["id"] == "B"
        finally:
            srv.server_close()


def test_server_refuses_toctou_onto_drift_during_ask(tmp_path, sockdir, monkeypatch):
    """If the effective ontology dir drifts between admission and _load_onto(), AskServer refuses and cleans up."""
    from io import StringIO
    from unittest.mock import Mock
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    onto_a = _onto_dir(tmp_path / "a")
    onto_b = _onto_dir(tmp_path / "b")
    alias = tmp_path / "active"
    os.symlink(onto_a, alias)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ONTOLAGNI_DIR", "active")
    monkeypatch.delenv("ONTOLOGY_DIR", raising=False)
    assert S._onto_candidates()[0] == os.path.abspath(str(alias))
    # Explicit empty candidates tuple must not fall back to environment candidates.
    assert S._effective_onto_dir(()) is None

    def ask_with_midflight_retarget(st, q, limit=8, page=True):
        nxt = tmp_path / "swap"
        os.symlink(onto_b, nxt)
        os.replace(nxt, alias)
        A._load_onto()
        raise AssertionError("should have raised OntoDirDrift")

    monkeypatch.setattr(A, "ask", ask_with_midflight_retarget)
    path = os.path.join(sockdir, "toctou.sock")
    log = StringIO()
    monkeypatch.setattr(log, "flush", Mock(wraps=log.flush))
    srv = S.AskServer(path, "mem://s", None, log=log)
    try:
        req_settings = {**S.settings(), "ONTOLAGNI_DIR": os.path.realpath(str(onto_a))}
        req = {"store": "mem://s", "text": "q", "limit": 8, "page": True, "json": True,
               "settings": req_settings}
        assert srv.answer(req) == {"error": "settings differ"}
        assert not hasattr(A._ONTO_EXPECT, "expected")
    finally:
        srv.server_close()
    assert log.getvalue() == "ask-serve: refused, settings differ: ONTOLAGNI_DIR\n"
    log.flush.assert_called_once_with()


def test_current_and_refuse_settings_and_lock_wait_drift(tmp_path, sockdir, monkeypatch):
    """Direct coverage of _current_settings(), _refuse_settings(), missing settings, lock-wait drift, and answer defaults."""
    from io import StringIO
    from unittest.mock import Mock

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    onto_a = _onto_dir(tmp_path / "a")
    onto_b = _onto_dir(tmp_path / "b")
    alias = tmp_path / "active"
    os.symlink(onto_a, alias)
    home = tmp_path / "empty_home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ONTOLAGNI_DIR", str(alias))
    monkeypatch.delenv("ONTOLOGY_DIR", raising=False)

    # Even when constructed with explicit env= (as serve() does), _current_settings() tracks alias drift.
    env = S.settings()
    path = os.path.join(sockdir, "direct.sock")
    log = StringIO()
    monkeypatch.setattr(log, "flush", Mock(wraps=log.flush))
    srv = S.AskServer(path, "mem://s", "STORE", log=log, env=env)
    try:
        assert srv._current_settings()["ONTOLAGNI_DIR"] == os.path.realpath(str(onto_a))
        # Direct _refuse_settings() checks: None req_settings, disjoint keys, shared unchanged key, flush=True.
        assert srv._refuse_settings(None, {"ONTOLAGNI_DIR": "/a"}) == {"error": "settings differ"}
        assert srv._refuse_settings(
            {"TRACEDB_Z": "1", "TRACEDB_A": "2", "TRACEDB_SAME": "ok"},
            {"ONTOLAGNI_DIR": "/a", "TRACEDB_SAME": "ok"},
        ) == {"error": "settings differ"}
        assert log.getvalue().splitlines() == [
            "ask-serve: refused, settings differ: ONTOLAGNI_DIR",
            "ask-serve: refused, settings differ: ONTOLAGNI_DIR, TRACEDB_A, TRACEDB_Z",
        ]
        assert log.flush.call_count == 2

        # Missing "settings" key on request must refuse cleanly via req.get("settings") without KeyError.
        log.seek(0); log.truncate(0)
        assert srv.answer({"store": "mem://s", "text": "q"}) == {"error": "settings differ"}
        assert "ONTOLAGNI_DIR" in log.getvalue()

        # Answer defaults (limit=8, page=True), explicit limit=0, and page vs json flag independence.
        seen = []
        monkeypatch.setattr(A, "ask", lambda st, q, limit=8, page=True: seen.append((st, q, limit, page)) or
                            {"question": q, "query": q, "hits": [], "timing": {"total": 0}})
        cur = srv._current_settings()
        r_def = srv.answer({"store": "mem://s", "settings": cur, "text": "defaults"})
        assert r_def == {"out": A.render({"question": "defaults", "query": "defaults", "hits": [], "timing": {"total": 0}})}
        r_zero = srv.answer({"store": "mem://s", "settings": cur, "text": "zero", "limit": 0, "page": False, "json": True})
        assert json.loads(r_zero["out"])["question"] == "zero"
        r_render = srv.answer({"store": "mem://s", "settings": cur, "text": "ren", "limit": 2, "page": True, "json": False})
        assert r_render == {"out": A.render({"question": "ren", "query": "ren", "hits": [], "timing": {"total": 0}})}
        assert seen == [
            ("STORE", "defaults", 8, True),
            ("STORE", "zero", 0, False),
            ("STORE", "ren", 2, True),
        ]

        # Drift occurring while waiting on self.lock must be caught by the post-lock re-check before A.ask runs.
        seen.clear()
        log.seek(0); log.truncate(0)
        real_lock = srv.lock

        class DriftingLock:
            def acquire(self, timeout=None):
                nxt = tmp_path / "swap_lock"
                os.symlink(onto_b, nxt)
                os.replace(nxt, alias)
                return real_lock.acquire(timeout=timeout)

            def release(self):
                return real_lock.release()

        monkeypatch.setattr(srv, "lock", DriftingLock())
        assert srv.answer({"store": "mem://s", "settings": cur, "text": "stale", "limit": 4, "page": False, "json": True}) == {
            "error": "settings differ"
        }
        assert seen == []
        assert "ask-serve: refused, settings differ: ONTOLAGNI_DIR" in log.getvalue()

        # Removing the ontology dir removes ONTOLAGNI_DIR from _current_settings() without mutating self.settings,
        # and also works cleanly when self.settings never had ONTOLAGNI_DIR.
        os.unlink(alias)
        assert "ONTOLAGNI_DIR" not in srv._current_settings()
        assert srv.settings["ONTOLAGNI_DIR"] == os.path.realpath(str(onto_a))
        srv.settings.pop("ONTOLAGNI_DIR", None)
        assert "ONTOLAGNI_DIR" not in srv._current_settings()
    finally:
        srv.server_close()


def test_ask_host_and_socket_never_refuse(sockdir, monkeypatch):
    path = os.path.join(sockdir, "ask.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", os.path.join(sockdir, "elsewhere.sock"))
    monkeypatch.setenv("TRACEDB_ASK_HOST", "host-a")
    env = S.settings()  # what the server saw
    monkeypatch.setenv("TRACEDB_ASK_SOCK", path)
    monkeypatch.setenv("TRACEDB_ASK_HOST", "host-b")
    monkeypatch.setattr(A, "ask", lambda st, q, limit=8, page=True: {"question": q, "query": q, "hits": [],
                                                                       "timing": {"total": 0}})
    with open(os.devnull, "w") as log:
        srv = S.AskServer(path, "mem://s", "STORE", log=log, env=env)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            assert S.ask_via_server("mem://s", "q", 8, True, True) is not None
        finally:
            srv.shutdown(); srv.server_close()


def test_code_sig_sees_an_mtime_only_edit():
    f = os.path.join(os.path.dirname(S.__file__), "ask.py")
    st = os.stat(f)
    before = S.code_sig()
    try:
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
        assert os.stat(f).st_size == st.st_size and S.code_sig() != before
    finally:
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert S.code_sig() == before


def _raw_server(path, reply):
    """A socket that answers one request with `reply` bytes."""
    s = socket.socket(socket.AF_UNIX)
    s.bind(path); s.listen(1)

    def run():
        c, _ = s.accept()
        with c:
            c.recv(1 << 16)
            c.sendall(reply)
        s.close()
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


@pytest.mark.parametrize("reply", [b"garbage\n", b'{"out": 5}', b'["x"]'])
def test_a_bad_reply_falls_back(sockdir, monkeypatch, reply):
    path = os.path.join(sockdir, "raw.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", path)
    t = _raw_server(path, reply)
    assert S.ask_via_server("mem://s", "q", 8, True, False) is None
    t.join(5)


def test_cli_prints_an_empty_answer_without_opening_the_store(sockdir, monkeypatch, capsys):
    from tracedb import cli
    import tracedb.store as store_mod
    path = os.path.join(sockdir, "raw.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", path)
    monkeypatch.setattr(store_mod, "open_store", lambda *a, **k: pytest.fail("opened the store"))
    t = _raw_server(path, b'{"out": ""}')
    assert cli.main(["--store", "mem://s", "ask", "q"]) == 0
    assert capsys.readouterr().out == "\n"
    t.join(5)


def test_one_ask_at_a_time(server, monkeypatch):
    live, overlap = [0], []

    def slow(st, q, limit=8, page=True):
        live[0] += 1
        overlap.append(live[0] > 1)
        time.sleep(0.3)
        live[0] -= 1
        return {"question": q, "query": q, "hits": [], "timing": {"total": 0}}
    monkeypatch.setattr(A, "ask", slow)
    outs = []
    ts = [threading.Thread(target=lambda: outs.append(S.ask_via_server("mem://s", "q", 8, True, True)))
          for _ in range(2)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert len(outs) == 2 and None not in outs and overlap == [False, False]


def test_cli_passes_limit_and_page_to_the_server(server):
    from tracedb import cli
    assert cli.main(["--store", "mem://s", "ask", "--limit", "3", "--no-page", "zeta"]) == 0
    assert server.calls == [("STORE", "zeta", 3, False)]


def test_cli_index_store_never_uses_the_server(server, monkeypatch, capsys):
    from tracedb import cli
    import tracedb.store as store_mod
    monkeypatch.setattr(store_mod, "open_store", lambda url: "OPEN:" + url)
    seen = []
    monkeypatch.setattr(A, "ask", lambda st, q, limit=8, page=True, ist=None: seen.append((st, ist)) or
                        {"question": q, "query": q, "hits": [], "timing": {"total": 0}})  # the server could answer
    assert cli.main(["--store", "mem://s", "ask", "--index-store", "mem://i", "--json", "eta"]) == 0
    assert seen == [("OPEN:mem://s", "OPEN:mem://i")] and server.calls == []
    capsys.readouterr()


def test_cli_keeps_budget_exceeded_importable():
    from tracedb.cli import BudgetExceeded
    import tracedb.store as store_mod
    assert BudgetExceeded is store_mod.BudgetExceeded


def test_serve_switched_off_returns_1(monkeypatch, capsys):
    import tracedb.store as store_mod
    monkeypatch.setenv("TRACEDB_ASK_SOCK", "0")
    monkeypatch.setattr(store_mod, "open_store", lambda *a, **k: pytest.fail("opened the store"))
    assert S.serve("mem://s") == 1
    assert "TRACEDB_ASK_SOCK=0" in capsys.readouterr().err


def test_cli_ask_serve_listens_warm_and_serves_a_fresh_client(sockdir, monkeypatch):
    """`ask-serve --sock P` listens on P, loads the ontology first, and a client without the server's own defaults
    (TRACEDB_SYNC_TTL) is served."""
    from tracedb import cli
    import tracedb.store as store_mod
    path = os.path.join(sockdir, "cli.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", os.path.join(sockdir, "env.sock"))
    monkeypatch.setenv("TRACEDB_SYNC_TTL", "x"); monkeypatch.delenv("TRACEDB_SYNC_TTL")  # restored after the test
    monkeypatch.setenv("TRACEDB_ASK_SERVE_ONTO_S", "3600")
    monkeypatch.setattr(store_mod, "open_store", lambda url: "ST")
    loads, servers = [], []
    monkeypatch.setattr(A, "_load_onto", lambda: loads.append(1))
    monkeypatch.setattr(A, "ask", lambda st, q, limit=8, page=True: {"question": q, "query": q, "hits": [],
                                                                       "timing": {"total": 0}})

    class Rec(S.AskServer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            servers.append(self)
    monkeypatch.setattr(S, "AskServer", Rec)
    rc = []
    t = threading.Thread(target=lambda: rc.append(cli.main(["--store", "mem://s", "ask-serve", "--sock", path])),
                         daemon=True)
    t.start()
    for _ in range(200):
        if servers and os.path.exists(path):
            break
        time.sleep(0.05)
    try:
        assert servers and os.path.exists(path) and loads == [1]
        os.environ.pop("TRACEDB_SYNC_TTL", None)  # serve() set it in this process; a client process has not
        monkeypatch.setenv("TRACEDB_ASK_SOCK", path)
        assert S.ask_via_server("mem://s", "theta", 8, True, True) is not None
    finally:
        if servers:
            servers[0].shutdown()
        t.join(10)
    assert rc == [0]


def test_ontology_without_meta_loads_uncached(tmp_path, monkeypatch):
    d = tmp_path / "onto"
    d.mkdir()
    (d / "ontology.jsonl").write_text('{"id": "a"}\n')
    monkeypatch.setenv("ONTOLAGNI_DIR", str(d))
    loads = []
    fake = types.ModuleType("ontolagni.query")
    fake.Onto = lambda path: loads.append(path) or object()
    monkeypatch.setitem(sys.modules, "ontolagni", types.ModuleType("ontolagni"))
    monkeypatch.setitem(sys.modules, "ontolagni.query", fake)
    monkeypatch.setattr(A, "_ONTO", {})
    assert A._load_onto() is not None and len(loads) == 1
    assert A._ONTO == {}  # nothing to tell a later version by: not kept


def test_relative_ontology_dirs_are_told_apart(tmp_path, monkeypatch):
    for side in ("a", "b"):
        d = tmp_path / side / "onto"
        d.mkdir(parents=True)
        for f in ("ontology.jsonl", "meta.json"):
            (d / f).write_text("{}\n")
            os.utime(d / f, ns=(5, 5))
    monkeypatch.setenv("ONTOLAGNI_DIR", "onto")
    loads = []
    fake = types.ModuleType("ontolagni.query")
    fake.Onto = lambda path: loads.append(os.path.abspath(path)) or object()
    monkeypatch.setitem(sys.modules, "ontolagni", types.ModuleType("ontolagni"))
    monkeypatch.setitem(sys.modules, "ontolagni.query", fake)
    monkeypatch.setattr(A, "_ONTO", {})
    monkeypatch.chdir(tmp_path / "a")
    A._load_onto()
    monkeypatch.chdir(tmp_path / "b")
    A._load_onto()
    assert loads == [str(tmp_path / "a" / "onto"), str(tmp_path / "b" / "onto")]


def test_complete_page_matches_whole_terms_and_preserves_other_ranks():
    from unittest.mock import Mock
    names = ["ops/guide", "memory/history", "ops/alpha", "ops/four"]
    hits = [{"id": n, "readme": n + "/README.md"} for n in names]
    keys = [(h["readme"], 0, A.PAGE_READ) for h in hits]
    store = Mock()
    store.read_many.return_value = dict(zip(keys, [b"xALPHA beta.2", b"Alpha beta.2!", b"alpha BETA.2", b"alpha beta.2"]))
    run = lambda q: A.prefer_complete_page(store, hits, query=q)
    assert run("alpha beta.2 xx") == {"id": names[2], "path": keys[2][0], "text": "alpha BETA.2"}
    assert [h["id"] for h in hits] == [names[2], names[0], names[1], names[3]]
    store.read_many.assert_called_once_with(keys[:3], max_bytes=-1)
    assert run("alpha beta.2")["id"] == names[2]
    assert run("Alpha BETA.2")["id"] == names[2]
    assert run("alpha beta")["id"] == names[2]
    assert run("alpha beta.20") is None
    assert run("alp beta.2") is None
    assert run("alpha betaX2") is None
    assert run("alpha missing") is None
    assert run("alpha alpha") is None


def test_complete_page_requires_a_curated_winner_and_two_readmes():
    from unittest.mock import Mock
    store = Mock()
    a = {"id": "ops/a", "readme": "a"}
    b = {"id": "memory/b", "readme": "b"}
    other = {"id": "results/c", "readme": "c"}
    for hits in ([], [a], [a, other], [other, a, b], [a, {"id": "memory/b"}]):
        assert A.prefer_complete_page(store, hits, "abc xyz") is None
    store.read_many.assert_not_called()
    store.read_many.return_value = {("a", 0, 6000): b"abc xyz", ("b", 0, 6000): b"abc xyz"}
    assert A.prefer_complete_page(store, [a, b], "abc xyz")["id"] == "ops/a"
    store.read_many.return_value[("a", 0, 6000)] = b"abc xyz1"
    assert A.prefer_complete_page(store, [a, b], "abc xyz")["id"] == "memory/b"


def test_complete_page_integration(monkeypatch):
    from unittest.mock import Mock
    store = Mock()
    store.read_many.return_value = {("a", 0, 6000): b"hello", ("b", 0, 6000): b"first second"}
    store.read.return_value = b"original"
    for name in ("facts_numbers", "facts_claims", "also", "_load_onto"):
        monkeypatch.setattr(A, name, lambda *args: None)
    store.sync_if_stale.side_effect = OSError("no index")
    def rank(part, *args):
        return [{"id": "ops/a", "readme": "a"}, {"id": "memory/b", "readme": "b"}], part
    monkeypatch.setattr(A, "_rank", rank)
    result = A.ask(store, "first second")
    assert result["hits"][0]["id"] == result["page"]["id"] == "memory/b"
    assert result["page"]["text"] == "first second"
    assert "page" not in A.ask(store, "first second", page=False)
    assert A.ask(store, "what is first? what is second?")["page"]["text"] == "original"
    assert store.read_many.call_count == 1
    store.read_many.side_effect = OSError()
    assert A.ask(store, "first second")["page"]["text"] == "original"
    assert store.read_many.call_count == 2
    store.read.assert_called_with("a", 0, 7024, max_bytes=-1)

    # Same clipped caveat via the single read and via promotion.
    item = b"first second ".ljust(5980, b"x") + b"\n- abc\n  quality failed warning"
    raw = item + b"\n- next"
    store.read.return_value = raw
    assert A.ask(store, "first second")["page"]["text"] == item.decode()
    store.read_many.side_effect = None
    store.read_many.return_value = {("a", 0, 5): b"hello", ("b", 0, len(raw)): raw}
    page = A.ask(store, "first second")["page"]
    assert page["id"] == "memory/b"
    assert page["text"] == item.decode()


def test_complete_page_keeps_complete_leader_even_if_runner_up_has_better_slug():
    from unittest.mock import Mock
    store = Mock()
    store.read_many.return_value = {("a", 0, 6000): b"abc xyz", ("b", 0, 6000): b"xyz abc"}
    hits = [{"id": "ops/guide", "readme": "a"}, {"id": "ops/abc-xyz", "readme": "b"}]
    assert A.prefer_complete_page(store, hits, "abc xyz")["id"] == "ops/guide"
    assert hits[0]["id"] == "ops/guide"


def test_complete_page_short_files(tmp_path, monkeypatch):
    from importlib import import_module
    module = import_module(A.__package__ + ".store")
    store = module.open_store(str(tmp_path / "store"), cache_dir=str(tmp_path / "cache"))
    try:
        store.put([("a", b"first", {}), ("b", b"first second\xff", {})])
        store.sync()
        for name in ("facts_numbers", "facts_claims", "also", "_load_onto"):
            monkeypatch.setattr(A, name, lambda *args: None)
        def rank(part, *args):
            return [{"id": "ops/a", "readme": "a"}, {"id": "memory/b", "readme": "b"}], part
        monkeypatch.setattr(A, "_rank", rank)
        def reread(*args, **kwargs):
            pytest.fail("re-read an excerpt already returned by the batch")
        monkeypatch.setattr(store, "read", reread)
        monkeypatch.setattr(store, "sync_if_stale", lambda ttl: (_ for _ in ()).throw(OSError()))
        result = A.ask(store, "first second")
        assert result["hits"][0]["id"] == "memory/b"
        assert result["page"] == {"id": "memory/b", "path": "b", "text": "first second\ufffd"}
        miss = A.ask(store, "first third")
        assert miss["hits"][0]["id"] == "ops/a"
        assert miss["page"] == {"id": "ops/a", "path": "a", "text": "first"}
    finally:
        store.close()


def test_busy_queue_refuses_before_starting_work(server, monkeypatch):
    from io import StringIO
    from unittest.mock import Mock
    lock = Mock()
    lock.acquire.return_value = False
    log = StringIO()
    monkeypatch.setattr(log, "flush", Mock(wraps=log.flush))
    monkeypatch.setattr(server, "lock", lock)
    monkeypatch.setattr(server, "log", log)
    request = dict(store="mem://s", settings=server.settings, text="busy")
    assert server.answer(request) == {"error": "busy"}
    lock.acquire.assert_called_once_with(timeout=2.0)
    lock.release.assert_not_called()
    assert log.getvalue() == "ask-serve: queue timeout\n"
    log.flush.assert_called_once_with()
    assert S.ask_via_server("mem://s", "waiting", 8, True, True) is None
    assert not server.calls
    lock.acquire.return_value = True
    with pytest.raises(RuntimeError):
        server.answer(dict(request, text="boom"))
    lock.release.assert_called_once_with()
    assert "out" in server.answer(request)
    assert lock.release.call_count == 2
    assert [call[1] for call in server.calls] == ["boom", "busy"]


def test_page_excerpt():
    prefix = b"x" * (A.PAGE_BUDGET - 6) + b"\n- abc"
    item = prefix + b"def\n  quality failed"
    assert A.page_excerpt(item + b"\n- next") == item.decode()
    assert A.page_excerpt(item) == item.decode()
    assert A.page_excerpt(prefix + b"x" * 1024) == prefix.decode()
    assert A.page_excerpt(prefix.replace(b"-", b"x") + b"xyz").endswith("abc")


def test_page_excerpt_preserves_rank():
    from unittest.mock import Mock
    hits = [{"id": "ops/" + n, "readme": n} for n in ("a", "b")]
    prefix = b"x" * (A.PAGE_BUDGET - 6) + b"\n- abc"
    store = Mock()
    store.read_many.return_value = {("a", 0, A.PAGE_READ): prefix + b" xyz", ("b", 0, 7): b"abc xyz"}
    assert A.prefer_complete_page(store, hits, "abc xyz")["id"] == "ops/b"
    store.read_many.return_value = {("a", 0, A.PAGE_READ): prefix + b" xyz\n  note\n- more", ("b", 0, 1): b"x"}
    assert A.prefer_complete_page(store, hits, "abc missing", fallback=True)["text"] == "x"
    hits.reverse()
    page = A.prefer_complete_page(store, hits, "abc missing", fallback=True)
    assert page["text"] == prefix.decode() + " xyz\n  note"


def test_page_excerpt_boundaries():
    assert A.PAGE_READ == 7024
    prefix = b"x" * 5996 + b"\n- x"
    assert A.page_excerpt(prefix + b"y").endswith("xy")
    assert A.page_excerpt(prefix + b"z"*1023 + b"\n") == prefix.decode()
    assert A.page_excerpt(prefix + b"z"*1022 + b"\nq") == prefix.decode() + "z"*1022
    assert A.page_excerpt(prefix + b"z"*1023) == prefix.decode() + "z"*1023
    assert A.page_excerpt(prefix + b"z"*1024) == prefix.decode()
    for size in (5999, 6000, 6001):
        text = "é" + "x" * (size-2)
        rendered = A.render(dict(question="why", query="why", page=dict(id="a", path="a", text=text), hits=[], timing={}))
        notice = f"... ({size} bytes displayed. Use the get command above for the full page.)"
        assert (notice in rendered) == (size >= 6000)
        assert ("bytes displayed" in rendered) == (size >= 6000)


def test_page_excerpt_bullet_spans():
    for n, body in [
        (5980, b"\n- abc\n  quality failed warning"),
        (5998, b"\n- important caveat\n  quality warning"),
        (5988, b"\n- a\n    - subcut rest\n      detail"),
        (5994, b"\n- abc\n  caveat"),
        (5993, b"\n- abc\n  caveat"),
    ]:
        item = b"x" * n + body
        assert A.page_excerpt(item + b"\n- next") == item.decode()
        assert A.page_excerpt(item) == item.decode()
    prose = b"x" * 5980 + b"\n- a\n\nparagraph long enough\n  caveat"
    assert A.page_excerpt(prose) == prose[:6000].decode()


def test_page_excerpt_cut_outside_item():
    before = b"x" * 5999 + b"\n"
    assert A.page_excerpt(before + b"- not started") == before.decode()
    exact = b"x" * 5996 + b"\n- x"
    assert A.page_excerpt(exact + b"\n") == exact.decode()
    assert A.page_excerpt(exact + b"\r\n- next") == exact.decode()


def test_page_excerpt_markers_and_read_limit():
    for start in (b"+ ", b"* ", b"   - "):
        item = start + b"x" * 5980 + b"\n\tquality failed warning"
        assert A.page_excerpt(item + b"\nnext") == item.decode()
        assert A.page_excerpt(item) == item.decode()
    # No evidence of an end within the read. Keep the original byte budget
    # rather than append a second incomplete fragment or issue another read.
    for body in (b"\n-", b"\n- a\n    - s", b"\n- abc\n  quality fai"):
        cut = b"x" * (6000 - len(body)) + body
        assert A.page_excerpt(cut + b"z" * 1024) == cut.decode()


def test_page_excerpt_loose_items():
    for newline in (b"\n", b"\r", b"\r\n"):
        for marker in (b"- ", b"-\t", b"*\t", b"+\t"):
            for gap in (b"", newline, newline + b" \t" + newline):
                item = b"x" * 5980 + newline + marker + b"a" + newline + gap + b"  quality failed after blank"
                assert A.page_excerpt(item + newline + b"- next") == item.decode()
                assert A.page_excerpt(item) == item.decode()
    for marker in (b"    - ", b"*", b"-", b"+"):
        prose = b"x" * 5980 + b"\n" + marker + b"abc\n  quality failed warning"
        assert A.page_excerpt(prose) == prose[:6000].decode()
    # A truncated separator cannot prove that the continuation ended.
    head = b"- " + b"x" * 6000
    for tail in (b"\r\n", b"\n\n", b"\n  \n\t"):
        clipped = head.ljust(A.PAGE_READ - len(tail), b"x") + tail
        assert A.page_excerpt(clipped) == head[:6000].decode()


def test_page_excerpt_initial_indent_is_not_a_list():
    for start in (b"    - code", b"\t* code", b"   prose"):
        raw = start.ljust(5995, b"x") + b"\n  unrelated continuation\nnext"
        assert A.page_excerpt(raw) == raw[:6000].decode()


def test_page_excerpt_siblings_and_lazy_lines():
    for marker in (b"   - ", b"  10. ", b"  2) ", b"\xef\xbb\xbf- "):
        item = b"x"*5980 + b"\n" + marker + b"first item\n     caveat words here"
        raw = item + 80*(b"\n" + marker + b"sibling N text")
        assert A.page_excerpt(raw[:7024]) == item.decode()
    item = b"x"*5980 + b"\n- first item\nlazy caveat words here"
    assert A.page_excerpt(item + b"\n- sibling") == item.decode()
    assert A.page_excerpt(item + b"\n\t\n") == (item + b"\n\t\n").decode()
    for gap in (b"\t", b" ", b"\v", b"\f"):
        raw = b"x"*5980 + b"\n- first\n" + gap + b"\nvery long unrelated text"
        expected = raw[:6000] if gap in (b" ", b"\t") else raw
        assert A.page_excerpt(raw) == expected.decode()


def test_page_excerpt_nested_and_block_boundaries():
    for parent, pad in [(b"- ", 2), (b"1. ", 3), (b"\xef\xbb\xbf- ", 2)]:
        item = (b"x"*5980 + b"\n" + parent + b"important caveat words here")
        child = b"\n" + b" "*pad + b"- nested warning"
        for indent in range(pad):
            sibling = b"\n" + b" "*indent + b"- next"
            assert A.page_excerpt(item + child + sibling) == (item + child).decode()
    for block in (b"# heading", b"> quote", b"```python"):
        raw = b"x"*5980 + b"\n- item\n" + block + b"\n  unrelated prose"
        assert A.page_excerpt(raw) == raw[:6000].decode()
    raw = b"x"*5980 + b"\n\n- item\nlazy explanation continues"
    assert A.page_excerpt(raw) == raw.decode()
    exact = b"x"*5995 + b"\n- x\n"
    assert A.page_excerpt(exact + b"outside the budget") == exact.decode()


def test_page_excerpt_ordered_marker_digit_bound():
    for digits in (b"1", b"100", b"123456789"):
        item = b"x"*5980 + b"\n" + digits + b". first item\n" + b" "*(len(digits)+2) + b"caveat words"
        assert A.page_excerpt(item + b"\n" + digits + b". sibling") == item.decode()
    raw = b"x"*5980 + b"\n1234567890. not a list item\n            continuation words"
    assert A.page_excerpt(raw) == raw[:6000].decode()


def test_page_excerpt_tab_indented_continuation():
    # A tab reaches the content column of "- " and "1. " items, so the line continues the item.
    for marker in (b"- ", b"1. "):
        item = b"x"*5990 + b"\n" + marker + b"first item words\n\tcaveat after the budget"
        assert A.page_excerpt(item + b"\n- sibling") == item.decode()
        loose = b"x"*5980 + b"\n" + marker + b"first\n\n\tsecond paragraph crossing the budget"
        assert A.page_excerpt(loose + b"\n- sibling") == loose.decode()
