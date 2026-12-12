import json, os, shutil, socket, sys, tempfile, threading, types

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
    srv = S.AskServer(path, "mem://s", "STORE", log=open(os.devnull, "w"))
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
