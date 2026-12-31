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


def test_cli_ask_serve_listens_warm_and_serves_a_fresh_client(sockdir, monkeypatch, capsys):
    """`ask-serve --sock P` listens on P, loads the ontology first, and a client without the server's own defaults
    (TRACEDB_SYNC_TTL) is served."""
    from tracedb import cli
    import tracedb.store as store_mod
    path = os.path.join(sockdir, "cli.sock")
    monkeypatch.setenv("TRACEDB_ASK_SOCK", os.path.join(sockdir, "env.sock"))
    monkeypatch.setenv("TRACEDB_SYNC_TTL", "x"); monkeypatch.delenv("TRACEDB_SYNC_TTL")  # restored after the test
    monkeypatch.setenv("TRACEDB_ASK_SERVE_ONTO_S", "3600")
    opened = []
    monkeypatch.setattr(store_mod, "open_store", lambda url: opened.append(url) or f"ST{len(opened)}")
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
        assert opened == ["mem://s"] * 4 and len(servers[0].stores) == 4
        os.environ.pop("TRACEDB_SYNC_TTL", None)  # serve() set it in this process; a client process has not
        monkeypatch.setenv("TRACEDB_ASK_SOCK", path)
        assert S.ask_via_server("mem://s", "theta", 8, True, True) is not None
    finally:
        if servers:
            servers[0].shutdown()
        t.join(10)
    assert rc == [0]
    assert f"ask-serve: listening on {path} (workers=4)\n" in capsys.readouterr().err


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


def test_multi_slot_runs_concurrent_asks_on_distinct_stores(sockdir, monkeypatch):
    path = os.path.join(sockdir, "pool.sock")
    monkeypatch.setattr(S, "sock_path", lambda: path)
    mu = threading.Lock()
    live = [0]
    max_live = [0]
    in_use = set()
    store_overlap = []
    seen_stores = set()

    def slow(st, q, limit=8, page=True):
        with mu:
            live[0] += 1
            max_live[0] = max(max_live[0], live[0])
            if st in in_use:
                store_overlap.append(st)
            in_use.add(st)
            seen_stores.add(st)
        time.sleep(0.25)
        with mu:
            in_use.remove(st)
            live[0] -= 1
        return {"question": q, "query": q, "hits": [], "timing": {"total": 0.25}}

    monkeypatch.setattr(A, "ask", slow)
    with open(os.devnull, "w") as log:
        srv = S.AskServer(path, "mem://s", "S0", log=log, stores=["S0", "S1"])
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        outs = []
        try:
            t0 = time.monotonic()
            ts = [threading.Thread(target=lambda i=i: outs.append(S.ask_via_server("mem://s", f"q{i}", 8, True, True)))
                  for i in range(2)]
            for x in ts:
                x.start()
            for x in ts:
                x.join(10)
            elapsed = time.monotonic() - t0
        finally:
            srv.shutdown()
            srv.server_close()
    assert len(outs) == 2 and None not in outs
    assert max_live[0] == 2 and store_overlap == [] and seen_stores == {"S0", "S1"}
    assert elapsed < 0.45


def test_multi_slot_returns_slot_on_error_and_times_out_when_full(sockdir, monkeypatch):
    from io import StringIO
    path = os.path.join(sockdir, "pool_busy.sock")
    monkeypatch.setattr(S, "sock_path", lambda: path)
    gate = threading.Event()
    entered = threading.Barrier(2)

    def fake_ask(st, q, limit=8, page=True):
        if q == "boom":
            raise RuntimeError("bad")
        if q.startswith("hold"):
            entered.wait(timeout=5)
            gate.wait(timeout=5)
        return {"question": q, "query": q, "hits": [], "timing": {"total": 0}}

    monkeypatch.setattr(A, "ask", fake_ask)
    log = StringIO()
    srv = S.AskServer(path, "mem://s", "S0", log=log, stores=["S0", "S1"])
    srv.queue_timeout = 0.2
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        # Repeated exceptions must always return slots to the pool.
        for _ in range(4):
            assert S.ask_via_server("mem://s", "boom", 8, True, True) is None
        holders = []
        ts = [threading.Thread(target=lambda i=i: holders.append(S.ask_via_server("mem://s", f"hold{i}", 8, True, True)))
              for i in range(2)]
        for x in ts:
            x.start()
        # Wait until both slots are occupied, then verify a 3rd ask gets queue timeout.
        deadline = time.monotonic() + 5
        while srv._slots.qsize() > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert srv._slots.qsize() == 0
        assert S.ask_via_server("mem://s", "overflow", 8, True, True) is None
        assert "ask-serve: queue timeout\n" in log.getvalue()
        gate.set()
        for x in ts:
            x.join(10)
        assert len(holders) == 2 and None not in holders
        assert S.ask_via_server("mem://s", "after", 8, True, True) is not None
    finally:
        gate.set()
        srv.shutdown()
        srv.server_close()


def test_multi_slot_with_real_stores_in_shared_cache(tmp_path, sockdir, monkeypatch):
    from importlib import import_module
    store_mod = import_module(A.__package__ + ".store")
    store_dir = str(tmp_path / "store")
    cache_dir = str(tmp_path / "cache")
    seed = store_mod.open_store(store_dir, cache_dir=cache_dir)
    try:
        seed.put([("ops/alpha/README.md", b"alpha beta shared pool test\n", {})])
        seed.sync()
    finally:
        seed.close()
    for name in ("facts_numbers", "facts_claims", "also", "_load_onto"):
        monkeypatch.setattr(A, name, lambda *args: None)
    monkeypatch.setattr(A, "_rank", lambda part, *args: ([{"id": "ops/alpha", "readme": "ops/alpha/README.md"}], part))
    stores = [store_mod.open_store(store_dir, cache_dir=cache_dir) for _ in range(3)]
    path = os.path.join(sockdir, "real.sock")
    monkeypatch.setattr(S, "sock_path", lambda: path)
    with open(os.devnull, "w") as log:
        srv = S.AskServer(path, store_dir, stores[0], log=log, stores=stores)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        outs = []
        try:
            ts = [threading.Thread(target=lambda i=i: outs.append(S.ask_via_server(store_dir, f"alpha {i}", 8, True, True)))
                  for i in range(6)]
            for x in ts:
                x.start()
            for x in ts:
                x.join(15)
        finally:
            srv.shutdown()
            srv.server_close()
            for s in stores:
                s.close()
    assert len(outs) == 6 and None not in outs
    for raw in outs:
        r = json.loads(raw)
        assert r["page"]["id"] == "ops/alpha"
        assert "shared pool test" in r["page"]["text"]


def test_multi_slot_concurrent_cold_index_download(tmp_path, sockdir, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from importlib import import_module
    index_mod = import_module(A.__package__ + ".index")
    store_mod = import_module(A.__package__ + ".store")
    monkeypatch.setattr(index_mod, "open_store", store_mod.open_store)
    monkeypatch.setenv("TRACEDB_INDEX_LAZY", "0")
    for name in ("facts_numbers", "facts_claims", "also", "_load_onto"):
        monkeypatch.setattr(A, name, lambda *args: None)
    store_dir = str(tmp_path / "store")
    seed = store_mod.open_store(store_dir, cache_dir=str(tmp_path / "seed"))
    try:
        seed.put([("ops/alpha/README.md", b"alpha beta shared pool cold index\n", {})])
        seed.sync()
        index_mod.build_index(seed, seed, jobs=1, work=str(tmp_path / "work"))
    finally:
        seed.close()
    cache_dir = str(tmp_path / "cache")
    stores = [store_mod.open_store(store_dir, cache_dir=cache_dir) for _ in range(4)]
    for s in stores:
        s.sync()
    barrier = threading.Barrier(2)
    seen_tmps = []
    seen_mu = threading.Lock()
    orig_read = store_mod.Store.read_to_file

    def synced(self, key, out, *args, **kw):
        result = orig_read(self, key, out, *args, **kw)
        out_s = str(out)
        if "idx-" in out_s:
            with seen_mu:
                seen_tmps.append((threading.get_ident(), out_s))
            barrier.wait(timeout=5)
        return result

    monkeypatch.setattr(store_mod.Store, "read_to_file", synced)
    srv = S.AskServer(os.path.join(sockdir, "cold.sock"), store_dir, stores[0], stores=stores)
    req = {"store": store_dir, "settings": srv.settings, "text": "alpha", "json": True}
    try:
        with ThreadPoolExecutor(2) as pool:
            results = [json.loads(r["out"]) for r in pool.map(srv.answer, [req, req])]
        assert len(results) == 2
        assert all(r["hits"] and not r["timing"].get("search_error") for r in results)
        assert len(seen_tmps) == 2
        assert len({tid for tid, _ in seen_tmps}) == 2
        assert len({p for _, p in seen_tmps}) == 2
        pid = os.getpid()
        for tid, p in seen_tmps:
            assert p.endswith(f".{pid}.{tid}.tmp")
    finally:
        srv.server_close()
        for s in stores:
            s.close()


def test_cli_ask_serve_workers_flag_and_store_cleanup(sockdir, monkeypatch):
    from importlib import import_module
    from io import StringIO
    from unittest.mock import Mock
    cli = import_module(A.__package__ + ".cli")
    store_mod = import_module(A.__package__ + ".store")
    monkeypatch.setenv("TRACEDB_SYNC_TTL", "0")
    path = os.path.join(sockdir, "workers.sock")
    monkeypatch.setattr(S, "sock_path", lambda: path)
    monkeypatch.setattr(S, "_keep_onto", lambda *a, **k: None)
    err = StringIO()
    monkeypatch.setattr(err, "flush", Mock(wraps=err.flush))
    monkeypatch.setattr(sys, "stderr", err)
    opened, closed, servers = [], [], []

    class DummyStore:
        def __init__(self, idx):
            self.idx = idx

        def close(self):
            closed.append(self.idx)

    monkeypatch.setattr(store_mod, "open_store", lambda url: opened.append(DummyStore(len(opened))) or opened[-1])
    monkeypatch.setattr(A, "_load_onto", lambda: None)
    monkeypatch.setattr(A, "ask", lambda st, q, limit=8, page=True: {"question": q, "query": q, "hits": [],
                                                                       "timing": {"total": 0}})

    class Rec(S.AskServer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            servers.append(self)

    monkeypatch.setattr(S, "AskServer", Rec)
    rc = []
    t = threading.Thread(
        target=lambda: rc.append(cli.main(["--store", "mem://s", "ask-serve", "--sock", path, "--workers", "3"])),
        daemon=True,
    )
    t.start()
    for _ in range(200):
        if servers and os.path.exists(path):
            break
        time.sleep(0.05)
    try:
        assert servers and len(opened) == 3 and len(servers[0].stores) == 3
        assert S.ask_via_server("mem://s", "gamma", 8, True, True) is not None
    finally:
        if servers:
            servers[0].shutdown()
        t.join(10)
    assert rc == [0]
    assert sorted(closed) == [0, 1, 2]
    assert f"ask-serve: listening on {path} (workers=3)\n" in err.getvalue()
    assert err.flush.call_count >= 1


def test_ask_server_pool_init_defaults_and_single_store(sockdir):
    assert S.DEFAULT_WORKERS == 4
    assert S.AskServer.request_queue_size == 32
    assert S.AskServer.queue_timeout == 2.0
    path = os.path.join(sockdir, "init.sock")
    with pytest.raises(ValueError, match="at least one store"):
        S.AskServer(path, "mem://s", "S0", stores=[])
    one = S.AskServer(path, "mem://s", "IGNORED", stores=["ONLY"])
    try:
        assert one.st == "ONLY" and one.stores == ["ONLY"] and one._slots is None
    finally:
        one.server_close()
    gen = (x for x in ("A", "B"))
    two = S.AskServer(path, "mem://s", "IGNORED", stores=gen)
    try:
        assert two.st == "A" and two.stores == ["A", "B"]
        assert two._slots is not None and two._slots.qsize() == 2
    finally:
        two.server_close()


def test_multi_slot_answer_direct_timeout_defaults_and_types(sockdir, monkeypatch):
    import queue
    from io import StringIO
    from unittest.mock import Mock
    path = os.path.join(sockdir, "direct.sock")
    seen = []
    monkeypatch.setattr(
        A,
        "ask",
        lambda st, q, limit=8, page=True: seen.append((st, q, limit, page))
        or {"question": q, "query": q, "hits": [], "timing": {"total": 0}},
    )
    log = StringIO()
    monkeypatch.setattr(log, "flush", Mock(wraps=log.flush))
    srv = S.AskServer(path, "mem://s", "S0", log=log, stores=["S0", "S1"])
    try:
        req_defaults = {"store": "mem://s", "settings": srv.settings, "text": 42}
        reply = srv.answer(req_defaults)
        assert "out" in reply and seen == [("S0", "42", 8, True)]
        req_cast = {"store": "mem://s", "settings": srv.settings, "text": "x", "limit": "5", "page": 0}
        assert "out" in srv.answer(req_cast)
        assert seen[-1] == ("S1", "x", 5, False)
        assert isinstance(seen[-1][2], int) and seen[-1][3] is False
        req_zero = {"store": "mem://s", "settings": srv.settings, "text": "z", "limit": 0, "page": False}
        assert "out" in srv.answer(req_zero)
        assert seen[-1] == ("S0", "z", 0, False)
        slots = Mock()
        slots.get.side_effect = queue.Empty()
        monkeypatch.setattr(srv, "_slots", slots)
        log.seek(0); log.truncate(0)
        log.flush.reset_mock()
        assert srv.answer(req_defaults) == {"error": "busy"}
        slots.get.assert_called_once_with(timeout=2.0)
        slots.put.assert_not_called()
        assert log.getvalue() == "ask-serve: queue timeout\n"
        log.flush.assert_called_once_with()
    finally:
        srv.server_close()


def test_worker_count_and_close_stores_and_partial_open_cleanup(sockdir, monkeypatch):
    from importlib import import_module
    store_mod = import_module(A.__package__ + ".store")
    assert S._worker_count(None) == 4
    assert S._worker_count(0) == 1
    assert S._worker_count(-3) == 1
    assert S._worker_count(1) == 1
    assert S._worker_count(3) == 3
    assert S._worker_count("5") == 5

    closed = []

    class BadClose:
        def close(self):
            closed.append("bad")
            raise RuntimeError("close fail")

    class GoodClose:
        def close(self):
            closed.append("good")

    S._close_stores([object(), types.SimpleNamespace(close=123), BadClose(), GoodClose()])
    assert closed == ["bad", "good"]

    # Partial open_store failure closes already-opened stores and re-raises.
    opened_partial, closed_partial = [], []

    class TrackedStore:
        def __init__(self, idx):
            self.idx = idx

        def close(self):
            closed_partial.append(self.idx)

    def flaky_open(url):
        if len(opened_partial) == 2:
            raise RuntimeError("open boom")
        st = TrackedStore(len(opened_partial))
        opened_partial.append(st)
        return st

    monkeypatch.setattr(store_mod, "open_store", flaky_open)
    with pytest.raises(RuntimeError, match="open boom"):
        S.serve("mem://s", path=os.path.join(sockdir, "fail.sock"), warm=False, workers=3)
    assert closed_partial == [0, 1]


def test_four_slot_pool_returns_distinct_slots_across_rounds(sockdir):
    path = os.path.join(sockdir, "pool4.sock")
    srv = S.AskServer(path, "mem://s", stores=["S0", "S1", "S2", "S3"])
    try:
        srv.queue_timeout = 0.01
        assert srv._slots is not None and srv._slots.qsize() == 4
        for _ in range(2):
            checked = [srv._checkout() for _ in range(4)]
            assert all(slot is not None for slot in checked)
            assert [slot[0] for slot in checked] == ["S0", "S1", "S2", "S3"]
            assert srv._checkout() is None
            for _, release in checked:
                release()
    finally:
        srv.server_close()


def test_serve_closes_opened_stores_on_startup_failure(tmp_path, monkeypatch):
    import sqlite3
    from importlib import import_module
    store_mod = import_module(A.__package__ + ".store")
    store_dir = str(tmp_path / "store")
    cache_dir = str(tmp_path / "cache")
    opened = []
    orig_open = store_mod.open_store

    def tracking_open(url):
        st = orig_open(url, cache_dir=cache_dir)
        opened.append(st)
        return st

    monkeypatch.setattr(store_mod, "open_store", tracking_open)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    try:
        with pytest.raises(FileExistsError):
            S.serve(store_dir, path=str(blocker / "ask.sock"), warm=False, workers=4)
        assert len(opened) == 4
        for st in opened:
            with pytest.raises(sqlite3.ProgrammingError):
                st.db.execute("SELECT 1")
    finally:
        for st in opened:
            try:
                st.close()
            except Exception:
                pass

    # Warm-load failure before AskServer creation also closes all opened stores.
    warm_opened, warm_closed = [], []

    class TrackedStore:
        def __init__(self, idx):
            self.idx = idx

        def close(self):
            warm_closed.append(self.idx)

    monkeypatch.setattr(store_mod, "open_store", lambda url: warm_opened.append(TrackedStore(len(warm_opened))) or warm_opened[-1])
    monkeypatch.setattr(A, "_load_onto", lambda: (_ for _ in ()).throw(RuntimeError("onto boom")))
    with pytest.raises(RuntimeError, match="onto boom"):
        S.serve("mem://s", path=str(tmp_path / "warm.sock"), warm=True, workers=4)
    assert warm_closed == [0, 1, 2, 3]


def test_serve_warm_starts_keep_onto_after_bind_and_cold_skips_it(sockdir, monkeypatch):
    from importlib import import_module
    store_mod = import_module(A.__package__ + ".store")
    monkeypatch.setenv("TRACEDB_SYNC_TTL", "x")
    monkeypatch.delenv("TRACEDB_SYNC_TTL")
    monkeypatch.delenv("TRACEDB_ASK_SERVE_ONTO_S", raising=False)
    monkeypatch.setattr(store_mod, "open_store", lambda url: types.SimpleNamespace(close=lambda: None))

    events = []
    started = []

    class FakeThread:
        def __init__(self, *, target, args=(), daemon=None):
            self.target, self.args, self.daemon = target, args, daemon

        def start(self):
            events.append("keep_onto_start")
            started.append((self.target, self.args, self.daemon))

    class FakeServer:
        def __init__(self, path, store_url, env=None, stores=None):
            events.append("bind")

        def serve_forever(self, poll_interval=1.0):
            events.append("serve_forever")

        def server_close(self):
            events.append("server_close")

    monkeypatch.setattr(S.threading, "Thread", FakeThread)
    monkeypatch.setattr(S, "AskServer", FakeServer)
    monkeypatch.setattr(A, "_load_onto", lambda: events.append("load_onto"))

    assert S.serve("mem://s", path=os.path.join(sockdir, "warm.sock"), warm=True, workers=2) == 0
    assert os.environ.get("TRACEDB_SYNC_TTL") == "0"
    assert events == ["load_onto", "bind", "keep_onto_start", "serve_forever", "server_close"]
    assert started == [(S._keep_onto, (A, 15.0), True)]

    events.clear()
    started.clear()
    assert S.serve("mem://s", path=os.path.join(sockdir, "cold.sock"), warm=False, workers=2) == 0
    assert events == ["bind", "serve_forever", "server_close"]
    assert started == []

    # Startup bind failure with warm=True does not spawn _keep_onto.
    events.clear()
    started.clear()
    closed = []
    monkeypatch.setattr(store_mod, "open_store", lambda url: types.SimpleNamespace(close=lambda: closed.append(1)))

    class FailingServer:
        def __init__(self, *a, **k):
            events.append("bind_fail")
            raise FileExistsError("not a dir")

    monkeypatch.setattr(S, "AskServer", FailingServer)
    with pytest.raises(FileExistsError):
        S.serve("mem://s", path=os.path.join(sockdir, "fail.sock"), warm=True, workers=2)
    assert events == ["load_onto", "bind_fail"]
    assert started == []
    assert len(closed) == 2
