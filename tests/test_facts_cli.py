"""`tracedb facts`: SQL over a store's facts/ Parquet, cached by sha, changes picked up, deletions dropped."""
import io
import json

import pytest

from tracedb.cli import main

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")


def _parquet(rows):
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    return buf.getvalue()


@pytest.fixture
def store(tmp_path, monkeypatch):
    from tracedb import facts
    from tracedb.store import open_store
    monkeypatch.setattr(facts, "CACHE", tmp_path / "cache")
    monkeypatch.delenv("TRACEDB_ASK_HOST", raising=False)
    root = str(tmp_path / "store")
    st = open_store(root)
    st.put([("facts/m/p=a/part.parquet", _parquet([{"k": "a", "v": 1.0}]), {}),
            ("facts/m/p=b/part.parquet", _parquet([{"k": "b", "v": 2.0}]), {}),
            ("facts/_manifest.json", json.dumps({"schema": "x/v1", "generated": "2026-01-01T00:00:00Z"}).encode(), {}),
            ("other/x.parquet", _parquet([{"z": 1}]), {})])
    return root, st


@pytest.mark.parametrize("interrupt", ["part", "state"])
@pytest.mark.parametrize("rollback", [True, False])
def test_interrupted_sync_reconciles_parts_before_ttl(store, monkeypatch, interrupt, rollback):
    import os
    import sys
    facts = sys.modules[main.__module__.split(".")[0] + ".facts"]
    _, st = store
    facts.sync(st)
    root = facts._root("facts/")
    a, b, c = ("m/p=" + k + "/part.parquet" for k in "abc")
    original = {k: (root / k).read_bytes() for k in (a, b)}
    changed = {k: _parquet([{"k": "new", "v": 9.0}]) for k in (a, c)}
    st.put([("facts/" + k, v, {}) for k, v in changed.items()])
    st.delete(["facts/" + b])
    replace = os.replace

    def stop(src, dst):
        if interrupt == "state" and dst == root / ".shas.json":
            raise InterruptedError
        replace(src, dst)
        if interrupt == "part" and dst in (root / a, root / c):
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", stop)
        with pytest.raises(InterruptedError):
            facts.sync(st)
    if rollback:
        st.put([("facts/" + k, v, {}) for k, v in original.items()])
        st.delete(["facts/" + c])
    unrelated = root / "local.json"
    unrelated.write_bytes(b"{}")
    target = original if rollback else changed
    needed = sum(not (root / k).exists() or (root / k).read_bytes() != v for k, v in target.items())
    result = facts.sync(st, ttl=3600)
    assert result["fetched"] == needed
    assert unrelated.read_bytes() == b"{}"
    assert not (root / ".pending").exists()
    assert {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*.parquet")} == target
    assert facts.sync(st, ttl=3600)["skipped"] == "fresh"


def test_interrupted_sync_keeps_first_changes_across_second_failure(store, monkeypatch):
    import os
    import sys
    facts = sys.modules[main.__module__.split(".")[0] + ".facts"]
    _, st = store
    facts.sync(st)
    root = facts._root("facts/")
    first, second = "x/one.json", "x/two.json"
    replace = os.replace

    def stop(src, dst):
        if dst == root / ".shas.json":
            raise InterruptedError
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", stop)
        for key in (first, second):
            st.put([("facts/" + key, b" " * 20000 + b"{}", {})])
            with pytest.raises(InterruptedError):
                facts.sync(st, ttl=0)
    st.delete(["facts/" + first])
    result = facts.sync(st, ttl=3600)
    assert result["removed"] == 1
    assert result["fetched"] == 0
    assert not (root / first).exists()
    assert (root / second).read_bytes() == b" " * 20000 + b"{}"


def test_interrupted_sync_recover_parts_missing_before_present(store):
    import hashlib
    import sys
    facts = sys.modules[main.__module__.split(".")[0] + ".facts"]
    _, st = store
    facts.sync(st)
    root = facts._root("facts/")
    key = "m/p=a/part.parquet"
    have = {"missing": "old", key: "old"}
    facts._recover_parts(root, have, ["missing", key])
    assert have == {key: hashlib.sha256((root / key).read_bytes()).hexdigest()}


def test_interrupted_sync_removal_only_and_ttl_boundary(store, monkeypatch):
    import os
    import sys
    facts = sys.modules[main.__module__.split(".")[0] + ".facts"]
    _, st = store
    assert facts.sync(st, ttl=90)["fetched"] == 3
    root = facts._root("facts/")
    state = root / ".shas.json"
    monkeypatch.setattr(facts.time, "time", lambda: state.stat().st_mtime + 90)
    assert facts.sync(st, ttl=91)["skipped"] == "fresh"
    assert facts.sync(st, ttl=90)["files"] == 3
    key = "m/p=a/part.parquet"
    st.delete(["facts/" + key])
    replace = os.replace

    def stop(src, dst):
        if dst == state:
            raise InterruptedError
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", stop)
        with pytest.raises(InterruptedError):
            facts.sync(st)
    assert not (root / key).exists()
    assert facts.sync(st, ttl=3600)["files"] == 2
    assert key not in json.loads(state.read_text())


def test_query_schema_and_refresh(store, capfd):
    root, st = store
    assert main(["--store", root, "facts", "SELECT k, v FROM m ORDER BY k"]) == 0
    assert capfd.readouterr().out == "k\tv\na\t1.0\nb\t2.0\n"
    assert main(["--store", root, "facts", "--schema"]) == 0
    sch = json.loads(capfd.readouterr().out)
    assert list(sch["tables"]) == ["m"]                                # other/ is outside the prefix
    assert sch["tables"]["m"] == {"rows": 2, "columns": {"k": "VARCHAR", "v": "DOUBLE"}}
    assert sch["manifest"]["generated"] == "2026-01-01T00:00:00Z"
    st.put([("facts/m/p=a/part.parquet", _parquet([{"k": "a", "v": 9.0}]), {})])
    st.delete(["facts/m/p=b/part.parquet"])
    assert main(["--store", root, "--json", "facts", "--fresh", "SELECT k, v FROM m ORDER BY k"]) == 0
    assert json.loads(capfd.readouterr().out) == [{"k": "a", "v": 9.0}]


def test_sync_fetches_only_changed(store):
    from tracedb import facts
    _, st = store
    assert facts.sync(st)["fetched"] == 3
    assert facts.sync(st) | {"root": None} == {"root": None, "files": 3, "fetched": 0, "removed": 0}


def _measurements(store):
    root, st = store
    rows = [{"metric": "ttft_ms", "chip_id": "h100", "model_family": "qwen", "engine": "e", "n_gpu": 1, "isl": 1024,
             "osl": 128, "concurrency": 1, "value": v, "ts": "2026-01-01"} for v in (10.0, 20.0, 30.0)]
    rows += [{"metric": "out_tok_s", "chip_id": "a100-40gb", "model_family": "llama", "engine": "e", "n_gpu": 1,
              "isl": 1024, "osl": 128, "concurrency": 64, "value": 900.0, "ts": "2026-01-02"}]
    st.put([("facts/measurements/part.parquet", _parquet(rows), {})])
    return st


def test_ask_numbers_filters_from_the_data(store):
    from tracedb import ask
    st = _measurements(store)
    n = ask.facts_numbers(st, "what is the ttft of qwen on h100")
    assert n["filters"] == {"chip_id": ["h100"], "model_family": ["qwen"], "metric": ["ttft_ms"]}
    row = dict(zip(n["columns"], n["rows"][0]))
    assert (row["n"], row["median"], row["min"], row["max"]) == (3, 20.0, 10.0, 30.0)
    assert ask.facts_numbers(st, "throughput of a100")["filters"] == {"chip_id": ["a100-40gb"], "metric": ["out_tok_s"]}
    assert ask.facts_numbers(st, "how fast is the search index") is None     # names no chip or family
    assert ask.facts_numbers(st, "where is the qwen page") is None           # no number word
    assert "## numbers" in ask.render({"question": "q", "query": "q", "hits": [], "timing": {},
                                       "numbers": ask.facts_numbers(st, "qwen ttft")})


def test_ask_sync_skips_fresh_mirror_and_held_lock(store):
    import fcntl
    from tracedb import facts
    _, store = store
    first = facts.sync(store)
    assert first["fetched"] == first["files"] > 0
    store.put([("facts/m/p=a/part.parquet", _parquet([{"k": "a", "v": 9.0}]), {})])
    assert facts.sync(store, ttl=300)["skipped"] == "fresh"                 # no catalog listing inside the ttl
    root = facts._root("facts/")
    with open(root / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)                                       # another ask or `tracedb facts` holds it
        assert facts.sync(store, ttl=0, wait=False)["skipped"] == "locked"
    assert facts.sync(store, ttl=0)["fetched"] == 1                          # past the ttl: the change is picked up


def test_ask_returns_on_time_without_a_slow_numbers_leg(store, monkeypatch):
    import time
    from tracedb import ask
    monkeypatch.setenv("TRACEDB_ASK_FACTS_TIMEOUT", "0.5")
    _, st = store
    monkeypatch.setattr(ask, "facts_numbers", lambda st, q: None)
    t = time.time()
    ask.ask(st, "what is the ttft of qwen on h100")
    base = time.time() - t                                                   # ask without a numbers leg
    monkeypatch.setattr(ask, "facts_numbers", lambda st, q: time.sleep(20) or {"rows": []})
    t = time.time()
    r = ask.ask(st, "what is the ttft of qwen on h100")
    assert time.time() - t < base + 0.5 + 1.0                               # the limit + 1 s, never the 20 s leg
    assert r["numbers"] == {"error": "timeout"} and "hits" in r
    assert "unavailable: timeout" in ask.render(r)


def test_ask_numbers_reuses_a_fresh_mirror_and_never_waits_on_the_lock(store):
    import fcntl
    import importlib
    import os
    import threading
    pkg = main.__module__.rpartition(".")[0]
    ask, facts = (importlib.import_module(f"{pkg}.{m}") for m in ("ask", "facts"))
    st = _measurements(store)
    q = "what is the ttft of qwen on h100"
    med = lambda n: dict(zip(n["columns"], n["rows"][0]))["median"]
    assert med(ask.facts_numbers(st, q)) == 20.0
    rows = [{"metric": "ttft_ms", "chip_id": "h100", "model_family": "qwen", "engine": "e", "n_gpu": 1, "isl": 1024,
             "osl": 128, "concurrency": 1, "value": 99.0, "ts": "2026-01-03"}]
    st.put([("facts/measurements/part.parquet", _parquet(rows), {})])
    assert med(ask.facts_numbers(st, q)) == 20.0                             # inside the ttl: the mirror, no listing
    root = facts._root("facts/")
    os.utime(root / ".shas.json", (0, 0))                                    # the mirror is now past ask's ttl
    out = {}
    with open(root / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)                                       # another reader holds the mirror
        t = threading.Thread(target=lambda: out.setdefault("n", ask.facts_numbers(st, q)), daemon=True)
        t.start(); t.join(5)
        assert not t.is_alive()                                              # ask never waits on the lock
    assert med(out["n"]) == 20.0
    assert med(ask.facts_numbers(st, q)) == 99.0                             # lock free, past the ttl: picked up


def test_bad_sql_is_one_line_and_rc_2(store, capfd):
    root, _ = store
    assert main(["--store", root, "facts", "select nope from m"]) == 2
    err = capfd.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and "nope" in err and "tables: m;" in err


def test_ask_numbers_narrows_to_a_named_model(store):
    import importlib
    ask = importlib.import_module(main.__module__.rpartition(".")[0] + ".ask")
    root, st = store
    row = {"metric": "ttft_ms", "chip_id": "h100", "model_family": "qwen", "engine": "e", "n_gpu": 1, "isl": 1024,
           "osl": 128, "concurrency": 1, "ts": "2026-01-01"}
    st.put([("facts/measurements/part.parquet", _parquet(
        [row | {"model": "Qwen/Qwen3-8B", "value": v} for v in (10.0, 30.0)] +
        [row | {"model": "Qwen/Qwen3-32B", "value": 99.0}, row | {"model": None, "value": 5.0},
         row | {"model": "Qwen3-8B (eagle3 k=3)", "model_family": "qwen-moe", "value": 40.0}]), {})])
    n = ask.facts_numbers(st, "ttft of qwen3-8b on h100")
    assert n["filters"] == {"chip_id": ["h100"], "metric": ["ttft_ms"], "model_key": ["qwen3-8b", "qwen3-8b (eagle3 k=3)"]}
    assert [(r["model_key"], r["n"], r["median"]) for r in (dict(zip(n["columns"], x)) for x in n["rows"])] == \
        [("qwen3-8b", 2, 20.0), ("qwen3-8b (eagle3 k=3)", 1, 40.0)]
    assert ask.facts_numbers(st, "ttft of qwen3 on h100")["filters"] == {"chip_id": ["h100"], "metric": ["ttft_ms"]}
    assert "model_key" not in ask.facts_numbers(st, "ttft of qwen-moe")["filters"]     # a family word is no model
    n = ask.facts_numbers(st, "ttft of qwen3-32b")                                    # a model alone is enough
    assert [dict(zip(n["columns"], x))["model_key"] for x in n["rows"]] == ["qwen3-32b"]


def test_ask_model_key_edges(store):
    """Each model-key rule pinned: family words, the '-' / ' ' / '@' variant separators, no bare prefix, org paths."""
    import importlib
    ask = importlib.import_module(main.__module__.rpartition(".")[0] + ".ask")
    _, st = store
    row = {"metric": "ttft_ms", "chip_id": "h100", "engine": "e", "n_gpu": 1, "isl": 1024, "osl": 128,
           "concurrency": 1, "ts": "2026-01-01", "value": 1.0}
    models = [("openai/gpt-oss-120b", "GPT-OSS"), ("Qwen/Qwen3-8B", "qwen"), ("Qwen3-8B-Instruct", "qwen"),
              ("qwen3-8b@fp8", "qwen"), ("Qwen3-8Bx", "qwen"), ("/models/Qwen3-8B", "qwen")]
    st.put([("facts/measurements/part.parquet",
             _parquet([row | {"model": m, "model_family": f} for m, f in models]), {})])
    n = ask.facts_numbers(st, "ttft of gpt-oss on h100")
    assert n["filters"] == {"chip_id": ["h100"], "model_family": ["GPT-OSS"], "metric": ["ttft_ms"]}  # family case: no model_key
    n = ask.facts_numbers(st, "ttft of gpt-oss-120b on h100")
    assert n["filters"]["model_key"] == ["gpt-oss-120b"]
    n = ask.facts_numbers(st, "ttft of qwen3-8b on h100")
    assert n["filters"]["model_key"] == ["qwen3-8b", "qwen3-8b-instruct", "qwen3-8b@fp8"]   # never qwen3-8bx
    got = {dict(zip(n["columns"], x))["model_key"]: dict(zip(n["columns"], x))["n"] for x in n["rows"]}
    assert got == {"qwen3-8b": 2, "qwen3-8b-instruct": 1, "qwen3-8b@fp8": 1}               # org and /models/ dropped


def test_numeric_scan_isolated_and_bounded(tmp_path, monkeypatch):
    import importlib
    import duckdb
    facts = importlib.import_module(main.__module__.rpartition(".")[0] + ".facts")

    root = tmp_path / "measurements"
    root.mkdir()
    other = tmp_path / "unrelated"
    other.mkdir()
    (other / "bad.parquet").write_bytes(b"not parquet")
    row = dict(metric="ttft_ms", chip_id="chip-v2", model_family="family", engine="e",
               n_gpu=1, isl=128, osl=16, concurrency=1, value=25.0, ts="2026-01-01")
    part = root / "p.parquet"
    part.write_bytes(_parquet([row, dict.fromkeys(row)]))
    calls = []
    connect = duckdb.connect

    class Recorder:
        def __init__(self, **kwargs):
            self.db = connect(**kwargs)
            self.table = self.db.table
            assert self.db.execute("SELECT current_setting('threads')").fetchone() == (2,)

        def execute(self, sql):
            calls.append(sql)
            return self.db.execute(sql)

    monkeypatch.setattr(duckdb, "connect", Recorder)
    for model, question, named in [(False, "chip-v2 ttft", False), (True, "family ttft", False),
                                   (True, "toy-7b ttft", True)]:
        if model:
            part.write_bytes(_parquet([dict(row, model="org/toy-7b"), dict.fromkeys(row)]))
        calls.clear()
        result = facts.numbers(tmp_path, question)
        assert len(calls) == 3   # bind, vocabulary, grouped answer
        assert (facts.MODEL_KEY in calls[1]) == named
        assert ("model_key" in result["filters"]) == named
        assert dict(zip(result["columns"], result["rows"][0]))["median"] == 25
    pq.write_table(pa.Table.from_pylist([row]).slice(0, 0), part)
    assert facts.numbers(tmp_path, "ttft family") is None


def test_connect_preserves_keyword_root(tmp_path):
    import importlib
    facts = importlib.import_module(main.__module__.rpartition(".")[0] + ".facts")
    with facts.connect(root=tmp_path) as db:
        assert db.execute("SHOW TABLES").fetchall() == []
    with pytest.raises(TypeError):
        facts.connect(tmp_path, True)


@pytest.fixture
def reader_modules():
    import importlib
    pkg = main.__module__.rpartition(".")[0]
    return pkg, *(importlib.import_module(f"{pkg}.{m}") for m in ("cli", "store", "facts"))


def _publish(st, v, generated="2026-01-01T00:00:00Z"):
    st.put([("facts/m/p=a/part.parquet", _parquet([{"k": "a", "v": v}]), {}),
            ("facts/_manifest.json", json.dumps({"generated": generated}).encode(), {})])


SQL = "SELECT v FROM m WHERE k = 'a'"


@pytest.mark.parametrize("age,expected", [(0, "v\n1.0\n"), (3600, "v\n1.0\n")])
def test_facts_never_waits_for_a_catalog_writer(reader_modules, store, tmp_path, monkeypatch, capfd, age, expected):
    """Another process rebuilds the shared catalog for minutes: the mirror held answers at once, whatever its age."""
    import os
    import sqlite3
    import time
    from contextlib import closing
    pkg, _, stores, facts = reader_modules
    root, reader = store
    assert main(["--store", root, "facts", SQL]) == 0
    capfd.readouterr()
    with closing(stores.open_store(root, cache_dir=str(tmp_path / "other"))) as writer:
        _publish(writer, 9.0)                                                # the reader's catalog is now behind
    state = facts._root("facts/") / ".shas.json"
    os.utime(state, (time.time() - age,) * 2)
    monkeypatch.setenv(pkg.upper() + "_READ_LOCK_WAIT", "0")
    monkeypatch.setenv(pkg.upper() + "_LOCK_WAIT", "30")
    with closing(sqlite3.connect(str(reader.dir) + "/catalog.sqlite")) as db:
        db.execute("BEGIN IMMEDIATE")
        t = time.time()
        assert main(["--store", root, "facts", SQL]) == 0
        assert time.time() - t < 10
        out = capfd.readouterr()
        assert out.out == expected
        assert "min ago" in out.err                                          # the age of old data is always said
        db.rollback()
    assert main(["--store", root, "facts", "--fresh", SQL]) == 0
    assert capfd.readouterr().out == "v\n9.0\n"


def test_facts_reads_a_mirror_newer_than_the_catalog(reader_modules, store, tmp_path, monkeypatch, capfd):
    """The warm timer syncs the mirror through its own, newer catalog: that mirror is used, not rejected."""
    from contextlib import closing
    _, _, stores, facts = reader_modules
    root, reader = store
    with closing(stores.open_store(root, cache_dir=str(tmp_path / "other"))) as warmer:
        _publish(warmer, 9.0)
        facts.sync(warmer, warm=True)
    for name in ("sync", "sync_incremental"):
        monkeypatch.setattr(stores.Store, name, lambda *a, **k: pytest.fail("a recent mirror needs no catalog"))
    assert main(["--store", root, "facts", SQL]) == 0
    assert capfd.readouterr().out == "v\n9.0\n"


def test_facts_old_mirror_is_synced_when_the_catalog_is_free(reader_modules, store, capfd):
    import os
    facts = reader_modules[-1]
    root, st = store
    assert main(["--store", root, "facts", SQL]) == 0
    _publish(st, 9.0)
    assert main(["--store", root, "facts", SQL]) == 0                        # inside the ttl: the mirror as it is
    os.utime(facts._root("facts/") / ".shas.json", (0, 0))
    assert main(["--store", root, "facts", SQL]) == 0
    assert capfd.readouterr().out == "v\n1.0\nv\n1.0\nv\n9.0\n"


def test_facts_does_not_wait_for_the_mirror_lock(reader_modules, store, capfd):
    import fcntl
    import os
    import threading
    facts = reader_modules[-1]
    root, _ = store
    assert main(["--store", root, "facts", SQL]) == 0
    mirror = facts._root("facts/")
    os.utime(mirror / ".shas.json", (0, 0))
    rc = []
    with open(mirror / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)                                       # a warm sync in flight
        t = threading.Thread(target=lambda: rc.append(main(["--store", root, "facts", SQL])), daemon=True)
        t.start(); t.join(10)
        assert rc == [0]
    assert capfd.readouterr().out == "v\n1.0\nv\n1.0\n"


def test_read_published_drops_a_read_that_overlapped_a_replacement(reader_modules, store):
    facts = reader_modules[-1]
    _, st = store
    facts.sync(st)
    root = facts._root("facts/")
    seen = []

    def read():
        seen.append(len(seen))
        if len(seen) == 1:                                                   # replaced start to finish during the read
            _publish(st, 9.0)
            facts.sync(st)
            raise OSError("part vanished")
        if len(seen) == 2:                                                   # a replacement starts and is still going
            (root / ".pending").write_text("[]")
            return "mixed"
        return "whole"

    real = facts.time.sleep
    facts.time.sleep = lambda s: ((root / ".pending").unlink(missing_ok=True), real(0))
    try:
        assert facts.read_published(root, read) == "whole"
    finally:
        facts.time.sleep = real
    assert seen == [0, 1, 2]


def test_read_published_gives_up_without_a_complete_mirror(reader_modules, store):
    facts = reader_modules[-1]
    _, st = store
    facts.sync(st)
    root = facts._root("facts/")
    (root / ".pending").write_text("[]")
    with pytest.raises(TimeoutError):
        facts.read_published(root, lambda: "mixed", tries=2)


def test_catalog_files(reader_modules, store):
    facts = reader_modules[-1]
    _, st = store
    st.put([("facts/ignore.txt", b"unused", {})])
    from unittest.mock import patch
    with patch.object(st, "ls", wraps=st.ls) as listing:
        entries = facts._catalog_files(st, "facts/")
        listing.assert_called_once_with("facts/", limit=1_000_000)
    assert set(entries) == {"_manifest.json", "m/p=a/part.parquet", "m/p=b/part.parquet"}
    for row in st.ls("facts/"):
        if row["path"] != "facts/ignore.txt":
            assert entries[row["path"].removeprefix("facts/")] == row["sha"]


@pytest.mark.parametrize("options", [[], ["--head", "1"], ["--tail", "1"], ["--start", "1", "--end", "2"]])
def test_get_manifest_busy_catalog(reader_modules, store, tmp_path, monkeypatch, capfdbinary, options):
    """A publication check must not silently read the previous generation during a rebuild."""
    import sqlite3
    from contextlib import closing

    pkg, _, stores, _ = reader_modules
    root, reader = store
    path = "facts/_manifest.json"
    with closing(stores.open_store(root, cache_dir=str(tmp_path / "other"))) as writer:
        writer.put([(path, b"222", {}), ("other/x.parquet", b"new", {})])
    monkeypatch.setenv(pkg.upper() + "_READ_LOCK_WAIT", "0")
    monkeypatch.setenv(pkg.upper() + "_SYNC_TTL", "0")
    original = stores.Store.sync_if_stale
    with closing(sqlite3.connect(str(reader.dir) + "/catalog.sqlite")) as db:
        def release_after_attempt(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            assert result["behind"]
            db.rollback()
            return result

        monkeypatch.setattr(stores.Store, "sync_if_stale", release_after_attempt)
        db.execute("BEGIN IMMEDIATE")
        assert main(["--store", root, "get", "other/x.parquet"]) == 0
        assert capfdbinary.readouterr().out == reader.read("other/x.parquet")
        db.execute("BEGIN IMMEDIATE")
        assert main(["--store", root, "get", path, *options]) == 0
        assert capfdbinary.readouterr().out == (b"2" if options else b"222")


@pytest.mark.parametrize("outcome", [None, {"segments": 1, "new": 0}])
def test_get_manifest_busy_catalog_no_retry_on_cache_hit(reader_modules, store, monkeypatch, capfdbinary, outcome):
    _, _, stores, _ = reader_modules
    root, reader = store
    path = "facts/_manifest.json"
    expected = reader.read(path)
    monkeypatch.setattr(stores.Store, "sync_if_stale", lambda self: outcome)
    monkeypatch.setattr(stores.Store, "sync", lambda self: pytest.fail("redundant sync"))
    assert main(["--store", root, "get", path]) == 0
    assert capfdbinary.readouterr().out == expected


def test_get_manifest_busy_catalog_advance(reader_modules, store, tmp_path, monkeypatch, capfdbinary):
    """Another publisher advances HEAD while the reader waits for a local catalog writer."""
    import sqlite3
    from contextlib import closing

    pkg, _, stores, _ = reader_modules
    root, reader = store
    path = "facts/_manifest.json"
    monkeypatch.setenv(pkg.upper() + "_READ_LOCK_WAIT", "0")
    monkeypatch.setenv(pkg.upper() + "_SYNC_TTL", "0")
    original = stores.Store._segment_ids
    samples = []
    with closing(stores.open_store(root, cache_dir=str(tmp_path / "writer"))) as writer:
        writer.put([(path, b"2", {})])
        with closing(sqlite3.connect(str(reader.dir) + "/catalog.sqlite")) as db:
            def sample(st):
                ids = original(st)
                if st is not writer:
                    samples.append(ids)
                    if len(samples) == 2:
                        writer.put([(path, b"3", {})])
                        db.rollback()
                return ids

            monkeypatch.setattr(stores.Store, "_segment_ids", sample)
            db.execute("BEGIN IMMEDIATE")
            assert main(["--store", root, "get", path]) == 0
            assert capfdbinary.readouterr().out == b"3"
            assert len(samples) == 3


@pytest.mark.parametrize("mode", ["read", "compact", "delete", "budget", "slice"])
def test_get_manifest_busy_catalog_held(reader_modules, store, tmp_path, monkeypatch, capfdbinary, mode):
    """The shared writer stays locked until after get returns."""
    import sqlite3
    from contextlib import closing

    pkg, _, stores, _ = reader_modules
    root, reader = store
    path = "facts/_manifest.json"
    original = reader.read(path)
    monkeypatch.setenv(pkg.upper() + "_READ_LOCK_WAIT", "0")
    monkeypatch.setenv(pkg.upper() + "_LOCK_WAIT", "0")
    monkeypatch.setenv(pkg.upper() + "_SYNC_TTL", "0")
    with closing(stores.open_store(root, cache_dir=str(tmp_path / "writer"))) as writer:
        writer.put([(path, b"old", {})])
        writer.put([(path, b"latest", {})])
        if mode == "delete":
            writer.delete([path], compact=False)
        elif mode == "compact":
            writer.compact()
        writer.put([("unrelated", b"extra", {})])
    options = {"budget": ["--max-bytes", "1"], "slice": ["--start", "1", "--end", "3"]}
    with closing(sqlite3.connect(str(reader.dir) + "/catalog.sqlite")) as db:
        db.execute("BEGIN IMMEDIATE")
        rc = main(["--store", root, "get", path, *options.get(mode, [])])
        assert rc == {"delete": 4, "budget": 3}.get(mode, 0)
        output = capfdbinary.readouterr().out
        if mode != "budget":
            assert output == {"delete": b"", "slice": b"at"}.get(mode, b"latest")
        assert reader.read(path) == original


def test_get_manifest_busy_segment_boundaries(store, monkeypatch):
    import random
    import zlib

    _, reader = store
    path = "facts/_manifest.json"
    large = random.Random(3).randbytes(180000).hex()
    lines = ["", json.dumps({"p": "skip"}), json.dumps({"p": path, "d": True}),
             json.dumps({"p": path, "m": large}).replace("/", r"\/"),
             json.dumps({"p": "other", "m": path})]
    blob = zlib.compress("\n".join(lines).encode())
    assert len(blob) > 131072
    monkeypatch.setattr(reader, "_fetch_segments", lambda ids: {"base": blob})
    assert reader._latest_row(path, ["base"]) == {"p": path, "m": large}
    blob = blob[:-1]
    with pytest.raises(IOError, match="incomplete"):
        reader._latest_row(path, ["base"])


def test_get_manifest_busy_replace_head(store, monkeypatch):
    _, reader = store
    path = "facts/_manifest.json"
    heads = iter([["old"], ["new"]])
    monkeypatch.setattr(reader, "_segment_ids", lambda: next(heads))
    monkeypatch.setattr(reader, "_latest_row", lambda key, ids: {"p": key} if ids == ["old"] else None)
    with pytest.raises(KeyError):
        reader.published_row(path)


@pytest.mark.parametrize("action", ["missing", "deleted", "same", "appended", "unrelated"])
def test_get_manifest_busy_resample(store, monkeypatch, action):
    _, reader = store
    path = "facts/_manifest.json"
    heads = iter([["base"], ["base"] if action == "same" else ["base", "delta"]])
    calls = []
    def lookup(key, ids):
        calls.append(ids)
        assert key == path
        if action == "missing":
            return None
        if ids == ["base"]:
            return {"p": path, "n": 1}
        return {"deleted": {"p": path, "d": True}, "appended": {"p": path, "n": 2}}.get(action)
    monkeypatch.setattr(reader, "_segment_ids", lambda: next(heads))
    monkeypatch.setattr(reader, "_latest_row", lookup)
    if action in ("missing", "deleted"):
        with pytest.raises(KeyError):
            reader.published_row(path)
    elif action == "appended":
        assert reader.published_row(path) == {"p": path, "n": 2}
    else:
        assert reader.published_row(path) == {"p": path, "n": 1}
    assert calls == ([["base"]] if action == "same" else [["base"], ["delta"]])


def test_get_manifest_busy_private_catalog(reader_modules, store, tmp_path):
    from contextlib import closing
    from types import SimpleNamespace
    _, cli, stores, _ = reader_modules
    root, reader = store
    path = "facts/_manifest.json"
    args = SimpleNamespace(path=path, head=None, tail=None, start=0, end=None, max_bytes=None)
    original = cli._get_bytes(reader, args)
    with closing(stores.open_store(root, cache_dir=str(tmp_path / "writer"))) as writer:
        writer.put([(path, b"changed", {})])
    assert cli._busy_marker(reader, args) == b"changed"
    assert cli._get_bytes(reader, args) == original


def test_get_manifest_busy_one_byte_final_chunk(store, monkeypatch):
    import zlib

    _, reader = store
    path = "facts/_manifest.json"
    # A blank line and a nonmatching row precede a match in the same chunk.
    # The second chunk contains the last byte of the checksum only.
    prefix = b'\n{"p":"unrelated"}\n{"p":"facts/_manifest.json","n":17}\n'
    data = prefix + b'{"p":"padding"}'
    blob = zlib.compress(data.ljust(65537 - 11), level=0)
    assert len(blob) == 65537
    monkeypatch.setattr(reader, "_fetch_segments", lambda ids: {"base": blob})
    assert reader._latest_row(path, ["base"]) == {"p": path, "n": 17}


def test_get_manifest_busy_compacted_replacement(store, monkeypatch):
    _, reader = store
    path = "facts/_manifest.json"
    heads = iter([["old"], ["new"]])
    monkeypatch.setattr(reader, "_segment_ids", lambda: next(heads))
    monkeypatch.setattr(reader, "_latest_row", lambda key, ids: {"p": key, "h": ids[0]})
    assert reader.published_row(path) == {"p": path, "h": "new"}


def test_get_manifest_busy_reader_pool(reader_modules, store, monkeypatch):
    from types import SimpleNamespace
    _, cli, _, _ = reader_modules
    _, reader = store
    path = "facts/_manifest.json"
    pools = []
    read = cli._get_bytes
    def observe(private, args):
        pools.append(private.workers)
        return read(private, args)
    monkeypatch.setattr(cli, "_get_bytes", observe)
    args = SimpleNamespace(path=path, head=1, tail=None)
    assert cli._busy_marker(reader, args) == b"{"
    assert pools == [2]
