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
    assert main(["--store", root, "--json", "facts", "SELECT k, v FROM m ORDER BY k"]) == 0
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


def test_facts_busy_catalog_reads_fresh_mirror(reader_modules, store, tmp_path, monkeypatch, capfd):
    import datetime
    import sqlite3

    pkg, _, stores, facts = reader_modules
    root, reader = store
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    reader.put([("facts/_manifest.json", json.dumps({"generated": stamp}).encode(), {})])
    args = ["--store", root, "facts", "SELECT k FROM m ORDER BY k"]
    assert main(args) == 0
    expected = capfd.readouterr().out
    mirror = facts._root("facts/")
    state = mirror / ".shas.json"
    version = state.stat().st_ino
    import fcntl
    original = facts.recent_mirror

    def verify_locked(st, prefix, path):
        with (path / ".lock").open("a") as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return original(st, prefix, path)

    monkeypatch.setattr(facts, "recent_mirror", verify_locked)
    writer = stores.open_store(root, cache_dir=str(tmp_path / "other"))
    writer.put([("facts/m/p=c/part.parquet", _parquet([{"k": "c", "v": 3.0}]), {})])
    monkeypatch.setenv(pkg.upper() + "_READ_LOCK_WAIT", "0")
    monkeypatch.setenv(pkg.upper() + "_LOCK_WAIT", "0.1")
    db = sqlite3.connect(str(reader.dir) + "/catalog.sqlite")
    try:
        db.execute("BEGIN IMMEDIATE")
        assert main(args) == 0
        output = capfd.readouterr()
        assert "catalog busy, using cached publication within 10 minutes" in output.err
        assert output.out == expected == "k\na\nb\n"
        assert state.stat().st_ino == version
    finally:
        db.close()
        writer.close()
    assert main(args) == 0
    assert capfd.readouterr().out == expected + "c\n"


@pytest.mark.parametrize("offset,valid", [(0, True), (600, True), (601, False), (-60, False)])
def test_recent_mirror_age(reader_modules, store, offset, valid, monkeypatch):
    import datetime
    facts = reader_modules[-1]
    _, st = store
    now = datetime.datetime.now(datetime.timezone.utc)

    class Frozen(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(datetime, "datetime", Frozen)
    when = now - datetime.timedelta(seconds=offset)
    st.put([("facts/_manifest.json", json.dumps({"generated": when.isoformat()}).encode(), {})])
    facts.sync(st)
    assert facts.recent_mirror(st, "facts/", facts._root("facts/")) is valid


@pytest.mark.parametrize("change", ["missing", "extra", "modified", "equal_time", "recommit", "manifest", "catalog", "state", "invalid"])
def test_recent_mirror_rejects_partial_publication(reader_modules, store, change):
    import datetime
    facts = reader_modules[-1]
    _, st = store
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest = json.dumps({"generated": stamp}).encode()
    st.put([("facts/_manifest.json", manifest, {})])
    facts.sync(st)
    root = facts._root("facts/")
    assert facts.recent_mirror(st, "facts/", root)
    part = root / "m/p=a/part.parquet"
    if change == "missing":
        part.unlink()
    elif change == "extra":
        part.with_name("extra.parquet").write_bytes(b"other")
    elif change == "modified":
        import time
        time.sleep(0.02)
        part.write_bytes(b"replacement")
    elif change in ("equal_time", "recommit"):
        import os
        state = root / ".shas.json"
        stamp = state.stat().st_mtime_ns
        part.write_bytes(_parquet([{"k": "z", "v": 9.0}]))
        if change == "equal_time":
            os.utime(part, ns=(stamp, stamp))
        else:
            assert facts.sync(st)["fetched"] == 0
    elif change == "manifest":
        (root / "_manifest.json").write_bytes(manifest + b" ")
    elif change == "catalog":
        st.delete(["facts/m/p=a/part.parquet"])
    elif change == "state":
        (root / ".shas.json").write_bytes(b"{")
    else:
        st.put([("facts/_manifest.json", b'{"generated":null}', {})])
        facts.sync(st)
    assert facts.recent_mirror(st, "facts/", root) is False


def test_recent_mirror_accepts_unchanged_staged_links(reader_modules, store):
    import datetime
    import os
    facts = reader_modules[-1]
    _, st = store
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    st.put([("facts/_manifest.json", json.dumps({"generated": stamp}).encode(), {})])
    facts.sync(st)
    root = facts._root("facts/")
    link = root / "staging-link"
    os.link(root / "m/p=a/part.parquet", link)
    link.unlink()
    assert facts.recent_mirror(st, "facts/", root)


def test_facts_busy_catalog_waits_for_stale_and_warm(reader_modules, store, monkeypatch):
    from argparse import Namespace
    _, cli, stores, _ = reader_modules
    _, st = store
    calls = []

    def sync(*, lock_wait=None):
        calls.append(lock_wait)
        if lock_wait is None:
            raise RuntimeError("full sync")
        return {"behind": 1}

    monkeypatch.setattr(st, "sync", sync)
    args = Namespace(prefix="facts/", warm=False, schema=False, sql="SELECT 1")
    with pytest.raises(RuntimeError, match="full sync"):
        cli._facts(st, args)
    assert calls == [stores.read_lock_wait(), None]
    calls.clear()
    args.warm = True
    with pytest.raises(RuntimeError, match="full sync"):
        cli._facts(st, args)
    assert calls == [None]


def test_recent_mirror_catalog_files(reader_modules, store):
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


@pytest.mark.parametrize("schema,sql", [(True, "SELECT 1"), (False, None)])
def test_busy_catalog_schema_output(reader_modules, store, capfd, schema, sql):
    from argparse import Namespace
    _, cli, _, facts = reader_modules
    _, st = store
    facts.sync(st)
    root = facts._root("facts/")
    assert cli._facts_output(facts, root, Namespace(schema=schema, sql=sql)) == 0
    assert json.loads(capfd.readouterr().out)["tables"]["m"]["rows"] == 2


def test_recent_mirror_checks_manifest_even_at_commit_time(reader_modules, store, monkeypatch):
    import datetime
    import hashlib
    import os
    facts = reader_modules[-1]
    _, st = store
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    variants = sorted((json.dumps({"generated": stamp, "revision": i}).encode() for i in range(3)),
                      key=lambda raw: hashlib.sha256(raw).digest())
    st.put([("facts/_manifest.json", variants[1], {})])
    facts.sync(st)
    root = facts._root("facts/")
    committed = (root / ".shas.json").stat().st_mtime_ns
    path = root / "_manifest.json"
    for raw in variants:
        path.write_bytes(raw)
        os.utime(path, ns=(committed, committed))
        if raw == variants[1]:
            assert facts.recent_mirror(st, "facts/", root) is True
        else:
            assert facts.recent_mirror(st, "facts/", root) is False
    path.write_bytes(variants[1])
    os.utime(path, ns=(committed, committed))
    assert facts.recent_mirror(st, "facts/", root) is True
    # A table absent from discovery cannot be queried even when all files stat successfully.
    monkeypatch.setattr(facts, "tables", lambda root: [])
    assert facts.recent_mirror(st, "facts/", root) is False

def test_recent_mirror_verifies_full_part_digest_in_both_directions(reader_modules, store):
    import datetime
    import hashlib
    import shutil
    facts = reader_modules[-1]
    _, st = store
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    prefix = bytes(shutil.COPY_BUFSIZE)
    variants = sorted((prefix + bytes([i]) for i in range(3)), key=lambda v: hashlib.sha256(v).digest())
    st.put([("facts/_manifest.json", json.dumps({"generated": stamp}).encode(), {}),
            ("facts/m/p=a/part.parquet", variants[1], {})])
    facts.sync(st)
    root = facts._root("facts/")
    part = root / "m/p=a/part.parquet"
    assert facts.recent_mirror(st, "facts/", root) is True
    for raw in (variants[0], variants[2]):
        part.write_bytes(raw)
        assert facts.recent_mirror(st, "facts/", root) is False


@pytest.mark.parametrize("options,expected", [
    ([], b"abc"), (["--head", "1"], b"a"), (["--tail", "1"], b"c"),
    (["--start", "1", "--end", "2"], b"b"),
])
def test_get_manifest_busy_catalog(reader_modules, store, tmp_path, monkeypatch, capfdbinary, options, expected):
    """A publication check must not silently read the previous generation during a rebuild."""
    import sqlite3
    from contextlib import closing

    pkg, _, stores, _ = reader_modules
    root, reader = store
    path = "facts/_manifest.json"
    with closing(stores.open_store(root, cache_dir=str(tmp_path / "other"))) as writer:
        writer.put([(path, b"abc", {}), ("other/x.parquet", b"new", {})])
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
        assert capfdbinary.readouterr().out == expected


@pytest.mark.parametrize("outcome", [None, {"segments": 1, "new": 0}])
def test_get_manifest_busy_catalog_no_retry_on_cache_hit(reader_modules, store, monkeypatch, capfdbinary, outcome):
    _, _, stores, _ = reader_modules
    root, reader = store
    path = "facts/_manifest.json"
    expected = reader.read(path)
    monkeypatch.setattr(stores.Store, "sync_if_stale", lambda self: outcome)
    monkeypatch.setattr(stores.Store, "sync", lambda self: pytest.fail("redundant sync"))
    monkeypatch.setattr(stores.Store, "_segment_ids", lambda self: pytest.fail("redundant HEAD scan"))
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


@pytest.mark.parametrize("warm", [False, True])
def test_mirror_uses_existing_blocks_without_populating_cache(reader_modules, store, warm, monkeypatch):
    _, _, _, facts = reader_modules
    _, st = store
    # A separate pack keeps the primed range distinct after read coalescing.
    key = "facts/m/p=c/part.parquet"
    st.put([(key, _parquet([{"k": "c", "v": 3.0}]), {})])
    req = [(key, 0, None)]
    original = st.read_many(req)
    assert st._cache_walk()
    before = st.stats.copy()

    def unexpected_write(size):
        raise AssertionError("mirror must not trigger block cache eviction")

    with monkeypatch.context() as patch:
        patch.setattr(st, "_cache_added", unexpected_write)
        facts.sync(st, warm=warm)
    assert st.stats["requests"] > before["requests"]
    assert st.stats["cache_hits"] > before["cache_hits"]
    assert (facts._root("facts/") / "m/p=c/part.parquet").read_bytes() == next(iter(original.values()))
    cold = [("facts/m/p=b/part.parquet", 0, None)]
    count = st.stats["requests"]
    st.read_many(cold)
    assert st.stats["requests"] > count
    count = st.stats["requests"]
    st.read_many(cold)
    assert st.stats["requests"] == count


def test_numbers_index_prunes_files_and_rebuilds_on_mirror_change(reader_modules, store, monkeypatch):
    from pathlib import Path
    _, _, _, facts = reader_modules
    _, st = store
    base = dict(engine="e", n_gpu=1, isl=1024, osl=128, concurrency=1, ts="2026-01-01")
    st.put([
        ("facts/measurements/p1.parquet", _parquet([
            base | {"metric": "ttft_ms", "chip_id": "chip-a", "model_family": "fam-a",
                    "model": "org/toy-a-8b", "value": 12.0},
        ]), {}),
        ("facts/measurements/p2.parquet", _parquet([
            base | {"metric": "out_tok_s", "chip_id": "chip-b", "model_family": "fam-b",
                    "model": "org/toy-b-32b", "value": 420.0},
        ]), {}),
    ])
    mirror = Path(facts.sync(st)["root"])
    facts._NUMBERS_INDEX_CACHE.clear()
    (mirror / ".numbers.json").unlink(missing_ok=True)

    # First numeric query builds the per-file index on disk.
    r0 = facts.numbers(mirror, "speculative draft speedup")
    assert r0 is None
    assert (mirror / ".numbers.json").is_file()

    # Subsequent non-matching or disjoint queries never invoke DuckDB at all.
    opened = []
    real_connect_files = facts._connect_measurements_files
    real_connect = facts.connect

    def spy_files(paths, *, filename=False):
        if not filename:
            opened.append(list(paths))
        return real_connect_files(paths, filename=filename)

    def spy_connect(*a, **kw):
        opened.append(["FULL"])
        return real_connect(*a, **kw)

    monkeypatch.setattr(facts, "_connect_measurements_files", spy_files)
    monkeypatch.setattr(facts, "connect", spy_connect)

    assert facts.numbers(mirror, "speculative draft speedup") is None
    assert facts.numbers(mirror, "chip-b fam-a ttft") is None   # chip in p2, family in p1 -> empty intersection
    assert opened == []

    # Matching query (also accepting a str root) only opens the single candidate parquet file.
    res = facts.numbers(str(mirror), "chip-b fam-b throughput")
    assert res is not None
    assert res["filters"] == {"chip_id": ["chip-b"], "model_family": ["fam-b"], "metric": ["out_tok_s"]}
    assert "FROM measurements WHERE" in res["sql"]
    assert [dict(zip(res["columns"], x))["median"] for x in res["rows"]] == [420.0]
    assert len(opened) == 1 and len(opened[0]) == 1 and opened[0][0].endswith("measurements/p2.parquet")

    # Adding a new parquet and syncing updates .shas.json, rebuilding the index automatically.
    st.put([
        ("facts/measurements/p3.parquet", _parquet([
            base | {"metric": "ttft_ms", "chip_id": "chip-c", "model_family": "fam-c",
                    "model": "org/toy-c-7b", "value": 33.0},
        ]), {}),
    ])
    facts.sync(st)
    opened.clear()
    res2 = facts.numbers(mirror, "chip-c toy-c-7b ttft")
    assert res2 is not None
    assert "FROM measurements WHERE" in res2["sql"]
    assert [dict(zip(res2["columns"], x))["median"] for x in res2["rows"]] == [33.0]
    assert len(opened) == 1 and len(opened[0]) == 1 and opened[0][0].endswith("measurements/p3.parquet")


def test_numbers_index_fallback_when_corrupt_or_missing_column(reader_modules, store, monkeypatch):
    from pathlib import Path
    _, _, _, facts = reader_modules
    _, st = store
    base = dict(engine="e", n_gpu=1, isl=1024, osl=128, concurrency=1, ts="2026-01-01")
    st.put([
        ("facts/measurements/with_model.parquet", _parquet([
            base | {"metric": "ttft_ms", "chip_id": "chip-a", "model_family": "fam-a",
                    "model": "org/toy-a-8b", "value": 15.0},
        ]), {}),
        ("facts/measurements/no_conc.parquet", _parquet([
            {"metric": "out_tok_s", "chip_id": "chip-b", "model_family": "fam-b",
             "engine": "e", "n_gpu": 1, "isl": 1024, "osl": 128, "ts": "2026-01-01", "value": 250.0},
        ]), {}),
        ("facts/measurements/chip_c.parquet", _parquet([
            base | {"metric": "out_tok_s", "chip_id": "chip-c", "model_family": "fam-c", "value": 310.0},
        ]), {}),
    ])
    mirror = Path(facts.sync(st)["root"])
    facts._NUMBERS_INDEX_CACHE.clear()
    (mirror / ".numbers.json").write_text("{corrupt json")
    # Corrupt .numbers.json is rebuilt transparently.
    res = facts.numbers(mirror, "chip-a toy-a-8b ttft")
    assert res is not None and [dict(zip(res["columns"], x))["median"] for x in res["rows"]] == [15.0]

    # Track connection closures across candidate rejection, fallback, and normal execution.
    closed = []
    real_connect_files = facts._connect_measurements_files
    real_connect = facts.connect

    class CloseSpy:
        def __init__(self, inner, tag):
            self._inner = inner
            self._tag = tag
            self.table = inner.table
            self.execute = inner.execute

        def close(self):
            closed.append(self._tag)
            return self._inner.close()

    monkeypatch.setattr(facts, "_connect_measurements_files",
                        lambda paths, filename=False: CloseSpy(real_connect_files(paths, filename=filename), "cand"))
    monkeypatch.setattr(facts, "connect",
                        lambda *a, **kw: CloseSpy(real_connect(*a, **kw), "full"))

    # Candidate file missing the last GROUP column (concurrency) closes cand, pops only this root's cache, and falls back.
    facts._NUMBERS_INDEX_CACHE["other-root"] = ("k", {})
    res2 = facts.numbers(mirror, "chip-b fam-b throughput")
    assert res2 is not None and [dict(zip(res2["columns"], x))["median"] for x in res2["rows"]] == [250.0]
    assert closed == ["cand", "full"]
    assert str(mirror.resolve()) not in facts._NUMBERS_INDEX_CACHE
    assert "other-root" in facts._NUMBERS_INDEX_CACHE

    # Candidate file missing the first GROUP column (metric) after index build also falls back cleanly.
    closed.clear()
    assert facts.numbers(mirror, "chip-c fam-c throughput") is not None
    assert closed == ["cand"]
    closed.clear()
    (mirror / "measurements/chip_c.parquet").write_bytes(_parquet([
        base | {"chip_id": "chip-c", "model_family": "fam-c", "value": 310.0},
    ]))
    assert facts.numbers(mirror, "chip-c fam-c throughput") is None
    assert closed == ["cand", "full"]

    # Missing candidate parquet triggers duckdb.Error and falls back to full scan.
    closed.clear()
    assert facts.numbers(mirror, "chip-a toy-a-8b ttft") is not None
    (mirror / "measurements/with_model.parquet").unlink()
    closed.clear()
    assert facts.numbers(mirror, "chip-a toy-a-8b ttft") is None
    assert closed == ["full"]
    facts._NUMBERS_INDEX_CACHE.pop("other-root", None)


def test_numbers_index_helpers_and_edge_cases(reader_modules, tmp_path, monkeypatch):
    import builtins
    import os
    from pathlib import Path
    _, _, _, facts = reader_modules

    # _duckdb() and _duckdb_connect() normal + fallback paths
    ddb = facts._duckdb()
    with facts._duckdb_connect(ddb) as con:
        assert con.execute("SELECT current_setting('threads')").fetchone() == (2,)

    seen_cfgs = []
    real_connect = ddb.connect

    def fake_connect(*, config):
        seen_cfgs.append(dict(config))
        if "async_threads" in config:
            raise ddb.InvalidInputException("unknown async_threads")
        return real_connect(config=config)

    monkeypatch.setattr(ddb, "connect", fake_connect)
    with facts._duckdb_connect(ddb) as con:
        assert con.execute("SELECT current_setting('threads')").fetchone() == (2,)
    assert seen_cfgs == [{"threads": 2, "async_threads": 2}, {"threads": 2}]
    monkeypatch.undo()

    real_import = builtins.__import__

    def no_duckdb(name, *a, **kw):
        if name == "duckdb":
            raise ImportError("missing duckdb")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_duckdb)
    with pytest.raises(RuntimeError, match="needs duckdb"):
        facts._duckdb()
    monkeypatch.undo()

    # _numbers_key()
    assert facts._numbers_key({
        "other/a.parquet": "1",
        "measurements/a.json": "2",
        "measurements_extra/x.parquet": "3",
        "measurements/x_parquet": "4",
    }) is None
    import hashlib
    key, files = facts._numbers_key({
        "measurements/b.parquet": "sha-b",
        "measurements/a.parquet": "sha-a",
        "levers/l.parquet": "sha-l",
        "measurements_extra/x.parquet": "sha-x",
        "measurements/x_parquet": "sha-y",
    })
    assert key == hashlib.sha256(json.dumps([
        ["measurements/a.parquet", "sha-a"],
        ["measurements/b.parquet", "sha-b"],
    ]).encode()).hexdigest()
    assert files == ["measurements/a.parquet", "measurements/b.parquet"]

    # _read_numbers_index() handles missing, corrupt, deep-nested RecursionError, NUL path, missing/wrong key, valid doc
    idx_path = tmp_path / ".numbers.json"
    assert facts._read_numbers_index(idx_path, key) is None
    idx_path.write_text("{bad")
    assert facts._read_numbers_index(idx_path, key) is None
    idx_path.write_text("[" * 200000)
    assert facts._read_numbers_index(idx_path, key) is None
    assert facts._read_numbers_index(Path(str(tmp_path) + "/bad\x00.json"), key) is None
    idx_path.write_text("[1, 2]")
    assert facts._read_numbers_index(idx_path, key) is None
    idx_path.write_text(json.dumps({}))
    assert facts._read_numbers_index(idx_path, key) is None
    assert key.upper() != key
    for bad_key in ("other", key.upper(), f" {key} ", key[:-1], key + "x"):
        idx_path.write_text(json.dumps({"key": bad_key, "has_model": False, "files": []}))
        assert facts._read_numbers_index(idx_path, key) is None
    good = {"key": key, "has_model": True, "files": ["measurements/a.parquet"]}
    idx_path.write_text(json.dumps(good))
    loaded = facts._read_numbers_index(idx_path, key)
    assert loaded is not None and loaded["key"] == key and loaded["has_model"] is True and loaded["files"] == ["measurements/a.parquet"]

    # _pick_filters()
    vocab = {
        "chip_id": {"a100-40gb", "a100-80gb", "h100"},
        "model_family": {"qwen3", "llama-3"},
        "metric": {"out_tok_s", "ttft_ms"},
        "model_key": {"qwen3-8b", "llama-3-8b"},
    }
    assert facts._pick_filters(["how", "fast", "index"], vocab) is None
    p1 = facts._pick_filters(["a100", "qwen3-8b"], vocab)
    assert p1 == {
        "chip_id": ["a100-40gb", "a100-80gb"],
        "model_family": [],
        "metric": ["out_tok_s", "ttft_ms"],
        "model_key": ["qwen3-8b"],
    }
    p2 = facts._pick_filters(["llama-3", "throughput"], vocab)
    assert p2["model_family"] == ["llama-3"] and p2["model_key"] == [] and p2["metric"] == ["out_tok_s"]

    # _build_numbers_index() error / guard / happy paths
    mroot = tmp_path / "mirror"
    (mroot / "measurements").mkdir(parents=True)
    p_ok = mroot / "measurements" / "a.parquet"
    row = dict(metric="ttft_ms", chip_id="h100", model_family="qwen3", model="org/qwen3-8b",
               engine="vllm", n_gpu=1, isl=128, osl=16, concurrency=1, value=10.0, ts="2026-01-01")
    p_ok.write_bytes(_parquet([row]))
    midx = mroot / ".numbers.json"

    # _connect_measurements_files default filename=False omits filename column; filename=True includes it
    with facts._connect_measurements_files([str(p_ok)]) as con_nofn:
        assert "filename" not in con_nofn.table("measurements").columns
    with facts._connect_measurements_files([str(p_ok)], filename=True) as con_fn:
        assert "filename" in con_fn.table("measurements").columns

    # NUL root -> ValueError caught -> None; missing dir -> OSError caught -> None
    assert facts._build_numbers_index(Path(str(mroot) + "\x00bad"), midx, "k1", ["measurements/a.parquet"]) is None
    assert facts._build_numbers_index(tmp_path / "no-such-dir", midx, "k1", ["measurements/a.parquet"]) is None
    # Missing file and NUL file path each return None independently
    assert facts._build_numbers_index(mroot, midx, "k1", ["measurements/missing.parquet"]) is None
    assert facts._build_numbers_index(mroot, midx, "k1", ["measurements/bad\x00.parquet"]) is None
    # Corrupt parquet triggers duckdb.Error -> None
    (mroot / "measurements" / "bad.parquet").write_bytes(b"not a parquet")
    assert facts._build_numbers_index(mroot, midx, "k1", ["measurements/bad.parquet"]) is None
    (mroot / "measurements" / "bad.parquet").unlink()

    # Happy path acquires exclusive flock and builds index; second call returns existing under lock
    import fcntl
    flocks = []
    real_flock = fcntl.flock

    def spy_flock(fd, op):
        flocks.append(op)
        return real_flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", spy_flock)
    built = facts._build_numbers_index(mroot, midx, "k1", ["measurements/a.parquet"])
    assert flocks == [fcntl.LOCK_EX]
    assert built is not None and built["key"] == "k1" and built["has_model"] is True
    assert built["files"] == ["measurements/a.parquet"] and built["chip_id"] == {"h100": [0]}
    assert facts._build_numbers_index(mroot, midx, "k1", ["measurements/missing.parquet"]) == built
    monkeypatch.undo()

    # Atomic replace OSError still returns the built doc without leaking tmp file
    def fail_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    built2 = facts._build_numbers_index(mroot, midx, "k2", ["measurements/a.parquet"])
    assert built2 is not None and built2["key"] == "k2" and built2["files"] == ["measurements/a.parquet"]
    assert not (mroot / ".numbers.tmp").exists()
    monkeypatch.undo()

    # _numbers_index() handles missing, NUL root, RecursionError, non-dict, empty, valid + in-memory cache
    facts._NUMBERS_INDEX_CACHE.clear()
    assert facts._numbers_index(tmp_path / "empty") is None
    assert facts._numbers_index(Path(str(mroot) + "\x00bad")) is None
    (mroot / ".shas.json").write_text("[" * 200000)
    assert facts._numbers_index(mroot) is None
    (mroot / ".shas.json").write_text(json.dumps(["not", "a", "dict"]))
    assert facts._numbers_index(mroot) is None
    (mroot / ".shas.json").write_text(json.dumps({"measurements/a.parquet": "sha-a"}))
    got = facts._numbers_index(mroot)
    assert got is not None and got["has_model"] is True and got["files"] == ["measurements/a.parquet"]
    assert str(mroot.resolve()) in facts._NUMBERS_INDEX_CACHE
    # Second call served from _NUMBERS_INDEX_CACHE
    assert facts._numbers_index(mroot) is got
    # Stale cache entries with mismatched/normalized/affix keys must miss and reload
    cache_id = str(mroot.resolve())
    k0 = got["key"]
    assert k0.upper() != k0
    for bad_k in ("other", k0.upper(), f" {k0} ", k0[:-1], k0 + "0"):
        facts._NUMBERS_INDEX_CACHE[cache_id] = (bad_k, {"stale": bad_k})
        fresh = facts._numbers_index(mroot)
        assert fresh is not None and "stale" not in fresh and fresh["key"] == k0
    # Clearing memory cache reads existing .numbers.json from disk without invoking _build_numbers_index
    facts._NUMBERS_INDEX_CACHE.clear()
    monkeypatch.setattr(facts, "_build_numbers_index",
                        lambda *a, **kw: pytest.fail("should read existing index without rebuilding"))
    got_disk = facts._numbers_index(mroot)
    assert got_disk is not None and got_disk["key"] == got["key"]
    monkeypatch.undo()
    # A second mirror root with the same .shas.json key uses its own cache entry (no collision)
    mroot2 = tmp_path / "mirror2"
    (mroot2 / "measurements").mkdir(parents=True)
    (mroot2 / "measurements" / "a.parquet").write_bytes(_parquet([row | {"chip_id": "b200"}]))
    (mroot2 / ".shas.json").write_text(json.dumps({"measurements/a.parquet": "sha-a"}))
    got2 = facts._numbers_index(mroot2)
    assert got2 is not None and got2["chip_id"] == {"b200": [0]}
    assert facts._numbers_index(mroot)["chip_id"] == {"h100": [0]}


def test_numbers_fallback_model_guard_and_unmirrored(reader_modules, tmp_path):
    from pathlib import Path
    import pyarrow as pa
    import pyarrow.parquet as pq
    _, _, _, facts = reader_modules

    base = dict(engine="vllm", n_gpu=1, isl=128, osl=16, concurrency=1, ts="2026-01-01")

    # 1) Candidate shard drops `model` column after index build while another shard keeps `model`:
    #    cand check must require "model" when model_key is picked, fall back to full connect, and succeed (not return None).
    m1 = tmp_path / "m_model_fb"
    (m1 / "measurements").mkdir(parents=True)
    (m1 / "measurements" / "a.parquet").write_bytes(_parquet([
        base | {"metric": "ttft_ms", "chip_id": "chip-m", "model_family": "fam-m", "model": "org/toy-m-8b", "value": 15.0},
    ]))
    (m1 / "measurements" / "b.parquet").write_bytes(_parquet([
        base | {"metric": "ttft_ms", "chip_id": "chip-z", "model_family": "fam-z", "model": "org/other-8b", "value": 99.0},
    ]))
    (m1 / ".shas.json").write_text(json.dumps({
        "measurements/a.parquet": "sha-a",
        "measurements/b.parquet": "sha-b",
    }))
    facts._NUMBERS_INDEX_CACHE.clear()
    assert facts.numbers(m1, "chip-m toy-m-8b ttft") is not None
    # Rewrite a.parquet without model column, and put a matching row in b.parquet (which has model column).
    (m1 / "measurements" / "a.parquet").write_bytes(_parquet([
        base | {"metric": "ttft_ms", "chip_id": "chip-m", "model_family": "fam-m", "value": 15.0},
    ]))
    (m1 / "measurements" / "b.parquet").write_bytes(_parquet([
        base | {"metric": "ttft_ms", "chip_id": "chip-m", "model_family": "fam-m", "model": "org/toy-m-8b", "value": 22.0},
    ]))
    res_m = facts.numbers(m1, "chip-m toy-m-8b ttft")
    assert res_m is not None and [dict(zip(res_m["columns"], r))["median"] for r in res_m["rows"]] == [22.0]

    # 2) Mirror with NO `model` column anywhere: candidate shard missing concurrency falls back to full connect
    #    without model_key in pick and must still succeed (must not return None just because "model" is absent).
    m2 = tmp_path / "m_nomodel_fb"
    (m2 / "measurements").mkdir(parents=True)
    (m2 / "measurements" / "full.parquet").write_bytes(_parquet([
        base | {"metric": "out_tok_s", "chip_id": "chip-x", "model_family": "fam-x", "value": 100.0},
    ]))
    (m2 / "measurements" / "no_conc.parquet").write_bytes(_parquet([
        {"metric": "out_tok_s", "chip_id": "chip-y", "model_family": "fam-y",
         "engine": "vllm", "n_gpu": 1, "isl": 128, "osl": 16, "ts": "2026-01-01", "value": 250.0},
    ]))
    (m2 / ".shas.json").write_text(json.dumps({
        "measurements/full.parquet": "sha-f",
        "measurements/no_conc.parquet": "sha-n",
    }))
    facts._NUMBERS_INDEX_CACHE.clear()
    res_nm = facts.numbers(m2, "chip-y fam-y throughput")
    assert res_nm is not None and [dict(zip(res_nm["columns"], r))["median"] for r in res_nm["rows"]] == [250.0]

    # 3) Unmirrored root (no .shas.json): exercises full else-branch with measurements_only=True,
    #    all vocab fields (first and last), model_key, non-matching question, and empty table (None items).
    uroot = tmp_path / "unmirrored"
    (uroot / "measurements").mkdir(parents=True)
    (uroot / "measurements" / "m.parquet").write_bytes(_parquet([
        base | {"metric": "ttft_ms", "chip_id": "chip-1", "model_family": "fam-1", "model": "org/mod-1-a", "value": 11.0},
        base | {"metric": "out_tok_s", "chip_id": "chip-2", "model_family": "fam-2", "model": "org/mod-2-b", "value": 222.0},
    ]))
    # Corrupt unrelated table proves measurements_only=True is honored.
    (uroot / "other_broken").mkdir(parents=True)
    (uroot / "other_broken" / "bad.parquet").write_bytes(b"not a parquet")

    assert facts.numbers(uroot, "how fast is the index") is None
    r1 = facts.numbers(uroot, "chip-1 ttft")
    assert r1 is not None and [dict(zip(r1["columns"], r))["median"] for r in r1["rows"]] == [11.0]
    r2 = facts.numbers(uroot, "chip-2 throughput")
    assert r2 is not None and [dict(zip(r2["columns"], r))["median"] for r in r2["rows"]] == [222.0]
    r3 = facts.numbers(uroot, "mod-1-a ttft")
    assert r3 is not None and [dict(zip(r3["columns"], r))["median"] for r in r3["rows"]] == [11.0]
    r4 = facts.numbers(uroot, "mod-2-b throughput")
    assert r4 is not None and [dict(zip(r4["columns"], r))["median"] for r in r4["rows"]] == [222.0]

    # Empty measurements parquet in unmirrored root -> list(DISTINCT ...) returns NULL -> items or () -> None.
    eroot = tmp_path / "unmirrored_empty"
    (eroot / "measurements").mkdir(parents=True)
    empty_tbl = pa.table({
        "metric": pa.array([], type=pa.string()),
        "chip_id": pa.array([], type=pa.string()),
        "model_family": pa.array([], type=pa.string()),
        "model": pa.array([], type=pa.string()),
        "engine": pa.array([], type=pa.string()),
        "n_gpu": pa.array([], type=pa.int64()),
        "isl": pa.array([], type=pa.int64()),
        "osl": pa.array([], type=pa.int64()),
        "concurrency": pa.array([], type=pa.int64()),
        "ts": pa.array([], type=pa.string()),
        "value": pa.array([], type=pa.float64()),
    })
    pq.write_table(empty_tbl, eroot / "measurements" / "empty.parquet")
    assert facts.numbers(eroot, "chip-1 ttft") is None

