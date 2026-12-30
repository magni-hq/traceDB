import zlib
import json, os
import pytest
from tracedb.store import open_store
from tracedb.index import build_index, update_index, merge_deltas, prefetch, IndexSet, chunks_of, make_snippet, _have_apsw


def mk(tmp_path):
    root = tmp_path / "store"
    st = open_store(str(root), cache_dir=str(tmp_path / "cache"))
    line = lambda t: json.dumps({"role": "user", "content": t}).encode() + b"\n"
    boiler = "SYSTEM PROMPT " + "you are a helpful agent with many rules " * 10
    st.put([
        ("traces/codex/a.jsonl", line(boiler) + line("why did vllm OOM on the g7e box") + line("lower gpu memory utilization"), {}),
        ("traces/codex/b.jsonl", line(boiler) + line("second session about nccl timeouts"), {}),
        ("repos/x/README.md", b"# x\nsetup notes for tenpct-g1 access\n", {}),
        ("repos/x/blob.bin", b"\0\1\2 needle_in_binary", {}),
        ("config/ssh.txt", b"Host tenpct-g2\n  User ubuntu\n", {}),
    ])
    return st, str(tmp_path / "work")


def test_build_search_prefix_and_cmd(tmp_path):
    st, work = mk(tmp_path)
    r = build_index(st, st, jobs=2, work=work)
    assert r["entries"] == 5 and r["gens"] == 2
    st.sync()
    ix = IndexSet.open(st)
    h = ix.search("vllm oom g7e")
    assert h and h[0]["path"] == "traces/codex/a.jsonl" and "get traces/codex/a.jsonl --start" in h[0]["cmd"]
    assert "[vllm]" in h[0]["snippet"].lower() or "[vllm" in h[0]["snippet"].lower()
    assert ix.search("tenpct-g1", prefix="repos/")[0]["path"] == "repos/x/README.md"
    assert ix.search("vllm", prefix="repos/") == []
    assert ix.search("needle_in_binary") == []                      # binary: path-only
    assert ix.search("blob", paths_only=True)[0]["path"] == "repos/x/blob.bin"
    assert ix.search("alpha zzzz nccl")[0]["path"] == "traces/codex/b.jsonl"   # OR fallback


def test_offset_is_exact(tmp_path):
    st, work = mk(tmp_path)
    build_index(st, st, jobs=1, work=work); st.sync()
    h = IndexSet.open(st).search("nccl timeouts")[0]
    raw = st.read(h["path"], h["offset"], h["offset"] + 4096)
    assert b"nccl timeouts" in raw


def test_dedupe_boilerplate(tmp_path):
    boiler = "SYSTEM PROMPT " + "you are a helpful agent with many rules " * 10
    data = b"".join(json.dumps({"c": boiler}).encode() + b"\n" for _ in range(50))
    seen = set()
    n1 = sum(1 for _ in chunks_of("x.jsonl", data, 0, seen))
    n2 = sum(1 for _ in chunks_of("x.jsonl", data, 0, None))
    assert n1 <= 1 < n2


def test_identical_chunks_stay_findable(tmp_path):
    from tracedb.store import open_store
    st = open_store(str(tmp_path / "s"), cache_dir=str(tmp_path / "c"))
    body = b"shared notes about quokka rewilding " * 8 + b"\n"
    st.put([("a/one.md", body, {}), ("b/two.md", body, {})])
    build_index(st, st, jobs=1, work=str(tmp_path / "w")); st.sync()
    ix = IndexSet.open(st)
    assert {h["path"] for h in ix.search("quokka")} == {"a/one.md", "b/two.md"}
    assert [h["path"] for h in ix.search("quokka", prefix="b/")] == ["b/two.md"]


def test_incremental(tmp_path):
    st, work = mk(tmp_path)
    build_index(st, st, jobs=1, work=work)
    assert update_index(st, st, jobs=1, work=work)["mode"] == "noop"
    st.put([("traces/codex/c.jsonl", json.dumps({"content": "brand new zebra topic"}).encode() + b"\n", {}),
            ("repos/x/README.md", b"# x\nrewritten, no more tenpct stuff, now quokka\n", {})])
    r = update_index(st, st, jobs=1, work=work)
    assert r["mode"] == "incremental" and r["new_or_changed"] == 2
    st.sync(); ix = IndexSet.open(st)
    assert ix.search("zebra")[0]["path"] == "traces/codex/c.jsonl"
    assert ix.search("quokka")[0]["path"] == "repos/x/README.md"
    assert ix.search("setup", prefix="repos/") == []            # old content tombstoned
    assert ix.search("tenpct-g2")[0]["path"] == "config/ssh.txt"    # untouched base still served
    assert update_index(st, st, jobs=1, work=work)["mode"] == "noop"


def test_catalog_digest_stream(tmp_path, monkeypatch):
    from inspect import getmodule
    from types import SimpleNamespace
    import sqlite3
    ix = getmodule(update_index)
    monkeypatch.chdir(tmp_path)
    from pathlib import Path
    st = SimpleNamespace(dir=Path("catalog ?#"))
    st.dir.mkdir()
    path = st.dir / "catalog.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        ix.catalog_digest(st)
    assert not path.exists()
    db = sqlite3.connect(path)
    st.db = db
    db.execute("CREATE TABLE entries (path TEXT PRIMARY KEY,sha TEXT,size INTEGER,meta TEXT)")
    db.commit()
    assert ix.catalog_digest(st) == (ix.digest([]), 0)
    db.executemany("INSERT INTO entries VALUES (?,?,1,'{}')", [
        ("docs/a", "a"), ("", "b"), ("docs/b", "c"), ("index/fts-old", "d"),
        (ix.PREFIX_KEY + "manifest", "e"), (chr(0x10fffe), "f"), (chr(0x10ffff), "g")])
    db.commit()
    assert ix.catalog_digest(st, iter(["docs/", "docs/a"])) == (ix.digest([("docs/a", "a"), ("docs/b", "c")]), 2)
    rows = ix.catalog_rows(st)
    assert [p for p, *_ in rows] == ["", "docs/a", "docs/b", chr(0x10fffe)]
    expected = ix.digest(rows)
    monkeypatch.setattr(ix, "catalog_rows", lambda *a: pytest.fail("metadata loaded on unchanged catalog"))
    reader = sqlite3.connect(path)
    with monkeypatch.context() as m:
        m.setattr(sqlite3, "connect", lambda *a, **kw: reader)
        assert ix.catalog_digest(st) == (expected, 4)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        reader.execute("SELECT 1")
    st.sync = lambda: None
    monkeypatch.setattr(ix, "_load_manifest", lambda dst: dict(scope=[""], catalog_digest=expected, gens=[{}]))
    assert update_index(st) == dict(mode="noop", entries=4, gens=1)
    db.close()


def test_catalog_digest_stream_changed_snapshot(tmp_path, monkeypatch):
    from inspect import getmodule
    from types import SimpleNamespace
    from unittest.mock import Mock
    ix = getmodule(update_index)
    st = SimpleNamespace(sync=Mock(), spec="test", dir=str(tmp_path))
    manifest = dict(scope=[], catalog_digest="old", gens=[])
    monkeypatch.setattr(ix, "_load_manifest", lambda dst: manifest)
    probe = Mock(return_value=("intermediate", 1))
    monkeypatch.setattr(ix, "catalog_digest", probe)
    rows = [("docs/new", "fresh", 42, "{}")]
    catalog = Mock(return_value=rows)
    monkeypatch.setattr(ix, "catalog_rows", catalog)
    publish = Mock()
    monkeypatch.setattr(ix, "_publish", publish)
    monkeypatch.setattr(ix, "_run_build", Mock(return_value=[{"chunks": 1}]))
    result = update_index(st, prefixes=iter(["docs/"]), work=str(tmp_path))
    assert result["mode"] == "incremental"
    probe.assert_called_once_with(st, ("docs/",))
    catalog.assert_called_once_with(st, ("docs/",))
    assert publish.call_args.args[-1] == ix.digest(rows)


def test_catalog_digest_stream_existing_scope(tmp_path):
    st, work = mk(tmp_path)
    build_index(st, st, prefixes=("repos/",), jobs=1, work=work)
    assert update_index(st, prefixes=("config/",), work=work) == {"mode": "noop", "entries": 2, "gens": 1}


def test_scope_prefix_and_snippet():
    s = make_snippet("alpha beta gamma delta " * 20 + "needle here", ["needle"])
    assert "[needle]" in s


def test_blob_head_indexed(tmp_path):
    from tracedb.blob import put_blob
    st, work = mk(tmp_path)
    f = tmp_path / "big.log"; f.write_bytes(b"line about quokka_blob\n" * 10)
    put_blob(st, "repos/x/big.log", str(f))
    build_index(st, st, jobs=1, work=work); st.sync()
    h = IndexSet.open(st).search("quokka_blob")
    assert h and h[0]["path"] == "repos/x/big.log" and "blob-get" in h[0]["cmd"]


@pytest.mark.skipif(not _have_apsw(), reason="apsw not installed")
def test_lazy_matches_download(tmp_path, monkeypatch):
    st, work = mk(tmp_path)
    build_index(st, st, jobs=1, work=work); st.sync()
    a = IndexSet.open(st).search("vllm oom")
    monkeypatch.setenv("TRACEDB_INDEX_LAZY", "0")
    b = IndexSet.open(st).search("vllm oom")
    assert [x["path"] for x in a] == [x["path"] for x in b] and a[0]["offset"] == b[0]["offset"]


def test_limit_per_file_and_or_fill(tmp_path):
    root = tmp_path / "store"
    st = open_store(str(root), cache_dir=str(tmp_path / "cache"))
    line = lambda t: json.dumps({"role": "user", "content": t}).encode() + b"\n"
    # one big file with many distinct matching chunks + many small files
    big = b"".join(line(f"zebra stripes variant {i} " + "filler word " * 200 + f"uniq{i}") for i in range(60))
    files = [("traces/big.jsonl", big, {})]
    files += [(f"traces/s{i}.jsonl", line(f"zebra herd number {i} " + "other words " * 5 + f"u{i}"), {}) for i in range(40)]
    files += [("traces/only_apple.jsonl", line("apple orchard notes"), {})]
    st.put(files)
    build_index(st, st, jobs=2, work=str(tmp_path / "work"))
    st.sync()
    ix = IndexSet.open(st)
    # limit honoured beyond the old 10 / one big file can't starve the rest
    r = ix.search("zebra", limit=45, snippets=False)
    assert len(r) == 41 and len({h["path"] for h in r}) == 41      # 1 per file by default
    # per_file lets one file contribute several chunks (distinct offsets)
    r = ix.search("zebra", limit=50, per_file=5, snippets=False)
    big_hits = [h for h in r if h["path"] == "traces/big.jsonl"]
    assert len(big_hits) == 5 and len({h["offset"] for h in big_hits}) == 5
    # limit 0 = max; AND hits come first, OR fills the remainder
    r = ix.search("zebra apple", limit=0, snippets=False)
    assert len(r) >= 42
    r = ix.search("zebra stripes", limit=3, snippets=False)
    assert r[0]["path"] == "traces/big.jsonl"


def test_changed_file_in_first_shard_stays_findable(tmp_path):
    """An update split into shards used to put its tombstones on the last shard, which hid a changed file re-indexed
    into an earlier shard of the same update."""
    st, work = mk(tmp_path)
    build_index(st, st, jobs=1, work=work)
    st.put([("config/ssh.txt", b"Host tenpct-g2\n  User walrus\n", {}),                      # sorts first: shard 0
            ("traces/codex/b.jsonl", json.dumps({"content": "nccl timeouts fixed by narwhal"}).encode() + b"\n", {})])
    update_index(st, st, jobs=2, work=work)
    st.sync(); ix = IndexSet.open(st)
    assert [h["path"] for h in ix.search("walrus")] == ["config/ssh.txt"]
    assert [h["path"] for h in ix.search("narwhal")] == ["traces/codex/b.jsonl"]
    assert ix.search("ubuntu") == []                                   # the old copy is tombstoned


def test_merge_deltas(tmp_path):
    st, work = mk(tmp_path)
    build_index(st, st, jobs=1, work=work)
    st.put([("traces/codex/c.jsonl", json.dumps({"content": "brand new zebra topic"}).encode() + b"\n", {})])
    update_index(st, st, jobs=1, work=work)
    st.put([("repos/x/README.md", b"# x\nrewritten, now quokka\n", {})])
    update_index(st, st, jobs=1, work=work)
    st.put([("traces/codex/c.jsonl", json.dumps({"content": "zebra topic, second take with okapi"}).encode() + b"\n", {})])
    update_index(st, st, jobs=1, work=work)
    st.sync(); assert len(IndexSet.open(st).man["gens"]) == 4
    r = merge_deltas(st, st, jobs=2, work=work)
    assert r["mode"] == "merged" and r["deltas_before"] == 3
    st.sync(); ix = IndexSet.open(st)
    assert len(ix.man["gens"]) <= 3
    assert ix.search("okapi")[0]["path"] == "traces/codex/c.jsonl"
    assert ix.search("quokka")[0]["path"] == "repos/x/README.md"
    assert ix.search("setup", prefix="repos/") == []                  # base copy still tombstoned
    assert ix.search("tenpct-g2")[0]["path"] == "config/ssh.txt"      # base still served
    assert ix.search("nccl")[0]["path"] == "traces/codex/b.jsonl"
    assert update_index(st, st, jobs=1, work=work)["mode"] == "noop"  # merged state matches the catalog


def test_prefetch_downloads_current_and_prunes_stale(tmp_path):
    st, work = mk(tmp_path)
    build_index(st, st, jobs=2, work=work)
    stale = os.path.join(st.dir, "idx-00000000deadbeef.sqlite")
    with open(stale, "wb") as stream:
        stream.write(b"old generation")
    r = prefetch(st)
    assert r["downloaded"] == r["gens"] >= 1 and not os.path.exists(stale)
    assert prefetch(st)["downloaded"] == 0                      # idempotent


def test_query_skips_big_uncached_generation_then_prefetch_fills_it(tmp_path, monkeypatch):
    st, work = mk(tmp_path)
    build_index(st, st, jobs=1, work=work); st.sync()
    monkeypatch.setenv("TRACEDB_INDEX_LAZY", "0")
    monkeypatch.setenv("TRACEDB_INDEX_INLINE_MAX", "1")         # every generation counts as too big to fetch inline
    ix = IndexSet.open(st)
    assert ix.search("vllm oom") == [] and ix.skipped              # the query returns at once instead of downloading
    prefetch(st)
    assert not [f for f in os.listdir(st.dir) if f.endswith(".tmp")]
    h = IndexSet.open(st).search("vllm oom")
    assert h[0]["path"] == "traces/codex/a.jsonl"


def test_ask_runs_on_ask_host(tmp_path, monkeypatch):
    import subprocess
    from tracedb import cli
    seen = {}

    def call(argv):
        seen["argv"] = argv
        return 0
    monkeypatch.setenv("TRACEDB_ASK_HOST", "lane-host")
    monkeypatch.setattr(subprocess, "call", call)
    monkeypatch.setattr(cli, "open_store", lambda *a, **k: pytest.fail("a remote ask must not open the local store"))
    assert cli.main(["--store", str(tmp_path / "s"), "ask", "where is", "x's page", "--limit", "3"]) == 0
    argv = seen["argv"]
    assert argv[:2] == ["ssh", "-o"] and "lane-host" in argv
    assert "ask 'where is' 'x'\"'\"'s page' --limit 3" in argv[-1]


def test_or_fallback_skips_noise_tokens():
    from tracedb.index import _or_q
    assert _or_q("cold v0.34.0 prewarm") == '"cold" OR "v0" OR "prewarm"*'
    assert _or_q("x 2 34") == ""
    assert _or_q("2024 azure") == '"2024" OR "azure"*'


def test_search_says_when_the_limit_was_capped(tmp_path, monkeypatch, capsys):
    import tracedb.index
    from tracedb.cli import main
    st, work = mk(tmp_path)
    build_index(st, st, jobs=1, work=work)
    monkeypatch.setattr(tracedb.index, "MAX_LIMIT", 1)
    store = str(tmp_path / "store")
    assert main(["--store", store, "--json", "search", "user", "--limit", "5"]) == 0
    got = capsys.readouterr()
    assert len(json.loads(got.out)) == 1
    assert "capped at 1 hits (asked 5)" in got.err
    for at_ceiling in ("1", "0"):  # the ceiling reached counts too, not only a limit above it
        assert main(["--store", store, "--json", "search", "user", "--limit", at_ceiling]) == 0
        assert f"capped at 1 hits (asked {at_ceiling})" in capsys.readouterr().err
    monkeypatch.setattr(tracedb.index, "MAX_LIMIT", 50)
    assert main(["--store", store, "--json", "search", "user", "--limit", "0"]) == 0
    assert capsys.readouterr().err == ""                            # fewer hits than the ceiling: no line


def test_cold_prefix_left_out_of_default_search(tmp_path):
    st, work = mk(tmp_path)
    st.put([("traces/archive-x/old.jsonl", json.dumps({"content": "archived vllm oom on the g7e box"}).encode() + b"\n", {})])
    r = build_index(st, st, jobs=2, work=work, cold=["traces/archive-x/"], hot_gens=1)
    assert r["cold_gens"] == 1 and r["gens"] == 2
    st.sync(); ix = IndexSet.open(st)
    assert ix.man["cold"] == ["traces/archive-x/"]
    paths = {h["path"] for h in ix.search("vllm oom", limit=10)}
    assert paths == {"traces/codex/a.jsonl"}
    assert "traces/archive-x/old.jsonl" in {h["path"] for h in ix.search("vllm oom", limit=10, cold=True)}
    assert ix.search("archived", prefix="traces/archive-x/")[0]["path"] == "traces/archive-x/old.jsonl"
    assert ix.cold_skipped("traces/", False) == ["traces/archive-x/"] and ix.cold_skipped("repos/", False) == []
    # each generation's .files state lists only its own tier's paths (an update diffs against it)
    listed = {bool(g.get("cold")): {ln.split("\t")[0] for ln in
                                    zlib.decompress(st.read(g["files_key"], max_bytes=-1)).decode().splitlines()}
              for g in ix.man["gens"]}
    assert listed[True] == {"traces/archive-x/old.jsonl"}
    assert "traces/codex/a.jsonl" in listed[False] and "traces/archive-x/old.jsonl" not in listed[False]
    # a later update of a cold file lands in a delta: still hidden by default, and the cold list survives the update
    st.put([("traces/archive-x/old.jsonl", json.dumps({"content": "archived again, okapi"}).encode() + b"\n", {})])
    update_index(st, st, jobs=1, work=work); st.sync(); ix = IndexSet.open(st)
    assert ix.man["cold"] == ["traces/archive-x/"]
    assert ix.search("okapi") == [] and ix.search("okapi", cold=True)[0]["path"] == "traces/archive-x/old.jsonl"
    assert [h["path"] for h in ix.search("g7e", cold=True)] == ["traces/codex/a.jsonl"]  # old copy tombstoned
    # a rebuild without --cold keeps the manifest's list
    assert build_index(st, st, jobs=1, work=work)["cold_gens"] == 1


def test_replace_tail_after_sharded_merge(tmp_path, monkeypatch):
    import sys
    module = sys.modules[IndexSet.__module__]
    monkeypatch.setattr(module, "SHARD_MIN", 1)
    st, work = mk(tmp_path)
    build_index(st, jobs=1, work=work)
    paths = [f"repos/{i}.md" for i in range(4)]
    for i, path in enumerate(paths):
        st.put([(path, f"finchmarker{i} sample".encode(), {})])
        update_index(st, jobs=1, work=work)
    assert merge_deltas(st, jobs=2, work=work)["gens_after"] == 3
    st.sync()
    first = IndexSet.open(st).man["gens"][1]
    assert set(module._load_state(st, first)) == set(paths)
    st.put([("repos/new.md", b"sparrow", {})])
    update_index(st, jobs=2, work=work, small=2)
    st.sync()
    ix = IndexSet.open(st)
    assert ix.man["gens"][1] == first
    expected = {p for p in paths if p > first["hi"]} | {"repos/new.md"}
    assert set(module._load_state(st, ix.man["gens"][2])) == expected
    assert ix.search("sparrow")[0]["path"] == "repos/new.md"
    for i, path in enumerate(paths):
        assert ix.search(f"finchmarker{i}")[0]["path"] == path
    assert update_index(st, jobs=2, work=work, small=2)["mode"] == "noop"


def test_replace_tail_cli(monkeypatch, tmp_path, capsys):
    import importlib
    package = IndexSet.__module__.rsplit(".", 1)[0]
    cli = importlib.import_module(package + ".cli")
    st, work = mk(tmp_path)
    monkeypatch.setattr(importlib.import_module(package + ".store"), "open_store", lambda path: st)
    build_index(st, jobs=1, work=work)
    capsys.readouterr()
    for i in range(3):
        st.put([(f"repos/{i}.md", b"sparrow", {})])
        assert cli.main(["--store", "local", "index", "update", "--small", "2", "--work", work]) == 0
        assert json.loads(capsys.readouterr().out)["gens"] == min(i + 2, 3)


def test_replace_tail_before_publish(tmp_path, monkeypatch):
    import inspect
    import sys
    assert inspect.signature(update_index).parameters["jobs"].default == 2
    module = sys.modules[IndexSet.__module__]
    build = module._run_build
    def one(spec, cache, rows, jobs, *args):
        assert jobs == 1
        return build(spec, cache, rows, jobs, *args)

    st, work = mk(tmp_path)
    build_index(st, st, jobs=2, work=work)
    monkeypatch.setattr(module, "_run_build", one)
    def update():
        result = update_index(st, jobs=8, work=work, small=2)
        st.sync()
        ix = IndexSet.open(st)
        assert result["gens"] == len(ix.man["gens"]) <= 4
        return ix

    st.put([("repos/first.md", b"zebra", {})])
    first = update().man["gens"]
    assert len(first) == 3
    st.put([("repos/x/README.md", b"otter", {}), ("repos/second.md", b"orca", {})])
    ix = update()
    assert len(ix.man["gens"]) == 4 and ix.man["gens"][:3] == first
    assert merge_deltas(st, work=work, small=2) == {"mode": "noop", "deltas": 2}
    st.delete(["repos/first.md", "repos/second.md"])
    st.put([("repos/third.md", b"finch", {})])
    ix = update()
    assert ix.man["gens"][:3] == first
    for q in ("zebra", "orca", "tenpct"):
        assert ix.search(q, prefix="repos/") == [], (q, ix.man["gens"][-1]["dead"])
    assert ix.search("otter") and ix.search("finch")
    st.put([("repos/fourth.md", b"crow", {})])
    ix = update()
    assert ix.man["gens"][:3] == first
    assert merge_deltas(st, work=work, small=2)["mode"] == "merged"
    st.sync()
    assert len(IndexSet.open(st).man["gens"]) == 3
    assert update_index(st, work=work, small=2)["mode"] == "noop"
def test_replace_tail_three_deltas_and_empty_tail(tmp_path):
    st, work = mk(tmp_path)
    build_index(st, jobs=1, work=work)
    for word in ("river", "lake", "sea"):
        st.put([("repos/water.md", word.encode(), {})])
        update_index(st, jobs=1, work=work)
    assert merge_deltas(st, work=work, small=2)["mode"] == "merged-tail"
    st.delete(["repos/water.md"])
    update_index(st, work=work, small=2)
    st.sync()
    assert IndexSet.open(st).man["gens"][-1]["files"] == 0
    assert merge_deltas(st, jobs=1, work=work, small=0)["mode"] == "merged"


def test_tiered_merge_folds_only_the_tail(tmp_path):
    st, work = mk(tmp_path)
    build_index(st, st, jobs=1, work=work)
    for i, w in enumerate(["zebra", "okapi", "quagga", "tapir"]):
        st.put([(f"traces/codex/n{i}.jsonl", json.dumps({"content": f"note about {w}"}).encode() + b"\n", {})])
        update_index(st, st, jobs=4, work=work)
    st.sync(); assert len(IndexSet.open(st).man["gens"]) == 5           # small updates: one generation each
    first = IndexSet.open(st).man["gens"][1]["key"]
    r = merge_deltas(st, st, jobs=2, work=work, min_deltas=3, small=1000)
    assert r["mode"] == "merged-tail" and r["folded"] == 3
    st.sync(); ix = IndexSet.open(st)
    assert [g["kind"] for g in ix.man["gens"]] == ["base", "delta", "delta"] and ix.man["gens"][1]["key"] == first
    for i, w in enumerate(["zebra", "okapi", "quagga", "tapir"]):
        assert ix.search(w)[0]["path"] == f"traces/codex/n{i}.jsonl"
    assert merge_deltas(st, st, jobs=2, work=work, min_deltas=3, small=1000)["mode"] == "noop"
    # a tail over `small` files folds every delta
    st.put([("traces/codex/n0.jsonl", json.dumps({"content": "note about rhino"}).encode() + b"\n", {})])
    update_index(st, st, jobs=1, work=work)
    assert merge_deltas(st, st, jobs=2, work=work, min_deltas=3, small=1)["mode"] == "merged"
    st.sync(); ix = IndexSet.open(st)
    assert len(ix.man["gens"]) == 2 and ix.search("rhino")[0]["path"] == "traces/codex/n0.jsonl"
    assert ix.search("zebra") == []                                      # superseded copy stays hidden
    assert update_index(st, st, jobs=1, work=work)["mode"] == "noop"


def test_sharded_first_fold_empty():
    from inspect import getmodule
    size = getmodule(merge_deltas)._first_fold_size([])
    assert size == 0


@pytest.mark.parametrize("flag", ["1", "0", None])
def test_tiered_parallel_fold_survives_updates(tmp_path, monkeypatch, flag):
    import sys
    module = sys.modules[IndexSet.__module__]
    monkeypatch.setattr(module, "SHARD_MIN", 1)
    if flag is None:
        monkeypatch.delenv("MERGE_PARALLEL", raising=False)
    else:
        monkeypatch.setenv("MERGE_PARALLEL", flag)
    st, work = mk(tmp_path)
    bases = 2 if flag == "1" else 1
    assert build_index(st, jobs=1, hot_gens=bases, work=work)["gens"] == bases
    assert merge_deltas(st, work=work, min_deltas=0, small=2) == {"mode": "noop", "deltas": 0}
    for i in range(5):
        st.put([(f"repos/{i}.md", f"falconmarker{i} text".encode(), {})])
        update_index(st, jobs=1, work=work)
    count = 2 if flag == "1" else 1
    assert merge_deltas(st, jobs=2, work=work, small=2)["gens_after"] == bases + count
    st.sync()
    first = IndexSet.open(st).man["gens"][bases:]
    assert module._first_fold_size(first) == count
    assert all(g["key"].startswith(module.PREFIX_KEY + "g-mt") == (flag == "1") for g in first)
    assert merge_deltas(st, jobs=2, work=work, small=2)["mode"] == "noop"
    monkeypatch.delenv("MERGE_PARALLEL", raising=False)
    for i, key in enumerate(("0", "4"), 1):
        st.put([(f"repos/{key}.md", f"merlinmarker{key}".encode(), {})])
        assert update_index(st, jobs=2, work=work, small=2)["new_or_changed"] == i
        assert merge_deltas(st, jobs=2, work=work, small=2)["mode"] == "noop"
        st.sync()
        ix = IndexSet.open(st)
        assert ix.man["gens"][bases:-1] == first
        assert len(ix.man["gens"]) == bases + 1 + count
        assert ix.search(f"merlinmarker{key}")[0]["path"] == f"repos/{key}.md"
        assert not ix.search(f"falconmarker{key}")
        assert ix.search("falconmarker2")[0]["path"] == "repos/2.md"


@pytest.mark.parametrize("tags,small,keep", [
    (["mt1", "mt1", "mt1"], 2, None),
    (["mt9", "mt9", "d2"], 1, None),
    (["mt1", "mt10", "d2"], 2, 1),
    (["mt1", "mt1", "mt1"], 0, 0),
    (["mt1", "mt2", "mt2", "d3"], 3, 1),
    (["mt1", "d2", "mt1"], 2, 1),
    (["mt1", "mt1", "d2"], 1, None),
    (["mt1", "mt1", "mt2", "d3"], 2, 2),
    (["mt1", "mt1", "mt1", "d2", "d3"], 2, 3),
    (["mt1", "mt1", "d2", "d3"], 1, 0),
    (["mt1", "mt1", "d2"], 0, 0),
    (["d1", "d1", "d2"], 2, 1),
    (["mt1", "mt1"], 2, None),
    (["m1", "m1", "d2"], 2, 1),
    (["mt1", "d2"], 1, None),
    (["mt1", "d2"], 0, 0),
])
def test_sharded_first_fold(tmp_path, monkeypatch, tags, small, keep):
    from inspect import getmodule
    from unittest.mock import Mock
    ix = getmodule(merge_deltas)
    st = Mock(dir=str(tmp_path))
    gens = [dict(kind="base", key="base")]
    for i, tag in enumerate(tags):
        gens.append(dict(kind="delta", files=5 if tags == ["mt1"] * 3 else 1, key=f"{ix.PREFIX_KEY}g-{tag}-{i}.sqlite", dead=[str(i)]))
    man = dict(gens=gens, scope=[""], catalog_digest="digest")
    monkeypatch.setattr(ix, "_load_manifest", lambda dst: man)
    for gen in gens:
        gen["lo"] = gen["hi"] = gen["key"]
    load = Mock(side_effect=lambda dst, g: {g["key"]: "sha"})
    monkeypatch.setattr(ix, "_load_state", load)
    monkeypatch.setattr(ix, "catalog_rows", lambda *a: [(g["key"], "sha") for g in gens])
    monkeypatch.setattr(ix, "_run_build", Mock(return_value=[{}]))
    publish = Mock(return_value=dict(gens=[]))
    monkeypatch.setattr(ix, "_publish", publish)
    monkeypatch.setenv("MERGE_PARALLEL", "1")
    monkeypatch.setattr(ix.time, "time_ns", lambda: 123456789)
    result = merge_deltas(st, work=str(tmp_path), small=small)
    if keep is None:
        assert result == {"mode": "noop", "deltas": len(tags)}
        load.assert_not_called()
        publish.assert_not_called()
    else:
        assert result["mode"] == ("merged-tail" if keep else "merged")
        assert result["folded"] == len(tags) - keep
        args = publish.call_args.args
        assert ix._run_build.call_args.args[3] == (1 if keep else 2)
        assert (args[3] == "mt123456789") == bool(small and not keep)
        assert args[6]["gens"] == gens[:1 + keep]
        assert set(args[2]) == {g["key"] for g in gens[1 + keep:]}
        assert args[5] == [str(i) for i in range(keep, len(tags))]


def test_big_logs_index_head_and_tail_only(tmp_path, monkeypatch):
    import tracedb.index as I
    monkeypatch.setattr(I, "BIG_LOG", 1000)
    st = open_store(str(tmp_path / "s"), cache_dir=str(tmp_path / "c"))
    mid = b"".join(b"line %d filler text\n" % i for i in range(5000))
    body = b"startmarker boot\n" + mid + b"middlemarker here\n" + mid + b"endmarker done\n"
    st.put([("traces/r/vllm.log", body, {}), ("traces/r/notes.md", body, {})])
    build_index(st, st, jobs=1, work=str(tmp_path / "w")); st.sync(); ix = IndexSet.open(st)
    assert ix.search("startmarker", limit=5) and ix.search("endmarker", limit=5)
    assert [h["path"] for h in ix.search("middlemarker", limit=5)] == ["traces/r/notes.md"]   # .log: head+tail only


def test_bounded_rank_limit():
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(":memory:")) as c:
        c.executescript("""
            CREATE VIRTUAL TABLE chunks USING fts5(text, content='');
            CREATE TABLE files(id INTEGER PRIMARY KEY, path, first, last, note);
            CREATE TABLE cm(id INTEGER PRIMARY KEY, fid, off, rl);
            CREATE TABLE dups(orig, fid, off, rl);
            INSERT INTO files VALUES (1,'a',1,99,''),(2,'b',100,100,'');
            INSERT INTO dups VALUES (99,2,88,4);
        """)
        for i in range(1, 101):
            text = "finch " * (5 if i == 99 else 1) + "ash"
            c.execute("INSERT INTO chunks(rowid,text) VALUES (?,?)", (i, text))
            c.execute("INSERT INTO cm VALUES (?,?,?,4)", (i, 1 if i < 100 else 2, i))
        ix = IndexSet({}, None, None)
        ix._conns["test"] = (c, None)
        ref = c.execute("SELECT rowid,rank FROM chunks WHERE chunks MATCH 'finch' ORDER BY rank LIMIT 3").fetchall()
        assert [i for i, _ in ref] == [99, 1, 2]
        sql = []
        c.set_trace_callback(sql.append)
        hits = ix._gen_hits({"key": "test"}, "finch", "", 3)
        assert hits == [(score, "a", i, 4, "") for i, score in ref] + [(ref[0][1], "b", 88, 4, "")]
        hits = ix._gen_hits({"key": "test"}, "finch", "b", 1)
        assert hits == [(ref[1][1], "b", 100, 4, ""), (ref[0][1], "b", 88, 4, "")]
        queries = [s for s in sql if s.startswith("SELECT rowid, rank FROM chunks")]
        assert len(queries) == 3
        assert all("ORDER BY +rank LIMIT" in s for s in queries)


@pytest.mark.parametrize("fail", [False, True])
def test_compact_shard_replaces_once_without_copyback(tmp_path, monkeypatch, fail):
    import sqlite3
    from pathlib import Path

    st, _ = mk(tmp_path)
    work = tmp_path / "author's work"
    real_connect, real_replace = sqlite3.connect, os.replace
    commands, moves, writers = [], [], []

    def connect(*args, **kwargs):
        db = real_connect(*args, **kwargs)
        def trace(sql):
            if sql.upper().startswith("VACUUM"):
                commands.append(sql)
                writers.append(db)
        db.set_trace_callback(trace)
        return db

    def replace(src, dst):
        if Path(dst).parent == work and Path(dst).suffix == ".sqlite":
            assert Path(src).parent.parent == work
            assert Path(src).is_file() and Path(dst).is_file()
            assert len(writers) == 1
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                writers[0].execute("SELECT 1")
            moves.append(Path(src))
            if fail:
                raise OSError("simulated rename failure")
        return real_replace(src, dst)

    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setattr(os, "replace", replace)
    if fail:
        with pytest.raises(OSError, match="simulated rename failure"):
            build_index(st, st, jobs=1, work=str(work))
        assert not st.locate("index/v3/MANIFEST.json")
    else:
        build_index(st, st, jobs=1, work=str(work))
        st.sync()
        assert IndexSet.open(st).search("nccl")[0]["path"] == "traces/codex/b.jsonl"
    assert len(commands) == 1 and commands[0].startswith("VACUUM INTO ")
    assert len(moves) == 1 and not moves[0].parent.exists()
    with pytest.raises(sqlite3.ProgrammingError):
        writers[0].execute("SELECT 1")


def test_compact_shard_closes_writer_on_vacuum_failure(tmp_path):
    import sqlite3
    from inspect import getmodule

    work = tmp_path / "build"
    work.mkdir()
    path = work / "shard.sqlite"
    writer = getmodule(merge_deltas).GenWriter(str(path))
    denied = []

    def authorize(action, target, *args):
        if action == sqlite3.SQLITE_ATTACH:
            denied.append(target)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    writer.c.set_authorizer(authorize)
    with pytest.raises(sqlite3.DatabaseError):
        writer.close({})
    assert len(denied) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        writer.c.execute("SELECT 1")
    assert list(work.iterdir()) == [path]


@pytest.mark.parametrize("flag,indexed,cover", [
    ("1", True, True), ("1", False, False), (None, True, False),
    ("0", True, False), ("01", True, False), (" 1", True, False), ("1 ", True, False),
])
def test_catalog_digest_cover(tmp_path, monkeypatch, flag, indexed, cover):
    import sqlite3
    from inspect import getmodule
    from types import SimpleNamespace
    ix = getmodule(update_index)
    path = tmp_path / "catalog.sqlite"
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE entries(path TEXT PRIMARY KEY,sha TEXT) WITHOUT ROWID")
        db.execute("CREATE INDEX entries_sha_old ON entries(sha)")
        if indexed:
            db.execute("CREATE INDEX entries_sha ON entries(sha)")
        db.executemany("INSERT INTO entries VALUES (?,?)", [
            ("z", "a"), ("a", "z"), ("b", "a"), ("", "d"),
            (chr(0x10ffff), "q"), (ix.PREFIX_KEY + "manifest", "x")])
        db.commit()
    finally:
        db.close()
    if flag is None:
        monkeypatch.delenv("INDEX_DIGEST_COVER", raising=False)
    else:
        monkeypatch.setenv("INDEX_DIGEST_COVER", flag)
    statements = []
    connect = sqlite3.connect

    def record(*args, **kwargs):
        reader = connect(*args, **kwargs)
        reader.set_trace_callback(statements.append)
        return reader

    monkeypatch.setattr(sqlite3, "connect", record)
    expected = ix.digest([("", "d"), ("a", "z"), ("b", "a"), ("z", "a")])
    assert ix.catalog_digest(SimpleNamespace(dir=tmp_path)) == (expected, 4)
    assert ("PRAGMA temp_store=MEMORY" in statements) is cover
    assert any("INDEXED BY entries_sha " in sql for sql in statements) is cover
    assert ("PRAGMA index_list(entries)" in statements) is (flag == "1")


def test_search_exact_first_with_prefix_fallback(tmp_path, monkeypatch):
    from inspect import getmodule
    ixmod = getmodule(update_index)
    assert ixmod._q("alpha beta") == '"alpha" "beta"*'
    assert ixmod._q("alpha beta", exact=True) == '"alpha" "beta"'
    assert ixmod._q('"alpha" "beta"*', exact=True) == '"alpha" "beta"*'
    assert ixmod._or_q("alpha beta") == '"alpha" OR "beta"*'
    assert ixmod._or_q("alpha beta", exact=True) == '"alpha" OR "beta"'

    st = open_store(str(tmp_path / "store"), cache_dir=str(tmp_path / "cache"))
    st.put([
        ("docs/exact.md", b"alpha quant notes\n", {}),
        ("docs/pref.md", b"alpha quantization guide\n", {}),
        ("other/only_exact.md", b"zebra quant notes\n", {}),
        ("sub/only_pref.md", b"zebra quantization guide\n", {}),
    ])
    build_index(st, st, jobs=1, work=str(tmp_path / "work"))
    st.sync()
    ix = IndexSet.open(st)

    seen = []
    orig_collect = ix._collect
    def spy_collect(gens, q, prefix, pool, drop=()):
        seen.append(q)
        return orig_collect(gens, q, prefix, pool, drop)
    monkeypatch.setattr(ix, "_collect", spy_collect)

    # Exact AND hit skips trailing '*' prefix scan.
    r = ix.search("alpha quant", limit=1, snippets=False)
    assert [h["path"] for h in r] == ["docs/exact.md"]
    assert seen == ['"alpha" "quant"']

    # No exact AND hit falls back to trailing '*' prefix scan; OR stage fills remaining slots with exact OR first.
    seen.clear()
    r = ix.search("alpha quanti", limit=5, snippets=False)
    assert [h["path"] for h in r] == ["docs/pref.md", "docs/exact.md"]
    assert seen == ['"alpha" "quanti"', '"alpha" "quanti"*', '"alpha" OR "quanti"']

    # Prefix filter eliminating the only exact hit still falls back to prefix scan.
    seen.clear()
    r = ix.search("zebra quant", prefix="sub/", limit=5, snippets=False)
    assert [h["path"] for h in r] == ["sub/only_pref.md"]
    assert seen == [
        '"zebra" "quant"',
        '"zebra" "quant"*',
        '"zebra" OR "quant"',
    ]

    # Explicit FTS5 syntax (including zero-hit queries) and empty-term queries run once with no prefix fallback.
    seen.clear()
    r = ix.search('"alpha" "quant"*', limit=5, snippets=False)
    assert {h["path"] for h in r} == {"docs/exact.md", "docs/pref.md"}
    assert seen == ['"alpha" "quant"*']

    seen.clear()
    assert ix.search('"nomatch"*', limit=5, snippets=False) == []
    assert seen == ['"nomatch"*']

    seen.clear()
    assert ix.search("---", limit=5, snippets=False) == []
    assert seen == ['""']

    # Direct _collect_stage check: empty prefix_q never triggers a second _collect on zero hits.
    seen.clear()
    gens = ix._gens_for("", False)
    assert ix._collect_stage(gens, '"nomatch"', "", "", 10) == []
    assert seen == ['"nomatch"']

    # Multi-term OR fallback tries exact OR before prefix OR, falling back only on zero exact OR hits.
    seen.clear()
    r = ix.search("missingword quant", limit=5, snippets=False)
    assert any(h["path"] == "docs/exact.md" for h in r)
    assert seen == [
        '"missingword" "quant"',
        '"missingword" "quant"*',
        '"missingword" OR "quant"',
    ]

    seen.clear()
    r = ix.search("missingword quanti", limit=5, snippets=False)
    assert {h["path"] for h in r} == {"docs/pref.md", "sub/only_pref.md"}
    assert seen == [
        '"missingword" "quanti"',
        '"missingword" "quanti"*',
        '"missingword" OR "quanti"',
        '"missingword" OR "quanti"*',
    ]

