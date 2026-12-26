import sys
import pytest
from tracedb.cli import main


def test_ctx_runs_the_site_provider(monkeypatch, capfd):
    monkeypatch.setenv("TRACEDB_CTX_CMD", f"{sys.executable} -c 'import sys; print(\"ctx:\", sys.argv[1:])'")
    assert main(["ctx", "team-a", "--json"]) == 0
    assert capfd.readouterr().out == "ctx: ['team-a', '--json']\n"


def test_ctx_without_provider_answers_as_ask(monkeypatch, capfd):
    monkeypatch.delenv("TRACEDB_CTX_CMD", raising=False); monkeypatch.delenv("TRACEDB_ASK_HOST", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")  # no tracedb-ctx on PATH
    assert main(["--store", "", "ctx", "anything"]) == 1  # reached ask's store check
    assert capfd.readouterr().err == "set --store or TRACEDB_STORE\n"


def test_ctx_exact_modes(monkeypatch, capfd, tmp_path):
    import os
    import shutil
    provider = tmp_path / "provider"
    monkeypatch.setattr(shutil, "which", lambda name: str(provider))
    provider.write_text(f"#!{sys.executable}\nimport sys\nprint(sys.argv[1:])\nsys.exit(3)\n")
    provider.chmod(0o700)
    monkeypatch.setattr(os, "environ", {})
    assert main(["ctx", "--status", "red", "blue", "--json"]) == 3
    assert capfd.readouterr().out == "['--status', 'red', 'blue', '--json']\n"
    assert main(["ctx", "seat-a", "--seat-status"]) == 3
    assert capfd.readouterr().out == "['--seat-status', 'seat-a']\n"


def test_ctx_modes_exclusive():
    import pytest
    with pytest.raises(SystemExit) as exc:
        main(["ctx", "--status", "--seat-status", "name"])
    assert exc.value.code == 2


def test_ctx_status_no_search_or_remote(monkeypatch, capfd):
    import os
    import subprocess
    import pytest

    class Site(dict):
        def get(self, key, default=None):
            if key.endswith("_HOST"):
                return "remote"
            return super().get(key, default)

    monkeypatch.setattr(os, "environ", Site(PATH="/nonexistent"))
    monkeypatch.setattr(subprocess, "call", lambda *args: pytest.fail("unexpected remote"))
    for flag in ("--seat-status", "--status"):
        assert main(["--store", "", "ctx", flag, "red"]) == 2
        assert capfd.readouterr().err == "ctx status requires a local provider\n"


def test_ctx_status_help(capfd):
    import pytest
    with pytest.raises(SystemExit) as exc:
        main(["ctx", "--help"])
    assert exc.value.code == 0
    text = " ".join(capfd.readouterr().out.split())
    assert "--status exact lane status from the local site provider" in text
    assert "--seat-status exact seat status from the local site provider" in text


def _gm_store(tmp_path, monkeypatch, files):
    """a local store holding files under t/run1/; returns its path"""
    import os
    src = tmp_path / "src"
    for n, data in files.items():
        (src / n).parent.mkdir(parents=True, exist_ok=True)
        (src / n).write_bytes(data)
    root = str(tmp_path / "store")
    assert main(["--store", root, "put", str(src), "--prefix", "t/run1/"]) == 0
    assert os.path.isdir(root)
    return root


def _gm_lines(out):
    import json
    return [json.loads(l) for l in out.splitlines() if l.strip()]


def test_get_many_writes_every_name_like_get(tmp_path, monkeypatch, capfd):
    files = {"a.json": b'{"k": 1}\n', "b.log": b"x" * 300_000, "sub/c.txt": b"", "d.bin": bytes(range(256)) * 9}
    root = _gm_store(tmp_path, monkeypatch, files)
    capfd.readouterr()
    dest = tmp_path / "out"
    names = ["b.log", "a.json", "sub/c.txt", "d.bin", "a.json"]
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "--", *names]) == 0
    got = _gm_lines(capfd.readouterr().out)
    assert got == [{"name": n, "bytes": len(files[n])} for n in ["b.log", "a.json", "sub/c.txt", "d.bin"]]
    for n, data in files.items():
        assert (dest / n).read_bytes() == data
    for n in ("a.json", "b.log"):                          # the same bytes `get` prints
        assert main(["--store", root, "get", "--max-bytes", str(10 ** 7), "t/run1/" + n]) == 0
        assert capfd.readouterr().out.encode() == files[n]
    assert sorted(p.name for p in dest.iterdir()) == ["a.json", "b.log", "d.bin", "sub"]  # no temp file left


def test_get_many_fails_only_the_bad_names(tmp_path, monkeypatch, capfd):
    files = {"ok.json": b"1\n", "big.log": b"y" * 5000}
    root = _gm_store(tmp_path, monkeypatch, files)
    capfd.readouterr()
    dest = tmp_path / "out"
    names = ["ok.json", "gone.json", "big.log", "../escape", "/abs", "a//b", "./ok.json", ""]
    rc = main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "--max-bytes", "4999", "--",
               *names])
    assert rc == 1
    got = {d["name"]: d for d in _gm_lines(capfd.readouterr().out)}
    assert got["ok.json"] == {"name": "ok.json", "bytes": 2}
    assert got["gone.json"]["error"] == "not found"
    assert got["big.log"]["error"] == "5000 bytes over budget 4999"
    for n in ("../escape", "a//b", "./ok.json"):
        assert got[n]["error"] == "empty, '.' or '..' segment"
    for n in ("/abs", ""):
        assert got[n]["error"] == "not a relative name"
    assert sorted(p.name for p in dest.iterdir()) == ["ok.json"]
    assert not (tmp_path / "escape").exists()
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "--max-bytes", "5000",
                 "big.log"]) == 0
    assert (dest / "big.log").read_bytes() == files["big.log"]


def test_get_many_reads_names_from_a_file_and_stdin(tmp_path, monkeypatch, capfd):
    import io
    import sys as _sys
    files = {"r1.json": b"r1", "r2.json": b"r2", "r3.json": b"r3"}
    root = _gm_store(tmp_path, monkeypatch, files)
    capfd.readouterr()
    lst = tmp_path / "names.txt"
    lst.write_text("r2.json\n\nr3.json\n")
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(tmp_path / "o1"), "--from", str(lst),
                 "r1.json"]) == 0
    assert [d["name"] for d in _gm_lines(capfd.readouterr().out)] == ["r1.json", "r2.json", "r3.json"]
    monkeypatch.setattr(_sys, "stdin", io.StringIO("r3.json\nr1.json\n"))
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(tmp_path / "o2"), "--from", "-"]) == 0
    assert [d["name"] for d in _gm_lines(capfd.readouterr().out)] == ["r3.json", "r1.json"]
    assert not _sys.stdin.closed                           # stdin belongs to the caller
    assert (tmp_path / "o2" / "r1.json").read_bytes() == b"r1"


def test_get_many_isolates_a_failed_batch(tmp_path, monkeypatch, capfd):
    import importlib
    store_mod = importlib.import_module(main.__module__.rpartition(".")[0] + ".store")
    files = {f"f{i}.json": f"v{i}".encode() for i in range(6)}
    root = _gm_store(tmp_path, monkeypatch, files)
    capfd.readouterr()
    real, calls = store_mod.Store.read_many, []

    def flaky(self, reqs, max_bytes=None, **kw):
        calls.append(len(reqs))
        if len(reqs) > 1 or reqs[0][0] == "t/run1/f3.json":
            raise store_mod.CorruptBlock("synthetic bad block")
        return real(self, reqs, max_bytes, **kw)
    monkeypatch.setattr(store_mod.Store, "read_many", flaky)
    dest = tmp_path / "out"
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), *files]) == 1
    got = {d["name"]: d for d in _gm_lines(capfd.readouterr().out)}
    assert calls[0] == 6                                   # one batch first, then one read per name
    assert got["f3.json"]["error"] == "CorruptBlock: synthetic bad block"
    for n, data in files.items():
        if n != "f3.json":
            assert got[n] == {"name": n, "bytes": len(data)} and (dest / n).read_bytes() == data
    assert not (dest / "f3.json").exists()


def test_get_many_refuses_a_symlink_out_of_dest(tmp_path, monkeypatch, capfd):
    root = _gm_store(tmp_path, monkeypatch, {"sub/x.json": b"x"})
    capfd.readouterr()
    dest, outside = tmp_path / "out", tmp_path / "outside"
    dest.mkdir(); outside.mkdir()
    (dest / "sub").symlink_to(outside)
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "sub/x.json"]) == 1
    got = _gm_lines(capfd.readouterr().out)
    assert got == [{"name": "sub/x.json", "error": "ValueError: resolves outside --dest"}]
    assert list(outside.iterdir()) == []


def test_get_many_writes_a_255_byte_basename(tmp_path, monkeypatch, capfd):
    name = "a" * 255
    root = _gm_store(tmp_path, monkeypatch, {name: b"long"})
    dest = tmp_path / "out"
    capfd.readouterr()
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), name]) == 0
    assert (dest / name).read_bytes() == b"long"
    assert [p.name for p in dest.iterdir()] == [name]


def test_get_many_failed_replace_leaves_no_temp(tmp_path, monkeypatch, capfd):
    root = _gm_store(tmp_path, monkeypatch, {"dir": b"bad", "ok": b"good"})
    dest = tmp_path / "out"
    (dest / "dir").mkdir(parents=True)
    capfd.readouterr()
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "dir", "ok"]) == 1
    got = _gm_lines(capfd.readouterr().out)
    assert [g["name"] for g in got] == ["dir", "ok"] and "error" in got[0] and got[1]["bytes"] == 4
    assert (dest / "ok").read_bytes() == b"good"
    assert sorted(p.name for p in dest.iterdir()) == ["dir", "ok"]


def test_get_many_reports_the_write_error_when_cleanup_fails(tmp_path, monkeypatch, capfd):
    import importlib
    import os as real_os
    cli_mod = importlib.import_module(main.__module__)

    class FailingOs:
        def __getattr__(self, k):
            return getattr(real_os, k)

        def replace(self, *a):
            raise OSError("replace failed")

        def unlink(self, *a):
            raise OSError("unlink failed")

    root = _gm_store(tmp_path, monkeypatch, {"x.json": b"x"})
    dest = tmp_path / "out"
    capfd.readouterr()
    monkeypatch.setattr(cli_mod, "os", FailingOs())
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "x.json"]) == 1
    assert _gm_lines(capfd.readouterr().out) == [{"name": "x.json", "error": "OSError: replace failed"}]


def test_bad_name_each_way_in_alone():
    import importlib
    bad = importlib.import_module(main.__module__)._bad_name
    for n in ("", "a\0b", "/abs"):
        assert bad(n) == "not a relative name", n
    for n in ("a//b", "a/", "./a", "a/./b", "../a", "a/../b", ".."):
        assert bad(n) == "empty, '.' or '..' segment", n
    for n in ("a", "a/b.json", ".hidden", "a/..b", "...", "b./c"):
        assert bad(n) is None, n


@pytest.mark.parametrize("bad", ["x\udcff.json", "a\x00b", "/etc/x", "../x", "a/./b", "a//b", "a/"])
def test_get_many_refuses_a_bad_name_and_writes_the_rest(tmp_path, monkeypatch, capfd, bad):
    root = _gm_store(tmp_path, monkeypatch, {"a.json": b"A", "b.json": b"BB"})
    capfd.readouterr()
    dest = tmp_path / "out"
    rc = main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "--", "a.json", bad, "b.json"])
    assert rc == 1
    got = _gm_lines(capfd.readouterr().out)
    assert [d["name"] for d in got] == ["a.json", bad, "b.json"]
    assert "error" in got[1] and "bytes" not in got[1]
    assert (dest / "a.json").read_bytes() == b"A" and (dest / "b.json").read_bytes() == b"BB"


def test_get_many_from_file_not_utf8_fails_only_that_line(tmp_path, monkeypatch, capfd):
    root = _gm_store(tmp_path, monkeypatch, {"a.json": b"A", "b.json": b"BB"})
    capfd.readouterr()
    lst = tmp_path / "l.txt"
    lst.write_bytes(b"a.json\n\xff\xfe.json\nb.json\n")
    dest = tmp_path / "out"
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "--from", str(lst)]) == 1
    got = _gm_lines(capfd.readouterr().out)
    assert [d.get("bytes") for d in got] == [1, None, 2]
    assert got[1]["error"] == "not valid UTF-8"
    assert (dest / "b.json").read_bytes() == b"BB"


@pytest.mark.parametrize("kind", ["file", "nul_dest", "nul_prefix", "surrogate_prefix", "missing_from"])
def test_get_many_bad_arguments_exit_2_without_writing(tmp_path, monkeypatch, capfd, kind):
    root = _gm_store(tmp_path, monkeypatch, {"a.json": b"A"})
    capfd.readouterr()
    dest, prefix, extra = str(tmp_path / "out"), "t/run1/", []
    if kind == "file":
        (tmp_path / "f").write_bytes(b"keep")
        dest = str(tmp_path / "f")
    elif kind == "nul_dest":
        dest = str(tmp_path / "o\x00x")
    elif kind == "nul_prefix":
        prefix = "t/run1/\x00"
    elif kind == "surrogate_prefix":
        prefix = "t/run1/\udcff"
    else:
        extra = ["--from", str(tmp_path / "no-such-list")]
    rc = main(["--store", root, "get-many", "--prefix", prefix, "--dest", dest, *extra, "a.json"])
    assert rc == 2
    cap = capfd.readouterr()
    assert cap.out == "" and cap.err.startswith("get-many: ")
    if kind.startswith("nul_"):
        assert cap.err == "get-many: ValueError: NUL in --prefix or --dest\n"
    assert not (tmp_path / "out").exists()
    if kind == "file":
        assert (tmp_path / "f").read_bytes() == b"keep"


def test_get_many_replaces_a_symlink_at_the_target_without_following_it(tmp_path, monkeypatch, capfd):
    root = _gm_store(tmp_path, monkeypatch, {"a.json": b"A"})
    capfd.readouterr()
    dest = tmp_path / "out"
    dest.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"untouched")
    (dest / "a.json").symlink_to(outside)
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "a.json"]) == 0
    assert not (dest / "a.json").is_symlink() and (dest / "a.json").read_bytes() == b"A"
    assert outside.read_bytes() == b"untouched"


def test_get_many_makes_no_directory_outside_dest_through_a_symlink(tmp_path, monkeypatch, capfd):
    root = _gm_store(tmp_path, monkeypatch, {"sub/deep/er/x.json": b"x", "b.json": b"B"})
    capfd.readouterr()
    dest, outside = tmp_path / "out", tmp_path / "outside"
    dest.mkdir()
    outside.mkdir()
    (dest / "sub").symlink_to(outside)
    args = ["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "sub/deep/er/x.json", "b.json"]
    assert main(args) == 1
    assert _gm_lines(capfd.readouterr().out)[0] == {"name": "sub/deep/er/x.json",
                                                     "error": "ValueError: resolves outside --dest"}
    assert list(outside.iterdir()) == []
    assert (dest / "b.json").read_bytes() == b"B"


def test_get_many_refuses_a_parent_swapped_for_a_symlink_while_it_is_made(tmp_path, monkeypatch, capfd):
    """The parent is checked again after it is made: a link put there in between must not take the write."""
    import os
    root = _gm_store(tmp_path, monkeypatch, {"a/b/x.json": b"x"})
    capfd.readouterr()
    dest, outside = tmp_path / "out", tmp_path / "outside"
    dest.mkdir()
    outside.mkdir()
    made = os.makedirs

    def makedirs_then_swap(path, *a, **k):
        made(path, *a, **k)
        if path == str(dest / "a" / "b"):
            os.rmdir(path)
            os.symlink(outside, path)

    monkeypatch.setattr(os, "makedirs", makedirs_then_swap)
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "a/b/x.json"]) == 1
    assert _gm_lines(capfd.readouterr().out) == [{"name": "a/b/x.json", "error": "ValueError: resolves outside --dest"}]
    assert list(outside.iterdir()) == []


def test_get_many_a_failed_lookup_fails_only_its_name(tmp_path):
    import io
    from contextlib import redirect_stdout
    from types import SimpleNamespace

    class St:  # a catalog whose row for one name cannot be read
        def sync_if_stale(self):
            return None

        def locate(self, path):
            if path.endswith("a.json"):
                raise RuntimeError("catalog row unreadable")
            return {"path": path, "size": 2}

        def read_many(self, keys, max_bytes):
            return {k: b"BB" for k in keys}

    get_many = main.__globals__["_get_many"]  # the module `main` lives in
    dest = tmp_path / "out"
    a = SimpleNamespace(names=["a.json", "b.json"], from_file=None, prefix="t/run1/", dest=str(dest), max_bytes=None)
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert get_many(St(), a) == 1
    got = _gm_lines(buf.getvalue())
    assert got == [{"name": "a.json", "error": "RuntimeError: catalog row unreadable"}, {"name": "b.json", "bytes": 2}]
    assert (dest / "b.json").read_bytes() == b"BB" and not (dest / "a.json").exists()


# GT for l.177770 by mgate8: kill the get-many survivors that can change a written file or rc.
def _gm_fake(sync, sizes, calls):
    class Loop(BaseException):
        pass

    class St:
        def sync_if_stale(self):
            return sync

        def locate(self, path):
            return {"path": path, "size": sizes.get(path, 5)} if path in sizes else None

        def read_many(self, keys, max_bytes):
            calls.append([k[0] for k in keys])
            if not keys:
                raise Loop("empty batch: the chunk loop did not move")
            return {k: b"STALE" for k in keys}

        def read(self, path, start=0, end=None, max_bytes=None):
            calls.append(("read", path))
            return b"PLAIN"
    return St()


def _gm_run(st, names, dest, max_bytes=None):
    import io
    from contextlib import redirect_stdout
    from types import SimpleNamespace
    get_many = main.__globals__["_get_many"]
    a = SimpleNamespace(names=names, from_file=None, prefix="facts/", dest=str(dest), max_bytes=max_bytes)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = get_many(st, a)
    return rc, _gm_lines(buf.getvalue())


@pytest.mark.parametrize("sync,busy", [({"behind": 2}, True), ({"behind": 0}, False), (None, False),
                                       ({"segments": 1, "new": 0}, False)])
def test_get_many_manifest_busy_marker_only_when_behind(tmp_path, monkeypatch, sync, busy):
    """`get` answers facts/_manifest.json from the busy marker while the catalog is behind: get-many must too,
    and only for that name, with the full-file arguments `get` would pass."""
    seen = []

    def marker(st, a):
        seen.append((st, a.path, a.start, a.end, a.head, a.tail, a.max_bytes))
        return b"FRESH"
    monkeypatch.setitem(main.__globals__, "_busy_marker", marker)
    calls = []
    st = _gm_fake(sync, {"facts/_manifest.json": 5, "facts/x.json": 5}, calls)
    rc, got = _gm_run(st, ["_manifest.json", "x.json"], tmp_path / "out")
    assert rc == 0 and got == [{"name": "_manifest.json", "bytes": 5}, {"name": "x.json", "bytes": 5}]
    assert (tmp_path / "out" / "x.json").read_bytes() == b"STALE"
    assert all("facts/_manifest.json" not in c for c in calls if isinstance(c, list))
    if busy:
        assert (tmp_path / "out" / "_manifest.json").read_bytes() == b"FRESH"
        assert len(seen) == 1 and seen[0][0] is st and seen[0][1:6] == ("facts/_manifest.json", 0, None, None, None)
        assert seen[0][6] < 0
    else:
        assert (tmp_path / "out" / "_manifest.json").read_bytes() == b"PLAIN" and not seen
        assert ("read", "facts/_manifest.json") in calls


def test_get_many_one_entry_over_the_chunk_cap_is_still_read(tmp_path):
    calls = []
    st = _gm_fake(None, {"facts/big.bin": 70 << 20, "facts/s.json": 5}, calls)
    rc, got = _gm_run(st, ["big.bin", "s.json"], tmp_path / "out", max_bytes=-1)
    assert rc == 0 and got == [{"name": "big.bin", "bytes": 5}, {"name": "s.json", "bytes": 5}]


@pytest.mark.parametrize("max_bytes,over", [(0, {"a.json"}), (-1, set()), (4, {"a.json"}), (5, set())])
def test_get_many_per_file_budget_edges(tmp_path, monkeypatch, capfd, max_bytes, over):
    root = _gm_store(tmp_path, monkeypatch, {"a.json": b"AAAAA", "e.txt": b""})
    capfd.readouterr()
    dest = tmp_path / "out"
    rc = main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "--max-bytes", str(max_bytes),
               "a.json", "e.txt"])
    got = _gm_lines(capfd.readouterr().out)
    assert rc == (1 if over else 0)
    if over:
        assert got[0] == {"name": "a.json", "error": f"5 bytes over budget {max_bytes}"} and not (dest / "a.json").exists()
    else:
        assert got[0] == {"name": "a.json", "bytes": 5} and (dest / "a.json").read_bytes() == b"AAAAA"
    assert got[1] == {"name": "e.txt", "bytes": 0} and (dest / "e.txt").read_bytes() == b""


def test_get_many_relative_dest(tmp_path, monkeypatch, capfd):
    root = _gm_store(tmp_path, monkeypatch, {"s/a.json": b"A"})
    capfd.readouterr()
    monkeypatch.chdir(tmp_path)
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", "rel", "s/a.json"]) == 0
    assert _gm_lines(capfd.readouterr().out) == [{"name": "s/a.json", "bytes": 1}]
    assert (tmp_path / "rel" / "s" / "a.json").read_bytes() == b"A"


def test_get_many_refuses_a_symlink_to_a_dir_that_sorts_before_dest(tmp_path, monkeypatch, capfd):
    root = _gm_store(tmp_path, monkeypatch, {"sub/x.json": b"x"})
    capfd.readouterr()
    dest, outside = tmp_path / "zz", tmp_path / "aa"
    dest.mkdir(); outside.mkdir()
    (dest / "sub").symlink_to(outside)
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "sub/x.json"]) == 1
    assert _gm_lines(capfd.readouterr().out) == [{"name": "sub/x.json", "error": "ValueError: resolves outside --dest"}]
    assert list(outside.iterdir()) == []


def test_get_many_refuses_a_parent_swapped_to_a_dir_that_sorts_before_it(tmp_path, monkeypatch, capfd):
    import os
    root = _gm_store(tmp_path, monkeypatch, {"a/b/x.json": b"x"})
    capfd.readouterr()
    dest, outside = tmp_path / "out", tmp_path / "a"
    dest.mkdir(); outside.mkdir()
    made = os.makedirs

    def makedirs_then_swap(path, *a, **k):
        made(path, *a, **k)
        if path == str(dest / "a" / "b"):
            os.rmdir(path)
            os.symlink(outside, path)
    monkeypatch.setattr(os, "makedirs", makedirs_then_swap)
    assert main(["--store", root, "get-many", "--prefix", "t/run1/", "--dest", str(dest), "a/b/x.json"]) == 1
    assert _gm_lines(capfd.readouterr().out) == [{"name": "a/b/x.json", "error": "ValueError: resolves outside --dest"}]
    assert list(outside.iterdir()) == []


def test_get_many_needs_dest(tmp_path, capfd):
    with pytest.raises(SystemExit) as exc:
        main(["--store", str(tmp_path / "store"), "get-many", "a.json"])
    assert exc.value.code == 2 and "--dest" in capfd.readouterr().err


def test_get_many_failed_batch_reads_other_names_plainly_while_behind(tmp_path, monkeypatch):
    """A failed batch is retried one name at a time: only the manifest takes the busy marker there, the rest
    are read plainly even while the catalog is behind."""
    monkeypatch.setitem(main.__globals__, "_busy_marker", lambda st, a: b"FRESH")
    calls = []
    st = _gm_fake({"behind": 3}, {"facts/_manifest.json": 5, "facts/x.json": 5}, calls)

    def boom(keys, max_bytes):
        calls.append([k[0] for k in keys])
        raise OSError("batch failed")
    st.read_many = boom
    rc, got = _gm_run(st, ["x.json", "_manifest.json"], tmp_path / "out")
    assert rc == 0 and got == [{"name": "x.json", "bytes": 5}, {"name": "_manifest.json", "bytes": 5}]
    assert (tmp_path / "out" / "x.json").read_bytes() == b"PLAIN"
    assert (tmp_path / "out" / "_manifest.json").read_bytes() == b"FRESH"
    assert ("read", "facts/x.json") in calls and ("read", "facts/_manifest.json") not in calls
