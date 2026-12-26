from tracedb import ask


def _units():
    return {"at": "", "seats": [], "units": [
        {"unit": "a.service", "result": "success"},
        {"unit": "b.service", "result": "failed"},
        {"output": "org-sync status", "action": "alert", "result": "already-sent"}]}


def test_stallwatch_rows_without_unit(monkeypatch):
    monkeypatch.setattr(ask, "_live_fetch", lambda: ({"stallwatch": _units()}, "local"))
    out = ask.live_summary(None)
    assert out["stallwatch"]["failed_units"] == ["b.service: failed", "org-sync status: already-sent"]


def test_broken_live_state_keeps_the_answer(monkeypatch):
    monkeypatch.setattr(ask, "_live_fetch", lambda: ({"stallwatch": {"units": "not-a-list-of-dicts"}}, "local"))
    r = {"question": "q", "query": "q", "timing": {"total": 0}, "hits": [],
         "live": {"error": "AttributeError: boom"}}
    assert "live state unavailable: AttributeError: boom" in ask.render(r)


def test_registry_replaces_the_manifest_list(monkeypatch):
    reg = {"meta": {"snapshot": ""}, "rows": [
        {"lane": "b", "priority": 1, "status": "active", "rsi": "x", "max_seats": 2, "live": ["b"], "status_age_h": 0.5,
         "status_head": "b: shipped   the thing"},
        {"lane": "a", "priority": 0, "status": "active", "rsi": "y", "max_seats": 3, "live": [], "status_age_h": 5.0, "stale": True},
        {"lane": "c", "priority": 0, "status": "done"}]}
    lanes = {"generated": "", "lanes": [{"lane": "old-manifest", "state": "idle"}]}
    monkeypatch.setattr(ask, "_live_fetch", lambda: ({"registry": reg, "lanes": lanes}, "local"))
    out = ask.live_summary(None)
    assert "lanes" not in out
    assert out["registry"]["lanes"] == ["a: P0 rsi=y 0/3 seats live, status 5.0 h old STALE",
                                        "b: P1 rsi=x 1/2 seats live, status 0.5 h old: b: shipped the thing"]
    r = {"question": "q", "query": "q", "timing": {"total": 0}, "hits": [], "live": out}
    assert "active lanes by priority (2 of 3 governed; live via local, age unknown):" in ask.render(r)


def test_setting_reads_the_env_file_when_the_process_lacks_it(tmp_path, monkeypatch):
    f = tmp_path / "env"
    f.write_text('export TRACEDB_OPS_HOST="ops-a"\nTRACEDB_OPS_LANES_DIR=/srv/lanes\n')
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(f))
    monkeypatch.delenv("TRACEDB_OPS_HOST", raising=False)
    monkeypatch.delenv("TRACEDB_OPS_LANES_DIR", raising=False)
    assert ask._setting("TRACEDB_OPS_HOST") == "ops-a"
    assert ask._setting("TRACEDB_OPS_LANES_DIR") == "/srv/lanes"
    monkeypatch.setenv("TRACEDB_OPS_HOST", "ops-b")
    assert ask._setting("TRACEDB_OPS_HOST") == "ops-b"
    assert ask._setting("TRACEDB_NOT_SET_ANYWHERE") == ""


def test_no_live_host_skips_ssh(monkeypatch):
    import subprocess
    monkeypatch.setattr(ask, "LIVE_HOST", "")
    monkeypatch.setattr(ask, "LIVE_DIR", "/srv/lanes")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran a command")))
    got, how = ask._live_fetch()
    assert got == {} and how == "no live host set (TRACEDB_OPS_HOST + TRACEDB_OPS_LANES_DIR)"


def test_live_fetch_uses_the_configured_host_and_dir(monkeypatch):
    import subprocess, types
    seen = {}

    def run(cmd, **k):
        seen["cmd"] = cmd
        return types.SimpleNamespace(stdout='@@lanes\n{"lanes": []}\n@@stallwatch\n{"units": []}\n')
    monkeypatch.setattr(ask, "LIVE_HOST", "ops-a")
    monkeypatch.setattr(ask, "LIVE_DIR", "/srv/my lanes")
    monkeypatch.setattr(subprocess, "run", run)
    got, how = ask._live_fetch()
    assert how == "ssh ops-a" and got == {"lanes": {"lanes": []}, "stallwatch": {"units": []}}
    assert seen["cmd"][:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "ops-a"]
    assert seen["cmd"][6].startswith("set -e; cd '/srv/my lanes'; ")
    assert "lanes.py --host ops-a --out" in seen["cmd"][6]


def test_live_sh_keeps_a_home_relative_dir_expandable():
    assert ask._live_sh("ops-a", "~/lanes x").startswith("set -e; cd ~/'lanes x'; ")


def test_a_host_that_is_not_a_plain_alias_is_dropped(tmp_path):
    import subprocess, sys
    for bad, want in (("-oProxyCommand=x", ""), ("a b", ""), ("", ""), ("ops-a.lan_1", "ops-a.lan_1")):
        env = {"TRACEDB_OPS_HOST": bad, "TRACEDB_ENV_FILE": str(tmp_path / "none"), "PATH": "/usr/bin:/bin"}
        r = subprocess.run([sys.executable, "-c", "from tracedb import ask; print(repr(ask.LIVE_HOST))"],
                           env=env, capture_output=True, text=True, check=True)
        assert r.stdout.strip() == repr(want)


def test_memory_push_refuses_an_option_like_host(tmp_path):
    import subprocess, pathlib
    sh = pathlib.Path(__file__).resolve().parents[1] / "tools/memory_push.sh"
    for bad in ("-oProxyCommand=x", ""):
        r = subprocess.run(["bash", str(sh)], env={"HOME": str(tmp_path), "TRACEDB_OPS_HOST": bad, "PATH": "/usr/bin:/bin"},
                           capture_output=True, text=True)
        assert r.returncode == 2 and "ssh host alias" in r.stderr


def test_registry_keeps_compact_overflow_in_priority_order(monkeypatch):
    monkeypatch.setattr(ask, "REGISTRY_ROWS", 1)
    rows = [{"lane": "b", "status": "active", "priority": 2, "rsi": "beta", "status_head": "long"},
            {"lane": "x", "status": "done", "priority": 0},
            {"lane": "z", "status": "active", "priority": 0, "rsi": "alpha", "max_seats": 2},
            {"lane": "q", "status": "active"},
            {"lane": "y", "status": "active", "priority": 10},
            {"lane": "a", "status": "active", "priority": 2, "rsi": "test"}]
    monkeypatch.setattr(ask, "_live_fetch", lambda: ({"registry": {"rows": rows}}, "local"))
    live = ask.live_summary(None)
    reg = live["registry"]
    assert reg["active"] == 5
    assert reg["lanes"] == ["z: P0 rsi=alpha 0/2 seats live, no status line",
                            "a: P2 rsi=test", "b: P2 rsi=beta", "y: P10 rsi=?", "q: P? rsi=?"]
    output = ask.render({"question": "q", "query": "q", "timing": {}, "hits": [], "live": live})
    assert "q: P? rsi=?" in output


def test_overlap_live_snapshot(monkeypatch):
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock
    started, ranked = threading.Event(), threading.Event()
    store = Mock()
    store.sync_if_stale.side_effect = OSError("no index")
    for name in ("facts_numbers", "facts_claims", "also", "_load_onto"):
        monkeypatch.setattr(ask, name, lambda *a: None)

    def fetch():
        started.set()
        assert ranked.wait(5)
        return {"stallwatch": _units()}, "local"

    def rank(part, *args):
        assert started.wait(5)
        ranked.set()
        return [], part

    def fallback(*args, **kwargs):
        assert ranked.is_set()
        raise OSError("missing")

    store.read.side_effect = fallback
    monkeypatch.setattr(ask, "_rank", rank)
    load = Mock(side_effect=fetch)
    monkeypatch.setattr(ask, "_live_fetch", load)
    ticks = iter([0, 1, 1, 1, 2, 3.4567, 6])
    monkeypatch.setattr(ask, "time", SimpleNamespace(time=lambda: next(ticks)))
    result = ask.ask(store, "Status?", page=False)
    load.assert_called_once_with()
    assert result["live"]["stallwatch"]["failed_units"] == ["b.service: failed", "org-sync status: already-sent"]
    assert result["timing"]["live"] == 1.46
    assert store.read.called


def test_overlap_live_opt_in_and_error(monkeypatch):
    from unittest.mock import Mock
    store = Mock()
    store.sync_if_stale.side_effect = OSError("no index")
    for name in ("facts_numbers", "facts_claims", "also", "_load_onto"):
        monkeypatch.setattr(ask, name, lambda *a: None)
    monkeypatch.setattr(ask, "_rank", lambda part, *args: ([{"id": "example"}], part))
    load = Mock(side_effect=ValueError("unavailable"))
    monkeypatch.setattr(ask, "_live_fetch", load)
    ordinary = ask.ask(store, "relive", page=False)
    load.assert_not_called()
    assert "live" not in ordinary and "live" not in ordinary["timing"]
    result = ask.ask(store, "now", page=False)
    assert result["live"] == {"error": "ValueError: unavailable"}
    assert result["hits"] == [{"id": "example"}]
    assert "live" in result["timing"]


def test_local_governed_registry_skips_manifest_builder(tmp_path, monkeypatch):
    import json, subprocess, types
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TRACEDB_ASK_LIVE", "1")
    monkeypatch.setattr(ask, "LIVE_HOST", "ops-a")
    monkeypatch.setattr(ask, "LIVE_DIR", str(tmp_path))
    monkeypatch.setattr(ask, "LIVE", {"lanes": "raw-lanes", **ask.LIVE})
    script = tmp_path / "lab/rsi-vis/lanes.py"
    registry = tmp_path / "rsi-vis-data/registry.json"
    watch = tmp_path / ".local/state/stallwatch/status.json"
    for path in (script, registry, watch):
        path.parent.mkdir(parents=True)
    script.touch()
    watch.write_text(json.dumps(_units()))
    reg = {"rows": [{"lane": "alpha", "status": "active", "priority": 1}]}
    registry.write_text(json.dumps(reg))
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        return types.SimpleNamespace(stdout='@@lanes\n{"lanes": []}\n')
    monkeypatch.setattr(subprocess, "run", run)
    got, how = ask._live_fetch()
    assert how == "local" and got == {"registry": reg, "stallwatch": _units()}
    assert calls == []
    reads = []
    store = types.SimpleNamespace(read=lambda path, **kw: reads.append(path) or "{}")
    result = ask.live_summary(store, (got, how))
    assert reads == [ask.LIVE["ec2"]]
    assert result["registry"]["source"] == "live via local"
    assert result["registry"]["active"] == 1 and "lanes" not in result
    registry.write_text('{"rows": [{"lane": "beta", "status": "done"}]}')
    assert ask.live_summary(None)["registry"]["active"] == 0
    assert calls == []
    for bad in ('{', 'null', '[]', '{"rows":[1]}', '{"rows":[{}]}',
                '{"rows":[{"lane":3}]}', '{"rows":[{"lane":"ok"},{"lane":""}]}', '{}', '{"rows": 1}', '{"rows": []}', '{"rows": [null]}', '{"rows": "bad"}'):
        registry.write_text(bad)
        assert ask._live_fetch() == ({"lanes": {"lanes": []}}, "local")
        assert calls.pop()[0] == "bash"
    registry.write_text(json.dumps(reg))
    watch.write_text("{")
    assert ask._live_fetch()[0] == {"lanes": {"lanes": []}}
    assert calls.pop()[0] == "bash"
    watch.write_text(json.dumps(_units()))
    from pathlib import Path
    watch.write_text("[]")
    assert ask._live_fetch()[0] == {"lanes": {"lanes": []}}
    assert calls.pop()[0] == "bash"
    watch.write_text(json.dumps(_units()))
    for unavailable in (registry, watch):
        with monkeypatch.context() as patch:
            patch.setattr(Path, "is_file", lambda path: path != unavailable)
            assert ask._live_fetch()[0] == {"lanes": {"lanes": []}}
            assert calls.pop()[0] == "bash"
    with monkeypatch.context() as patch:
        def denied(path):
            raise PermissionError(path)
        patch.setattr(Path, "read_bytes", denied)
        assert ask._live_fetch()[0] == {"lanes": {"lanes": []}}
        assert calls.pop()[0] == "bash"
    registry.unlink()
    assert ask._live_fetch()[0] == {"lanes": {"lanes": []}}
    assert len(calls) == 1


def test_raw_lanes_read_without_governed_rows(monkeypatch):
    from unittest.mock import Mock
    monkeypatch.setattr(ask, "LIVE", {"lanes": "raw", "ec2": "other"})
    for got in ({}, {"registry": []}, {"registry": {"meta": {}}}, {"registry": {"rows": []}}):
        store = Mock()
        store.read.side_effect = ['{"lanes":[{"lane":"alpha"}]}', '{}']
        result = ask.live_summary(store, (got, "local"))
        assert result["lanes"]["source"] == "raw"
        assert [c.args[0] for c in store.read.call_args_list] == ["raw", "other"]
    store = Mock()
    store.read.side_effect = [OSError(), '{}']
    assert "lanes" not in ask.live_summary(store, ({}, "local"))
    assert store.read.call_count == 2
