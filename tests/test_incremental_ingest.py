import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import Mock

import pytest

from tools import ingest


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.delenv("TRACEDB_INGEST_SINCE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TRACEDB_STORE", "unused")
    (tmp_path / "tracedb-work/logs").mkdir(parents=True)
    src = tmp_path / "input"
    src.mkdir()
    return src


def test_changed_only(source, tmp_path, monkeypatch):
    old = source / "old.md"
    old.write_text("unchanged")
    stamp = tmp_path / "stamp"
    import time
    time.sleep(0.02)
    stamp.touch()
    same = source / "same.md"
    same.write_text("sample")
    os.utime(same, (1, 1))
    newer = source / "new.md"
    newer.write_text("sample")
    cutoff = same.stat().st_ctime_ns
    os.utime(stamp, ns=(cutoff, cutoff))
    os.utime(newer, ns=(cutoff, cutoff + 1000000000))
    assert old.stat().st_ctime_ns < cutoff
    store = Mock()
    store.put.return_value = {}
    monkeypatch.setattr(ingest, "open_store", lambda spec: store)
    redact = Mock(return_value=(b"clean", 1))
    monkeypatch.setattr(ingest, "redact", redact)
    monkeypatch.setattr(sys, "argv", ["ingest", "--since", str(stamp), f"{source}=target/"])
    ingest.main()
    store.close.assert_called_once()
    rows = store.put.call_args.args[0]
    assert sorted((k, v) for k, v, _ in rows) == [("target/new.md", b"clean"), ("target/same.md", b"clean")]
    assert redact.call_count == 2
    assert all(json.loads(line)["hits"] == 1 for line in (tmp_path / "tracedb-work/logs/ingest-skips.jsonl").read_text().splitlines())


def test_strict_errors(source, monkeypatch):
    store = Mock()
    monkeypatch.setattr(ingest, "open_store", lambda spec: store)
    monkeypatch.setattr(ingest, "walk", lambda src: [(src, "gone.txt")])
    monkeypatch.setattr(sys, "argv", ["ingest", "--since", "-", f"{source}=target/"])
    with pytest.raises(FileNotFoundError):
        ingest.main()
    store.close.assert_called_once()
    store.put.assert_not_called()


def test_publish_marker(source, tmp_path):
    root = Path(ingest.__file__).parent
    script = (root / "publish_changed.sh").read_text()
    lock = tmp_path / re.search(r"\$HOME/([^ ]+/\.ingest\.lock)", script)[1]
    for d in (".config/tracedb", lock.parent, "tracedb-work/venv/bin", "tracedb-work/laptop/claude-projects"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / ".config/tracedb/env").touch()
    py = tmp_path / "tracedb-work/venv/bin/python"
    py.write_text('#!/bin/bash\nset -eu\nif flock -n "$LOCK" true; then exit 9; fi\necho "$TRACEDB_INGEST_SINCE"\nexit "$RESULT"\n')
    py.chmod(0o700)
    state = tmp_path / ".local/state/ops-publish"
    stamp, full = state / "transcripts.stamp", state / "transcripts.full"
    def run(rc=0, age=0):
        env = dict(LOCK=str(lock), HOME=str(tmp_path), PATH="/usr/bin:/bin", RESULT=str(rc), TRANSCRIPT_MIN_AGE=str(age))
        proc = subprocess.run(["bash", str(root / "publish_changed.sh")], env=env, capture_output=True, text=True, timeout=10)
        assert proc.returncode == rc, proc.stderr
        return proc.stdout.splitlines()
    assert "-" in run()
    assert stamp.stat().st_mtime_ns == full.stat().st_mtime_ns
    prev = stamp.stat().st_mtime_ns
    assert "transcripts: unchanged" in run()
    page = tmp_path / "tracedb-work/laptop/claude-projects/note.md"
    import time
    time.sleep(0.02)
    page.write_text("changed")
    os.utime(page, (1, 1))
    assert "deferred" in run(age=1800)[-1]
    assert str(stamp) in run(1)
    assert stamp.stat().st_mtime_ns == prev
    assert not list(state.glob("transcripts.next.*"))
    assert str(stamp) in run()
    assert stamp.stat().st_mtime_ns > prev == full.stat().st_mtime_ns
    os.utime(full, (1, 1))
    assert "-" in run()
    previous = stamp.stat().st_mtime_ns
    time.sleep(0.02)
    config = tmp_path / "terms"
    config.touch()
    (tmp_path / ".config/tracedb/env").write_text('TRACEDB_REDACT_TERMS="$HOME/terms"\n')
    assert "-" in run()
    assert full.stat().st_mtime_ns > previous


def test_full_and_read_failure(source, monkeypatch, capsys):
    import builtins
    item = source / "file.md"
    item.write_bytes(b"abc")
    store = Mock()
    store.put.return_value = {"added": 1}
    monkeypatch.setattr(ingest, "open_store", lambda spec: store)
    args = ["ingest", f"{source}=test/"]
    monkeypatch.setattr(sys, "argv", args)
    ingest.main()
    assert json.loads(capsys.readouterr().out)["files"] == 1
    assert store.put.call_args.args[0][0][:2] == ("test/file.md", b"abc")
    original = builtins.open

    def fault(path, *args, **kwargs):
        if Path(path) == item:
            raise OSError("read error")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(ingest, "open", fault, raising=False)
    ingest.main()
    assert json.loads(capsys.readouterr().out)["skipped"] == 1
    monkeypatch.setattr(sys, "argv", [*args, "--since", "-"])
    with pytest.raises(OSError, match="read error"):
        ingest.main()
    assert store.close.call_count == 3
    assert store.put.call_count == 1
