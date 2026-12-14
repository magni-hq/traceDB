"""Read commands run on TRACEDB_ASK_HOST when it is set, and locally when ssh fails or another store is named."""
import os

import pytest

from tracedb.cli import main
from tracedb.store import open_store


@pytest.fixture
def ssh(tmp_path, monkeypatch):
    """A store holding a.txt, and an `ssh` on PATH that logs its last argument and exits with $SSH_RC."""
    root = str(tmp_path / "store")
    open_store(root).put([("a.txt", b"local bytes", {})])
    b = tmp_path / "bin"
    b.mkdir()
    (b / "ssh").write_text('#!/bin/sh\nfor x; do :; done\nprintf "%s\\n" "$x" >> "$SSH_LOG"\n'
                           '[ "$SSH_RC" = 0 ] && printf "remote bytes"\nexit "$SSH_RC"\n')
    (b / "ssh").chmod(0o755)
    log = tmp_path / "log"
    for k, v in {"PATH": f"{b}:{os.environ['PATH']}", "SSH_LOG": str(log), "SSH_RC": "0", "TRACEDB_ASK_HOST": "box",
                 "TRACEDB_STORE": root}.items():
        monkeypatch.setenv(k, v)
    return root, log


@pytest.mark.parametrize("argv", [["get", "a b.txt", "--head", "3"], ["ls", "a", "--limit", "2"], ["locate", "a.txt"],
                                  ["summary", "a", "--depth", "1"], ["search", "it's x", "--limit", "4"]])
def test_reads_run_on_the_host_with_their_arguments(ssh, capfd, argv):
    import shlex
    _, log = ssh
    assert main(argv) == 0
    assert capfd.readouterr().out == "remote bytes"
    assert shlex.split(log.read_text().rsplit('exec "$T" ', 1)[1]) == argv


def test_json_is_passed_and_the_remote_exit_code_returned(ssh, monkeypatch):
    _, log = ssh
    monkeypatch.setenv("SSH_RC", "2")
    assert main(["--json", "ls", "a"]) == 2
    assert log.read_text().rstrip().endswith("--json ls a")


def test_ssh_failure_reads_locally(ssh, monkeypatch, capfd):
    monkeypatch.setenv("SSH_RC", "255")
    assert main(["get", "a.txt"]) == 0
    assert capfd.readouterr().out == "local bytes"


def test_another_store_is_read_locally(ssh, monkeypatch, capfd):
    root, log = ssh
    monkeypatch.setenv("TRACEDB_STORE", "elsewhere")
    assert main(["--store", root, "get", "a.txt"]) == 0
    assert capfd.readouterr().out == "local bytes" and not log.exists()
