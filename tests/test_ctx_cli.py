import sys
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
