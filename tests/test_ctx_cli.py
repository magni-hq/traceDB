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
