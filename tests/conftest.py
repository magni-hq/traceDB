import pytest

from tracedb import redact


@pytest.fixture(autouse=True)
def _no_host_env_file(tmp_path, monkeypatch):
    """redact.load() falls back to the host's tracedb env file and refuses on a host with a require-redaction marker;
    tests never read the real ones: the home and the /etc marker point into tmp_path."""
    home = tmp_path / "pwhome"
    home.mkdir()
    monkeypatch.setattr(redact, "_home", lambda: str(home))
    monkeypatch.setattr(redact, "ETC_MARKER", str(tmp_path / "no-etc-marker"))
    monkeypatch.delenv("TRACEDB_ENV_FILE", raising=False)
    monkeypatch.delenv("TRACEDB_REDACT_REQUIRED_FILE", raising=False)
    # a store opened without cache_dir caches under $TRACEDB_CACHE: keep it in tmp (the suite left ~1,000
    # ~/.cache/tracedb/local-* dirs behind on the ops host)
    monkeypatch.setenv("TRACEDB_CACHE", str(tmp_path / "tdbcache"))
    # a host's warm `tracedb ask-serve` must never answer a test's ask
    monkeypatch.setenv("TRACEDB_ASK_SOCK", "0")
