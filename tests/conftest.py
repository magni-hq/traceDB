import importlib
import os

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
    # a host's ingest lock (exported in operator shells) must never make a test put wait on the live lock holder
    for k in [k for k in os.environ if k.endswith(("_INGEST_LOCK", "_INGEST_LOCK_WAIT"))]:
        monkeypatch.delenv(k)


@pytest.fixture(autouse=True)
def _close_every_store(monkeypatch):
    """Close every Store a test opened. An unclosed catalog is a ResourceWarning that -W error turns into a failure
    of whichever later test the garbage collector happens to run in (a flaky failure in an unrelated test)."""
    Store = importlib.import_module(redact.__package__ + ".store").Store
    opened, real = [], Store.__init__

    def init(self, *a, **k):
        real(self, *a, **k)
        opened.append(self)
    monkeypatch.setattr(Store, "__init__", init)
    yield
    for st in opened:
        try:
            st.close()
        except Exception:  # a test that closed it itself, or a half-built store: nothing left to release
            pass
