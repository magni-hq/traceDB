import pytest


@pytest.fixture(autouse=True)
def _no_host_env_file(tmp_path, monkeypatch):
    """redact.load() falls back to the host's tracedb env file; tests never read the real one."""
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(tmp_path / "no-such-env-file"))
