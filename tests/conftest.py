import pytest


@pytest.fixture(autouse=True)
def _no_host_env_file(tmp_path, monkeypatch):
    """redact.load() falls back to the host's tracedb env file and refuses on a
    host with the require-redaction marker; tests never read the real ones."""
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(tmp_path / "no-such-env-file"))
    monkeypatch.setenv("TRACEDB_REDACT_REQUIRED_FILE", str(tmp_path / "no-such-marker"))
