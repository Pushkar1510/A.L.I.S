"""Every test gets its own throwaway SQLite database; the real data/alis.db is never touched.

The reminder scheduler is off by default in tests so nothing is ever sent to the real desktop."""

import pytest

from app.core.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _isolated_database(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("ALIS_DATABASE_URL", url)
    # Never pop up real desktop notifications from automated tests; scheduler tests use a fake notifier.
    monkeypatch.setenv("ALIS_SCHEDULER_ENABLED", "false")
    # Never touch the real keyring or ~/.local/share/alis from tests.
    monkeypatch.setenv("ALIS_TOKEN_STORE", "file")
    monkeypatch.setenv("ALIS_TOKEN_DIR", str(tmp_path / "alis-tokens"))
    # Test-only names: Starlette's TestClient sends Host "testserver" from peer "testclient".
    # Production defaults (app/core/config.py) never include them.
    monkeypatch.setenv("ALIS_TRUSTED_HOSTS", '["127.0.0.1", "localhost", "[::1]", "testserver"]')
    monkeypatch.setenv("ALIS_TRUSTED_CLIENTS", '["127.0.0.1", "::1", "testclient"]')
    # Ignore the developer's real .env (e.g. Google client credentials) and environment.
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for var in ("ALIS_GOOGLE_CLIENT_ID", "ALIS_GOOGLE_CLIENT_SECRET", "ALIS_GOOGLE_CLIENT_SECRETS_FILE"):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield url
    get_settings.cache_clear()
