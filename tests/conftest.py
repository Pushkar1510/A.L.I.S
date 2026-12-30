"""Every test gets its own throwaway SQLite database; the real data/alis.db is never touched.

The reminder scheduler is off by default in tests so nothing is ever sent to the real desktop."""

import pytest

from app.core.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_database(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("ALIS_DATABASE_URL", url)
    # Never pop up real desktop notifications from automated tests; scheduler tests use a fake notifier.
    monkeypatch.setenv("ALIS_SCHEDULER_ENABLED", "false")
    get_settings.cache_clear()
    yield url
    get_settings.cache_clear()
