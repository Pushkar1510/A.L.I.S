"""Every test gets its own throwaway SQLite database; the real data/alis.db is never touched."""

import pytest

from app.core.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_database(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("ALIS_DATABASE_URL", url)
    get_settings.cache_clear()
    yield url
    get_settings.cache_clear()
