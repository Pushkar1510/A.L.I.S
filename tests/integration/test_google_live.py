"""Live, read-only checks against YOUR connected Google work account. Not part of the normal run.

Prerequisites: OAuth configured in .env and the work account connected (see README, "Connecting
your work account"). Uses the real database and token store. Never writes to Google.

    uv run pytest -m google -s
"""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

pytestmark = pytest.mark.google


@pytest.fixture(scope="module")
def client():
    import os

    os.environ.pop("ALIS_DATABASE_URL", None)  # use the real database, not the test one
    from app.core.config import Settings, get_settings

    Settings.model_config["env_file"] = ".env"
    get_settings.cache_clear()
    from tests.unit.conftest import ScriptedLLM

    with TestClient(create_app(llm=ScriptedLLM(), scheduler_enabled=False)) as c:
        accounts = [a for a in c.get("/api/accounts").json() if a["label"] == "work"]
        if not accounts or accounts[0]["status"] != "connected":
            pytest.skip("No connected work account; connect it first (README).")
        yield c


@pytest.fixture(autouse=True)
def _isolated_database():  # override the unit-test isolation: this test reads the real account
    yield None


def test_account_status(client):
    acc = client.get("/api/accounts/work").json()
    print("account:", acc["email"], acc["status"], acc["timezone"], acc["scopes"])
    assert acc["scopes"] == ["https://www.googleapis.com/auth/calendar.readonly"]


@pytest.mark.parametrize("path", ["today", "upcoming", "next", "availability"])
def test_reads(client, path):
    r = client.get(f"/api/calendar/work/{path}")
    print(path, r.status_code, (r.json().get("events") or r.json().get("free") or r.json().get("next"))
          if r.status_code == 200 else r.json())  # fmt: skip
    assert r.status_code == 200
    assert r.json()["account"]["label"] == "work"
