"""Live, read-only checks against YOUR connected Google work account. Not part of the normal run.

Prerequisites: OAuth configured in .env and the work account connected (see README, "Connecting
your work account"). Uses the real database and token store. Never writes to Google.

    uv run pytest -m google -s
    ALIS_LIVE_DATABASE_URL=sqlite:////tmp/alis-copy.db uv run pytest -m google -s   # against a copy
"""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

pytestmark = pytest.mark.google


@pytest.fixture(scope="module")
def client():
    import os

    # The real database, unless ALIS_LIVE_DATABASE_URL points at a copy (e.g. to avoid migrating it).
    live = os.environ.get("ALIS_LIVE_DATABASE_URL")
    if live:
        os.environ["ALIS_DATABASE_URL"] = live
    else:
        os.environ.pop("ALIS_DATABASE_URL", None)
    from app.core.config import Settings, get_settings

    Settings.model_config["env_file"] = ".env"
    get_settings.cache_clear()
    from tests.unit.conftest import ScriptedLLM

    # Production request guard (Phase 8.1): connect as a real local client on 127.0.0.1.
    app = create_app(llm=ScriptedLLM(), scheduler_enabled=False)
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        accounts = [a for a in c.get("/api/accounts").json() if a["label"] == "work"]
        if not accounts or accounts[0]["status"] != "connected":
            pytest.skip("No connected work account; connect it first (README).")
        yield c


@pytest.fixture(autouse=True)
def _isolated_database():  # override the unit-test isolation: this test reads the real account
    yield None


def test_account_status(client):
    acc = client.get("/api/accounts/work").json()
    print("account:", acc["email"], acc["status"], acc["timezone"], acc["scopes"], acc["permissions"])
    # Phase 7 may add gmail.readonly; whatever is granted must be read-only, and Calendar must stay.
    assert "https://www.googleapis.com/auth/calendar.readonly" in acc["scopes"]
    # Phase 9.1 may add gmail.compose (drafts and approved sending), and nothing broader.
    assert set(acc["scopes"]) <= {"https://www.googleapis.com/auth/calendar.readonly",
                                  "https://www.googleapis.com/auth/gmail.readonly",
                                  "https://www.googleapis.com/auth/gmail.compose"}  # fmt: skip


@pytest.mark.parametrize("path", ["today", "upcoming", "next", "availability"])
def test_reads(client, path):
    r = client.get(f"/api/calendar/work/{path}")
    print(path, r.status_code, (r.json().get("events") or r.json().get("free") or r.json().get("next"))
          if r.status_code == 200 else r.json())  # fmt: skip
    assert r.status_code == 200
    assert r.json()["account"]["label"] == "work"


# ------------------------------------------------------------------ Phase 7: Gmail (read-only)
# Prints counts and categories only, never email content.


@pytest.fixture
def gmail(client):
    acc = client.get("/api/accounts/work").json()
    if not acc["permissions"].get("gmail"):
        pytest.skip("Gmail isn't connected; open /api/accounts/google/connect?label=work&permissions=gmail (README).")
    return client


def test_gmail_status(gmail):
    s = gmail.get("/api/gmail/work/status").json()
    print("gmail status:", {k: s[k] for k in ("gmail", "calendar", "read_only")})
    assert s["gmail"] and s["calendar"] and s["read_only"]


@pytest.mark.parametrize("path", ["inbox?limit=5", "unread?limit=5", "briefing?per_section=3&scan=20", "action-items?limit=10"])
def test_gmail_reads(gmail, path):
    r = gmail.get(f"/api/gmail/work/{path}")
    assert r.status_code == 200, r.json()
    body = r.json()
    assert body["account"]["label"] == "work"
    if "messages" in body:
        print(path, "messages:", len(body["messages"]), "categories:", sorted({m["category"] for m in body["messages"]}))
    elif "sections" in body:
        print(path, "examined:", body["unread_examined"], {s["title"]: s["total"] for s in body["sections"]})
    else:
        print(path, "examined:", body["examined"], "suggested actions:", len(body["items"]))


def test_gmail_thread_and_message(gmail):
    msgs = gmail.get("/api/gmail/work/inbox?limit=1").json()["messages"]
    if not msgs:
        pytest.skip("Inbox is empty.")
    m = gmail.get(f"/api/gmail/work/messages/{msgs[0]['id']}")
    t = gmail.get(f"/api/gmail/work/threads/{msgs[0]['thread_id']}")
    assert m.status_code == 200 and t.status_code == 200
    print("message:", m.json()["body_format"], "attachments:", len(m.json()["attachments"]),
          "thread messages:", t.json()["message_count"])  # fmt: skip
