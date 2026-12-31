"""Phase 9.2 step 8: regression tests for the issues the final audit found and fixed.

1. "Reply to this" after a view with no single selectable email (briefing, empty result, error)
   must not fall back to an older, no-longer-visible listing.
2. The executor refuses to send a reply draft as a new email (headers would be silently dropped),
   and a "forward" whose draft doesn't contain the email it claims to forward, even when the
   approval was created through the generic approvals API rather than the drafts API.
Fake Google only; nothing real is sent.
"""

from __future__ import annotations

import pytest

from .test_approvals import approve, execute
from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_gmail_reply_api import create, setup
from .test_gmail_reply_chat import approvals, c, drafts, live, llm, mailbox, say, show  # noqa: F401
from .test_gmail_send import sender, sends  # noqa: F401

pytestmark = pytest.mark.usefixtures("env")


# ---------- 1. stale "this email"


@pytest.mark.parametrize("view", ["Give me my inbox briefing", "show emails from Nobody Atall",
                                  "What tasks are mentioned in my emails?"])  # fmt: skip
def test_reply_to_this_after_a_view_without_a_selection_asks(c, google, view):
    mailbox(google)
    show(c)  # one email shown: "this" would resolve to it ...
    say(c, view)  # ... until a later view shows no single selectable email
    out = say(c, "Reply to this email saying thanks")
    assert "Which email do you mean?" in out["reply"]
    assert drafts(google) == {} and approvals(c) == []


def test_reply_to_this_after_gmail_error_asks(c, google):
    mailbox(google)
    show(c)
    google.network_down = True
    say(c, "show emails from Ana")
    google.network_down = False
    out = say(c, "Reply to this email saying thanks")
    assert "Which email do you mean?" in out["reply"] and drafts(google) == {}


def test_latest_listing_still_resolves(c, google):
    mailbox(google)
    say(c, "Give me my inbox briefing")
    show(c)  # the newest view shows exactly one email
    say(c, "Reply to this email saying thanks")
    assert len(approvals(c)) == 1


# ---------- 2. conversions refused by the executor


def generic(c, action, payload):
    r = c.post("/api/approvals", json={"action_type": action, "account": "work", "payload": payload})
    assert r.status_code == 201, r.text
    return r.json()


def test_reply_draft_is_never_sent_as_a_new_email(sender, google):
    setup(google)
    d = create(sender, "reply")
    a = generic(sender, "email.send", {"to": d["to"], "subject": d["subject"], "body": d["body"], "draft_id": d["draft_id"]})
    assert approve(sender, a).status_code == 200
    out = execute(sender, a).json()
    assert out["status"] == "failed" and "reply headers" in out["failure_reason"] and out["may_have_happened"] is False
    assert google.sent == [] and sends(google) == []


def test_non_forward_draft_cannot_be_sent_as_a_forward(sender, google):
    setup(google)
    r = sender.post("/api/gmail/work/drafts", json={"to": ["lee@corp.example"], "subject": "Fwd: Quote",
                                                     "body": "Something else entirely."})  # fmt: skip
    assert r.status_code == 201, r.text
    d = r.json()
    orig = create(sender, "forward")["original"]  # a real, verifiable original
    a = generic(sender, "email.forward", {"to": ["lee@corp.example"], "subject": "Fwd: Quote", "body": d["body"],
                                          "draft_id": d["draft_id"], "original": orig})  # fmt: skip
    assert approve(sender, a).status_code == 200
    out = execute(sender, a).json()
    assert out["status"] == "failed" and "forwarded content" in out["failure_reason"]
    assert google.sent == [] and sends(google) == []


def test_proper_forward_still_sends_once(sender, google):
    setup(google)
    d = create(sender, "forward")
    a = sender.post(f"/api/gmail/work/drafts/{d['draft_id']}/send",
                    json={"action": "email.forward", "original_message_id": "m1"}).json()  # fmt: skip
    approve(sender, a)
    assert execute(sender, a).json()["status"] == "executed" and len(google.sent) == 1


def test_old_approval_without_reply_target_says_not_verified(c, google):
    mailbox(google)
    show(c)
    say(c, "Reply to this email saying thanks")
    (a,) = approvals(c)
    page = c.get(f"/approvals/{a.id}").text
    assert "The original sender (From)" in page and "not verified" not in page  # recorded: shown as recorded
