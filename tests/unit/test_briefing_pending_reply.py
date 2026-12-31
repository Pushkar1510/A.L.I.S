"""Phase 10.7.1: a briefing request while ALIS waits for email reply text is a briefing, never the reply."""

from __future__ import annotations

import pytest

from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_gmail_reply_chat import (  # noqa: F401
    approvals,
    c,
    drafts,
    llm,
    mailbox,
    no_sends,
    say,
    show,
)

pytestmark = pytest.mark.usefixtures("env")
ASKED = "What should the reply say?"


def awaiting_text(c, google):
    mailbox(google)
    show(c)
    out = say(c, "Draft a reply to this email")
    assert ASKED in out["reply"] and drafts(google) == {} and approvals(c) == []
    return c.app.state.assistant.email_actions.pending("conv")


def builds(c, monkeypatch):
    calls = []
    real = c.app.state.briefing.build

    async def counted(*a, **k):
        calls.append(1)
        return await real(*a, **k)

    monkeypatch.setattr(c.app.state.briefing, "build", counted)
    return calls


@pytest.mark.parametrize(("msg", "focus"), [
    ("Give me my daily briefing", "full"),
    ("What are my top priorities today?", "priorities"),
    ("Do I have meeting conflicts?", "conflicts"),
    ("Okay, first: which emails need my attention?", "email"),
])  # fmt: skip
def test_briefing_while_awaiting_reply_text(c, google, monkeypatch, msg, focus):
    pend = awaiting_text(c, google)
    calls = builds(c, monkeypatch)
    out = say(c, msg)
    assert out["intent"] == "daily_briefing" and out["data"]["briefing"]["focus"] == focus and calls == [1]
    assert out["reply"].endswith("Your email reply is still waiting for its text: send it whenever you're ready.")
    # Nothing drafted, approved or sent; the question is still open, unchanged.
    assert drafts(google) == {} and approvals(c) == []
    no_sends(google)
    assert c.app.state.assistant.email_actions.pending("conv") == pend


def test_reply_text_after_the_briefing_continues_normally(c, google):
    awaiting_text(c, google)
    say(c, "Give me my daily briefing")
    say(c, "What are my top priorities today?")  # two briefing turns: the question is still carried
    say(c, "Thanks, I'll confirm by Friday.")
    (a,) = approvals(c)
    assert "I'll confirm by Friday." in a.payload["message"]["body"]
    assert "briefing" not in a.payload["message"]["body"].lower()
    assert "priorities" not in a.payload["message"]["body"].lower()
    assert a.status == "pending"  # still needs your approval; nothing was sent
    no_sends(google)


@pytest.mark.parametrize("text", [
    "Thanks, my top priorities are the budget and the launch.",  # mentions priorities, but it's a statement
    "Thanks for the briefing yesterday, I'll confirm by Friday.",  # mentions a briefing
    "I'll review it and get back to you.",
])  # fmt: skip
def test_ordinary_reply_text_is_still_reply_text(c, google, monkeypatch, text):
    awaiting_text(c, google)
    calls = builds(c, monkeypatch)
    out = say(c, text)
    assert out["intent"] != "daily_briefing" and calls == []
    (a,) = approvals(c)
    assert text.split(",")[-1].strip().rstrip(".") in a.payload["message"]["body"]
    no_sends(google)


def test_ambiguous_briefing_while_awaiting_text_is_reply_text(c, google, monkeypatch):
    # "Brief me on X" is clarified elsewhere, but here ALIS has just asked for the reply's words.
    awaiting_text(c, google)
    calls = builds(c, monkeypatch)
    say(c, "Brief me on the Phoenix numbers when you can")
    assert calls == [] and len(approvals(c)) == 1


def test_ambiguous_briefing_without_a_pending_reply_still_clarifies(c, google, monkeypatch):
    mailbox(google)
    calls = builds(c, monkeypatch)
    out = say(c, "Brief me on the Phoenix project")
    assert out["data"] == {"briefing": {"clarify": True}} and calls == []


def test_briefing_without_a_pending_reply_has_no_note(c, google):
    mailbox(google)
    out = say(c, "Give me my daily briefing")
    assert "still waiting" not in out["reply"] and "still open" not in out["reply"]


def test_forward_destination_question_survives_a_briefing(c, google):
    mailbox(google)
    show(c)
    assert "don't have an address for your manager" in say(c, "Forward this email to my manager.")["reply"]
    out = say(c, "What's important today?")
    assert out["reply"].endswith("Your earlier email question is still open: answer it whenever you're ready.")
    say(c, "lee@corp.example")
    (a,) = approvals(c)
    assert a.payload["message"]["to"] == ["lee@corp.example"]
    no_sends(google)
