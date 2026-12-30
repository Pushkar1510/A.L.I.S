"""Regression tests: "Waiting for others" detection, who is waited on, and clean snippet endings.

All mail here is synthetic (served by FakeGoogle); nothing touches a real mailbox.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.integrations.google.gmail_parse import parse_message
from app.nlu import email_replies as ER
from app.services import email_analysis as ea
from app.services.gmail import EmailSummary, Person

from .fake_google import FakeGoogle, gmail_message
from .test_gmail_integration import ANA, chat, clock, connect_both, env, no_writes, tokens  # noqa: F401
from .test_google_integration import NOW, PERSONAL, WORK, make_client, personal_events, work_events

H = timedelta(hours=1)
ME = f"Me <{WORK}>"
SARVESH = "Sarvesh Devi <sarvesh@corp.example>"
RAVI = "Ravi Kumar <ravi@corp.example>"
NEHA = "Neha Rao <neha@corp.example>"


def sent(body: str, to: str = SARVESH, cc: str | None = None, subject: str = "Update"):
    return parse_message(gmail_message("o1", "to1", ME, to, subject, body, NOW, labels=("SENT",), cc=cc))


def expect(body: str, **kw) -> ea.Expectation:
    return ea.expected_response(sent(body, **kw), {WORK})


# ---------- 1. outgoing informational messages are not waiting

@pytest.mark.parametrize("body", [
    "Working from home today.",
    "Hi Sarvesh,\nI'm working from home today.\nRegards,\nPushkar",
    "I have completed the task.",
    "Thank you.",
    "Noted.",
    "The report has been submitted.",
    "Hi all,\nThe office will be closed on Monday for maintenance.\nThanks",
    "I'll be on leave from 28 to 30 December. Let me know if you need anything before then.",
    "Please find attached the minutes. No reply needed.",
    "Sharing the deck for your reference. Feel free to reach out if you have any questions.",
    "I will send the revised quote tomorrow.",
])  # fmt: skip
def test_informational_outgoing_not_waiting(body):
    e = expect(body)
    assert not e.expects_response and e.waiting_on == []


# ---------- 2-4. questions, requests and approval requests are waiting

@pytest.mark.parametrize("body,kind", [
    ("Can you confirm the delivery date?", "question"),
    ("When will the shipment arrive?", "question"),
    ("Could you send the revised quotation?", "question"),
    ("Please share the updated report by Friday.", "request"),
    ("Kindly review the attached draft.", "request"),
    ("I need you to update the tracker.", "request"),
    ("Let me know your availability.", "reply_request"),
    ("Looking forward to your feedback.", "reply_request"),
    ("Please approve the attached proposal.", "approval"),
    ("The budget is attached for your approval.", "approval"),
    ("Awaiting your sign-off on the contract.", "approval"),
])  # fmt: skip
def test_asks_are_waiting(body, kind):
    e = expect(body)
    assert e.expects_response and e.kind == kind
    assert e.evidence and e.evidence.strip("“”") in body
    assert e.waiting_on == ["sarvesh@corp.example"]


def test_quoted_history_question_does_not_count():
    body = "Done, thanks.\n\nOn Mon, Sarvesh wrote:\n> Can you send the file?"
    assert not expect(body).expects_response


# ---------- recipients

def test_single_recipient_is_waited_on():
    assert expect("Could you share the updated report?").waiting_on == ["sarvesh@corp.example"]


def test_multiple_recipients_named_in_the_ask():
    e = expect("Ravi, could you share the updated report?", to=f"{SARVESH}, {RAVI}")
    assert e.waiting_on == ["ravi@corp.example"]


def test_multiple_recipients_named_in_greeting():
    e = expect("Hi Neha,\nCan you confirm the delivery date?", to=f"{SARVESH}, {NEHA}")
    assert e.waiting_on == ["neha@corp.example"]


def test_multiple_recipients_not_first_by_default():
    e = expect("Hi team,\nCan you confirm the delivery date?", to=f"{SARVESH}, {RAVI}")
    assert e.expects_response and e.waiting_on == []  # neither is assumed
    assert set(e.recipients) == {"sarvesh@corp.example", "ravi@corp.example"}


def test_single_to_with_cc_waits_on_to():
    e = expect("Please approve the attached proposal.", to=SARVESH, cc=RAVI)
    assert e.waiting_on == ["sarvesh@corp.example"]


def test_never_waiting_on_me():
    e = expect("Pushkar here. Can you confirm the delivery date?", to=f"{ME}, {SARVESH}")
    assert e.waiting_on == ["sarvesh@corp.example"]
    assert WORK not in e.recipients
    only_me = expect("Can you confirm the delivery date?", to=ME)
    assert not only_me.expects_response and only_me.waiting_on == []


def _summary(waiting_on, to):
    return EmailSummary(id="o1", thread_id="to1", sender=Person(name="Pushkar Gharat", email=WORK), to=to,
                        subject="Work From Home – Today", date=NOW, snippet="", unread=False, from_me=True,
                        category=ea.WAITING, reasons=["r"], response_expected=False, summary="", link="l",
                        analysed_from="body", waiting_on=waiting_on)  # fmt: skip


def test_waiting_line_shows_recipient_not_me():
    s = _summary([Person(name="Sarvesh Devi", email="sarvesh@corp.example")], [Person(name="Sarvesh Devi", email="sarvesh@corp.example")])
    out = ER.line(s, date(2026, 12, 1))
    assert out.startswith("• Waiting on Sarvesh Devi — “Work From Home – Today” (")
    assert "Pushkar" not in out and WORK not in out


def test_waiting_line_unknown_recipient_fallback():
    to = [Person(name="Sarvesh Devi", email="sarvesh@corp.example"), Person(name="Ravi Kumar", email="ravi@corp.example")]
    out = ER.line(_summary([], to), date(2026, 12, 1))
    assert out.startswith("• Waiting for a response — “Work From Home – Today”")
    assert "sent to Sarvesh Devi and Ravi Kumar" in out and "Pushkar" not in out


def test_waiting_label_filters_me_even_if_listed():
    s = _summary([Person(name="Pushkar Gharat", email=WORK)], [])
    assert ER.waiting_label(s) == "Waiting for a response"


# ---------- 3. snippets

def test_snippet_mid_word_cut_cleanly():
    snippet = ("Dear Sir, as discussed please find the leave details for next week. The points include: dates, "
               "handover plan, contacts for urgent issues and the list of pending items which include: Late")
    full = snippet + "st invoices and open tickets."
    out = ea.clean_snippet(snippet, full)
    assert out.endswith("which include…")
    assert "Late" not in out
    assert ea.clean_snippet(snippet).endswith("which include…")  # without the body: heuristic


def test_snippet_cut_at_word_boundary_keeps_word():
    full = "Please review the plan carefully before the meeting tomorrow."
    assert ea.clean_snippet("Please review the plan", full) == "Please review the plan…"


def test_complete_snippets_unchanged():
    assert ea.clean_snippet("Working from home today.") == "Working from home today."
    assert ea.clean_snippet("See you tomorrow") == "See you tomorrow"  # short: not a cut preview
    full = "Thanks, received the files"
    assert ea.clean_snippet(full, full) == full
    assert ea.clean_snippet("Already cut…") == "Already cut…"


def test_trim_words_and_summary_never_split_words():
    assert ea.trim_words("alpha beta gamma", 11) == "alpha beta…"
    assert ea.trim_words("alpha beta", 50) == "alpha beta"
    m = parse_message(gmail_message("z", "tz", ANA, WORK, "s", "word " * 100, NOW))
    out = ea.summarize_text(m, 50)
    assert out.endswith("word…") and len(out) <= 51


def test_original_snippet_not_altered():
    raw = gmail_message("z", "tz", ANA, WORK, "s", "x " * 10, NOW)
    raw["snippet"] = "a" * 50 + " partial wor"
    m = parse_message(raw)
    ea.summarize_text(m)
    assert m.snippet.endswith("partial wor")


# ---------- end to end over the fake Gmail API

def waiting_mail():
    return [
        gmail_message("w1", "tw1", ME, SARVESH, "Work From Home – Today", "Hi Sarvesh,\nWorking from home today.\nRegards",
                      NOW - 5 * H, labels=("SENT",)),
        gmail_message("w2", "tw2", ME, SARVESH, "Leave", "I will be on leave on Friday. Let me know if you need anything.",
                      NOW - 6 * H, labels=("SENT",)),
        gmail_message("w3", "tw3", ME, SARVESH, "Quotation", "Hi Sarvesh,\nCould you send the revised quotation?\nThanks",
                      NOW - 7 * H, labels=("SENT",)),
        gmail_message("w4", "tw4", ME, f"{SARVESH}, {RAVI}", "Proposal", "Hi Ravi,\nPlease approve the attached proposal.",
                      NOW - 8 * H, labels=("SENT",)),
        gmail_message("w5", "tw5", ME, f"{SARVESH}, {RAVI}", "Dates", "Hi team,\nCan you confirm the delivery date?",
                      NOW - 9 * H, labels=("SENT",)),
    ]  # fmt: skip


@pytest.fixture
def wclient(env, clock, tokens):  # noqa: F811
    g = FakeGoogle(clock)
    g.add_calendar(WORK, "Asia/Kolkata", work_events())
    g.add_calendar(PERSONAL, "Europe/London", personal_events())
    g.add_mailbox(WORK, waiting_mail())
    with make_client(g, clock, tokens) as c:
        yield c, g


def test_briefing_waiting_only_real_asks(wclient):
    c, g = wclient
    connect_both(c, g)
    b = c.get("/api/gmail/work/briefing").json()
    sec = next(s for s in b["sections"] if s["category"] == ea.WAITING)
    items = {i["id"]: i for i in sec["items"]}
    assert set(items) == {"w3", "w4", "w5"}  # w1 (WFH) and w2 (leave + courtesy) ask nothing
    assert [p["email"] for p in items["w3"]["waiting_on"]] == ["sarvesh@corp.example"]
    assert [p["email"] for p in items["w4"]["waiting_on"]] == ["ravi@corp.example"]
    assert items["w5"]["waiting_on"] == []
    assert all(WORK not in [p["email"] for p in i["waiting_on"]] for i in items.values())
    assert "Could you send the revised quotation?" in items["w3"]["reasons"][0]
    no_writes(g)


def test_thread_view_informational_last_message_not_waiting(wclient):
    c, g = wclient
    connect_both(c, g)
    assert not c.get("/api/gmail/work/threads/tw1").json()["waiting_for_response"]
    assert c.get("/api/gmail/work/threads/tw3").json()["waiting_for_response"]


def test_chat_waiting_lines(wclient):
    c, g = wclient
    connect_both(c, g)
    reply = chat(c, "Who am I waiting on for a reply?")["reply"]
    assert "Waiting on Sarvesh Devi — “Quotation”" in reply
    assert "Waiting on Ravi Kumar — “Proposal”" in reply
    assert "Waiting for a response — “Dates”" in reply
    assert "Work From Home" not in reply and "Leave" not in reply
    reply = chat(c, "Give me my inbox briefing")["reply"]
    assert "• Waiting on Sarvesh Devi — “Quotation”" in reply and "Me —" not in reply
    no_writes(g)
