"""Phase 10.3.1 (look-back): waiting-for-others searches a look-back window; gmail_waiting_days only marks overdue."""

from __future__ import annotations

import random
from datetime import timedelta

import pytest

from app.services.briefing import BriefingService, Kind, Tier
from tests.unit.fake_google import gmail_message
from tests.unit.test_gmail_integration import (  # noqa: F401  (fixtures)
    ANA,
    clock,
    connect_both,
    env,
    google,
    tokens,
)
from tests.unit.test_google_integration import NOW, WORK, make_client

D, H = timedelta(days=1), timedelta(hours=1)
ME = f"Me <{WORK}>"
VENDOR = "Vendor <vendor@supplier.example>"


def sent(id_, thread, body, ago, to=VENDOR, subject="Quote", cc=None):
    return gmail_message(id_, thread, ME, to, subject, body, NOW - ago, labels=("SENT",), cc=cc)


def received(id_, thread, body, ago, sender=VENDOR, headers=None, subject="Re: Quote", unread=False):
    labels = ("INBOX", "UNREAD") if unread else ("INBOX",)
    return gmail_message(id_, thread, sender, WORK, subject, body, NOW - ago, labels=labels, extra_headers=headers)


ASK = "Could you send the revised quote?"


@pytest.fixture
def box(env, google, clock, tokens):
    """A connected work mailbox whose contents each test sets; yields (client, set_mail)."""
    google.mailboxes[WORK] = []
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)

        def set_mail(*msgs):
            google.mailboxes[WORK] = list(msgs)

        c.set_mail = set_mail
        yield c


def scan(c):
    result, _ = c.portal.call(c.app.state.gmail.waiting_scan, "work")
    return result


def threads(c):
    return [s.thread_id for s in scan(c).items]


def briefing_items(c):
    st = c.app.state
    b = BriefingService(st.services.tasks, st.services.reminders, st.gmail.clock, st.gmail.settings, None, st.gmail)
    return c.portal.call(b.build)


# ------------------------------------------------------------------ look-back versus threshold


def test_recent_question_is_waiting_not_overdue(box):
    box.set_mail(sent("s1", "t1", ASK, 2 * D))
    assert threads(box) == ["t1"]
    (i,) = [i for i in briefing_items(box).email.items if i.kind is Kind.EMAIL_WAITING]
    assert (i.tier, i.email.waiting_overdue) == (None, False)


def test_eight_day_old_question_is_overdue(box):
    box.set_mail(sent("s1", "t1", ASK, 8 * D))
    b = briefing_items(box)
    (i,) = [i for i in b.email.items if i.kind is Kind.EMAIL_WAITING]
    assert (i.tier, i.email.waiting_overdue) == (Tier.CONTEXT, True)
    assert i.id in [p.id for p in b.priorities]  # the only rankable item
    assert i.id not in [a.id for a in b.attention]  # context, not "now"


def test_much_older_question_within_lookback(box):
    box.set_mail(sent("s1", "t1", ASK, 25 * D))
    r = scan(box)
    assert [s.thread_id for s in r.items] == ["t1"] and r.lookback_days == 30


def test_lookback_boundary(box, google):
    box.set_mail(sent("in", "t-in", ASK, 30 * D - H), sent("out", "t-out", ASK, 30 * D + H))
    assert threads(box) == ["t-in"]
    assert google.gmail_queries[-1]["q"] == "in:sent newer_than:30d"


def test_lookback_never_shorter_than_threshold(box, google, monkeypatch):
    monkeypatch.setattr(box.app.state.gmail.settings, "gmail_waiting_lookback_days", 3)
    box.set_mail(sent("s1", "t1", ASK, 5 * D))
    assert threads(box) == ["t1"]
    assert google.gmail_queries[-1]["q"] == "in:sent newer_than:7d"


def test_lookback_is_configurable(box, monkeypatch):
    monkeypatch.setattr(box.app.state.gmail.settings, "gmail_waiting_lookback_days", 90)
    box.set_mail(sent("s1", "t1", ASK, 60 * D))
    assert threads(box) == ["t1"]


# ------------------------------------------------------------------ what counts as waiting


def test_later_reply_ends_the_wait(box):
    box.set_mail(sent("s1", "t1", ASK, 9 * D), received("r1", "t1", "Here it is.", 8 * D))
    assert threads(box) == []


def test_my_later_follow_up_keeps_waiting_when_it_asks(box):
    box.set_mail(sent("s1", "t1", ASK, 10 * D), sent("s2", "t1", "Any update? Could you send it today?", 3 * D))
    r = scan(box)
    assert [(s.thread_id, s.id) for s in r.items] == [("t1", "s2")]  # one item, my latest message
    assert r.items[0].date == (NOW - 3 * D).astimezone(r.items[0].date.tzinfo)


def test_my_later_message_without_ask_ends_the_wait(box):
    box.set_mail(sent("s1", "t1", ASK, 10 * D), sent("s2", "t1", "Never mind, I found it. Thanks.", 3 * D))
    assert threads(box) == []


def test_message_without_question_or_request_excluded(box):
    box.set_mail(sent("s1", "t1", "Attached is the signed contract for your records.", 9 * D))
    assert threads(box) == []


def test_self_addressed_excluded(box):
    box.set_mail(sent("s1", "t1", "Could you remember to file the report?", 9 * D, to=ME))
    assert threads(box) == []


def test_quoted_question_does_not_count(box):
    body = "Thanks, noted.\n\nOn Mon, Vendor wrote:\n> Could you send the revised quote?"
    box.set_mail(sent("s1", "t1", body, 9 * D))
    assert threads(box) == []


def test_multiple_participants(box):
    box.set_mail(sent("s1", "t1", "Ana, could you send the final numbers?", 9 * D,
                      to=f"{ANA}, Bob <bob@corp.example>", cc="Cara <cara@corp.example>"))  # fmt: skip
    (s,) = scan(box).items
    assert [p.email for p in s.waiting_on] == ["ana@corp.example"]
    box.set_mail(sent("s1", "t1", "Could you send the final numbers?", 9 * D,
                      to=f"{ANA}, Bob <bob@corp.example>"), received("r1", "t1", "Sent!", 8 * D, sender="Bob <bob@corp.example>"))  # fmt: skip
    assert threads(box) == []  # any other participant's reply ends the wait


@pytest.mark.parametrize("headers", [{"Auto-Submitted": "auto-replied"}, {"Precedence": "bulk"}])
def test_automatic_reply_does_not_end_the_wait(box, headers):
    box.set_mail(sent("s1", "t1", ASK, 9 * D),
                 received("ooo", "t1", "I'm out of office until Monday.", 9 * D - H, headers=headers))  # fmt: skip
    assert threads(box) == ["t1"]


def test_bounce_from_automated_address_does_not_end_the_wait(box):
    box.set_mail(sent("s1", "t1", ASK, 9 * D),
                 received("b1", "t1", "Delivery delayed.", 9 * D - H, sender="Mail Delivery <mailer-daemon@supplier.example>"))  # fmt: skip
    assert threads(box) == ["t1"]


# ------------------------------------------------------------------ pagination, caps, order


def test_pagination_covers_more_than_one_page(box, google, monkeypatch):
    monkeypatch.setattr(box.app.state.gmail.settings, "gmail_waiting_scan", 150)
    box.set_mail(*[sent(f"s{n}", f"t{n:03d}", ASK, 2 * D + n * timedelta(minutes=5)) for n in range(120)])
    r = scan(box)
    assert len(r.items) == 120 and not r.truncated and r.examined == 120
    pages = [q for q in google.gmail_queries if q["q"].startswith("in:sent")]
    assert [q["pageToken"] for q in pages][-2:] == [None, "100"] and pages[-1]["maxResults"] == "50"


def test_scan_cap_is_reported(box, monkeypatch):
    monkeypatch.setattr(box.app.state.gmail.settings, "gmail_waiting_scan", 3)
    box.set_mail(*[sent(f"s{n}", f"t{n}", ASK, (n + 1) * D) for n in range(5)])
    r = scan(box)
    assert r.truncated and threads(box) == ["t0", "t1", "t2"]
    sec = briefing_items(box).email
    assert (sec.status, sec.reason) == ("partial", "truncated")


def test_not_truncated_when_everything_fits(box):
    box.set_mail(sent("s1", "t1", ASK, 9 * D))
    assert not scan(box).truncated and briefing_items(box).email.status == "ok"


def test_ordering_is_deterministic(box):
    msgs = [sent("a", "tb", ASK, 9 * D), sent("b", "ta", ASK, 9 * D), sent("c", "tc", ASK, 2 * D)]
    seen = set()
    for seed in range(4):
        random.Random(seed).shuffle(msgs)
        box.set_mail(*msgs)
        seen.add(tuple(threads(box)))
    assert seen == {("tc", "ta", "tb")}


def test_waiting_limit_still_applies_to_chat_lookup(box):
    box.set_mail(*[sent(f"s{n}", f"t{n}", ASK, (n + 1) * D) for n in range(4)])
    got = box.portal.call(box.app.state.gmail.waiting, "work", 2)
    assert [s.thread_id for s in got] == ["t0", "t1"]


# ------------------------------------------------------------------ briefing integration


def test_conversation_in_another_category_is_not_duplicated(box):
    box.set_mail(sent("s1", "t1", ASK, 9 * D), received("r1", "t1", "Which version do you need?", 1 * D, unread=True),
                 sent("s2", "t2", ASK, 9 * D))  # fmt: skip
    items = briefing_items(box).email.items
    assert sorted((i.ref_id, i.kind) for i in items) == [("t1", Kind.EMAIL_REPLY), ("t2", Kind.EMAIL_WAITING)]


def test_briefing_is_read_only(box, google):
    box.set_mail(sent("s1", "t1", ASK, 9 * D), received("r1", "t2", "FYI only.", H))
    briefing_items(box)
    assert google.writes() == [] and not google.sent and not any(google.drafts.values())
