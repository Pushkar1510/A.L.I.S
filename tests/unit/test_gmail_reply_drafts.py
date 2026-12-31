"""Phase 9.2 step 3: DraftService reply, reply-all and forward drafts. Fake Google only; sending
is switched off and nothing is ever sent (every test checks that no drafts.send call was made)."""

from __future__ import annotations

from functools import partial

import pytest

from app.integrations.google.gmail_mime import parse_raw
from app.services.errors import InvalidOperationError
from app.services.gmail_drafts import (
    FORWARD_MARKER,
    DraftCheckFailed,
    NeedsClarification,
)

from .fake_google import gmail_message
from .test_gmail_integration import clock, connect_both, env, google, tokens  # noqa: F401
from .test_gmail_send import simulated, with_write  # noqa: F401
from .test_google_integration import NOW, PERSONAL, WORK

ORIG = "<CAorig.1@mail.corp.example>"


def original(id_="m1", thread="t1", sender="Ana Gomez <ana@corp.example>", to=WORK, cc=None, subject="Quote",
             body="Hi,\n\nCan you send the quote?\n\nAna", headers=None, attachments=(), labels=("INBOX",)):  # fmt: skip
    h = {"Message-ID": ORIG if id_ == "m1" else f"<{id_}@mail.corp.example>", **(headers or {})}
    return gmail_message(id_, thread, sender, to, subject, body, NOW, labels=labels, cc=cc, extra_headers=h,
                         attachments=list(attachments))  # fmt: skip


@pytest.fixture
def svc(simulated, google):
    """(client, DraftService, call) with the original in the work mailbox."""
    google.add_mailbox(WORK, [original()])
    s = simulated.app.state.drafts

    def call(fn, *a, **kw):
        return simulated.portal.call(partial(fn, *a, **kw))

    return simulated, s, call


def stored(google, draft_id, email=WORK):
    d = google.drafts[email][draft_id]
    return parse_raw(d["message"]["raw"]), d["message"]["threadId"]


def no_sends(google):
    assert google.sent == [] and not any(u.endswith("/drafts/send") for _, u in google.writes())


# ---------- reply / reply-all


def test_reply_draft_is_threaded_and_from_gmail_headers(svc, google):
    c, s, call = svc
    v = call(s.create_reply, "work", "m1", "Sure, I'll send it today.", expected_thread="t1")
    p, thread = stored(google, v.draft_id)
    assert v.kind == "reply" and thread == "t1" == v.thread_id
    assert p.to == ["ana@corp.example"] and p.cc == [] and p.bcc == []
    assert p.subject == "Re: Quote" and p.in_reply_to == ORIG and p.references == [ORIG]
    assert p.body.strip() == "Sure, I'll send it today."  # not quoted unless asked
    assert v.original == {"gmail_id": "m1", "thread_id": "t1", "message_id": ORIG, "sender": "ana@corp.example",
                          "subject": "Quote", "date": NOW.strftime("%a, %d %b %Y %H:%M:%S +0000")}  # fmt: skip
    assert v.sent is False
    no_sends(google)


def test_reply_quotes_only_when_asked(svc, google):
    c, s, call = svc
    v = call(s.create_reply, "work", "m1", "Done.", quote=True)
    body = stored(google, v.draft_id)[0].body
    assert body.startswith("Done.\n\nOn ") and "ana@corp.example wrote:\n> Hi,\n>\n> Can you send the quote?" in body


def test_reply_all_keeps_everyone_but_me(svc, google):
    c, s, call = svc
    google.add_mailbox(WORK, [original(to=f"Me <{WORK.upper()}>, ravi@corp.example", cc="Mia <mia@corp.example>, ana@corp.example",
                                       headers={"References": "<a@x.example> " + ORIG})])  # fmt: skip
    v = call(s.create_reply, "work", "m1", "Thanks all.", mode="reply_all")
    p, thread = stored(google, v.draft_id)
    assert v.kind == "reply_all" and p.to == ["ana@corp.example", "ravi@corp.example"] and p.cc == ["mia@corp.example"]
    assert v.removed_own == [WORK] and thread == "t1"
    assert p.references == ["<a@x.example>", ORIG]  # existing chain kept, original not repeated
    # The same original as a plain reply goes only to the sender.
    r = call(s.create_reply, "work", "m1", "Thanks.", mode="reply")
    assert stored(google, r.draft_id)[0].to == ["ana@corp.example"] and stored(google, r.draft_id)[0].cc == []
    no_sends(google)


def test_reply_uses_reply_to(svc, google):
    c, s, call = svc
    google.add_mailbox(WORK, [original(headers={"Reply-To": "Sales Desk <desk@corp.example>"})])
    v = call(s.create_reply, "work", "m1", "Okay.")
    assert stored(google, v.draft_id)[0].to == ["desk@corp.example"]


def test_mailing_list_reply_asks_instead_of_guessing(svc, google):
    c, s, call = svc
    google.add_mailbox(WORK, [original(to="team@lists.corp.example", headers={
        "List-Id": "<team.lists.corp.example>", "List-Post": "<mailto:team@lists.corp.example>"})])  # fmt: skip
    with pytest.raises(NeedsClarification) as e:
        call(s.create_reply, "work", "m1", "Agreed.")
    assert e.value.options == {"sender": ["ana@corp.example"], "list": ["team@lists.corp.example"]}
    assert google.drafts.get(WORK, {}) == {}  # nothing was created while it was ambiguous
    v = call(s.create_reply, "work", "m1", "Agreed.", list_choice="list")
    assert stored(google, v.draft_id)[0].to == ["team@lists.corp.example"] and v.via_list


def test_empty_reply_refused(svc, google):
    c, s, call = svc
    with pytest.raises(InvalidOperationError, match="empty"):
        call(s.create_reply, "work", "m1", "   ")
    assert google.drafts.get(WORK, {}) == {}


# ---------- original integrity


def test_message_of_another_account_is_not_found(svc, google):
    c, s, call = svc
    google.add_mailbox(PERSONAL, [original(id_="m9", thread="t9")])  # only in another mailbox
    with pytest.raises(InvalidOperationError, match="wasn't found in the work account"):
        call(s.create_reply, "work", "m9", "Hi")
    with pytest.raises(InvalidOperationError, match="wasn't found"):
        call(s.create_forward, "work", "m9", ["ravi@corp.example"])
    assert google.drafts.get(WORK, {}) == {} and google.drafts.get(PERSONAL, {}) == {}


def test_missing_original(svc, google):
    c, s, call = svc
    for bad in ("nope", "m1/../x"):
        with pytest.raises(InvalidOperationError):
            call(s.create_reply, "work", bad, "Hi")
    assert google.drafts.get(WORK, {}) == {}


def test_mismatched_thread_refused(svc, google):
    c, s, call = svc
    with pytest.raises(InvalidOperationError, match="isn't part of the conversation"):
        call(s.create_reply, "work", "m1", "Hi", expected_thread="t2")
    with pytest.raises(InvalidOperationError, match="isn't part of the conversation"):
        call(s.create_forward, "work", "m1", ["ravi@corp.example"], expected_thread="t2")
    assert google.drafts.get(WORK, {}) == {}


def test_original_without_message_id_refused(svc, google):
    c, s, call = svc
    raw = original()
    raw["payload"]["headers"] = [h for h in raw["payload"]["headers"] if h["name"] != "Message-ID"]
    google.add_mailbox(WORK, [raw])
    with pytest.raises(InvalidOperationError, match="Message-ID"):
        call(s.create_reply, "work", "m1", "Hi")


def test_cannot_reply_to_a_draft(svc, google):
    c, s, call = svc
    google.add_mailbox(WORK, [original(labels=("DRAFT",))])
    with pytest.raises(InvalidOperationError, match="drafts"):
        call(s.create_reply, "work", "m1", "Hi")


@pytest.mark.parametrize("change", [
    {"thread": "t2"}, {"sender": "Eve <eve@corp.example>"}, {"subject": "Quote (updated)"},
    {"headers": {"Message-ID": "<other@mail.corp.example>"}},
])
def test_changed_original_is_detected(svc, google, change):
    c, s, call = svc
    v = call(s.create_reply, "work", "m1", "Hi")
    google.add_mailbox(WORK, [original(**change)])
    with pytest.raises(InvalidOperationError):
        call(s.verify_original, "work", v.original)


def test_unchanged_original_verifies(svc, google):
    c, s, call = svc
    v = call(s.create_reply, "work", "m1", "Hi")
    call(s.verify_original, "work", v.original)  # no error


def test_deleted_original_is_detected(svc, google):
    c, s, call = svc
    v = call(s.create_reply, "work", "m1", "Hi")
    google.add_mailbox(WORK, [])
    with pytest.raises(InvalidOperationError, match="wasn't found"):
        call(s.verify_original, "work", v.original)


def test_needs_write_permission(env, google, clock, tokens):
    from .test_google_integration import make_client

    with make_client(google, clock, tokens) as c:
        connect_both(c, google)  # read-only Gmail, no gmail_write
        google.add_mailbox(WORK, [original()])
        s = c.app.state.drafts
        with pytest.raises(Exception, match="drafts"):
            c.portal.call(partial(s.create_reply, "work", "m1", "Hi"))
    assert google.writes() == []


# ---------- forward


def test_forward_is_a_new_thread_with_the_original_kept(svc, google):
    c, s, call = svc
    google.add_mailbox(WORK, [original(cc="mia@corp.example")])
    v = call(s.create_forward, "work", "m1", ["ravi@corp.example"], "Ravi, see Ana's request below.")
    p, thread = stored(google, v.draft_id)
    assert v.kind == "forward" and thread != "t1" and v.thread_id == thread
    assert p.in_reply_to is None and p.references == []  # no reply headers
    assert p.to == ["ravi@corp.example"] and p.subject == "Fwd: Quote"
    intro, _, rest = p.body.partition(FORWARD_MARKER)
    assert intro.strip() == "Ravi, see Ana's request below."
    assert "From: Ana Gomez <ana@corp.example>" in rest and "Subject: Quote" in rest and f"To: {WORK}" in rest
    assert "Cc: mia@corp.example" in rest and "Date: " in rest and "Can you send the quote?" in rest
    # The approval facts still bind the original message and its thread.
    assert v.original["gmail_id"] == "m1" and v.original["thread_id"] == "t1" and v.original["sender"] == "ana@corp.example"
    assert v.original["subject"] == "Quote"
    no_sends(google)


def test_forward_needs_explicit_destination(svc, google):
    c, s, call = svc
    with pytest.raises(InvalidOperationError, match="address to forward"):
        call(s.create_forward, "work", "m1", [])
    with pytest.raises(InvalidOperationError):
        call(s.create_forward, "work", "m1", ["not an address"])
    assert google.drafts.get(WORK, {}) == {}


def test_forward_with_attachments_refused(svc, google):
    c, s, call = svc
    google.add_mailbox(WORK, [original(attachments=[("quote.pdf", "application/pdf", 2048)])])
    with pytest.raises(InvalidOperationError, match=r"1 attachment\(s\) \(quote.pdf\).*won't forward it without them"):
        call(s.create_forward, "work", "m1", ["ravi@corp.example"])
    assert google.drafts.get(WORK, {}) == {}
    # Replying is fine: a reply doesn't carry the attachments anyway.
    assert call(s.create_reply, "work", "m1", "Got it, thanks.").kind == "reply"


# ---------- read-back verification


def test_readback_mismatch_is_reported_not_hidden(svc, google, monkeypatch):
    c, s, call = svc
    real = s.api.get_draft

    async def tampered(token, draft_id, fmt="raw"):
        d = await real(token, draft_id, fmt)
        d["message"] = {**d["message"], "threadId": "t-somewhere-else"}
        return d

    monkeypatch.setattr(s.api, "get_draft", tampered)
    with pytest.raises(DraftCheckFailed, match="thread"):
        call(s.create_reply, "work", "m1", "Hi")
    no_sends(google)


def test_readback_detects_changed_recipients(svc, google, monkeypatch):
    c, s, call = svc
    from app.integrations.google.gmail_mime import build_raw

    real = s.api.get_draft

    async def tampered(token, draft_id, fmt="raw"):
        d = await real(token, draft_id, fmt)
        d["message"]["raw"] = build_raw(WORK, ["eve@corp.example"], [], [], "Re: Quote", "Hi", "<x.1@corp.example>",
                                        in_reply_to=ORIG, references=[ORIG])  # fmt: skip
        return d

    monkeypatch.setattr(s.api, "get_draft", tampered)
    with pytest.raises(DraftCheckFailed, match="to"):
        call(s.create_reply, "work", "m1", "Hi")


def test_reply_drafts_are_audited_without_content(svc, google):
    c, s, call = svc
    call(s.create_reply, "work", "m1", "Secret pricing: 42")
    from sqlalchemy import select

    from app.db.models import AuditEvent

    with s.approvals.db.session() as sess:
        logs = [(r.action_type, str(r.details)) for r in sess.scalars(select(AuditEvent))]
    assert any(a == "email.draft" and "'kind': 'reply'" in d for a, d in logs)
    assert not any("Secret pricing" in d for _, d in logs)
