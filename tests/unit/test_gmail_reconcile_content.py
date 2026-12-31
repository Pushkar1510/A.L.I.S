"""Reconciling an uncertain send when Gmail replaces BOTH the Message-ID and the Gmail message id at
send (seen on a real mailbox: neither recorded id identifies the sent copy). Evidence is exactly one
SENT, non-draft message in the thread recorded before the send whose decoded content and headers
match the approval in full, with the action's own reply/forward rules. Anything less stays
outcome_unknown. Fake Google only; nothing leaves the process."""

from __future__ import annotations

import base64
import copy
import json
from datetime import timedelta
from email import message_from_bytes, policy

import pytest

from app.core.config import get_settings
from app.services.gmail_send import canonical_body

from .test_approvals import execute
from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_gmail_message_id import ALL_KINDS, ctl, prepare, prepared_events, reconcile
from .test_gmail_send import approve_run, draft, propose_send, sender, sends, with_write  # noqa: F401
from .test_google_integration import NOW, WORK, make_client

pytestmark = pytest.mark.usefixtures("env")


def lost(c, google, kind):
    """An approval whose send Gmail accepted but whose answer was lost: outcome_unknown."""
    a = prepare(c, google, kind)
    google.send_faults = ["timeout_after"]
    out = approve_run(c, a).json()
    assert out["status"] == "outcome_unknown" and out["may_have_happened"] is True
    assert len(google.sent) == 1
    return a


def sent_copy(google):
    return next(m for m in reversed(google.mailboxes[WORK]) if "SENT" in m["labelIds"])


def tamper(google, edit):
    """Change what format=raw returns for the sent copy (as if Gmail held something different)."""
    m = sent_copy(google)
    msg = message_from_bytes(base64.urlsafe_b64decode(m["raw"] + "=" * (-len(m["raw"]) % 4)), policy=policy.default)
    edit(msg)
    m["raw"] = base64.urlsafe_b64encode(msg.as_bytes()).decode().rstrip("=")


def header(name, value):
    def edit(msg):
        del msg[name]
        if value is not None:
            msg[name] = value
    return edit


def body_to(text):
    def edit(msg):
        part = next(p for p in msg.walk() if p.get_content_type() == "text/plain")
        part.set_content(text)
    return edit


def last_evidence(c, a):
    return next(e for e in ctl(c).audit_trail(approval_id=a["id"]) if e.event == "reconcile_evidence")  # newest first


def gmail_writes(google):
    return [(m, u) for m, u in google.requests if m != "GET" and u.startswith("gmail.")]


# ---------------------------------------------------------------- the fake models Gmail's send


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_both_ids_change_at_send(sender, google, kind):
    a = prepare(sender, google, kind)
    assert approve_run(sender, a).json()["status"] == "executed"
    (ev,) = prepared_events(sender, a)
    s, m = google.sent[0], sent_copy(google)
    assert s["message_id"] != ev.details["gmail_message_id_header"] != a["payload"]["message"]["message_id"]
    assert m["id"] == s["gmail_id"] != ev.details["draft_message_id"]
    assert m["threadId"] == ev.details["thread_id"]
    assert "DRAFT" not in m["labelIds"] and a["payload"]["message"]["draft_id"] not in google.drafts[WORK]
    assert all(x["id"] != ev.details["draft_message_id"] for x in google.mailboxes[WORK])  # old draft message gone
    if kind in ("reply", "reply_all"):
        assert m["threadId"] == a["payload"]["message"]["original"]["thread_id"]
    if kind == "forward":
        assert m["threadId"] != a["payload"]["message"]["original"]["thread_id"]


# ---------------------------------------------------------------- confirmation


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_exactly_one_full_match_confirms(sender, google, kind):
    a = lost(sender, google, kind)
    sig = ctl(sender).get(a["id"])
    before = len(gmail_writes(google))
    r = reconcile(sender, a)
    assert r["status"] == "executed" and r["result"]["resolved"] == "happened"
    assert len(gmail_writes(google)) == before and len(sends(google)) == 1  # read-only, no retry
    ev = last_evidence(sender, a).details
    assert ev["decision"] == "happened" and ev["matched_message_id"] == google.sent[0]["gmail_id"]
    assert ev["thread_id"] == prepared_events(sender, a)[0].details["thread_id"]
    after = ctl(sender).get(a["id"])
    assert after.payload_hash == sig.payload_hash and after.account_id == sig.account_id


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_restart_then_reconcile_uses_the_same_evidence(env, google, clock, tokens, monkeypatch, kind):
    monkeypatch.setenv("ALIS_GMAIL_SEND_ENABLED", "true")
    get_settings.cache_clear()
    with make_client(google, clock, tokens) as c:
        with_write(c, google)
        a = lost(c, google, kind)
    with make_client(google, clock, tokens) as c2:  # recover() ran at startup: no resend
        assert c2.get(f"/api/approvals/{a['id']}").json()["status"] == "outcome_unknown"
        assert len(sends(google)) == 1
        assert execute(c2, a).status_code == 409
        r = reconcile(c2, a)
        assert r["status"] == "executed" and r["result"]["resolved"] == "happened"
    assert len(sends(google)) == 1


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_candidate_appearing_later_is_confirmed_then(sender, google, kind):
    a = lost(sender, google, kind)
    m = sent_copy(google)
    google.mailboxes[WORK].remove(m)  # not visible yet
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    google.mailboxes[WORK].append(m)
    assert reconcile(sender, a)["result"]["resolved"] == "happened"
    assert len(sends(google)) == 1


# ---------------------------------------------------------------- anything wrong stays unknown


MISMATCHES = {
    "wrong recipient": header("To", "someone.else@corp.example"),
    "extra cc": header("Cc", "extra@corp.example"),
    "added bcc": header("Bcc", "hidden@corp.example"),
    "missing recipients": header("To", None),
    "wrong subject": header("Subject", "Something else"),
    "wrong sender": header("From", "other@corp.example"),
    "changed amount": body_to("Pricing is 43"),
    "missing body": body_to(""),
}


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("change", MISMATCHES)
def test_matching_thread_but_wrong_content_stays_unknown(sender, google, clock, kind, change):
    a = lost(sender, google, kind)
    tamper(google, MISMATCHES[change])
    for minutes in (0, 60):
        clock.now = NOW + timedelta(minutes=minutes)
        assert reconcile(sender, a)["status"] == "outcome_unknown"
    ev = last_evidence(sender, a).details
    assert ev["decision"] == "unknown" and ev.get("matched_message_id") is None
    assert any(probs for probs in ev["candidates"].values())  # the candidate was checked and refused
    assert len(sends(google)) == 1


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_truncated_or_padded_body_stays_unknown(sender, google, kind):
    a = lost(sender, google, kind)
    body = a["payload"]["message"]["body"]
    tamper(google, body_to(body[: len(body) // 2]))
    assert reconcile(sender, a)["status"] == "outcome_unknown"


@pytest.mark.parametrize("kind", ["reply", "reply_all"])
@pytest.mark.parametrize("hdr", ["In-Reply-To", "References"])
def test_reply_with_wrong_original_relationship_stays_unknown(sender, google, kind, hdr):
    a = lost(sender, google, kind)
    tamper(google, header(hdr, "<someone.else@mail.corp.example>"))
    assert reconcile(sender, a)["status"] == "outcome_unknown"


def test_reply_headers_on_a_sent_new_email_or_forward_stay_unknown(sender, google):
    a = lost(sender, google, "forward")
    tamper(google, header("In-Reply-To", "<orig@mail.corp.example>"))
    assert reconcile(sender, a)["status"] == "outcome_unknown"


def test_forward_found_only_in_the_original_thread_is_not_evidence(sender, google, clock):
    a = lost(sender, google, "forward")
    sent_copy(google)["threadId"] = a["payload"]["message"]["original"]["thread_id"]
    clock.now = NOW + timedelta(minutes=60)
    assert reconcile(sender, a)["status"] == "outcome_unknown"


def test_forward_without_the_forwarded_original_stays_unknown(sender, google):
    a = lost(sender, google, "forward")
    tamper(google, body_to("FYI"))
    assert reconcile(sender, a)["status"] == "outcome_unknown"


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_two_matching_sent_messages_stay_unknown(sender, google, kind):
    a = lost(sender, google, kind)
    twin = copy.deepcopy(sent_copy(google))
    twin["id"] = "msgTWIN"
    google.mailboxes[WORK].append(twin)
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    assert last_evidence(sender, a).details["reason"] == "more than one sent message matches"


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_sent_and_draft_labels_together_stay_unknown(sender, google, kind):
    a = lost(sender, google, kind)
    sent_copy(google)["labelIds"] = ["SENT", "DRAFT"]
    assert reconcile(sender, a)["status"] == "outcome_unknown"


def test_unrelated_sent_message_in_thread_does_not_block_a_real_match(sender, google):
    a = lost(sender, google, "reply")
    real = sent_copy(google)
    other = copy.deepcopy(real)
    other["id"] = "msgOTHER"
    google.mailboxes[WORK].append(other)
    tamper(google, body_to("An earlier, different message"))  # tamper() edits the newest SENT copy: `other`
    assert sent_copy(google) is other and real in google.mailboxes[WORK]
    assert reconcile(sender, a)["result"]["resolved"] == "happened"
    assert last_evidence(sender, a).details["matched_message_id"] == real["id"]


def test_message_without_raw_content_is_not_evidence(sender, google):
    a = lost(sender, google, "send")
    m = sent_copy(google)
    m["raw"] = None
    m["payload"]["parts"] = []  # Gmail returned no decodable content
    assert reconcile(sender, a)["status"] == "outcome_unknown"


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_missing_thread_in_the_record_stays_unknown(sender, google, monkeypatch, kind):
    real = ctl(sender).record_send_prepared
    monkeypatch.setattr(ctl(sender), "record_send_prepared",
                        lambda row, **ids: real(row, **{k: v for k, v in ids.items() if k != "thread_id"}))
    a = lost(sender, google, kind)
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    assert len(sends(google)) == 1


def test_draft_gone_and_no_sent_message_stays_unknown(sender, google, clock):
    a = lost(sender, google, "reply_all")
    google.mailboxes[WORK].remove(sent_copy(google))
    clock.now = NOW + timedelta(minutes=60)
    assert reconcile(sender, a)["status"] == "outcome_unknown"  # a vanished draft proves nothing


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_unsent_draft_is_not_sent_only_after_waiting(sender, google, clock, kind):
    a = prepare(sender, google, kind)
    google.send_faults = ["timeout_unsent"]
    assert approve_run(sender, a).json()["status"] == "outcome_unknown"
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    clock.now = NOW + timedelta(minutes=11)
    r = reconcile(sender, a)
    assert r["status"] == "failed" and r["result"]["resolved"] == "did_not_happen"
    assert google.sent == []


# ---------------------------------------------------------------- audit


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_reconcile_audit_holds_ids_and_check_names_only(sender, google, kind):
    a = lost(sender, google, kind)
    tamper(google, header("Subject", "Leaked subject line"))
    reconcile(sender, a)
    m = a["payload"]["message"]
    text = json.dumps([e.details for e in ctl(sender).audit_trail(approval_id=a["id"])])
    for secret in (m["body"].strip(), m["subject"], *m["to"], "Leaked subject line", *google.access, *google.refresh_tokens):
        assert secret and secret not in text
    ev = last_evidence(sender, a)
    assert ev.approval_id == a["id"] and ev.action_type == f"email.{kind}"
    assert set(ev.details) <= {"thread_id", "candidates", "matched_message_id", "decision", "reason"}
    assert all(set(v) <= {"to", "cc", "bcc", "subject", "body", "attachments", "reply headers", "thread",
                          "forwarded content", "sender", "html", "labels", "no content", "undecodable", "unreadable"}
               for v in ev.details["candidates"].values())  # fmt: skip


# ---------------------------------------------------------------- body canonicalisation


@pytest.mark.parametrize(("approved", "gmail", "same"), [
    ("Hi\nThanks", "Hi\r\nThanks", True),          # CRLF from MIME transport
    ("Hi\nThanks", "Hi\nThanks\n", True),          # the one trailing newline Gmail adds
    ("Hi\nThanks", "Hi\r\nThanks\r\n", True),
    ("Hi\nThanks", "Hi\nThanks\n\n", False),       # more than one: a real difference
    ("Hi\nThanks", "Hi\nThanks ", False),          # trailing spaces are not ignored
    ("Hi\nThanks", "Hi\n Thanks", False),
    ("Hi  there", "Hi there", False),
    ("Pricing is 42", "Pricing is 43", False),
    ("Meet on 5 May", "Meet on 6 May", False),
    ("Long body text", "Long body", False),        # truncated
    ("Hi", "", False),
])  # fmt: skip
def test_canonical_body(approved, gmail, same):
    assert (canonical_body(approved) == canonical_body(gmail)) is same
