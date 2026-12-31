"""Gmail replaces the Message-ID ALIS puts on a draft (seen on a real mailbox, where the first
controlled send was refused safely). ALIS now verifies the draft's content field by field, records
the Message-ID Gmail assigned (and the draft's Gmail message id) durably *before* the single send
request, and reconciles only with those Gmail-assigned identifiers.

Fake Google only; the fake replaces Message-IDs on draft create and update by default, as Gmail does.
Nothing leaves the process.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from app.core.config import get_settings
from app.integrations.google.gmail_mime import parse_raw

from .test_approvals import execute
from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_gmail_reply_send import make, propose, setup_original
from .test_gmail_send import (  # noqa: F401
    MAIL,
    approve_run,
    draft,
    propose_send,
    sender,
    sends,
    with_write,
)
from .test_google_integration import NOW, WORK, make_client

pytestmark = pytest.mark.usefixtures("env")

ALL_KINDS = ["send", "reply", "reply_all", "forward"]
RECON = {"confirm": True}


def ctl(c):
    return c.app.state.drafts.approvals


def prepare(c, google, kind):
    """An approval for one of the four draft actions, made the way ALIS makes it."""
    if kind == "send":
        return propose_send(c, draft(c)["draft_id"])
    setup_original(google)
    return propose(c, make(c, kind), kind)


def draft_header(google, draft_id):
    return parse_raw(google.drafts[WORK][draft_id]["message"]["raw"])


def events(c, a):
    return [e for e in ctl(c).audit_trail(approval_id=a["id"])]


def prepared_events(c, a):
    return [e for e in events(c, a) if e.event == "send_prepared"]


def reconcile(c, a):
    return c.post(f"/api/approvals/{a['id']}/reconcile", json=RECON).json()


# ---------------------------------------------------------------- the fake behaves like Gmail


def test_fake_replaces_message_id_on_create_and_update(sender, google):
    d = draft(sender)
    created = draft_header(google, d["draft_id"])
    assert created.message_id and created.message_id.endswith("@mail.gmail.com>")
    assert created.to == MAIL["to"] and created.subject == MAIL["subject"]
    assert created.body.strip() == MAIL["body"].strip()
    a = propose_send(sender, d["draft_id"])
    assert a["payload"]["message"]["message_id"].startswith("<alis.send.")  # the signed payload keeps ALIS's id
    google.send_faults = ["400"]  # Gmail refuses the send: the rewritten draft stays for inspection
    assert approve_run(sender, a).json()["status"] == "failed"
    updated = draft_header(google, d["draft_id"])
    assert updated.message_id.endswith("@mail.gmail.com>") and updated.message_id != created.message_id
    assert "alis.send" not in updated.message_id
    assert (updated.to, updated.cc, updated.bcc, updated.subject) == (created.to, created.cc, created.bcc, created.subject)
    assert updated.body.strip() == MAIL["body"].strip()


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_assigned_message_id_is_accepted_and_recorded(sender, google, kind):
    a = prepare(sender, google, kind)
    hash_before = ctl(sender).get(a["id"]).payload_hash
    out = approve_run(sender, a).json()
    assert out["status"] == "executed", out
    assert len(google.sent) == 1 and len(sends(google)) == 1
    (ev,) = prepared_events(sender, a)
    det = ev.details
    assert ev.approval_id == a["id"] and ev.account_id == a["account_id"] and ev.action_type == f"email.{kind}"
    assert set(det) == {"draft_id", "gmail_message_id_header", "draft_message_id", "thread_id", "alis_message_id"}
    assert det["draft_id"] == a["payload"]["message"]["draft_id"]
    assert det["gmail_message_id_header"] == out["result"]["message_id_header"]
    # Gmail replaces both ids again at send (seen on a real mailbox): neither identifies the sent copy.
    s = google.sent[0]
    assert s["message_id"] != det["gmail_message_id_header"] and s["gmail_id"] != det["draft_message_id"]
    assert s["draft_message_id"] == det["draft_message_id"] and s["thread_id"] == det["thread_id"]
    assert det["alis_message_id"] == a["payload"]["message"]["message_id"] != det["gmail_message_id_header"]
    # The signed approval itself is never changed to hold Gmail's ids.
    after = ctl(sender).get(a["id"])
    assert after.payload_hash == hash_before
    keep = {k: v for k, v in a["payload"]["message"].items() if k != "body"}  # the body is redacted after sending
    assert {k: after.payload["message"].get(k) for k in keep} == keep


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_audit_holds_ids_only(sender, google, kind):
    a = prepare(sender, google, kind)
    approve_run(sender, a)
    m = a["payload"]["message"]
    text = json.dumps([e.details for e in events(sender, a) if e.event in ("send_prepared", "execution_succeeded")])
    for secret in (m["body"].strip(), m["subject"], *m["to"], *google.access, *google.refresh_tokens):
        assert secret and secret not in text


# ---------------------------------------------------------------- refusals before any send request


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("assigned", [None, "not-a-message-id", "<two@ids> <x@y>", "<bad id@x>", ""])
def test_missing_or_malformed_assigned_id_refuses(sender, google, kind, assigned):
    a = prepare(sender, google, kind)
    google.assigned_message_id = lambda n: assigned
    out = approve_run(sender, a).json()
    assert out["status"] == "failed" and out["may_have_happened"] is False
    assert sends(google) == [] and google.sent == []
    assert prepared_events(sender, a) == []


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_audit_write_failure_means_no_send(sender, google, monkeypatch, kind):
    a = prepare(sender, google, kind)

    def broken(*_a, **_k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(ctl(sender), "record_send_prepared", broken)
    out = approve_run(sender, a).json()
    assert out["status"] == "failed" and out["may_have_happened"] is False
    assert sends(google) == [] and google.sent == []
    assert a["payload"]["message"]["draft_id"] in google.drafts[WORK]  # left for the user; never deleted


def test_evidence_is_durable_before_the_send_request(sender, google, monkeypatch):
    a = prepare(sender, google, "reply_all")
    seen = []
    real = google._drafts

    def spy(req, path, email):
        if req.method == "POST" and path.endswith("/drafts/send"):
            seen.append(ctl(sender).send_evidence(a["id"]))  # read in its own session: committed
        return real(req, path, email)

    monkeypatch.setattr(google, "_drafts", spy)
    assert approve_run(sender, a).json()["status"] == "executed"
    assert len(seen) == 1 and seen[0] and seen[0]["draft_message_id"] == google.sent[0]["draft_message_id"]


def test_executor_without_recorder_sends_nothing(sender, google):
    from app.services.gmail_send import GmailSendExecutor

    a = prepare(sender, google, "send")
    ex = ctl(sender)._executors["email.send"]
    assert isinstance(ex, GmailSendExecutor)
    ex.approvals, saved = None, ex.approvals
    try:
        out = approve_run(sender, a).json()
    finally:
        ex.approvals = saved
    assert out["status"] == "failed" and sends(google) == []


# ---------------------------------------------------------------- uncertain outcomes and reconciliation


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_timeout_after_accept_is_unknown_never_retried_then_reconciled_by_content(sender, google, kind):
    a = prepare(sender, google, kind)
    google.send_faults = ["timeout_after"]
    out = approve_run(sender, a).json()
    assert out["status"] == "outcome_unknown" and out["may_have_happened"] is True
    ctl(sender).recover(), ctl(sender).sweep()
    assert execute(sender, a).status_code == 409 and len(sends(google)) == 1
    google.queries.clear()
    r = reconcile(sender, a)
    assert r["status"] == "executed" and r["result"]["resolved"] == "happened"
    assert not any("rfc822msgid" in q for q in google.queries)  # no Message-ID is used as evidence
    assert len(sends(google)) == 1


def test_reconcile_after_restart_uses_the_recorded_ids(env, google, clock, tokens, monkeypatch):
    monkeypatch.setenv("ALIS_GMAIL_SEND_ENABLED", "true")
    get_settings.cache_clear()
    with make_client(google, clock, tokens) as c:
        with_write(c, google)
        a = propose_send(c, draft(c)["draft_id"])
        google.send_faults = ["timeout_after"]
        assert approve_run(c, a).json()["status"] == "outcome_unknown"
    with make_client(google, clock, tokens) as c2:  # recover() ran at startup
        assert c2.get(f"/api/approvals/{a['id']}").json()["status"] == "outcome_unknown"
        assert execute(c2, a).status_code == 409
        r = reconcile(c2, a)
        assert r["status"] == "executed" and r["result"]["resolved"] == "happened"
    assert len(sends(google)) == 1


def test_draft_present_and_unsent_is_not_sent_only_after_waiting(sender, google, clock):
    a = prepare(sender, google, "reply")
    google.send_faults = ["timeout_unsent"]
    assert approve_run(sender, a).json()["status"] == "outcome_unknown"
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    clock.now = NOW + timedelta(minutes=11)
    r = reconcile(sender, a)
    assert r["status"] == "failed" and r["result"]["resolved"] == "did_not_happen"
    assert google.sent == []


def test_draft_changed_after_attempt_stays_unknown(sender, google, clock):
    from .test_gmail_send import edit_draft

    a = prepare(sender, google, "send")
    google.send_faults = ["timeout_unsent"]
    assert approve_run(sender, a).json()["status"] == "outcome_unknown"
    did = a["payload"]["message"]["draft_id"]
    edit_draft(google, did, body="Edited by hand afterwards")
    google.drafts[WORK][did]["message"]["id"] = "msgEDITED"  # Gmail gives an edited draft a new message
    clock.now = NOW + timedelta(minutes=60)
    assert reconcile(sender, a)["status"] == "outcome_unknown"  # not the version that was attempted


def test_draft_gone_and_nothing_in_sent_stays_unknown(sender, google, clock):
    a = prepare(sender, google, "forward")
    google.send_faults = ["timeout_unsent"]
    assert approve_run(sender, a).json()["status"] == "outcome_unknown"
    google.drafts[WORK].pop(a["payload"]["message"]["draft_id"])  # the user deleted it
    clock.now = NOW + timedelta(minutes=60)
    assert reconcile(sender, a)["status"] == "outcome_unknown"  # a vanished draft proves nothing


def test_no_recorded_evidence_stays_unknown_even_if_sent(sender, google, monkeypatch):
    # An attempt made by an ALIS that didn't record ids (simulated by a recorder that writes
    # nothing): its outcome is never decided from ALIS's own Message-ID.
    a = prepare(sender, google, "send")
    monkeypatch.setattr(ctl(sender), "record_send_prepared", lambda *a, **k: None)
    google.send_faults = ["timeout_after"]
    assert approve_run(sender, a).json()["status"] == "outcome_unknown"
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    assert len(sends(google)) == 1


def test_sent_message_with_draft_label_is_not_evidence(sender, google):
    a = prepare(sender, google, "send")
    google.send_faults = ["timeout_after"]
    assert approve_run(sender, a).json()["status"] == "outcome_unknown"
    for m in google.mailboxes[WORK]:
        if "SENT" in m["labelIds"]:
            m["labelIds"] = ["SENT", "DRAFT"]  # ambiguous: not clearly a sent message
    assert reconcile(sender, a)["status"] == "outcome_unknown"


def test_one_send_and_one_record_per_draft(sender, google):
    a = prepare(sender, google, "reply_all")
    assert approve_run(sender, a).json()["status"] == "executed"
    assert execute(sender, a).status_code == 409
    assert len(prepared_events(sender, a)) == 1 and len(sends(google)) == 1
