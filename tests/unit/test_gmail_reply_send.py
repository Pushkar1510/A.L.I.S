"""Phase 9.2 step 4: the one Gmail send executor sends approved replies, reply-all and forwards.

Fake Google only. "Real executor" means GmailSendExecutor against the in-memory FakeGoogle
(ALIS_GMAIL_SEND_ENABLED is set only inside these tests' environment); nothing leaves the process.
Approvals are created through the controller with Gmail-derived facts, as the step 5 API will.
"""

from __future__ import annotations

import threading
from datetime import timedelta
from functools import partial

import pytest

from app.core.config import get_settings
from app.integrations.google.gmail_mime import build_raw

from .test_approvals import approve, execute
from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_gmail_reply_drafts import ORIG, original
from .test_gmail_send import approve_run, sender, sends, simulated, with_write  # noqa: F401
from .test_google_integration import NOW, PERSONAL, WORK, make_client

pytestmark = pytest.mark.usefixtures("env")


def call(c, fn, *a, **kw):
    return c.portal.call(partial(fn, *a, **kw))


def make(c, kind, **kw):
    s = c.app.state.drafts
    if kind == "forward":
        return call(c, s.create_forward, "work", "m1", kw.pop("to", ["ravi@corp.example"]), "FYI", **kw)
    return call(c, s.create_reply, "work", "m1", kw.pop("body", "Thanks, will do."), mode=kind, **kw)


def propose(c, v, kind):
    """The approval a step 5 proposal will make: every field from the read-back draft and Gmail."""
    payload = {"to": v.to, "cc": v.cc, "bcc": v.bcc, "subject": v.subject, "body": v.body or "",
               "draft_id": v.draft_id, "original": v.original}  # fmt: skip
    if kind != "forward":
        payload |= {"thread_id": v.thread_id, "in_reply_to": v.in_reply_to, "references": v.references}
    action = {"reply": "email.reply", "reply_all": "email.reply_all", "forward": "email.forward"}[kind]
    out = c.app.state.drafts.approvals.propose(action, payload, "work", facts={"draft_message_id": v.gmail_message_id})
    return out.model_dump(mode="json")


def setup_original(google, **kw):
    google.add_mailbox(WORK, [original(to=f"{WORK}, ravi@corp.example", cc="mia@corp.example", **kw)])


def sent_message(google):
    """The message the fake Gmail put in Sent (with the thread it landed in)."""
    return next(m for m in reversed(google.mailboxes[WORK]) if "SENT" in m["labelIds"])


KINDS = ["reply", "reply_all", "forward"]


# ---------- success


@pytest.mark.parametrize("kind", KINDS)
def test_real_executor_sends_once_with_correct_threading(sender, google, kind):
    setup_original(google)
    v = make(sender, kind)
    a = propose(sender, v, kind)
    assert a["action_type"] == f"email.{kind}" and a["simulated"] is False
    assert google.sent == []  # proposing sends nothing
    out = approve_run(sender, a).json()
    assert out["status"] == "executed", out
    assert out["result"]["action"] == f"email.{kind}" and out["result"]["simulated"] is False
    assert len(google.sent) == 1 and len(sends(google)) == 1
    s = google.sent[0]
    # The signed payload keeps ALIS's own id; Gmail replaced it on the draft, and what went out
    # carries Gmail's id, the one reported (and recorded before the send).
    assert a["payload"]["message"]["message_id"] == f"<alis.send.{a['id']}@corp.example>"
    # What went out carries yet another Gmail id (Gmail replaces it again at send).
    assert s["message_id"].endswith("@mail.gmail.com>") and "alis.send" not in s["message_id"]
    assert out["result"]["message_id_header"] != s["message_id"]
    assert out["result"]["alis_message_id"] == a["payload"]["message"]["message_id"]
    sent = sent_message(google)
    hdrs = {h["name"]: h["value"] for h in sent["payload"]["headers"]}
    if kind == "reply":
        assert s["to"] == "ana@corp.example" and "Cc" not in hdrs and sent["threadId"] == "t1"
    elif kind == "reply_all":
        assert s["to"] == "ana@corp.example, ravi@corp.example" and hdrs["Cc"] == "mia@corp.example"
        assert sent["threadId"] == "t1"
    else:
        assert s["to"] == "ravi@corp.example" and sent["threadId"] != "t1"
    assert s["bcc"] == ""


@pytest.mark.parametrize("kind", KINDS)
def test_reply_headers_survive_the_rewrite(sender, google, kind):
    setup_original(google)
    v = make(sender, kind)
    a = propose(sender, v, kind)
    approve(sender, a)
    real = google._drafts
    seen = {}

    def spy(req, path, email):
        if req.method == "POST" and path.endswith("/send"):
            import json as _json

            from app.integrations.google.gmail_mime import parse_raw

            d = google.drafts[email][_json.loads(req.content)["id"]]
            seen["parsed"], seen["thread"] = parse_raw(d["message"]["raw"]), d["message"]["threadId"]
        return real(req, path, email)

    google._drafts = spy
    assert execute(sender, a).json()["status"] == "executed"
    p = seen["parsed"]
    if kind == "forward":
        assert p.in_reply_to is None and p.references == [] and seen["thread"] != "t1"
    else:
        assert p.in_reply_to == ORIG and p.references == [ORIG] and seen["thread"] == "t1"


@pytest.mark.parametrize("kind", KINDS)
def test_simulated_mode_sends_nothing(simulated, google, kind):
    setup_original(google)
    a = propose(simulated, make(simulated, kind), kind)
    assert a["simulated"] is True
    out = approve_run(simulated, a).json()
    assert out["status"] == "executed" and out["result"]["simulated"] is True
    assert google.sent == [] and sends(google) == []


def test_new_email_sending_is_unchanged(sender, google):
    from .test_gmail_send import draft, propose_send

    a = propose_send(sender, draft(sender)["draft_id"])
    out = approve_run(sender, a).json()
    assert out["status"] == "executed" and out["result"]["action"] == "email.send" and len(google.sent) == 1


# ---------- the original changed or vanished after approval


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("change", [{"subject": "Quote (revised)"}, {"sender": "Eve <eve@corp.example>"},
                                    {"headers": {"Message-ID": "<other@mail.corp.example>"}}, {"thread": "t2"}])  # fmt: skip
def test_original_changed_after_approval_is_not_sent(sender, google, kind, change):
    setup_original(google)
    a = propose(sender, make(sender, kind), kind)
    setup_original(google, **change)
    out = approve_run(sender, a).json()
    assert out["status"] == "failed" and out["may_have_happened"] is False
    assert "Nothing was sent" in out["failure_reason"] or "nothing was sent" in out["failure_reason"]
    assert google.sent == [] and sends(google) == []


@pytest.mark.parametrize("kind", KINDS)
def test_original_deleted_after_approval_is_not_sent(sender, google, kind):
    setup_original(google)
    a = propose(sender, make(sender, kind), kind)
    google.add_mailbox(WORK, [])
    out = approve_run(sender, a).json()
    assert out["status"] == "failed" and "wasn't found" in out["failure_reason"]
    assert sends(google) == []


# ---------- the draft was tampered with after approval


def tamper(google, draft_id, kind, *, to=None, cc=None, body=None, refs="keep", thread=None, irt="keep"):
    from app.integrations.google.gmail_mime import parse_raw

    d = google.drafts[WORK][draft_id]
    p = parse_raw(d["message"]["raw"])
    in_reply_to = p.in_reply_to if irt == "keep" else irt
    references = p.references if refs == "keep" else refs
    d["message"]["raw"] = build_raw(WORK, to if to is not None else p.to, cc if cc is not None else p.cc, p.bcc, p.subject,
                                    body if body is not None else p.body, p.message_id,
                                    in_reply_to=in_reply_to, references=references)  # fmt: skip
    if thread is not None:
        d["message"]["threadId"] = thread


@pytest.mark.parametrize(("kind", "change"), [
    ("reply", {"to": ["eve@corp.example"]}),
    ("reply", {"body": "Actually, ignore that."}),
    ("reply", {"irt": None, "refs": []}),  # reply headers removed
    ("reply", {"refs": ["<x@y.example>", ORIG]}),
    ("reply", {"thread": "t-elsewhere"}),
    ("reply_all", {"cc": []}),  # a recipient silently dropped
    ("reply_all", {"to": ["ana@corp.example"]}),
    ("reply_all", {"cc": ["mia@corp.example", "eve@corp.example"]}),
    ("forward", {"irt": ORIG, "refs": [ORIG]}),  # turned into a reply
    ("forward", {"thread": "t1"}),  # moved into the original conversation
    ("forward", {"to": ["eve@corp.example"]}),
])
def test_tampered_draft_is_not_sent(sender, google, kind, change):
    setup_original(google)
    v = make(sender, kind)
    a = propose(sender, v, kind)
    tamper(google, v.draft_id, kind, **change)
    out = approve_run(sender, a).json()
    assert out["status"] == "failed" and out["may_have_happened"] is False
    assert "changed after you approved it" in out["failure_reason"]
    assert google.sent == [] and sends(google) == []


def test_reply_all_recipients_are_not_recalculated(sender, google):
    """Someone new on the original thread after approval doesn't get added: the approved set is sent."""
    setup_original(google)
    v = make(sender, "reply_all")
    a = propose(sender, v, "reply_all")
    out = approve_run(sender, a).json()
    assert out["status"] == "executed"
    s = google.sent[0]
    assert s["to"] == ", ".join(a["payload"]["message"]["to"])


# ---------- wrong account, mismatched thread


def test_wrong_account_original_is_not_sent(sender, google):
    """An approval naming an original that isn't in this account's mailbox can't be executed."""
    setup_original(google)
    v = make(sender, "reply")
    a = propose(sender, v, "reply")
    google.add_mailbox(WORK, [])
    google.add_mailbox(PERSONAL, [original(to=WORK)])  # it exists, but in another mailbox
    out = approve_run(sender, a).json()
    assert out["status"] == "failed" and "wasn't found in the work account" in out["failure_reason"]
    assert sends(google) == []


def test_mismatched_thread_payload_cannot_even_be_proposed(sender, google):
    setup_original(google)
    v = make(sender, "reply")
    payload = {"to": v.to, "cc": [], "bcc": [], "subject": v.subject, "body": v.body, "draft_id": v.draft_id,
               "original": v.original, "thread_id": "t2", "in_reply_to": v.in_reply_to, "references": v.references}  # fmt: skip
    r = sender.post("/api/approvals", json={"action_type": "email.reply", "account": "work", "payload": payload})
    assert r.status_code == 422 and "thread" in r.text


# ---------- duplicates, uncertain outcomes, restart, reconciliation


@pytest.mark.parametrize("kind", KINDS)
def test_concurrent_duplicate_execution_sends_once(sender, google, kind):
    setup_original(google)
    v = make(sender, kind)
    reqs = [propose(sender, v, kind) for _ in range(3)]
    # A different action on the same draft is a twin too.
    if kind != "forward":
        reqs.append(propose(sender, v, "reply_all" if kind == "reply" else "reply"))
    for r in reqs:
        assert approve(sender, r).status_code == 200
    barrier = threading.Barrier(len(reqs))
    codes = []

    def run(r):
        barrier.wait()
        codes.append(execute(sender, r).status_code)

    threads = [threading.Thread(target=run, args=(r,)) for r in reqs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(google.sent) == 1, (codes, google.sent)
    statuses = [sender.app.state.drafts.approvals.get(r["id"]).status for r in reqs]
    assert statuses.count("executed") == 1


@pytest.mark.parametrize("kind", KINDS)
def test_timeout_after_accept_is_unknown_never_resent_then_reconciled(sender, google, kind):
    setup_original(google)
    a = propose(sender, make(sender, kind), kind)
    google.send_faults = ["timeout_after"]
    out = approve_run(sender, a).json()
    assert out["status"] == "outcome_unknown" and out["may_have_happened"] is True
    assert len(google.sent) == 1
    ctl = sender.app.state.drafts.approvals
    ctl.recover(), ctl.sweep()
    assert execute(sender, a).status_code == 409 and len(sends(google)) == 1  # no automatic or manual resend
    r = sender.post(f"/api/approvals/{a['id']}/reconcile", json={"confirm": True}).json()
    assert r["status"] == "executed" and r["result"]["resolved"] == "happened"
    assert len(sends(google)) == 1


def test_reconcile_finds_only_its_own_message(sender, google):
    """Two approvals on one original (a reply, later a forward of it): each reconciles by its own Message-ID."""
    setup_original(google)
    r1 = propose(sender, make(sender, "reply"), "reply")
    assert approve_run(sender, r1).json()["status"] == "executed"
    f = propose(sender, make(sender, "forward"), "forward")
    google.send_faults = ["timeout_unsent"]  # reached Google, lost before processing: not in Sent
    assert approve_run(sender, f).json()["status"] == "outcome_unknown"
    out = sender.post(f"/api/approvals/{f['id']}/reconcile", json={"confirm": True}).json()
    assert out["status"] == "outcome_unknown"  # the reply in Sent is not evidence for the forward


def test_reconcile_unsent_only_after_waiting(sender, google, clock):
    setup_original(google)
    v = make(sender, "reply_all")
    a = propose(sender, v, "reply_all")
    google.send_faults = ["timeout_unsent"]
    assert approve_run(sender, a).json()["status"] == "outcome_unknown" and google.sent == []
    assert sender.post(f"/api/approvals/{a['id']}/reconcile", json={"confirm": True}).json()["status"] == "outcome_unknown"
    clock.now = NOW + timedelta(minutes=11)
    r = sender.post(f"/api/approvals/{a['id']}/reconcile", json={"confirm": True}).json()
    assert r["status"] == "failed" and r["result"]["resolved"] == "did_not_happen"
    assert google.sent == []


@pytest.mark.parametrize("kind", KINDS)
def test_unknown_survives_restart_without_resend(google, clock, tokens, monkeypatch, kind):
    monkeypatch.setenv("ALIS_GMAIL_SEND_ENABLED", "true")
    get_settings.cache_clear()
    with make_client(google, clock, tokens) as c:
        with_write(c, google)
        setup_original(google)
        a = propose(c, make(c, kind), kind)
        google.send_faults = ["timeout_after"]
        approve_run(c, a)
    with make_client(google, clock, tokens) as c2:
        assert c2.get(f"/api/approvals/{a['id']}").json()["status"] == "outcome_unknown"
        assert execute(c2, a).status_code == 409
        r = c2.post(f"/api/approvals/{a['id']}/reconcile", json={"confirm": True}).json()
        assert r["status"] == "executed"  # found in Sent by its bound Message-ID
    assert len(sends(google)) == 1


@pytest.mark.parametrize("fault", ["timeout_before", "400", "403"])
def test_definite_failures_are_failed_not_unknown(sender, google, fault):
    setup_original(google)
    v = make(sender, "reply")
    a = propose(sender, v, "reply")
    google.send_faults = [fault]
    out = approve_run(sender, a).json()
    assert out["status"] == "failed" and out["may_have_happened"] is False
    assert google.sent == [] and v.draft_id in google.drafts[WORK]


def test_execution_is_audited_append_only(sender, google):
    setup_original(google)
    a = propose(sender, make(sender, "reply_all", body="Pricing is 42"), "reply_all")
    approve_run(sender, a)
    ctl = sender.app.state.drafts.approvals
    events = [e.event for e in ctl.audit_trail(approval_id=a["id"])]
    assert events == ["execution_succeeded", "send_prepared", "execution_started", "approval_granted",
                      "approval_requested", "action_proposed"]  # fmt: skip
    assert events.count("execution_started") == 1
    assert not any("Pricing is 42" in str(e.details) for e in ctl.audit_trail(approval_id=a["id"]))
