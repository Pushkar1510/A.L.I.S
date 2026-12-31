"""Phase 9.2 step 5: reply, reply-all and forward through the Gmail drafts API and the central
approval controller. Fake Google only; sending stays switched off (approved sends are simulated),
except where a test explicitly uses the real executor against the fake."""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.integrations.google.gmail_mime import build_raw, parse_raw

from .test_approvals import approve, execute
from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_gmail_reply_drafts import ORIG, original
from .test_gmail_send import approve_run, draft, propose_send, sender, sends, simulated  # noqa: F401
from .test_google_integration import NOW, PERSONAL, WORK

pytestmark = pytest.mark.usefixtures("env")
BASE = "/api/gmail/work"


def setup(google, **kw):
    google.add_mailbox(WORK, [original(to=f"{WORK}, ravi@corp.example", cc="mia@corp.example", **kw)])


def create(c, kind, expect=201, message="m1", **body):
    path = {"reply": "reply", "reply_all": "reply-all", "forward": "forward"}[kind]
    if kind == "forward":
        body.setdefault("to", ["lee@corp.example"])
    else:
        body.setdefault("body", "Thanks, I'll send it today.")
    r = c.post(f"{BASE}/messages/{message}/{path}", json=body)
    assert r.status_code == expect, r.text
    return r.json()


def prepare(c, draft_id, kind, expect=202, original_id="m1"):
    action = {"reply": "email.reply", "reply_all": "email.reply_all", "forward": "email.forward"}[kind]
    r = c.post(f"{BASE}/drafts/{draft_id}/send", json={"action": action, "original_message_id": original_id})
    assert r.status_code == expect, r.text
    return r.json()


def no_sends(google):
    assert google.sent == [] and sends(google) == []


KINDS = ["reply", "reply_all", "forward"]


# ---------- draft creation


def test_reply_draft_via_api(simulated, google):
    setup(google)
    d = create(simulated, "reply", expected_thread_id="t1")
    assert d["kind"] == "reply" and d["to"] == ["ana@corp.example"] and d["cc"] == [] and d["thread_id"] == "t1"
    assert d["subject"] == "Re: Quote" and d["in_reply_to"] == ORIG and d["references"] == [ORIG]
    assert d["original"]["gmail_id"] == "m1" and d["sent"] is False
    no_sends(google)


def test_reply_all_draft_via_api(simulated, google):
    setup(google)
    d = create(simulated, "reply_all")
    assert d["kind"] == "reply_all" and d["to"] == ["ana@corp.example", "ravi@corp.example"]
    assert d["cc"] == ["mia@corp.example"] and d["removed_own"] == [WORK] and d["thread_id"] == "t1"
    no_sends(google)


def test_forward_draft_via_api(simulated, google):
    setup(google)
    d = create(simulated, "forward", intro="Lee, see below.")
    assert d["kind"] == "forward" and d["to"] == ["lee@corp.example"] and d["thread_id"] != "t1"
    assert d["in_reply_to"] is None and d["references"] == [] and d["subject"] == "Fwd: Quote"
    assert d["body"].startswith("Lee, see below.") and "From: Ana Gomez <ana@corp.example>" in d["body"]
    no_sends(google)


def test_missing_and_wrong_account_original(simulated, google):
    setup(google)
    google.add_mailbox(PERSONAL, [original(id_="m9", thread="t9")])  # exists only in another mailbox
    for kind in KINDS:
        assert "wasn't found in the work account" in create(simulated, kind, 422, message="m9")["detail"]
        create(simulated, kind, 422, message="nope")
    assert google.drafts.get(WORK, {}) == {}


def test_mismatched_expected_thread(simulated, google):
    setup(google)
    for kind in KINDS:
        assert "isn't part of the conversation" in create(simulated, kind, 422, expected_thread_id="t2")["detail"]
    assert google.drafts.get(WORK, {}) == {}


def test_mailing_list_needs_clarification(simulated, google):
    google.add_mailbox(WORK, [original(to="team@lists.corp.example", headers={
        "List-Id": "<team.lists.corp.example>", "List-Post": "<mailto:team@lists.corp.example>"})])  # fmt: skip
    r = create(simulated, "reply", 409)
    assert r["status"] == "needs_clarification" and r["retry_with"] == "list_choice" and r["draft_created"] is False
    assert r["options"] == {"sender": ["ana@corp.example"], "list": ["team@lists.corp.example"]}
    assert google.drafts.get(WORK, {}) == {}
    d = create(simulated, "reply", list_choice="sender")
    assert d["to"] == ["ana@corp.example"]
    # And the chosen form can be prepared for approval.
    assert prepare(simulated, d["draft_id"], "reply")["status"] == "pending"


def test_forward_with_attachments_refused(simulated, google):
    setup(google, attachments=[("quote.pdf", "application/pdf", 2048)])
    assert "won't forward it without them" in create(simulated, "forward", 422)["detail"]
    assert google.drafts.get(WORK, {}) == {}


def test_forward_of_oversized_email_refused(simulated, google):
    setup(google, body="x" * 200_000)
    assert "too long" in create(simulated, "forward", 422)["detail"]


@pytest.mark.parametrize(("kind", "body"), [
    ("reply", {}), ("reply", {"body": ""}), ("reply", {"body": "x", "to": ["eve@corp.example"]}),
    ("reply", {"body": "x", "subject": "Override"}), ("reply", {"body": "x", "thread_id": "t9"}),
    ("reply", {"body": "x", "in_reply_to": "<x@y>"}), ("reply", {"body": "x", "cc": ["eve@corp.example"]}),
    ("reply", {"body": "x", "list_choice": "everyone"}), ("reply", {"body": "x", "expected_thread_id": "../t"}),
    ("reply_all", {"body": "x", "bcc": ["eve@corp.example"]}), ("reply_all", {"body": "x", "sender": "x@y.example"}),
    ("forward", {"to": []}), ("forward", {"intro": "x"}), ("forward", {"to": ["not an address"]}),
    ("forward", {"to": ["a@corp.example"], "references": ["<x@y>"]}),
    ("forward", {"to": ["a@corp.example"], "subject": "Override"}),
    ("forward", {"to": ["a@corp.example"], "attachments": []}),
])
def test_invalid_incomplete_or_unknown_fields_refused(simulated, google, kind, body):
    setup(google)
    path = {"reply": "reply", "reply_all": "reply-all", "forward": "forward"}[kind]
    r = simulated.post(f"{BASE}/messages/m1/{path}", json=body)
    assert r.status_code == 422, (body, r.text)
    assert google.drafts.get(WORK, {}) == {}


def test_bad_message_id_in_path(simulated, google):
    setup(google)
    assert simulated.post(f"{BASE}/messages/m1%2F..%2Fx/reply", json={"body": "x"}).status_code in (404, 422)


# ---------- approval preparation


@pytest.mark.parametrize("kind", KINDS)
def test_prepare_approval_binds_everything(simulated, google, kind):
    setup(google)
    d = create(simulated, kind)
    a = prepare(simulated, d["draft_id"], kind)
    assert a["action_type"] == f"email.{kind}" and a["status"] == "pending" and a["approval_required"] is True
    assert a["sent"] is False and a["draft_id"] == d["draft_id"]
    assert a["recipients"] == {"to": d["to"], "cc": d["cc"], "bcc": d["bcc"]}
    m = a["payload"]["message"]
    assert m["original"] == d["original"] and m["subject"] == d["subject"] and m["draft_id"] == d["draft_id"]
    assert m["message_id"] == f"<alis.send.{a['id']}@corp.example>" and m["from"] == WORK
    if kind == "forward":
        assert "thread_id" not in m and "in_reply_to" not in m
    else:
        assert m["thread_id"] == "t1" and m["in_reply_to"] == ORIG and m["references"] == [ORIG]
    assert a["integrity"] == "ok"
    no_sends(google)
    # Status lookup through the drafts API.
    st = simulated.get(f"{BASE}/sends/{a['id']}").json()
    assert st["id"] == a["id"] and st["status"] == "pending"


@pytest.mark.parametrize("kind", KINDS)
def test_approved_and_executed_in_simulated_mode_sends_nothing(simulated, google, kind):
    setup(google)
    a = prepare(simulated, create(simulated, kind)["draft_id"], kind)
    out = approve_run(simulated, a).json()
    assert out["status"] == "executed" and out["result"]["simulated"] is True
    no_sends(google)


def test_action_type_must_match_the_draft(simulated, google):
    setup(google)
    reply, reply_all, fwd = (create(simulated, k)["draft_id"] for k in KINDS)
    # A reply-all draft can't be approved as a reply (or vice versa), nor a forward as a reply.
    assert "as a reply to" in prepare(simulated, reply_all, "reply", 422)["detail"]
    assert "as a reply-all to" in prepare(simulated, reply, "reply_all", 422)["detail"]
    assert "wasn't prepared by ALIS as a reply" in prepare(simulated, fwd, "reply", 422)["detail"]
    assert "wasn't prepared by ALIS as a forward" in prepare(simulated, reply, "forward", 422)["detail"]
    # Nor as a plain new email (its reply headers would be dropped).
    r = simulated.post(f"{BASE}/drafts/{reply}/send")
    assert r.status_code == 422 and "is a reply" in r.text
    # A threaded action needs its original, and a new email can't have one.
    assert simulated.post(f"{BASE}/drafts/{reply}/send", json={"action": "email.reply"}).status_code == 422
    assert simulated.post(f"{BASE}/drafts/{fwd}/send", json={"original_message_id": "m1"}).status_code == 422
    assert simulated.post(f"{BASE}/drafts/{fwd}/send", json={"action": "email.bulk"}).status_code == 422
    assert simulated.post(f"{BASE}/drafts/{fwd}/send", json={"action": "email.forward", "original_message_id": "m1",
                                                              "to": ["eve@corp.example"]}).status_code == 422  # fmt: skip
    assert simulated.get("/api/approvals").json() in ([], {"approvals": []}) or all(
        x["status"] != "pending" for x in (simulated.get("/api/approvals").json() or []))  # fmt: skip


def test_draft_must_answer_the_named_original(simulated, google):
    google.add_mailbox(WORK, [original(), original(id_="m2", thread="t2", subject="Other")])
    d = create(simulated, "reply")
    assert prepare(simulated, d["draft_id"], "reply", 422, original_id="m2")["detail"]
    f = create(simulated, "forward")
    assert "wasn't prepared by ALIS as a forward" in prepare(simulated, f["draft_id"], "forward", 422, original_id="m2")["detail"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("change", [{"subject": "Quote (revised)"}, {"sender": "Eve <eve@corp.example>"},
                                    {"headers": {"Message-ID": "<other@mail.corp.example>"}}, {"thread": "t2"}])  # fmt: skip
def test_original_modified_before_approval(simulated, google, kind, change):
    setup(google)
    d = create(simulated, kind)
    setup(google, **change)
    prepare(simulated, d["draft_id"], kind, 422)
    no_sends(google)


@pytest.mark.parametrize("kind", KINDS)
def test_original_deleted_before_approval(simulated, google, kind):
    setup(google)
    d = create(simulated, kind)
    google.add_mailbox(WORK, [])
    assert "wasn't found" in prepare(simulated, d["draft_id"], kind, 422)["detail"]


def edit(google, draft_id, **over):
    dm = google.drafts[WORK][draft_id]["message"]
    p = parse_raw(dm["raw"])
    f = {"to": p.to, "cc": p.cc, "bcc": p.bcc, "subject": p.subject, "body": p.body, "irt": p.in_reply_to, "refs": p.references}
    f.update(over)
    dm["raw"] = build_raw(WORK, f["to"], f["cc"], f["bcc"], f["subject"], f["body"], p.message_id,
                          in_reply_to=f["irt"], references=f["refs"])  # fmt: skip
    if "thread" in over:
        dm["threadId"] = over["thread"]


@pytest.mark.parametrize(("kind", "change", "expect"), [
    ("reply", {"to": ["eve@corp.example"]}, 422),
    ("reply", {"irt": None, "refs": []}, 422),
    ("reply", {"subject": "Something else"}, 422),
    ("reply", {"thread": "t-other"}, 422),
    ("reply_all", {"cc": []}, 422),
    ("forward", {"irt": ORIG, "refs": [ORIG]}, 422),
    ("forward", {"thread": "t1"}, 422),
    ("forward", {"body": "Just my words, no forwarded email"}, 422),
])
def test_modified_draft_before_approval_is_refused(simulated, google, kind, change, expect):
    setup(google)
    d = create(simulated, kind)
    edit(google, d["draft_id"], **change)
    prepare(simulated, d["draft_id"], kind, expect)


def test_edited_body_gets_its_own_approval_with_that_body(simulated, google):
    """A body edited in Gmail is legitimate; what's approved is exactly what the draft says now."""
    setup(google)
    d = create(simulated, "reply")
    a = prepare(simulated, d["draft_id"], "reply")
    edit(google, d["draft_id"], body="Edited in Gmail.")
    b = prepare(simulated, d["draft_id"], "reply")
    assert b["id"] != a["id"] and b["payload"]["message"]["body"].strip() == "Edited in Gmail."
    assert b["payload_hash"] != a["payload_hash"]


@pytest.mark.parametrize("kind", KINDS)
def test_duplicate_requests_reuse_the_open_approval(simulated, google, kind):
    setup(google)
    d = create(simulated, kind)
    a, b = prepare(simulated, d["draft_id"], kind), prepare(simulated, d["draft_id"], kind)
    assert a["id"] == b["id"]


def test_expired_approval_does_not_send(sender, google, clock):
    setup(google)
    a = prepare(sender, create(sender, "reply")["draft_id"], "reply")
    approve(sender, a)
    clock.now = NOW + timedelta(hours=1)
    assert execute(sender, a).status_code == 409
    no_sends(google)


def test_real_executor_sends_once_after_api_preparation(sender, google):
    """End to end with the real executor against the fake: exactly one send, in the thread."""
    setup(google)
    d = create(sender, "reply_all")
    a = prepare(sender, d["draft_id"], "reply_all")
    assert google.sent == []
    out = approve_run(sender, a).json()
    assert out["status"] == "executed" and len(google.sent) == 1 and len(sends(google)) == 1
    assert sender.post(f"{BASE}/drafts/{d['draft_id']}/send",
                       json={"action": "email.reply_all", "original_message_id": "m1"}).status_code == 422  # draft gone  # fmt: skip
    assert len(sends(google)) == 1


def test_status_lookup_is_account_scoped(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "forward")["draft_id"], "forward")
    assert simulated.get(f"/api/gmail/personal/sends/{a['id']}").status_code in (404, 422)


# ---------- browser and host protections on the new routes


NEW = [("POST", f"{BASE}/messages/m1/reply", {"body": "x"}), ("POST", f"{BASE}/messages/m1/reply-all", {"body": "x"}),
       ("POST", f"{BASE}/messages/m1/forward", {"to": ["a@corp.example"]}),
       ("POST", f"{BASE}/drafts/r1/send", {"action": "email.reply", "original_message_id": "m1"})]  # fmt: skip


@pytest.mark.parametrize(("method", "url", "body"), NEW)
@pytest.mark.parametrize("headers", [{"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"},
                                     {"Origin": "null"}, {"Host": "evil.example", "Origin": "http://evil.example"},
                                     {"Host": "127.0.0.1.nip.io"}])  # fmt: skip
def test_new_routes_refuse_cross_origin_and_foreign_host(simulated, google, method, url, body, headers):
    setup(google)
    before = len(google.requests)
    r = simulated.request(method, url, json=body, headers=headers)
    assert r.status_code == 403, (headers, r.status_code, r.text)
    assert len(google.requests) == before  # Gmail was never contacted
    no_sends(google)


@pytest.mark.parametrize(("method", "url", "body"), NEW)
def test_new_routes_refuse_form_posts_and_are_no_store(simulated, google, method, url, body):
    setup(google)
    r = simulated.request(method, url, content=b"body=x", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code in (403, 415, 422)
    ok = simulated.request(method, url, json=body)
    assert "no-store" in ok.headers.get("cache-control", "")


def test_no_body_content_in_logs(simulated, google, caplog):
    import logging

    caplog.set_level(logging.DEBUG)
    setup(google, body="Confidential figures: 9999")
    d = create(simulated, "forward", intro="Secret intro 1234")
    prepare(simulated, d["draft_id"], "forward")
    assert "9999" not in caplog.text and "Secret intro 1234" not in caplog.text and "ya29" not in caplog.text


# ---------- Phase 9.1 regression


def test_new_email_api_unchanged(simulated, google):
    d = draft(simulated)
    a = propose_send(simulated, d["draft_id"])
    assert a["action_type"] == "email.send" and a["status"] == "pending" and a["approval_required"] is True
    assert a["recipients"]["to"] == ["ana@corp.example"] and a["original"] is None
    # An explicit email.send body is the same thing.
    b = simulated.post(f"{BASE}/drafts/{d['draft_id']}/send", json={"action": "email.send"}).json()
    assert b["id"] == a["id"]
    no_sends(google)


def test_draft_not_created_by_alis_cannot_be_sent_as_a_reply(simulated, google):
    """A reply draft written elsewhere (e.g. in Gmail) has no ALIS creation record: refused, not guessed."""
    setup(google)
    d = create(simulated, "reply")
    google.drafts[WORK]["r-foreign"] = {**google.drafts[WORK][d["draft_id"]], "id": "r-foreign"}
    assert "wasn't prepared by ALIS" in prepare(simulated, "r-foreign", "reply", 422)["detail"]
