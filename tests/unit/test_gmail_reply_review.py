"""Phase 9.2 step 6: the /approvals/{id} review page for new emails, replies, reply-all and forwards.
Fake Google only; sending stays off except where the real executor runs against the fake."""

from __future__ import annotations

import html
import re
from datetime import timedelta

import pytest

from app.api.routes.approvals import _original_problem, _sections

from .test_approvals import approve, execute, tamper
from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_gmail_reply_api import create, prepare, setup
from .test_gmail_reply_drafts import ORIG, original
from .test_gmail_send import approve_run, draft, propose_send, sender, sends, simulated  # noqa: F401
from .test_google_integration import NOW, WORK

pytestmark = pytest.mark.usefixtures("env")


def page(c, a):
    r = c.get(f"/approvals/{a['id']}")
    assert r.status_code == 200, r.text
    return r


def cell(text, label):
    """The escaped content of the table cell for `label`."""
    m = re.search(rf"<tr><th>{re.escape(html.escape(label))}</th><td>(.*?)</td></tr>", text, re.DOTALL)
    assert m, label
    return html.unescape(m.group(1))


def pres(text):
    return [html.unescape(x) for x in re.findall(r"<pre class='(?:mine|quoted)'>(.*?)</pre>", text, re.DOTALL)]


def buttons(text):
    return re.findall(r'data-do="(\w+)"', text)


# ---------- four action types


def test_new_email_review(simulated, google):
    a = propose_send(simulated, draft(simulated)["draft_id"])
    t = page(simulated, a).text
    assert cell(t, "Type") == "New email" and cell(t, "To") == "ana@corp.example"
    assert cell(t, "Cc") == "ravi@corp.example" and cell(t, "Bcc (hidden from the other recipients)") == "boss@corp.example"
    assert cell(t, "Attachments") == "None: no attachments are included"
    assert "Original message" not in t
    assert buttons(t) == ["approve", "reject"]


def test_reply_review_shows_original_thread_and_target(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "reply", body="Thanks Ana,\nI'll send it today.")["draft_id"], "reply")
    t = page(simulated, a).text
    assert cell(t, "Type") == "Reply" and cell(t, "Replying to") == "ana@corp.example"
    assert cell(t, "Original subject") == "Quote" and cell(t, "Original message") == f"m1 · {ORIG}"
    assert cell(t, "Conversation") == "t1" and cell(t, "Addressed to") == "The original sender (From)"
    assert cell(t, "In-Reply-To") == ORIG and cell(t, "References") == ORIG
    assert cell(t, "To") == "ana@corp.example" and cell(t, "Cc") == "—" and cell(t, "Subject") == "Re: Quote"
    assert "".join(pres(t)) == a["payload"]["message"]["body"]  # exactly the bound body, line breaks kept
    assert "Thanks Ana,\nI'll send it today." in pres(t)[0]


def test_reply_with_quote_separates_written_and_quoted(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "reply", body="Done.", quote=True)["draft_id"], "reply")
    t = page(simulated, a).text
    parts = pres(t)
    assert len(parts) == 2 and parts[0] == "Done." and parts[1].lstrip().startswith("On ")
    assert "> Can you send the quote?" in parts[1]
    assert "".join(parts) == a["payload"]["message"]["body"]
    assert "Your reply" in t and "Quoted original" in t and "nothing is left out" in t


def test_reply_all_review_shows_every_recipient_separately(simulated, google):
    setup(google)
    d = create(simulated, "reply_all")
    edit_bcc(google, d["draft_id"], ["audit@corp.example"])
    a = prepare(simulated, d["draft_id"], "reply_all")
    t = page(simulated, a).text
    assert cell(t, "Type") == "Reply all"
    assert cell(t, "To") == "ana@corp.example, ravi@corp.example" and cell(t, "Cc") == "mia@corp.example"
    assert cell(t, "Bcc (hidden from the other recipients)") == "audit@corp.example"  # never hidden from you
    assert a["payload"]["message"]["bcc"] == ["audit@corp.example"]


def edit_bcc(google, draft_id, bcc):
    from app.integrations.google.gmail_mime import build_raw, parse_raw

    dm = google.drafts[WORK][draft_id]["message"]
    p = parse_raw(dm["raw"])
    dm["raw"] = build_raw(WORK, p.to, p.cc, bcc, p.subject, p.body, p.message_id, in_reply_to=p.in_reply_to,
                          references=p.references)  # fmt: skip


@pytest.mark.parametrize(("choice", "label"), [("list", "The mailing list"), ("sender", "The original sender (From)")])
def test_mailing_list_choice_is_visible(simulated, google, choice, label):
    google.add_mailbox(WORK, [original(to="team@lists.corp.example", headers={
        "List-Id": "<team.lists.corp.example>", "List-Post": "<mailto:team@lists.corp.example>"})])  # fmt: skip
    a = prepare(simulated, create(simulated, "reply", list_choice=choice)["draft_id"], "reply")
    t = page(simulated, a).text
    assert cell(t, "Addressed to") == label
    assert a["payload"]["message"]["reply_target"] == choice
    assert a["payload"]["message"]["via_list"] is (choice == "list")


def test_list_reply_to_list_is_shown_as_list(simulated, google):
    google.add_mailbox(WORK, [original(to="team@lists.corp.example", headers={
        "List-Id": "<team.lists.corp.example>", "List-Post": "<mailto:team@lists.corp.example>",
        "Reply-To": "team@lists.corp.example"})])  # fmt: skip
    a = prepare(simulated, create(simulated, "reply")["draft_id"], "reply")
    assert cell(page(simulated, a).text, "Addressed to") == "The mailing list"


def test_forward_review(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "forward", to=["lee@corp.example", "kim@corp.example"],
                                  intro="Lee, Kim: see Ana's request.")["draft_id"], "forward")  # fmt: skip
    t = page(simulated, a).text
    assert cell(t, "Type") == "Forward" and cell(t, "Forwarding") == "ana@corp.example"
    assert cell(t, "Original subject") == "Quote" and cell(t, "Original date") == NOW.strftime("%a, %d %b %Y %H:%M:%S +0000")
    assert cell(t, "Original message") == f"m1 · {ORIG}" and cell(t, "Original conversation") == "t1"
    assert cell(t, "Forward to (you chose these)") == "lee@corp.example, kim@corp.example"
    assert "new conversation" in cell(t, "Conversation")
    intro, fwd = pres(t)
    assert intro.strip() == "Lee, Kim: see Ana's request." and fwd.startswith("---------- Forwarded message ---------")
    assert "Can you send the quote?" in fwd and "From: Ana Gomez <ana@corp.example>" in fwd
    assert intro + fwd == a["payload"]["message"]["body"]
    assert "Your introduction" in t and "Forwarded email" in t


def test_forward_without_intro(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "forward")["draft_id"], "forward")
    parts = pres(page(simulated, a).text)
    assert len(parts) == 1 and parts[0] == a["payload"]["message"]["body"]


# ---------- untrusted content


INJECT = ('<script>alert(1)</script><img src=x onerror=alert(2)><iframe src="https://evil.example"></iframe>'
          '</pre></td></tr><button data-do="execute">Run</button>"\'><a href="javascript:alert(3)">x</a>')  # fmt: skip


def test_html_and_script_in_original_are_inert(simulated, google):
    setup(google, subject=f"Quote {INJECT[:60]}", body=f"Hi,\n{INJECT}\nBye",
          sender='"<b>Ana</b><script>x()</script>" <ana@corp.example>')  # fmt: skip
    a = prepare(simulated, create(simulated, "forward", intro=INJECT)["draft_id"], "forward")
    r = page(simulated, a)
    t = r.text
    for bad in ("<script>alert", "<img", "<iframe", "<a href", 'href="javascript', "<b>Ana", "<script>x()"):
        assert bad not in t, bad
    assert t.count('data-do="') == 2  # only the page's own Approve / Reject; none injected
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in t
    assert len(re.findall(r"<script nonce=", t)) == 1 and t.count("<script") == 1
    csp = r.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "img-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]


def test_long_body_is_not_truncated(simulated, google):
    long = "\n".join(f"Line {i}: " + "x" * 80 for i in range(200))  # ~18 KB, just under the forwarding limit
    setup(google, body=long)
    a = prepare(simulated, create(simulated, "forward")["draft_id"], "forward")
    parts = pres(page(simulated, a).text)
    assert "".join(parts) == a["payload"]["message"]["body"] and "Line 199: " in parts[-1] and len(parts[-1]) > 18_000


# ---------- missing or corrupted metadata, wrong account


def test_original_problem_detection():
    good = {"gmail_id": "m1", "thread_id": "t1", "message_id": ORIG, "sender": "ana@corp.example", "subject": "Q", "date": ""}
    assert _original_problem({"original": good, "thread_id": "t1"}, "email.reply") is None
    assert _original_problem({}, "email.send") is None
    assert "missing" in _original_problem({}, "email.reply")
    assert "missing" in _original_problem({"original": "m1"}, "email.forward")
    assert "malformed" in _original_problem({"original": {**good, "message_id": "bad"}}, "email.forward")
    assert "malformed" in _original_problem({"original": {"gmail_id": "m1"}}, "email.reply_all")
    assert "conversation" in _original_problem({"original": good, "thread_id": "t2"}, "email.reply")


def test_sections_join_to_the_exact_body():
    for action, body in (("email.forward", "Intro\n\n---------- Forwarded message ---------\nFrom: a\n\nx"),
                         ("email.reply", "Hi\n\nOn Mon, a@b wrote:\n> q\n>"), ("email.reply", "No quote\n> not one"),
                         ("email.send", "Plain")):  # fmt: skip
        assert "".join(t for _, _, t in _sections(action, body)) == body


def test_corrupted_original_in_stored_request_has_no_controls(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "reply")["draft_id"], "reply")
    payload = {**a["payload"], "message": {**a["payload"]["message"], "original": {"gmail_id": "m1"}}}
    tamper(simulated, a["id"], payload=payload)
    t = page(simulated, a).text
    assert "altered outside ALIS" in t and buttons(t) == []
    assert approve(simulated, a).status_code == 403 and google.sent == []  # integrity failure


def test_wrong_account_request_has_no_controls(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "reply")["draft_id"], "reply")
    tamper(simulated, a["id"], account_id="00000000-0000-0000-0000-000000000000")
    t = page(simulated, a).text
    assert buttons(t) == []  # the altered record fails its integrity check: no controls at all
    assert approve(simulated, a).status_code == 403


def test_request_for_a_removed_account_cannot_be_approved_from_the_page(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "reply")["draft_id"], "reply")
    assert simulated.post("/api/accounts/work/disconnect", json={}).status_code == 200
    t = page(simulated, a).text
    assert "approve" not in buttons(t) and "execute" not in buttons(t)


def test_unknown_approval_is_not_found(simulated):
    assert simulated.get("/approvals/00000000-0000-0000-0000-000000000000").status_code == 404


# ---------- lifecycle and statuses


def test_viewing_never_approves_or_executes(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "reply_all")["draft_id"], "reply_all")
    for _ in range(5):
        page(simulated, a)
        simulated.get(f"/api/approvals/{a['id']}")
        simulated.get(f"/api/gmail/work/sends/{a['id']}")
    assert simulated.get(f"/api/approvals/{a['id']}").json()["status"] == "pending"
    events = [e.event for e in simulated.app.state.drafts.approvals.audit_trail(approval_id=a["id"])]
    assert events == ["approval_requested", "action_proposed"]
    assert google.sent == [] and sends(google) == []


def test_approve_then_execute_are_separate(sender, google):
    setup(google)
    a = prepare(sender, create(sender, "reply")["draft_id"], "reply")
    assert approve(sender, a).json()["status"] == "approved"
    t = page(sender, a).text
    assert buttons(t) == ["execute", "cancel"] and google.sent == []  # approving didn't send
    assert "really sends it from your Gmail account" in t
    assert execute(sender, a).json()["status"] == "executed" and len(google.sent) == 1
    t = page(sender, a).text
    assert buttons(t) == [] and cell(t, "Status") == "executed"


def test_approve_needs_the_exact_hash(simulated, google):
    setup(google)
    a = prepare(simulated, create(simulated, "forward")["draft_id"], "forward")
    assert approve(simulated, a, h="0" * 64).status_code == 403
    assert simulated.get(f"/api/approvals/{a['id']}").json()["status"] == "pending"
    assert f'hash = "{a["payload_hash"]}"' in page(simulated, a).text  # the page approves exactly what it shows


@pytest.mark.parametrize("kind", ["reply", "reply_all", "forward"])
def test_reject_and_cancel(simulated, google, kind):
    setup(google)
    a = prepare(simulated, create(simulated, kind)["draft_id"], kind)
    assert simulated.post(f"/api/approvals/{a['id']}/reject", json={"confirm": True}).json()["status"] == "rejected"
    t = page(simulated, a).text
    assert buttons(t) == [] and cell(t, "Status") == "rejected"
    d = create(simulated, kind)
    b = prepare(simulated, d["draft_id"], kind)
    approve(simulated, b)
    assert simulated.post(f"/api/approvals/{b['id']}/cancel", json={"confirm": True}).json()["status"] == "cancelled"
    t = page(simulated, b).text
    assert buttons(t) == [] and cell(t, "Status") == "cancelled"
    assert execute(simulated, b).status_code == 409 and google.sent == []


def test_expired_review_is_read_only(simulated, google, clock):
    setup(google)
    a = prepare(simulated, create(simulated, "reply")["draft_id"], "reply")
    clock.now = NOW + timedelta(minutes=16)
    t = page(simulated, a).text
    assert cell(t, "Status") == "expired" and buttons(t) == []
    assert approve(simulated, a).status_code == 409


def test_failed_review_is_read_only(sender, google):
    setup(google)
    a = prepare(sender, create(sender, "forward")["draft_id"], "forward")
    google.add_mailbox(WORK, [])  # original deleted before running
    approve_run(sender, a)
    t = page(sender, a).text
    assert cell(t, "Status") == "failed" and buttons(t) == []


def test_outcome_unknown_display(sender, google):
    setup(google)
    a = prepare(sender, create(sender, "reply_all")["draft_id"], "reply_all")
    google.send_faults = ["timeout_after"]
    approve_run(sender, a)
    t = page(sender, a).text
    assert cell(t, "Status") == "outcome_unknown" and "It may have happened" in t and "won't be retried" in t
    assert buttons(t) == ["resolve", "resolve"] and "execute" not in buttons(t)
    assert len(sends(google)) == 1


# ---------- headers and request protections


def test_review_page_security_headers(simulated, google):
    setup(google)
    r = page(simulated, prepare(simulated, create(simulated, "reply")["draft_id"], "reply"))
    h = r.headers
    assert h["cache-control"] == "no-store" and h["x-frame-options"] == "DENY" and h["x-content-type-options"] == "nosniff"
    assert h["referrer-policy"] == "no-referrer" and "frame-ancestors 'none'" in h["content-security-policy"]
    assert "ya29" not in r.text and "refresh" not in r.text.lower()


@pytest.mark.parametrize("headers", [{"Host": "evil.example"}, {"Host": "127.0.0.1.nip.io"}])
def test_review_page_refuses_foreign_host(simulated, google, headers):
    setup(google)
    a = prepare(simulated, create(simulated, "reply")["draft_id"], "reply")
    r = simulated.get(f"/approvals/{a['id']}", headers=headers)
    assert r.status_code == 403 and "ana@corp.example" not in r.text


@pytest.mark.parametrize("act", ["approve", "execute", "reject", "cancel"])
@pytest.mark.parametrize("headers", [{"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"},
                                     {"Host": "evil.example"}])  # fmt: skip
def test_lifecycle_actions_refuse_cross_origin(simulated, google, act, headers):
    setup(google)
    a = prepare(simulated, create(simulated, "reply")["draft_id"], "reply")
    if act in ("execute", "cancel"):
        approve(simulated, a)
    body = {"payload_hash": a["payload_hash"], "confirm": True} if act == "approve" else {"confirm": True}
    before = simulated.get(f"/api/approvals/{a['id']}").json()["status"]
    assert simulated.post(f"/api/approvals/{a['id']}/{act}", json=body, headers=headers).status_code == 403
    assert simulated.get(f"/api/approvals/{a['id']}").json()["status"] == before
    assert google.sent == []
