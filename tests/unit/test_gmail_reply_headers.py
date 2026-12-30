"""Phase 9.2 steps 1-2: reply/forward payloads, the shared draft fingerprint, reply headers and
recipients, and threadId on drafts. Pure functions and fake Google only; nothing is sent."""

from __future__ import annotations

import json
from datetime import timedelta

import httpx
import pytest
from pydantic import ValidationError

from app.integrations.google.gmail_mime import build_raw, msg_ids, parse_raw
from app.integrations.google.gmail_reply import (
    AmbiguousRecipients,
    ReplyError,
    addresses,
    forward_subject,
    reply_recipients,
    reply_subject,
    thread_headers,
)
from app.integrations.google.gmail_write import GmailWriteAPI
from app.security import payloads as P
from app.security.policy import REGISTRY, ActionType, Policy, PolicyEngine

from .fake_google import COMPOSE, GMAIL, gmail_message
from .test_approvals import approve, client, execute, propose, tamper, work  # noqa: F401
from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_google_integration import NOW, WORK

ME = "pushkar@corp.example"
ORIG_ID = "<CAorig.1@mail.example>"
ORIGINAL = {"gmail_id": "m1", "thread_id": "t1", "message_id": ORIG_ID, "sender": "ana@corp.example",
            "subject": "Quote", "date": "Mon, 28 Dec 2026 09:00:00 +0000"}  # fmt: skip


def reply_payload(**over):
    p = {"to": ["ana@corp.example"], "subject": "Re: Quote", "body": "Thanks, Ana.", "draft_id": "r1",
         "original": ORIGINAL, "thread_id": "t1", "in_reply_to": ORIG_ID, "references": ["<a@x.example>", ORIG_ID]}  # fmt: skip
    p.update(over)
    return p


def fwd_payload(**over):
    p = {"to": ["ravi@corp.example"], "subject": "Fwd: Quote", "body": "FYI\n\n---------- Forwarded message ---------",
         "draft_id": "r2", "original": ORIGINAL}  # fmt: skip
    p.update(over)
    return p


# ---------- step 1: policy and payloads


def test_reply_all_is_its_own_confirmed_external_action():
    eng = PolicyEngine()
    for a in (ActionType.EMAIL_REPLY, ActionType.EMAIL_REPLY_ALL, ActionType.EMAIL_FORWARD):
        assert eng.evaluate(a).policy == Policy.CONFIRM
        assert REGISTRY[a].external and not REGISTRY[a].reversible
    assert ActionType.EMAIL_REPLY_ALL != ActionType.EMAIL_REPLY
    assert P.PAYLOADS[ActionType.EMAIL_REPLY_ALL] is P.EmailReplyAll
    assert P.DRAFT_ACTIONS == {ActionType.EMAIL_SEND, ActionType.EMAIL_REPLY, ActionType.EMAIL_REPLY_ALL,
                               ActionType.EMAIL_FORWARD}  # fmt: skip


def test_reply_payload_binds_original_thread_and_headers():
    clean = P.validate_payload(ActionType.EMAIL_REPLY, reply_payload())
    assert clean["original"]["gmail_id"] == "m1" and clean["thread_id"] == "t1"
    assert clean["in_reply_to"] == ORIG_ID and clean["references"][-1] == ORIG_ID
    # Each bound field changes the hash.
    base = P.payload_hash("a", "email.reply", "acc", clean, "n")
    for change in ({"thread_id": "t2", "original": {**ORIGINAL, "thread_id": "t2"}},
                   {"original": {**ORIGINAL, "gmail_id": "m9"}}, {"to": ["ana@corp.example", "x@corp.example"]},
                   {"body": "Thanks, Ana!"}, {"references": [ORIG_ID]}):  # fmt: skip
        other = P.validate_payload(ActionType.EMAIL_REPLY, reply_payload(**change))
        assert P.payload_hash("a", "email.reply", "acc", other, "n") != base
    # The same content as reply-all is a different approval.
    assert P.payload_hash("a", "email.reply_all", "acc", clean, "n") != base


@pytest.mark.parametrize("bad", [
    {"thread_id": "t2"},  # not the original's thread
    {"in_reply_to": "<other@x.example>"},  # doesn't answer the original
    {"references": ["<a@x.example>"]},  # doesn't end with the original
    {"references": [ORIG_ID, ORIG_ID]},  # duplicated
    {"references": []},
    {"in_reply_to": "not-a-msgid"},
    {"references": ["<a@x.example>\r\nBcc: evil@x.example", ORIG_ID]},
    {"original": {**ORIGINAL, "message_id": "<x@y>\nBcc: evil@x.example"}},
    {"original": {**ORIGINAL, "subject": "Quote\r\nBcc: evil@x.example"}},
    {"draft_id": None}, {"draft_id": "../drafts"}, {"subject": ""},
    {"headers": {"X-Evil": "1"}},  # unknown fields are refused
])
def test_reply_payload_rejects_inconsistent_or_injected_headers(bad):
    with pytest.raises((ValidationError, ValueError)):
        P.validate_payload(ActionType.EMAIL_REPLY, reply_payload(**bad))


def test_forward_payload_cannot_carry_reply_headers():
    assert P.validate_payload(ActionType.EMAIL_FORWARD, fwd_payload())["original"]["gmail_id"] == "m1"
    for extra in ({"thread_id": "t1"}, {"in_reply_to": ORIG_ID}, {"references": [ORIG_ID]}):
        with pytest.raises(ValidationError):
            P.validate_payload(ActionType.EMAIL_FORWARD, fwd_payload(**extra))
    with pytest.raises(ValidationError):
        P.validate_payload(ActionType.EMAIL_FORWARD, fwd_payload(to=[]))  # an explicit destination is required


def test_one_in_flight_action_per_draft_across_action_types(work, google):
    """Once any action on a draft has started (or its outcome is unknown), no other send, reply,
    reply-all or forward of that draft can be prepared or executed: same guard as Phase 9.1."""
    first = propose(work, "email.reply", reply_payload(draft_id="rX"))
    other = propose(work, "email.reply_all", reply_payload(draft_id="rX"))  # pending twins may coexist
    svc = work.app.state.services.approvals
    acc_id = svc.get(first["id"]).account_id
    assert {a.id for a in svc.open_sends_for_draft(acc_id, "rX")} == {first["id"], other["id"]}
    tamper(work, first["id"], status="outcome_unknown")  # as if its send had been lost in flight
    for action, payload in (("email.reply", reply_payload(draft_id="rX", body="Different text")),
                            ("email.reply_all", reply_payload(draft_id="rX")),
                            ("email.forward", fwd_payload(draft_id="rX")),
                            ("email.send", {"to": ["ana@corp.example"], "subject": "Hi", "body": "x", "draft_id": "rX"})):  # fmt: skip
        r = work.post("/api/approvals", json={"action_type": action, "account": "work", "payload": payload})
        assert r.status_code == 409, (action, r.text)
    assert approve(work, other).status_code == 200
    r = execute(work, other)
    assert r.status_code == 409 and "outcome is unknown" in r.text
    assert google.writes() == []  # nothing reached Gmail
    # Another draft is independent.
    assert propose(work, "email.forward", fwd_payload(draft_id="rY"))["status"] == "pending"


def test_reply_approvals_get_a_bound_message_id(work):
    a = propose(work, "email.reply_all", reply_payload(draft_id="rZ"))
    msg = a["payload"]["message"]
    assert msg["message_id"] == f"<alis.send.{a['id']}@corp.example>"
    assert msg["in_reply_to"] == ORIG_ID and msg["thread_id"] == "t1" and msg["original"]["gmail_id"] == "m1"


# ---------- step 2: MIME


def test_reply_mime_round_trip():
    raw = build_raw(ME, ["ana@corp.example"], [], [], "Re: Quote", "Thanks", "<alis.send.1@corp.example>",
                    in_reply_to=ORIG_ID, references=["<a@x.example>", ORIG_ID])  # fmt: skip
    p = parse_raw(raw)
    assert p.in_reply_to == ORIG_ID and p.references == ["<a@x.example>", ORIG_ID]
    plain = parse_raw(build_raw(ME, ["ana@corp.example"], [], [], "Hi", "x", "<alis.send.2@corp.example>"))
    assert plain.in_reply_to is None and plain.references == []


@pytest.mark.parametrize("kw", [
    {"in_reply_to": "<x@y>\r\nBcc: evil@x.example", "references": ["<x@y>"]},
    {"in_reply_to": ORIG_ID, "references": [ORIG_ID, ORIG_ID]},
    {"in_reply_to": ORIG_ID, "references": []},
    {"in_reply_to": None, "references": [ORIG_ID]},
])
def test_reply_mime_refuses_bad_headers(kw):
    with pytest.raises(ValueError):
        build_raw(ME, ["ana@corp.example"], [], [], "Re: Quote", "x", "<alis.send.1@corp.example>", **kw)


def test_msg_ids_dedupes_and_drops_junk():
    assert msg_ids("<a@x> <b@y>\r\n <a@x> junk <c d@z> <e@w>") == ["<a@x>", "<b@y>", "<e@w>"]


# ---------- step 2: thread headers


def test_references_extend_existing_without_duplicates():
    h = {"message-id": ORIG_ID, "references": f"<a@x.example> <b@x.example> <a@x.example> {ORIG_ID}"}
    t = thread_headers("m1", "t1", h)
    assert t.in_reply_to == ORIG_ID and t.references == ["<a@x.example>", "<b@x.example>", ORIG_ID]
    # No References: use its In-Reply-To; no history at all: just the original.
    assert thread_headers("m1", "t1", {"message-id": ORIG_ID, "in-reply-to": "<p@x.example>"}).references == ["<p@x.example>", ORIG_ID]
    assert thread_headers("m1", "t1", {"message-id": ORIG_ID}).references == [ORIG_ID]


def test_references_are_capped_keeping_the_original_last():
    many = " ".join(f"<r{i}@x.example>" for i in range(300))
    refs = thread_headers("m1", "t1", {"message-id": ORIG_ID, "references": many}).references
    assert len(refs) == 100 and refs[-1] == ORIG_ID and refs[-2] == "<r299@x.example>"


def test_original_must_be_in_the_expected_thread_and_have_a_message_id():
    with pytest.raises(ReplyError, match="isn't part of the conversation"):
        thread_headers("m1", "t1", {"message-id": ORIG_ID}, expected_thread="t2")
    for bad in ({}, {"message-id": "no-brackets"}, {"message-id": "<x@y>\r\nBcc: e@x"}):
        with pytest.raises(ReplyError, match="Message-ID"):
            thread_headers("m1", "t1", bad)
    with pytest.raises(ReplyError):
        thread_headers("", "t1", {"message-id": ORIG_ID})


@pytest.mark.parametrize(("orig", "re_", "fwd"), [
    ("Quote", "Re: Quote", "Fwd: Quote"), ("Re: Quote", "Re: Quote", "Fwd: Re: Quote"),
    ("RE: re:  Quote", "Re: Quote", "Fwd: RE: re:  Quote"), ("Fwd: Quote", "Re: Fwd: Quote", "Fwd: Quote"),
    ("", "Re:", "Fwd:"),
])
def test_subject_prefixes(orig, re_, fwd):
    assert reply_subject(orig) == re_ and forward_subject(orig) == fwd


# ---------- step 2: recipients

OWN = {ME, "p.alias@corp.example"}


def hdr(**kw):
    return {k.replace("_", "-"): v for k, v in kw.items()}


def test_reply_uses_reply_to_then_from():
    assert reply_recipients(hdr(**{"from": "Ana <ana@corp.example>"}, to=ME), OWN, "reply").to == ["ana@corp.example"]
    r = reply_recipients(hdr(**{"from": "ana@corp.example"}, reply_to="Desk <Desk@Corp.example>", to=ME), OWN, "reply")
    assert r.to == ["desk@corp.example"] and r.cc == []


def test_reply_all_preserves_everyone_but_me_case_insensitively():
    h = hdr(**{"from": '"Ana, Sales" <Ana@Corp.Example>'}, to=f"Pushkar <{ME.upper()}>, ravi@corp.example, ANA@corp.example",
            cc="p.alias@corp.example, Mia <mia@corp.example>, Ravi <RAVI@corp.example>")  # fmt: skip
    r = reply_recipients(h, OWN, "reply_all")
    assert r.to == ["ana@corp.example", "ravi@corp.example"] and r.cc == ["mia@corp.example"]
    assert r.removed_own == sorted(OWN)
    # A plain reply never silently becomes reply-all.
    assert reply_recipients(h, OWN, "reply").to == ["ana@corp.example"] and reply_recipients(h, OWN, "reply").cc == []


def test_bcc_is_never_copied():
    h = hdr(**{"from": "ana@corp.example"}, to=ME, bcc="secret@corp.example")
    r = reply_recipients(h, OWN, "reply_all")
    assert "secret@corp.example" not in r.to + r.cc


def test_reply_to_own_sent_message_goes_to_its_recipients():
    h = hdr(**{"from": ME}, to="ana@corp.example", cc="mia@corp.example")
    assert reply_recipients(h, OWN, "reply").to == ["ana@corp.example"]
    r = reply_recipients(h, OWN, "reply_all")
    assert r.to == ["ana@corp.example"] and r.cc == ["mia@corp.example"]


def test_nobody_but_me_is_refused():
    with pytest.raises(ReplyError, match="nobody"):
        reply_recipients(hdr(**{"from": ME}, to=ME), OWN, "reply_all")
    with pytest.raises(ReplyError):
        reply_recipients(hdr(**{"from": "ana@corp.example"}), set(), "reply")


LIST = hdr(**{"from": "Ana <ana@corp.example>"}, to="team@lists.corp.example", cc="mia@corp.example",
           list_id="<team.lists.corp.example>", list_post="<mailto:team@lists.corp.example>")  # fmt: skip


def test_list_message_reply_is_ambiguous_unless_chosen():
    with pytest.raises(AmbiguousRecipients) as e:
        reply_recipients(LIST, OWN, "reply")
    assert e.value.options == {"sender": ["ana@corp.example"], "list": ["team@lists.corp.example"]}
    assert reply_recipients(LIST, OWN, "reply", "sender").to == ["ana@corp.example"]
    r = reply_recipients(LIST, OWN, "reply", "list")
    assert r.to == ["team@lists.corp.example"] and r.via_list


def test_list_reply_to_list_is_respected():
    h = {**LIST, "reply-to": "team@lists.corp.example"}
    r = reply_recipients(h, OWN, "reply")
    assert r.to == ["team@lists.corp.example"] and r.via_list


def test_list_reply_all_keeps_the_list_once():
    r = reply_recipients(LIST, OWN, "reply_all")
    assert r.to == ["ana@corp.example", "team@lists.corp.example"] and r.cc == ["mia@corp.example"] and r.via_list


def test_list_without_post_address_cannot_reply_to_list():
    h = {k: v for k, v in LIST.items() if k != "list-post"}
    with pytest.raises(ReplyError):
        reply_recipients(h, OWN, "reply", "list")


def test_addresses_parses_display_names_and_skips_invalid():
    assert addresses('"Doe, J" <J@X.example>, bad, <k@y.example>', "j@x.example") == ["j@x.example", "k@y.example"]


# ---------- step 2: threadId on drafts (write client + fake Gmail)


async def test_write_client_sends_thread_id_only_when_given():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"id": "r1", "message": {"id": "m", "threadId": "t1"}})

    api = GmailWriteAPI(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "https://gmail.test")
    await api.create_draft("tok", "raw")
    await api.create_draft("tok", "raw", thread_id="t1")
    await api.update_draft("tok", "r1", "raw", thread_id="t1")
    assert seen == [{"message": {"raw": "raw"}}, {"message": {"raw": "raw", "threadId": "t1"}},
                    {"id": "r1", "message": {"raw": "raw", "threadId": "t1"}}]  # fmt: skip
    with pytest.raises(ValueError):
        await api.create_draft("tok", "raw", thread_id="t1/../x")


async def test_fake_gmail_threads_only_matching_replies(google):
    google.mailboxes.setdefault(WORK, []).append(
        gmail_message("m1", "t1", "ana@corp.example", WORK, "Quote", "Hi", NOW, extra_headers={"Message-ID": ORIG_ID}))
    tok = "test-access-token"
    google.access[tok] = (WORK, NOW + timedelta(hours=1))
    google.token_scopes[tok] = {GMAIL, COMPOSE}
    api = GmailWriteAPI(httpx.AsyncClient(transport=google.transport()), "https://gmail.googleapis.com/gmail/v1")
    reply = build_raw(WORK, ["ana@corp.example"], [], [], "Re: Quote", "x", "<alis.d.1@corp.example>",
                      in_reply_to=ORIG_ID, references=[ORIG_ID])  # fmt: skip
    d = await api.create_draft(tok, reply, thread_id="t1")
    assert d["message"]["threadId"] == "t1"
    assert (await api.update_draft(tok, d["id"], reply, thread_id="t1"))["message"]["threadId"] == "t1"
    assert (await api.update_draft(tok, d["id"], reply))["message"]["threadId"] != "t1"  # dropped threadId leaves the thread
    plain = build_raw(WORK, ["ana@corp.example"], [], [], "Fwd: Quote", "x", "<alis.d.2@corp.example>")
    assert (await api.create_draft(tok, plain, thread_id="t1"))["message"]["threadId"] != "t1"
    assert (await api.create_draft(tok, plain))["message"]["threadId"] != "t1"
