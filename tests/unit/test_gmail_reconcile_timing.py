"""Phase 9.2 review fixes, fake Google only.

F1: a matching sent message confirms a send only once the recorded draft is gone (Gmail removes a
    draft when it sends it); a match while the draft still exists is contradictory: unknown.
F2: a candidate must not predate the attempt: its internalDate must be no earlier than the first
    `execution_started` audit event minus CLOCK_SKEW (30 s); no usable time means no match.
F3: an executed approval can't run again, for every action, with a correctly formed request.
"""

from __future__ import annotations

import copy
from datetime import timedelta

import pytest

from app.security.policy import ActionType
from app.services.gmail_send import CLOCK_SKEW

from .test_approvals import execute
from .test_gmail_integration import clock, env, google, tokens  # noqa: F401
from .test_gmail_message_id import ALL_KINDS, ctl, prepare, prepared_events, reconcile
from .test_gmail_reconcile_content import last_evidence, lost, sent_copy
from .test_gmail_send import approve_run, sender, sends  # noqa: F401
from .test_google_integration import NOW, WORK

pytestmark = pytest.mark.usefixtures("env")


def ms(when):
    return str(int(when.timestamp() * 1000))


def started(c, a):
    return ctl(c)._started_at(a["id"])


def restore_draft(google, c, a):
    """Put the recorded draft back, unchanged and unsent (as if Gmail hadn't removed it)."""
    ev = prepared_events(c, a)[0].details
    google.drafts[WORK][ev["draft_id"]] = {"id": ev["draft_id"], "message": {
        "id": ev["draft_message_id"], "threadId": ev["thread_id"], "labelIds": ["DRAFT"], "raw": ""}}  # fmt: skip


# ---------------------------------------------------------------- F1: the draft must be gone


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_match_while_draft_still_exists_stays_unknown(sender, google, clock, kind):
    a = lost(sender, google, kind)
    restore_draft(google, sender, a)
    for minutes in (0, 60):  # never not_happened either: the evidence contradicts itself
        clock.now = NOW + timedelta(minutes=minutes)
        assert reconcile(sender, a)["status"] == "outcome_unknown"
    ev = last_evidence(sender, a).details
    assert ev["decision"] == "unknown" and ev["reason"] == "a sent message matches but the draft still exists"
    assert ev.get("matched_message_id") is None and len(sends(google)) == 1


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_match_with_draft_gone_is_confirmed(sender, google, kind):
    a = lost(sender, google, kind)
    assert a["payload"]["message"]["draft_id"] not in google.drafts[WORK]
    r = reconcile(sender, a)
    assert r["status"] == "executed" and r["result"]["resolved"] == "happened"
    assert last_evidence(sender, a).details["matched_message_id"] == google.sent[0]["gmail_id"]


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_draft_still_there_and_no_sent_message_keeps_the_ten_minute_rule(sender, google, clock, kind):
    a = prepare(sender, google, kind)
    google.send_faults = ["timeout_unsent"]
    assert approve_run(sender, a).json()["status"] == "outcome_unknown"
    for minutes, status in ((0, "outcome_unknown"), (9, "outcome_unknown"), (11, "failed")):
        clock.now = NOW + timedelta(minutes=minutes)
        assert reconcile(sender, a)["status"] == status
    assert google.sent == []


# ---------------------------------------------------------------- F2: not older than the attempt


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize(("offset", "confirmed"), [
    (-(CLOCK_SKEW + timedelta(seconds=1)), False),   # clearly before the attempt began
    (-timedelta(hours=1), False),
    (-(CLOCK_SKEW - timedelta(seconds=1)), True),    # within the clock-skew allowance
    (timedelta(0), True),
    (timedelta(minutes=5), True),                     # after the attempt began
])  # fmt: skip
def test_candidate_must_not_predate_the_attempt(sender, google, kind, offset, confirmed):
    a = lost(sender, google, kind)
    sent_copy(google)["internalDate"] = ms(started(sender, a).replace(tzinfo=NOW.tzinfo) + offset)
    r = reconcile(sender, a)
    if confirmed:
        assert r["status"] == "executed" and r["result"]["resolved"] == "happened"
    else:
        assert r["status"] == "outcome_unknown"
        assert list(last_evidence(sender, a).details["candidates"].values()) == [["too old"]]


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("value", [None, "", "abc", "-5", "1.5", "99999999999999999", True])
def test_missing_or_malformed_internal_date_stays_unknown(sender, google, kind, value):
    a = lost(sender, google, kind)
    m = sent_copy(google)
    if value is None:
        m.pop("internalDate")
    else:
        m["internalDate"] = value
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    assert list(last_evidence(sender, a).details["candidates"].values()) == [["date"]]


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_missing_attempt_start_stays_unknown(sender, google, monkeypatch, kind):
    a = lost(sender, google, kind)
    monkeypatch.setattr(ctl(sender), "_started_at", lambda _id: None)
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    assert last_evidence(sender, a).details["reason"] == "attempt start time unknown"


@pytest.mark.parametrize("kind", ["reply", "reply_all"])
def test_old_identical_reply_does_not_confirm_a_newer_attempt(sender, google, clock, kind):
    # The same reply, already in the original thread from an hour before; this attempt never went out.
    a = lost(sender, google, kind)
    real = sent_copy(google)
    old = copy.deepcopy(real)
    old["id"], old["internalDate"] = "msgOLD", ms(NOW - timedelta(hours=1))
    google.mailboxes[WORK].remove(real)
    google.mailboxes[WORK].append(old)
    restore_draft(google, sender, a)
    assert reconcile(sender, a)["status"] == "outcome_unknown"
    clock.now = NOW + timedelta(minutes=11)
    r = reconcile(sender, a)  # the exact prepared draft is still unsent: it wasn't sent
    assert r["status"] == "failed" and r["result"]["resolved"] == "did_not_happen"


@pytest.mark.parametrize("kind", ["reply", "reply_all"])
def test_new_reply_is_confirmed_despite_an_old_identical_one(sender, google, kind):
    a = lost(sender, google, kind)
    real = sent_copy(google)
    old = copy.deepcopy(real)
    old["id"], old["internalDate"] = "msgOLD", ms(NOW - timedelta(hours=1))
    google.mailboxes[WORK].append(old)
    r = reconcile(sender, a)
    assert r["status"] == "executed" and r["result"]["resolved"] == "happened"
    ev = last_evidence(sender, a).details
    assert ev["matched_message_id"] == real["id"] and ev["candidates"]["msgOLD"] == ["too old"]


# ---------------------------------------------------------------- F3: executed means done


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_executed_approval_cannot_run_again(sender, google, monkeypatch, kind):
    a = prepare(sender, google, kind)
    assert approve_run(sender, a).json()["status"] == "executed"
    ex = ctl(sender)._executors[ActionType(f"email.{kind}")]
    calls = []
    monkeypatch.setattr(ex, "execute", lambda *x, **k: calls.append(x) or {})
    counted = ("execution_started", "send_prepared", "execution_succeeded")
    before = [e.event for e in ctl(sender).audit_trail(approval_id=a["id"])]
    r = execute(sender, a)  # a correctly formed request: {"confirm": true}
    assert r.status_code == 409, r.text
    assert "can't run again" in r.json()["detail"]
    assert calls == [] and len(sends(google)) == 1 and len(google.sent) == 1
    after = [e.event for e in ctl(sender).audit_trail(approval_id=a["id"])]
    assert all(after.count(e) == before.count(e) == 1 for e in counted)
    assert ctl(sender).get(a["id"]).status == "executed"
