"""Phase 5 natural-language reminder commands through the full pipeline (fake notifier)."""

from datetime import datetime, timedelta

import pytest

from app.agent.assistant import Assistant
from app.db.session import Database
from app.nlu.intents import Intent
from app.nlu.replies import NOT_DELIVERED, WILL_NOTIFY
from app.scheduler.scheduler import ReminderScheduler, SchedulerConfig
from app.services.container import Services
from app.services.schemas import ReminderCreate

from .conftest import KOLKATA, NOW
from .test_nl_tasks import ModelSays
from .test_scheduler import Clock, FakeNotifier


@pytest.fixture
def db(_isolated_database):
    d = Database(_isolated_database)
    d.migrate()
    yield d
    d.dispose()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def svc(db, clock):
    return Services.build(db, clock, "Asia/Kolkata")


@pytest.fixture
def notifier():
    return FakeNotifier()


@pytest.fixture
def sched(db, clock, notifier):
    return ReminderScheduler(db, clock, notifier, SchedulerConfig())


def make(svc, clock, notifications=True, llm=None):
    return Assistant(llm or ModelSays(), clock, "Asia/Kolkata", services=svc, notifications_active=notifications)


def add(svc, title, minutes=30):
    return svc.reminders.create(ReminderCreate(title=title, scheduled_at=(NOW + timedelta(minutes=minutes)).replace(tzinfo=None))).reminder


async def go_off(svc, clock, sched, *titles, minutes=30):
    ids = [add(svc, t, minutes).id for t in titles]
    clock.advance(minutes=minutes)
    await sched.run_once()
    return ids


# ------------------------------------------------------------------ the spec's examples


async def test_remind_in_30_minutes_check_deployment(svc, clock):
    out = await make(svc, clock).handle("Remind me in 30 minutes to check the deployment.", "c")
    assert out.proposal.status == "executed"
    r = svc.reminders.list()[0]
    assert r.title == "Check the deployment" and r.scheduled_at == NOW + timedelta(minutes=30)
    assert r.next_attempt_at == r.scheduled_at
    assert WILL_NOTIFY in out.reply and "delivered" not in out.reply.lower() and "undo" in out.reply.lower()


async def test_reply_says_notifications_unavailable_when_scheduler_off(svc, clock):
    out = await make(svc, clock, notifications=False).handle("Remind me tomorrow at 9 AM to call Rahul.", "c")
    assert NOT_DELIVERED in out.reply and "can't send notifications" in out.reply


async def test_notification_promise_follows_live_availability(svc, clock):
    state = {"ok": True}
    a = make(svc, clock, notifications=lambda: state["ok"])
    assert WILL_NOTIFY in (await a.handle("Remind me in 10 minutes to stretch", "c")).reply
    state["ok"] = False
    assert NOT_DELIVERED in (await a.handle("Remind me in 20 minutes to drink water", "c")).reply


async def test_remind_tomorrow_9am_call_rahul(svc, clock):
    await make(svc, clock).handle("Remind me tomorrow at 9 AM to call Rahul.", "c")
    r = svc.reminders.list()[0]
    assert r.title == "Call Rahul" and r.scheduled_local == datetime(2026, 12, 30, 9, tzinfo=KOLKATA)


async def test_show_reminders_for_today(svc, clock, sched):
    await go_off(svc, clock, sched, "Stand-up")
    add(svc, "Lunch", minutes=60)  # 11:30 today (clock is now 10:30)
    svc.reminders.create(ReminderCreate(title="Tomorrow thing", scheduled_at=datetime(2026, 12, 30, 9)))
    out = await make(svc, clock).handle("Show my reminders for today.", "c")
    assert out.intent == Intent.LIST_REMINDERS
    assert "Stand-up" in out.reply and "(notification shown)" in out.reply and "Lunch" in out.reply
    assert "Tomorrow thing" not in out.reply and "for today" in out.reply


async def test_snooze_project_report_for_15_minutes(svc, clock, sched, notifier):
    [rid] = await go_off(svc, clock, sched, "Project report")
    out = await make(svc, clock).handle("Snooze my project report reminder for 15 minutes.", "c")
    assert out.intent == Intent.SNOOZE_REMINDER and out.proposal.status == "executed", out.reply
    r = svc.reminders.get(rid)
    assert r.status == "pending" and r.scheduled_at == clock.now + timedelta(minutes=15)
    assert "Snoozed for 15 minutes" in out.reply and "10:45 AM" in out.reply
    clock.advance(minutes=15)
    await sched.run_once()
    assert len(notifier.sent) == 2


async def test_snooze_without_duration_asks_never_invents(svc, clock, sched):
    [rid] = await go_off(svc, clock, sched, "Project report")
    a = make(svc, clock)
    out = await a.handle("Snooze my project report reminder", "c")
    assert out.proposal.status == "awaiting_clarification" and "For how long" in out.reply
    assert svc.reminders.get(rid).status == "delivered"  # unchanged
    out = await a.handle("15", "c")
    assert out.proposal.status == "executed"
    assert svc.reminders.get(rid).scheduled_at == clock.now + timedelta(minutes=15)


async def test_snooze_answer_can_repeat_the_verb(svc, clock, sched):
    [rid] = await go_off(svc, clock, sched, "Project report")
    a = make(svc, clock)
    await a.handle("Snooze the project report reminder", "c")
    out = await a.handle("snooze it for half an hour", "c")
    assert out.proposal.status == "executed"
    assert svc.reminders.get(rid).scheduled_at == clock.now + timedelta(minutes=30)


async def test_snooze_ambiguous_target_asks(svc, clock, sched):
    a_id, b_id = await go_off(svc, clock, sched, "Team meeting", "Client meeting")
    a = make(svc, clock)
    out = await a.handle("Snooze my meeting reminder for 5 minutes", "c")
    assert out.proposal.status == "awaiting_clarification" and "Which reminder" in out.reply
    assert svc.reminders.get(a_id).status == svc.reminders.get(b_id).status == "delivered"
    out = await a.handle("2", "c")  # picks option 2, the duration was already given
    assert out.proposal.status == "executed"
    chosen = out.proposal.target_id
    assert svc.reminders.get(chosen).scheduled_at == clock.now + timedelta(minutes=5)


async def test_dismiss_meeting_reminder(svc, clock, sched):
    [rid] = await go_off(svc, clock, sched, "Team meeting")
    out = await make(svc, clock).handle("Dismiss my meeting reminder.", "c")
    assert out.intent == Intent.DISMISS_REMINDER and out.proposal.status == "executed", out.reply
    assert svc.reminders.get(rid).status == "dismissed" and "Dismissed" in out.reply


async def test_dismiss_ambiguous_asks(svc, clock, sched):
    await go_off(svc, clock, sched, "Team meeting", "Client meeting")
    out = await make(svc, clock).handle("Dismiss my meeting reminder.", "c")
    assert out.proposal.status == "awaiting_clarification"
    assert all(r.status == "delivered" for r in svc.reminders.list())


async def test_dismiss_not_yet_due_is_refused(svc, clock):
    rid = add(svc, "Team meeting").id
    out = await make(svc, clock).handle("Dismiss my meeting reminder.", "c")
    assert "no reminders I can dismiss" in out.reply or "couldn't find" in out.reply
    assert svc.reminders.get(rid).status == "pending"


async def test_cancel_rahul_reminder(svc, clock):
    a = make(svc, clock)
    await a.handle("Remind me tomorrow at 9 AM to call Rahul.", "c")
    out = await a.handle("Cancel my Rahul reminder.", "c")
    assert out.proposal.status == "executed"
    assert svc.reminders.list()[0].status == "cancelled"


async def test_what_reminders_have_i_missed(svc, clock, sched):
    old = add(svc, "Pay electricity bill").id
    clock.advance(hours=4)
    await sched.run_once()  # 3.5 h late -> missed
    out = await make(svc, clock).handle("What reminders have I missed?", "c")
    assert out.intent == Intent.LIST_REMINDERS and "Pay electricity bill" in out.reply and "missed" in out.reply
    assert [r["id"] for r in out.data["reminders"]] == [old]


async def test_nothing_missed(svc, clock):
    out = await make(svc, clock).handle("What reminders have I missed?", "c")
    assert out.reply == "You haven't missed any reminders."


async def test_undo_snooze_via_chat(svc, clock, sched):
    [rid] = await go_off(svc, clock, sched, "Project report")
    a = make(svc, clock)
    await a.handle("Snooze my project report reminder for 15 minutes.", "c")
    out = await a.handle("undo", "c")
    assert "undone the snooze" in out.reply
    assert svc.reminders.get(rid).status == "delivered"


async def test_undo_reminder_creation_still_works(svc, clock):
    a = make(svc, clock)
    await a.handle("Remind me in 30 minutes to check the deployment.", "c")
    out = await a.handle("undo", "c")
    assert "removed the reminder" in out.reply and svc.reminders.list() == []


async def test_duplicate_request_creates_one_reminder(svc, clock):
    a = make(svc, clock)
    await a.handle("Remind me in 30 minutes to check the deployment.", "c", request_id="req-1")
    again = await a.handle("Remind me in 30 minutes to check the deployment.", "c", request_id="req-1")
    assert again.meta.get("duplicate") and len(svc.reminders.list()) == 1


async def test_long_message_snooze_needs_confirmation(svc, clock, sched):
    [rid] = await go_off(svc, clock, sched, "Project report")
    msg = "Snooze my project report reminder for 15 minutes. " + "Context that was pasted in here. " * 15
    out = await make(svc, clock).handle(msg, "c")
    # Pasted text never changes data directly: it asks first (here: which reminder, then yes/no).
    assert out.proposal.status == "awaiting_clarification" and out.proposal.awaiting_confirmation
    assert svc.reminders.get(rid).status == "delivered"
