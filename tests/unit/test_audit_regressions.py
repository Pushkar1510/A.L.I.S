"""Regression tests for defects found in the Phase 2 reliability audit."""

import asyncio
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.agent.assistant import Assistant
from app.agent.state import PendingStore
from app.core.clock import fixed_clock
from app.nlu.dates import resolve
from app.nlu.intents import Intent

from .conftest import KOLKATA, NOW, ScriptedLLM

NY = ZoneInfo("America/New_York")
NY_NOW = datetime(2027, 3, 10, 9, 0, tzinfo=NY)  # US DST starts 14 Mar 2027 02:00, ends 7 Nov 2027 02:00


class MutableClock:
    def __init__(self, start: datetime):
        self.now = start

    def __call__(self) -> datetime:
        return self.now


class SlowLLM(ScriptedLLM):
    """Yields to the event loop for a while on every call, to expose interleaving."""

    def __init__(self, *a, delay=0.05, **kw):
        super().__init__(*a, **kw)
        self.delay = delay

    async def chat(self, messages, *, json_schema=None):
        await asyncio.sleep(self.delay)
        if json_schema is not None:
            # Title echoes the user's message so we can tell conversations apart.
            import json

            return json.dumps({"intent": "create_reminder", "title": messages[-1]["content"][-20:]})
        return await super().chat(messages, json_schema=json_schema)


# ---------------------------------------------------------------- 1. "N hours before" = elapsed time


def test_hours_before_is_elapsed_time_across_dst_spring_forward():
    # 03:00 EDT on 14 Mar = 07:00 UTC; minus 2h = 05:00 UTC = 00:00 EST.
    r = resolve("Remind me two hours before the flight on 14 March at 3 AM", NY_NOW)
    assert (r.date, r.time) == (date(2027, 3, 14), time(0, 0))


def test_hours_before_is_elapsed_time_across_dst_fall_back():
    # 03:00 EST on 7 Nov = 08:00 UTC; minus 2h = 06:00 UTC = 01:00 EST (second 01:00).
    r = resolve("Remind me two hours before the flight on 7 November at 3 AM", NY_NOW)
    assert (r.date, r.time) == (date(2027, 11, 7), time(1, 0))


def test_hours_before_anchor_with_explicit_timezone():
    r = resolve("Remind me two hours before the call tomorrow at 5 PM UTC", NOW)
    # 17:00 UTC = 22:30 IST; minus 2h = 20:30 IST
    assert (r.date, r.time) == (date(2026, 12, 30), time(20, 30))
    assert r.anchor_time == time(22, 30)


def test_minutes_before_crossing_midnight():
    r = resolve("Remind me 30 minutes before the train tomorrow at 12:15 am", NOW)
    assert (r.date, r.time) == (date(2026, 12, 29), time(23, 45))


def test_hours_before_without_anchor_time_asks():
    r = resolve("Remind me two hours before the meeting on Friday", NOW)
    assert r.time is None and r.time_errors


# ---------------------------------------------------------------- 2. "N days before" = calendar days


def test_day_before_is_calendar_day_across_dst():
    # 15 Mar is the day after US spring-forward; one calendar day before is 14 Mar, not 24h earlier.
    r = resolve("The audit is on 15 March at 9 AM. Remind me one day before.", NY_NOW)
    assert r.date == date(2027, 3, 14) and r.time is None


def test_day_before_with_given_time_keeps_wall_clock():
    r = resolve("The audit is on 15 March. Remind me one day before at 9 AM.", NY_NOW)
    assert (r.date, r.time) == (date(2027, 3, 14), time(9, 0))


def test_week_before():
    assert resolve("Rent is due 8 January. Remind me a week before.", NOW).date == date(2027, 1, 1)


async def test_nonexistent_local_time_rejected():
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Check server"}), fixed_clock(NY_NOW), "America/New_York")
    out = await a.handle("Remind me on 14 March at 2:30 AM to check the server")
    assert out.proposal.status == "awaiting_clarification"
    assert out.proposal.issues[0].code == "dst_gap"
    assert "doesn't exist" in out.reply


async def test_repeated_local_time_uses_first_occurrence_and_notes_it():
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Check server"}), fixed_clock(NY_NOW), "America/New_York")
    out = await a.handle("Remind me on 7 November at 1:30 AM to check the server")
    assert out.proposal.status == "proposed"
    assert any("occurs twice" in n and "EDT" in n for n in out.proposal.notes)


# ---------------------------------------------------------------- 3. follow-ups go to the right proposal


async def test_long_unrelated_message_does_not_hijack_pending():
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Call Sam"}), fixed_clock(NOW), "Asia/Kolkata")
    first = await a.handle("Remind me tomorrow to call Sam")
    a.llm.extraction = {"intent": "general_conversation", "title": ""}  # model sees later messages as chat
    out = await a.handle(
        "By the way, I have a dentist appointment at 3 PM and I'm nervous about it, any tips?", first.conversation_id
    )
    assert out.intent == Intent.GENERAL
    assert a.store.get(first.conversation_id, NOW) is None  # discarded, not silently kept


async def test_followup_in_other_conversation_does_not_touch_pending():
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Call Sam"}), fixed_clock(NOW), "Asia/Kolkata")
    first = await a.handle("Remind me tomorrow to call Sam")
    a.llm.extraction = {"intent": "general_conversation", "title": ""}  # model sees later messages as chat
    other = await a.handle("9 AM", "someone-else")
    assert other.intent == Intent.GENERAL
    assert a.store.get(first.conversation_id, NOW).due_time is None


async def test_pending_is_single_use_after_unrelated_reply():
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Call Sam"}), fixed_clock(NOW), "Asia/Kolkata")
    first = await a.handle("Remind me tomorrow to call Sam")
    a.llm.extraction = {"intent": "general_conversation", "title": ""}  # model sees later messages as chat
    await a.handle("Tell me a joke", first.conversation_id)
    late = await a.handle("9 AM", first.conversation_id)
    assert late.intent == Intent.GENERAL  # the old proposal is gone


async def test_new_action_request_replaces_pending():
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Pay rent"}), fixed_clock(NOW), "Asia/Kolkata")
    first = await a.handle("Remind me tomorrow to call Sam")
    second = await a.handle("Remind me on Friday to pay rent", first.conversation_id)
    assert str(second.proposal.due_date) == "2027-01-01"
    third = await a.handle("10 AM", first.conversation_id)
    assert str(third.proposal.due_date) == "2027-01-01"


async def test_question_is_not_taken_as_title():
    a = Assistant(ScriptedLLM("broken json"), fixed_clock(NOW), "Asia/Kolkata")
    first = await a.handle("Remind me tomorrow at 9 AM")
    assert "title" in first.proposal.missing_fields
    out = await a.handle("why?", first.conversation_id)
    assert out.intent == Intent.GENERAL


# ---------------------------------------------------------------- 4. expiry


async def test_expired_pending_is_not_reused():
    clock = MutableClock(NOW)
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Call Sam"}), clock, "Asia/Kolkata",
                  PendingStore(ttl=timedelta(minutes=15)))  # fmt: skip
    first = await a.handle("Remind me tomorrow to call Sam")
    a.llm.extraction = {"intent": "general_conversation", "title": ""}  # model sees later messages as chat
    clock.now = NOW + timedelta(minutes=16)
    late = await a.handle("9 AM", first.conversation_id)
    assert late.intent == Intent.GENERAL
    assert len(a.store) == 0


async def test_pending_within_ttl_is_used():
    clock = MutableClock(NOW)
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Call Sam"}), clock, "Asia/Kolkata")
    first = await a.handle("Remind me tomorrow to call Sam")
    clock.now = NOW + timedelta(minutes=10)
    out = await a.handle("9 AM", first.conversation_id)
    assert out.proposal.status == "proposed"


async def test_followup_rechecks_past_against_current_clock():
    clock = MutableClock(datetime(2026, 12, 29, 8, 50, tzinfo=KOLKATA))
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Stretch"}), clock, "Asia/Kolkata")
    first = await a.handle("Remind me today to stretch")
    clock.now = datetime(2026, 12, 29, 9, 5, tzinfo=KOLKATA)
    out = await a.handle("9 AM", first.conversation_id)
    assert out.proposal.issues[0].code == "past"


def test_store_returns_copies():
    from app.nlu.proposals import ActionProposal

    store = PendingStore()
    store.set("c", ActionProposal(intent=Intent.CREATE_REMINDER, timezone="UTC"), NOW)
    store.get("c", NOW).title = "mutated"
    assert store.get("c", NOW).title is None


# ---------------------------------------------------------------- 5. concurrency


async def test_concurrent_conversations_are_isolated():
    a = Assistant(SlowLLM(), fixed_clock(NOW), "Asia/Kolkata")
    msgs = [f"Remind me tomorrow about item number {i}" for i in range(10)]
    firsts = await asyncio.gather(*(a.handle(m, f"c{i}") for i, m in enumerate(msgs)))
    answers = await asyncio.gather(*(a.handle(f"{8 + i % 4} AM", f"c{i}") for i in range(10)))
    for i, (f, ans) in enumerate(zip(firsts, answers)):
        assert f.conversation_id == ans.conversation_id == f"c{i}"
        assert f"item number {i}" in ans.proposal.title
        assert ans.proposal.due_time == time(8 + i % 4, 0)
    assert len(a.store) == 0


async def test_same_conversation_requests_are_serialized():
    a = Assistant(SlowLLM(), fixed_clock(NOW), "Asia/Kolkata")
    # Sent concurrently, but the follow-up must be processed after the request that creates the proposal.
    first, second = await asyncio.gather(a.handle("Remind me tomorrow about the visa", "c"), a.handle("9 AM", "c"))
    assert first.proposal.status == "awaiting_clarification"
    assert second.proposal is not None and second.proposal.status == "proposed"
    assert a._locks == {}


# ---------------------------------------------------------------- 6. never invent


@pytest.mark.parametrize(
    "message",
    [
        "Remind me at 5 to call mum",  # no date and am/pm unknown
        "Remind me next Friday to call mum",  # which Friday
        "Remind me on 03/04 to call mum",  # day/month order
        "Remind me tomorrow evening to call mum",  # vague time
        "Remind me to call mum",  # nothing
        "Schedule a meeting with Ana",  # event with no date/time
    ],
)
async def test_never_invents_values(message):
    a = Assistant(ScriptedLLM({"intent": "create_reminder", "title": "Call mum", "due_date": "2027-01-01", "due_time": "17:00"}),
                  fixed_clock(NOW), "Asia/Kolkata")  # fmt: skip
    out = await a.handle(message)
    assert out.proposal.status == "awaiting_clarification"
    assert out.proposal.due_time is None
