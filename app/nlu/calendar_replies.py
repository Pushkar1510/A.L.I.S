"""Deterministic calendar replies built only from retrieved data. The model never writes these."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from app.nlu.replies import fmt_date, fmt_time

READ_ONLY = (
    "I can only read your calendar right now: creating, changing, cancelling or responding to "
    "events isn't available yet, so nothing was changed. You can do that in Google Calendar."
)
MAX_LISTED = 15


def _who(account) -> str:
    return f"your {account.label} calendar" + (f" ({account.email})" if account.email else "")


def _t(dt: datetime) -> str:
    return fmt_time(dt.time())


def event_line(ev, tz: ZoneInfo, day: date | None, today: date) -> str:
    """One event. `day`: the day being listed (times on other days get their date), or None."""
    if ev.all_day:
        if ev.start_date != ev.end_date:
            when = f"All day, {fmt_date(ev.start_date, today)} – {fmt_date(ev.end_date, today)}"
        else:
            when = "All day" if day is not None else f"{fmt_date(ev.start_date, today)}, all day"
    else:
        s, e = ev.start.astimezone(tz), ev.end.astimezone(tz)

        def stamp(dt: datetime) -> str:
            return _t(dt) if day is not None and dt.date() == day else f"{fmt_date(dt.date(), today)} {_t(dt)}"

        if day is None and s.date() == e.date():
            when = f"{fmt_date(s.date(), today)}, {_t(s)}–{_t(e)}"
        else:  # also events crossing midnight: the other day's date is shown
            when = f"{stamp(s)}–{stamp(e)}"
    parts = [f"{when}: {ev.title}"]
    if ev.location:
        parts.append(f"at {ev.location}")
    others = [a for a in ev.attendees if not a.is_self]
    names = [a.name or a.email for a in others if a.name or a.email][:4]
    if names:
        total_others = ev.attendee_count - (1 if any(a.is_self for a in ev.attendees) else 0)
        extra = total_others - len(names)
        parts.append("with " + ", ".join(names) + (f" (+{extra} more)" if extra > 0 else ""))
    if ev.meeting_link:
        parts.append(f"link: {ev.meeting_link}")
    if ev.my_response == "declined":
        parts.append("(you declined)")
    elif ev.my_response == "tentative":
        parts.append("(tentative)")
    return " · ".join(parts)


def event_list(result, span: str, today: date, keyword: str | None = None) -> str:
    tz = ZoneInfo(result.timezone)
    single_day = result.range_end - result.range_start <= timedelta(days=1, hours=1)
    day = result.range_start.date() if single_day else None
    scope = f"matching “{keyword}” " if keyword else ""
    if not result.events:
        what = f"events matching “{keyword}”" if keyword else "events"
        return f"There are no {what} on {_who(result.account)} for {span}."
    lines = [f"{i}. {event_line(e, tz, day, today)}" for i, e in enumerate(result.events[:MAX_LISTED], 1)]
    more = len(result.events) - MAX_LISTED
    tail = f"\n…and {more} more." if more > 0 else ""
    if result.truncated:
        tail += "\n(There are more events than I fetched; ask for a shorter range.)"
    n = len(result.events)
    return f"{n} event{'s' if n != 1 else ''} {scope}on {_who(result.account)} for {span}:\n" + "\n".join(lines) + tail


def next_event(result, today: date) -> str:
    tz = ZoneInfo(result.timezone)
    out = []
    if result.current:
        e = result.current
        out.append(f"You're in “{e.title}” until {_t(e.end.astimezone(tz))}.")
    if result.next:
        out.append(f"Your next meeting on {_who(result.account)}: {event_line(result.next, tz, None, today)}")
    else:
        out.append(f"There are no more timed meetings on {_who(result.account)} in the next two weeks.")
    return " ".join(out)


def availability(result, span: str, today: date) -> str:
    tz = ZoneInfo(result.timezone)
    zone = result.range_start.tzname()
    if not result.free:
        return (f"I found no free time of 15 minutes or more on {_who(result.account)} for {span} "
                f"within working hours ({result.working_hours}, {zone}).")  # fmt: skip
    by_day: dict[date, list[str]] = {}
    for p in result.free:
        s, e = p.start.astimezone(tz), p.end.astimezone(tz)
        by_day.setdefault(s.date(), []).append(f"{_t(s)}–{_t(e)}")
    lines = [f"{fmt_date(d, today)}: " + ", ".join(v) for d, v in by_day.items()]
    head = f"Free time on {_who(result.account)} for {span} (working hours {result.working_hours}, {zone}):"
    return head + "\n" + "\n".join(lines)


def unavailable(account_label: str | None, exc) -> str:
    which = f"your {account_label} calendar" if account_label else "your calendar"
    return f"I couldn't retrieve {which}: {exc} I haven't guessed what's on it."
