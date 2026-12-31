"""Read-only calendar queries over a selected Google account.

Every result names the account it came from. Data from one account is fetched with that
account's own token only. Event fields come from Google; nothing is filled in or guessed. If
data can't be retrieved, CalendarUnavailable is raised, and callers must say so.

Times: every instant is timezone-aware. Day boundaries and working hours are computed in the
account's calendar timezone (from Google), so DST transitions are handled by zoneinfo.
All-day events use dates, not instants, with Google's exclusive end date turned into an
inclusive `end_date`.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from app.integrations.google.connector import GoogleConnector
from app.integrations.google.errors import AccountUnavailable, CalendarUnavailable
from app.services.accounts import AccountOut
from app.services.errors import InvalidOperationError, NotFoundError

MAX_RANGE_DAYS = 366
MAX_ATTENDEES = 50
PAGE_SIZE = 250


class AccountRef(BaseModel):
    id: str
    label: str
    email: str | None


class Attendee(BaseModel):
    name: str | None = None
    email: str | None = None
    response: str | None = None  # accepted | declined | tentative | needsAction
    organizer: bool = False
    is_self: bool = False
    optional: bool = False


class CalendarEvent(BaseModel):
    id: str
    title: str
    status: str
    all_day: bool
    start: datetime | None = None  # timed events: aware, in the account's timezone
    end: datetime | None = None
    start_date: date | None = None  # all-day events
    end_date: date | None = None  # inclusive last day
    location: str | None = None
    meeting_link: str | None = None
    attendees: list[Attendee] = Field(default_factory=list)
    attendee_count: int = 0
    organizer: str | None = None
    my_response: str | None = None
    html_link: str | None = None
    # Read-only (Phase 10): "transparent" means "show as free" (doesn't block time); Google's
    # default, when the field is missing, is opaque. iCalUID is shared by the copies of one
    # meeting in different calendars.
    transparency: Literal["opaque", "transparent"] = "opaque"
    ical_uid: str | None = None

    def sort_key(self, tz: ZoneInfo) -> datetime:
        if self.all_day:
            return datetime.combine(self.start_date, time.min, tz)
        return self.start

    def span(self, tz: ZoneInfo) -> tuple[datetime, datetime]:
        if self.all_day:
            return datetime.combine(self.start_date, time.min, tz), datetime.combine(self.end_date + timedelta(days=1), time.min, tz)
        return self.start, self.end


class EventList(BaseModel):
    account: AccountRef
    timezone: str
    range_start: datetime
    range_end: datetime
    query: str | None = None
    events: list[CalendarEvent]
    truncated: bool = False  # more events exist than the limit


class Period(BaseModel):
    start: datetime
    end: datetime
    minutes: int


class Availability(BaseModel):
    account: AccountRef
    timezone: str
    range_start: datetime
    range_end: datetime
    working_hours: str
    busy: list[Period]
    free: list[Period]


class NextEvent(BaseModel):
    account: AccountRef
    timezone: str
    current: CalendarEvent | None
    next: CalendarEvent | None
    searched_until: datetime


# ------------------------------------------------------------------ parsing (pure)


def _instant(raw: dict, fallback: ZoneInfo, tz: ZoneInfo) -> datetime:
    dt = datetime.fromisoformat(raw["dateTime"])
    if dt.tzinfo is None:  # Google normally sends an offset; otherwise use the event's own zone
        zone = ZoneInfo(raw["timeZone"]) if raw.get("timeZone") else fallback
        dt = dt.replace(tzinfo=zone)
    return dt.astimezone(tz)


def _link(raw: dict) -> str | None:
    candidates = [raw.get("hangoutLink")]
    for ep in (raw.get("conferenceData") or {}).get("entryPoints") or []:
        if ep.get("entryPointType") == "video":
            candidates.append(ep.get("uri"))
    return next((c for c in candidates if isinstance(c, str) and c.startswith("https://")), None)


def parse_event(raw: dict, tz: ZoneInfo) -> CalendarEvent | None:
    """One Google event -> CalendarEvent. None for cancelled or malformed events."""
    if not isinstance(raw, dict) or raw.get("status") == "cancelled" or not raw.get("id"):
        return None
    start, end = raw.get("start") or {}, raw.get("end") or {}
    try:
        if "date" in start:
            sd = date.fromisoformat(start["date"])
            ed_excl = date.fromisoformat(end["date"]) if end.get("date") else sd + timedelta(days=1)
            timing = {"all_day": True, "start_date": sd, "end_date": max(sd, ed_excl - timedelta(days=1))}
        elif "dateTime" in start:
            s = _instant(start, tz, tz)
            e = _instant(end, tz, tz) if end.get("dateTime") else s
            timing = {"all_day": False, "start": s, "end": max(s, e)}
        else:
            return None
    except (ValueError, KeyError):
        return None
    attendees = [
        Attendee(
            name=a.get("displayName"), email=a.get("email"), response=a.get("responseStatus"),
            organizer=bool(a.get("organizer")), is_self=bool(a.get("self")), optional=bool(a.get("optional")),
        )
        for a in (raw.get("attendees") or []) if isinstance(a, dict) and not a.get("resource")
    ]  # fmt: skip
    me = next((a for a in attendees if a.is_self), None)
    return CalendarEvent(
        id=str(raw["id"])[:1024], title=(raw.get("summary") or "").strip()[:300] or "(No title)",
        status=raw.get("status") or "confirmed", **timing,
        location=(raw.get("location") or "").strip()[:300] or None, meeting_link=_link(raw),
        attendees=attendees[:MAX_ATTENDEES], attendee_count=len(attendees),
        organizer=((raw.get("organizer") or {}).get("displayName") or (raw.get("organizer") or {}).get("email")),
        my_response=me.response if me else None,
        html_link=raw.get("htmlLink") if str(raw.get("htmlLink", "")).startswith("https://") else None,
        transparency="transparent" if raw.get("transparency") == "transparent" else "opaque",
        ical_uid=str(raw["iCalUID"])[:1024] if isinstance(raw.get("iCalUID"), str) and raw["iCalUID"] else None,
    )  # fmt: skip


# ------------------------------------------------------------------ availability (pure)


def merge(intervals: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    out: list[tuple[datetime, datetime]] = []
    for s, e in sorted((s, e) for s, e in intervals if e > s):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def free_periods(busy, windows, min_minutes: int = 15) -> list[tuple[datetime, datetime]]:
    """Parts of `windows` not covered by `busy`, at least `min_minutes` long."""
    merged, free = merge(busy), []
    for ws, we in windows:
        cursor = ws
        for bs, be in merged:
            if be <= cursor or bs >= we:
                continue
            if bs > cursor:
                free.append((cursor, min(bs, we)))
            cursor = max(cursor, be)
            if cursor >= we:
                break
        if cursor < we:
            free.append((cursor, we))
    return [(s, e) for s, e in free if (e - s) >= timedelta(minutes=min_minutes)]


def working_windows(start_day: date, end_day: date, tz: ZoneInfo, day_start: time, day_end: time, not_before: datetime | None = None):
    out, d = [], start_day
    while d <= end_day:
        if d.weekday() < 5:  # Monday-Friday
            ws, we = datetime.combine(d, day_start, tz), datetime.combine(d, day_end, tz)
            if not_before is not None:
                ws = max(ws, _ceil_minutes(not_before.astimezone(tz), 5))
            if we > ws:
                out.append((ws, we))
        d += timedelta(days=1)
    return out


def _ceil_minutes(dt: datetime, step: int) -> datetime:
    dt = dt.replace(second=0, microsecond=0) + (timedelta(minutes=1) if dt.second or dt.microsecond else timedelta())
    return dt + timedelta(minutes=(-dt.minute) % step)


def _period(s: datetime, e: datetime, tz: ZoneInfo) -> Period:
    return Period(start=s.astimezone(tz), end=e.astimezone(tz), minutes=int((e - s).total_seconds() // 60))


# ------------------------------------------------------------------ service


class CalendarService:
    def __init__(self, connector: GoogleConnector, clock, default_timezone: str, settings) -> None:
        self.connector, self.clock, self.default_tz, self.settings = connector, clock, default_timezone, settings

    # ---------- account selection

    def account(self, selector: str) -> AccountOut:
        try:
            acc = self.connector.accounts.get(selector)
        except NotFoundError as exc:
            raise AccountUnavailable(str(exc), not_found=True) from None
        if acc.status != "disconnected" and acc.has_credentials:
            self.connector.require(acc, "calendar")
        return acc

    def connected(self) -> list[AccountOut]:
        return [a for a in self.connector.accounts.list("google") if a.status not in ("disconnected",)]

    def _tz(self, acc: AccountOut) -> ZoneInfo:
        return ZoneInfo(acc.timezone or self.default_tz)

    def day_bounds(self, acc: AccountOut, start_day: date, end_day: date) -> tuple[datetime, datetime]:
        if end_day < start_day:
            raise InvalidOperationError("The end date is before the start date.")
        if (end_day - start_day).days + 1 > MAX_RANGE_DAYS:
            raise InvalidOperationError(f"Ask for at most {MAX_RANGE_DAYS} days at a time.")
        tz = self._tz(acc)
        return datetime.combine(start_day, time.min, tz), datetime.combine(end_day + timedelta(days=1), time.min, tz)

    def today_local(self, acc: AccountOut) -> date:
        return self.clock().astimezone(self._tz(acc)).date()

    @staticmethod
    def _ref(acc: AccountOut) -> AccountRef:
        return AccountRef(id=acc.id, label=acc.label, email=acc.email)

    # ---------- events

    async def events(self, selector: str, start: datetime, end: datetime, q: str | None = None, limit: int | None = None) -> EventList:
        if start.tzinfo is None or end.tzinfo is None:
            raise InvalidOperationError("Times must include a timezone.")
        if end <= start:
            raise InvalidOperationError("The end of the range must be after its start.")
        if end - start > timedelta(days=MAX_RANGE_DAYS):
            raise InvalidOperationError(f"Ask for at most {MAX_RANGE_DAYS} days at a time.")
        if q is not None:
            q = " ".join(q.split())[:200] or None
        acc = self.account(selector)
        tz = self._tz(acc)
        limit = min(limit or self.settings.calendar_max_events, self.settings.calendar_max_events)
        events: list[CalendarEvent] = []
        page: str | None = None
        truncated = False
        for _ in range(50):  # hard stop on pagination
            data = await self.connector.call(acc, lambda tok, page=page: self.connector.api.list_events(
                tok, "primary", start, end, q=q, page_token=page, max_results=min(PAGE_SIZE, limit), time_zone=str(tz)))  # fmt: skip
            if data.get("timeZone") and not acc.timezone:
                self.connector.accounts.set_timezone(acc.id, data["timeZone"])
            for raw in data.get("items") or []:
                ev = parse_event(raw, tz)
                if ev is None:
                    continue
                s, e = ev.span(tz)
                if e <= start or s >= end:  # outside the range (defensive)
                    continue
                events.append(ev)
            page = data.get("nextPageToken")
            if not page:
                break
            if len(events) >= limit:
                truncated = True
                break
        events.sort(key=lambda ev: (ev.sort_key(tz), ev.title))
        if len(events) > limit:
            events, truncated = events[:limit], True
        return EventList(account=self._ref(acc), timezone=str(tz), range_start=start.astimezone(tz),
                         range_end=end.astimezone(tz), query=q, events=events, truncated=truncated)  # fmt: skip

    async def days(self, selector: str, start_day: date, end_day: date, q: str | None = None, limit: int | None = None) -> EventList:
        acc = self.account(selector)
        s, e = self.day_bounds(acc, start_day, end_day)
        return await self.events(acc.id, s, e, q=q, limit=limit)

    async def today(self, selector: str) -> EventList:
        acc = self.account(selector)
        d = self.today_local(acc)
        return await self.days(acc.id, d, d)

    async def upcoming(self, selector: str, days: int | None = None, limit: int | None = None) -> EventList:
        acc = self.account(selector)
        now = self.clock().astimezone(self._tz(acc))
        return await self.events(acc.id, now, now + timedelta(days=days or self.settings.calendar_upcoming_days), limit=limit)

    async def search(self, selector: str, query: str, start_day: date | None = None, end_day: date | None = None) -> EventList:
        query = " ".join((query or "").split())
        if not query:
            raise InvalidOperationError("Give some words to search for.")
        acc = self.account(selector)
        today = self.today_local(acc)
        # Default: from today, 30 days ahead. Old history is only searched when asked for.
        start_day = start_day or today
        end_day = end_day or (start_day + timedelta(days=30))
        return await self.days(acc.id, start_day, end_day, q=query)

    async def next_event(self, selector: str, within_days: int = 14) -> NextEvent:
        acc = self.account(selector)
        tz = self._tz(acc)
        now = self.clock().astimezone(tz)
        found = await self.events(acc.id, now, now + timedelta(days=within_days), limit=100)
        timed = [e for e in found.events if not e.all_day and e.my_response != "declined"]
        current = next((e for e in timed if e.start <= now < e.end), None)
        nxt = next((e for e in timed if e.start > now), None)
        return NextEvent(account=found.account, timezone=str(tz), current=current, next=nxt, searched_until=found.range_end)

    # ---------- availability

    async def availability(self, selector: str, start_day: date, end_day: date, min_minutes: int = 15) -> Availability:
        acc = self.account(selector)
        tz = self._tz(acc)
        start, end = self.day_bounds(acc, start_day, end_day)
        data = await self.connector.call(acc, lambda tok: self.connector.api.free_busy(tok, ["primary"], start, end, str(tz)))
        cal = (data.get("calendars") or {}).get("primary")
        if not isinstance(cal, dict):
            raise CalendarUnavailable("Google didn't return busy times for this calendar.", "missing_calendar")
        if cal.get("errors"):
            reason = str((cal["errors"][0] or {}).get("reason") or "unknown")[:64]
            raise CalendarUnavailable(f"Google couldn't provide busy times for this calendar ({reason}).", reason)
        try:
            busy = [(datetime.fromisoformat(b["start"]), datetime.fromisoformat(b["end"])) for b in cal.get("busy") or []]
        except (KeyError, ValueError, TypeError):
            raise CalendarUnavailable("Google's busy times couldn't be read.", "invalid_response") from None
        if any(b[0].tzinfo is None or b[1].tzinfo is None for b in busy):
            raise CalendarUnavailable("Google's busy times had no timezone.", "invalid_response")
        now = self.clock()
        windows = working_windows(start_day, end_day, tz, self.settings.calendar_workday_start,
                                  self.settings.calendar_workday_end, not_before=now)  # fmt: skip
        free = free_periods(busy, windows, min_minutes)
        ws, we = self.settings.calendar_workday_start, self.settings.calendar_workday_end
        return Availability(
            account=self._ref(acc), timezone=str(tz), range_start=start, range_end=end,
            working_hours=f"{ws:%H:%M}–{we:%H:%M} Mon–Fri",
            busy=[_period(s, e, tz) for s, e in merge(busy)], free=[_period(s, e, tz) for s, e in free],
        )  # fmt: skip


def utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC)
