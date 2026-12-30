"""Deterministic date and time resolution.

The language model never calculates dates. This module finds date/time expressions in the
user's own words and resolves them against an application-supplied clock and timezone.
Anything ambiguous is reported as options; anything missing stays missing.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}  # fmt: skip
NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}  # fmt: skip
TZ_ALIASES = {"utc": "UTC", "gmt": "UTC", "ist": "Asia/Kolkata"}

_NUM = "|".join([r"\d{1,3}", *sorted(NUMBER_WORDS, key=len, reverse=True)])
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))
_WD = "|".join(WEEKDAYS)
_UNIT = r"(?P<unit>minute|min|hour|hr|day|week)s?"
_ORD = r"(?:st|nd|rd|th)?"

_DATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("iso", re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b")),
    ("numeric", re.compile(r"\b(?P<a>\d{1,2})/(?P<b>\d{1,2})(?:/(?P<y>\d{4}|\d{2}))?\b")),
    ("day_month", re.compile(rf"\b(?P<d>\d{{1,2}}){_ORD}\s+(?:of\s+)?(?P<mon>{_MON})\b(?:,?\s+(?P<y>\d{{4}}))?")),
    ("month_day", re.compile(rf"\b(?P<mon>{_MON})\s+(?P<d>\d{{1,2}}){_ORD}\b(?:,?\s+(?P<y>\d{{4}}))?")),
    ("day_after_tomorrow", re.compile(r"\b(?:the\s+)?day\s+after\s+tomorrow\b")),
    ("relative_day", re.compile(r"\b(?P<w>today|tonight|tomorrow|tmrw|yesterday)\b")),
    ("weekday", re.compile(rf"\b(?:(?P<mod>this|next|coming)\s+)?(?P<wd>{_WD})\b")),
    ("in_n", re.compile(rf"\bin\s+(?P<n>{_NUM})\s+{_UNIT}\b")),
    (
        "offset",
        re.compile(rf"\b(?:(?P<n>{_NUM})\s+{_UNIT}|the\s+day)\s+(?P<dir>before|after|prior\s+to|earlier|later)\b"),
    ),
    ("vague", re.compile(r"\b(?:next|this)\s+(?:week|month|weekend)\b|\bsometime\b|\bsoon\b|\blater\b")),
]

_TIME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ampm", re.compile(r"\b(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>am|pm)\b")),
    ("clock", re.compile(r"\b(?P<h>\d{1,2}):(?P<m>\d{2})\b")),
    ("named", re.compile(r"\b(?P<name>noon|midday|midnight)\b")),
    ("bare_at", re.compile(r"\bat\s+(?P<h>\d{1,2})\b(?!\s*(?:am|pm|:|/|\d))")),
    ("vague", re.compile(r"\b(?P<part>morning|afternoon|evening|tonight)\b")),
]

_TZ_SUFFIX = re.compile(r"\s*\(?(?P<tz>utc|gmt|ist|[a-z_]+/[a-z_]+(?:/[a-z_]+)?)\b")
_SENTENCE_BREAK = re.compile(r"[.!?;\n]")
_ACTION_CUE = re.compile(r"\b(?:remind|schedule|book|set\s+up|arrange|add|create|plan)\b")


# ---------------------------------------------------------------- public result


@dataclass
class Resolution:
    date: date | None = None
    time: time | None = None
    date_options: list[date] = field(default_factory=list)
    date_question: str | None = None  # why the date needs clarifying
    time_options: list[time] = field(default_factory=list)
    time_question: str | None = None
    vague_time: str | None = None
    date_errors: list[str] = field(default_factory=list)
    time_errors: list[str] = field(default_factory=list)
    anchor_date: date | None = None  # e.g. the deadline a reminder is relative to
    anchor_time: time | None = None
    from_offset: bool = False
    notes: list[str] = field(default_factory=list)
    found: bool = False  # any date or time expression present
    # "one day before" with nothing in the message to count from (e.g. "before my project
    # deadline"): the caller may anchor it to a stored record's due date.
    unanchored_offset: timedelta | None = None
    unanchored_in_days: bool = False
    unanchored_time: time | None = None


# ---------------------------------------------------------------- internals


@dataclass
class _Time:
    start: int
    end: int
    text: str
    kind: str
    value: time | None = None
    options: list[time] = field(default_factory=list)
    error: str | None = None
    vague: str | None = None
    tz: str | None = None
    used: bool = False


@dataclass
class _Date:
    start: int
    end: int
    text: str
    kind: str
    value: date | None = None
    options: list[date] = field(default_factory=list)
    error: str | None = None
    vague: bool = False
    exact_time: time | None = None  # "in two hours" fixes the time too
    weekday: int | None = None
    offset: timedelta | None = None
    offset_in_days: bool = False
    anchor: _Date | None = None
    is_anchor: bool = False
    time: _Time | None = None


def _num(s: str) -> int:
    return int(s) if s.isdigit() else NUMBER_WORDS[s]


def _delta(n: int, unit: str) -> tuple[timedelta, bool]:
    unit = {"min": "minute", "hr": "hour"}.get(unit, unit)
    return {
        "minute": (timedelta(minutes=n), False),
        "hour": (timedelta(hours=n), False),
        "day": (timedelta(days=n), True),
        "week": (timedelta(weeks=n), True),
    }[unit]


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _infer_year(today: date, m: int, d: int) -> date | None:
    """A day/month without a year means its next occurrence (today included)."""
    cand = _mk(today.year, m, d)
    if cand is None or cand < today:
        return _mk(today.year + 1, m, d)
    return cand


def _invalid(text: str) -> str:
    return f"“{text}” isn't a valid date."


def _weekday(today: date, wd: int, mod: str | None) -> tuple[date | None, list[date]]:
    ahead = (wd - today.weekday()) % 7
    if mod == "next":
        upcoming = today + timedelta(days=ahead or 7)
        # "Next Friday" said on a Tuesday could mean this week's Friday or the one after.
        if ahead and upcoming.isocalendar()[:2] == today.isocalendar()[:2]:
            return None, [upcoming, upcoming + timedelta(days=7)]
        return upcoming, []
    if ahead == 0:
        if mod == "this":
            return today, []
        return None, [today, today + timedelta(days=7)]  # "Friday" said on a Friday
    return today + timedelta(days=ahead), []


def _handle_date(d: _Date, m: re.Match[str], now: datetime) -> None:
    today = now.date()
    g = m.groupdict()
    k = d.kind
    if k == "iso":
        d.value = _mk(int(g["y"]), int(g["m"]), int(g["d"]))
        if d.value is None:
            d.error = _invalid(d.text)
    elif k == "numeric":
        a, b = int(g["a"]), int(g["b"])
        y = g.get("y")
        year = (2000 + int(y) if len(y) == 2 else int(y)) if y else None

        def build(day: int, month: int) -> date | None:
            if not (1 <= month <= 12):
                return None
            return _mk(year, month, day) if year else _infer_year(today, month, day)

        dm, md = build(a, b), build(b, a)  # day/month (India) vs month/day (US)
        cands = sorted({c for c in (dm, md) if c})
        if not cands:
            d.error = _invalid(d.text)
        elif len(cands) == 1:
            d.value = cands[0]
        else:
            d.options = cands
    elif k in ("day_month", "month_day"):
        day, month = int(g["d"]), MONTHS[g["mon"]]
        d.value = _mk(int(g["y"]), month, day) if g.get("y") else _infer_year(today, month, day)
        if d.value is None:
            d.error = _invalid(d.text)
    elif k == "day_after_tomorrow":
        d.value = today + timedelta(days=2)
    elif k == "relative_day":
        d.value = today + timedelta(days={"today": 0, "tonight": 0, "tomorrow": 1, "tmrw": 1, "yesterday": -1}[g["w"]])
    elif k == "weekday":
        d.weekday = WEEKDAYS.index(g["wd"])
        d.value, d.options = _weekday(today, d.weekday, g.get("mod"))
    elif k == "in_n":
        delta, in_days = _delta(_num(g["n"]), g["unit"])
        if in_days:
            d.value = today + delta
        else:
            moment = (now + delta).replace(second=0, microsecond=0)
            d.value, d.exact_time = moment.date(), moment.time().replace(tzinfo=None)
    elif k == "offset":
        if g.get("n"):
            d.offset, d.offset_in_days = _delta(_num(g["n"]), g["unit"])
        else:
            d.offset, d.offset_in_days = timedelta(days=1), True
        if g["dir"] in ("before", "earlier") or g["dir"].startswith("prior"):
            d.offset = -d.offset
    elif k == "vague":
        d.vague = True


def _handle_time(t: _Time, m: re.Match[str]) -> None:
    g = m.groupdict()
    bad = f"“{t.text}” isn't a valid time."
    if t.kind == "ampm":
        h, mi = int(g["h"]), int(g["m"] or 0)
        if not (1 <= h <= 12 and mi < 60):
            t.error = bad
        else:
            t.value = time(h % 12 + (12 if g["ap"] == "pm" else 0), mi)
    elif t.kind == "clock":
        h, mi = int(g["h"]), int(g["m"])
        if h > 23 or mi > 59:
            t.error = bad
        else:
            t.value = time(h, mi)
    elif t.kind == "named":
        t.value = time(0, 0) if g["name"] == "midnight" else time(12, 0)
    elif t.kind == "bare_at":
        h = int(g["h"])
        if h > 23:
            t.error = bad
        elif h == 0 or h >= 13:
            t.value = time(h, 0)
        else:  # "at 5": morning or evening?
            t.options = [time(h % 12, 0), time(h % 12 + 12, 0)]
    elif t.kind == "vague":
        t.vague = g["part"]


def _scan(norm: str, patterns, blocked: list[tuple[int, int]] = ()):
    found = [(m.start(), m.end(), kind, m) for kind, rx in patterns for m in rx.finditer(norm)]
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    last_end = -1
    for s, e, kind, m in found:
        if s < last_end or any(s < be and bs < e for bs, be in blocked):
            continue
        last_end = e
        yield s, e, kind, m


def _normalize(text: str) -> str:
    norm = text.lower()
    if len(norm) != len(text):  # exotic casing changed length; keep indices aligned
        norm = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    # Same-length replacements so spans still index the original text.
    return norm.replace("a.m.", "am  ").replace("p.m.", "pm  ")


def resolve(text: str, now: datetime) -> Resolution:
    """Resolve date/time expressions in `text` relative to the aware datetime `now`."""
    if now.tzinfo is None:
        raise ValueError("`now` must be timezone-aware.")
    norm = _normalize(text)
    today = now.date()

    dates: list[_Date] = []
    for s, e, kind, m in _scan(norm, _DATE_PATTERNS):
        d = _Date(s, e, text[s:e], kind)
        _handle_date(d, m, now)
        dates.append(d)
    dates = _merge_weekday_with_date(norm, dates)

    times: list[_Time] = []
    for s, e, kind, m in _scan(norm, _TIME_PATTERNS, [(d.start, d.end) for d in dates if d.kind != "relative_day"]):
        t = _Time(s, e, text[s:e], kind)
        _handle_time(t, m)
        if kind != "vague":
            tzm = _TZ_SUFFIX.match(norm, e)
            if tzm:
                raw = tzm.group("tz")
                name = TZ_ALIASES.get(raw, text[tzm.start("tz") : tzm.end("tz")])
                try:
                    ZoneInfo(name)
                    t.tz, t.end = name, tzm.end()
                except (ZoneInfoNotFoundError, ValueError):
                    pass  # not a timezone, just words with a slash
        times.append(t)

    _link_anchors(norm, dates)
    breaks = [m.start() for m in _SENTENCE_BREAK.finditer(norm)]
    _assign_times(dates, times, breaks)

    res = Resolution(found=bool(dates or times))
    target = _pick_target(norm, dates, breaks, res, today)
    chosen: _Time | None = None
    if target is not None:
        chosen = _apply_target(target, res, now.tzinfo)
    if res.time is None and not (res.time_options or res.vague_time or res.time_errors):
        floating = [t for t in times if not t.used]
        if floating:
            chosen = floating[0]
            _apply_time(chosen, res)

    if chosen is not None and chosen.tz and res.time is not None:
        local = now.tzinfo
        ref = res.date or today
        converted = datetime.combine(ref, res.time, ZoneInfo(chosen.tz)).astimezone(local)
        res.notes.append(f"Converted {res.time:%H:%M} {chosen.tz} to local time.")
        res.time = converted.time().replace(tzinfo=None)
        if res.date is not None:
            res.date = converted.date()
    return res


def _merge_weekday_with_date(norm: str, dates: list[_Date]) -> list[_Date]:
    """'Friday, 8 January' is one date. Check the weekday agrees instead of treating it as two."""
    out: list[_Date] = []
    skip: set[int] = set()
    for i, d in enumerate(dates):
        if i in skip:
            continue
        nxt = dates[i + 1] if i + 1 < len(dates) else None
        if (
            d.kind == "weekday"
            and nxt is not None
            and nxt.kind in ("iso", "numeric", "day_month", "month_day")
            and re.fullmatch(r"[\s,]*(?:the\s+)?", norm[d.end : nxt.start])
        ):
            if nxt.value and nxt.value.weekday() != d.weekday:
                nxt.error = f"{nxt.value:%-d %B %Y} is a {nxt.value:%A}, not a {WEEKDAYS[d.weekday].title()}."
                nxt.value = None
            elif nxt.options:
                nxt.options = [o for o in nxt.options if o.weekday() == d.weekday]
                if len(nxt.options) == 1:
                    nxt.value, nxt.options = nxt.options[0], []
            nxt.start = d.start
            out.append(nxt)
            skip.add(i + 1)
        else:
            out.append(d)
    return out


def _link_anchors(norm: str, dates: list[_Date]) -> None:
    """Find what each 'N days before/after' is relative to."""
    plain = [d for d in dates if d.kind != "offset"]
    for d in dates:
        if d.kind != "offset":
            continue
        follow = [
            o
            for o in plain
            if o.start >= d.end and o.start - d.end <= 30 and not _SENTENCE_BREAK.search(norm, d.end, o.start)
        ]
        before = [o for o in plain if o.end <= d.start]
        after = [o for o in plain if o.start >= d.end]
        anchor = (follow or before[-1:] or after[:1] or [None])[0]
        if anchor is not None:
            d.anchor, anchor.is_anchor = anchor, True


def _sentence(pos: int, breaks: list[int]) -> int:
    return bisect.bisect_right(breaks, pos)


def _assign_times(dates: list[_Date], times: list[_Time], breaks: list[int]) -> None:
    """Attach each time to the nearest date expression in the same sentence."""
    for t in times:
        cands = [
            d
            for d in dates
            if d.time is None and d.exact_time is None and _sentence(d.start, breaks) == _sentence(t.start, breaks)
        ]
        if not cands:
            continue
        nearest = min(cands, key=lambda d: t.start - d.end if t.start >= d.end else d.start - t.end)
        nearest.time, t.used = t, True


def _pick_target(norm: str, dates: list[_Date], breaks: list[int], res: Resolution, today: date) -> _Date | None:
    cands = [d for d in dates if not d.is_anchor]
    offsets = [d for d in cands if d.kind == "offset"]
    if offsets:
        return offsets[-1]
    if len(cands) <= 1:
        return cands[0] if cands else None
    # Several dates: prefer the one in the sentence that asks for the action.
    starts = [0, *[b + 1 for b in breaks]]
    ends = [*breaks, len(norm)]
    cued = [
        d for d in cands if _ACTION_CUE.search(norm, starts[_sentence(d.start, breaks)], ends[_sentence(d.start, breaks)])
    ]
    if len(cued) == 1:
        return cued[0]
    values = {d.value for d in cands}
    if len(values) == 1 and None not in values:
        return cands[0]
    res.date_options = sorted(v for v in values if v)
    res.date_question = "You mentioned more than one date. Which one did you mean:"
    return None


def _apply_time(t: _Time, res: Resolution) -> None:
    t.used = True
    if t.error:
        res.time_errors.append(t.error)
    elif t.vague:
        res.vague_time = t.vague
    elif t.options:
        res.time_options = t.options
        res.time_question = f"By “{t.text}”, do you mean"
    else:
        res.time = t.value


def _apply_target(d: _Date, res: Resolution, local_tz: tzinfo) -> _Time | None:
    if d.kind == "offset":
        res.from_offset = True
        a = d.anchor
        if a is None:
            res.date_errors.append(f"I couldn't tell what “{d.text}” is relative to.")
            res.unanchored_offset, res.unanchored_in_days = d.offset, d.offset_in_days
            if d.time and d.time.value:
                res.unanchored_time = d.time.value
                d.time.used = True
            return None
        if a.error:
            res.date_errors.append(a.error)
            return None
        if a.vague:
            res.date_question = f"“{a.text}” is a little open-ended. Which day did you have in mind?"
            return None
        anchor_time = a.exact_time or (a.time.value if a.time else None)
        res.anchor_date, res.anchor_time = a.value, anchor_time
        if d.offset_in_days:
            # A whole-day offset is calendar arithmetic on the user's local date (not 24 hours
            # of elapsed time), so it is unaffected by DST. The anchor's time is NOT inherited:
            # the reminder time must come from the user.
            if a.value:
                res.date = a.value + d.offset
            else:
                res.date_options = [o + d.offset for o in a.options]
                res.date_question = f"By “{a.text}”, do you mean"
            if d.time:
                _apply_time(d.time, res)
                return d.time
            return None
        # Hour/minute offsets need the anchor's exact time, and are real elapsed time:
        # the anchor is made timezone-aware (its own zone if stated, else local), the
        # offset is applied in UTC, and the result converted back to local wall-clock time.
        # This keeps "two hours before" correct across daylight-saving transitions.
        if a.value and anchor_time:
            anchor_zone = ZoneInfo(a.time.tz) if (a.time and a.time.tz) else local_tz
            anchor_dt = datetime.combine(a.value, anchor_time, tzinfo=anchor_zone)
            moment = (anchor_dt.astimezone(UTC) + d.offset).astimezone(local_tz)
            res.date, res.time = moment.date(), moment.time().replace(tzinfo=None)
            res.anchor_date, res.anchor_time = (
                anchor_dt.astimezone(local_tz).date(),
                anchor_dt.astimezone(local_tz).time().replace(tzinfo=None),
            )
        else:
            res.date = a.value
            res.time_errors.append(f"I need the exact time of “{a.text}” to work out “{d.text}”.")
        return None

    if d.error:
        res.date_errors.append(d.error)
        return None
    if d.vague:
        res.date_question = f"“{d.text}” is a little open-ended. Which day did you have in mind?"
        return None
    res.date = d.value
    if d.options:
        res.date_options = d.options
        res.date_question = f"By “{d.text}”, do you mean"
    if d.exact_time:
        res.time = d.exact_time
        return None
    if d.time:
        _apply_time(d.time, res)
        return d.time
    return None
