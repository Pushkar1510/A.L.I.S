"""Deterministic date resolution. Fixed clock: Tuesday 29 Dec 2026, 10:00 Asia/Kolkata."""

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from app.nlu.dates import resolve

from .conftest import KOLKATA, NOW


# 1. One day before a Friday deadline
def test_one_day_before_friday_deadline():
    r = resolve("My project report is due Friday at 5 PM. Remind me one day before.", NOW)
    assert r.date == date(2026, 12, 31)
    assert r.time is None  # the deadline's 5 PM is NOT the reminder time
    assert r.anchor_date == date(2027, 1, 1) and r.anchor_time == time(17, 0)
    assert r.from_offset


def test_day_before_with_explicit_anchor():
    r = resolve("Remind me the day before Friday at 9 am", NOW)
    assert r.date == date(2026, 12, 31)


def test_hours_before_anchor_uses_anchor_time():
    r = resolve("Remind me two hours before the meeting tomorrow at 3 PM", NOW)
    assert (r.date, r.time) == (date(2026, 12, 30), time(13, 0))


# 2. Tomorrow
@pytest.mark.parametrize("text", ["tomorrow", "Remind me tomorrow", "tmrw please"])
def test_tomorrow(text):
    r = resolve(text, NOW)
    assert r.date == date(2026, 12, 30) and r.time is None


def test_day_after_tomorrow():
    assert resolve("the day after tomorrow", NOW).date == date(2026, 12, 31)


# 3. Next Friday
def test_next_friday_said_on_tuesday_is_ambiguous():
    r = resolve("next Friday", NOW)
    assert r.date is None
    assert r.date_options == [date(2027, 1, 1), date(2027, 1, 8)]


def test_next_friday_said_on_saturday_is_unambiguous():
    saturday = datetime(2027, 1, 2, 9, 0, tzinfo=KOLKATA)
    assert resolve("next Friday", saturday).date == date(2027, 1, 8)


def test_plain_friday_is_upcoming_friday():
    assert resolve("Friday", NOW).date == date(2027, 1, 1)


def test_next_monday_at_5pm():
    r = resolve("Next Monday at 5 PM", NOW)
    assert (r.date, r.time) == (date(2027, 1, 4), time(17, 0))


def test_in_two_hours():
    r = resolve("in two hours", NOW)
    assert (r.date, r.time) == (date(2026, 12, 29), time(12, 0))


def test_in_three_days():
    r = resolve("in 3 days", NOW)
    assert r.date == date(2027, 1, 1) and r.time is None


# 4. Missing time stays missing
def test_no_time_is_not_invented():
    r = resolve("Remind me on Thursday to call Sam", NOW)
    assert r.date == date(2026, 12, 31)
    assert r.time is None and not r.time_options


# 5. Ambiguous dates and times
def test_numeric_date_ambiguous_day_month_order():
    r = resolve("on 05/06", NOW)
    assert r.date is None and r.date_options == [date(2027, 5, 6), date(2027, 6, 5)]


def test_numeric_date_unambiguous_when_day_over_12():
    assert resolve("on 25/01", NOW).date == date(2027, 1, 25)


def test_bare_hour_is_ambiguous_am_pm():
    r = resolve("tomorrow at 5", NOW)
    assert r.date == date(2026, 12, 30)
    assert r.time is None and r.time_options == [time(5, 0), time(17, 0)]


@pytest.mark.parametrize("text", ["next week", "remind me later", "sometime this month"])
def test_vague_date_asks(text):
    r = resolve(text, NOW)
    assert r.date is None and r.date_question


def test_vague_time_of_day():
    r = resolve("tomorrow morning", NOW)
    assert r.date == date(2026, 12, 30) and r.time is None and r.vague_time == "morning"


def test_two_unrelated_dates_is_ambiguous():
    r = resolve("Friday or Monday", NOW)
    assert r.date is None and len(r.date_options) == 2


# 6. Explicit times
@pytest.mark.parametrize(
    "text,expected",
    [
        ("tomorrow at 5:30 pm", time(17, 30)),
        ("tomorrow at 17:45", time(17, 45)),
        ("tomorrow at noon", time(12, 0)),
        ("tomorrow at 9 a.m.", time(9, 0)),
        ("tomorrow at 12 am", time(0, 0)),
    ],
)
def test_explicit_time(text, expected):
    r = resolve(text, NOW)
    assert r.date == date(2026, 12, 30) and r.time == expected


def test_explicit_date_formats():
    assert resolve("on 15 January", NOW).date == date(2027, 1, 15)
    assert resolve("on January 15th", NOW).date == date(2027, 1, 15)
    assert resolve("on 2027-02-03", NOW).date == date(2027, 2, 3)
    assert resolve("on 31 December", NOW).date == date(2026, 12, 31)


def test_weekday_with_date_agreeing():
    assert resolve("Friday, 8 January", NOW).date == date(2027, 1, 8)


# 7. Invalid dates and times
@pytest.mark.parametrize("text", ["31 February", "2026-13-01", "on 32/01"])
def test_invalid_date(text):
    r = resolve(text, NOW)
    assert r.date is None and r.date_errors


@pytest.mark.parametrize("text", ["tomorrow at 25:00", "tomorrow at 13 pm"])
def test_invalid_time(text):
    r = resolve(text, NOW)
    assert r.time is None and r.time_errors


def test_weekday_date_mismatch_is_error():
    r = resolve("Thursday, 8 January", NOW)
    assert r.date is None and "Friday" in r.date_errors[0]


# 9. Timezones
def test_utc_converted_to_local():
    r = resolve("tomorrow at 9 AM UTC", NOW)
    assert (r.date, r.time) == (date(2026, 12, 30), time(14, 30))


def test_conversion_can_change_the_date():
    r = resolve("tomorrow at 11 pm UTC", NOW)
    assert (r.date, r.time) == (date(2026, 12, 31), time(4, 30))


def test_iana_zone_respects_dst():
    summer = resolve("on 1 July at 9 AM Europe/London", NOW)  # BST, UTC+1
    winter = resolve("on 1 February at 9 AM Europe/London", NOW)  # GMT, UTC+0
    assert summer.time == time(13, 30)
    assert winter.time == time(14, 30)


def test_relative_dates_use_the_clock_timezone():
    # 20:00 UTC on 29 Dec is already 30 Dec in Kolkata, so "tomorrow" is 31 Dec there.
    utc_now = datetime(2026, 12, 29, 20, 0, tzinfo=ZoneInfo("UTC"))
    assert resolve("tomorrow", utc_now.astimezone(KOLKATA)).date == date(2026, 12, 31)
    assert resolve("tomorrow", utc_now).date == date(2026, 12, 30)


def test_naive_clock_rejected():
    with pytest.raises(ValueError):
        resolve("tomorrow", datetime(2026, 12, 29, 10, 0))
