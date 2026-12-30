"""Application clock. All "now" values come from here so tests can fix time."""

from collections.abc import Callable
from datetime import datetime
from zoneinfo import ZoneInfo

Clock = Callable[[], datetime]


def system_clock(timezone: str) -> Clock:
    tz = ZoneInfo(timezone)
    return lambda: datetime.now(tz)


def fixed_clock(moment: datetime) -> Clock:
    if moment.tzinfo is None:
        raise ValueError("Clock time must be timezone-aware.")
    return lambda: moment
