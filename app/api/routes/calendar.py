"""Read-only calendar endpoints. Every route names the account: /api/calendar/{account}/...

`account` is the account's id or label ("work"). There are deliberately no POST/PUT/PATCH/DELETE
routes here: ALIS cannot create, change or delete calendar data.
"""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Query, Request

from app.services.calendar import Availability, EventList, NextEvent

router = APIRouter(prefix="/api/calendar", tags=["calendar"])


def cal(request: Request):
    return request.app.state.calendar


@router.get("/{account}/today", response_model=EventList)
async def today(account: str, request: Request):
    return await cal(request).today(account)


@router.get("/{account}/events", response_model=EventList)
async def events_between(
    account: str, request: Request, start: date, end: date,
    limit: Annotated[int | None, Query(ge=1, le=2500)] = None,
):  # fmt: skip
    """Events overlapping the local dates start..end (inclusive), in the calendar's timezone."""
    return await cal(request).days(account, start, end, limit=limit)


@router.get("/{account}/upcoming", response_model=EventList)
async def upcoming(
    account: str, request: Request, days: Annotated[int | None, Query(ge=1, le=90)] = None,
    limit: Annotated[int | None, Query(ge=1, le=2500)] = None,
):  # fmt: skip
    return await cal(request).upcoming(account, days, limit)


@router.get("/{account}/next", response_model=NextEvent)
async def next_event(account: str, request: Request):
    return await cal(request).next_event(account)


@router.get("/{account}/search", response_model=EventList)
async def search(
    account: str, request: Request, q: Annotated[str, Query(min_length=1, max_length=200)],
    start: date | None = None, end: date | None = None,
):  # fmt: skip
    """Search titles/descriptions/attendees (Google's `q`). Default range: today + 30 days."""
    return await cal(request).search(account, q, start, end)


@router.get("/{account}/availability", response_model=Availability)
async def availability(
    account: str, request: Request, start: date | None = None, end: date | None = None,
    min_minutes: Annotated[int, Query(ge=5, le=480)] = 15,
):  # fmt: skip
    """Free periods within working hours (Mon–Fri), from Google's free/busy data. Default: today."""
    svc = cal(request)
    acc = svc.account(account)
    start = start or svc.today_local(acc)
    return await svc.availability(account, start, end or start, min_minutes)
