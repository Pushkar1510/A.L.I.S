"""The unified daily briefing: GET /api/briefing (read-only, on request only, never scheduled).

Combines every connected calendar account, the work mailbox, tasks and reminders. Each source keeps
its own status and reason code; `complete` is true only when all of them answered in full. The
response carries email subjects and senders but never bodies, snippets, links, tokens or raw errors.
`summary=false` (the default) never calls the model and leaves `summary` null. `summary=true` asks
the local model for a short summary of the briefing (template fallback when it fails or times out);
`summary_source` says which ("model", "template" or "none"). The summary never changes the briefing.
Local-only, like the Gmail and account routes: it is personal data.
"""

import logging
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.api.routes.accounts import local_only
from app.services.briefing import DailyBriefing
from app.services.errors import InvalidOperationError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["briefing"], dependencies=[Depends(local_only)])


def briefing_service(request: Request):
    return request.app.state.briefing


def summarizer(request: Request):
    return request.app.state.briefing_summary


@router.get("/briefing", response_model=DailyBriefing)
async def daily_briefing(
    service: Annotated[object, Depends(briefing_service)],
    summarize: Annotated[object, Depends(summarizer)],
    day: Annotated[date | None, Query(alias="date", description="YYYY-MM-DD; today (default) or up to calendar_upcoming_days ahead")] = None,
    summary: Annotated[bool, Query(description="Add a short summary (local model, template fallback)")] = False,
) -> DailyBriefing:
    try:
        b = await service.build(day)  # type: ignore[attr-defined]
    except InvalidOperationError:
        raise
    except Exception as exc:  # each source already reports its own failures; this is a last resort
        logger.error("briefing failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="The briefing couldn't be built right now.") from None
    if not summary:
        return b
    return await summarize.summarize(b)  # type: ignore[attr-defined]  # never raises; falls back to the template
