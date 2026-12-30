"""Read-only Gmail endpoints. Every route names the account: /api/gmail/{account}/...

`account` is the account's id or label ("work"). There are deliberately no POST/PUT/PATCH/DELETE
routes: ALIS cannot send, reply, forward, draft, archive, label, mark, delete or change settings.
Responses contain email content fetched for this request only (never stored) and no tokens.
Local-only, like account management: email is personal data.
"""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import ValidationError

from app.api.routes.accounts import local_only
from app.services.errors import InvalidOperationError
from app.services.gmail import ActionItemList, Briefing, EmailDetail, EmailList, EmailSearch, ThreadView

router = APIRouter(prefix="/api/gmail", tags=["gmail"], dependencies=[Depends(local_only)])
Limit = Annotated[int | None, Query(ge=1, le=100)]
PageToken = Annotated[str | None, Query(max_length=200, pattern=r"^[A-Za-z0-9_\-]+$")]


def gm(request: Request):
    return request.app.state.gmail


@router.get("/{account}/status")
def status(account: str, request: Request) -> dict:
    """Whether Gmail (and Calendar) read-only permissions are granted and usable."""
    return gm(request).status(account)


@router.get("/{account}/inbox", response_model=EmailList)
async def inbox(account: str, request: Request, limit: Limit = None, page_token: PageToken = None):
    """Recent inbox messages (headers + Gmail's snippet; no bodies)."""
    return await gm(request).inbox(account, limit, page_token)


@router.get("/{account}/unread", response_model=EmailList)
async def unread(account: str, request: Request, limit: Limit = None, page_token: PageToken = None):
    return await gm(request).unread(account, limit, page_token)


@router.get("/{account}/messages/{message_id}", response_model=EmailDetail)
async def message(account: str, message_id: str, request: Request):
    """One email: sender, recipients, sanitised text body, attachment names (never downloaded)."""
    _check_id(message_id)
    return await gm(request).message(account, message_id)


@router.get("/{account}/threads/{thread_id}", response_model=ThreadView)
async def thread(account: str, thread_id: str, request: Request):
    """A conversation, oldest first, with who wrote last and an extractive summary."""
    _check_id(thread_id)
    return await gm(request).thread(account, thread_id)


def _search(sender, to, subject, keywords, after, before, unread, has_attachment, q, limit, page_token) -> EmailSearch:
    try:
        return EmailSearch(sender=sender, to=to, subject=subject, keywords=keywords, after=after, before=before,
                           unread=unread, has_attachment=has_attachment, query=q, max_results=limit,
                           page_token=page_token)  # fmt: skip
    except ValidationError as exc:
        raise InvalidOperationError("; ".join(e["msg"] for e in exc.errors())) from None


@router.get("/{account}/search", response_model=EmailList)
async def search(
    account: str, request: Request,
    sender: Annotated[str | None, Query(alias="from", max_length=100)] = None,
    to: Annotated[str | None, Query(max_length=100)] = None,
    subject: Annotated[str | None, Query(max_length=100)] = None,
    keywords: Annotated[str | None, Query(max_length=100)] = None,
    after: date | None = None, before: date | None = None, unread: bool | None = None,
    has_attachment: bool | None = None,
    q: Annotated[str | None, Query(max_length=200, description="Gmail search syntax, e.g. from:ana subject:report")] = None,
    limit: Limit = None, page_token: PageToken = None,
):  # fmt: skip
    s = _search(sender, to, subject, keywords, after, before, unread, has_attachment, q, limit, page_token)
    return await gm(request).search(account, s)


@router.get("/{account}/briefing", response_model=Briefing)
async def briefing(
    account: str, request: Request, per_section: Annotated[int | None, Query(ge=1, le=50)] = None,
    scan: Limit = None,
):  # fmt: skip
    """Morning inbox briefing over unread mail. Generated on request only (never scheduled)."""
    return await gm(request).briefing(account, per_section, scan)


@router.get("/{account}/action-items", response_model=ActionItemList)
async def action_items(
    account: str, request: Request,
    q: Annotated[str | None, Query(max_length=200)] = None, limit: Limit = None,
):  # fmt: skip
    """Requests addressed to you, with quoted evidence. Suggestions only: nothing is created."""
    s = _search(None, None, None, None, None, None, None, None, q, None, None) if q else None
    return await gm(request).action_items(account, s, limit)


def _check_id(value: str) -> None:
    import re

    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,128}", value):
        raise InvalidOperationError("That isn't a valid Gmail id.")
