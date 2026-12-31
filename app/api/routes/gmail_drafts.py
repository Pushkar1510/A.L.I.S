"""Gmail drafts and send proposals (Phase 9.1; replies, reply-all and forwards since 9.2).
Local-only, like every Gmail route.

There is deliberately no route that sends. `POST .../drafts/{id}/send` only *prepares* an
approval for sending that exact draft; the email goes out only when that approval is approved and
executed through /api/approvals (the approval controller is the only path to Gmail's send call).

Phase 9.2: `POST .../messages/{id}/reply|reply-all|forward` create drafts from the original as
Gmail returns it (callers can't supply recipients, subject, thread or headers for replies), and
`POST .../drafts/{id}/send` with {"action", "original_message_id"} prepares their approval.
"""

from typing import Annotated

from fastapi import APIRouter, Body, Depends, Request
from fastapi.responses import JSONResponse

from app.api.routes.accounts import local_only
from app.security.policy import ActionType
from app.services.approvals import ApprovalOut
from app.services.errors import InvalidOperationError
from app.services.gmail_drafts import (
    DraftIn,
    DraftView,
    ForwardIn,
    NeedsClarification,
    ReplyIn,
    SendIn,
    SendProposal,
)

router = APIRouter(prefix="/api/gmail", tags=["gmail drafts"], dependencies=[Depends(local_only)])


def drafts(request: Request):
    return request.app.state.drafts


def _check_id(value: str) -> str:
    import re

    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,128}", value or ""):
        raise InvalidOperationError("That isn't a valid Gmail draft id.")
    return value


@router.get("/{account}/write-status")
def write_status(account: str, request: Request) -> dict:
    """Which Gmail permissions are granted (read, drafts/send), and whether real sending is on."""
    return drafts(request).status(account)


@router.post("/{account}/drafts", response_model=DraftView, status_code=201)
async def create_draft(account: str, body: DraftIn, request: Request):
    """Create a plain-text draft in your Gmail Drafts folder. Nothing is sent."""
    return await drafts(request).create(account, body)


@router.get("/{account}/drafts/{draft_id}", response_model=DraftView)
async def get_draft(account: str, draft_id: str, request: Request):
    """The complete draft as Gmail has it now (recipients, subject, body, attachment names)."""
    return await drafts(request).get(account, _check_id(draft_id))


def _clarify(exc: NeedsClarification) -> JSONResponse:
    """ALIS doesn't guess: 409 with the choices; ask again with list_choice. No draft was created."""
    return JSONResponse(status_code=409, headers={"Cache-Control": "no-store"}, content={
        "status": "needs_clarification", "detail": str(exc), "options": exc.options,
        "retry_with": "list_choice", "draft_created": False, "sent": False})  # fmt: skip


async def _reply(account: str, message_id: str, body: ReplyIn, request: Request, mode: str):
    try:
        return await drafts(request).create_reply(account, _check_id(message_id), body.body, mode=mode,  # type: ignore[arg-type]
                                                  expected_thread=body.expected_thread_id, quote=body.quote,
                                                  list_choice=body.list_choice)  # fmt: skip
    except NeedsClarification as exc:
        return _clarify(exc)


@router.post("/{account}/messages/{message_id}/reply", response_model=DraftView, status_code=201)
async def create_reply(account: str, message_id: str, body: ReplyIn, request: Request):
    """A reply draft (to Reply-To, else From) in the original's thread. Nothing is sent."""
    return await _reply(account, message_id, body, request, "reply")


@router.post("/{account}/messages/{message_id}/reply-all", response_model=DraftView, status_code=201)
async def create_reply_all(account: str, message_id: str, body: ReplyIn, request: Request):
    """A reply-all draft (everyone on To/Cc except you; never Bcc). Nothing is sent."""
    return await _reply(account, message_id, body, request, "reply_all")


@router.post("/{account}/messages/{message_id}/forward", response_model=DraftView, status_code=201)
async def create_forward(account: str, message_id: str, body: ForwardIn, request: Request):
    """A forward draft to the given address(es), in a new thread. Refused if the email has attachments."""
    return await drafts(request).create_forward(account, _check_id(message_id), body.to, body.intro, cc=body.cc,
                                                bcc=body.bcc, expected_thread=body.expected_thread_id)  # fmt: skip


@router.post("/{account}/drafts/{draft_id}/send", response_model=SendProposal, status_code=202)
async def propose_send(account: str, draft_id: str, request: Request, body: Annotated[SendIn | None, Body()] = None):
    """Prepare (not perform) sending this draft. Review and approve it at /approvals/{id}.
    For a reply, reply-all or forward, give {"action": ..., "original_message_id": ...}."""
    svc, spec = drafts(request), body or SendIn()
    if spec.action == "email.send":
        if spec.original_message_id is not None:
            raise InvalidOperationError("A new email has no original message; use action email.reply, "
                                        "email.reply_all or email.forward.")  # fmt: skip
        out = await svc.propose_send(account, _check_id(draft_id))
    else:
        if not spec.original_message_id:
            raise InvalidOperationError("original_message_id is required for replies and forwards.")
        out = await svc.propose_threaded(account, _check_id(draft_id), ActionType(spec.action), spec.original_message_id)
    return svc.proposal(out)


@router.get("/{account}/sends/{approval_id}", response_model=ApprovalOut)
def send_status(account: str, approval_id: str, request: Request):
    """The state of a send request. To check Gmail after an uncertain result, POST
    /api/approvals/{id}/reconcile; to record what you found, POST /api/approvals/{id}/resolve."""
    out = request.app.state.services.approvals.get(approval_id)
    acc = request.app.state.google.accounts.get(account)
    kinds = ("email.send", "email.reply", "email.reply_all", "email.forward")
    if out.action_type not in kinds or (out.payload.get("account") or {}).get("id") != acc.id:
        from app.services.errors import NotFoundError

        raise NotFoundError("No such send request for this account.")
    return out
