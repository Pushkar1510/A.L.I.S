"""Gmail drafts and send proposals (Phase 9.1). Local-only, like every Gmail route.

There is deliberately no route that sends. `POST .../drafts/{id}/send` only *prepares* an
approval for sending that exact draft; the email goes out only when that approval is approved and
executed through /api/approvals (the approval controller is the only path to Gmail's send call).
"""

from fastapi import APIRouter, Depends, Request

from app.api.routes.accounts import local_only
from app.services.approvals import ApprovalOut
from app.services.errors import InvalidOperationError
from app.services.gmail_drafts import DraftIn, DraftView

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


@router.post("/{account}/drafts/{draft_id}/send", response_model=ApprovalOut, status_code=202)
async def propose_send(account: str, draft_id: str, request: Request):
    """Prepare (not perform) sending this draft. Review and approve it at /approvals/{id}."""
    return await drafts(request).propose_send(account, _check_id(draft_id))


@router.get("/{account}/sends/{approval_id}", response_model=ApprovalOut)
def send_status(account: str, approval_id: str, request: Request):
    """The state of a send request. To check Gmail after an uncertain result, POST
    /api/approvals/{id}/reconcile; to record what you found, POST /api/approvals/{id}/resolve."""
    out = request.app.state.services.approvals.get(approval_id)
    acc = request.app.state.google.accounts.get(account)
    if out.action_type != "email.send" or (out.payload.get("account") or {}).get("id") != acc.id:
        from app.services.errors import NotFoundError

        raise NotFoundError("No such send request for this account.")
    return out
