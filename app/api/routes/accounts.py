"""Connected accounts and the Google OAuth flow. Local-only: requests from other hosts are refused."""

import html
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel

from app.integrations.google.errors import GoogleError, OAuthFlowError
from app.services.accounts import AccountOut
from app.services.errors import ConflictError, InvalidOperationError

def local_only(request: Request) -> None:
    """Defence in depth: the LocalRequestGuard middleware already refuses non-loopback clients."""
    from app.core.config import get_settings

    host = (request.client.host if request.client else "") or ""
    if host.lower() not in set(get_settings().trusted_clients):
        raise HTTPException(status_code=403, detail="Account management is only available from this computer.")


router = APIRouter(prefix="/api/accounts", tags=["accounts"], dependencies=[Depends(local_only)])


def connector(request: Request):
    return request.app.state.google


class ConnectRequest(BaseModel):
    label: Literal["work", "personal"] = "work"
    login_hint: str | None = None  # optional email to preselect on Google's screen
    # Read-only permissions to ask for. Adding one to a connected account asks Google only for
    # the new one (incremental authorisation); existing permissions are kept.
    permissions: list[Literal["calendar", "gmail", "gmail_write"]] = ["calendar"]


class ConnectStart(BaseModel):
    authorization_url: str
    label: str
    expires_at: datetime
    permissions: list[str]
    instructions: str = "Open authorization_url in your browser and approve the access requested."


class PermissionResult(BaseModel):
    account: AccountOut
    permission: str
    note: str


class DisconnectResult(BaseModel):
    account: AccountOut
    revoked_at_google: bool


@router.get("", response_model=list[AccountOut])
def list_accounts(request: Request):
    return connector(request).accounts.list()


@router.post("/google/connect", response_model=ConnectStart)
def start_connect(body: ConnectRequest, request: Request):
    perms: list[str] = [str(p) for p in dict.fromkeys(body.permissions)] or ["calendar"]
    url, expires = connector(request).start(body.label, body.login_hint, tuple(perms))
    return ConnectStart(authorization_url=url, label=body.label, expires_at=expires, permissions=perms)


@router.get("/google/connect", include_in_schema=True)
def start_connect_redirect(
    request: Request, label: Annotated[Literal["work", "personal"], Query()] = "work",
    permissions: Annotated[str, Query(pattern=r"^(calendar|gmail|gmail_write)(,(calendar|gmail|gmail_write)){0,2}$")] = "calendar",
):  # fmt: skip
    """Convenience for a browser: redirects straight to Google's consent screen.

    `permissions=gmail` adds read-only Gmail to a connected account (Calendar is kept)."""
    url, _ = connector(request).start(label, None, tuple(dict.fromkeys(permissions.split(","))))
    return RedirectResponse(url, status_code=303)


@router.get("/google/callback", response_class=HTMLResponse, include_in_schema=False)
async def oauth_callback(
    request: Request, state: str | None = None, code: str | None = None, error: str | None = None,
):  # fmt: skip
    # Note: `code` is never logged or echoed back.
    try:
        acc = await connector(request).complete(state, code, error)
    except (OAuthFlowError, ConflictError, InvalidOperationError) as exc:
        return _page("ALIS couldn't connect the account", str(exc), 400)
    except GoogleError as exc:
        return _page("ALIS couldn't connect the account", str(exc), 503)
    from app.integrations.google.oauth import PERMISSION_NAMES

    granted = [PERMISSION_NAMES[n] for n in PERMISSION_NAMES if acc.permissions.get(n)]
    note = ("ALIS can create Gmail drafts, and sends an email only after you approve that exact message."
            if acc.permissions.get("gmail_write") else "ALIS can't send, change or delete anything.")  # fmt: skip
    return _page(
        "Connected",
        f"Your {acc.label} Google account {acc.email} is connected to ALIS with: {', '.join(granted) or 'nothing'}. "
        f"{note} You can close this tab.",
        200,
    )


@router.get("/{selector}", response_model=AccountOut)
def account_status(selector: str, request: Request):
    return connector(request).accounts.get(selector)


@router.post("/{selector}/disconnect", response_model=DisconnectResult)
async def disconnect(selector: str, request: Request):
    acc, revoked = await connector(request).disconnect(selector)
    return DisconnectResult(account=acc, revoked_at_google=revoked)


@router.post("/{selector}/permissions/{permission}/disconnect", response_model=PermissionResult)
def disable_permission(selector: str, permission: Literal["calendar", "gmail", "gmail_write"], request: Request):
    """Stop ALIS using one permission (e.g. Gmail) while keeping the other.

    This is enforced inside ALIS. Google grants an app's permissions together, so the only way to
    withdraw them at Google is to disconnect the whole account (or remove ALIS at
    myaccount.google.com/permissions). Re-enable with /google/connect?permissions=gmail."""
    acc = connector(request).disable_permission(selector, permission)
    return PermissionResult(account=acc, permission=permission, note=(
        f"ALIS will no longer use {permission}. Google still lists the grant until you disconnect the account "
        "or remove ALIS at https://myaccount.google.com/permissions."))  # fmt: skip


@router.delete("/{selector}", response_model=DisconnectResult)
async def disconnect_delete(selector: str, request: Request):
    return await disconnect(selector, request)


def _page(title: str, message: str, status: int) -> HTMLResponse:
    body = (
        "<!doctype html><meta charset=utf-8><title>ALIS</title>"
        f"<body style='font-family:sans-serif;max-width:40em;margin:3em auto'><h1>{html.escape(title)}</h1>"
        f"<p>{html.escape(message)}</p></body>"
    )
    return HTMLResponse(body, status_code=status, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})
