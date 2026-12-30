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

LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient"}  # "testclient": Starlette's in-process test peer


def local_only(request: Request) -> None:
    host = request.client.host if request.client else None
    if host not in LOOPBACK:
        raise HTTPException(status_code=403, detail="Account management is only available from this computer.")


router = APIRouter(prefix="/api/accounts", tags=["accounts"], dependencies=[Depends(local_only)])


def connector(request: Request):
    return request.app.state.google


class ConnectRequest(BaseModel):
    label: Literal["work", "personal"] = "work"
    login_hint: str | None = None  # optional email to preselect on Google's screen


class ConnectStart(BaseModel):
    authorization_url: str
    label: str
    expires_at: datetime
    instructions: str = "Open authorization_url in your browser and approve read-only calendar access."


class DisconnectResult(BaseModel):
    account: AccountOut
    revoked_at_google: bool


@router.get("", response_model=list[AccountOut])
def list_accounts(request: Request):
    return connector(request).accounts.list()


@router.post("/google/connect", response_model=ConnectStart)
def start_connect(body: ConnectRequest, request: Request):
    url, expires = connector(request).start(body.label, body.login_hint)
    return ConnectStart(authorization_url=url, label=body.label, expires_at=expires)


@router.get("/google/connect", include_in_schema=True)
def start_connect_redirect(request: Request, label: Annotated[Literal["work", "personal"], Query()] = "work"):
    """Convenience for a browser: redirects straight to Google's consent screen."""
    url, _ = connector(request).start(label)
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
    return _page(
        "Connected",
        f"Your {acc.label} Google account {acc.email} is connected to ALIS with read-only calendar access. "
        "You can close this tab.",
        200,
    )


@router.get("/{selector}", response_model=AccountOut)
def account_status(selector: str, request: Request):
    return connector(request).accounts.get(selector)


@router.post("/{selector}/disconnect", response_model=DisconnectResult)
async def disconnect(selector: str, request: Request):
    acc, revoked = await connector(request).disconnect(selector)
    return DisconnectResult(account=acc, revoked_at_google=revoked)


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
