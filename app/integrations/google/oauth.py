"""Google OAuth 2.0 for installed apps: authorization code + PKCE (S256) + state, loopback redirect.

A new connection asks for `calendar.readonly`; `gmail.readonly` and (Phase 9.1) `gmail.compose`
are added incrementally, each only when the user asks for it. Nothing here logs or returns tokens, authorization codes,
code verifiers or the client secret.

Flow (https://developers.google.com/identity/protocols/oauth2/native-app):
1. ALIS makes a random `state` and PKCE `code_verifier`, keeps them in memory for 10 minutes,
   and sends the user's browser to Google with `state` and the S256 `code_challenge`.
2. Google redirects to http://127.0.0.1:<port>/api/accounts/google/callback?state=..&code=..
3. ALIS accepts the callback only for a known, unexpired, unused `state`, then exchanges the code
   together with the verifier. The granted scopes are checked before anything is stored.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import httpx

from app.integrations.google.errors import GoogleNotConfigured, InvalidGrant, OAuthFlowError
from app.integrations.google.tokens import GoogleTokens

SCOPE_CALENDAR_READONLY = "https://www.googleapis.com/auth/calendar.readonly"
SCOPE_GMAIL_READONLY = "https://www.googleapis.com/auth/gmail.readonly"
# Phase 9.1: create, read, update and send *drafts*. The narrowest Gmail scope that covers drafts
# (gmail.send can't create drafts; gmail.modify/mail.google.com are far broader and never requested).
SCOPE_GMAIL_COMPOSE = "https://www.googleapis.com/auth/gmail.compose"
SCOPES = [SCOPE_CALENDAR_READONLY]  # default for a new connection
# The only scopes ALIS ever requests, one per permission. Nothing that can modify labels, delete,
# or change settings, and no Calendar write scope.
PERMISSIONS = {"calendar": SCOPE_CALENDAR_READONLY, "gmail": SCOPE_GMAIL_READONLY, "gmail_write": SCOPE_GMAIL_COMPOSE}
PERMISSION_NAMES = {"calendar": "Calendar (read-only)", "gmail": "Gmail (read-only)",
                    "gmail_write": "Gmail drafts and approved sending"}  # fmt: skip
ALLOWED_SCOPES = frozenset(PERMISSIONS.values())
_NOT_GRANTED = {
    SCOPE_CALENDAR_READONLY: (
        "Calendar read access wasn't granted (the box on Google's consent screen was unticked). Connect again "
        "and allow 'See and download any calendar you can access'."
    ),
    SCOPE_GMAIL_READONLY: (
        "Gmail read access wasn't granted (the box on Google's consent screen was unticked, or your administrator "
        "blocks it). Nothing else changed. Connect Gmail again and allow 'View your email messages and settings'."
    ),
    SCOPE_GMAIL_COMPOSE: (
        "Gmail draft access wasn't granted (the box on Google's consent screen was unticked, or your administrator "
        "blocks it). Nothing else changed: read-only Gmail and Calendar keep working. To allow drafts and approved "
        "sending, connect again and allow 'Manage drafts and send emails'."
    ),
}


def permissions_of(scopes) -> dict[str, bool]:
    granted = set(scopes or [])
    return {name: scope in granted for name, scope in PERMISSIONS.items()}
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
STATE_TTL = timedelta(minutes=10)

# What Google's error codes mean, in words the user can act on. Workspace policy errors are
# reported as they are: ALIS never tries to get around an organisation's settings.
OAUTH_ERRORS = {
    "access_denied": "You (or your organisation) declined access. Nothing was connected.",
    "admin_policy_enforced": (
        "Your Google Workspace administrator's policy blocks this app (admin_policy_enforced). An administrator "
        "must allow it under Admin console → Security → Access and data control → API controls → App access "
        "control (trust the ALIS OAuth client ID, or allow the Calendar API for unconfigured apps)."
    ),
    "org_internal": (
        "This OAuth client is restricted to users of another Google organisation (org_internal). Create the OAuth "
        "client in a Google Cloud project inside your Workspace organisation, or make its consent screen External."
    ),
    "disallowed_useragent": "Google refused this browser (disallowed_useragent). Open the link in a normal browser.",
    "invalid_client": "Google rejected the OAuth client ID/secret (invalid_client). Check ALIS_GOOGLE_CLIENT_ID/SECRET.",
    "redirect_uri_mismatch": "Google rejected the redirect URI (redirect_uri_mismatch). Use a Desktop app OAuth client.",
    "invalid_scope": "Google rejected the requested scope (invalid_scope).",
}


@dataclass(frozen=True)
class ClientConfig:
    client_id: str
    client_secret: str  # for Desktop clients Google issues a secret too; it still stays out of the repo


def load_client_config(settings) -> ClientConfig:
    cid = settings.google_client_id
    secret = settings.google_client_secret.get_secret_value() if settings.google_client_secret else None
    if (not cid or not secret) and settings.google_client_secrets_file:
        path = Path(settings.google_client_secrets_file).expanduser()
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise GoogleNotConfigured(f"Can't read ALIS_GOOGLE_CLIENT_SECRETS_FILE ({type(exc).__name__}).") from None
        block = data.get("installed") or data.get("web") or {}
        cid, secret = cid or block.get("client_id"), secret or block.get("client_secret")
    if not cid or not secret:
        raise GoogleNotConfigured(
            "Google OAuth isn't configured. Set ALIS_GOOGLE_CLIENT_ID and ALIS_GOOGLE_CLIENT_SECRET "
            "(or ALIS_GOOGLE_CLIENT_SECRETS_FILE) in .env; see the README."
        )
    return ClientConfig(cid, secret)


# ------------------------------------------------------------------ state + PKCE


@dataclass(frozen=True)
class PendingAuthorization:
    state: str
    code_verifier: str
    label: str
    created_at: datetime
    scopes: tuple[str, ...] = tuple(SCOPES)  # requested in this flow (must be granted)
    incremental: bool = False  # adding a permission to an already connected account


def pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)[:96]  # 43..128 chars of [A-Za-z0-9-._~]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


class OAuthStateStore:
    """In-memory, single-use, expiring. Restarting ALIS mid-flow just means starting again."""

    MAX_PENDING = 20

    def __init__(self, clock=lambda: datetime.now(UTC), ttl: timedelta = STATE_TTL) -> None:
        self.clock, self.ttl = clock, ttl
        self._pending: dict[str, PendingAuthorization] = {}
        self._lock = threading.Lock()

    def create(self, label: str, scopes=tuple(SCOPES), incremental: bool = False) -> tuple[PendingAuthorization, str]:
        verifier, challenge = pkce_pair()
        p = PendingAuthorization(secrets.token_urlsafe(32), verifier, label, self.clock(), tuple(scopes), incremental)
        with self._lock:
            self._expire()
            while len(self._pending) >= self.MAX_PENDING:
                self._pending.pop(next(iter(self._pending)))
            self._pending[p.state] = p
        return p, challenge

    def consume(self, state: str | None) -> PendingAuthorization:
        if not state or len(state) > 200:
            raise OAuthFlowError("invalid_state", "The sign-in response is missing its state; start again.")
        with self._lock:
            self._expire()
            # Constant-time comparison against every pending state (there are at most a handful).
            match = next((k for k in self._pending if secrets.compare_digest(k, state)), None)
            p = self._pending.pop(match, None) if match else None
        if p is None:
            raise OAuthFlowError(
                "invalid_state", "This sign-in link is unknown, already used or expired (10 minutes). Start again."
            )
        return p

    def _expire(self) -> None:
        cutoff = self.clock() - self.ttl
        for k in [k for k, v in self._pending.items() if v.created_at < cutoff]:
            del self._pending[k]

    def __len__(self) -> int:
        return len(self._pending)


# ------------------------------------------------------------------ token endpoint


class GoogleOAuth:
    def __init__(self, client: ClientConfig, redirect_uri: str, http: httpx.AsyncClient, clock=lambda: datetime.now(UTC)):
        self.client, self.redirect_uri, self.http, self.clock = client, redirect_uri, http, clock

    def authorization_url(
        self, state: str, code_challenge: str, login_hint: str | None = None, scopes=tuple(SCOPES),
        incremental: bool = False,
    ) -> str:  # fmt: skip
        if not scopes or not set(scopes) <= ALLOWED_SCOPES:
            raise ValueError("Only ALIS's own scopes may be requested.")
        params = {
            "response_type": "code",
            "client_id": self.client.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(scopes),
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "access_type": "offline",  # a refresh token, so ALIS keeps working after an hour
            "prompt": "consent",
            # Incremental authorisation: keep what this account already granted (e.g. Calendar) and add the new scope.
            "include_granted_scopes": "true" if incremental else "false",
        }
        if login_hint:
            params["login_hint"] = login_hint
        return f"{AUTH_URL}?{urlencode(params)}"

    async def exchange_code(self, code: str, code_verifier: str, required=tuple(SCOPES)) -> GoogleTokens:
        if not code or len(code) > 2048:
            raise OAuthFlowError("invalid_request", "Google's response did not include a valid authorization code.")
        data = await self._post_token({
            "grant_type": "authorization_code", "code": code, "code_verifier": code_verifier,
            "redirect_uri": self.redirect_uri,
        })  # fmt: skip
        tokens = self._parse(data, previous_refresh=None, required=required)
        if not tokens.refresh_token:
            raise OAuthFlowError("no_refresh_token", "Google did not issue a refresh token; start the connection again.")
        return tokens

    async def refresh(self, refresh_token: str) -> GoogleTokens:
        data = await self._post_token({"grant_type": "refresh_token", "refresh_token": refresh_token})
        return self._parse(data, previous_refresh=refresh_token, required=())

    async def revoke(self, token: str) -> bool:
        try:
            r = await self.http.post(REVOKE_URL, data={"token": token})
        except httpx.HTTPError:
            return False
        return r.status_code == 200

    async def _post_token(self, form: dict) -> dict:
        form = {**form, "client_id": self.client.client_id, "client_secret": self.client.client_secret}
        try:
            r = await self.http.post(TOKEN_URL, data=form, headers={"Accept": "application/json"})
        except httpx.HTTPError as exc:
            raise OAuthFlowError("network_error", f"Couldn't reach Google's token endpoint ({type(exc).__name__}).") from None
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code != 200:
            code = str(body.get("error") or f"http_{r.status_code}")[:64]
            desc = str(body.get("error_description") or "")[:200]
            msg = OAUTH_ERRORS.get(code, f"Google refused the request ({code}{': ' + desc if desc else ''}).")
            if code == "invalid_grant":
                raise InvalidGrant(code, "Google no longer accepts ALIS's access for this account (revoked or expired). Reconnect it.")
            raise OAuthFlowError(code, msg)
        if not isinstance(body, dict):
            raise OAuthFlowError("invalid_response", "Google's token response was not understood.")
        return body

    def _parse(self, data: dict, previous_refresh: str | None, required=()) -> GoogleTokens:
        access, ttype, expires = data.get("access_token"), data.get("token_type"), data.get("expires_in")
        if not isinstance(access, str) or not access or str(ttype).lower() != "bearer":
            raise OAuthFlowError("invalid_response", "Google's token response was missing an access token.")
        if not isinstance(expires, int | float) or expires <= 0:
            raise OAuthFlowError("invalid_response", "Google's token response had no valid expiry.")
        granted = str(data.get("scope") or "").split()
        for scope in required:
            if scope not in granted:
                # Granular consent: the user may untick a box on Google's screen.
                raise OAuthFlowError("scope_not_granted", _NOT_GRANTED.get(scope, "A requested permission wasn't granted."))
        granted = [g for g in granted if g in ALLOWED_SCOPES]  # remember only ALIS's own scopes
        refresh = data.get("refresh_token") if isinstance(data.get("refresh_token"), str) else previous_refresh
        return GoogleTokens(access, refresh, self.clock() + timedelta(seconds=float(expires)), granted)
