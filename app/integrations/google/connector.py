"""Connecting, refreshing and disconnecting Google accounts.

Responsibilities kept apart:
- AccountService (database): which accounts exist and their status. No secrets.
- TokenStore (keyring/file): the tokens, under the account's credential reference.
- GoogleOAuth: talking to Google's OAuth endpoints.
Each account has its own refresh lock, so concurrent requests refresh a token at most once,
and one account's tokens are never used for another account.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from app.db.models import AccountStatus
from app.integrations.google.calendar_api import AuthExpired, GoogleCalendarAPI
from app.integrations.google.errors import (
    AccountUnavailable,
    CalendarUnavailable,
    GoogleNotConfigured,
    InvalidGrant,
    OAuthFlowError,
)
from app.integrations.google.oauth import OAUTH_ERRORS, GoogleOAuth, OAuthStateStore, load_client_config
from app.integrations.google.tokens import GoogleTokens, TokenStore
from app.services.accounts import AccountOut, AccountService
from app.services.errors import ConflictError, InvalidOperationError

logger = logging.getLogger(__name__)
REFRESH_MARGIN = timedelta(seconds=60)


def credential_ref(account_id: str) -> str:
    return f"google/{account_id}"


class GoogleConnector:
    def __init__(self, settings, accounts: AccountService, tokens: TokenStore, http: httpx.AsyncClient,
                 clock=lambda: datetime.now(UTC), api: GoogleCalendarAPI | None = None) -> None:  # fmt: skip
        self.settings, self.accounts, self.tokens, self.http, self.clock = settings, accounts, tokens, http, clock
        self.api = api or GoogleCalendarAPI(http)
        self.states = OAuthStateStore(clock)
        self._locks: dict[str, asyncio.Lock] = {}

    # ------------------------------------------------------------------ configuration

    def _oauth(self) -> GoogleOAuth:
        return GoogleOAuth(load_client_config(self.settings), self.settings.google_redirect_uri, self.http, self.clock)

    def configured(self) -> tuple[bool, str | None]:
        try:
            load_client_config(self.settings)
        except GoogleNotConfigured as exc:
            return False, str(exc)
        return True, None

    # ------------------------------------------------------------------ connect

    def start(self, label: str, login_hint: str | None = None) -> tuple[str, datetime]:
        label = (label or "").strip().lower()
        if label not in self.settings.google_allowed_labels:
            if label == "personal":
                raise InvalidOperationError("Connecting a personal Google account isn't enabled yet; only 'work' is.")
            raise InvalidOperationError(f"Label must be one of: {', '.join(self.settings.google_allowed_labels)}.")
        oauth = self._oauth()  # raises GoogleNotConfigured before any state is created
        pending, challenge = self.states.create(label)
        return oauth.authorization_url(pending.state, challenge, login_hint), pending.created_at + self.states.ttl

    async def complete(self, state: str | None, code: str | None, error: str | None) -> AccountOut:
        pending = self.states.consume(state)  # CSRF check first, also for error responses
        if error:
            code_ = error[:64]
            raise OAuthFlowError(code_, OAUTH_ERRORS.get(code_, f"Google returned an error ({code_}). Nothing was connected."))
        oauth = self._oauth()
        tokens = await oauth.exchange_code(code or "", pending.code_verifier)
        try:
            cal = await self.api.get_calendar(tokens.access_token, "primary")
        except (CalendarUnavailable, AuthExpired) as exc:
            await oauth.revoke(tokens.refresh_token or tokens.access_token)
            raise OAuthFlowError("calendar_unavailable", f"Signed in, but couldn't read your primary calendar: {exc}") from None
        email = str(cal.get("id") or "")
        tz = _zone_or_none(cal.get("timeZone"))
        try:
            account_id, is_new = self.accounts.prepare(pending.label, email)
        except (ConflictError, InvalidOperationError):
            await oauth.revoke(tokens.refresh_token or tokens.access_token)
            raise
        ref = credential_ref(account_id)
        self.tokens.put(ref, tokens)
        try:
            out = self.accounts.save_connected(account_id, pending.label, email, tz, tokens.scopes, ref)
        except Exception:
            if is_new:
                self.tokens.delete(ref)
            raise
        logger.info("Connected Google %s account %s.", pending.label, out.id)
        return out

    # ------------------------------------------------------------------ tokens

    def _lock(self, account_id: str) -> asyncio.Lock:
        return self._locks.setdefault(account_id, asyncio.Lock())

    async def access_token(self, account: AccountOut, force_refresh: bool = False) -> str:
        if account.status == AccountStatus.DISCONNECTED or not account.has_credentials:
            raise AccountUnavailable(_reconnect(account, "isn't connected"), account.status)
        if account.status == AccountStatus.REVOKED:
            raise AccountUnavailable(_reconnect(account, "needs reconnecting: Google revoked ALIS's access"), account.status)
        async with self._lock(account.id):
            ref = self.accounts.credential_ref(account.id)
            if not ref:
                raise AccountUnavailable(_reconnect(account, "isn't connected"), AccountStatus.DISCONNECTED)
            try:
                t = await asyncio.to_thread(self.tokens.get, ref)
            except Exception as exc:
                raise CalendarUnavailable(f"Couldn't read the stored credentials ({self.tokens.name}: {type(exc).__name__}).") from None
            if t is None or not t.refresh_token:
                self.accounts.set_status(account.id, AccountStatus.ERROR, "Stored credentials are missing.", clear_credentials=True)
                raise AccountUnavailable(_reconnect(account, "has no stored credentials"), AccountStatus.ERROR)
            if not force_refresh and t.access_token and t.expires_at and t.expires_at - REFRESH_MARGIN > self.clock():
                return t.access_token
            try:
                new = await self._oauth().refresh(t.refresh_token)
            except InvalidGrant as exc:
                await asyncio.to_thread(self.tokens.delete, ref)
                self.accounts.set_status(account.id, AccountStatus.REVOKED, str(exc), clear_credentials=True)
                logger.warning("Google %s account %s: refresh token rejected; marked revoked.", account.label, account.id)
                raise AccountUnavailable(_reconnect(account, "needs reconnecting: Google revoked or expired ALIS's access"), AccountStatus.REVOKED) from None
            except OAuthFlowError as exc:
                self.accounts.set_status(account.id, AccountStatus.EXPIRED, str(exc))
                raise CalendarUnavailable(f"Couldn't refresh access to your {account.label} account: {exc}", exc.code) from None
            await asyncio.to_thread(self.tokens.put, ref, new)
            if account.status != AccountStatus.CONNECTED:
                self.accounts.set_status(account.id, AccountStatus.CONNECTED)
            return new.access_token

    async def call(self, account: AccountOut, fn):
        """Run `fn(access_token)` for this account; on a 401, refresh once and retry once."""
        token = await self.access_token(account)
        try:
            return await fn(token)
        except AuthExpired:
            token = await self.access_token(account, force_refresh=True)
            try:
                return await fn(token)
            except AuthExpired:
                self.accounts.set_status(account.id, AccountStatus.EXPIRED, "Google rejected a freshly refreshed token.")
                raise CalendarUnavailable("Google rejected ALIS's access token; try reconnecting the account.", "unauthorized") from None

    # ------------------------------------------------------------------ disconnect

    async def disconnect(self, selector: str) -> tuple[AccountOut, bool]:
        acc = self.accounts.get(selector)
        async with self._lock(acc.id):
            revoked = False
            ref = self.accounts.credential_ref(acc.id)
            if ref:
                t: GoogleTokens | None = await asyncio.to_thread(self.tokens.get, ref)
                if t is not None:
                    try:
                        revoked = await self._oauth().revoke(t.refresh_token or t.access_token or "")
                    except GoogleNotConfigured:
                        revoked = False
                await asyncio.to_thread(self.tokens.delete, ref)
            out = self.accounts.set_status(acc.id, AccountStatus.DISCONNECTED, None, clear_credentials=True)
        logger.info("Disconnected Google %s account %s (revoked at Google: %s).", acc.label, acc.id, revoked)
        return out, revoked


def _zone_or_none(tz) -> str | None:
    try:
        ZoneInfo(str(tz))
        return str(tz)
    except (ZoneInfoNotFoundError, ValueError):
        return None


def _reconnect(account: AccountOut, what: str) -> str:
    return f"Your {account.label} Google account {what}. Reconnect it: /api/accounts/google/connect?label={account.label}"
