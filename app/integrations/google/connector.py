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
from app.integrations.google.gmail_api import GmailAPI
from app.integrations.google.errors import (
    AccountUnavailable,
    CalendarUnavailable,
    GoogleNotConfigured,
    InvalidGrant,
    OAuthFlowError,
)
from app.integrations.google.oauth import (
    OAUTH_ERRORS,
    PERMISSIONS,
    SCOPE_CALENDAR_READONLY,
    SCOPE_GMAIL_READONLY,
    GoogleOAuth,
    OAuthStateStore,
    load_client_config,
)
from app.integrations.google.tokens import GoogleTokens, TokenStore
from app.services.accounts import AccountOut, AccountService
from app.services.errors import ConflictError, InvalidOperationError, NotFoundError

logger = logging.getLogger(__name__)
REFRESH_MARGIN = timedelta(seconds=60)


def credential_ref(account_id: str) -> str:
    return f"google/{account_id}"


class GoogleConnector:
    def __init__(self, settings, accounts: AccountService, tokens: TokenStore, http: httpx.AsyncClient,
                 clock=lambda: datetime.now(UTC), api: GoogleCalendarAPI | None = None) -> None:  # fmt: skip
        self.settings, self.accounts, self.tokens, self.http, self.clock = settings, accounts, tokens, http, clock
        self.api = api or GoogleCalendarAPI(http)
        self.gmail = GmailAPI(http)  # read-only; used only via GmailService (and the identity check)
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

    def start(self, label: str, login_hint: str | None = None, permissions=("calendar",)) -> tuple[str, datetime]:
        """Start connecting `label`, or add permissions to it (incremental authorisation).

        If the account is already connected, only the newly requested permission is asked for, with
        include_granted_scopes=true, so Google returns one token covering the old and new scopes and
        the user doesn't reconnect Calendar.
        """
        label = (label or "").strip().lower()
        if label not in self.settings.google_allowed_labels:
            if label == "personal":
                raise InvalidOperationError("Connecting a personal Google account isn't enabled yet; only 'work' is.")
            raise InvalidOperationError(f"Label must be one of: {', '.join(self.settings.google_allowed_labels)}.")
        perms = list(dict.fromkeys(p.strip().lower() for p in (permissions or ["calendar"]) if p and p.strip()))
        unknown = [p for p in perms if p not in PERMISSIONS]
        if unknown or not perms:
            raise InvalidOperationError(f"Permissions must be from: {', '.join(PERMISSIONS)}.")
        oauth = self._oauth()  # raises GoogleNotConfigured before any state is created
        existing = None
        try:
            existing = self.accounts.get(label)
        except NotFoundError:
            pass
        incremental = bool(existing and existing.status not in (AccountStatus.DISCONNECTED, AccountStatus.REVOKED) and existing.has_credentials)
        if "gmail_write" in perms:
            # Drafts/sending are added to a connected account that already reads Gmail: ALIS needs
            # read access to show drafts and to check the Sent folder after an uncertain send.
            has_read = "gmail" in perms or bool(incremental and existing and existing.permissions.get("gmail"))
            if not has_read or not incremental:
                raise InvalidOperationError(
                    "Connect the account with read-only Gmail first; drafts and sending are added to it afterwards."
                )
        if incremental:
            login_hint = login_hint or existing.email  # the same Google account
        scopes = tuple(PERMISSIONS[p] for p in perms)
        pending, challenge = self.states.create(label, scopes, incremental)
        url = oauth.authorization_url(pending.state, challenge, login_hint, scopes, incremental)
        return url, pending.created_at + self.states.ttl

    async def complete(self, state: str | None, code: str | None, error: str | None) -> AccountOut:
        pending = self.states.consume(state)  # CSRF check first, also for error responses
        if error:
            code_ = error[:64]
            raise OAuthFlowError(code_, OAUTH_ERRORS.get(code_, f"Google returned an error ({code_}). Nothing was connected."))
        oauth = self._oauth()
        # If a requested permission is missing, nothing is stored: an existing connection keeps working.
        tokens = await oauth.exchange_code(code or "", pending.code_verifier, required=pending.scopes)

        async def give_up():
            # Revoking a token revokes the user's whole grant to ALIS, so never do it while adding a
            # permission to a working connection: that would also cut off Calendar.
            if not pending.incremental:
                await oauth.revoke(tokens.refresh_token or tokens.access_token)

        try:
            email, tz = await self._identity(tokens)
        except (CalendarUnavailable, AuthExpired) as exc:
            await give_up()
            raise OAuthFlowError("identity_unavailable", f"Signed in, but couldn't confirm which account this is: {exc}") from None
        try:
            account_id, is_new = self.accounts.prepare(pending.label, email)
        except (ConflictError, InvalidOperationError):
            await oauth.revoke(tokens.refresh_token or tokens.access_token)  # a different Google user's grant
            raise
        if tz is None and not is_new:
            tz = self.accounts.get(account_id).timezone
        ref = credential_ref(account_id)
        self.tokens.put(ref, tokens)
        try:
            out = self.accounts.save_connected(account_id, pending.label, email, tz, tokens.scopes, ref)
        except Exception:
            if is_new:
                self.tokens.delete(ref)
            raise
        logger.info("Connected Google %s account %s (permissions: %s).", pending.label, out.id,
                    ", ".join(k for k, v in out.permissions.items() if v))  # fmt: skip
        return out

    async def _identity(self, tokens: GoogleTokens) -> tuple[str, str | None]:
        """The account's email (and calendar timezone), using whichever read-only scope was granted."""
        if SCOPE_GMAIL_READONLY in tokens.scopes:
            profile = await self.gmail.profile(tokens.access_token)
            email = str(profile.get("emailAddress") or "")
            tz = None
            if SCOPE_CALENDAR_READONLY in tokens.scopes:
                tz = _zone_or_none((await self.api.get_calendar(tokens.access_token, "primary")).get("timeZone"))
            return email, tz
        cal = await self.api.get_calendar(tokens.access_token, "primary")
        return str(cal.get("id") or ""), _zone_or_none(cal.get("timeZone"))

    def disable_permission(self, selector: str, permission: str) -> AccountOut:
        """Stop ALIS using one permission (e.g. Gmail) without touching the others.

        Google can only revoke a whole grant, so the scope stays on Google's token until the account
        is fully disconnected or access is removed at myaccount.google.com/permissions; ALIS itself
        refuses to use a disabled permission from now on.
        """
        if permission not in PERMISSIONS:
            raise InvalidOperationError(f"Unknown permission {permission!r}.")
        acc = self.accounts.get(selector)
        drop = {PERMISSIONS[permission]}
        if permission == "gmail":
            drop.add(PERMISSIONS["gmail_write"])  # drafts/sending depend on reading Gmail
        return self.accounts.set_scopes(acc.id, [s for s in acc.scopes if s not in drop])

    def require(self, account: AccountOut, permission: str) -> None:
        if not account.permissions.get(permission):
            what = {"calendar": "read-only Calendar", "gmail": "read-only Gmail",
                    "gmail_write": "Gmail drafts and approved sending"}[permission]  # fmt: skip
            raise AccountUnavailable(
                f"{what} access isn't connected for your {account.label} account. Allow it: "
                f"/api/accounts/google/connect?label={account.label}&permissions={permission}",
                status="permission_missing",
            )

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
            # Keep permissions in step with what Google still grants (never re-enable a disabled one).
            current = self.accounts.get(account.id).scopes
            still = [s for s in current if s in new.scopes]
            if new.scopes and still != current:  # a refresh without a scope list changes nothing
                self.accounts.set_scopes(account.id, still)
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
