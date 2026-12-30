"""Connected external accounts (Google today). Stores identity and status only, never secrets.

Selection is always explicit: by internal id or by label ("work"/"personal"). Nothing assumes
the first or only account is the work account.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.clock import Clock
from app.db.models import DEFAULT_OWNER, AccountLabel, AccountProvider, AccountStatus, ExternalAccount
from app.db.session import Database
from app.integrations.google.oauth import permissions_of
from app.services.errors import ConflictError, InvalidOperationError, NotFoundError

_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}$")
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class AccountOut(BaseModel):
    """Safe to return from the API: no tokens and no credential details beyond whether they exist."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    provider: str
    label: str
    email: str | None
    status: str
    timezone: str | None
    scopes: list[str]
    permissions: dict[str, bool]  # {"calendar": bool, "gmail": bool}: granted AND enabled in ALIS
    has_credentials: bool
    last_error: str | None
    created_at: datetime
    last_connected_at: datetime | None
    updated_at: datetime

    @classmethod
    def of(cls, a: ExternalAccount) -> AccountOut:
        cols = {c.key: getattr(a, c.key) for c in a.__table__.columns}
        return cls.model_validate({**cols, "has_credentials": bool(a.credential_ref), "permissions": permissions_of(a.scopes)})


class AccountService:
    def __init__(self, db: Database, clock: Clock, owner_id: str = DEFAULT_OWNER) -> None:
        self.db, self.clock, self.owner = db, clock, owner_id

    def _q(self):
        return select(ExternalAccount).where(ExternalAccount.owner_id == self.owner)

    def _find(self, s: Session, selector: str, provider: str = AccountProvider.GOOGLE) -> ExternalAccount:
        sel = (selector or "").strip().lower()
        if sel in {x.value for x in AccountLabel}:
            acc = s.scalars(self._q().where(ExternalAccount.provider == provider, ExternalAccount.label == sel)).first()
        elif _UUID.match(sel):
            acc = s.scalars(self._q().where(ExternalAccount.id == sel)).first()
        else:
            raise InvalidOperationError("Select an account by its id or its label (work or personal).")
        if acc is None:
            raise NotFoundError(f"No {selector} account is connected.")
        return acc

    def list(self, provider: str | None = None) -> list[AccountOut]:
        with self.db.session() as s:
            q = self._q()
            if provider:
                q = q.where(ExternalAccount.provider == provider)
            return [AccountOut.of(a) for a in s.scalars(q.order_by(ExternalAccount.created_at, ExternalAccount.id))]

    def get(self, selector: str) -> AccountOut:
        with self.db.session() as s:
            return AccountOut.of(self._find(s, selector))

    def credential_ref(self, account_id: str) -> str | None:
        with self.db.session() as s:
            return self._find(s, account_id).credential_ref

    def prepare(self, label: str, email: str) -> tuple[str, bool]:
        """Id to store credentials under for (label, email): (account_id, is_new). Checks conflicts."""
        if label not in {x.value for x in AccountLabel}:
            raise InvalidOperationError(f"Unknown account label {label!r}.")
        if not _EMAIL.match(email or ""):
            raise InvalidOperationError("Google didn't return a valid account email address.")
        email = email.lower()
        with self.db.session() as s:
            same_label = s.scalars(self._q().where(ExternalAccount.provider == AccountProvider.GOOGLE, ExternalAccount.label == label)).first()
            same_email = s.scalars(self._q().where(ExternalAccount.provider == AccountProvider.GOOGLE, ExternalAccount.email == email)).first()
            if same_email is not None and same_email.label != label and same_email.status != AccountStatus.DISCONNECTED:
                raise ConflictError(f"{email} is already connected as your {same_email.label} account.")
            if same_label is not None:
                if same_label.email and same_label.email != email and same_label.status != AccountStatus.DISCONNECTED:
                    raise ConflictError(
                        f"Your {label} account is already {same_label.email}. Disconnect it before connecting {email}."
                    )
                return same_label.id, False
            return str(uuid.uuid4()), True

    def save_connected(self, account_id: str, label: str, email: str, timezone: str | None, scopes: list[str], credential_ref: str) -> AccountOut:
        now = self.clock()
        with self.db.session() as s:
            acc = s.get(ExternalAccount, account_id)
            if acc is None:
                acc = ExternalAccount(id=account_id, owner_id=self.owner, provider=AccountProvider.GOOGLE, label=label, created_at=now)
                s.add(acc)
            acc.email, acc.timezone, acc.scopes, acc.credential_ref = email.lower(), timezone, list(scopes), credential_ref
            acc.status, acc.last_error, acc.last_connected_at, acc.updated_at = AccountStatus.CONNECTED, None, now, now
            s.flush()
            return AccountOut.of(acc)

    def set_status(self, account_id: str, status: AccountStatus, error: str | None = None, clear_credentials: bool = False) -> AccountOut:
        with self.db.session() as s:
            acc = self._find(s, account_id)
            acc.status, acc.last_error, acc.updated_at = status, (error or None) and error[:500], self.clock()
            if clear_credentials:
                acc.credential_ref = None
            s.flush()
            return AccountOut.of(acc)

    def set_timezone(self, account_id: str, timezone: str) -> None:
        with self.db.session() as s:
            acc = self._find(s, account_id)
            if acc.timezone != timezone:
                acc.timezone, acc.updated_at = timezone, self.clock()

    def set_scopes(self, account_id: str, scopes: list[str]) -> AccountOut:
        """Record which read-only permissions are usable for this account."""
        with self.db.session() as s:
            acc = self._find(s, account_id)
            if sorted(acc.scopes or []) != sorted(scopes):
                acc.scopes, acc.updated_at = list(scopes), self.clock()
            s.flush()
            return AccountOut.of(acc)
