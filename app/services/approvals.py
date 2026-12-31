"""The approval and permission controller: the one place that authorises ALIS actions.

Lifecycle of an action whose policy is CONFIRM:

    propose ─► pending ─► approve(id, payload_hash) ─► approved ─► execute(id) ─► executed
                  │                                     │              ├──► failed           (confirmed: nothing happened)
                  ├─► reject / cancel / expire           │              └──► outcome_unknown  (external: may have happened)
                  │                                     └─► cancel / expire
    outcome_unknown ─► resolve(happened | did_not_happen) by the user, or reconcile() by the executor

- `propose` validates the payload (app.security.payloads), fills in what ALIS knows (sender, the
  record being deleted and its dependants) and stores the request signed with the approval key.
- `approve` needs the exact `payload_hash` the user reviewed. Every state change re-verifies the
  record's signature (all fields) and binding first, then is one conditional, re-signed UPDATE.
- Local deletions run in ONE transaction: claim, snapshot check, delete, undo record, final
  status and audit commit or roll back together, so a crash can't leave them inconsistent.
- External actions (simulated in this version) record `executing` before the executor runs. A
  definite failure (`ExecutionFailed`) is `failed`. Anything else, or a crash before the outcome
  is recorded, is `outcome_unknown`: never retried automatically, shown as "may have happened",
  and an identical request can't be prepared again until it's resolved. Each request has an
  idempotency key for executors, which can also `reconcile` an unknown outcome.
- Automatic local actions are audited inside the same transaction as the change (see
  history.AUTO_AUDIT). Every audit event is append-only and holds no bodies or tokens.
- A periodic `sweep` expires overdue requests and redacts final payloads even if nobody reads them.
"""

from __future__ import annotations

import hmac
import inspect
import logging
import re
import secrets
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import Token
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app.core.clock import Clock
from app.db.models import (
    DEFAULT_OWNER,
    TERMINAL_APPROVAL_STATUSES,
    ApprovalRequest,
    ApprovalStatus,
    AuditEvent,
    Conversation,
    Reminder,
    Task,
)
from app.db.session import Database
from app.integrations.google.gmail_mime import message_id_for
from app.security import payloads as P
from app.security.keys import ApprovalKeyError, KeyProvider
from app.security.policy import ActionSpec, ActionType, Decision, Policy, PolicyEngine
from app.services import history
from app.services.errors import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
    PermissionDenied,
)

logger = logging.getLogger(__name__)

S = ApprovalStatus
OPEN = (S.PENDING, S.APPROVED, S.EXECUTING, S.OUTCOME_UNKNOWN)
LOCAL_ACTIONS = {ActionType.TASK_DELETE, ActionType.REMINDER_DELETE}
_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
SIMULATED_NOTE = "Simulated: nothing was sent or changed in Google. External write actions are disabled in this version."
UNKNOWN_NOTE = ("The action was started but ALIS can't tell whether it took effect. It may have happened. "
                "ALIS won't retry it: check (e.g. your Sent folder or calendar), then resolve this request.")  # fmt: skip


class ApprovalOut(BaseModel):
    id: str
    action_type: str
    action_description: str
    conversation_id: str | None
    account_id: str | None
    account_email: str | None = None
    summary: str
    payload: dict[str, Any]
    payload_hash: str
    status: str
    reversible: bool
    external: bool
    simulated: bool
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None
    approved_at: datetime | None
    executed_at: datetime | None
    result: dict[str, Any] | None
    failure_reason: str | None
    review_url: str
    # "ok"; "invalid": altered outside ALIS; "other_key": signed by a key that was reset;
    # "unverifiable": the approval key is unavailable right now.
    integrity: str = "ok"
    may_have_happened: bool = False  # outcome_unknown: don't assume it failed


class AuditOut(BaseModel):
    id: int
    event: str
    action_type: str
    approval_id: str | None
    account_id: str | None
    conversation_id: str | None
    policy: str | None
    details: dict[str, Any]
    created_at: datetime


@dataclass
class AutoRecord:
    """Filled in by the caller of `ApprovalController.auto` after the service call."""

    operation_id: int | None = None
    details: dict[str, Any] = field(default_factory=dict)


class ExecutionFailed(Exception):
    """Raised by an executor only when it KNOWS the action did not take effect (e.g. the service
    rejected the request before doing anything). Any other exception means "outcome unknown".

    The message is recorded only when `public=True`: the executor wrote it itself and it contains
    no payload content (ALIS's Gmail executor names fields, never their values)."""

    def __init__(self, message: str = "", *, public: bool = False) -> None:
        super().__init__(message)
        self.public = public


Reconciled = Literal["happened", "not_happened", "unknown"]


class ExternalExecutor(Protocol):
    """Contract for (future) Gmail/Calendar executors.

    `idempotency_key` is stable per approval request. Executors must make a repeat with the same key
    harmless (Calendar: a client-chosen event id; Gmail: a deterministic Message-ID header that
    `reconcile` can look up in the Sent folder) and must raise ExecutionFailed only for definite failures.
    """

    def execute(self, row: ApprovalRequest, idempotency_key: str) -> dict[str, Any]: ...

    def reconcile(self, row: ApprovalRequest, idempotency_key: str) -> Reconciled: ...


class SimulatedExecutor:
    """The only external executor in this version: no network call is made."""

    def execute(self, row: ApprovalRequest, idempotency_key: str) -> dict[str, Any]:
        return {"simulated": True, "external_call_made": False, "idempotency_key": idempotency_key, "message": SIMULATED_NOTE}

    def reconcile(self, row: ApprovalRequest, idempotency_key: str) -> Reconciled:
        return "unknown"  # it keeps no record of its own; the user resolves


class _Keep(Exception):
    """Raised inside a transaction whose changes (a status change, an audit event) must be kept:
    the transaction commits, then `error` is raised to the caller."""

    def __init__(self, error: Exception) -> None:
        self.error = error


class _Stale(Exception):
    """A local deletion found the record gone or changed since review: nothing was deleted."""


def _strip(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k != "updated_at"}


def _digest(data: Any) -> str:
    return P.body_digest(P.canonical(data).decode())


def _draft_fingerprint(account_id: str | None, draft_id: str) -> str:
    """Shared by every draft-based action (send, reply, reply-all, forward). The key keeps the
    Phase 9.1 form, so requests made before Phase 9.2 still collide with new ones."""
    return _digest({"action": ActionType.EMAIL_SEND.value, "account_id": account_id, "draft_id": draft_id})


class ApprovalController:
    def __init__(
        self, db: Database, clock: Clock, tasks, reminders, accounts, key_dir: Path,
        ttl: timedelta = timedelta(minutes=15), engine: PolicyEngine | None = None, owner_id: str = DEFAULT_OWNER,
        executors: dict[ActionType, Any] | None = None,
    ) -> None:  # fmt: skip
        self.db, self.clock, self.tasks, self.reminders, self.accounts = db, clock, tasks, reminders, accounts
        self.ttl, self.owner = ttl, owner_id
        self.engine = engine or PolicyEngine()
        self.keys = KeyProvider(Path(key_dir), self._signed_ids, self._known_ids)
        sim = SimulatedExecutor()
        self._executors: dict[ActionType, Any] = {a: sim for a in P.PAYLOADS if a not in LOCAL_ACTIONS}
        for a, fn in (executors or {}).items():
            if a in LOCAL_ACTIONS or a not in P.PAYLOADS:
                raise ValueError("Only simulated external executors can be replaced.")
            self._executors[a] = fn

    # ------------------------------------------------------------------ helpers

    def _now(self) -> datetime:
        return self.clock().astimezone(UTC)

    def _tx(self, fn):
        with self.db.session() as s:
            try:
                return fn(s)
            except _Keep as k:
                err = k.error
        raise err

    def evaluate(self, action: str | ActionType) -> Decision:
        return self.engine.evaluate(action)

    @staticmethod
    def _spec(d: Decision) -> ActionSpec:
        """The registered spec of an allowed decision (an allowed decision without one is refused)."""
        if d.spec is None:
            raise PermissionDenied("No policy is defined for this action.")
        return d.spec

    def _signed_ids(self, open_only: bool) -> dict[str | None, int]:
        with self.db.session() as s:
            q = select(ApprovalRequest.key_id, func.count()).where(ApprovalRequest.owner_id == self.owner)
            if open_only:
                q = q.where(ApprovalRequest.status.in_(OPEN))
            return {k: n for k, n in s.execute(q.group_by(ApprovalRequest.key_id))}

    def _known_ids(self) -> set[str]:
        with self.db.session() as s:
            ids: set[str] = {k for k in s.scalars(select(ApprovalRequest.key_id).where(
                ApprovalRequest.owner_id == self.owner, ApprovalRequest.key_id.is_not(None)).distinct()) if k}  # fmt: skip
            for d in s.scalars(select(AuditEvent.details).where(AuditEvent.owner_id == self.owner,
                                                                AuditEvent.event == "approval_key_reset")):  # fmt: skip
                if isinstance(d, dict) and d.get("key_id"):
                    ids.add(d["key_id"])
        return ids

    def _key(self) -> tuple[P.Signer, str]:
        return self.keys.get()  # ApprovalKeyError: approvals are disabled (fail closed)

    def _audit(self, s, event: str, action: str, *, approval_id: str | None = None, account_id: str | None = None,
               conversation_id: str | None = None, policy: str | None = None, **details: Any) -> None:  # fmt: skip
        s.add(AuditEvent(owner_id=self.owner, event=event, action_type=str(action)[:64], approval_id=approval_id,
                         account_id=account_id, conversation_id=conversation_id, policy=policy,
                         details={k: v for k, v in details.items() if v is not None}, created_at=self._now()))  # fmt: skip

    def audit(self, event: str, action: str, **kw: Any) -> None:
        with self.db.session() as s:
            self._audit(s, event, action, **kw)

    def _audit_best_effort(self, event: str, action: str, **kw: Any) -> None:
        """For events about something that did NOT change data: never masks the original outcome."""
        try:
            self.audit(event, action, **kw)
        except Exception as exc:  # noqa: BLE001 - logged by class only
            logger.warning("Could not record audit event %s (%s)", event, type(exc).__name__)

    def _binding_hash(self, row: ApprovalRequest) -> str:
        return P.payload_hash(row.id, row.action_type, row.account_id, row.payload, row.nonce)

    # Every stored column except the signature itself is covered (including key_id).
    @staticmethod
    def _state(row: ApprovalRequest, **changes: Any) -> dict[str, Any]:
        state = {c.key: getattr(row, c.key) for c in ApprovalRequest.__table__.columns if c.key != "signature"}
        state.update(changes)
        return state

    def _state_ok(self, row: ApprovalRequest) -> bool:
        signer, kid = self._key()
        if row.key_id != kid:
            return False
        try:
            return signer.verify_state(row.signature, self._state(row))
        except ValueError:
            return False

    def _intact(self, row: ApprovalRequest) -> bool:
        """The record is exactly as ALIS last wrote it, and its payload is the one that was bound."""
        if not self._state_ok(row):
            return False
        if row.status in (S.PENDING, S.APPROVED, S.EXECUTING, S.OUTCOME_UNKNOWN):  # final states are redacted
            return hmac.compare_digest(self._binding_hash(row), row.payload_hash)
        return True

    def _integrity(self, row: ApprovalRequest) -> str:
        try:
            if self._intact(row):
                return "ok"
            if row.key_id is None:
                return "legacy"  # signed before 0005 in an older format: unusable, but not evidence of tampering
            _, kid = self._key()
            return "other_key" if row.key_id != kid else "invalid"
        except ApprovalKeyError:
            return "unverifiable"

    def _load(self, s, approval_id: str) -> ApprovalRequest:
        if not isinstance(approval_id, str) or not _ID.match(approval_id):
            raise NotFoundError("No such approval request.")
        row = s.get(ApprovalRequest, approval_id)
        if row is None or row.owner_id != self.owner:
            raise NotFoundError("No such approval request.")
        return row

    def _update(self, s, row: ApprovalRequest, frm: set[str] | None, values: dict[str, Any], allow_tampered: bool) -> bool:
        """One conditional, re-signed UPDATE. Never re-signs a record that fails its check, except to
        close it (which can only make it unusable)."""
        if not allow_tampered and not self._state_ok(row):
            raise PermissionDenied("This approval request was altered outside ALIS; it can't be used.")
        signer, kid = self._key()
        values = {**values, "version": row.version + 1, "key_id": kid}
        values["signature"] = signer.sign_state(self._state(row, **values))
        conds = [ApprovalRequest.id == row.id, ApprovalRequest.version == row.version, ApprovalRequest.signature == row.signature]
        if frm is not None:
            conds.append(ApprovalRequest.status.in_(frm))
        res = s.execute(update(ApprovalRequest).where(*conds).values(**values))
        if res.rowcount != 1:
            return False
        s.refresh(row)
        return True

    def _transition(self, s, row: ApprovalRequest, frm: set[str], to: ApprovalStatus, *, allow_tampered: bool = False,
                    **values: Any) -> bool:  # fmt: skip
        return self._update(s, row, frm, {**values, "status": to}, allow_tampered)

    @staticmethod
    def _redact(payload: dict[str, Any]) -> dict[str, Any] | None:
        """Final requests keep only hashes of message bodies and event descriptions."""
        out, changed = dict(payload), False
        msg = out.get("message")
        if isinstance(msg, dict) and msg.get("body") is not None:
            out["message"] = {**msg, "body": None, "body_sha256": P.body_digest(msg["body"]), "body_redacted": True}
            changed = True
        cal = out.get("calendar")
        if isinstance(cal, dict):
            cal = dict(cal)
            for part in ("event", "changes"):
                ev = cal.get(part)
                if isinstance(ev, dict) and ev.get("description") is not None:
                    cal[part] = {**ev, "description": None, "description_sha256": P.body_digest(ev["description"]),
                                 "description_redacted": True}  # fmt: skip
                    changed = True
            out["calendar"] = cal
        return out if changed else None

    def _finish(self, s, row: ApprovalRequest, frm: set[str], to: ApprovalStatus, *, allow_tampered: bool = False,
                **values: Any) -> bool:  # fmt: skip
        redacted = self._redact(row.payload) if to in TERMINAL_APPROVAL_STATUSES else None
        # payload_hash stays as recorded (it proves what was approved); the payload loses content.
        return self._transition(s, row, frm, to, allow_tampered=allow_tampered,
                                **({"payload": redacted} if redacted else {}), **values)  # fmt: skip

    def _expire_if_due(self, s, row: ApprovalRequest) -> bool:
        try:
            if not self._state_ok(row):
                return False  # left for the integrity check to fail it; never re-signed as "expired"
        except ApprovalKeyError:
            return False  # reads still work without the key; nothing is written
        if row.status in (S.PENDING, S.APPROVED) and self._now() >= row.expires_at:
            if self._finish(s, row, {S.PENDING, S.APPROVED}, S.EXPIRED, decided_at=self._now()):
                self._audit(s, "approval_expired", row.action_type, approval_id=row.id, account_id=row.account_id,
                            conversation_id=row.conversation_id)  # fmt: skip
            return True
        return False

    def out(self, row: ApprovalRequest, account_email: str | None = None) -> ApprovalOut:
        spec = self.evaluate(row.action_type).spec
        return ApprovalOut(
            id=row.id, action_type=row.action_type, action_description=spec.description if spec else row.action_type,
            conversation_id=row.conversation_id, account_id=row.account_id,
            account_email=account_email or (row.payload.get("account") or {}).get("email"),
            summary=row.summary, payload=row.payload, payload_hash=row.payload_hash, status=row.status,
            reversible=row.reversible, external=row.external, simulated=self._simulated(row), created_at=row.created_at,
            expires_at=row.expires_at, decided_at=row.decided_at, approved_at=row.approved_at,
            executed_at=row.executed_at, result=row.result, failure_reason=row.failure_reason,
            review_url=f"/approvals/{row.id}", integrity=self._integrity(row),
            may_have_happened=row.status == S.OUTCOME_UNKNOWN,
        )  # fmt: skip

    # ------------------------------------------------------------------ automatic local actions

    @contextmanager
    def auto(self, action: ActionType, conversation_id: str | None = None) -> Iterator[AutoRecord]:
        """Gate for AUTO and READ_ONLY actions. Anything else is refused before it runs.

        For AUTO actions the "auto_executed" audit event is written by history.record/undo inside
        the change's own transaction. A failed or refused change gets a separate, best-effort
        "auto_failed" event (nothing changed, so a failure to write it never alters the outcome).
        """
        d = self.evaluate(action)
        if d.spec is not None and d.spec.external and d.policy == Policy.AUTO:
            raise ValueError("External AUTO actions use external_auto().")
        if not d.allowed or d.policy not in (Policy.AUTO, Policy.READ_ONLY):
            self._audit_best_effort("policy_denied", d.action, conversation_id=conversation_id, policy=d.policy, reason=d.reason)
            raise PermissionDenied(d.reason if not d.allowed else f"{self._spec(d).description} needs an approval first.")
        rec = AutoRecord()
        if d.policy == Policy.READ_ONLY:
            yield rec
            return
        info: dict[str, Any] = {"action": d.action, "conversation_id": conversation_id}
        token: Token[dict[str, Any] | None] | None = history.AUTO_AUDIT.set(info)
        ok = False
        try:
            yield rec
            ok = True
        except Exception as exc:
            if token is not None:
                history.AUTO_AUDIT.reset(token)
            token = None
            self._audit_best_effort("auto_failed", d.action, conversation_id=conversation_id, policy=d.policy,
                                    error=type(exc).__name__)  # fmt: skip
            raise
        finally:
            if token is not None:
                history.AUTO_AUDIT.reset(token)
        if ok and not info.get("audited") and rec.details.get("outcome") == "failed":
            self._audit_best_effort("auto_failed", d.action, conversation_id=conversation_id, policy=d.policy,
                                    error=rec.details.get("error") or "refused")  # fmt: skip

    # ------------------------------------------------------------------ proposal

    def _account(self, selector: str | None, external: bool):
        if not external:
            if selector:
                raise InvalidOperationError("Local actions don't take an account.")
            return None
        if not selector:
            raise InvalidOperationError("An account is required for this action (work or personal).")
        acc = self.accounts.get(selector)
        if acc.status != "connected":
            raise ConflictError(f"The {acc.label} account isn't connected.")
        return acc

    def _task_digest(self, s, task: Task) -> tuple[str, int]:
        linked = list(s.scalars(select(Reminder).where(Reminder.task_id == task.id).order_by(Reminder.id)))
        data = {"task": _strip(history.snapshot(task)), "reminders": [_strip(history.snapshot(r)) for r in linked]}
        return _digest(data), len(linked)

    @staticmethod
    def _reminder_digest(rem: Reminder) -> str:
        return _digest({"reminder": _strip(history.snapshot(rem))})

    def _enrich(self, action: ActionType, payload: dict, acc) -> tuple[dict, str]:
        """Add the facts ALIS knows to the canonical payload; return it with a body-free summary."""
        if action == ActionType.TASK_DELETE:
            with self.db.session() as s:
                t = s.get(Task, payload["task_id"])
                if t is None or t.owner_id != self.owner:
                    raise NotFoundError(f"No task with id {payload['task_id']}.")
                sha, n = self._task_digest(s, t)
                rec = {"title": t.title, "status": t.status, "due_date": t.due_date.isoformat() if t.due_date else None,
                       "linked_reminders": n, "sha256": sha}  # fmt: skip
                return {**payload, "record": rec}, f"Delete the task “{t.title}”"
        if action == ActionType.REMINDER_DELETE:
            with self.db.session() as s:
                r = s.get(Reminder, payload["reminder_id"])
                if r is None or r.owner_id != self.owner:
                    raise NotFoundError(f"No reminder with id {payload['reminder_id']}.")
                rec = {"title": r.title, "status": r.status, "scheduled_at": r.scheduled_at.isoformat(),
                       "sha256": self._reminder_digest(r)}  # fmt: skip
                return {**payload, "record": rec}, f"Delete the reminder “{r.title}”"
        account = {"id": acc.id, "label": acc.label, "email": acc.email}
        if action in P.DRAFT_ACTIONS:
            if not acc.email:
                raise ConflictError("The account's address is unknown; reconnect it first.")
            msg = {**payload, "from": acc.email.lower()}
            n = len(msg["to"]) + len(msg["cc"]) + len(msg["bcc"])
            verb = {ActionType.EMAIL_SEND: "Send", ActionType.EMAIL_REPLY: "Reply",
                    ActionType.EMAIL_REPLY_ALL: "Reply to all", ActionType.EMAIL_FORWARD: "Forward"}[action]  # fmt: skip
            subj = msg.get("subject") or "(no subject)"
            return {"account": account, "message": msg}, f"{verb} “{subj[:120]}” from {acc.email} to {n} recipient(s)"
        title = payload.get("event", {}).get("title") or payload.get("event_title") or payload.get("description") or ""
        what = {ActionType.CALENDAR_CREATE: "Create the event", ActionType.CALENDAR_MODIFY: "Change the event",
                ActionType.CALENDAR_CANCEL: "Cancel the event", ActionType.EXTERNAL_DELETE: "Delete",
                ActionType.CALENDAR_RESPOND: f"Reply “{payload.get('response')}” to"}[action]  # fmt: skip
        return {"account": account, "calendar" if action != ActionType.EXTERNAL_DELETE else "target": payload}, \
            f"{what} “{title[:120]}” in the {acc.label} account"

    def propose(self, action: str, payload: dict[str, Any], account: str | None = None,
                conversation_id: str | None = None, facts: dict[str, Any] | None = None) -> ApprovalOut:  # fmt: skip
        """`facts` are values ALIS itself read from Google (never from a caller or the model), e.g.
        the Gmail message id behind a draft. They are bound into the payload like everything else."""
        d = self.evaluate(action)
        if not d.allowed:
            self._audit_best_effort("policy_denied", d.action, conversation_id=conversation_id, policy=d.policy, reason=d.reason)
            raise PermissionDenied(d.reason)
        spec = self._spec(d)
        if d.policy != Policy.CONFIRM:
            raise InvalidOperationError(f"“{spec.description}” doesn't need an approval: {d.reason}")
        signer, kid = self._key()
        a = ActionType(d.action)
        try:
            clean = P.validate_payload(a, payload)
        except (ValidationError, ValueError) as exc:
            msgs = exc.errors() if isinstance(exc, ValidationError) else [{"msg": str(exc), "loc": []}]
            raise InvalidOperationError("Invalid payload: " + "; ".join(
                f"{'.'.join(str(x) for x in e.get('loc', []))}: {e.get('msg')}" for e in msgs[:5])) from None  # fmt: skip
        acc = self._account(account, spec.external)
        full, summary = self._enrich(a, clean, acc)
        now = self._now()
        aid, nonce = str(uuid.uuid4()), secrets.token_hex(16)
        acc_id = acc.id if acc else None
        fingerprint = _digest({"action": a.value, "account_id": acc_id, "payload": full})
        if a in P.DRAFT_ACTIONS and full["message"].get("draft_id"):
            # One in-flight send per draft, whatever its content or action (send, reply, reply-all,
            # forward): editing the draft or changing the action can't get a second send past an
            # uncertain first one (Phase 8.3 guard + 0006 unique index).
            fingerprint = _draft_fingerprint(acc_id, full["message"]["draft_id"])
            msg = dict(full["message"])
            # Deterministic per approval, bound and stored before anything is sent; used to find the
            # message in Sent when an outcome is uncertain.
            msg["message_id"] = message_id_for("send", aid, msg["from"])
            msg["draft_message_id"] = str((facts or {}).get("draft_message_id") or "")[:128] or None
            full = {**full, "message": msg}
        digest = P.payload_hash(aid, a.value, acc_id, full, nonce)
        expires = now + self.ttl
        with self.db.session() as s:
            dup = s.scalars(select(ApprovalRequest.id).where(
                ApprovalRequest.owner_id == self.owner, ApprovalRequest.fingerprint == fingerprint,
                ApprovalRequest.status.in_([S.EXECUTING, S.OUTCOME_UNKNOWN]))).first()  # fmt: skip
            if dup:
                raise ConflictError(
                    f"An identical earlier request ({dup}) was started and may already have happened. "
                    "Check, then resolve it (POST /api/approvals/{id}/resolve) before preparing it again."
                )
            conv = conversation_id if conversation_id and s.get(Conversation, conversation_id) else None
            row = ApprovalRequest(
                id=aid, owner_id=self.owner, conversation_id=conv, action_type=a.value, account_id=acc_id,
                payload=full, payload_hash=digest, nonce=nonce, signature="",
                summary=summary[:500], reversible=spec.reversible, external=spec.external, status=S.PENDING,
                version=1, created_at=now, expires_at=expires, decided_at=None, approved_at=None, executed_at=None,
                result=None, failure_reason=None, idempotency_key=f"alis-{aid}", fingerprint=fingerprint, key_id=kid,
            )  # fmt: skip
            row.signature = signer.sign_state(self._state(row))
            s.add(row)
            self._audit(s, "action_proposed", a.value, approval_id=aid, account_id=acc_id, conversation_id=conv,
                        policy=d.policy, reason=d.reason)  # fmt: skip
            self._audit(s, "approval_requested", a.value, approval_id=aid, account_id=acc_id, conversation_id=conv,
                        policy=d.policy, payload_hash=digest[:16], expires_at=expires.isoformat())  # fmt: skip
            s.flush()
            return self.out(row, acc.email if acc else None)

    # ------------------------------------------------------------------ reads

    def get(self, approval_id: str) -> ApprovalOut:
        with self.db.session() as s:
            row = self._load(s, approval_id)
            self._expire_if_due(s, row)
            return self.out(row)

    def pending(self) -> list[ApprovalOut]:
        with self.db.session() as s:
            rows = list(s.scalars(select(ApprovalRequest).where(
                ApprovalRequest.owner_id == self.owner, ApprovalRequest.status.in_([S.PENDING, S.APPROVED, S.OUTCOME_UNKNOWN]))
                .order_by(ApprovalRequest.created_at)))  # fmt: skip
            out = []
            for r in rows:
                if not self._expire_if_due(s, r):
                    out.append(self.out(r))
            return out

    def history(self, limit: int = 50) -> list[ApprovalOut]:
        with self.db.session() as s:
            rows = s.scalars(select(ApprovalRequest).where(ApprovalRequest.owner_id == self.owner)
                             .order_by(ApprovalRequest.created_at.desc()).limit(limit))  # fmt: skip
            out = []
            for r in rows:
                self._expire_if_due(s, r)
                out.append(self.out(r))
            return out

    def record_send_prepared(self, row: ApprovalRequest, **ids: Any) -> None:
        """Durably record, before the single send request, the identifiers Gmail assigned to the
        exact approved draft version (its Message-ID and the draft's Gmail message id). Committed in
        its own transaction; if it can't be written, the caller must not send. Ids only, no content."""
        self.audit("send_prepared", row.action_type, approval_id=row.id, account_id=row.account_id,
                   conversation_id=row.conversation_id, **ids)

    def record_reconcile_evidence(self, row: ApprovalRequest, **evidence: Any) -> None:
        """What a reconciliation looked at and decided: thread and candidate ids, the names of the
        checks each failed, and the decision. Ids and check names only, never content. Best effort:
        the decision itself is recorded by reconcile()."""
        self._audit_best_effort("reconcile_evidence", row.action_type, approval_id=row.id, account_id=row.account_id,
                                conversation_id=row.conversation_id, **evidence)  # fmt: skip

    def send_evidence(self, approval_id: str) -> dict[str, Any] | None:
        """The identifiers recorded by record_send_prepared for this approval, or None (then the send
        request was never made by this version of ALIS: it records them before sending)."""
        with self.db.session() as s:
            ev = s.scalars(select(AuditEvent).where(
                AuditEvent.owner_id == self.owner, AuditEvent.approval_id == approval_id,
                AuditEvent.event == "send_prepared").order_by(AuditEvent.id.desc())).first()  # fmt: skip
            return dict(ev.details) if ev is not None and isinstance(ev.details, dict) else None

    def draft_origin(self, account_id: str, draft_id: str) -> dict[str, Any] | None:
        """What ALIS recorded when it created this Gmail draft (kind, original id and identity hash),
        from the append-only audit log; None if ALIS didn't create it (or the record is missing)."""
        with self.db.session() as s:
            rows = s.scalars(select(AuditEvent).where(
                AuditEvent.owner_id == self.owner, AuditEvent.event == "auto_executed",
                AuditEvent.action_type == ActionType.EMAIL_DRAFT.value, AuditEvent.account_id == account_id,
            ).order_by(AuditEvent.id.desc()).limit(2000))  # fmt: skip
            for r in rows:
                if isinstance(r.details, dict) and r.details.get("draft_id") == draft_id:
                    return dict(r.details)
        return None

    def audit_trail(self, limit: int = 100, approval_id: str | None = None) -> list[AuditOut]:
        with self.db.session() as s:
            q = select(AuditEvent).where(AuditEvent.owner_id == self.owner)
            if approval_id:
                q = q.where(AuditEvent.approval_id == approval_id)
            rows = s.scalars(q.order_by(AuditEvent.id.desc()).limit(limit))
            return [AuditOut.model_validate(r, from_attributes=True) for r in rows]

    # ------------------------------------------------------------------ decisions

    def _check_integrity(self, s, row: ApprovalRequest) -> None:
        if not self._intact(row):
            legacy = row.key_id is None
            reason = ("Signed in an older format (before this version); it can't be verified, so it can't be used."
                      if legacy else "Integrity check failed: the stored action was altered.")  # fmt: skip
            self._finish(s, row, {S.PENDING, S.APPROVED, S.EXECUTING}, S.FAILED, allow_tampered=True,
                         failure_reason=reason, decided_at=self._now())  # fmt: skip
            self._audit(s, "integrity_failed", row.action_type, approval_id=row.id, account_id=row.account_id,
                        conversation_id=row.conversation_id, legacy_format=legacy or None)  # fmt: skip
            raise _Keep(PermissionDenied(
                "This approval request was created by an older version of ALIS and can't be verified; prepare it again."
                if legacy else "This approval request was altered after it was created; it can't be used."))  # fmt: skip

    def _flag_tampered(self, s, row: ApprovalRequest) -> bool:
        if self._state_ok(row):
            return False
        self._audit(s, "integrity_failed", row.action_type, approval_id=row.id, account_id=row.account_id)
        return True

    def _check_account(self, row: ApprovalRequest) -> None:
        if row.account_id is None:
            if row.external:
                raise PermissionDenied("External actions need an account.")
            return
        bound = (row.payload.get("account") or {})
        if bound.get("id") != row.account_id:
            raise PermissionDenied("The approval is bound to a different account.")
        acc = self.accounts.get(row.account_id)
        if acc.id != row.account_id or acc.status != "connected" or (acc.email or "").lower() != (bound.get("email") or "").lower():
            raise PermissionDenied("The account this was approved for is no longer the connected one.")

    def approve(self, approval_id: str, payload_hash: str, via: str = "api") -> ApprovalOut:
        """Explicit approval of the exact reviewed payload. Never executes."""
        self._key()

        def tx(s):
            row = self._load(s, approval_id)
            self._check_integrity(s, row)  # before any decision based on the stored status
            if self._expire_if_due(s, row):
                raise _Keep(ConflictError("This approval request has expired; ask ALIS to prepare it again."))
            if row.status != S.PENDING:
                raise ConflictError(f"This request is {row.status}; it can't be approved.")
            d = self.evaluate(row.action_type)
            if not d.allowed or d.policy != Policy.CONFIRM:
                self._finish(s, row, {S.PENDING}, S.FAILED, failure_reason=d.reason, decided_at=self._now())
                self._audit(s, "policy_denied", row.action_type, approval_id=row.id, policy=d.policy, reason=d.reason)
                raise _Keep(PermissionDenied(d.reason))
            if not isinstance(payload_hash, str) or not hmac.compare_digest(payload_hash.lower(), row.payload_hash):
                self._audit(s, "approval_mismatch", row.action_type, approval_id=row.id, account_id=row.account_id,
                            conversation_id=row.conversation_id, via=via)  # fmt: skip
                raise _Keep(PermissionDenied("The confirmation doesn't match this exact action. Review it again and approve what is shown."))
            self._check_account(row)
            now = self._now()
            if not self._transition(s, row, {S.PENDING}, S.APPROVED, approved_at=now, decided_at=now):
                raise ConflictError("This request was changed by another request; reload it.")
            self._audit(s, "approval_granted", row.action_type, approval_id=row.id, account_id=row.account_id,
                        conversation_id=row.conversation_id, policy=d.policy, via=via)  # fmt: skip
            return self.out(row)

        return self._tx(tx)

    def _close(self, approval_id: str, to: ApprovalStatus, frm: set[str], event: str, via: str) -> ApprovalOut:
        self._key()
        return self._tx(lambda s: self._close_tx(s, approval_id, to, frm, event, via))

    def _close_tx(self, s, approval_id, to, frm, event, via) -> ApprovalOut:
        row = self._load(s, approval_id)
        self._check_integrity(s, row)
        if self._expire_if_due(s, row):
            raise _Keep(ConflictError("This approval request has already expired."))
        if row.status not in frm:
            raise ConflictError(f"This request is {row.status}; it can't be {to}.")
        if not self._finish(s, row, frm, to, decided_at=self._now()):
            raise ConflictError("This request was changed by another request; reload it.")
        self._audit(s, event, row.action_type, approval_id=row.id, account_id=row.account_id,
                    conversation_id=row.conversation_id, via=via)  # fmt: skip
        return self.out(row)

    def reject(self, approval_id: str, via: str = "api") -> ApprovalOut:
        return self._close(approval_id, S.REJECTED, {S.PENDING}, "approval_rejected", via)

    def cancel(self, approval_id: str, via: str = "api") -> ApprovalOut:
        return self._close(approval_id, S.CANCELLED, {S.PENDING, S.APPROVED}, "approval_cancelled", via)

    # ------------------------------------------------------------------ execution

    def _preflight(self, s, row: ApprovalRequest, via: str) -> None:
        """Everything that must hold before an approved action may run (inside the caller's tx)."""
        self._check_integrity(s, row)
        if self._expire_if_due(s, row):
            raise _Keep(ConflictError("This approval has expired; nothing was done."))
        if row.status == S.PENDING:
            self._audit(s, "execution_refused", row.action_type, approval_id=row.id, reason="not approved", via=via)
            raise _Keep(PermissionDenied("This action hasn't been approved; nothing was done."))
        if row.status == S.OUTCOME_UNKNOWN:
            raise ConflictError("This action was already started and may have happened; it is never retried. Resolve it instead.")
        if row.status != S.APPROVED:
            raise ConflictError(f"This request is {row.status}; it can't run again.")
        d = self.evaluate(row.action_type)
        if not d.allowed or d.policy != Policy.CONFIRM:
            self._finish(s, row, {S.APPROVED}, S.FAILED, failure_reason=d.reason, decided_at=self._now())
            self._audit(s, "policy_denied", row.action_type, approval_id=row.id, policy=d.policy, reason=d.reason)
            raise _Keep(PermissionDenied(d.reason))
        self._check_account(row)

    def execute(self, approval_id: str, via: str = "api") -> ApprovalOut:
        """Run an approved action exactly once."""
        self._key()
        with self.db.session() as s:
            kind = self._load(s, approval_id).action_type  # only routes; integrity is checked in the tx below
        if kind in {a.value for a in LOCAL_ACTIONS}:
            return self._execute_local(approval_id, via)
        row = self._tx(lambda s: self._claim(s, approval_id, via))
        return self._run_external(row, approval_id)

    # local: one transaction for claim + check + delete + undo record + status + audit

    def _execute_local(self, approval_id: str, via: str) -> ApprovalOut:
        def tx(s):
            row = self._load(s, approval_id)
            self._preflight(s, row, via)
            # The conditional claim is the first write: of concurrent callers only one gets past it.
            if not self._transition(s, row, {S.APPROVED}, S.EXECUTING):
                raise ConflictError("This action is already being run.")
            self._audit(s, "execution_started", row.action_type, approval_id=row.id, conversation_id=row.conversation_id, via=via)
            now = self._now()
            try:
                result = self._local_delete(s, row)
            except _Stale as st:
                self._finish(s, row, {S.EXECUTING}, S.FAILED, executed_at=now, failure_reason=str(st))
                self._audit(s, "execution_failed", row.action_type, approval_id=row.id, conversation_id=row.conversation_id,
                            error=str(st), outcome="not_done")  # fmt: skip
                return self.out(row), False
            self._finish(s, row, {S.EXECUTING}, S.EXECUTED, executed_at=now, result=result)
            self._audit(s, "execution_succeeded", row.action_type, approval_id=row.id, conversation_id=row.conversation_id,
                        simulated=False, operation_id=result.get("operation_id"))  # fmt: skip
            return self.out(row), row.action_type == ActionType.REMINDER_DELETE

        out, wake = self._tx(tx)
        if wake:
            self.reminders.changed()
        return out

    def _local_delete(self, s, row: ApprovalRequest) -> dict[str, Any]:
        rec = row.payload["record"]
        if row.action_type == ActionType.TASK_DELETE:
            task = s.get(Task, row.payload["task_id"])
            if task is None or task.owner_id != self.owner:
                raise _Stale("The task no longer exists; nothing was deleted.")
            sha, _ = self._task_digest(s, task)
            if sha != rec["sha256"]:
                raise _Stale("The task (or a reminder linked to it) changed after you reviewed the deletion; nothing was deleted.")
            r = self.tasks.delete_in(s, task.id, conversation_id=row.conversation_id)
            return {"simulated": False, "operation_id": r.operation_id, "undoable": True,
                    "deleted": {"task_id": r.task.id, "title": r.task.title}}  # fmt: skip
        rem = s.get(Reminder, row.payload["reminder_id"])
        if rem is None or rem.owner_id != self.owner:
            raise _Stale("The reminder no longer exists; nothing was deleted.")
        if self._reminder_digest(rem) != rec["sha256"]:
            raise _Stale("The reminder changed after you reviewed the deletion; nothing was deleted.")
        try:
            r = self.reminders.delete_in(s, rem.id, conversation_id=row.conversation_id)
        except ConflictError as exc:  # being delivered right now
            raise _Stale(f"{exc} Nothing was deleted.") from None
        return {"simulated": False, "operation_id": r.operation_id, "undoable": True,
                "deleted": {"reminder_id": r.reminder.id, "title": r.reminder.title}}  # fmt: skip

    # external: executing is committed before the executor runs; the outcome is recorded after

    def _inflight_twin(self, s, row: ApprovalRequest) -> str | None:
        if not row.fingerprint:
            return None
        return s.scalars(select(ApprovalRequest.id).where(
            ApprovalRequest.owner_id == row.owner_id, ApprovalRequest.fingerprint == row.fingerprint,
            ApprovalRequest.id != row.id, ApprovalRequest.status.in_([S.EXECUTING, S.OUTCOME_UNKNOWN]))).first()  # fmt: skip

    def _refuse_twin(self, s, row: ApprovalRequest, twin: str | None, via: str) -> None:
        self._audit(s, "execution_refused", row.action_type, approval_id=row.id, account_id=row.account_id,
                    reason="identical action in flight", twin=twin, via=via)  # fmt: skip
        raise _Keep(ConflictError(
            f"An identical action{f' ({twin})' if twin else ''} is running or its outcome is unknown, so this one "
            "was not run: it may already have happened. Resolve that request first; nothing was done."))  # fmt: skip

    def _claim(self, s, approval_id: str, via: str) -> ApprovalRequest:
        row = self._load(s, approval_id)
        self._preflight(s, row, via)
        # H-1: re-checked at the execution boundary, inside this transaction ...
        twin = self._inflight_twin(s, row)
        if twin:
            self._refuse_twin(s, row, twin, via)
        # ... and enforced by the partial unique index if a concurrent claim slipped in between.
        try:
            with s.begin_nested():
                claimed = self._transition(s, row, {S.APPROVED}, S.EXECUTING)
        except IntegrityError:
            s.refresh(row)
            self._refuse_twin(s, row, None, via)
        if not claimed:
            raise ConflictError("This action is already being run.")
        self._audit(s, "execution_started", row.action_type, approval_id=row.id, account_id=row.account_id,
                    conversation_id=row.conversation_id, via=via, idempotency_key=row.idempotency_key)  # fmt: skip
        return row

    def _call(self, row: ApprovalRequest) -> dict[str, Any]:
        ex = self._executors[ActionType(row.action_type)]
        key = row.idempotency_key or f"alis-{row.id}"
        return ex.execute(row, key) if hasattr(ex, "execute") else ex(row)

    def _run_external(self, row: ApprovalRequest, approval_id: str) -> ApprovalOut:
        # The claim is committed: only this caller runs the executor.
        try:
            result = self._call(row)
        except ExecutionFailed as exc:
            # Never store the executor's message: it may echo payload content or service details.
            reason = (str(exc)[:300] if exc.public and str(exc) else
                      f"The service refused the action; nothing happened ({type(exc).__name__}).")  # fmt: skip
            return self._record_outcome(approval_id, S.FAILED, failure_reason=reason, event="execution_failed", outcome="not_done")
        except Exception as exc:  # noqa: BLE001 - an unexpected error: the outcome is unknown
            logger.warning("Approved action %s (%s): outcome unknown (%s)", row.id, row.action_type, type(exc).__name__)
            return self._record_outcome(approval_id, S.OUTCOME_UNKNOWN, event="outcome_unknown",
                                        failure_reason=f"{UNKNOWN_NOTE} (error: {type(exc).__name__})")  # fmt: skip
        return self._record_outcome(approval_id, S.EXECUTED, result=result, event="execution_succeeded")

    def _record_outcome(self, approval_id: str, to: ApprovalStatus, *, event: str, result: dict | None = None,
                        failure_reason: str | None = None, outcome: str | None = None) -> ApprovalOut:  # fmt: skip
        """Record what the executor reported. If this itself fails (crash, database error), the row
        stays `executing` and recover() turns it into `outcome_unknown` - never a retry."""
        with self.db.session() as s:
            row = self._load(s, approval_id)
            if self._flag_tampered(s, row):  # altered while it ran: record what happened, as unknown
                to, failure_reason = S.OUTCOME_UNKNOWN, "The record was altered while the action ran; check the result."
            values: dict[str, Any] = {"executed_at": self._now()}
            if result is not None:
                values["result"] = result
            if failure_reason is not None:
                values["failure_reason"] = failure_reason[:500]
            self._finish(s, row, {S.EXECUTING}, to, allow_tampered=True, **values)
            self._audit(s, event, row.action_type, approval_id=row.id, account_id=row.account_id,
                        conversation_id=row.conversation_id, outcome=outcome or to.value,
                        simulated=bool((result or {}).get("simulated")) if result else None,
                        operation_id=(result or {}).get("operation_id"))  # fmt: skip
            return self.out(row)

    def resolve(self, approval_id: str, outcome: Literal["happened", "did_not_happen"], via: str = "api") -> ApprovalOut:
        """The user, having checked, records what really happened to an `outcome_unknown` action."""
        self._key()

        def tx(s):
            row = self._load(s, approval_id)
            self._check_integrity(s, row)
            if row.status != S.OUTCOME_UNKNOWN:
                raise ConflictError(f"This request is {row.status}; only a request whose outcome is unknown can be resolved.")
            # decided_at keeps the original approval decision; the resolution time is recorded separately.
            note = {"resolved": outcome, "resolved_via": via, "resolved_at": self._now().isoformat()}
            if outcome == "happened":
                done = self._finish(s, row, {S.OUTCOME_UNKNOWN}, S.EXECUTED, result={**(row.result or {}), **note})
            else:
                done = self._finish(s, row, {S.OUTCOME_UNKNOWN}, S.FAILED, result={**(row.result or {}), **note},
                                    failure_reason=f"Confirmed it did not happen ({via}).")  # fmt: skip
            if not done:
                raise ConflictError("This request was changed by another request; reload it.")
            self._audit(s, "outcome_resolved", row.action_type, approval_id=row.id, account_id=row.account_id,
                        outcome=outcome, via=via)  # fmt: skip
            return self.out(row)

        return self._tx(tx)

    def _started_at(self, approval_id: str) -> datetime | None:
        """When execution began: the first `execution_started` audit event (append-only)."""
        with self.db.session() as s:
            return s.scalar(select(func.min(AuditEvent.created_at)).where(
                AuditEvent.approval_id == approval_id, AuditEvent.event == "execution_started"))  # fmt: skip

    def reconcile(self, approval_id: str) -> ApprovalOut:
        """Ask the executor (by idempotency key) what happened; unchanged if it can't tell."""
        self._key()
        with self.db.session() as s:
            row = self._load(s, approval_id)
            if row.status != S.OUTCOME_UNKNOWN or not self._intact(row):
                return self.out(row)
        ex = self._executors.get(ActionType(row.action_type))
        rec = getattr(ex, "reconcile", None)
        key = row.idempotency_key or f"alis-{row.id}"
        verdict: Reconciled = "unknown"
        if rec is not None:
            try:
                if "started_at" in inspect.signature(rec).parameters:
                    verdict = rec(row, key, started_at=self._started_at(row.id))
                else:
                    verdict = rec(row, key)
            except Exception as exc:  # noqa: BLE001 - no evidence is not evidence
                logger.warning("Reconciling %s failed (%s); outcome stays unknown.", row.id, type(exc).__name__)
                verdict = "unknown"
        self._audit_best_effort("outcome_reconciled", row.action_type, approval_id=row.id, account_id=row.account_id,
                                verdict=verdict if verdict in ("happened", "not_happened") else "unknown")  # fmt: skip
        if verdict == "happened":
            return self.resolve(approval_id, "happened", via="reconcile")
        if verdict == "not_happened":
            return self.resolve(approval_id, "did_not_happen", via="reconcile")
        return self.get(approval_id)

    def open_sends_for_draft(self, account_id: str, draft_id: str) -> list[ApprovalOut]:
        """Pending or approved sends of this draft, so asking again doesn't pile up requests."""
        fp = _draft_fingerprint(account_id, draft_id)
        with self.db.session() as s:
            rows = list(s.scalars(select(ApprovalRequest).where(
                ApprovalRequest.owner_id == self.owner, ApprovalRequest.fingerprint == fp,
                ApprovalRequest.status.in_([S.PENDING, S.APPROVED])).order_by(ApprovalRequest.created_at.desc())))  # fmt: skip
            return [self.out(r) for r in rows if not self._expire_if_due(s, r) and self._intact(r)]

    def _simulated(self, row: ApprovalRequest) -> bool:
        if not row.external:
            return False
        if isinstance(row.result, dict) and "simulated" in row.result:  # what actually happened
            return bool(row.result["simulated"])
        try:
            return isinstance(self._executors.get(ActionType(row.action_type)), SimulatedExecutor)
        except ValueError:
            return True

    def install_executor(self, action: ActionType, executor: Any) -> None:
        """Replace the simulated executor for one external action (startup wiring only)."""
        if action in LOCAL_ACTIONS or action not in P.PAYLOADS:
            raise ValueError("Only external actions have executors.")
        self._executors[action] = executor

    @contextmanager
    def external_auto(self, action: ActionType, account_id: str | None, conversation_id: str | None = None,
                      **details: Any) -> Iterator[AutoRecord]:  # fmt: skip
        """An AUTO external action that sends nothing (creating a Gmail draft). The policy is checked
        first; the attempt is audited *before* any request (if that audit can't be written, nothing
        is attempted), and the outcome after it. Never used for anything that sends."""
        d = self.evaluate(action)
        if not d.allowed or d.policy != Policy.AUTO or not self._spec(d).external:
            self._audit_best_effort("policy_denied", d.action, conversation_id=conversation_id, policy=d.policy, reason=d.reason)
            raise PermissionDenied(d.reason if not d.allowed else f"{self._spec(d).description} needs an approval first.")
        self.audit("auto_started", d.action, account_id=account_id, conversation_id=conversation_id, policy=d.policy, **details)
        rec = AutoRecord()
        try:
            yield rec
        except Exception as exc:
            self._audit_best_effort("auto_failed", d.action, account_id=account_id, conversation_id=conversation_id,
                                    policy=d.policy, error=type(exc).__name__)  # fmt: skip
            raise
        # Already done at Google: a failure to record it must not turn a success into an error.
        self._audit_best_effort("auto_executed", d.action, account_id=account_id, conversation_id=conversation_id,
                                policy=d.policy, **rec.details)  # fmt: skip

    def recover(self) -> int:
        """At startup: a request left `executing` (crash/DB error mid-run) is never retried.

        External: its outcome can't be established -> `outcome_unknown`. Local deletions commit in
        one transaction, so `executing` can't persist for them; an old one is `failed` if the record
        still exists (nothing happened), else `outcome_unknown`."""
        with self.db.session() as s:
            rows = list(s.scalars(select(ApprovalRequest).where(ApprovalRequest.status == S.EXECUTING)))
            for r in rows:
                if not self._state_ok(r):
                    self._audit(s, "integrity_failed", r.action_type, approval_id=r.id)
                still_there = False
                if r.action_type == ActionType.TASK_DELETE:
                    still_there = s.get(Task, (r.payload or {}).get("task_id", 0)) is not None
                elif r.action_type == ActionType.REMINDER_DELETE:
                    still_there = s.get(Reminder, (r.payload or {}).get("reminder_id", 0)) is not None
                if still_there:
                    self._finish(s, r, {S.EXECUTING}, S.FAILED, allow_tampered=True,
                                 failure_reason="Interrupted before the change was made; nothing was deleted.")  # fmt: skip
                    self._audit(s, "execution_failed", r.action_type, approval_id=r.id, error="interrupted", outcome="not_done")
                else:
                    self._finish(s, r, {S.EXECUTING}, S.OUTCOME_UNKNOWN, allow_tampered=True,
                                 failure_reason=f"Interrupted while running. {UNKNOWN_NOTE}")  # fmt: skip
                    self._audit(s, "outcome_unknown", r.action_type, approval_id=r.id, error="interrupted")
            return len(rows)

    # ------------------------------------------------------------------ retention

    def sweep(self, limit: int = 500) -> dict[str, int]:
        """Expire overdue requests and redact final payloads, whether or not anyone reads them."""
        self._key()
        expired = redacted = 0
        with self.db.session() as s:
            due = list(s.scalars(select(ApprovalRequest).where(
                ApprovalRequest.owner_id == self.owner, ApprovalRequest.status.in_([S.PENDING, S.APPROVED]),
                ApprovalRequest.expires_at <= self._now()).limit(limit)))  # fmt: skip
            for r in due:
                expired += int(self._expire_if_due(s, r))
            final = list(s.scalars(select(ApprovalRequest).where(
                ApprovalRequest.owner_id == self.owner, ApprovalRequest.status.in_(list(TERMINAL_APPROVAL_STATUSES)))
                .order_by(ApprovalRequest.created_at.desc()).limit(limit * 4)))  # fmt: skip
            for r in final:
                new = self._redact(r.payload)
                if new is None:
                    continue
                if self._state_ok(r):
                    if self._update(s, r, {r.status}, {"payload": new}, False):
                        redacted += 1
                elif r.key_id is None:
                    # A final record from before 0005 can't be verified, and re-signing it would vouch
                    # for it. Its content is removed without touching the signature (it stays
                    # unverifiable, as before); status, hashes and audit history are kept.
                    res = s.execute(update(ApprovalRequest).where(
                        ApprovalRequest.id == r.id, ApprovalRequest.key_id.is_(None),
                        ApprovalRequest.status == r.status).values(payload=new))  # fmt: skip
                    if getattr(res, "rowcount", 0) == 1:
                        self._audit(s, "legacy_payload_redacted", r.action_type, approval_id=r.id)
                        redacted += 1
                if redacted >= limit:
                    break
        if expired or redacted:
            logger.info("Approval sweep: %d expired, %d redacted.", expired, redacted)
        return {"expired": expired, "redacted": redacted}

    # ------------------------------------------------------------------ key reset (explicit only)

    def reset_key(self) -> dict[str, int]:
        """Explicitly replace the approval key. Open requests can't be trusted under a new key, so
        pending/approved ones are cancelled and executing ones become outcome_unknown. The old key
        file is kept (renamed), never deleted."""
        signer, kid = self.keys.replace_for_reset()
        closed = unknown = 0
        with self.db.session() as s:
            rows = list(s.scalars(select(ApprovalRequest).where(ApprovalRequest.owner_id == self.owner,
                                                                ApprovalRequest.status.in_(OPEN))))  # fmt: skip
            for r in rows:
                to = S.CANCELLED if r.status in (S.PENDING, S.APPROVED) else S.OUTCOME_UNKNOWN
                note = "Closed because the approval key was reset." if to == S.CANCELLED else (
                    f"The approval key was reset while this was open. {UNKNOWN_NOTE}")  # fmt: skip
                self._finish(s, r, {r.status}, to, allow_tampered=True, failure_reason=note, decided_at=self._now())
                closed += int(to == S.CANCELLED)
                unknown += int(to == S.OUTCOME_UNKNOWN)
            self._audit(s, "approval_key_reset", "policy.change", key_id=kid, cancelled=closed, outcome_unknown=unknown)
        return {"cancelled": closed, "outcome_unknown": unknown}


Executor = Callable[[ApprovalRequest], dict[str, Any]]
