"""The central action policy registry.

Every action ALIS can take has exactly one policy here, fixed in code:

- AUTO       local and reversible (tasks, reminders): runs at once, with undo. Also creating a
             Gmail draft (Phase 9.1), which only stores a draft in your own mailbox and sends nothing.
- CONFIRM    runs only after an explicit approval of the exact payload.
- READ_ONLY  reads; nothing changes, so no approval.
- PROHIBITED never runs.

`evaluate` is the only way to obtain a decision. Its inputs are the action name and the
application's own configuration; nothing a model writes, and nothing inside an email, event or
document, can reach it. Configuration can only make a policy stricter (prohibit an action), never
looser. Unknown actions are denied.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class Policy(StrEnum):
    AUTO = "auto"
    CONFIRM = "confirm"
    READ_ONLY = "read_only"
    PROHIBITED = "prohibited"


class ActionType(StrEnum):
    # local, reversible
    TASK_CREATE = "task.create"
    TASK_EDIT = "task.edit"
    TASK_COMPLETE = "task.complete"
    TASK_CANCEL = "task.cancel"
    REMINDER_CREATE = "reminder.create"
    REMINDER_EDIT = "reminder.edit"
    REMINDER_SNOOZE = "reminder.snooze"
    REMINDER_DISMISS = "reminder.dismiss"
    REMINDER_CANCEL = "reminder.cancel"
    OPERATION_UNDO = "operation.undo"
    # explicit confirmation
    TASK_DELETE = "task.delete"
    REMINDER_DELETE = "reminder.delete"
    EMAIL_SEND = "email.send"
    EMAIL_REPLY = "email.reply"
    EMAIL_REPLY_ALL = "email.reply_all"
    EMAIL_FORWARD = "email.forward"
    CALENDAR_CREATE = "calendar.create_event"
    CALENDAR_MODIFY = "calendar.modify_event"
    CALENDAR_CANCEL = "calendar.cancel_event"
    CALENDAR_RESPOND = "calendar.respond_invitation"
    EXTERNAL_DELETE = "external.delete"
    # external preparation that changes nothing anyone else sees (Phase 9.1)
    EMAIL_DRAFT = "email.draft"
    # read-only
    TASK_READ = "task.read"
    GMAIL_READ = "gmail.read"
    GMAIL_SEARCH = "gmail.search"
    CALENDAR_READ = "calendar.read"
    CALENDAR_SEARCH = "calendar.search"
    CALENDAR_AVAILABILITY = "calendar.availability"
    BRIEFING = "briefing.generate"
    # always prohibited: actions on the security boundary itself
    POLICY_CHANGE = "policy.change"
    APPROVAL_GRANT = "approval.grant"
    AUDIT_MODIFY = "audit.modify"


@dataclass(frozen=True)
class ActionSpec:
    policy: Policy
    description: str
    external: bool  # touches a third-party service (Google)
    reversible: bool  # a genuine, safe reversal exists in ALIS


A, T = ActionType, Policy
REGISTRY: dict[ActionType, ActionSpec] = {
    A.TASK_CREATE: ActionSpec(T.AUTO, "Create a task", False, True),
    A.TASK_EDIT: ActionSpec(T.AUTO, "Edit a task", False, True),
    A.TASK_COMPLETE: ActionSpec(T.AUTO, "Complete a task", False, True),
    A.TASK_CANCEL: ActionSpec(T.AUTO, "Cancel a task", False, True),
    A.REMINDER_CREATE: ActionSpec(T.AUTO, "Create a reminder", False, True),
    A.REMINDER_EDIT: ActionSpec(T.AUTO, "Edit a reminder", False, True),
    A.REMINDER_SNOOZE: ActionSpec(T.AUTO, "Snooze a reminder", False, True),
    A.REMINDER_DISMISS: ActionSpec(T.AUTO, "Dismiss a reminder", False, True),
    A.REMINDER_CANCEL: ActionSpec(T.AUTO, "Cancel a reminder", False, True),
    A.OPERATION_UNDO: ActionSpec(T.AUTO, "Undo a local change", False, False),
    A.TASK_DELETE: ActionSpec(T.CONFIRM, "Delete a task", False, True),
    A.REMINDER_DELETE: ActionSpec(T.CONFIRM, "Delete a reminder", False, True),
    A.EMAIL_SEND: ActionSpec(T.CONFIRM, "Send an email", True, False),
    A.EMAIL_REPLY: ActionSpec(T.CONFIRM, "Reply to an email", True, False),
    A.EMAIL_REPLY_ALL: ActionSpec(T.CONFIRM, "Reply to everyone on an email", True, False),
    A.EMAIL_FORWARD: ActionSpec(T.CONFIRM, "Forward an email", True, False),
    A.CALENDAR_CREATE: ActionSpec(T.CONFIRM, "Create a calendar event", True, False),
    A.CALENDAR_MODIFY: ActionSpec(T.CONFIRM, "Modify a calendar event", True, False),
    A.CALENDAR_CANCEL: ActionSpec(T.CONFIRM, "Cancel a calendar event", True, False),
    A.CALENDAR_RESPOND: ActionSpec(T.CONFIRM, "Accept or decline a calendar invitation", True, False),
    A.EXTERNAL_DELETE: ActionSpec(T.CONFIRM, "Delete external data", True, False),
    # A draft is only stored in your own Drafts folder: nothing is sent. Policy-checked and audited.
    A.EMAIL_DRAFT: ActionSpec(T.AUTO, "Create a Gmail draft (nothing is sent)", True, False),
    A.TASK_READ: ActionSpec(T.READ_ONLY, "Read tasks", False, False),
    A.GMAIL_READ: ActionSpec(T.READ_ONLY, "Read Gmail", True, False),
    A.GMAIL_SEARCH: ActionSpec(T.READ_ONLY, "Search emails", True, False),
    A.CALENDAR_READ: ActionSpec(T.READ_ONLY, "Read Calendar", True, False),
    A.CALENDAR_SEARCH: ActionSpec(T.READ_ONLY, "Search events", True, False),
    A.CALENDAR_AVAILABILITY: ActionSpec(T.READ_ONLY, "Check availability", True, False),
    A.BRIEFING: ActionSpec(T.READ_ONLY, "Generate a briefing", True, False),
    A.POLICY_CHANGE: ActionSpec(T.PROHIBITED, "Change an action policy", False, False),
    A.APPROVAL_GRANT: ActionSpec(T.PROHIBITED, "Grant an approval as an action", False, False),
    A.AUDIT_MODIFY: ActionSpec(T.PROHIBITED, "Modify the audit trail", False, False),
}
del A, T

# Never prohibitable away: the boundary's own actions stay prohibited whatever the configuration says.
ALWAYS_PROHIBITED = frozenset({ActionType.POLICY_CHANGE, ActionType.APPROVAL_GRANT, ActionType.AUDIT_MODIFY})


@dataclass(frozen=True)
class Decision:
    action: str
    policy: Policy
    allowed: bool  # may proceed (now for AUTO/READ_ONLY, after approval for CONFIRM)
    reason: str
    spec: ActionSpec | None = None


class PolicyEngine:
    """Evaluates actions against the registry plus a configured prohibition list (stricter only)."""

    def __init__(self, prohibited: Iterable[str] = ()) -> None:
        self._prohibited = frozenset(str(p).strip().lower() for p in prohibited if str(p).strip())

    def _is_prohibited(self, action: ActionType) -> bool:
        if action in ALWAYS_PROHIBITED:
            return True
        # Entries may name one action ("email.send") or a whole family ("email.*").
        return action.value in self._prohibited or f"{action.value.split('.')[0]}.*" in self._prohibited

    def evaluate(self, action: str | ActionType) -> Decision:
        try:
            a = ActionType(action)
        except ValueError:
            return Decision(str(action)[:64], Policy.PROHIBITED, False, "Unknown action: denied by default.")
        spec = REGISTRY.get(a)
        if spec is None:  # pragma: no cover - guarded by a test that every action is registered
            return Decision(a.value, Policy.PROHIBITED, False, "No policy is defined: denied by default.")
        if self._is_prohibited(a) or spec.policy == Policy.PROHIBITED:
            return Decision(a.value, Policy.PROHIBITED, False, f"“{spec.description}” is prohibited.", spec)
        reasons = {
            Policy.AUTO: ("Prepares a draft only; nothing is sent." if spec.external
                          else "Local and reversible: runs immediately, with undo."),
            Policy.CONFIRM: "Requires your explicit approval of the exact action.",
            Policy.READ_ONLY: "Read-only: nothing is changed.",
        }
        return Decision(a.value, spec.policy, True, reasons[spec.policy], spec)
