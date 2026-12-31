"""Approvals API and review page. Local-only; state changes need a JSON body.

Approving needs the exact `payload_hash` shown with the request, and `confirm: true`. Approving
and executing are separate calls. Host, Origin and Sec-Fetch-Site are checked for every request
by app.api.guard.LocalRequestGuard before any route runs; these routes additionally require a
JSON body, which browsers can't send cross-site without a CORS preflight (never granted).
"""

from __future__ import annotations

import html
import json
import re
import secrets
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.api.routes.accounts import local_only
from app.security.payloads import OriginalMessage
from app.security.policy import REGISTRY
from app.services.approvals import ApprovalController, ApprovalOut, AuditOut


def json_only(request: Request) -> None:
    """Approval changes: a JSON body only (origin checks are done by the request guard)."""
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=415, detail="Send a JSON body (Content-Type: application/json).")


router = APIRouter(prefix="/api/approvals", tags=["approvals"], dependencies=[Depends(local_only)])
page_router = APIRouter(dependencies=[Depends(local_only)], include_in_schema=False)
Changes = [Depends(json_only)]


def controller(request: Request) -> ApprovalController:
    return request.app.state.services.approvals


Ctl = Annotated[ApprovalController, Depends(controller)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProposeBody(_Body):
    action_type: str = Field(max_length=64)
    account: str | None = Field(default=None, max_length=64)
    payload: dict[str, Any]
    conversation_id: str | None = Field(default=None, max_length=64)


class ApproveBody(_Body):
    payload_hash: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    confirm: Literal[True]


class ConfirmBody(_Body):
    confirm: Literal[True]


class ResolveBody(_Body):
    outcome: Literal["happened", "did_not_happen"]
    confirm: Literal[True]


class PolicyOut(BaseModel):
    action_type: str
    description: str
    policy: str
    allowed: bool
    external: bool
    reversible: bool
    reason: str


@router.get("/policies", response_model=list[PolicyOut])
def policies(ctl: Ctl):
    out = []
    for a, spec in REGISTRY.items():
        d = ctl.evaluate(a)
        out.append(PolicyOut(action_type=a.value, description=spec.description, policy=d.policy, allowed=d.allowed,
                             external=spec.external, reversible=spec.reversible, reason=d.reason))  # fmt: skip
    return out


@router.post("", response_model=ApprovalOut, status_code=201, dependencies=Changes)
def propose(body: ProposeBody, ctl: Ctl):
    """Prepare an action for review. Nothing runs until it is approved and then executed."""
    return ctl.propose(body.action_type, body.payload, body.account, body.conversation_id)


@router.get("", response_model=list[ApprovalOut])
def pending(ctl: Ctl):
    return ctl.pending()


@router.get("/history", response_model=list[ApprovalOut])
def history(ctl: Ctl, limit: Annotated[int, Query(ge=1, le=500)] = 50):
    return ctl.history(limit)


@router.get("/audit", response_model=list[AuditOut])
def audit(ctl: Ctl, limit: Annotated[int, Query(ge=1, le=1000)] = 100, approval_id: str | None = None):
    return ctl.audit_trail(limit, approval_id)


@router.get("/{approval_id}", response_model=ApprovalOut)
def details(approval_id: str, ctl: Ctl):
    return ctl.get(approval_id)


@router.post("/{approval_id}/approve", response_model=ApprovalOut, dependencies=Changes)
def approve(approval_id: str, body: ApproveBody, ctl: Ctl):
    """Approve exactly the reviewed action (its payload_hash). Does not execute it."""
    return ctl.approve(approval_id, body.payload_hash)


@router.post("/{approval_id}/execute", response_model=ApprovalOut, dependencies=Changes)
def execute(approval_id: str, body: ConfirmBody, ctl: Ctl):
    """Run an approved action once. External actions are simulated in this version."""
    return ctl.execute(approval_id)


@router.post("/{approval_id}/resolve", response_model=ApprovalOut, dependencies=Changes)
def resolve(approval_id: str, body: ResolveBody, ctl: Ctl):
    """After checking, record whether an `outcome_unknown` action really happened. Never re-runs it."""
    return ctl.resolve(approval_id, body.outcome)


@router.post("/{approval_id}/reconcile", response_model=ApprovalOut, dependencies=Changes)
def reconcile(approval_id: str, body: ConfirmBody, ctl: Ctl):
    """Ask the executor what happened (by idempotency key). The simulated executor can't tell."""
    return ctl.reconcile(approval_id)


@router.get("/key/status")
def key_status(ctl: Ctl):
    """Whether the approval key is usable (never returns key material)."""
    return ctl.keys.status()


@router.post("/{approval_id}/reject", response_model=ApprovalOut, dependencies=Changes)
def reject(approval_id: str, body: ConfirmBody, ctl: Ctl):
    return ctl.reject(approval_id)


@router.post("/{approval_id}/cancel", response_model=ApprovalOut, dependencies=Changes)
def cancel(approval_id: str, body: ConfirmBody, ctl: Ctl):
    return ctl.cancel(approval_id)


# ---------------------------------------------------------------- review page


def _rows(pairs: list[tuple[str, Any]]) -> str:
    e = html.escape
    return "".join(f"<tr><th>{e(k)}</th><td>{e(', '.join(v) if isinstance(v, list) and v else str(v) if v not in (None, '', []) else '—')}</td></tr>"
                   for k, v in pairs)  # fmt: skip


_KIND = {"email.send": "New email", "email.reply": "Reply", "email.reply_all": "Reply all", "email.forward": "Forward"}
_TARGET = {"sender": "The original sender (From)", "reply_to": "The address the sender asked replies to go to (Reply-To)",
           "list": "The mailing list", "own_recipients": "The recipients of your own original email"}
_FORWARD_MARKER = "---------- Forwarded message ---------"
_QUOTE_START = re.compile(r"\n\nOn [^\n]{0,400} wrote:\n(?=>)")


def _original_problem(m: dict[str, Any], action: str) -> str | None:
    """A reply/forward whose bound original is missing or malformed can't be reviewed or run."""
    if action not in ("email.reply", "email.reply_all", "email.forward"):
        return None
    o = m.get("original")
    if not isinstance(o, dict):
        return "The original email this answers or forwards is missing from the request."
    try:
        OriginalMessage(**o)
    except (ValidationError, TypeError):
        return "The details of the original email in this request are malformed."
    if action != "email.forward" and m.get("thread_id") != o.get("thread_id"):
        return "This reply's conversation doesn't match the original email's."
    return None


def _sections(action: str, body: str) -> list[tuple[str, str, str]]:
    """The body split, without changing a character, into what you wrote and what is quoted or
    forwarded: [(label, css class, text)]. Joined in order, the texts are exactly the body."""
    if action == "email.forward" and _FORWARD_MARKER in body:
        i = body.index(_FORWARD_MARKER)
        parts = [("Your introduction", "mine", body[:i]), ("Forwarded email (as it will be included)", "quoted", body[i:])]
    elif action in ("email.reply", "email.reply_all") and (q := _QUOTE_START.search(body)):
        parts = [("Your reply", "mine", body[:q.start()]), ("Quoted original", "quoted", body[q.start():])]
    else:
        parts = [("Message", "mine", body)]
    return [x for x in parts if x[2]]


def _details(a: ApprovalOut) -> str:
    p = a.payload
    e = html.escape
    if "message" in p:
        m = p["message"]
        body, action = m.get("body"), a.action_type
        o = m.get("original") if isinstance(m.get("original"), dict) else {}
        pairs: list[tuple[str, Any]] = [("Type", _KIND.get(action, action))]
        if action in ("email.reply", "email.reply_all"):
            pairs += [("Replying to", o.get("sender")), ("Original subject", o.get("subject")),
                      ("Original date", o.get("date")), ("Original message", f"{o.get('gmail_id')} · {o.get('message_id')}"),
                      ("Conversation", m.get("thread_id")),
                      ("Addressed to", _TARGET.get(m.get("reply_target") or "", "Not recorded (this request predates that record; not verified)")
                       + (" (mailing list)" if m.get("via_list") and m.get("reply_target") != "list" else "")),
                      ("In-Reply-To", m.get("in_reply_to")), ("References", " ".join(m.get("references") or []))]  # fmt: skip
        elif action == "email.forward":
            pairs += [("Forwarding", o.get("sender")), ("Original subject", o.get("subject")), ("Original date", o.get("date")),
                      ("Original message", f"{o.get('gmail_id')} · {o.get('message_id')}"),
                      ("Original conversation", o.get("thread_id")),
                      ("Conversation", "A new conversation (not added to the original's)")]  # fmt: skip
        dest = "Forward to (you chose these)" if action == "email.forward" else "To"
        pairs += [("From", m.get("from")), (dest, m.get("to")), ("Cc", m.get("cc")),
                  ("Bcc (hidden from the other recipients)", m.get("bcc")), ("Subject", m.get("subject")),
                  ("Attachments", [x["filename"] for x in m.get("attachments", [])] or "None: no attachments are included"),
                  ("Gmail draft", m.get("draft_id")), ("ALIS Message-ID (Gmail assigns its own when sending)", m.get("message_id"))]  # fmt: skip
        rows = _rows(pairs)
        if body is None:
            shown = "<p><i>The body is no longer stored (only its SHA-256).</i></p>"
        else:
            parts = _sections(action, body)
            shown = "".join(f"<h4>{e(label)}</h4><pre class='{cls}'>{e(text)}</pre>" for label, cls, text in parts)
            if len(parts) > 1:
                shown = ("<p>The parts below are sent together, in this order, exactly as shown; nothing is left out. "
                         "Email content is shown as plain text: nothing in it is run or loaded.</p>") + shown  # fmt: skip
        problem = _original_problem(m, action)
        warn = f"<p class='bad'>{e(problem)} It can't be approved or run.</p>" if problem else ""
        return f"{warn}<table>{rows}</table><h3>Complete message (exactly what will be sent)</h3>{shown}"
    if "calendar" in p:
        c = p["calendar"]
        ev = c.get("event") or c.get("changes") or {}
        rows = _rows([("Event id", c.get("event_id")), ("Event", ev.get("title") or c.get("event_title")),
                      ("Start", ev.get("start") or c.get("start")), ("End", ev.get("end")), ("Timezone", ev.get("timezone")),
                      ("Location", ev.get("location")), ("Attendees", ev.get("attendees")), ("Response", c.get("response")),
                      ("Notify attendees", c.get("notify_attendees"))])  # fmt: skip
        label = "Changes" if "changes" in c else "Event"
        return f"<h3>{label}</h3><table>{rows}</table>"
    return f"<pre>{e(json.dumps(p, indent=2, ensure_ascii=False))}</pre>"


def _account_ok(request: Request, acc: dict[str, Any]) -> bool:
    """An external request is only actionable for the connected account it was made for."""
    if not acc:
        return True  # local action
    try:
        cur = request.app.state.google.accounts.get(acc.get("id") or "")
    except Exception:  # noqa: BLE001 - unknown or removed account
        return False
    return (cur.id == acc.get("id") and cur.status == "connected"
            and (cur.email or "").lower() == (acc.get("email") or "").lower())


@page_router.get("/approvals/{approval_id}", response_class=HTMLResponse)
def review_page(approval_id: str, ctl: Ctl, request: Request):
    a = ctl.get(approval_id)
    e, nonce = html.escape, secrets.token_urlsafe(16)
    acc = a.payload.get("account") or {}
    rows = _rows([("Action", a.action_description), ("Account", f"{acc.get('label')} ({acc.get('email')})" if acc else "Local (this computer)"),
                  ("Status", a.status), ("Reversible", "Yes (undo)" if a.reversible else "No"),
                  ("Simulated", "Yes: nothing will be sent or changed in Google" if a.simulated else
                   ("No: approving and running this really sends it from your Gmail account" if a.external else "No")),
                  ("Expires", a.expires_at.isoformat()), ("Payload hash", a.payload_hash)])  # fmt: skip
    buttons, warning = "", ""
    m = a.payload.get("message") if isinstance(a.payload.get("message"), dict) else None
    blocked = (m is not None and _original_problem(m, a.action_type) is not None) or not _account_ok(request, acc)
    if a.integrity != "ok":  # no controls at all for a record that fails its integrity check
        warning = ("<p style='color:#a00;font-weight:bold'>This request was altered outside ALIS. It can't be "
                   "approved or run, and its details below may not be what ALIS prepared.</p>")  # fmt: skip
    elif blocked:
        warning = ("<p class='bad'>This request can't be approved or run here: its account or original email "
                   "doesn't check out (details below).</p>")  # fmt: skip
        if a.status in ("pending", "approved"):
            buttons = '<button data-do="reject">Reject</button>' if a.status == "pending" else '<button data-do="cancel">Cancel</button>'
    elif a.status == "pending":
        buttons = '<button data-do="approve">Approve exactly this</button> <button data-do="reject">Reject</button>'
    elif a.status == "outcome_unknown":
        warning = ("<p style='color:#a60;font-weight:bold'>This action was started, but ALIS can't tell whether it "
                   "took effect. It may have happened. It won't be retried: check, then record what happened.</p>")  # fmt: skip
        buttons = ('<button data-do="resolve" data-outcome="happened">It happened</button> '
                   '<button data-do="resolve" data-outcome="did_not_happen">It did not happen</button>')  # fmt: skip
    elif a.status == "approved":
        buttons = '<button data-do="execute">Run it now</button> <button data-do="cancel">Cancel</button>'
    script = f"""<script nonce="{nonce}">
const id = {json.dumps(a.id)}, hash = {json.dumps(a.payload_hash)};
for (const b of document.querySelectorAll('button[data-do]')) b.addEventListener('click', async () => {{
  const act = b.dataset.do, body = act === 'approve' ? {{payload_hash: hash, confirm: true}}
    : act === 'resolve' ? {{outcome: b.dataset.outcome, confirm: true}} : {{confirm: true}};
  const r = await fetch(`/api/approvals/${{id}}/${{act}}`, {{method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(body)}});
  const j = await r.json(); document.getElementById('out').textContent = r.ok ? `Now: ${{j.status}}` : `Not done: ${{JSON.stringify(j.detail)}}`;
  if (r.ok) setTimeout(() => location.reload(), 800);
}});
</script>"""
    body = (f"<!doctype html><html><head><meta charset='utf-8'><title>ALIS approval</title>"
            "<style>body{font-family:system-ui;max-width:52rem;margin:2rem auto;padding:0 1rem}th{text-align:left;padding-right:1rem;vertical-align:top}"
            "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f4f4;padding:1rem;border-radius:6px}"
            "pre.quoted{background:#eef2f7;border-left:4px solid #8899aa}.bad{color:#a00;font-weight:bold}button{font-size:1rem;padding:.4rem 1rem}</style></head>"
            f"<body>{warning}<h1>{e(a.summary)}</h1><table>{rows}</table>{_details(a)}<p>{buttons}</p><p id='out'></p>"
            f"{script if buttons else ''}</body></html>")  # fmt: skip
    csp = f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; img-src 'none'"
    return HTMLResponse(body, headers={"Content-Security-Policy": csp, "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                                       "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff"})  # fmt: skip
