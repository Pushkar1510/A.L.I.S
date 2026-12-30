"""Deterministic email replies built only from retrieved Gmail data. The model never writes these.

Email text shown here is quoted as data (sender, subject, a short extract); nothing in it is
followed. Every reply that lists emails says which account it came from.
"""

from __future__ import annotations

from datetime import date

from app.nlu.replies import fmt_date, fmt_time

READ_ONLY = (
    "I can only read your Gmail: sending, replying, forwarding, archiving, deleting, labelling, "
    "marking as read/unread and changing settings aren't available, so nothing was changed. "
    "I can draft text for you to send yourself from Gmail."
)
CONNECT = (
    "Gmail isn't connected yet. To allow read-only Gmail access for your work account, open "
    "http://127.0.0.1:8000/api/accounts/google/connect?label=work&permissions=gmail in your browser "
    "(your calendar access is kept)."
)
MAX_LISTED = 8


def _who(acc) -> str:
    return f"your {acc.label} inbox" + (f" ({acc.email})" if acc.email else "")


def _when(dt, today: date) -> str:
    if dt is None:
        return "date unknown"
    d = dt.date()
    if d == today:
        return f"today {fmt_time(dt.time())}"
    return f"{fmt_date(d, today)} {fmt_time(dt.time())}"


def _sender(s) -> str:
    return s.sender.name or s.sender.email or "(unknown sender)"


def _names(people) -> str:
    names = [p.name or p.email or "?" for p in people]
    if len(names) <= 3:
        return " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else (names[0] if names else "")
    return f"{', '.join(names[:2])} and {len(names) - 2} others"


def waiting_label(s) -> str:
    """Who a waiting conversation is waiting on: never you; neutral when it can't be told."""
    mine = {(s.sender.email or "").lower()}
    on = [p for p in getattr(s, "waiting_on", []) if (p.email or "").lower() not in mine]
    return f"Waiting on {_names(on)}" if on else "Waiting for a response"


def line(s, today: date, why: bool = False) -> str:
    if getattr(s, "category", None) == "WAITING FOR RESPONSE" and s.from_me:
        out = f"• {waiting_label(s)} — “{s.subject}” ({_when(s.date, today)})"
        if not s.waiting_on:
            others = [p for p in s.to if (p.email or "").lower() != (s.sender.email or "").lower()]
            if others:
                out += f" — sent to {_names(others)}"
    else:
        out = f"• {_sender(s)} — “{s.subject}” ({_when(s.date, today)})"
    if s.summary:
        out += f"\n  {s.summary}"
    if why and s.reasons:
        out += f"\n  Why: {s.reasons[0]}"
    if s.deadline is not None:
        out += f"\n  Deadline: {s.deadline.phrase}"
    return out


def listing(r, today: date, what: str, empty: str, why: bool = False) -> str:
    msgs = r.messages
    if not msgs:
        return f"{empty} ({_who(r.account)})."
    shown = msgs[:MAX_LISTED]
    more = len(msgs) - len(shown)
    head = f"{what} in {_who(r.account)}: {len(msgs)}{'+' if r.next_page_token else ''}"
    body = "\n".join(line(s, today, why) for s in shown)
    tail = f"\n…and {more} more." if more > 0 else ""
    skipped = f"\n({r.skipped} message(s) couldn't be read.)" if r.skipped else ""
    return f"{head}\n{body}{tail}{skipped}"


def needs_reply(items, acc, today: date) -> str:
    if not items:
        return f"I didn't find unread emails asking you a question or for something in {_who(acc)}."
    body = "\n".join(line(s, today, why=True) for s in items[:MAX_LISTED])
    return f"These look like they need your reply ({_who(acc)}):\n{body}"


def waiting(items, acc, today: date, days: int) -> str:
    if not items:
        return f"No conversations from the last {days} days where you're waiting for a reply ({_who(acc)})."
    lines = []
    for s in items[:MAX_LISTED]:
        to = _names([p for p in s.to if (p.email or "").lower() != (s.sender.email or "").lower()]) or "the recipients"
        lines.append(f"• {waiting_label(s)} — “{s.subject}” — you wrote to {to} ({_when(s.date, today)}); no reply yet")
    return f"You're waiting for a reply on {len(items)} conversation(s) ({_who(acc)}):\n" + "\n".join(lines)


def briefing(b, today: date) -> str:
    parts = [f"Inbox briefing for {_who(b.account)} — {b.unread_examined} unread examined"
             + (" (more unread not examined)" if b.more_unread else "") + "."]  # fmt: skip
    for sec in b.sections:
        if not sec.total:
            continue
        parts.append(f"\n{sec.title} ({sec.total}):")
        parts.extend(line(s, today, why=sec.category != "FYI") for s in sec.items)
        if sec.total > len(sec.items):
            parts.append(f"…and {sec.total - len(sec.items)} more.")
    if all(not s.total for s in b.sections):
        parts.append("Nothing unread, and nobody you're waiting on.")
    parts.append("\nNothing in your mailbox was changed.")
    return "\n".join(parts)


def action_items(r, today: date) -> str:
    if not r.items:
        return (f"I didn't find explicit requests for you in the {r.examined} recent email(s) I checked "
                f"({_who(r.account)}).")  # fmt: skip
    lines = []
    for i in r.items[:10]:
        dl = f" — {i.deadline.phrase}" + (f" ({fmt_date(i.deadline.date, today)})" if i.deadline and i.deadline.date else "") if i.deadline else ""
        lines.append(f"• {i.action}{dl}\n  From {i.sender or '?'}, “{i.subject or '(no subject)'}”: {i.evidence}"
                     + ("" if i.confidence == "explicit" else " (implied)"))  # fmt: skip
    return (f"Requests I found in your email ({_who(r.account)}, {r.examined} checked):\n" + "\n".join(lines)
            + "\n\nThese are suggestions only: I haven't created any tasks or reminders. Say “add a task …” if you want one.")


def thread(t, today: date, summary: str | None = None) -> str:
    who_last = "you" if t.latest_from_me else (t.latest.sender.name or t.latest.sender.email if t.latest else "?")
    head = (f"“{t.subject}” — {t.message_count} message(s); latest from {who_last}"
            + (f" ({_when(t.latest.date, today)})" if t.latest else "") + f" [{_who(t.account)}]")  # fmt: skip
    body = summary or "\n".join(
        f"• {'You' if m.from_me else m.sender.name or m.sender.email} ({_when(m.date, today)}): {m.summary or '(no text)'}"
        for m in t.messages[-6:]
    )
    status = {"WAITING FOR RESPONSE": "You're waiting for their reply.", "NEEDS REPLY": "It looks like you need to reply.",
              "ACTION REQUIRED": "It asks you to do something.", "URGENT": "It looks urgent."}.get(t.category, "")  # fmt: skip
    why = f" ({t.reasons[0]})" if t.reasons and status else ""
    items = "".join(f"\n• Action: {i.action}" + (f" — {i.deadline.phrase}" if i.deadline else "") for i in t.action_items[:5])
    return f"{head}\n{body}\n{status}{why}{items}\n{t.link}".strip()


def not_found(what: str, acc) -> str:
    return f"I couldn't find {what} in {_who(acc)}."


def unavailable(acc_label: str | None, exc) -> str:
    which = f"your {acc_label} Gmail" if acc_label else "your Gmail"
    return f"I couldn't retrieve {which}: {exc} I haven't guessed what's in it."


def ask_alias(role: str) -> str:
    return (f"Who is your {role}? Tell me their email address (or set ALIS_EMAIL_ALIASES, e.g. "
            f'{{"{role}": "name@company.com"}}) and I\'ll search for emails from them. I won\'t guess.')  # fmt: skip
