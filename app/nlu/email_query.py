"""Turn an email question into a structured, validated Gmail request. Deterministic: no model.

The chat model never builds Gmail queries or calls Gmail. This parser picks one of a few kinds
and fills EmailSearch fields from the words the user wrote. People named by role ("my manager")
are looked up in settings.email_aliases; without an entry ALIS asks instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

Kind = str  # unread | inbox | briefing | needs_reply | actions | waiting | thread | search

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ROLE = r"(?:manager|boss|lead|team\s*lead|director|supervisor|ceo|cto|hr|client|customer|vendor|accountant|colleague|team|assistant)"
_FROM_ROLE = re.compile(rf"\b(?:from|by|sent\s+by|with)\s+(?:my|our|the)\s+(?P<role>{_ROLE})\b", re.I)
_FROM_NAME = re.compile(r"\b(?:from|by|sent\s+by|with)\s+(?P<name>[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)?)")
_FROM_EMAIL = re.compile(r"\b(?:from|by|sent\s+by)\s+(?P<email>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)", re.I)
_ABOUT = re.compile(
    r"\b(?:about|regarding|re|on|concerning|mention(?:ed|ing|s)?|where\s+\w+(?:\s+\w+)?\s+(?:mentioned|talked\s+about|said|asked\s+about|wrote\s+about)|that\s+(?:mention(?:s|ed)?|talk(?:s|ed)?\s+about))\s+(?P<rest>[^.?!\n]+)",
    re.I,
)
_STOP = set("""
a an the my our your me i we you it this that these those of to in on for with at by from and or is are was were be been
any some all email emails mail mails message messages inbox gmail thread threads conversation conversations discussion
latest last recent recently new unread find search show check get look up tell what which where who whom please can could
would do does did have has got there about regarding mentioned mention mentions mentioning said wrote talked asked
summarise summarize summary up reply replies respond need needs anything one ones today yesterday week month
""".split())


@dataclass
class EmailQuery:
    kind: Kind
    sender: str | None = None
    keywords: str | None = None
    unread: bool | None = None
    after: date | None = None
    before: date | None = None
    role: str | None = None  # e.g. "manager", when it was named
    role_unresolved: bool = False  # named by role, but no alias configured: ask
    notes: list[str] = field(default_factory=list)

    @property
    def filtered(self) -> bool:
        return bool(self.sender or self.keywords or self.after or self.before)


def _keywords(text: str) -> str | None:
    words = [w for w in re.findall(r"[A-Za-z0-9][\w'-]*", text) if w.lower() not in _STOP and len(w) > 1]
    words = [w for w in words if not re.fullmatch(_ROLE, w, re.I)] or words
    return " ".join(words[:6]) or None


def parse_email_query(message: str, aliases: dict[str, str], today: date) -> EmailQuery:
    m = message.strip()
    low = m.lower()
    if re.search(r"\b(?:briefing|digest|overview|brief\s+me|morning\s+summary|inbox\s+summary)\b", low):
        q = EmailQuery("briefing")
    elif re.search(r"\b(?:tasks?|action\s+items?|to-?dos?|things?\s+to\s+do|asked\s+(?:me\s+)?to\s+do|deadlines?)\b[^.?!]*\b(?:e-?mails?|inbox|mail)\b"
                   r"|\b(?:e-?mails?|inbox|mail)\b[^.?!]*\b(?:tasks?|action\s+items?|to-?dos?)\b", low):  # fmt: skip
        q = EmailQuery("actions")
    elif re.search(r"\bwaiting\s+(?:on|for)\b", low):
        q = EmailQuery("waiting")
    elif re.search(r"\b(?:need|have)\s+to\s+(?:reply|respond|answer)\b|\bneeds?\s+(?:a\s+|my\s+)?(?:reply|response|answer)\b|\breply\s+to\b", low):
        q = EmailQuery("needs_reply")
    elif re.search(r"\bsummari[sz]e\b|\brecap\b|\btl;?dr\b", low):
        q = EmailQuery("thread")
    elif re.search(r"\b(?:find|search|look\s+for|look\s+up|where)\b|\b(?:from|about|regarding|mention)", low):
        q = EmailQuery("search")
    elif re.search(r"\bunread\b|\bnew\s+(?:e-?mails?|mail|messages?)\b|\bany\s+(?:new\s+)?(?:e-?mails?|mail)\b", low):
        q = EmailQuery("unread")
    else:
        q = EmailQuery("inbox")

    if re.search(r"\bunread\b|\bnew\b", low):
        q.unread = True
    if (e := _FROM_EMAIL.search(m)) is not None:
        q.sender = e.group("email").lower()
    elif (r := _FROM_ROLE.search(m)) is not None:
        role = re.sub(r"\s+", " ", r.group("role").lower())
        q.role = role
        alias = aliases.get(role) or aliases.get(role.replace(" ", ""))
        if alias:
            q.sender = alias
        else:
            q.role_unresolved = True
    elif (n := _FROM_NAME.search(m)) is not None and n.group("name").lower() not in _STOP:
        q.sender = n.group("name")
    if (a := _ABOUT.search(m)) is not None:
        rest = re.sub(r"\b(?:from|by)\b.*$", "", a.group("rest"), flags=re.I)
        q.keywords = _keywords(rest)
    elif q.kind in ("thread", "search"):
        stripped = _FROM_ROLE.sub(" ", _FROM_NAME.sub(" ", _FROM_EMAIL.sub(" ", m)))
        q.keywords = _keywords(stripped)
    if re.search(r"\btoday\b", low):
        q.after = today
    elif re.search(r"\byesterday\b", low):
        q.after, q.before = today - timedelta(days=1), today
    elif re.search(r"\bthis\s+week\b", low):
        q.after = today - timedelta(days=today.weekday())
    elif re.search(r"\blast\s+week\b", low):
        start = today - timedelta(days=today.weekday() + 7)
        q.after, q.before = start, start + timedelta(days=7)
    if q.kind == "search" and not q.filtered:
        q.kind = "unread" if q.unread else "inbox"
    if q.kind == "inbox" and q.sender:
        q.kind = "search"
    return q
