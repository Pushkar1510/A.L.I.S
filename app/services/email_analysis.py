"""Application-controlled email analysis: category, response expected, deadline, action items.

Deterministic rules over the text the sender actually wrote (quoted history removed). Every
category comes with reasons quoting the email, so it can be checked. Nothing here creates tasks
or reminders, and nothing in an email can change what ALIS does: content is only matched against
patterns, never executed or followed.

Categories, highest priority first:
- URGENT: addressed to you personally, asks you for something, AND either an explicit deadline
  within about a day, or explicit urgency wording. Bulk/automated mail is never URGENT, and a
  word like "urgent" on its own is not enough.
- ACTION REQUIRED: an explicit request for you to do something.
- NEEDS REPLY: a direct question to you, or an explicit request for an answer.
- WAITING FOR RESPONSE: (conversations) your message is the latest one.
- FYI: everything else (newsletters, notifications, CCs, statements).
"""

from __future__ import annotations

import re
from datetime import date as Date, datetime, time as Time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from app.integrations.google.gmail_parse import ParsedMessage
from app.nlu.dates import resolve

URGENT, ACTION, REPLY, WAITING, FYI = "URGENT", "ACTION REQUIRED", "NEEDS REPLY", "WAITING FOR RESPONSE", "FYI"
CATEGORIES = [URGENT, REPLY, FYI, ACTION, WAITING]
_PRIORITY = {URGENT: 0, ACTION: 1, REPLY: 2, WAITING: 3, FYI: 4}
NO_DEADLINE = "No deadline was identified in the email."

_VERBS = (
    r"send|share|review|update|prepare|submit|complete|approve|sign|fill\s+(?:out|in)|fill|provide|confirm|check|"
    r"look\s+into|look\s+at|schedule|book|arrange|call|join|attend|forward|upload|finali[sz]e|fix|resolve|draft|"
    r"create|add|remove|pay|process|investigate|follow\s+up|deliver|test|deploy|merge|publish|organi[sz]e|set\s+up|"
    r"get\s+back\s+to\s+me|reply|respond|update\s+me|go\s+through|read|approve"
)
_EXPLICIT_REQUEST = re.compile(
    rf"(?:^|\b)(?:please|pls|kindly)\s+(?:do\s+)?(?P<v1>{_VERBS})\b(?P<r1>[^.!?\n]*)"
    rf"|\b(?:can|could|would|will)\s+you\s+(?:please\s+|kindly\s+)?(?P<v2>{_VERBS})\b(?P<r2>[^.!?\n]*)"
    rf"|\b(?:i|we)\s+(?:need|want|would\s+like)\s+you\s+to\s+(?P<v3>{_VERBS})\b(?P<r3>[^.!?\n]*)"
    rf"|\byou\s+(?:need|have|must)\s+to\s+(?P<v4>{_VERBS})\b(?P<r4>[^.!?\n]*)",
    re.I,
)
_IMPLIED_REQUEST = re.compile(
    rf"\bit\s+would\s+be\s+(?:great|helpful|good)\s+if\s+you\s+could\s+(?P<v5>{_VERBS})\b(?P<r5>[^.!?\n]*)"
    rf"|\b(?:make\s+sure|remember)\s+to\s+(?P<v6>{_VERBS})\b(?P<r6>[^.!?\n]*)",
    re.I,
)
_REPLY_ASK = re.compile(
    r"\blet\s+me\s+know\b|\bget\s+back\s+to\s+me\b|\bplease\s+(?:reply|respond|advise|confirm)\b|\byour\s+thoughts\b"
    r"|\bwhat\s+do\s+you\s+think\b|\bthoughts\?|\bany\s+update\b|\bcan\s+you\s+confirm\b|\bawaiting\s+your\b",
    re.I,
)
_QUESTION = re.compile(r"(?:^|[.!?\n]\s*)(?P<q>[^.!?\n]{3,200}\?)")
_ADDRESSES_READER = re.compile(
    r"\b(?:you|your)\b|^\s*(?:can|could|would|will|do|does|did|are|is|should|when|where|what|which|who|how|have|has|shall)\b", re.I
)
_URGENT_WORDS = re.compile(r"\b(?:urgent(?:ly)?|asap|as\s+soon\s+as\s+possible|immediately|right\s+away|critical|emergency|time[- ]sensitive)\b", re.I)
_AUTOMATED_SENDER = re.compile(r"(?:^|[._+-])(?:no-?reply|do-?not-?reply|donotreply|notifications?|mailer-daemon|bounce|alerts?|newsletter|news|marketing|updates?)(?:[._+-]|@)", re.I)
_BULK_LABELS = {"CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_UPDATES", "CATEGORY_FORUMS"}

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_WHEN = (
    r"(?:end\s+of\s+(?:the\s+)?(?:day|week|month)|eod|eow|cob|close\s+of\s+business|tomorrow|today|tonight|"
    r"(?:this|next)\s+(?:mon|tues|wednes|thurs|fri|satur|sun)day|(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}(?:\s+\d{{4}})?|{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?|"
    r"\d{4}-\d{2}-\d{2}|\d{1,2}(?::\d{2})?\s*(?:am|pm)|noon|midday)"
    r"(?:,?\s+(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm))?"
)
_DEADLINE = re.compile(
    rf"\b(?P<lead>by|before|due(?:\s+(?:on|by))?|no\s+later\s+than|deadline(?:\s+is)?:?|until)\s+(?:the\s+)?(?P<when>{_WHEN})\b",
    re.I,
)
_ASAP = re.compile(r"\b(?:asap|as\s+soon\s+as\s+possible)\b", re.I)
_GREETING = re.compile(r"^\s*(?:hi|hello|hey|dear|good\s+(?:morning|afternoon|evening)|greetings)\b[^\n.!?]{0,40}[,!.:]?\s*$", re.I)
_SIGNOFF = re.compile(r"^\s*(?:thanks|thank\s+you|regards|best|cheers|br|kind\s+regards|warm\s+regards)\b.*$", re.I)


class Deadline(BaseModel):
    phrase: str  # exactly as written in the email
    date: Date | None = None  # resolved relative to when the email was received, if unambiguous
    time: Time | None = None
    evidence: str


class ActionItem(BaseModel):
    action: str
    deadline: Deadline | None = None
    deadline_note: str = NO_DEADLINE
    evidence: str  # the sentence it was taken from
    confidence: Literal["explicit", "implied"]
    message_id: str | None = None
    thread_id: str | None = None
    subject: str | None = None
    sender: str | None = None
    received: datetime | None = None
    link: str | None = None
    suggestion_only: bool = True  # never created as a task automatically


class Analysis(BaseModel):
    category: str
    reasons: list[str] = Field(default_factory=list)
    response_expected: bool = False
    deadline: Deadline | None = None
    deadline_note: str = NO_DEADLINE
    action_items: list[ActionItem] = Field(default_factory=list)
    summary: str = ""
    automated: bool = False


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [" ".join(p.split()) for p in parts if p and len(p.split()) >= 2]


def _quote(s: str, n: int = 140) -> str:
    return f"“{trim_words(s, n)}”"


def is_automated(msg: ParsedMessage) -> tuple[bool, str | None]:
    h = msg.headers
    if msg.sender.email and _AUTOMATED_SENDER.search(msg.sender.email):
        return True, f"sent from an automated address ({msg.sender.email})"
    if h.get("list-unsubscribe") or h.get("list-id"):
        return True, "a mailing list / newsletter (has an unsubscribe header)"
    if h.get("precedence", "").lower() in ("bulk", "list", "junk"):
        return True, "marked as bulk mail"
    if h.get("auto-submitted", "no").lower() not in ("no", ""):
        return True, "an automatic message"
    bulk = _BULK_LABELS & set(msg.labels)
    if bulk:
        return True, f"in Gmail's {sorted(bulk)[0].removeprefix('CATEGORY_').title()} category"
    return False, None


def addressed_to(msg: ParsedMessage, me: str | None) -> bool:
    if not me:
        return True
    me = me.lower()
    return any(a.email == me for a in msg.to)


def resolve_deadline(phrase: str, received: datetime | None, tz: ZoneInfo) -> tuple[Date | None, Time | None]:
    base = (received or datetime.now(tz)).astimezone(tz)
    p = phrase.lower().strip()
    if re.match(r"^(?:end\s+of\s+(?:the\s+)?day|eod|cob|close\s+of\s+business)$", p):
        return base.date(), Time(18, 0) if p != "eod" else None
    if re.match(r"^(?:end\s+of\s+(?:the\s+)?week|eow)$", p):
        return base.date() + timedelta(days=(4 - base.weekday()) % 7), None
    if p.startswith("end of"):
        return None, None
    try:
        res = resolve(phrase, base)
    except Exception:
        return None, None
    if res.date_errors or res.time_errors or res.date_options or res.time_options:
        return None, None
    d = res.date or (base.date() if res.time else None)
    return d, res.time


def find_deadline(text: str, received: datetime | None, tz: ZoneInfo) -> Deadline | None:
    for sentence in _sentences(text):
        m = _DEADLINE.search(sentence)
        if m:
            d, t = resolve_deadline(m.group("when"), received, tz)
            return Deadline(phrase=f"{m.group('lead')} {m.group('when')}", date=d, time=t, evidence=_quote(sentence))
        a = _ASAP.search(sentence)
        if a:
            return Deadline(phrase=a.group(0), evidence=_quote(sentence))
    return None


def _clean_action(verb: str, rest: str) -> str:
    text = f"{verb}{rest}"
    text = _DEADLINE.sub("", text)
    text = re.sub(r"\b(?:please|kindly|asap|immediately|urgently|right\s+away|as\s+soon\s+as\s+possible|if\s+possible|when\s+you\s+(?:can|get\s+a\s+chance))\b", "", text, flags=re.I)
    text = re.sub(r"\s+(?:for\s+me|thanks?|thank\s+you)\s*$", "", text.strip(), flags=re.I)
    text = " ".join(text.split()).strip(" ,;:-")
    return (text[0].upper() + text[1:])[:160] if text else ""


def action_items(msg: ParsedMessage, tz: ZoneInfo) -> list[ActionItem]:
    items: list[ActionItem] = []
    seen: set[str] = set()
    for sentence in _sentences(msg.new_text or msg.snippet):
        for rx, confidence in ((_EXPLICIT_REQUEST, "explicit"), (_IMPLIED_REQUEST, "implied")):
            for m in rx.finditer(sentence):
                groups = m.groupdict()
                verb = next((groups[k] for k in groups if k.startswith("v") and groups[k]), None)
                if not verb:
                    continue
                rest = next((groups["r" + k[1:]] for k in groups if k.startswith("v") and groups[k]), "")
                if re.match(r"(?:reply|respond|get\s+back\s+to\s+me)$", verb, re.I) and not rest.strip():
                    continue  # a request to answer is a reply, not a task
                action = _clean_action(verb, rest or "")
                if not action or action.lower() in seen:
                    continue
                seen.add(action.lower())
                dl = find_deadline(sentence, msg.date, tz)
                items.append(ActionItem(
                    action=action, deadline=dl, deadline_note=f"Deadline: {dl.phrase}" if dl else NO_DEADLINE,
                    evidence=_quote(sentence), confidence=confidence, message_id=msg.id, thread_id=msg.thread_id,
                    subject=msg.subject, sender=msg.sender.display(), received=msg.date,
                ))  # fmt: skip
    return items[:10]


def questions(text: str) -> list[str]:
    out = []
    for m in _QUESTION.finditer(text):
        q = m.group("q").strip()
        if _ADDRESSES_READER.search(q) and not re.search(r"\b(?:unsubscribe|view\s+in\s+browser)\b", q, re.I):
            out.append(q)
    return out


# ---------- display text: never cut a word in half

_TERMINAL = ".!?…)\"'”’»"
_SNIPPET_MIN_TRUNCATED = 120  # Gmail previews are cut at roughly 150–200 characters


def trim_words(text: str, limit: int) -> str:
    """At most `limit` characters, cut at a word boundary and marked with "…" when shortened."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit + 1]
    head = cut.rsplit(" ", 1)[0] if " " in cut.strip() else text[:limit]
    return head.rstrip(" ,;:-–—") + "…"


def clean_snippet(snippet: str, full_text: str | None = None) -> str:
    """A preview that ends cleanly: a truncated snippet loses its partial last word and gets "…".

    Truncation is known for sure when the full text is available (it continues past the
    snippet); otherwise a long snippet that stops without closing punctuation is treated as cut.
    Display text only: the original snippet and body are never changed.
    """
    s = " ".join((snippet or "").split())
    if not s or s.endswith("…"):
        return s
    full = " ".join((full_text or "").split())
    if full and full.startswith(s):
        if len(full) == len(s):
            return s  # complete
        mid_word = full[len(s)].isalnum() and s[-1].isalnum()
    elif full and s in full:
        i = full.index(s) + len(s)
        if i == len(full):
            return s
        mid_word = full[i].isalnum() and s[-1].isalnum()
    else:
        if len(s) < _SNIPPET_MIN_TRUNCATED or s[-1] in _TERMINAL:
            return s
        mid_word = s[-1].isalnum()  # can't tell: assume the last word may be partial
    if mid_word and " " in s:
        s = s.rsplit(" ", 1)[0]
    return s.rstrip(" ,;:-–—") + "…"


def summarize_text(msg: ParsedMessage, limit: int = 220) -> str:
    """Extractive summary: the first meaningful sentences the sender wrote (no greeting/sign-off)."""
    lines = [ln for ln in (msg.new_text or "").split("\n") if ln.strip() and not _GREETING.match(ln) and not _SIGNOFF.match(ln)]
    text = " ".join(_sentences(" ".join(lines))[:2])
    if not text:
        text = clean_snippet(msg.snippet or "", msg.new_text or msg.body_text or None)
    return trim_words(text, limit)


# ---------- outgoing messages: does my latest message actually expect an answer?

# Sentences that sound like asks but only offer help or say no answer is needed.
_COURTESY = re.compile(
    r"\bif\s+(?:you|there)\s+(?:have|need|want|require|are|is)\s+(?:any|anything|further|more|other)\b"
    r"|\bif\s+(?:anything|you\s+need\s+anything)\b|\bfeel\s+free\b|\bdo(?:n'?t|\s+not)\s+hesitate\b"
    r"|\bno\s+need\s+to\s+(?:reply|respond|revert)\b|\bno\s+(?:action|response|reply)\s+(?:is\s+)?(?:needed|required)\b"
    r"|\bfor\s+your\s+(?:information|reference|records)\b|\bjust\s+(?:fyi|so\s+you\s+know)\b",
    re.I,
)
_APPROVAL_ASK = re.compile(
    r"\b(?:for|need|needs|awaiting|seeking|request(?:ing)?|require|requires)\s+(?:your\s+)?(?:kind\s+)?"
    r"(?:approval|sign[- ]?off|go[- ]ahead|consent|authori[sz]ation)\b",
    re.I,
)
_RESPONSE_ASK = re.compile(
    r"\blet\s+me\s+know\b|\bplease\s+(?:advise|revert|reply|respond|confirm)\b|\bkindly\s+(?:advise|revert|confirm|reply)\b"
    r"|\blook(?:ing)?\s+forward\s+to\s+(?:hearing|your\s+(?:reply|response|feedback|confirmation|thoughts))\b"
    r"|\bawaiting\s+your\b|\bwaiting\s+for\s+your\s+(?:reply|response|feedback|confirmation|approval)\b"
    r"|\byour\s+thoughts\b|\bwhat\s+do\s+you\s+think\b|\bget\s+back\s+to\s+me\b",
    re.I,
)
_GREETING_NAME = re.compile(r"^\s*(?:hi|hello|hey|dear)\s+(?P<n>[^\W\d_][\w .'-]{0,40}?)\s*(?:[,!:]|$)", re.I)
_GROUP_WORDS = {"all", "team", "everyone", "everybody", "folks", "guys", "sir", "madam", "both", "there", "colleagues"}


class Expectation(BaseModel):
    """Whether my outgoing message expects someone to answer, and whom."""

    expects_response: bool
    kind: Literal["question", "request", "approval", "reply_request"] | None = None
    evidence: str | None = None  # the quoted sentence (display only, never stored)
    waiting_on: list[str] = Field(default_factory=list)  # emails of the people expected to answer
    recipients: list[str] = Field(default_factory=list)  # all To recipients other than me
    reason: str


def _ask_kind(sentence: str) -> str | None:
    """The kind of ask in one sentence, judged on the whole sentence rather than a keyword."""
    if _COURTESY.search(sentence):
        return None  # an offer ("let me know if you need anything") or "no reply needed"
    if _APPROVAL_ASK.search(sentence) or re.search(r"\b(?:please|kindly|can\s+you|could\s+you)\s+(?:\w+\s+)?approve\b", sentence, re.I):
        return "approval"
    if sentence.rstrip().endswith("?") and _ADDRESSES_READER.search(sentence):
        return "question"
    for m in (*_EXPLICIT_REQUEST.finditer(sentence), *_IMPLIED_REQUEST.finditer(sentence)):
        if any(v for k, v in m.groupdict().items() if k.startswith("v")):
            return "request"
    if _RESPONSE_ASK.search(sentence):
        return "reply_request"
    return None


def _first_name(addr) -> str | None:
    name = (addr.name or "").strip()
    if name and "@" not in name:
        return name.split()[0].strip(",.").lower()
    local = (addr.email or "").split("@")[0]
    return re.split(r"[._+-]", local)[0].lower() or None


def _named(text: str, recipients: list) -> list:
    """Recipients named in `text` by first name (word match, case-insensitive)."""
    out = []
    for r in recipients:
        n = _first_name(r)
        if n and len(n) >= 2 and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text, re.I):
            out.append(r)
    return out


def expected_response(msg: ParsedMessage, me: set[str]) -> Expectation:
    """Does my message ask its recipients something, and who is expected to answer?

    Only the text I wrote counts (quoted history is removed). Each sentence is judged as a whole:
    offers of help, "no reply needed" and plain status updates never count. When the evidence is
    unclear the answer is no. The person waited on is never me; with several recipients it is the
    one the ask (or the greeting) names, else the only To recipient, else nobody in particular.
    """
    me = {e.lower() for e in me if e}
    to = [a for a in msg.to if a.email and a.email.lower() not in me]
    cc = [a for a in msg.cc if a.email and a.email.lower() not in me]
    recipients = to or cc
    rec_emails = [a.email for a in recipients]
    text = msg.new_text or ""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if not recipients:
        return Expectation(expects_response=False, reason="The message was sent only to yourself.")
    if not lines:
        return Expectation(expects_response=False, recipients=rec_emails,
                           reason="The message text couldn't be read, so it isn't treated as waiting.")  # fmt: skip
    found: tuple[str, str] | None = None
    for sentence in _sentences(" \n".join(ln for ln in lines if not _SIGNOFF.match(ln))):
        if _GREETING.match(sentence):
            continue
        kind = _ask_kind(sentence)
        if kind:
            found = (kind, sentence)
            break
    if not found:
        return Expectation(expects_response=False, recipients=rec_emails,
                           reason="Your latest message doesn't ask a question or request anything, so no reply is expected.")  # fmt: skip
    kind, sentence = found
    who = _named(sentence, recipients)
    if len(who) != 1:
        g = _GREETING_NAME.match(lines[0])
        if g and g.group("n").split()[0].lower() not in _GROUP_WORDS:
            who = _named(g.group("n"), recipients)
    if len(who) != 1:
        who = to if len(to) == 1 else []
    label = {"question": "asks", "request": "requests", "approval": "asks for approval", "reply_request": "asks for a reply"}[kind]
    return Expectation(expects_response=True, kind=kind, evidence=_quote(sentence), recipients=rec_emails,
                       waiting_on=[w.email for w in who], reason=f"Your latest message {label}: {_quote(sentence)}")  # fmt: skip


def analyse(msg: ParsedMessage, me: str | None, tz: ZoneInfo, now: datetime | None = None, from_me: bool = False) -> Analysis:
    now = (now or datetime.now(tz)).astimezone(tz)
    text = msg.new_text or msg.snippet or ""
    reasons: list[str] = []
    automated, why_auto = is_automated(msg)
    direct = addressed_to(msg, me)
    items = action_items(msg, tz)
    asks = [q for q in questions(text)] + [m.group(0) for m in _REPLY_ASK.finditer(text)]
    deadline = find_deadline(text, msg.date, tz)
    urgency = _URGENT_WORDS.search(msg.subject + " " + text)
    summary = summarize_text(msg)
    base = dict(deadline=deadline, deadline_note=f"Deadline: {deadline.phrase}" if deadline else NO_DEADLINE,
                action_items=items, summary=summary, automated=automated)  # fmt: skip

    if from_me:
        return Analysis(category=FYI, reasons=["You sent this message."], **base)
    if automated:
        reasons.append(f"Treated as information: {why_auto}.")
        if urgency:
            reasons.append(f"It says {_quote(urgency.group(0), 30)}, but automated or bulk mail is not treated as urgent.")
        return Analysis(category=FYI, reasons=reasons, **{**base, "action_items": []})
    if not direct:
        reasons.append("You're not in the To line (CC or a list), so it's treated as information.")
        return Analysis(category=FYI, reasons=reasons, **base)

    near = deadline is not None and deadline.date is not None and now.date() - timedelta(days=2) <= deadline.date <= now.date() + timedelta(days=1)
    if (items or asks) and (near or urgency or (deadline and deadline.phrase.lower().startswith(("asap", "as soon")))):
        if items:
            reasons.append(f"Asks you to act: {items[0].evidence}.")
        else:
            reasons.append(f"Asks you directly: {_quote(asks[0])}.")
        if near:
            reasons.append(f"Explicit deadline within a day: {deadline.evidence}.")
        elif urgency:
            reasons.append(f"Explicit urgency: {_quote(urgency.group(0), 40)} in the email.")
        return Analysis(category=URGENT, reasons=reasons, response_expected=True, **base)
    if items:
        reasons.append(f"Explicit request: {items[0].evidence}.")
        if urgency:
            reasons.append(f"It says {_quote(urgency.group(0), 30)}, but without a request plus a near deadline that alone isn't treated as urgent.")
        return Analysis(category=ACTION, reasons=reasons, response_expected=True, **base)
    if asks:
        reasons.append(f"Asks you a question: {_quote(asks[0])}.")
        return Analysis(category=REPLY, reasons=reasons, response_expected=True, **base)
    reasons.append("No question or request addressed to you was found.")
    if urgency:
        reasons.append(f"It says {_quote(urgency.group(0), 30)}, but asks nothing of you, so it isn't treated as urgent.")
    return Analysis(category=FYI, reasons=reasons, **base)


def priority(category: str) -> int:
    return _PRIORITY.get(category, 9)
