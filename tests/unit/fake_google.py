"""A fake Google (OAuth with incremental scopes + Calendar v3 + Gmail v1 reads, and Gmail drafts) on httpx.MockTransport. No network, no real credentials.

Phase 9.1: drafts can be created, read, updated and sent (which removes the draft and puts the
message in SENT, like Gmail). `send_faults` injects failures; nothing ever leaves the process.

It checks what a real server would: PKCE (S256), client credentials, bearer tokens (each
token belongs to exactly one account), expiry, revoked refresh tokens. It records every
request so tests can assert that nothing but reads was sent.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx

CLIENT_ID = "test-client.apps.googleusercontent.com"
CLIENT_SECRET = "test-secret-do-not-use"
READONLY = "https://www.googleapis.com/auth/calendar.readonly"
GMAIL = "https://www.googleapis.com/auth/gmail.readonly"
COMPOSE = "https://www.googleapis.com/auth/gmail.compose"
KNOWN_SCOPES = {READONLY, GMAIL, COMPOSE}


class FakeGoogle:
    def __init__(self, clock) -> None:
        self.clock = clock
        self.calendars: dict[str, dict] = {}  # email -> {"timeZone": ..., "events": [...]}
        self.codes: dict[str, tuple[str, str]] = {}  # code -> (email, challenge)
        self.access: dict[str, tuple[str, datetime]] = {}  # token -> (email, expires)
        self.refresh_tokens: dict[str, str] = {}  # token -> email
        self.revoked: list[str] = []
        self.requests: list[tuple[str, str]] = []
        self.queries: list[str] = []
        self.fail_calendar: dict[str, httpx.Response] = {}  # email -> response to return
        self.freebusy_errors: dict[str, list] = {}
        self.granted_scope: str | None = None  # set to force the scope string Google reports
        self.grants: dict[str, set[str]] = {}  # email -> scopes the user has granted ALIS
        self.deny: set[str] = set()  # scopes the user unticks on the consent screen
        self.token_scopes: dict[str, set[str]] = {}  # access token -> scopes
        self.auth_params: list[dict] = []  # every consent-screen URL's parameters
        self.mailboxes: dict[str, list[dict]] = {}  # email -> Gmail messages (format=full)
        self.gmail_queries: list[dict] = []
        self.fail_gmail: dict[str, httpx.Response] = {}
        self.network_down = False
        self.n = 0
        self.drafts: dict[str, dict[str, dict]] = {}  # email -> draft id -> {"id", "message": {...raw}}
        self.sent: list[dict] = []  # every message really "sent": {"email", "draft_id", "message_id"}
        # Consumed one per drafts.send call: "timeout_after" (sent, then the answer is lost),
        # "500_after" (sent, then 500), "timeout_before" (connection never made), "400", "403", "404".
        self.send_faults: list[str] = []
        # Like real Gmail (seen on a live mailbox): a draft's client-supplied Message-ID is replaced
        # with a Gmail-generated one on every create and update. Off only for tests that need otherwise.
        self.assign_message_ids = True
        self.assigned_message_id = None  # optional override: callable(n) -> header value (e.g. malformed)

    # ---------- setup helpers

    def add_calendar(self, email: str, tz: str = "Asia/Kolkata", events: list[dict] | None = None) -> None:
        self.calendars[email] = {"timeZone": tz, "events": list(events or [])}

    def authorize(self, auth_url: str, email: str) -> tuple[str, str]:
        """What the user's browser + Google consent screen do: returns (state, code)."""
        q = {k: v[0] for k, v in parse_qs(urlsplit(auth_url).query).items()}
        assert q["client_id"] == CLIENT_ID and q["code_challenge_method"] == "S256"
        requested = set(q["scope"].split())
        assert requested and requested <= KNOWN_SCOPES, q["scope"]  # never gmail.modify, mail.google.com or calendar writes
        self.auth_params.append(q)
        granted = requested - self.deny
        if q.get("include_granted_scopes") == "true":
            granted |= self.grants.get(email, set())
        self.grants[email] = granted
        self.n += 1
        code = f"code-{self.n}"
        self.codes[code] = (email, q["code_challenge"])
        return q["state"], code

    def expire_all(self) -> None:
        for t, (e, _) in list(self.access.items()):
            self.access[t] = (e, self.clock() - timedelta(seconds=1))

    def revoke_grant(self, email: str) -> None:
        for t, e in list(self.refresh_tokens.items()):
            if e == email:
                del self.refresh_tokens[t]
        self.grants.pop(email, None)

    def add_mailbox(self, email: str, messages: list[dict] | None = None) -> None:
        self.mailboxes[email] = list(messages or [])

    def writes(self) -> list[tuple[str, str]]:
        """Every request to a Google data API that wasn't a GET (OAuth endpoints excluded)."""
        return [(m, u) for m, u in self.requests if m != "GET" and not u.startswith("oauth2.") and "freeBusy" not in u]

    # ---------- transport

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.requests.append((req.method, req.url.host + req.url.path))
        if "q" in req.url.params:
            self.queries.append(req.url.params["q"])  # what searches looked for (e.g. reconciliation)
        if self.network_down:
            raise httpx.ConnectError("network down", request=req)
        host, path = req.url.host, req.url.path
        if host == "oauth2.googleapis.com" and path == "/token":
            return self._token(dict((k, v[0]) for k, v in parse_qs(req.content.decode()).items()))
        if host == "oauth2.googleapis.com" and path == "/revoke":
            tok = parse_qs(req.content.decode())["token"][0]
            self.revoked.append(tok)
            self.refresh_tokens.pop(tok, None)
            self.access.pop(tok, None)
            return httpx.Response(200, json={})
        if host == "www.googleapis.com" and path.startswith("/calendar/v3/"):
            return self._calendar(req, path.removeprefix("/calendar/v3"))
        if host == "gmail.googleapis.com" and path.startswith("/gmail/v1/"):
            return self._gmail(req, path.removeprefix("/gmail/v1"))
        return httpx.Response(404, json={"error": "not found"})

    def _token(self, f: dict) -> httpx.Response:
        if f.get("client_id") != CLIENT_ID or f.get("client_secret") != CLIENT_SECRET:
            return httpx.Response(401, json={"error": "invalid_client"})
        if f["grant_type"] == "authorization_code":
            entry = self.codes.pop(f.get("code", ""), None)
            if entry is None:
                return httpx.Response(400, json={"error": "invalid_grant", "error_description": "Bad code"})
            email, challenge = entry
            calc = base64.urlsafe_b64encode(hashlib.sha256(f["code_verifier"].encode()).digest()).rstrip(b"=").decode()
            if calc != challenge:
                return httpx.Response(400, json={"error": "invalid_grant", "error_description": "PKCE mismatch"})
            self.n += 1
            rt = f"rt-{email}-{self.n}"
            self.refresh_tokens[rt] = email
            return self._issue(email, rt)
        if f["grant_type"] == "refresh_token":
            email = self.refresh_tokens.get(f.get("refresh_token", ""))
            if email is None:
                return httpx.Response(400, json={"error": "invalid_grant", "error_description": "Token has been expired or revoked."})
            return self._issue(email, None)
        return httpx.Response(400, json={"error": "unsupported_grant_type"})

    def _issue(self, email: str, refresh: str | None) -> httpx.Response:
        self.n += 1
        at = f"at-{email}-{self.n}"
        self.access[at] = (email, self.clock() + timedelta(seconds=3600))
        scopes = self.grants.get(email, {READONLY})
        self.token_scopes[at] = set(scopes)
        scope = self.granted_scope if self.granted_scope is not None else " ".join(sorted(scopes))
        body = {"access_token": at, "token_type": "Bearer", "expires_in": 3599, "scope": scope}
        if refresh:
            body["refresh_token"] = refresh
        return httpx.Response(200, json=body)

    def _who(self, req: httpx.Request) -> str | None:
        auth = req.headers.get("authorization", "")
        tok = auth.removeprefix("Bearer ")
        entry = self.access.get(tok)
        if entry is None or entry[1] <= self.clock():
            return None
        return entry[0]

    def _calendar(self, req: httpx.Request, path: str) -> httpx.Response:
        email = self._who(req)
        if email is None:
            return httpx.Response(401, json={"error": {"code": 401, "message": "Invalid Credentials", "errors": [{"reason": "authError"}]}})
        if email in self.fail_calendar:
            return self.fail_calendar[email]
        if READONLY not in self.token_scopes.get(req.headers["authorization"].removeprefix("Bearer "), {READONLY}):
            return _insufficient()
        cal = self.calendars[email]
        if req.method == "GET" and path == "/calendars/primary":
            return httpx.Response(200, json={"kind": "calendar#calendar", "id": email, "summary": email, "timeZone": cal["timeZone"]})
        if req.method == "GET" and path == "/calendars/primary/events":
            p = req.url.params
            tmin, tmax = datetime.fromisoformat(p["timeMin"]), datetime.fromisoformat(p["timeMax"])
            q = (p.get("q") or "").lower().split()
            items = [e for e in cal["events"] if _overlaps(e, tmin, tmax, cal["timeZone"])]
            if q:
                items = [e for e in items if all(w in json.dumps(e).lower() for w in q)]
            items.sort(key=lambda e: _start(e, cal["timeZone"]))
            size, offset = int(p.get("maxResults", 250)), int(p.get("pageToken") or 0)
            page = items[offset : offset + size]
            body = {"kind": "calendar#events", "timeZone": cal["timeZone"], "items": page}
            if offset + size < len(items):
                body["nextPageToken"] = str(offset + size)
            return httpx.Response(200, json=body)
        if req.method == "POST" and path == "/freeBusy":
            b = json.loads(req.content)
            tmin, tmax = datetime.fromisoformat(b["timeMin"]), datetime.fromisoformat(b["timeMax"])
            if email in self.freebusy_errors:
                return httpx.Response(200, json={"calendars": {"primary": {"errors": self.freebusy_errors[email], "busy": []}}})
            busy = []
            for e in cal["events"]:
                if e.get("transparency") == "transparent" or "date" in e["start"] or not _overlaps(e, tmin, tmax, cal["timeZone"]):
                    continue
                s, en = datetime.fromisoformat(e["start"]["dateTime"]), datetime.fromisoformat(e["end"]["dateTime"])
                busy.append({"start": max(s, tmin).astimezone(UTC).isoformat().replace("+00:00", "Z"),
                             "end": min(en, tmax).astimezone(UTC).isoformat().replace("+00:00", "Z")})
            return httpx.Response(200, json={"kind": "calendar#freeBusy", "calendars": {"primary": {"busy": busy}}})
        return httpx.Response(403, json={"error": {"code": 403, "message": "Insufficient Permission", "errors": [{"reason": "insufficientPermissions"}]}})

    # ---------- Gmail drafts (Phase 9.1)

    def _new_message_id(self) -> str:
        self.n += 1
        return f"msg{self.n:06d}"

    def _assign(self, raw: str, version: str) -> str:
        """Replace (or add) the Message-ID header the way Gmail does, stably per stored draft
        version; every other header and the body are kept byte for byte."""
        if not self.assign_message_ids:
            return raw
        value = self.assigned_message_id(self.n) if self.assigned_message_id else f"<CAgm{version}x{self.n}@mail.gmail.com>"
        return self._assign_raw(raw, value)

    @staticmethod
    def _assign_raw(raw: str, value: str | None) -> str:
        """`raw` with its Message-ID header(s) replaced by `value` (or removed, if None)."""
        data = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
        head, sep, body = data.partition(b"\r\n\r\n")
        if not sep:
            head, sep, body = data.partition(b"\n\n")
        nl = b"\r\n" if b"\r\n" in head else b"\n"
        lines, out, skip = head.split(nl), [], False
        for line in lines:
            if line[:1] in (b" ", b"\t") and skip:
                continue
            skip = line.lower().startswith(b"message-id:")
            if not skip:
                out.append(line)
        if value is not None:
            out.append(b"Message-ID: " + value.encode())
        return base64.urlsafe_b64encode(nl.join(out) + sep + body).decode().rstrip("=")

    def _draft_thread(self, email: str, thread_id: str | None, raw: str) -> str | None:
        """Gmail keeps a draft in `thread_id` only if that thread exists and the draft's
        In-Reply-To/References name one of its messages; otherwise it starts a new thread."""
        if not thread_id:
            return None
        h = _parse_raw(raw)["headers"]
        refs = set(re.findall(r"<[^<>\s]+>", h.get("In-Reply-To", "") + " " + h.get("References", "")))
        for msg in self.mailboxes.get(email, []):
            if msg["threadId"] == thread_id:
                hdrs = {x["name"].lower(): x["value"] for x in msg.get("payload", {}).get("headers", [])}
                if hdrs.get("message-id") in refs:
                    return thread_id
        return None

    def _drafts(self, req: httpx.Request, path: str, email: str) -> httpx.Response:
        box = self.drafts.setdefault(email, {})
        if req.method == "POST" and path == "/users/me/drafts":
            m = json.loads(req.content)["message"]
            self.n += 1
            did = f"r{self.n:06d}"
            mid = self._new_message_id()
            raw = self._assign(m["raw"], mid)
            tid = self._draft_thread(email, m.get("threadId"), raw) or f"t{mid}"
            box[did] = {"id": did, "message": {"id": mid, "threadId": tid, "labelIds": ["DRAFT"], "raw": raw}}
            return httpx.Response(200, json={"id": did, "message": {k: v for k, v in box[did]["message"].items() if k != "raw"}})
        if req.method == "POST" and path == "/users/me/drafts/send":
            fault = self.send_faults.pop(0) if self.send_faults else None
            if fault == "timeout_before":
                raise httpx.ConnectTimeout("connect timeout", request=req)
            if fault == "timeout_unsent":  # the request reached Google but was lost before processing
                raise httpx.ReadTimeout("read timeout", request=req)
            if fault in ("400", "403"):
                return httpx.Response(int(fault), json={"error": {"code": int(fault), "message": "refused",
                                                                  "errors": [{"reason": "failedPrecondition"}]}})  # fmt: skip
            did = json.loads(req.content)["id"]
            d = box.pop(did, None)
            if d is None or fault == "404":
                return _not_found()
            # Like Gmail (seen on a real mailbox): sending removes the draft, and the sent message gets
            # a NEW Gmail message id and a NEW Message-ID; it stays in the draft's thread, labelled
            # SENT (and INBOX when you're one of its recipients). Content and other headers are kept.
            new_id = self._new_message_id()
            mid_header = f"<CAgs{new_id}x{self.n}@mail.gmail.com>"
            raw = self._assign_raw(d["message"]["raw"], mid_header)
            parsed = _parse_raw(raw)
            h = parsed["headers"]
            mine = email.lower() in " ".join(h.get(k, "") for k in ("To", "Cc", "Bcc")).lower()
            extra = {k: h[k] for k in ("Bcc", "In-Reply-To", "References") if h.get(k)}
            sent = gmail_message(new_id, d["message"]["threadId"], h.get("From", email), h.get("To", ""),
                                 h.get("Subject", ""), parsed["body"], self.clock(),
                                 labels=("SENT", "INBOX", "UNREAD") if mine else ("SENT",), cc=h.get("Cc"),
                                 extra_headers={**extra, "Message-ID": mid_header})  # fmt: skip
            sent["raw"] = raw  # what format=raw returns for it
            self.mailboxes.setdefault(email, []).append(sent)
            self.sent.append({"email": email, "draft_id": did, "message_id": mid_header, "gmail_id": new_id,
                              "draft_message_id": d["message"]["id"], "thread_id": sent["threadId"],
                              "to": h.get("To", ""), "bcc": h.get("Bcc", ""), "subject": h.get("Subject", ""),
                              "body": parsed["body"]})  # fmt: skip
            if fault == "timeout_after":
                raise httpx.ReadTimeout("read timeout", request=req)
            if fault == "500_after":
                return httpx.Response(500, json={"error": {"code": 500, "message": "backend error", "errors": [{"reason": "backendError"}]}})
            return httpx.Response(200, json={"id": sent["id"], "threadId": sent["threadId"], "labelIds": ["SENT"]})
        did = path.rsplit("/", 1)[1]
        d = box.get(did)
        if d is None:
            return _not_found()
        if req.method == "GET":
            fmt = req.url.params.get("format", "full")
            msg = {k: v for k, v in d["message"].items() if k != "raw" or fmt == "raw"}
            return httpx.Response(200, json={"id": did, "message": msg})
        if req.method == "PUT":
            m = json.loads(req.content)["message"]
            new_id = self._new_message_id()
            raw = self._assign(m["raw"], new_id)
            # Like Gmail: without the threadId (and matching headers) the draft leaves its thread.
            tid = self._draft_thread(email, m.get("threadId"), raw) or f"t{new_id}"
            d["message"] = {**d["message"], "id": new_id, "threadId": tid, "raw": raw}  # Gmail gives an updated draft a new message id
            return httpx.Response(200, json={"id": did, "message": {k: v for k, v in d["message"].items() if k != "raw"}})
        return _insufficient()

    # ---------- Gmail (read endpoints only; anything else is 403/405 like a read-only token gets)

    def _gmail(self, req: httpx.Request, path: str) -> httpx.Response:
        email = self._who(req)
        if email is None:
            return httpx.Response(401, json={"error": {"code": 401, "message": "Invalid Credentials", "errors": [{"reason": "authError"}]}})
        scopes = self.token_scopes.get(req.headers["authorization"].removeprefix("Bearer "), set())
        if path.startswith("/users/me/drafts"):
            if COMPOSE not in scopes and not (req.method == "GET" and GMAIL in scopes):
                return _insufficient()
            return self._drafts(req, path, email)
        if GMAIL not in scopes:
            return _insufficient()
        if email in self.fail_gmail:
            return self.fail_gmail[email]
        if req.method != "GET":
            return _insufficient()
        box = self.mailboxes.get(email, [])
        p = req.url.params
        if path == "/users/me/profile":
            return httpx.Response(200, json={"emailAddress": email, "messagesTotal": len(box), "historyId": "1"})
        if path == "/users/me/messages":
            self.gmail_queries.append({k: p.get(k) for k in ("q", "maxResults", "pageToken", "includeSpamTrash")})
            items = [m for m in box if _matches(m, p.get("q") or "", self.clock())]
            items.sort(key=lambda m: int(m["internalDate"]), reverse=True)
            size, offset = int(p.get("maxResults", 100)), int(p.get("pageToken") or 0)
            page = items[offset : offset + size]
            body = {"messages": [{"id": m["id"], "threadId": m["threadId"]} for m in page], "resultSizeEstimate": len(items)}
            if offset + size < len(items):
                body["nextPageToken"] = str(offset + size)
            if not page:
                body.pop("messages")
            return httpx.Response(200, json=body)
        fmt = p.get("format", "full")
        headers = p.get_list("metadataHeaders")
        if path.startswith("/users/me/messages/"):
            m = next((m for m in box if m["id"] == path.rsplit("/", 1)[1]), None)
            if m is None:
                return httpx.Response(404, json={"error": {"code": 404, "message": "Requested entity was not found.", "errors": [{"reason": "notFound"}]}})
            return httpx.Response(200, json=_shape(m, fmt, headers))
        if path.startswith("/users/me/threads/"):
            tid = path.rsplit("/", 1)[1]
            msgs = sorted((m for m in box if m["threadId"] == tid), key=_date_key)
            if not msgs:
                return httpx.Response(404, json={"error": {"code": 404, "message": "Requested entity was not found.", "errors": [{"reason": "notFound"}]}})
            return httpx.Response(200, json={"id": tid, "messages": [_shape(m, fmt, headers) for m in msgs]})
        return _insufficient()


def _parse_raw(raw: str) -> dict:
    from email import message_from_bytes, policy

    msg = message_from_bytes(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)), policy=policy.default)
    body = ""
    for part in msg.walk():
        if part.get_content_type() == "text/plain" and not part.get_filename():
            body = part.get_content()
            break
    return {"headers": {k: str(v) for k, v in msg.items()}, "body": body}


def _not_found() -> httpx.Response:
    return httpx.Response(404, json={"error": {"code": 404, "message": "Requested entity was not found.", "errors": [{"reason": "notFound"}]}})


def _insufficient() -> httpx.Response:
    return httpx.Response(403, json={"error": {"code": 403, "message": "Request had insufficient authentication scopes.",
                                               "errors": [{"reason": "insufficientPermissions"}]}})  # fmt: skip


def _header(m: dict, name: str) -> str:
    return next((h["value"] for h in m["payload"].get("headers", []) if h["name"].lower() == name.lower()), "")


def _text_of(part: dict) -> str:
    out = ""
    data = (part.get("body") or {}).get("data")
    if data and not part.get("filename"):
        out += base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", "replace")
    for sub in part.get("parts") or []:
        out += " " + _text_of(sub)
    return out


def _matches(m: dict, q: str, now: datetime) -> bool:
    import re

    labels = set(m.get("labelIds", []))
    when = datetime.fromtimestamp(int(m["internalDate"]) / 1000, UTC)
    for neg, op, val in re.findall(r'(-?)(?:(\w+):)?("[^"]*"|[^\s()]+)', q.replace("(", " ").replace(")", " ")):
        val = val.strip('"').lower()
        if op == "in":
            ok = {"inbox": "INBOX" in labels, "sent": "SENT" in labels, "spam": "SPAM" in labels, "trash": "TRASH" in labels}.get(val, True)
        elif op == "is":
            ok = {"unread": "UNREAD" in labels, "read": "UNREAD" not in labels}.get(val, True)
        elif op in ("from", "to", "subject"):
            ok = val in _header(m, op).lower()
        elif op == "rfc822msgid":
            ok = _header(m, "Message-ID").strip().strip("<>").lower() == val.strip("<>")
        elif op == "has":
            ok = val != "attachment" or "filename" in json.dumps(m["payload"]) and bool(re.search(r'"filename": "[^"]+"', json.dumps(m["payload"])))
        elif op == "newer_than":
            ok = when >= now - timedelta(days=int(val.rstrip("d")))
        elif op in ("after", "before"):
            d = datetime.strptime(val, "%Y/%m/%d").replace(tzinfo=UTC)
            ok = when >= d if op == "after" else when < d
        else:
            hay = (_header(m, "subject") + " " + m.get("snippet", "") + " " + _text_of(m["payload"]) + " " + _header(m, "from")).lower()
            ok = val in hay
        if bool(neg) == ok:
            return False
    return "SPAM" not in labels and "TRASH" not in labels


def _shape(m: dict, fmt: str, headers: list[str]) -> dict:
    out = {k: v for k, v in m.items() if k not in ("payload", "raw")}
    if fmt == "minimal":
        return out
    if fmt == "raw":  # Gmail returns the whole RFC 822 message, base64url
        out.pop("raw", None)
        out["raw"] = m.get("raw") or _raw_of(m)
        return out
    if fmt == "metadata":
        wanted = {h.lower() for h in headers}
        out["payload"] = {"mimeType": m["payload"].get("mimeType"),
                          "headers": [h for h in m["payload"].get("headers", []) if not wanted or h["name"].lower() in wanted]}  # fmt: skip
        return out
    out["payload"] = m["payload"]
    return out


def _date_key(m: dict) -> int:
    """Thread order; a test may give a message a missing or malformed internalDate on purpose."""
    v = m.get("internalDate")
    return int(v) if isinstance(v, str) and v.isdigit() else 0


def _raw_of(m: dict) -> str:
    """format=raw for a message made by gmail_message(): its headers and first text/plain part."""
    lines = [f"{h['name']}: {h['value']}" for h in m["payload"].get("headers", [])]
    body, stack = "", [m["payload"]]
    while stack:
        part = stack.pop(0)
        if part.get("mimeType") == "text/plain" and not part.get("filename") and part.get("body", {}).get("data"):
            data = part["body"]["data"]
            body = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode()
            break
        stack.extend(part.get("parts") or [])
    lines += ["MIME-Version: 1.0", "Content-Type: text/plain; charset=utf-8", "Content-Transfer-Encoding: 8bit"]
    return base64.urlsafe_b64encode(("\r\n".join(lines) + "\r\n\r\n" + body).encode()).decode().rstrip("=")


def _b64(s: str) -> str:
    return base64.urlsafe_b64encode(s.encode()).decode().rstrip("=")


def gmail_message(id_: str, thread: str, sender: str, to: str, subject: str, body: str, when: datetime,
                  labels=("INBOX", "UNREAD"), html: str | None = None, cc: str | None = None,
                  attachments: list[tuple[str, str, int]] = (), extra_headers: dict | None = None) -> dict:  # fmt: skip
    """A Gmail API message (format=full). `when` is the received time."""
    hdrs = [{"name": "From", "value": sender}, {"name": "To", "value": to}, {"name": "Subject", "value": subject},
            {"name": "Date", "value": when.strftime("%a, %d %b %Y %H:%M:%S +0000")}]  # fmt: skip
    if cc:
        hdrs.append({"name": "Cc", "value": cc})
    for k, v in (extra_headers or {}).items():
        hdrs.append({"name": k, "value": v})
    text = {"partId": "0.0", "mimeType": "text/plain", "headers": [{"name": "Content-Type", "value": "text/plain; charset=UTF-8"}],
            "body": {"size": len(body), "data": _b64(body)}}  # fmt: skip
    parts = [text]
    if html is not None:
        parts = [{"partId": "0", "mimeType": "multipart/alternative", "body": {"size": 0},
                  "parts": [text, {"partId": "0.1", "mimeType": "text/html", "body": {"size": len(html), "data": _b64(html)}}]}]  # fmt: skip
    for i, (name, mime, size) in enumerate(attachments):
        parts.append({"partId": str(i + 1), "mimeType": mime, "filename": name,
                      "body": {"size": size, "attachmentId": f"att-{id_}-{i}"}})  # fmt: skip
    payload = {"mimeType": "multipart/mixed", "headers": hdrs, "body": {"size": 0}, "parts": parts}
    return {"id": id_, "threadId": thread, "labelIds": list(labels), "snippet": " ".join(body.split())[:120],
            "internalDate": str(int(when.timestamp() * 1000)), "payload": payload}  # fmt: skip


def _start(e: dict, tz: str) -> datetime:
    from zoneinfo import ZoneInfo

    if "date" in e["start"]:
        return datetime.fromisoformat(e["start"]["date"]).replace(tzinfo=ZoneInfo(tz))
    return datetime.fromisoformat(e["start"]["dateTime"])


def _overlaps(e: dict, tmin: datetime, tmax: datetime, tz: str) -> bool:
    from zoneinfo import ZoneInfo

    if "date" in e["start"]:
        s = datetime.fromisoformat(e["start"]["date"]).replace(tzinfo=ZoneInfo(tz))
        en = datetime.fromisoformat(e["end"]["date"]).replace(tzinfo=ZoneInfo(tz))
    else:
        s, en = datetime.fromisoformat(e["start"]["dateTime"]), datetime.fromisoformat(e["end"]["dateTime"])
    return s < tmax and en > tmin


def timed(id_, title, start, end, **extra) -> dict:
    return {"id": id_, "status": "confirmed", "summary": title, "start": {"dateTime": start}, "end": {"dateTime": end}, **extra}


def all_day(id_, title, start_date, end_date_exclusive, **extra) -> dict:
    return {"id": id_, "status": "confirmed", "summary": title, "start": {"date": start_date}, "end": {"date": end_date_exclusive}, **extra}
