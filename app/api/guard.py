"""Local request guard: runs before every route, so a refused request never reaches any code that reads or changes data.

1. Client address: only `trusted_clients` (loopback) are served.
2. Host header (every method, GET included): its hostname must be one of `trusted_hosts`
   (127.0.0.1, localhost, [::1]). A DNS-rebinding page reaches ALIS under the attacker's own
   hostname, so its requests are refused here, before any response could be read.
3. State-changing methods (POST, PUT, PATCH, DELETE):
   - `Sec-Fetch-Site`, when present, must be `same-origin` or `none`. Cross-site, and same-site
     (another localhost port), are refused.
   - `Origin`, when present, must be exactly this server's own origin (`http://<Host>`).
     `Origin: null` and any other origin are refused.
   - **Missing Origin policy:** a request with neither `Origin` nor `Sec-Fetch-Site` is treated as
     a non-browser local client (curl, scripts) and allowed. Modern browsers always send `Origin`
     on cross-origin POST, PUT, PATCH and DELETE, and send `Sec-Fetch-Site` on every request, so a web
     page can't produce such a request. Local processes running as the same user are outside what
     this guard can stop.

This doesn't rely on CORS. ALIS sends no CORS headers, but the checks above apply even to
"simple" requests (bodyless or form POSTs) that browsers send without a preflight.
"""

from __future__ import annotations

import json
import logging
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def split_host(value: str) -> tuple[str, str] | None:
    """(hostname, port) from a Host header value, or None if malformed."""
    v = value.strip().lower()
    if not v or any(c in v for c in "/@?#\\ ") or len(v) > 300:
        return None
    if v.startswith("["):
        end = v.find("]")
        if end == -1:
            return None
        host, rest = v[: end + 1], v[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return None
        return host, rest[1:]
    if v.count(":") > 1:
        return None
    host, _, port = v.partition(":")
    if port and not port.isdigit():
        return None
    return host, port


class LocalRequestGuard:
    def __init__(self, app, trusted_hosts: list[str], trusted_clients: list[str]) -> None:
        self.app = app
        self.hosts = {h.lower() for h in trusted_hosts}
        self.clients = {c.lower() for c in trusted_clients}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        reason = self.check(scope)
        if reason is not None:
            logger.warning("Refused %s request: %s", scope.get("method"), reason)
            body = json.dumps({"status": "error", "detail": reason}).encode()
            await send({"type": "http.response.start", "status": 403, "headers": [
                (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                (b"cache-control", b"no-store")]})  # fmt: skip
            await send({"type": "http.response.body", "body": body})
            return
        path = scope.get("path", "")
        if not (path.startswith("/api/") or path.startswith("/approvals/")):
            return await self.app(scope, receive, send)

        async def no_store(message):
            # Responses can carry email text, calendar data or approval payloads: never cache them.
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in (b"cache-control", b"pragma")]
                headers += [(b"cache-control", b"no-store"), (b"pragma", b"no-cache")]
                message = {**message, "headers": headers}
            await send(message)

        return await self.app(scope, receive, no_store)

    def check(self, scope) -> str | None:
        client = (scope.get("client") or ("",))[0]
        if str(client).lower() not in self.clients:
            return "ALIS only serves requests from this computer."
        headers: dict[str, list[str]] = {}
        for k, v in scope.get("headers") or []:
            headers.setdefault(k.decode("latin-1").lower(), []).append(v.decode("latin-1"))
        hosts = headers.get("host", [])
        parsed = split_host(hosts[0]) if len(hosts) == 1 else None
        if parsed is None or parsed[0] not in self.hosts:
            return "Unrecognised Host header: ALIS answers only on 127.0.0.1, localhost or [::1]."
        if scope.get("method", "GET").upper() in SAFE_METHODS:
            return None
        site = headers.get("sec-fetch-site", [])
        if site and site[-1].strip().lower() not in ("same-origin", "none"):
            return "Cross-site requests can't change anything in ALIS."
        origins = headers.get("origin", [])
        if origins:
            if len(origins) != 1:
                return "Ambiguous Origin header."
            o = urlsplit(origins[0].strip().lower())
            own = hosts[0].strip().lower()
            if o.scheme not in ("http", "https") or o.netloc != own or o.path not in ("", "/") or o.query or o.fragment:
                return "Requests from other sites can't change anything in ALIS."
        return None
