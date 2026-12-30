"""Redact OAuth secrets from log lines that contain URLs (uvicorn access log, httpx).

The OAuth callback URL carries `code` and `state` in its query string, and uvicorn's access log
prints full request paths. This filter rewrites such values to [redacted] before any handler
sees the record.
"""

from __future__ import annotations

import logging
import re

_SECRET_PARAM = re.compile(
    r"(?P<k>[?&](?:code|state|token|access_token|refresh_token|id_token|client_secret|code_verifier)=)[^&\s\"']+", re.I
)
_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.I)
WATCHED = ("uvicorn.access", "uvicorn.error", "httpx", "httpcore")


def redact(text: str) -> str:
    return _BEARER.sub(r"\1[redacted]", _SECRET_PARAM.sub(r"\g<k>[redacted]", text))


def _clean(value):
    """Redact a log argument. Non-strings (e.g. httpx.URL) are checked through their text."""
    if isinstance(value, int | float | bool) or value is None:
        return value
    text = value if isinstance(value, str) else str(value)
    clean = redact(text)
    return value if clean == text else clean


class RedactSecrets(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Redact inside the arguments and keep their shape: uvicorn's access formatter
        # unpacks record.args itself.
        if isinstance(record.args, tuple) and record.args:
            record.args = tuple(_clean(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: _clean(v) for k, v in record.args.items()}
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        return True


_FILTER = RedactSecrets()


def install() -> None:
    for name in WATCHED:
        logger = logging.getLogger(name)
        if _FILTER not in logger.filters:
            logger.addFilter(_FILTER)
