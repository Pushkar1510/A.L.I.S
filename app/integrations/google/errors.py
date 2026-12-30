"""Errors raised by the Google integration. Messages never contain tokens, codes or secrets."""


class GoogleError(Exception):
    """Base class."""


class GoogleNotConfigured(GoogleError):
    """No OAuth client id/secret configured (HTTP 503)."""


class OAuthFlowError(GoogleError):
    """The OAuth flow failed or was refused (HTTP 400). `code` is Google's or ALIS's error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class InvalidGrant(OAuthFlowError):
    """Google rejected the refresh token: access was revoked or expired. Reconnect needed."""


class AccountUnavailable(GoogleError):
    """The selected account is missing, disconnected or needs reconnecting (HTTP 404/409)."""

    def __init__(self, message: str, status: str | None = None, not_found: bool = False):
        super().__init__(message)
        self.status, self.not_found = status, not_found


class CalendarUnavailable(GoogleError):
    """Calendar data could not be retrieved (network, Google error, policy). HTTP 502.

    Whatever asked for the data must say so; it must never answer from assumptions.
    """

    def __init__(self, message: str, reason: str | None = None, http_status: int | None = None):
        super().__init__(message)
        self.reason, self.http_status = reason, http_status


class ReadOnlyViolation(GoogleError):
    """Something tried to send a request that could modify Google data. Always a bug (HTTP 403)."""
