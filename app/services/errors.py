"""Service-level errors. The API maps these to HTTP status codes."""

from app.db.session import StorageError  # noqa: F401  (re-exported: 503)


class NotFoundError(Exception):
    """No such record for this owner (404). Records of other owners are indistinguishable from missing."""


class ConflictError(Exception):
    """The operation is not valid in the record's current state (409)."""


class InvalidOperationError(ValueError):
    """The arguments are invalid (422)."""


class PermissionDenied(Exception):
    """The action is not permitted by policy, or its approval is missing or invalid (403)."""
