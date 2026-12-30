"""Shared route dependencies."""

from fastapi import Request

from app.services.container import Services


def get_services(request: Request) -> Services:
    # Single local user today. When authentication is added, build owner-scoped services here.
    return request.app.state.services


def gated(svc: Services, action, fn, conversation_id: str | None = None):
    """Run a local change through the approval controller's policy gate (and audit it)."""
    with svc.approvals.auto(action, conversation_id) as rec:
        r = fn()
        rec.operation_id = getattr(r, "operation_id", None) or (getattr(r, "id", None) if action == "operation.undo" else None)
    return r
