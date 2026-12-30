"""Shared route dependencies."""

from fastapi import Request

from app.services.container import Services


def get_services(request: Request) -> Services:
    # Single local user today. When authentication is added, build owner-scoped services here.
    return request.app.state.services
