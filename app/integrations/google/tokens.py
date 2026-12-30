"""Where OAuth tokens live. Never in the database, the repository, API responses or logs.

- KeyringTokenStore: the OS keyring (GNOME Keyring via the Secret Service API). Preferred.
- FileTokenStore: one JSON file per account in a 0700 directory outside the repository,
  each file 0600 and written atomically. Used when no keyring is available.
- MemoryTokenStore: tests only.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

KEYRING_SERVICE = "ALIS Google OAuth"
_SAFE_REF = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")


@dataclass
class GoogleTokens:
    access_token: str | None
    refresh_token: str | None
    expires_at: datetime | None
    scopes: list[str] = field(default_factory=list)

    def __repr__(self) -> str:  # never print secrets, even by accident
        return f"GoogleTokens(access_token=***, refresh_token={'***' if self.refresh_token else None}, expires_at={self.expires_at}, scopes={self.scopes})"

    __str__ = __repr__

    def to_json(self) -> str:
        return json.dumps({
            "access_token": self.access_token, "refresh_token": self.refresh_token,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None, "scopes": self.scopes,
        })  # fmt: skip

    @classmethod
    def from_json(cls, raw: str) -> GoogleTokens:
        d = json.loads(raw)
        exp = d.get("expires_at")
        return cls(d.get("access_token"), d.get("refresh_token"), datetime.fromisoformat(exp) if exp else None, list(d.get("scopes") or []))


class TokenStore(Protocol):
    name: str

    def get(self, ref: str) -> GoogleTokens | None: ...
    def put(self, ref: str, tokens: GoogleTokens) -> None: ...
    def delete(self, ref: str) -> None: ...


def _check_ref(ref: str) -> str:
    if not _SAFE_REF.match(ref) or ".." in ref:
        raise ValueError("Invalid credential reference.")
    return ref


class MemoryTokenStore:
    name = "memory"

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def get(self, ref):
        raw = self._data.get(_check_ref(ref))
        return GoogleTokens.from_json(raw) if raw else None

    def put(self, ref, tokens):
        self._data[_check_ref(ref)] = tokens.to_json()

    def delete(self, ref):
        self._data.pop(_check_ref(ref), None)


class FileTokenStore:
    name = "file"

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory).expanduser() / "tokens"

    def _ensure_dir(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for d in (self.dir.parent, self.dir):
            os.chmod(d, 0o700)

    def _path(self, ref: str) -> Path:
        return self.dir / (_check_ref(ref).replace("/", "__").replace(":", "_") + ".json")

    def get(self, ref):
        p = self._path(ref)
        if not p.exists():
            return None
        mode = stat.S_IMODE(p.stat().st_mode)
        if mode & 0o077:
            logger.warning("Token file permissions were %o; resetting to 600.", mode)
            os.chmod(p, 0o600)
        return GoogleTokens.from_json(p.read_text())

    def put(self, ref, tokens):
        self._ensure_dir()
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-", suffix=".json")  # created 0600
        try:
            with os.fdopen(fd, "w") as f:
                f.write(tokens.to_json())
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self._path(ref))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def delete(self, ref):
        self._path(ref).unlink(missing_ok=True)


class KeyringTokenStore:
    name = "keyring"

    def __init__(self) -> None:
        import keyring

        self._k = keyring

    def get(self, ref):
        raw = self._k.get_password(KEYRING_SERVICE, _check_ref(ref))
        return GoogleTokens.from_json(raw) if raw else None

    def put(self, ref, tokens):
        self._k.set_password(KEYRING_SERVICE, _check_ref(ref), tokens.to_json())

    def delete(self, ref):
        import keyring.errors

        try:
            self._k.delete_password(KEYRING_SERVICE, _check_ref(ref))
        except keyring.errors.PasswordDeleteError:
            pass


def keyring_usable() -> tuple[bool, str]:
    try:
        import keyring
        from keyring.backends import fail
    except ImportError:
        return False, "the keyring package is not installed"
    backend = keyring.get_keyring()
    if isinstance(backend, fail.Keyring) or getattr(backend, "priority", 0) <= 0:
        return False, f"no usable OS keyring ({type(backend).__name__})"
    return True, type(backend).__module__ + "." + type(backend).__name__


def make_token_store(mode: str, token_dir: Path) -> TokenStore:
    if mode in ("auto", "keyring"):
        ok, why = keyring_usable()
        if ok:
            logger.info("OAuth tokens are stored in the OS keyring (%s).", why)
            return KeyringTokenStore()
        if mode == "keyring":
            raise RuntimeError(f"ALIS_TOKEN_STORE=keyring but {why}.")
        logger.warning("No OS keyring (%s); OAuth tokens go to %s (0600 files).", why, token_dir / "tokens")
    return FileTokenStore(token_dir)
