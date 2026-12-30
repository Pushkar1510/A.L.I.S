"""The approval signing key (`approval.key`): loading, creation and fail-closed checks.

- The key is 32 random bytes in `<token_dir>/approval.key`, mode 0600, in a directory of mode 0700.
- It is opened with O_NOFOLLOW (a symlink is refused) and checked with fstat on the open file:
  a regular file, owned by the current user, no group/other permissions, exactly 32 bytes.
- It is created only when it doesn't exist and no approval was ever signed. It's written to a
  private temporary file, fsync'ed, then hard-linked into place. `link` fails if the name
  already exists, so two ALIS processes starting together end up with the same single key.
- An existing key is never replaced. If the key is missing after approvals were signed, or
  differs from the key that signed open approvals, approvals are disabled with a clear message
  (fail closed) until the key is restored or explicitly reset (`python -m app.security.keytool`).
- Errors never contain key material.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import os
import secrets
import stat
import threading
from collections.abc import Callable
from pathlib import Path

from app.security.payloads import Signer

KEY_NAME = "approval.key"
KEY_BYTES = 32


class ApprovalKeyError(Exception):
    """The approval key is missing, replaced, unsafe or unreadable. Approvals are disabled (503)."""


def key_id(key: bytes) -> str:
    """A short public identifier of a key (an HMAC of a constant; reveals nothing about the key)."""
    return hmac.new(key, b"alis-approval-key-id", hashlib.sha256).hexdigest()[:16]


def _secure_dir(directory: Path, fix: bool = True) -> None:
    """Check the key directory. With fix=False (read-only inspection) nothing is created or chmod'ed."""
    if fix:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    elif not directory.exists():
        raise ApprovalKeyError(f"{directory} does not exist; no approval key has been created yet.")
    st = os.stat(directory)
    if not stat.S_ISDIR(st.st_mode):
        raise ApprovalKeyError(f"{directory} is not a directory.")
    if st.st_uid != os.geteuid():
        raise ApprovalKeyError(f"{directory} is owned by another user; approvals are disabled.")
    if stat.S_IMODE(st.st_mode) & 0o077:
        if not fix:
            raise ApprovalKeyError(f"{directory} permissions are too open; ALIS tightens them to 0700 on start.")
        os.chmod(directory, 0o700)  # only ever tightens: we own it


def _read(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ApprovalKeyError(f"{path.name} is a symbolic link; refusing to use it. Approvals are disabled.") from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ApprovalKeyError(f"{path.name} is not a regular file; approvals are disabled.")
        if st.st_uid != os.geteuid():
            raise ApprovalKeyError(f"{path.name} is owned by another user; approvals are disabled.")
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o077:
            raise ApprovalKeyError(
                f"{path.name} permissions are too open ({mode:04o}); expected 0600. The key may have been "
                "exposed: approvals are disabled until you fix the mode (chmod 600) or reset the key."
            )
        if st.st_size != KEY_BYTES:
            raise ApprovalKeyError(f"{path.name} is invalid (wrong length); approvals are disabled.")
        data = b""
        while len(data) < KEY_BYTES:
            chunk = os.read(fd, KEY_BYTES - len(data))
            if not chunk:
                break
            data += chunk
        if len(data) != KEY_BYTES:
            raise ApprovalKeyError(f"{path.name} could not be read completely; approvals are disabled.")
        return data, (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    finally:
        os.close(fd)


def _create(directory: Path) -> None:
    """Create the key if (and only if) it doesn't exist; safe against a concurrent creator."""
    tmp = directory / f".{KEY_NAME}.{os.getpid()}.{secrets.token_hex(8)}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.write(fd, secrets.token_bytes(KEY_BYTES))
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.link(tmp, directory / KEY_NAME)  # atomic; fails if another process created it first
    except FileExistsError:
        pass
    finally:
        os.unlink(tmp)
    _fsync_dir(directory)


def _fsync_dir(directory: Path) -> None:
    """Make a new or renamed directory entry durable (a crash can't lose the key's name)."""
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class KeyProvider:
    """Loads the key on first use and re-checks the file on every use (a change is noticed)."""

    def __init__(self, directory: Path, signed_ids: Callable[[bool], dict[str | None, int]],
                 known_ids: Callable[[], set[str]] | None = None) -> None:  # fmt: skip
        # signed_ids(open_only) -> {key_id: count} of approval records (all, or only open ones).
        # known_ids() -> every key id ALIS has used (records and explicit resets): a key that is
        # none of them, while signed records exist, was replaced outside ALIS.
        self.directory = Path(directory)
        self._signed_ids = signed_ids
        self._known_ids = known_ids
        self._lock = threading.Lock()
        self._signer: Signer | None = None
        self._id: str | None = None
        self._stat: tuple[int, int, int, int] | None = None

    @property
    def path(self) -> Path:
        return self.directory / KEY_NAME

    def _current_stat(self) -> tuple[int, int, int, int] | None:
        try:
            st = os.lstat(self.path)
        except FileNotFoundError:
            return None
        return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)

    def get(self) -> tuple[Signer, str]:
        with self._lock:
            if self._signer is not None and self._stat == self._current_stat():
                return self._signer, self._id  # type: ignore[return-value]
            self._signer = self._id = self._stat = None
            signer, kid, st = self._load()
            self._signer, self._id, self._stat = signer, kid, st
            return signer, kid

    def _load(self, create: bool = True) -> tuple[Signer, str, tuple[int, int, int, int]]:
        _secure_dir(self.directory, fix=create)
        if not os.path.lexists(self.path):
            signed = sum(n for k, n in self._signed_ids(False).items() if k)
            if signed:
                raise ApprovalKeyError(
                    f"{KEY_NAME} is missing, but {signed} approval record(s) were signed with it. Restore it "
                    "from your backup, or reset it with `uv run python -m app.security.keytool reset` "
                    "(open approvals are then closed). Approvals are disabled until then."
                )
            if not create:
                raise ApprovalKeyError(f"{KEY_NAME} does not exist yet; ALIS creates it on first start.")
            _create(self.directory)
        key, st = _read(self.path)
        kid = key_id(key)
        others = {k: n for k, n in self._signed_ids(True).items() if k and k != kid}
        if others:
            raise ApprovalKeyError(
                f"{KEY_NAME} has changed: {sum(others.values())} open approval(s) were signed with a different key. "
                "Restore the previous key, or reset with `uv run python -m app.security.keytool reset` "
                "(open approvals are then closed). Approvals are disabled until then."
            )
        if self._known_ids is not None:
            signed = sum(n for k, n in self._signed_ids(False).items() if k)
            known = self._known_ids()
            if signed and kid not in known:
                raise ApprovalKeyError(
                    f"{KEY_NAME} was replaced outside ALIS: it signed none of the {signed} existing approval "
                    "record(s). Restore the previous key, or reset with `uv run python -m app.security.keytool "
                    "reset --yes`. Approvals are disabled until then."
                )
        return Signer(key), kid, st

    def inspect(self) -> dict:
        """Read-only check for `keytool status`: never creates, chmods or caches anything."""
        try:
            _, kid, _ = self._load(create=False)
            return {"ok": True, "key_id": kid}
        except (ApprovalKeyError, OSError) as exc:
            return {"ok": False, "reason": str(exc) if isinstance(exc, ApprovalKeyError) else type(exc).__name__}

    def status(self) -> dict:
        try:
            _, kid = self.get()
            return {"ok": True, "key_id": kid}
        except (ApprovalKeyError, OSError) as exc:
            return {"ok": False, "reason": str(exc) if isinstance(exc, ApprovalKeyError) else type(exc).__name__}

    def replace_for_reset(self) -> tuple[Signer, str]:
        """Explicit reset only: retire the current key file (kept, renamed) and create a new key."""
        with self._lock:
            _secure_dir(self.directory)
            if os.path.lexists(self.path):
                retired = self.directory / f"{KEY_NAME}.retired-{secrets.token_hex(4)}"
                os.rename(self.path, retired)
                _fsync_dir(self.directory)
            _create(self.directory)
            key, st = _read(self.path)
            self._signer, self._id, self._stat = Signer(key), key_id(key), st
            return self._signer, self._id
