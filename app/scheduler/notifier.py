"""Desktop notifications through `notify-send` (libnotify) on the user's D-Bus session bus.

Safety:
- The command is a fixed executable found on PATH and run with an argument list
  (`asyncio.create_subprocess_exec`), never through a shell. Reminder text is passed as
  separate arguments after `--`, so a title such as "--urgency=critical; rm -rf ~" is just text.
- The body is HTML-escaped, because GNOME Shell interprets body markup.
- Nothing here bypasses GNOME: if the session bus or notification server is unavailable, or
  the user has turned notifications off, the call fails or is hidden and we report what we know.

What counts as delivered: notify-send exited 0 AND printed the notification id assigned by the
notification server (`--print-id`). That confirms the server accepted the notification. It does
not prove a human saw it (Do Not Disturb, a locked screen or a muted app can hide the banner).
"""

from __future__ import annotations

import asyncio
import html
import logging
import os
import shutil
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)

APP_NAME = "ALIS"
URGENCIES = ("low", "normal", "critical")
_MAX_TITLE, _MAX_BODY, _MAX_ERR = 200, 1000, 500


@dataclass(frozen=True)
class NotifyResult:
    ok: bool
    notification_id: str | None = None
    error: str | None = None


class Notifier(Protocol):
    name: str

    def availability(self) -> tuple[bool, str | None]:
        """(available, reason-if-not). A cheap local check; it does not show anything."""

    async def notify(self, title: str, body: str, urgency: str = "normal") -> NotifyResult: ...


def session_bus_available(env: dict[str, str] | None = None) -> tuple[bool, str | None]:
    env = os.environ if env is None else env
    if env.get("DBUS_SESSION_BUS_ADDRESS"):
        return True, None
    runtime = env.get("XDG_RUNTIME_DIR")
    if runtime and os.path.exists(os.path.join(runtime, "bus")):
        return True, None  # libnotify/GLib finds $XDG_RUNTIME_DIR/bus by itself
    return False, (
        "No D-Bus session bus in ALIS's environment (DBUS_SESSION_BUS_ADDRESS / XDG_RUNTIME_DIR unset). "
        "Start ALIS from your desktop session, or as a systemd --user service."
    )


class NotifySendNotifier:
    name = "notify-send"

    def __init__(self, timeout: float = 10.0, app_name: str = APP_NAME, executable: str = "notify-send") -> None:
        self.timeout = timeout
        self.app_name = app_name
        self._executable = executable

    def _path(self) -> str | None:
        return shutil.which(self._executable)

    def availability(self) -> tuple[bool, str | None]:
        if self._path() is None:
            return False, "notify-send is not installed (Ubuntu: sudo apt install libnotify-bin)."
        return session_bus_available()

    async def notify(self, title: str, body: str, urgency: str = "normal") -> NotifyResult:
        ok, reason = self.availability()
        if not ok:
            return NotifyResult(False, error=reason)
        if urgency not in URGENCIES:
            urgency = "normal"
        args = [
            self._path(), f"--app-name={self.app_name}", f"--urgency={urgency}", "--print-id",
            "--", _plain(title, _MAX_TITLE) or "Reminder", html.escape(_plain(body, _MAX_BODY), quote=False),
        ]  # fmt: skip
        try:
            proc = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
        except OSError as exc:
            return NotifyResult(False, error=f"Could not start notify-send: {exc}"[:_MAX_ERR])
        try:
            out, err = await asyncio.wait_for(proc.communicate(), self.timeout)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return NotifyResult(False, error=f"notify-send did not finish within {self.timeout:g}s.")
        stdout, stderr = out.decode(errors="replace").strip(), err.decode(errors="replace").strip()
        if proc.returncode != 0:
            return NotifyResult(False, error=(f"notify-send exited {proc.returncode}: {stderr or 'no error text'}")[:_MAX_ERR])
        first = stdout.splitlines()[0].strip() if stdout else ""
        if not first.isdigit():
            # Exit 0 without an id: we cannot confirm the server accepted it.
            return NotifyResult(False, error=f"notify-send returned no notification id (output: {stdout[:100]!r}).")
        return NotifyResult(True, notification_id=first)


def _plain(text: str | None, limit: int) -> str:
    """Drop NULs and control characters (they cannot be passed as arguments); keep newlines."""
    text = "".join(ch for ch in (text or "") if ch == "\n" or ch >= " ")
    return text.strip()[:limit]
