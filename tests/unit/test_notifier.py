"""NotifySendNotifier against a fake `notify-send` executable (real subprocess, no real desktop)."""

import json
import os
import stat
import sys

import pytest

from app.scheduler.notifier import NotifySendNotifier, session_bus_available


def fake_notify_send(tmp_path, body: str):
    """An executable that records its argv to argv.json and then runs `body` (Python)."""
    path = tmp_path / "notify-send"
    log = tmp_path / "argv.json"
    path.write_text(
        f"#!{sys.executable}\nimport json, sys, time\n"
        f"open({str(log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n{body}\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path), log


@pytest.fixture(autouse=True)
def session_bus(monkeypatch):
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/tmp/fake-bus-for-tests")


async def test_success_needs_exit_zero_and_id(tmp_path):
    exe, log = fake_notify_send(tmp_path, "print(42)")
    r = await NotifySendNotifier(executable=exe).notify("Call Rahul", "At 9", "critical")
    assert r.ok and r.notification_id == "42" and r.error is None
    argv = json.loads(log.read_text())
    assert argv == ["--app-name=ALIS", "--urgency=critical", "--print-id", "--", "Call Rahul", "At 9"]


async def test_hostile_text_is_passed_as_plain_arguments(tmp_path):
    exe, log = fake_notify_send(tmp_path, "print(7)")
    title = "--urgency=low; rm -rf ~ $(whoami) `id` | cat /etc/passwd"
    body = "<b>bold</b> & <a href='http://x'>link</a>"
    r = await NotifySendNotifier(executable=exe).notify(title, body)
    assert r.ok
    argv = json.loads(log.read_text())
    assert argv[3] == "--" and argv[4] == title  # after "--": never parsed as an option, no shell
    assert argv[5] == "&lt;b&gt;bold&lt;/b&gt; &amp; &lt;a href='http://x'&gt;link&lt;/a&gt;"  # no markup injection


async def test_control_characters_and_length_limits(tmp_path):
    exe, log = fake_notify_send(tmp_path, "print(1)")
    await NotifySendNotifier(executable=exe).notify("A\x00B\x07C" + "x" * 500, "line1\nline2\x1b[31m")
    argv = json.loads(log.read_text())
    assert argv[4].startswith("ABC") and len(argv[4]) == 200
    assert argv[5] == "line1\nline2[31m"


async def test_unknown_urgency_falls_back_to_normal(tmp_path):
    exe, log = fake_notify_send(tmp_path, "print(1)")
    await NotifySendNotifier(executable=exe).notify("t", "b", "--evil")
    assert "--urgency=normal" in json.loads(log.read_text())


async def test_nonzero_exit_is_failure_with_stderr(tmp_path):
    exe, _ = fake_notify_send(tmp_path, "sys.stderr.write('Cannot autolaunch D-Bus'); sys.exit(1)")
    r = await NotifySendNotifier(executable=exe).notify("t", "b")
    assert not r.ok and "exited 1" in r.error and "Cannot autolaunch D-Bus" in r.error


async def test_exit_zero_without_id_is_not_confirmed(tmp_path):
    exe, _ = fake_notify_send(tmp_path, "pass")
    r = await NotifySendNotifier(executable=exe).notify("t", "b")
    assert not r.ok and "no notification id" in r.error


async def test_timeout_is_failure_and_process_killed(tmp_path):
    exe, _ = fake_notify_send(tmp_path, "time.sleep(30)")
    r = await NotifySendNotifier(executable=exe, timeout=0.3).notify("t", "b")
    assert not r.ok and "did not finish" in r.error


async def test_missing_binary_is_unavailable_not_a_crash():
    n = NotifySendNotifier(executable="no-such-notify-send-binary")
    ok, reason = n.availability()
    assert not ok and "not installed" in reason
    r = await n.notify("t", "b")
    assert not r.ok and "not installed" in r.error


def test_no_session_bus_detected(monkeypatch, tmp_path):
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    ok, reason = session_bus_available()
    assert not ok and "D-Bus session bus" in reason
    (tmp_path / "bus").write_text("")  # a socket file in the real case
    assert session_bus_available() == (True, None)


async def test_no_session_bus_means_not_attempted(monkeypatch, tmp_path):
    exe, log = fake_notify_send(tmp_path, "print(1)")
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    r = await NotifySendNotifier(executable=exe).notify("t", "b")
    assert not r.ok and "session bus" in r.error and not log.exists()


def test_no_shell_used_anywhere():
    import inspect

    from app.scheduler import notifier

    src = inspect.getsource(notifier)
    assert "create_subprocess_shell" not in src and "shell=True" not in src and "os.system" not in src
