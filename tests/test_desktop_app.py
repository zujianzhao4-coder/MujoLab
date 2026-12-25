"""Desktop entry-point tests: PID file bookkeeping and stale-instance takeover.

Nothing here starts a window, touches a real process or writes into the project's
``logs/``: every PID file lives in ``tmp_path`` and every process probe is
monkeypatched, so the suite is safe on a headless machine and next to a running
copy of the app.
"""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest

from app import desktop_app


def test_pid_file_roundtrip(tmp_path: Path) -> None:
    pid_file = tmp_path / "logs" / "desktop_app.pid"
    assert desktop_app.read_pid_file(pid_file) is None

    written = desktop_app.write_pid_file(pid_file, 4242)
    assert written == 4242
    assert pid_file.read_text(encoding="utf-8").strip() == "4242"
    assert desktop_app.read_pid_file(pid_file) == 4242

    # the parent dir is created on demand, so a fresh checkout works too
    assert pid_file.parent.is_dir()

    desktop_app.remove_pid_file(pid_file)
    assert not pid_file.exists()
    # removing twice is not an error
    desktop_app.remove_pid_file(pid_file)


def test_write_pid_file_defaults_to_this_process(tmp_path: Path) -> None:
    pid_file = tmp_path / "desktop_app.pid"
    assert desktop_app.write_pid_file(pid_file) == os.getpid()
    assert desktop_app.read_pid_file(pid_file) == os.getpid()


def test_read_pid_file_ignores_garbage(tmp_path: Path) -> None:
    pid_file = tmp_path / "desktop_app.pid"
    pid_file.write_text("not-a-pid\n", encoding="utf-8")
    assert desktop_app.read_pid_file(pid_file) is None
    pid_file.write_text("\n\n", encoding="utf-8")
    assert desktop_app.read_pid_file(pid_file) is None
    pid_file.write_text("0\n", encoding="utf-8")
    assert desktop_app.read_pid_file(pid_file) is None


def test_terminate_stale_instances_stops_recorded_pid(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """The PID in logs/desktop_app.pid gets SIGTERM and the file is rewritten."""
    pid_file = tmp_path / "desktop_app.pid"
    pid_file.write_text("424242\n", encoding="utf-8")

    alive = {424242}
    sent: list[tuple[int, int]] = []

    monkeypatch.setattr(desktop_app, "_ancestor_pids", lambda: set())
    monkeypatch.setattr(desktop_app, "pids_listening_on", lambda port: [])
    monkeypatch.setattr(desktop_app, "project_desktop_pids", lambda: [])
    monkeypatch.setattr(desktop_app, "_pid_alive", lambda pid: pid in alive)

    def fake_signal(pid: int, sig: int) -> bool:
        sent.append((pid, sig))
        if sig == signal.SIGTERM:
            alive.discard(pid)
        return True

    monkeypatch.setattr(desktop_app, "_send_signal", fake_signal)

    killed = desktop_app.terminate_stale_instances(port=8765, pid_file=pid_file, timeout=0.2)

    assert killed == [424242]
    assert sent == [(424242, signal.SIGTERM)]
    assert pid_file.read_text(encoding="utf-8").strip() == str(os.getpid())


def test_terminate_stale_instances_escalates_to_sigkill(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    pid_file = tmp_path / "desktop_app.pid"
    pid_file.write_text("55555\n", encoding="utf-8")

    alive = {55555}
    sent: list[tuple[int, int]] = []

    monkeypatch.setattr(desktop_app, "_ancestor_pids", lambda: set())
    monkeypatch.setattr(desktop_app, "pids_listening_on", lambda port: [])
    monkeypatch.setattr(desktop_app, "project_desktop_pids", lambda: [])
    monkeypatch.setattr(desktop_app, "_pid_alive", lambda pid: pid in alive)

    def fake_signal(pid: int, sig: int) -> bool:
        sent.append((pid, sig))
        if sig == signal.SIGKILL:  # only SIGKILL is honoured
            alive.discard(pid)
        return True

    monkeypatch.setattr(desktop_app, "_send_signal", fake_signal)

    killed = desktop_app.terminate_stale_instances(port=8765, pid_file=pid_file, timeout=0.1)

    assert killed == [55555]
    assert (55555, signal.SIGTERM) in sent
    assert (55555, signal.SIGKILL) in sent


def test_terminate_stale_instances_includes_port_and_project_pids(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pid_file = tmp_path / "desktop_app.pid"  # absent: nothing recorded

    monkeypatch.setattr(desktop_app, "_ancestor_pids", lambda: set())
    monkeypatch.setattr(desktop_app, "pids_listening_on", lambda port: [777])
    monkeypatch.setattr(desktop_app, "project_desktop_pids", lambda: [777, 888])
    monkeypatch.setattr(desktop_app, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(desktop_app, "_send_signal", lambda pid, sig: True)

    killed = desktop_app.terminate_stale_instances(port=8765, pid_file=pid_file, timeout=0.05)

    assert killed == [777, 888]
    assert pid_file.read_text(encoding="utf-8").strip() == str(os.getpid())


def test_terminate_stale_instances_skips_self_and_ancestors(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A launch from a terminal must never kill the terminal it was typed into."""
    pid_file = tmp_path / "desktop_app.pid"
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    parent = os.getppid()
    monkeypatch.setattr(desktop_app, "_ancestor_pids", lambda: {parent})
    monkeypatch.setattr(desktop_app, "pids_listening_on", lambda port: [os.getpid(), parent])
    monkeypatch.setattr(desktop_app, "project_desktop_pids", lambda: [])
    monkeypatch.setattr(desktop_app, "_pid_alive", lambda pid: True)

    sent: list[int] = []

    def fake_signal(pid: int, sig: int) -> bool:
        sent.append(pid)
        return True

    monkeypatch.setattr(desktop_app, "_send_signal", fake_signal)

    killed = desktop_app.terminate_stale_instances(port=8765, pid_file=pid_file, timeout=0.05)

    assert killed == []
    assert sent == []


def test_terminate_stale_instances_without_stale_copy(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    pid_file = tmp_path / "desktop_app.pid"
    pid_file.write_text("999999\n", encoding="utf-8")  # recorded but already dead

    monkeypatch.setattr(desktop_app, "_ancestor_pids", lambda: set())
    monkeypatch.setattr(desktop_app, "pids_listening_on", lambda port: [])
    monkeypatch.setattr(desktop_app, "project_desktop_pids", lambda: [])
    monkeypatch.setattr(desktop_app, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(desktop_app, "_send_signal",
                        lambda pid, sig: pytest.fail("nothing should be signalled"))

    assert desktop_app.terminate_stale_instances(port=8765, pid_file=pid_file, timeout=0.05) == []
    assert pid_file.read_text(encoding="utf-8").strip() == str(os.getpid())


@pytest.mark.parametrize("command, expected", [
    ("/opt/demo/.venv/bin/python -m app.desktop_app", True),
    ("python3.12 -m app.desktop_app", True),
    ("mjpython -m app.desktop_app", True),
    ("/usr/bin/python3 -X faulthandler -m app.desktop_app", True),
    ("/opt/demo/.venv/bin/python -m app.desktop_app --port 8765", True),
    # a shell merely *mentioning* the module is not the app
    ("bash -c 'cd x; ./.venv/bin/python -c \"import app.desktop_app\"'", False),
    ("bash -c 'echo python -m app.desktop_app'", False),
    ("vim app/desktop_app.py", False),
    ("grep app.desktop_app", False),
    ("/usr/bin/python3 -m app.other_app", False),
])
def test_looks_like_desktop_app_matcher(command: str, expected: bool) -> None:
    assert desktop_app._looks_like_desktop_app(command) is expected


def test_pid_alive_for_current_process() -> None:
    assert desktop_app._pid_alive(os.getpid()) is True
    assert desktop_app._pid_alive(-1) is False
    assert desktop_app._pid_alive(0) is False


def test_default_log_dir_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    override = tmp_path / "custom-logs"
    monkeypatch.setenv("MUJOLAB_LOG_DIR", str(override))
    assert desktop_app.default_log_dir() == override

    monkeypatch.delenv("MUJOLAB_LOG_DIR", raising=False)
    monkeypatch.setattr(desktop_app.sys, "platform", "darwin")
    assert desktop_app.default_log_dir() == Path.home() / "Library" / "Logs" / "MujoLab"

    monkeypatch.setattr(desktop_app.sys, "platform", "linux")
    assert desktop_app.default_log_dir() == desktop_app.ROOT_DIR / "logs"
    custom_root = tmp_path / "alt-root"
    assert desktop_app.default_log_dir(root_dir=custom_root) == custom_root / "logs"
