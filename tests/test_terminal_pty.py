"""Tests for IDE-grade multi-tab PTY terminal backend and hard CSWSH/loopback security."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from studio.agent import terminal_pty
from studio.agent.terminal_pty import (
    TERMINAL_MANAGER,
    TerminalLimitError,
    TerminalManager,
    TerminalUnsupportedError,
    build_ssh_argv,
    find_terminal_binary,
    validate_custom_command,
)
from studio.api import routes_terminal
from studio.api.routes_terminal import (
    REMOTE_TERMINAL_ENV,
    TERMINAL_TOKEN_HEADER,
    TerminalSecurityMiddleware,
    WS_CLOSE_FORBIDDEN,
    WS_CLOSE_NOT_FOUND,
    validate_terminal_network_access,
)
from studio.api.server import create_app
from studio.api.state import AppState
from studio.rl.compute import ComputeRegistry, ComputeTargetConfig


@pytest.fixture()
def client(tmp_motions: Path, project_root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(REMOTE_TERMINAL_ENV, raising=False)
    TERMINAL_MANAGER.close_all()
    state = AppState()
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    with TestClient(app) as c:
        yield c
    TERMINAL_MANAGER.close_all()
    state.close()


def _pid_is_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _recv_until(ws: Any, needle: str, *, timeout_s: float = 6.0) -> str:
    """Read JSON terminal frames until ``needle`` appears in accumulated output."""
    acc: list[str] = []
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        msg = ws.receive_json()
        if msg.get("type") == "output":
            acc.append(str(msg.get("data") or ""))
            joined = "".join(acc)
            if needle in joined:
                return joined
        elif msg.get("type") == "exit":
            break
    return "".join(acc)


# ---------------------------------------------------------------------------
# 1. Status & Per-Process Token
# ---------------------------------------------------------------------------
def test_terminal_status_returns_token_and_enabled(client: TestClient) -> None:
    res = client.get("/api/terminal/status")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["enabled"] is True
    assert body["pty_supported"] is True
    assert body["remote_enabled"] is False
    assert body["platform"] == sys.platform
    assert body["active_sessions"] == 0
    assert body["max_sessions"] == 8
    assert isinstance(body["token"], str) and len(body["token"]) >= 32
    assert body["token"] == client.app.state.terminal_token
    assert "no-store" in res.headers.get("cache-control", "")
    assert res.headers.get("access-control-allow-origin") != "*"


# ---------------------------------------------------------------------------
# 2. Hard CSWSH, DNS Rebinding, Loopback & Token Security
# ---------------------------------------------------------------------------
def test_cswsh_cross_origin_and_dns_rebinding_blocked(client: TestClient) -> None:
    token = client.get("/api/terminal/status").json()["token"]

    # Cross-origin browser reads / preflights / mutations are all rejected with 403
    evil_origin = {"Origin": "https://evil.example.com"}
    for method, path, extra in (
        ("GET", "/api/terminal/status", evil_origin),
        ("GET", "/api/terminal/presets", evil_origin),
        ("GET", "/api/terminal/sessions", evil_origin),
        ("OPTIONS", "/api/terminal/sessions", {**evil_origin, "Access-Control-Request-Method": "POST"}),
        ("POST", "/api/terminal/sessions", {**evil_origin, TERMINAL_TOKEN_HEADER: token}),
    ):
        res = client.request(method, path, headers=extra, json={"preset": "shell"} if method == "POST" else None)
        assert res.status_code == 403, (method, path, res.status_code, res.text)
        assert "access-control-allow-origin" not in {k.lower() for k in res.headers}

    # Sandboxed Origin: null and suffix-spoofed origins must also be rejected
    for bad_origin in ("null", "http://127.0.0.1.evil.com", "http://localhost.evil.com:8765"):
        res = client.get("/api/terminal/status", headers={"Origin": bad_origin})
        assert res.status_code == 403, bad_origin

    # DNS rebinding via non-loopback Host header must be rejected
    rebinding = client.get("/api/terminal/status", headers={"Host": "evil.example.com:8765"})
    assert rebinding.status_code == 403

    # Legitimate loopback origins are allowed and echoed strictly (never '*')
    for good_origin in ("http://127.0.0.1:8765", "http://localhost:5173"):
        ok_res = client.get("/api/terminal/status", headers={"Origin": good_origin})
        assert ok_res.status_code == 200, good_origin
        assert ok_res.headers.get("access-control-allow-origin") == good_origin

    # Non-terminal routes MUST keep existing wildcard CORS behavior intact
    health_res = client.get("/api/health", headers={"Origin": "https://example.com"})
    assert health_res.status_code == 200
    assert health_res.headers.get("access-control-allow-origin") == "*"


def test_token_enforcement_on_http_and_websocket(client: TestClient) -> None:
    token = client.get("/api/terminal/status").json()["token"]

    # Missing or wrong token on POST /api/terminal/sessions -> 403
    assert client.post("/api/terminal/sessions", json={"preset": "shell"}).status_code == 403
    assert (
        client.post(
            "/api/terminal/sessions",
            json={"preset": "shell"},
            headers={TERMINAL_TOKEN_HEADER: "wrong-token"},
        ).status_code
        == 403
    )

    # Create a real session with valid token
    created = client.post(
        "/api/terminal/sessions",
        json={"preset": "shell", "cols": 80, "rows": 24},
        headers={TERMINAL_TOKEN_HEADER: token},
    )
    assert created.status_code == 200
    sid = created.json()["session_id"]

    try:
        # Missing/wrong token on resize and DELETE -> 403
        assert (
            client.post(f"/api/terminal/sessions/{sid}/resize", json={"cols": 90, "rows": 25}).status_code == 403
        )
        assert (
            client.post(
                f"/api/terminal/sessions/{sid}/resize",
                json={"cols": 90, "rows": 25},
                headers={TERMINAL_TOKEN_HEADER: "bad"},
            ).status_code
            == 403
        )
        assert client.delete(f"/api/terminal/sessions/{sid}").status_code == 403
        assert (
            client.delete(
                f"/api/terminal/sessions/{sid}",
                headers={TERMINAL_TOKEN_HEADER: "bad"},
            ).status_code
            == 403
        )

        # WS missing token -> 4403
        with pytest.raises(WebSocketDisconnect) as exc_missing:
            with client.websocket_connect(f"/ws/terminal/{sid}"):
                pass
        assert exc_missing.value.code == WS_CLOSE_FORBIDDEN

        # WS wrong token -> 4403
        with pytest.raises(WebSocketDisconnect) as exc_wrong:
            with client.websocket_connect(f"/ws/terminal/{sid}?token=wrong"):
                pass
        assert exc_wrong.value.code == WS_CLOSE_FORBIDDEN

        # WS cross-origin CSWSH even WITH valid token -> 4403
        with pytest.raises(WebSocketDisconnect) as exc_cswsh:
            with client.websocket_connect(
                f"/ws/terminal/{sid}?token={token}",
                headers={"Origin": "https://evil.example.com"},
            ):
                pass
        assert exc_cswsh.value.code == WS_CLOSE_FORBIDDEN

        # WS unknown session with valid token -> 4404
        with pytest.raises(WebSocketDisconnect) as exc_404:
            with client.websocket_connect(f"/ws/terminal/does_not_exist?token={token}"):
                pass
        assert exc_404.value.code == WS_CLOSE_NOT_FOUND
    finally:
        deleted = client.delete(
            f"/api/terminal/sessions/{sid}",
            headers={TERMINAL_TOKEN_HEADER: token},
        )
        assert deleted.status_code == 200


def test_remote_client_ip_blocked_by_default_and_allowed_with_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(REMOTE_TERMINAL_ENV, raising=False)
    ok, _ = validate_terminal_network_access(
        client_host="203.0.113.10",
        host_header="127.0.0.1:8765",
        origin_header=None,
    )
    assert ok is False

    # Verify ASGI middleware rejects non-loopback HTTP & WS scopes directly
    async def _dummy_app(scope, receive, send):  # pragma: no cover - should not be reached
        raise AssertionError("Inner app must not be called for blocked remote client")

    mw = TerminalSecurityMiddleware(_dummy_app)
    http_events: list[dict[str, Any]] = []

    async def _run_http():
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/api/terminal/status",
            "client": ("203.0.113.10", 54321),
            "headers": [(b"host", b"127.0.0.1:8765")],
        }
        await mw(scope, lambda: None, lambda msg: http_events.append(msg) or asyncio.sleep(0))

    asyncio.run(_run_http())
    assert http_events[0]["status"] == 403

    ws_events: list[dict[str, Any]] = []

    async def _run_ws():
        scope = {
            "type": "websocket",
            "path": "/ws/terminal/term_123",
            "client": ("203.0.113.10", 54321),
            "headers": [(b"host", b"127.0.0.1:8765")],
        }
        await mw(scope, lambda: None, lambda msg: ws_events.append(msg) or asyncio.sleep(0))

    asyncio.run(_run_ws())
    assert ws_events == [
        {
            "type": "websocket.close",
            "code": WS_CLOSE_FORBIDDEN,
            "reason": ws_events[0]["reason"],
        }
    ]

    # When explicitly enabled via MUJOLAB_ENABLE_REMOTE_TERMINAL=1:
    monkeypatch.setenv(REMOTE_TERMINAL_ENV, "1")
    ok_remote, _ = validate_terminal_network_access(
        client_host="10.0.0.25",
        host_header="gpu-box.lan:8765",
        origin_header="http://gpu-box.lan:8765",
    )
    assert ok_remote is True

    # Even in remote mode, third-party cross-origin CSWSH is still blocked!
    ok_evil_remote, _ = validate_terminal_network_access(
        client_host="10.0.0.25",
        host_header="gpu-box.lan:8765",
        origin_header="https://evil.example.com",
    )
    assert ok_evil_remote is False


# ---------------------------------------------------------------------------
# 3. Real PTY Lifecycle (echo, resize, scrollback replay, clean terminate)
# ---------------------------------------------------------------------------
def test_real_pty_lifecycle_ws_echo_resize_replay_and_delete(client: TestClient) -> None:
    token = client.get("/api/terminal/status").json()["token"]

    created = client.post(
        "/api/terminal/sessions",
        json={"preset": "shell", "cols": 120, "rows": 28, "title": "Test Shell"},
        headers={TERMINAL_TOKEN_HEADER: token},
    )
    assert created.status_code == 200
    body = created.json()
    sid = body["session_id"]
    pid = body["session"]["pid"]
    assert body["session"]["title"] == "Test Shell"
    assert body["session"]["alive"] is True
    assert isinstance(pid, int) and pid > 0

    # Connect WebSocket, run echo, verify output, resize, verify stty size
    with client.websocket_connect(f"/ws/terminal/{sid}?token={token}") as ws:
        ws.send_text(json.dumps({"type": "input", "data": "echo MUJOLAB_PTY_OK\n"}))
        out = _recv_until(ws, "MUJOLAB_PTY_OK", timeout_s=6.0)
        assert "MUJOLAB_PTY_OK" in out

        # Resize via WS message and confirm kernel PTY winsize updated
        ws.send_text(json.dumps({"type": "resize", "cols": 100, "rows": 30}))
        time.sleep(0.15)
        ws.send_text(json.dumps({"type": "input", "data": "stty size\n"}))
        size_out = _recv_until(ws, "30 100", timeout_s=6.0)
        assert "30 100" in size_out

    # Also test REST resize endpoint
    resized = client.post(
        f"/api/terminal/sessions/{sid}/resize",
        json={"cols": 100, "rows": 30},
        headers={TERMINAL_TOKEN_HEADER: token},
    )
    assert resized.status_code == 200
    assert resized.json()["cols"] == 100
    assert resized.json()["rows"] == 30

    # Reconnect WebSocket and verify scrollback ring buffer immediately replays output
    with client.websocket_connect(f"/ws/terminal/{sid}?token={token}") as ws2:
        first_msg = ws2.receive_json()
        assert first_msg["type"] == "output"
        assert first_msg.get("replay") is True
        assert "MUJOLAB_PTY_OK" in first_msg["data"]

    # Delete session and verify zero lingering sessions & dead child PID
    deleted = client.delete(
        f"/api/terminal/sessions/{sid}",
        headers={TERMINAL_TOKEN_HEADER: token},
    )
    assert deleted.status_code == 200
    assert deleted.json()["active_sessions"] == 0

    sessions_after = client.get("/api/terminal/sessions").json()
    assert sessions_after["count"] == 0
    assert sessions_after["active_sessions"] == 0

    # Confirm child process terminated cleanly
    deadline = time.time() + 2.0
    while time.time() < deadline and _pid_is_alive(pid):
        time.sleep(0.05)
    assert not _pid_is_alive(pid), f"Orphan PTY shell process survived DELETE: pid={pid}"


def test_custom_preset_executes_and_emits_exit_event(client: TestClient) -> None:
    token = client.get("/api/terminal/status").json()["token"]

    # Bare string command (shell injection attempt) must be rejected
    bad = client.post(
        "/api/terminal/sessions",
        json={"preset": "custom", "command": "echo hacked; id"},
        headers={TERMINAL_TOKEN_HEADER: token},
    )
    assert bad.status_code == 400

    # Validated argv list runs cleanly and sends output + exit code 0
    created = client.post(
        "/api/terminal/sessions",
        json={
            "preset": "custom",
            "command": [sys.executable, "-c", "import time; print('CUSTOM_PTY_42', flush=True); time.sleep(0.2)"],
        },
        headers={TERMINAL_TOKEN_HEADER: token},
    )
    assert created.status_code == 200
    sid = created.json()["session_id"]

    seen_out: list[str] = []
    exit_code: int | None = None
    with client.websocket_connect(f"/ws/terminal/{sid}?token={token}") as ws:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            msg = ws.receive_json()
            if msg["type"] == "output":
                seen_out.append(msg["data"])
            elif msg["type"] == "exit":
                exit_code = msg["exit_code"]
                break

    assert "CUSTOM_PTY_42" in "".join(seen_out)
    assert exit_code == 0

    assert client.delete(f"/api/terminal/sessions/{sid}", headers={TERMINAL_TOKEN_HEADER: token}).status_code == 200


# ---------------------------------------------------------------------------
# 4. Presets: shell + detected agent_tui + ssh_compute + custom
# ---------------------------------------------------------------------------
def test_presets_include_shell_and_detected_agent_tuis(client: TestClient) -> None:
    res = client.get("/api/terminal/presets")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    presets = {p["id"]: p for p in body["presets"]}
    assert "shell" in presets
    assert presets["shell"]["category"] == "shell"
    assert "custom" in presets

    # Verify every installed CLI agent among (claude, agy, codex, gemini, opencode) is surfaced
    detected_here = [
        aid for aid in ("claude", "agy", "codex", "gemini", "opencode") if find_terminal_binary(aid) is not None
    ]
    for aid in detected_here:
        pid = f"agent_tui:{aid}"
        assert pid in presets, f"Expected detected CLI preset {pid} in {list(presets)}"
        assert presets[pid]["category"] == "agent_tui"
        assert presets[pid]["agent_id"] == aid
        assert Path(presets[pid]["binary"]).is_file()

    # On this machine agy, claude, gemini are expected to be present if installed
    for expected_aid in ("agy", "claude", "gemini"):
        if find_terminal_binary(expected_aid):
            assert f"agent_tui:{expected_aid}" in presets


def test_ssh_compute_preset_and_strict_argv_validation(tmp_path: Path) -> None:
    reg = ComputeRegistry(config_path=tmp_path / "compute_targets.json")
    reg.upsert_target(
        {
            "id": "autodl_4090",
            "name": "AutoDL 4090",
            "kind": "ssh",
            "host": "region-a.autodl.example.com",
            "port": 31234,
            "user": "root",
            "identity_file": "~/.ssh/id_ed25519",
            "gpu_hint": "RTX 4090",
        }
    )

    mgr = TerminalManager()
    presets = {p["id"]: p for p in mgr.list_presets(compute_registry=reg)}
    assert "ssh:autodl_4090" in presets
    ssh_preset = presets["ssh:autodl_4090"]
    assert ssh_preset["category"] == "ssh_compute"
    assert ssh_preset["command"][1:] == [
        "-p",
        "31234",
        "-i",
        os.path.expanduser("~/.ssh/id_ed25519"),
        "--",
        "root@region-a.autodl.example.com",
    ]

    # Option injection on host/user/identity_file is strictly rejected
    bad_target = ComputeTargetConfig(
        id="evil_ssh",
        name="Evil",
        kind="ssh",
        host="-oProxyCommand=id",
        user="root",
        port=22,
    )
    with pytest.raises(ValueError):
        build_ssh_argv(bad_target)

    # Custom command validator rejects invalid forms
    with pytest.raises(ValueError):
        validate_custom_command("rm -rf /")
    with pytest.raises(ValueError):
        validate_custom_command(["-flag"])


def test_max_sessions_limit_and_lifespan_cleanup(tmp_motions: Path, project_root: Path) -> None:
    mgr = TerminalManager(max_sessions=2)
    s1 = mgr.create_session("shell", cols=80, rows=24)
    s2 = mgr.create_session("shell", cols=80, rows=24)
    try:
        with pytest.raises(TerminalLimitError):
            mgr.create_session("shell", cols=80, rows=24)
    finally:
        pids = [s1.pid, s2.pid]
        mgr.close_all()
        assert mgr.active_count() == 0
        for pid in pids:
            deadline = time.time() + 2.0
            while time.time() < deadline and _pid_is_alive(pid):
                time.sleep(0.05)
            assert not _pid_is_alive(pid)

    # Verify FastAPI lifespan shutdown cleans up TERMINAL_MANAGER sessions automatically
    TERMINAL_MANAGER.close_all()
    state = AppState()
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    spawned_pid: int | None = None
    with TestClient(app) as c:
        tok = c.get("/api/terminal/status").json()["token"]
        res = c.post(
            "/api/terminal/sessions",
            json={"preset": "shell"},
            headers={TERMINAL_TOKEN_HEADER: tok},
        )
        assert res.status_code == 200
        spawned_pid = res.json()["session"]["pid"]
        assert TERMINAL_MANAGER.active_count() == 1

    assert TERMINAL_MANAGER.active_count() == 0
    deadline = time.time() + 2.0
    while time.time() < deadline and _pid_is_alive(spawned_pid):
        time.sleep(0.05)
    assert not _pid_is_alive(spawned_pid)


def test_windows_fallback_without_pywinpty_reports_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(terminal_pty.os, "name", "nt")
    monkeypatch.setattr(terminal_pty.importlib.util, "find_spec", lambda name: None)
    assert terminal_pty.is_pty_supported() is False

    mgr = TerminalManager()
    with pytest.raises(TerminalUnsupportedError) as exc_info:
        mgr.create_session("shell")
    assert "pip install mujolab[terminal]" in str(exc_info.value)


def test_shell_env_exports_venv_term_and_studio_url(project_root: Path) -> None:
    env = terminal_pty.build_terminal_env(
        root_dir=project_root,
        studio_url="http://127.0.0.1:8765",
    )
    assert env["TERM"] == "xterm-256color"
    assert env["COLORTERM"] == "truecolor"
    assert env["MUJOLAB_STUDIO_URL"] == "http://127.0.0.1:8765"
    venv_dir = project_root / ".venv"
    if venv_dir.is_dir():
        assert env["VIRTUAL_ENV"] == str(venv_dir)
        assert env["PATH"].split(os.pathsep)[0] == str(venv_dir / ("Scripts" if os.name == "nt" else "bin"))

    # Non-loopback studio URL must be ignored
    env_bad = terminal_pty.build_terminal_env(
        root_dir=project_root,
        studio_url="https://evil.example.com",
    )
    assert env_bad.get("MUJOLAB_STUDIO_URL") != "https://evil.example.com"


def test_server_cli_enable_remote_terminal_warns_on_non_loopback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import uvicorn
    from studio.agent import mcp_server
    from studio.api import server as server_mod

    monkeypatch.delenv(REMOTE_TERMINAL_ENV, raising=False)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    monkeypatch.setattr(mcp_server, "register_live_server", lambda *a, **kw: None)
    monkeypatch.setattr(mcp_server, "unregister_live_server", lambda *a, **kw: None)

    rc = server_mod.main(["--host", "0.0.0.0", "--port", "9876", "--enable-remote-terminal"])
    assert rc == 0
    assert os.environ.get(REMOTE_TERMINAL_ENV) == "1"
    assert calls and calls[0]["host"] == "0.0.0.0" and calls[0]["port"] == 9876
    stderr = capsys.readouterr().err
    assert "SECURITY WARNING" in stderr
    assert "--enable-remote-terminal" in stderr
    monkeypatch.delenv(REMOTE_TERMINAL_ENV, raising=False)

