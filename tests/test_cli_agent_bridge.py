"""Tests for Zero-API-Key Local CLI Agent Bridge, Live Studio MCP Proxy, and scripts/agent_cli.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studio.agent.cli_bridge import (
    CLI_AGENT_REGISTRY,
    CLIAgentProvider,
    CLIAgentRegistry,
    ClaudeCodeCLIProvider,
    GeminiCLIProvider,
    build_mcp_server_config,
)
from studio.agent.mcp_server import (
    LiveProxyExecutor,
    discover_live_studio_url,
    register_live_server,
    unregister_live_server,
)
from studio.api.server import create_app
from studio.api.state import AppState

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_cli_provider_detection_and_external_integrations() -> None:
    providers = CLI_AGENT_REGISTRY.detect_all()
    ids = {p["id"] for p in providers}
    assert {"claude", "gemini", "codex", "opencode"}.issubset(ids)

    integrations = CLI_AGENT_REGISTRY.get_external_integrations(studio_url="http://127.0.0.1:8765")
    cfg = json.loads(integrations["mcp_config_json"])
    assert "mujolab" in cfg["mcpServers"]
    assert cfg["mcpServers"]["mujolab"]["env"]["MUJOLAB_STUDIO_URL"] == "http://127.0.0.1:8765"
    app_ids = {a["id"] for a in integrations["external_apps"]}
    assert {"orca_sharkode_magpie", "claude_code", "gemini_cli", "codex_cli"}.issubset(app_ids)


def test_claude_and_gemini_stream_json_parsers() -> None:
    claude = ClaudeCodeCLIProvider()
    st: dict[str, Any] = {}

    ev1 = claude.parse_output_line(
        json.dumps({"type": "system", "subtype": "init", "model": "claude-sonnet-4-6", "mcp_servers": ["mujolab"]}),
        st,
    )
    assert ev1[0][0] == "thinking"

    ev2 = claude.parse_output_line(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "mcp__mujolab__set_physics_environment",
                            "input": {"gravity_preset": "moon"},
                        }
                    ]
                },
            }
        ),
        st,
    )
    assert ev2 == [
        (
            "tool_call",
            {
                "id": "toolu_1",
                "name": "set_physics_environment",
                "arguments": {"gravity_preset": "moon"},
            },
        )
    ]

    ev3 = claude.parse_output_line(
        json.dumps(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "is_error": False,
                            "content": [{"type": "text", "text": json.dumps({"ok": True, "gravity_z": -1.62})}],
                        }
                    ]
                },
            }
        ),
        st,
    )
    assert ev3[0][0] == "tool_result"
    assert ev3[0][1]["name"] == "set_physics_environment"
    assert ev3[0][1]["ok"] is True
    assert ev3[0][1]["result"]["gravity_z"] == pytest.approx(-1.62)

    ev4 = claude.parse_output_line(
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "已切换月球重力。"}]}}),
        st,
    )
    assert ev4 == [("delta", {"text": "已切换月球重力。"})]

    # Gemini CLI parser
    gem = GeminiCLIProvider()
    gst: dict[str, Any] = {}
    assert gem.parse_output_line(json.dumps({"type": "message", "role": "assistant", "content": "ok"}), gst) == [
        ("delta", {"text": "ok"})
    ]


def test_live_server_discovery_and_mcp_http_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOTERA_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("ROBOTERA_STUDIO_URL", raising=False)

    received: list[dict[str, Any]] = []

    class _MockStudio(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            out = json.dumps({"ok": True, "tool": body["tool"], "proxied": True, "gravity_z": -1.62}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockStudio)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        register_live_server("127.0.0.1", port)
        discovered = discover_live_studio_url()
        assert discovered == f"http://127.0.0.1:{port}"

        proxy = LiveProxyExecutor()
        try:
            res = proxy.execute("set_physics_environment", {"gravity_preset": "moon"})
            assert res["ok"] is True
            assert res["proxied"] is True
            assert res["_via_live_studio"] == discovered
            assert received and received[0]["tool"] == "set_physics_environment"
        finally:
            proxy.close()

        unregister_live_server()
        assert discover_live_studio_url() is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_custom_cli_provider_streaming_and_routes(tmp_path: Path) -> None:
    class _EchoCLIProvider(CLIAgentProvider):
        id = "echo_test"
        name = "Echo Test CLI"
        binary = "python3"
        description = "Mock CLI agent for streaming test"

        def build_command(self, binary_path: str, prompt: str, *, mcp_config_path: Path, model: str | None = None) -> list[str]:
            code = (
                "import json, pathlib, sys; "
                f"cfg = json.loads(pathlib.Path({str(mcp_config_path)!r}).read_text()); "
                "assert 'mujolab' in cfg['mcpServers']; "
                "print('ECHO_OK:' + sys.argv[1][:30])"
            )
            return [sys.executable, "-c", code, prompt]

    reg = CLIAgentRegistry()
    reg.register(_EchoCLIProvider())
    events = list(reg.stream_chat("echo_test", "测试重力切换", studio_url="http://127.0.0.1:8765"))
    ev_names = [e[0] for e in events]
    assert "meta" in ev_names
    assert "delta" in ev_names
    assert "done" in ev_names
    assert any("ECHO_OK:" in str(e[1].get("text", "")) for e in events if e[0] == "delta")

    # FastAPI routes
    st = AppState(motions_dir=tmp_path / "motions", exports_dir=tmp_path / "exports", policies_dir=tmp_path / "policies")
    app = create_app(state=st, motions_dir=tmp_path / "motions")
    with TestClient(app) as client:
        r = client.get("/api/agent/cli/providers")
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert len(data["providers"]) >= 4
        assert "mcp_config_json" in data["integrations"]

        p = client.post("/api/agent/cli/probe", json={"agent_id": "claude"})
        assert p.status_code == 200
        assert p.json()["provider"]["id"] == "claude"

        assert client.post("/api/agent/cli/probe", json={"agent_id": "nonexistent_cli"}).status_code == 404
        assert client.post("/api/agent/cli/chat/stream", json={"agent_id": "claude", "message": ""}).status_code == 400
    st.close()


def test_agent_cli_script_commands(tmp_path: Path) -> None:
    cli_path = ROOT_DIR / "scripts" / "agent_cli.py"
    iso_env = os.environ.copy()
    iso_env["ROBOTERA_CONFIG_DIR"] = str(tmp_path / "cfg")
    iso_env.pop("ROBOTERA_STUDIO_URL", None)

    p_tools = subprocess.run(
        [sys.executable, str(cli_path), "tools"],
        env=iso_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    tools_data = json.loads(p_tools.stdout)
    assert tools_data["ok"] is True
    assert tools_data["count"] >= 21

    p_cfg = subprocess.run(
        [sys.executable, str(cli_path), "mcp-config"],
        env=iso_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    cfg_data = json.loads(p_cfg.stdout)
    assert "mujolab" in cfg_data["mcpServers"]

    p_call = subprocess.run(
        [sys.executable, str(cli_path), "call", "check_sim2real_readiness", '{"run_id":"l7_walk_v3"}'],
        env=iso_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    call_data = json.loads(p_call.stdout)
    assert call_data["ok"] is True
    assert call_data["grade"] == "A"
    assert build_mcp_server_config()["mcpServers"]["mujolab"]["args"] == ["-m", "studio.agent.mcp_server"]


def test_agy_event_stream_json_parser_and_gemini_deprecation() -> None:
    from studio.agent.cli_bridge import AgyCLIProvider, _format_gemini_error

    agy = AgyCLIProvider()
    st: dict[str, Any] = {}

    ev_init = agy.parse_output_line(
        json.dumps({"event": "init", "init": {"permission_mode": "request-review"}}),
        st,
    )
    assert ev_init[0][0] == "thinking"

    ev_tool_start = agy.parse_output_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 3,
                    "state": "ACTIVE",
                    "step_type": "tool",
                    "tool_name": "call_mcp_tool",
                    "tool_info": {
                        "name": "call_mcp_tool",
                        "parameters": {
                            "ServerName": "mujolab",
                            "ToolName": "get_sim_telemetry",
                            "Arguments": {},
                        },
                    },
                },
            }
        ),
        st,
    )
    assert ev_tool_start == [
        ("tool_call", {"id": "agy_step_3", "name": "get_sim_telemetry", "arguments": {}})
    ]

    ev_tool_done = agy.parse_output_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 3,
                    "state": "DONE",
                    "step_type": "tool",
                    "tool_name": "call_mcp_tool",
                    "tool_info": {"output": json.dumps({"ok": True, "base_z": 0.91})},
                },
            }
        ),
        st,
    )
    assert ev_tool_done[0][0] == "tool_result"
    assert ev_tool_done[0][1]["name"] == "get_sim_telemetry"
    assert ev_tool_done[0][1]["ok"] is True

    ev_delta = agy.parse_output_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 4,
                    "state": "ACTIVE",
                    "step_type": "agent_response",
                    "text_delta": "测试成功",
                },
            }
        ),
        st,
    )
    assert ev_delta == [("delta", {"text": "测试成功"})]

    # Result does not duplicate text already streamed via text_delta
    assert (
        agy.parse_output_line(
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "测试成功"}}),
            st,
        )
        == []
    )

    # Deprecated Gemini CLI error message becomes actionable Chinese guidance
    friendly = _format_gemini_error(
        "IneligibleTierError: This client is no longer supported for Gemini Code Assist for individuals. "
        "reasonCode: UNSUPPORTED_CLIENT"
    )
    assert "Antigravity CLI (AGY)" in friendly

    # Registry default_installed_id skips deprecated providers
    class _StubProvider(CLIAgentProvider):
        def __init__(self, pid: str, *, deprecated: bool) -> None:
            self.id = pid
            self.name = pid
            self.binary = pid
            self.description = pid
            self._deprecated = deprecated

        def detect(self) -> Any:
            from studio.agent.cli_bridge import CLIAgentInfo

            return CLIAgentInfo(
                id=self.id,
                name=self.name,
                binary=self.binary,
                description=self.description,
                installed=True,
                binary_path=f"/usr/bin/{self.binary}",
                version="1.0",
                supports_mcp=True,
                supports_stream_json=True,
                install_hint="",
                mcp_setup_cmd="",
                usable=not self._deprecated,
                deprecated=self._deprecated,
            )

        def build_command(self, binary_path: str, prompt: str, *, mcp_config_path: Path, model: str | None = None) -> list[str]:
            return [binary_path, prompt]

    reg = CLIAgentRegistry()
    reg._providers.clear()
    reg.invalidate_cache()
    reg.register(_StubProvider("gemini", deprecated=True))
    reg.register(_StubProvider("agy", deprecated=False))
    assert reg.default_installed_id() == "agy"

