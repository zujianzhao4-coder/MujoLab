"""Comprehensive tests for Standard ACP Client Runtime, Persistent Multi-Turn Sessions,
Interactive Permission Approval, Custom Agent Persistence, FastAPI ACP Routes, and RL Eureka ACP Routing.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rl_lab.eureka_coach import plan_from_nl
from studio.agent.acp_client import ACP_MANAGER, ACPSessionManager
from studio.agent.cli_bridge import CLI_AGENT_REGISTRY
from studio.api.server import create_app
from studio.api.state import AppState

MOCK_ACP_SERVER_CODE = r'''
import json
import os
import sys
import time

state = {
    "pid": os.getpid(),
    "memory": [],
    "mcp_servers": [],
    "model": "mock-model-a",
    "mode": "default",
    "thought_level": "medium",
    "use_content_length": False,
    "fail_set_config_for_mode": "--mode-fallback" in sys.argv,
    "cancelled_count": 0,
}

def send(obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if state["use_content_length"]:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        sys.stdout.buffer.write(header + raw)
    else:
        sys.stdout.buffer.write(raw + b"\n")
    sys.stdout.buffer.flush()

def config_options():
    return [
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": state["model"],
            "options": [
                {"value": "mock-model-a", "name": "Mock Model A"},
                {"value": "mock-model-b", "name": "Mock Model B"},
            ],
        },
        {
            "id": "thought_level",
            "name": "Thinking Level",
            "category": "thought_level",
            "type": "select",
            "currentValue": state["thought_level"],
            "options": [
                {"value": "low", "name": "Low"},
                {"value": "medium", "name": "Medium"},
                {"value": "high", "name": "High"},
            ],
        },
        {
            "id": "mode",
            "name": "Mode",
            "category": "mode",
            "type": "select",
            "currentValue": state["mode"],
            "options": [
                {"value": "default", "name": "Default"},
                {"value": "auto", "name": "Auto"},
                {"value": "plan", "name": "Plan"},
            ],
        },
    ]

def read_msg():
    line = sys.stdin.buffer.readline()
    if not line:
        return None
    text = line.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    return json.loads(text)

perm_seq = 1000

while True:
    msg = read_msg()
    if msg is None:
        break
    if not msg:
        continue
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "Mock ACP Agent", "version": "0.1.0"},
                "agentCapabilities": {"loadSession": True, "mcpCapabilities": {"stdio": True}},
            },
        })
    elif method == "session/new":
        state["mcp_servers"] = params.get("mcpServers") or []
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": "mock-sid-1",
                "models": {
                    "currentModelId": state["model"],
                    "availableModels": [
                        {"modelId": "mock-model-a", "name": "Mock Model A"},
                        {"modelId": "mock-model-b", "name": "Mock Model B"},
                    ],
                },
                "modes": {
                    "currentModeId": state["mode"],
                    "availableModes": [
                        {"id": "default", "name": "Default"},
                        {"id": "auto", "name": "Auto"},
                        {"id": "plan", "name": "Plan"},
                    ],
                },
                "configOptions": config_options(),
            },
        })
    elif method == "session/set_config_option":
        cid = params.get("configId")
        val = params.get("value")
        if cid == "mode" and state["fail_set_config_for_mode"]:
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Use session/set_mode"}})
            continue
        if cid in ("model", "mode", "thought_level"):
            state[cid] = val
        send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": config_options()}})
    elif method == "session/set_mode":
        state["mode"] = params.get("modeId")
        send({"jsonrpc": "2.0", "id": req_id, "result": {"currentModeId": state["mode"]}})
    elif method == "session/cancel":
        state["cancelled_count"] += 1
    elif method == "session/prompt":
        prompt_items = params.get("prompt") or []
        user_text = "\n".join(str(p.get("text") or "") for p in prompt_items if isinstance(p, dict))
        sid = params.get("sessionId")

        if "EUREKA_JSON" in user_text or "Robotera L7" in user_text:
            plan_json = json.dumps({
                "mode": "eureka_refine",
                "task": "shanshenbu",
                "gpu": "L4",
                "iterations": 300,
                "num_envs": 2048,
                "policy_id": "l7_shanshenbu_acp_v4",
                "policy_name": "闪身步 ACP 进化版",
                "reward_overrides": {
                    "sigma_q_lower": 0.019,
                    "w_feet_pos": 4.2,
                    "w_foot_slip": -0.14,
                    "forbidden_key": 999.0,
                },
                "reward_notes": [
                    {"key": "sigma_q_lower", "value": 0.019, "reason": "ACP 诊断：收紧下肢高斯核打破站桩"},
                    {"key": "w_feet_pos", "value": 4.2, "reason": "ACP 诊断：强化足端抬脚高度跟踪"},
                ],
                "explanation_zh": "基于 ACP 单轮诊断生成闪身步进化方案。",
                "diagnosis_summary_zh": "ACP 识别出站桩保守解并收紧下肢核。",
                "diagnosis_issues": [{"title": "站桩缩水", "detail": "实测摆幅偏低", "severity": "high"}],
                "diagnosis_suggestions": ["使用 163 维目标条件观测与紧高斯核"],
            }, ensure_ascii=False)
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": plan_json}},
                },
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue

        if user_text.startswith("USE_LSP_FRAMING:"):
            state["use_content_length"] = True

        if user_text.startswith("REMEMBER:"):
            val = user_text.split(":", 1)[1].strip()
            state["memory"].append(val)
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "Storing user memory"}},
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {"sessionUpdate": "plan", "entries": [{"content": "Remember fact", "status": "completed"}]},
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"STORED:{val}|PID:{state['pid']}|MCP:{len(state['mcp_servers'])}"},
                    },
                },
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue

        if user_text == "RECALL":
            recalled = ",".join(state["memory"])
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": f"RECALLED:{recalled}|PID:{state['pid']}|MODEL:{state['model']}|MODE:{state['mode']}|CANCELLED:{state['cancelled_count']}",
                        },
                    },
                },
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue

        if user_text == "INSPECT_MCP":
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": json.dumps(state["mcp_servers"])},
                    },
                },
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue

        if user_text == "RUN_TOOL_AND_CARD":
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc_1",
                        "title": "mcp__mujolab__set_physics_environment",
                        "status": "in_progress",
                        "rawInput": {"gravity_preset": "moon"},
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc_1",
                        "status": "completed",
                        "rawOutput": {"ok": True, "gravity_z": -1.62},
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc_2",
                        "title": "mcp__mujolab__check_sim2real_readiness",
                        "status": "in_progress",
                        "rawInput": {"run_id": "l7_walk_v1"},
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc_2",
                        "status": "completed",
                        "content": [
                            {
                                "type": "content",
                                "content": {
                                    "type": "text",
                                    "text": json.dumps({"ok": True, "grade": "A", "score": 92}),
                                },
                            }
                        ],
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "TOOLS_DONE"}},
                },
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue

        if user_text == "NEED_PERMISSION":
            perm_seq += 1
            send({
                "jsonrpc": "2.0",
                "id": perm_seq,
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {"toolCallId": "tc_perm", "title": "Apply push perturbation", "kind": "execute"},
                    "options": [
                        {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                        {"optionId": "allow_always", "name": "Always allow", "kind": "allow_always"},
                        {"optionId": "reject_once", "name": "Deny", "kind": "reject_once"},
                    ],
                },
            })
            # Wait for client's JSON-RPC response to our permission request
            perm_reply = None
            while True:
                incoming = read_msg()
                if incoming is None:
                    break
                if incoming.get("method") == "session/cancel":
                    state["cancelled_count"] += 1
                    continue
                if incoming.get("id") == perm_seq:
                    perm_reply = incoming
                    break
            outcome = ((perm_reply or {}).get("result") or {}).get("outcome") or {}
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "PERM_OUTCOME:" + json.dumps(outcome, sort_keys=True)},
                    },
                },
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue

        if user_text == "WAIT_CANCEL":
            while True:
                incoming = read_msg()
                if incoming is None:
                    break
                if incoming.get("method") == "session/cancel":
                    state["cancelled_count"] += 1
                    send({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "TURN_CANCELLED"}},
                        },
                    })
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
                    break
            continue

        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"ECHO:{user_text}"}},
            },
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
'''


@pytest.fixture
def mock_acp_script(tmp_path: Path) -> Path:
    script = tmp_path / "mock_acp_server.py"
    script.write_text(MOCK_ACP_SERVER_CODE, encoding="utf-8")
    return script


def _parse_sse_body(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_ev = ""
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload = json.loads(line.split(":", 1)[1].strip())
            events.append((cur_ev or str(payload.get("type") or ""), payload))
    return events


def test_acp_persistent_multiturn_tools_config_cancel_and_framing(
    tmp_path: Path,
    mock_acp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MUJOLAB_CONFIG_DIR", str(tmp_path / "cfg"))
    mgr = ACPSessionManager()
    try:
        # 1. Register custom ACP agent & verify 0600 file permissions
        agent_info = mgr.register_custom_agent(
            agent_id="mock_acp",
            name="Mock ACP",
            command=[sys.executable, str(mock_acp_script)],
            description="Subprocess mock ACP server",
        )
        assert agent_info["id"] == "custom:mock_acp"
        assert agent_info["installed"] is True
        cfg_file = tmp_path / "cfg" / "acp_agents.json"
        assert cfg_file.is_file()
        assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600

        # Reject shell injection & shell executables
        with pytest.raises(ValueError):
            mgr.register_custom_agent(agent_id="bad1", name="Bad", command=["sh", "-c", "echo hi"])
        with pytest.raises(ValueError):
            mgr.register_custom_agent(agent_id="bad2", name="Bad", command=["my-agent", "--acp; rm -rf /"])

        # 2. Create session: verify initialize + session/new + configOptions + mcpServers passthrough
        snap = mgr.create_session("custom:mock_acp", auto_approve=False, studio_url="http://127.0.0.1:8765")
        sid = snap["session_id"]
        assert snap["remote_session_id"] == "mock-sid-1"
        assert snap["agent_info"]["name"] == "Mock ACP Agent"
        assert snap["models"]["currentModelId"] == "mock-model-a"
        assert snap["modes"]["currentModeId"] == "default"
        assert len(snap["config_options"]) == 3

        mcp_events = list(mgr.stream_prompt(sid, "INSPECT_MCP"))
        mcp_text = "".join(d.get("text", "") for ev, d in mcp_events if ev == "delta")
        mcp_list = json.loads(mcp_text)
        assert len(mcp_list) == 1
        assert mcp_list[0]["name"] == "mujolab"
        assert mcp_list[0]["args"] == ["-m", "studio.agent.mcp_server"]
        assert {"name": "MUJOLAB_STUDIO_URL", "value": "http://127.0.0.1:8765"} in mcp_list[0]["env"]

        # 3. Persistent multi-turn memory on SAME subprocess PID
        t1 = list(mgr.stream_prompt(sid, "REMEMBER:alpha_42"))
        t1_names = [e[0] for e in t1]
        assert "meta" in t1_names
        assert "thinking" in t1_names
        assert "plan" in t1_names
        assert "delta" in t1_names
        assert "done" in t1_names
        t1_delta = "".join(d.get("text", "") for ev, d in t1 if ev == "delta")
        assert "STORED:alpha_42|" in t1_delta
        pid1 = t1_delta.split("PID:")[1].split("|")[0]

        # 4. Live config update via session/set_config_option
        cfg_res = mgr.set_config(sid, "model", "mock-model-b")
        assert cfg_res["ok"] is True
        assert cfg_res["models"]["currentModelId"] == "mock-model-b"

        # 5. Turn 2 on SAME process sees Turn 1 memory AND updated model
        t2 = list(mgr.stream_prompt(sid, "RECALL"))
        t2_delta = "".join(d.get("text", "") for ev, d in t2 if ev == "delta")
        assert "RECALLED:alpha_42|" in t2_delta
        assert f"PID:{pid1}|" in t2_delta
        assert "MODEL:mock-model-b|" in t2_delta

        # 6. Tool calls -> tool_call, tool_result, state_sync, rich_card
        t3 = list(mgr.stream_prompt(sid, "RUN_TOOL_AND_CARD"))
        assert any(ev == "tool_call" and d["name"] == "set_physics_environment" for ev, d in t3)
        assert any(ev == "tool_result" and d["name"] == "set_physics_environment" and d["ok"] for ev, d in t3)
        assert any(ev == "state_sync" and d["tool"] == "set_physics_environment" for ev, d in t3)
        assert any(ev == "rich_card" and d["card_type"] == "sim2real_readiness" and d["data"]["grade"] == "A" for ev, d in t3)

        # 7. Defensive Content-Length framing support
        t4 = list(mgr.stream_prompt(sid, "USE_LSP_FRAMING:hello"))
        t4_delta = "".join(d.get("text", "") for ev, d in t4 if ev == "delta")
        assert "ECHO:USE_LSP_FRAMING:hello" in t4_delta

        # 8. session/cancel while a turn is running
        cancel_events: list[tuple[str, dict[str, Any]]] = []
        cancel_done = threading.Event()

        def _run_cancel_turn() -> None:
            for item in mgr.stream_prompt(sid, "WAIT_CANCEL", timeout_s=20.0):
                cancel_events.append(item)
            cancel_done.set()

        th = threading.Thread(target=_run_cancel_turn, daemon=True)
        th.start()
        time.sleep(0.15)
        mgr.cancel_turn(sid)
        assert cancel_done.wait(timeout=5.0)
        assert any(ev == "delta" and "TURN_CANCELLED" in d.get("text", "") for ev, d in cancel_events)
        assert any(ev == "done" and d.get("stop_reason") == "cancelled" for ev, d in cancel_events)

        # 9. Clean process termination
        sess = mgr.get_session(sid)
        proc = sess._proc
        assert proc is not None and proc.poll() is None
        assert mgr.close_session(sid) is True
        assert proc.poll() is not None
        assert mgr.list_sessions() == []

        # 10. Verify session/set_mode fallback when session/set_config_option returns -32601
        mgr.register_custom_agent(
            agent_id="mock_fallback",
            name="Mock Fallback",
            command=[sys.executable, str(mock_acp_script), "--mode-fallback"],
        )
        snap2 = mgr.create_session("custom:mock_fallback", attach_mcp=False)
        sid2 = snap2["session_id"]
        mode_res = mgr.set_config(sid2, "mode", "plan")
        assert mode_res["modes"]["currentModeId"] == "plan"
        assert mgr.close_session(sid2) is True
    finally:
        mgr.close_all()


def test_acp_interactive_permission_approval_and_auto_approve(
    tmp_path: Path,
    mock_acp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MUJOLAB_CONFIG_DIR", str(tmp_path / "cfg"))
    mgr = ACPSessionManager()
    try:
        mgr.register_custom_agent(
            agent_id="perm_bot",
            name="Perm Bot",
            command=[sys.executable, str(mock_acp_script)],
        )
        snap = mgr.create_session("custom:perm_bot", auto_approve=False, attach_mcp=False)
        sid = snap["session_id"]

        # Interactive hold -> respond_permission(option_id="allow_once", auto_approve_session=True)
        collected: list[tuple[str, dict[str, Any]]] = []
        perm_seen = threading.Event()
        perm_token_box: list[str] = []

        def _consume() -> None:
            for ev, data in mgr.stream_prompt(sid, "NEED_PERMISSION", timeout_s=20.0):
                collected.append((ev, data))
                if ev == "permission_request":
                    perm_token_box.append(str(data["request_id"]))
                    perm_seen.set()

        th = threading.Thread(target=_consume, daemon=True)
        th.start()
        assert perm_seen.wait(timeout=5.0), "Expected permission_request event"
        token = perm_token_box[0]
        reply = mgr.respond_permission(sid, token, option_id="allow_once", auto_approve_session=True)
        assert reply["ok"] is True
        assert reply["auto_approve"] is True
        th.join(timeout=5.0)
        assert not th.is_alive()

        delta1 = "".join(d.get("text", "") for ev, d in collected if ev == "delta")
        assert 'PERM_OUTCOME:{"optionId": "allow_once", "outcome": "selected"}' in delta1

        # Next permission turn must auto-approve without emitting permission_request!
        t2 = list(mgr.stream_prompt(sid, "NEED_PERMISSION", timeout_s=20.0))
        assert not any(ev == "permission_request" for ev, _ in t2)
        delta2 = "".join(d.get("text", "") for ev, d in t2 if ev == "delta")
        assert '"outcome": "selected"' in delta2
        assert '"optionId": "allow_once"' in delta2

        # Turn auto_approve back off and test cancellation / deny
        mgr.set_config(sid, "auto_approve", False)
        collected_deny: list[tuple[str, dict[str, Any]]] = []
        deny_seen = threading.Event()
        deny_box: list[str] = []

        def _consume_deny() -> None:
            for ev, data in mgr.stream_prompt(sid, "NEED_PERMISSION", timeout_s=20.0):
                collected_deny.append((ev, data))
                if ev == "permission_request":
                    deny_box.append(str(data["request_id"]))
                    deny_seen.set()

        th2 = threading.Thread(target=_consume_deny, daemon=True)
        th2.start()
        assert deny_seen.wait(timeout=5.0)
        mgr.respond_permission(sid, deny_box[0], cancelled=True)
        th2.join(timeout=5.0)
        delta3 = "".join(d.get("text", "") for ev, d in collected_deny if ev == "delta")
        assert 'PERM_OUTCOME:{"outcome": "cancelled"}' in delta3
    finally:
        mgr.close_all()


def test_fastapi_acp_routes_and_cli_bridge_agy_fields(
    tmp_path: Path,
    mock_acp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MUJOLAB_CONFIG_DIR", str(tmp_path / "cfg"))

    # Verify AgyCLIProvider & non-breaking CLIAgentInfo fields
    providers = CLI_AGENT_REGISTRY.detect_all()
    by_id = {p["id"]: p for p in providers}
    assert "agy" in by_id
    for p in providers:
        assert "acp_supported" in p
        assert "acp_command" in p and isinstance(p["acp_command"], list)
        assert p["protocol"] in ("acp", "stream-json", "cli")

    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    app = create_app(state=st, motions_dir=tmp_path / "motions")
    try:
        with TestClient(app) as client:
            r_agents = client.get("/api/agent/acp/agents")
            assert r_agents.status_code == 200
            agent_ids = {a["id"] for a in r_agents.json()["agents"]}
            assert {"agy", "gemini", "claude", "codex", "opencode"}.issubset(agent_ids)

            # Register custom ACP agent via API
            r_reg = client.post(
                "/api/agent/acp/agents/custom",
                json={
                    "id": "route_mock",
                    "name": "Route Mock ACP",
                    "command": [sys.executable, str(mock_acp_script)],
                    "description": "FastAPI route test agent",
                },
            )
            assert r_reg.status_code == 200, r_reg.text
            assert r_reg.json()["agent"]["id"] == "custom:route_mock"

            # Reject bad command
            assert (
                client.post(
                    "/api/agent/acp/agents/custom",
                    json={"id": "bad_cmd", "name": "Bad", "command": ["bash", "-c", "id"]},
                ).status_code
                == 400
            )

            # Create session
            r_sess = client.post(
                "/api/agent/acp/sessions",
                json={"agent_id": "custom:route_mock", "auto_approve": False, "attach_mcp": False},
            )
            assert r_sess.status_code == 200, r_sess.text
            sdata = r_sess.json()
            sid = sdata["session_id"]
            assert sdata["ok"] is True
            assert len(sdata["config_options"]) == 3

            # List sessions
            r_list = client.get("/api/agent/acp/sessions")
            assert r_list.status_code == 200
            assert any(s["session_id"] == sid for s in r_list.json()["sessions"])

            # Turn 1 + Turn 2 over SSE
            r_p1 = client.post(f"/api/agent/acp/sessions/{sid}/prompt", json={"message": "REMEMBER:route_token"})
            assert r_p1.status_code == 200
            evs1 = _parse_sse_body(r_p1.text)
            assert any(ev == "delta" and "STORED:route_token" in d.get("text", "") for ev, d in evs1)

            # Live config update via route
            r_cfg = client.post(f"/api/agent/acp/sessions/{sid}/config", json={"config_id": "mode", "value": "auto"})
            assert r_cfg.status_code == 200
            assert r_cfg.json()["modes"]["currentModeId"] == "auto"

            r_p2 = client.post(f"/api/agent/acp/sessions/{sid}/prompt", json={"message": "RECALL"})
            assert r_p2.status_code == 200
            evs2 = _parse_sse_body(r_p2.text)
            assert any(
                ev == "delta" and "RECALLED:route_token" in d.get("text", "") and "MODE:auto" in d.get("text", "")
                for ev, d in evs2
            )

            # Interactive permission route test
            perm_result_box: list[Any] = []

            def _post_perm_prompt() -> None:
                resp = client.post(f"/api/agent/acp/sessions/{sid}/prompt", json={"message": "NEED_PERMISSION"})
                perm_result_box.append(resp)

            th = threading.Thread(target=_post_perm_prompt, daemon=True)
            th.start()
            # Poll session snapshot until pending permission appears
            req_token = ""
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                cur_sessions = client.get("/api/agent/acp/sessions").json()["sessions"]
                mine = next((s for s in cur_sessions if s["session_id"] == sid), None)
                if mine and mine["pending_permissions"]:
                    req_token = mine["pending_permissions"][0]["request_id"]
                    break
                time.sleep(0.05)
            assert req_token, "Pending permission was not surfaced in session list"

            r_perm = client.post(
                f"/api/agent/acp/sessions/{sid}/permission",
                json={"request_id": req_token, "option_id": "allow_once", "allow_session": False},
            )
            assert r_perm.status_code == 200, r_perm.text
            th.join(timeout=5.0)
            assert perm_result_box and perm_result_box[0].status_code == 200
            evs_perm = _parse_sse_body(perm_result_box[0].text)
            assert any(ev == "permission_request" for ev, _ in evs_perm)
            assert any(ev == "delta" and '"optionId": "allow_once"' in d.get("text", "") for ev, d in evs_perm)

            # Cancel route
            r_cancel = client.post(f"/api/agent/acp/sessions/{sid}/cancel")
            assert r_cancel.status_code == 200
            assert r_cancel.json()["cancelled"] is True

            # Close session
            r_del = client.delete(f"/api/agent/acp/sessions/{sid}")
            assert r_del.status_code == 200
            assert r_del.json()["closed"] is True
            assert client.delete(f"/api/agent/acp/sessions/{sid}").status_code == 404

            # Delete custom agent via POST action=delete
            r_del_agent = client.post(
                "/api/agent/acp/agents/custom",
                json={"action": "delete", "id": "route_mock"},
            )
            assert r_del_agent.status_code == 200
            assert r_del_agent.json()["deleted"] is True
    finally:
        ACP_MANAGER.close_all()
        st.close()


def test_rl_eureka_acp_routing_direct_and_http_routes(
    tmp_path: Path,
    mock_acp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MUJOLAB_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("RL_DISABLE_LOCAL_GATEWAY", "1")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    ACP_MANAGER.register_custom_agent(
        agent_id="mock_eureka",
        name="Mock Eureka ACP",
        command=[sys.executable, str(mock_acp_script)],
    )
    try:
        # 1. Default planner_agent_id=None remains 100% backward compatible (rule_fallback when no HTTP key)
        p_default = plan_from_nl("优化闪身步 EUREKA_JSON")
        assert p_default["planner_source"] == "rule_fallback"

        # 2. Explicit planner_agent_id routes through ACP and sanitizes whitelist
        p_acp = plan_from_nl("优化闪身步 EUREKA_JSON", planner_agent_id="custom:mock_eureka")
        assert p_acp["planner_source"] == "acp_cli"
        assert p_acp["planner_model"] == "custom:mock_eureka"
        assert p_acp["policy_id"] == "l7_shanshenbu_acp_v4"
        assert p_acp["reward_overrides"]["sigma_q_lower"] == pytest.approx(0.019)
        assert p_acp["reward_overrides"]["w_feet_pos"] == pytest.approx(4.2)
        assert "forbidden_key" not in p_acp["reward_overrides"]

        # 3. FastAPI POST /api/rl/plan & POST /api/rl/nl_plan forward planner_agent_id cleanly
        st = AppState(
            motions_dir=tmp_path / "motions",
            exports_dir=tmp_path / "exports",
            policies_dir=tmp_path / "policies",
        )
        app = create_app(state=st, motions_dir=tmp_path / "motions")
        try:
            with TestClient(app) as client:
                for endpoint in ("/api/rl/plan", "/api/rl/nl_plan"):
                    resp = client.post(
                        endpoint,
                        json={
                            "instruction": "优化闪身步 EUREKA_JSON",
                            "planner_agent_id": "custom:mock_eureka",
                        },
                    )
                    assert resp.status_code == 200, resp.text
                    body = resp.json()
                    assert body["ok"] is True
                    assert body["planner_source"] == "acp_cli"
                    assert body["planner_model"] == "custom:mock_eureka"
                    assert body["reward_overrides"]["sigma_q_lower"] == pytest.approx(0.019)
        finally:
            st.close()
    finally:
        ACP_MANAGER.delete_custom_agent("custom:mock_eureka")
        ACP_MANAGER.close_all()


def test_acp_readonly_mcp_auto_approve_and_agy_tool_unwrapping() -> None:
    from studio.agent.acp_client import (
        ACPSession,
        _is_safe_readonly_permission,
        _normalize_permission_tool_call,
    )

    readonly_tc = {
        "sessionUpdate": "tool_call",
        "toolCallId": "tc_ro",
        "name": "call_mcp_tool",
        "title": "MCP Tool get_sim_telemetry",
        "args": {"ServerName": "mujolab", "ToolName": "get_sim_telemetry", "Arguments": {}},
    }
    is_safe, label = _is_safe_readonly_permission(readonly_tc)
    assert is_safe is True
    assert label == "get_sim_telemetry"

    mutating_tc = {
        "sessionUpdate": "tool_call",
        "toolCallId": "tc_mut",
        "name": "call_mcp_tool",
        "title": "MCP Tool set_physics_environment",
        "args": {
            "ServerName": "mujolab",
            "ToolName": "set_physics_environment",
            "Arguments": {"gravity_preset": "moon"},
        },
    }
    is_safe_mut, _ = _is_safe_readonly_permission(mutating_tc)
    assert is_safe_mut is False

    normalized = _normalize_permission_tool_call(mutating_tc)
    assert normalized["title"] == "mujolab · set_physics_environment"
    assert normalized["name"] == "set_physics_environment"
    assert normalized["rawInput"] == {"gravity_preset": "moon"}

    sess = ACPSession(
        local_id="acp_unit",
        agent_id="agy",
        agent_name="AGY",
        command=["agy", "acp"],
        auto_approve=False,
    )
    events = sess._translate_session_update(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "call_ro_1",
            "name": "call_mcp_tool",
            "title": "MCP Tool get_sim_telemetry",
            "status": "in_progress",
            "args": {"ServerName": "mujolab", "ToolName": "get_sim_telemetry", "Arguments": {}},
        }
    )
    assert events and events[0][0] == "tool_call"
    assert events[0][1]["name"] == "get_sim_telemetry"
    assert events[0][1]["title"] == "mujolab · get_sim_telemetry"
    assert events[0][1]["arguments"] == {}

    done_events = sess._translate_session_update(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "call_ro_1",
            "status": "completed",
            "rawOutput": {"ok": True, "model_id": "mujolab_sandbox_biped"},
        }
    )
    assert any(ev == "tool_result" and d["name"] == "get_sim_telemetry" and d["ok"] for ev, d in done_events)

    sent_responses: list[tuple[int | str, Any]] = []
    sess._send_response = lambda req_id, result=None, error=None: sent_responses.append((req_id, result or error))  # type: ignore[method-assign]
    sess._handle_permission_request(
        7,
        {
            "toolCall": readonly_tc,
            "options": [
                {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
            ],
        },
    )
    assert sent_responses == [(7, {"outcome": {"outcome": "selected", "optionId": "allow_once"}})]

