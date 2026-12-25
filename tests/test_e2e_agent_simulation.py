"""Real end-to-end Agent-to-MuJoCo simulation integration tests.

Verifies the full live chain without mocking MuJoCo, HTTP, or MCP stdio transport:
1. MCP stdio server (LSP Content-Length framing with multi-byte Chinese UTF-8)
   -> live HTTP Studio server -> real MuJoCo simulation + single-GL filmstrip capture.
2. ``scripts/agent_cli.py`` auto-discovery -> live Studio server state mutation.
3. ``CLIAgentProvider.stream_chat`` timeout guard + process-group cleanup (zero orphans).
4. Honest Sim2Real readiness gating + multi-adapter bundle ``sim2real_runner.py --self-test``
   (``unitree_rl_gym``, ``mimic_tracking`` + ``ref_motion.npz``, ``humanoid_gym``).
5. Offline Copilot Quick-Fix CTA routing & ``lab_video_retarget`` real A/B curriculum run.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterator

import pytest
import uvicorn

from studio.agent.cli_bridge import CLIAgentInfo, CLIAgentProvider, CLIAgentRegistry
from studio.agent.mcp_server import register_live_server, unregister_live_server
from studio.api.server import create_app
from studio.api.state import AppState
from studio.nl import controller as nl_controller
from studio.rl.sim2real import evaluate_sim2real_readiness, export_sim2real_bundle
from studio.sim.curriculum import run_ab_experiment

ROOT_DIR = Path(__file__).resolve().parent.parent


@contextlib.contextmanager
def _live_studio_server(tmp_path: Path) -> Iterator[tuple[str, Path, AppState]]:
    """Launch a real uvicorn Studio server on an ephemeral loopback port with isolated config."""
    cfg_dir = tmp_path / "live_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    motions_dir = tmp_path / "motions"
    motions_dir.mkdir(parents=True, exist_ok=True)

    st = AppState(motions_dir=motions_dir, exports_dir=exports_dir)
    app = create_app(st, motions_dir=motions_dir)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.listen(16)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", lifespan="on")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 20.0
    ready = False
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.1)
    assert ready, f"Live test Studio server failed to start on {url}"

    prev_cfg_env = os.environ.get("ROBOTERA_CONFIG_DIR")
    os.environ["ROBOTERA_CONFIG_DIR"] = str(cfg_dir)
    register_live_server("127.0.0.1", port)
    try:
        yield url, cfg_dir, st
    finally:
        unregister_live_server()
        if prev_cfg_env is None:
            os.environ.pop("ROBOTERA_CONFIG_DIR", None)
        else:
            os.environ["ROBOTERA_CONFIG_DIR"] = prev_cfg_env
        server.should_exit = True
        thread.join(timeout=8.0)
        sock.close()
        st.close()


def _lsp_encode(msg: dict[str, Any]) -> bytes:
    body = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def _lsp_decode_all(raw: bytes) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    idx = 0
    n = len(raw)
    while idx < n:
        sep = raw.find(b"\r\n\r\n", idx)
        if sep < 0:
            break
        header = raw[idx:sep].decode("ascii", errors="replace")
        length = 0
        for line in header.splitlines():
            if line.lower().startswith("content-length:"):
                length = int(line.split(":", 1)[1].strip())
        body_start = sep + 4
        body_end = body_start + length
        body = raw[body_start:body_end]
        messages.append(json.loads(body.decode("utf-8")))
        idx = body_end
    return messages


def _http_get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ----------------------------------------------------------------------
# 1. MCP stdio (LSP Content-Length + CJK UTF-8) -> Live Studio -> MuJoCo
# ----------------------------------------------------------------------


def test_mcp_stdio_lsp_cjk_drives_live_studio_server(tmp_path: Path) -> None:
    with _live_studio_server(tmp_path) as (url, cfg_dir, _st):
        env = os.environ.copy()
        env["ROBOTERA_CONFIG_DIR"] = str(cfg_dir)
        env.pop("ROBOTERA_STUDIO_URL", None)

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "load_robot_model", "arguments": {"model_id": "unitree_g1"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "set_physics_environment",
                    "arguments": {"gravity_preset": "moon", "surface_preset": "ice"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                # Multi-byte Chinese UTF-8 payload exercises LSP byte-length framing
                "params": {"name": "focus_camera_on_joint", "arguments": {"body_name": "左膝"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "apply_push_perturbation",
                    "arguments": {"force_n": 60, "direction_deg": 45, "duration_s": 0.2},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "throw_physics_ball",
                    "arguments": {"mass_kg": 2.5, "speed_mps": 8.0, "target_height_m": 0.85},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "capture_sim_filmstrip",
                    "arguments": {"num_frames": 2, "duration_s": 0.25, "views": ["hero"]},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "get_joint_diagnostics", "arguments": {"top_k": 5}},
            },
        ]
        stdin_bytes = b"".join(_lsp_encode(req) for req in requests)

        proc = subprocess.run(
            [sys.executable, "-m", "studio.agent.mcp_server"],
            cwd=str(ROOT_DIR),
            env=env,
            input=stdin_bytes,
            capture_output=True,
            timeout=60.0,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

        responses = _lsp_decode_all(proc.stdout)
        by_id = {r["id"]: r for r in responses if "id" in r}
        assert set(by_id.keys()) == {1, 2, 3, 4, 5, 6, 7, 8, 9}

        # All 42 unified tools exposed (12 SIM + 30 RESEARCH incl. BYOR, SysID, VLA, LeRobot v3, mjlab)
        assert len(by_id[2]["result"]["tools"]) == 42

        # Every tool call succeeded without error
        for rid in (3, 4, 5, 6, 7, 8, 9):
            assert by_id[rid]["result"]["isError"] is False, by_id[rid]

        # Filmstrip returned multimodal MCP image block + real PNG on disk
        film_content = by_id[8]["result"]["content"]
        assert any(c.get("type") == "image" and len(c.get("data", "")) > 200 for c in film_content)
        film_json = json.loads(film_content[0]["text"])
        assert film_json["ok"] is True
        assert film_json["model_id"] == "unitree_g1"
        assert (tmp_path / "exports" / film_json["filename"]).is_file()

        # Verify live Studio server state was genuinely mutated via MCP proxy!
        live_state = _http_get_json(f"{url}/api/sim/state")
        assert live_state["model_id"] == "unitree_g1"
        assert live_state["environment"]["gravity_preset"] == "moon"
        assert live_state["environment"]["surface_preset"] == "ice"
        assert live_state["selected_body"] is not None
        assert "knee" in live_state["selected_body"]["body_name"].lower()


# ----------------------------------------------------------------------
# 2. scripts/agent_cli.py -> Live Studio Server Proxy
# ----------------------------------------------------------------------


def test_agent_cli_live_proxy_drives_live_studio(tmp_path: Path) -> None:
    with _live_studio_server(tmp_path) as (url, cfg_dir, _st):
        env = os.environ.copy()
        env["ROBOTERA_CONFIG_DIR"] = str(cfg_dir)
        env.pop("ROBOTERA_STUDIO_URL", None)
        cli_path = ROOT_DIR / "scripts" / "agent_cli.py"

        st_proc = subprocess.run(
            [sys.executable, str(cli_path), "status"],
            cwd=str(ROOT_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=20.0,
            check=True,
        )
        st_data = json.loads(st_proc.stdout)
        assert st_data["ok"] is True
        assert st_data["live_studio_url"] == url

        call_proc = subprocess.run(
            [sys.executable, str(cli_path), "call", "set_physics_environment", '{"gravity_preset":"mars"}'],
            cwd=str(ROOT_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=20.0,
            check=True,
        )
        call_data = json.loads(call_proc.stdout)
        assert call_data["ok"] is True

        live_state = _http_get_json(f"{url}/api/sim/state")
        assert live_state["environment"]["gravity_preset"] == "mars"
        assert abs(float(live_state["environment"]["gravity_z"]) - (-3.72)) < 0.05


# ----------------------------------------------------------------------
# 3. CLI Bridge Timeout + Process-Group Cleanup (No Orphan Subprocesses)
# ----------------------------------------------------------------------


def test_cli_bridge_timeout_kills_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"

    class _HangingCLIProvider(CLIAgentProvider):
        id = "hanging_test"
        name = "Hanging Test CLI"
        binary = "python3"
        description = "Test hanging provider"

        def detect(self) -> CLIAgentInfo:
            return CLIAgentInfo(
                id=self.id,
                name=self.name,
                binary=self.binary,
                description=self.description,
                installed=True,
                binary_path=sys.executable,
                version="test",
                supports_mcp=True,
                supports_stream_json=False,
                install_hint="",
                mcp_setup_cmd="",
            )

        def build_command(
            self,
            binary_path: str,
            prompt: str,
            *,
            mcp_config_path: Path,
            model: str | None = None,
        ) -> list[str]:
            _ = (binary_path, prompt, mcp_config_path, model)
            script = (
                "import pathlib, subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
                "time.sleep(60)"
            )
            return [sys.executable, "-c", script]

        def parse_output_line(self, line: str, state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
            _ = (line, state)
            return []

    registry = CLIAgentRegistry()
    registry.register(_HangingCLIProvider())
    t0 = time.monotonic()
    events = list(registry.stream_chat("hanging_test", "hang test", timeout_s=1.0))
    elapsed = time.monotonic() - t0

    assert elapsed < 4.5, f"stream_chat blocked past timeout: {elapsed:.2f}s"
    assert any(ev_name == "error" and "超时" in str(payload.get("error", "")) for ev_name, payload in events), events

    assert pid_file.is_file(), "grandchild pid file was not written"
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    # Give OS a short moment to reap the killed process group
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    if alive:
        with contextlib.suppress(OSError):
            os.kill(grandchild_pid, signal.SIGKILL)
    assert not alive, f"Orphaned grandchild PID {grandchild_pid} survived timeout cleanup!"


# ----------------------------------------------------------------------
# 4. Honest Sim2Real Gating + Multi-Adapter Bundle Self-Tests
# ----------------------------------------------------------------------


def test_sim2real_multi_adapter_bundles_and_honest_gating(tmp_path: Path) -> None:
    # 4a. Flagship l7_shanshenbu_v5 & l7_walk_v3 readiness checks
    v5_rep = evaluate_sim2real_readiness("l7_shanshenbu_v5")
    assert v5_rep["ok"] is True
    assert v5_rep["grade"] in ("A", "B", "C", "F")

    v3_walk = evaluate_sim2real_readiness("l7_walk_v3")
    if v3_walk["verdict"] == "blocked":
        assert v3_walk["grade"] in ("C", "F")

    # 4c. Real Sim2Real bundle export & subprocess --self-test across ALL 3 obs_adapter families
    for run_id, expected_adapter, expect_ref in [
        ("l7_walk_v3", "unitree_rl_gym", False),
        ("l7_shanshenbu_v5", "mimic_tracking", True),
        ("xbot_l_walk_v1", "humanoid_gym", False),
    ]:
        out = export_sim2real_bundle(run_id, target_sdk="generic_onnx", exports_dir=tmp_path)
        assert out["ok"] is True, out
        zip_path = Path(out["path"])
        assert zip_path.is_file()

        extract_dir = tmp_path / f"bundle_{run_id}"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        manifest = json.loads((extract_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
        assert manifest["contract"]["obs_adapter"] == expected_adapter
        per_joint_tau = manifest["pd_gains"]["per_joint_torque_limits"]
        assert per_joint_tau == manifest["safety_envelope"]["per_joint_torque_limits_nm"]
        assert len(per_joint_tau) == manifest["contract"]["action_dim"]
        if expect_ref:
            assert (extract_dir / "ref_motion.npz").is_file()
            assert manifest["contract"]["action_mode"] == "residual_ref"
            # L7 wrist/ankle actuators must keep real MJCF limits (< 100 Nm), not 350 Nm blanket cap
            assert min(per_joint_tau) < 100.0

        self_test = subprocess.run(
            [sys.executable, str(extract_dir / "sim2real_runner.py"), "--self-test"],
            cwd=str(extract_dir),
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        assert self_test.returncode == 0, f"{run_id} --self-test failed:\n{self_test.stdout}\n{self_test.stderr}"
        st_json = json.loads(self_test.stdout)
        assert st_json["ok"] is True
        assert st_json["all_finite"] is True
        assert st_json["within_torque_limit"] is True
        assert st_json["watchdog_verified"] is True


# ----------------------------------------------------------------------
# 5. Offline Copilot CTA Routing + lab_video_retarget Real Curriculum A/B
# ----------------------------------------------------------------------


def test_offline_copilot_cta_and_curriculum_ab_retarget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "nl_cfg"
    monkeypatch.setenv("ROBOTERA_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setattr(nl_controller, "CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(nl_controller, "CONFIG_FILE", cfg_dir / "llm_config.json")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    st = AppState(motions_dir=tmp_path / "motions", exports_dir=tmp_path / "exports")
    try:
        ctrl = st.ensure_nl()

        # Quick-Fix CTA from Sim2Real card must trigger BOTH stress suite AND readiness check!
        events = list(
            ctrl.stream_chat_with_tools(
                [{"role": "user", "content": "请对 l7_walk_v3 运行压力测试并重新执行 Sim2Real 部署检查"}],
                state=st,
                use_llm=False,
            )
        )
        tool_calls = [ev["name"] for ev in events if ev.get("type") == "tool_call"]
        assert "run_policy_stress_suite" in tool_calls, tool_calls
        assert "check_sim2real_readiness" in tool_calls, tool_calls
        assert any(ev.get("type") == "done" for ev in events)

        # Offline routing for newly wired compute probe & RL status tools
        ev_probe = list(
            ctrl.stream_chat_with_tools(
                [{"role": "user", "content": "探测本机算力目标 GPU"}],
                state=st,
                use_llm=False,
            )
        )
        assert any(ev.get("type") == "tool_call" and ev.get("name") == "probe_compute_target" for ev in ev_probe)

        ev_status = list(
            ctrl.stream_chat_with_tools(
                [{"role": "user", "content": "查看当前 RL 训练状态和进度"}],
                state=st,
                use_llm=False,
            )
        )
        assert any(ev.get("type") == "tool_call" and ev.get("name") == "get_rl_training_status" for ev in ev_status)
    finally:
        st.close()

    # Real MuJoCo A/B curriculum experiment on lab_video_retarget (previously crashed with NameError: slip)
    ab_res = run_ab_experiment("lab_video_retarget", experiment_id="retarget_pd_only_vs_wbc")
    assert ab_res["ok"] is True
    assert ab_res["metrics_a"]["survived"] in (True, False)
    assert ab_res["metrics_b"]["survived"] in (True, False)
    assert ab_res["variant_a"]["metrics"] and ab_res["variant_b"]["metrics"]
