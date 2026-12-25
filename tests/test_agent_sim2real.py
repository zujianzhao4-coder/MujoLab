"""Verification tests for the Agent-to-Sim-to-Real pipeline.

Covers:
1. 7-gate Sim2Real Readiness evaluation (real L7 ONNX forward pass, failure & traversal guards)
2. Self-contained Sim2Real bundle export + real subprocess ``sim2real_runner.py --self-test``
3. Unified ResearchAgentExecutor (research tools + delegated MuJoCo SIM_TOOLS)
4. Zero-dependency JSON-RPC 2.0 MCP stdio server (protocol + CLI ``--list-tools`` + live stdio pipe)
5. FastAPI ``/api/sim2real/*`` and ``/api/agent/*`` routes
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from studio.agent.mcp_server import handle_jsonrpc_message
from studio.agent.research_tools import RESEARCH_TOOLS, ResearchAgentExecutor, get_all_tools
from studio.api import routes_agent
from studio.api.state import AppState
from studio.rl.sim2real import (
    SIM2REAL_TARGETS,
    evaluate_sim2real_readiness,
    export_sim2real_bundle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------
# 1. Sim2Real Readiness Gate
# ----------------------------------------------------------------------


def test_readiness_gate_l7_walk_v3() -> None:
    report = evaluate_sim2real_readiness("l7_walk_v3")
    assert report["ok"] is True
    assert report["run_id"] == "l7_walk_v3"
    assert report["policy_id"] == "l7_walk_v3"
    assert report["model_id"] == "robotera_l7"
    assert report["onnx_size_bytes"] > 0
    assert len(report["onnx_sha256"]) == 64

    # Verify SHA-256 matches actual file on disk
    actual_sha = _sha256_bytes(Path(report["onnx_path"]).read_bytes())
    assert report["onnx_sha256"] == actual_sha

    gates = {g["id"]: g for g in report["gates"]}
    expected_ids = {
        "onnx_integrity",
        "contract_alignment",
        "upright_stability",
        "velocity_tracking",
        "torque_margin",
        "disturbance_robustness",
        "safety_envelope",
    }
    assert set(gates.keys()) == expected_ids
    for g in gates.values():
        assert g["status"] in ("pass", "warn", "fail")
        assert g["name"]
        assert g["threshold"]
        assert g["detail"]

    assert gates["onnx_integrity"]["status"] == "pass"
    assert gates["onnx_integrity"]["measured"]["finite_output"] is True
    assert gates["contract_alignment"]["status"] == "pass"
    assert gates["upright_stability"]["status"] == "pass"
    assert gates["torque_margin"]["status"] == "pass"
    assert gates["disturbance_robustness"]["status"] == "pass"
    assert gates["safety_envelope"]["status"] == "pass"

    assert 0.0 <= report["score"] <= 100.0
    assert report["grade"] in ("A", "B", "C", "F")
    assert report["ready"] is True
    assert isinstance(report["recommendations"], list)

    env = report["safety_envelope"]
    for key in (
        "max_torque_nm",
        "max_action_clip",
        "soft_joint_margin_rad",
        "emergency_damping_kd",
        "watchdog_timeout_ms",
        "control_hz",
    ):
        assert key in env


def test_readiness_gate_detects_failures_and_corrupt_onnx(tmp_path: Path) -> None:
    # Real failing baseline policy (falls in Sim2Sim)
    base = evaluate_sim2real_readiness("baseline_pure_pd")
    base_gates = {g["id"]: g for g in base["gates"]}
    assert base_gates["upright_stability"]["status"] == "fail"
    assert base["ready"] is False

    # Installed policy without stress_test.json warns on disturbance_robustness
    xbot = evaluate_sim2real_readiness("xbot_l_walk_v1")
    xbot_gates = {g["id"]: g for g in xbot["gates"]}
    assert xbot_gates["onnx_integrity"]["status"] == "pass"
    assert xbot_gates["disturbance_robustness"]["status"] == "warn"

    # Synthetic corrupt ONNX file must fail gracefully without unhandled crash
    bad_dir = tmp_path / "corrupt_run"
    bad_dir.mkdir()
    (bad_dir / "policy.onnx").write_bytes(b"not-a-valid-onnx-protobuf")
    (bad_dir / "policy_meta.json").write_text(
        json.dumps({"policy_id": "corrupt_run", "obs_dim": 141, "action_dim": 12, "control_hz": 50.0}),
        encoding="utf-8",
    )
    corrupt_report = evaluate_sim2real_readiness(
        "corrupt_run",
        rl_outputs_dir=tmp_path,
        policies_dir=tmp_path / "empty_policies",
    )
    corrupt_gates = {g["id"]: g for g in corrupt_report["gates"]}
    assert corrupt_gates["onnx_integrity"]["status"] == "fail"
    assert corrupt_report["ready"] is False


@pytest.mark.parametrize("bad_id", ["../etc", "..", "/etc/passwd", "foo/bar", "a\\b", ""])
def test_readiness_rejects_path_traversal(bad_id: str) -> None:
    with pytest.raises(ValueError):
        evaluate_sim2real_readiness(bad_id)


def test_readiness_missing_run_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        evaluate_sim2real_readiness("nonexistent_policy_run_9999")


# ----------------------------------------------------------------------
# 2. Sim2Real Bundle Export & Real Standalone Runner Execution
# ----------------------------------------------------------------------


def test_export_sim2real_bundle_and_execute_runner_self_test(tmp_path: Path) -> None:
    res = export_sim2real_bundle(
        "l7_walk_v3",
        target_sdk="robotera_sdk",
        exports_dir=tmp_path,
    )
    assert res["ok"] is True
    assert res["run_id"] == "l7_walk_v3"
    assert res["target_sdk"] == "robotera_sdk"
    assert res["download_url"] == f"/api/exports/{res['filename']}"

    zip_path = Path(res["path"])
    assert zip_path.is_file()
    assert res["size_bytes"] == zip_path.stat().st_size
    assert res["sha256"] == _sha256_bytes(zip_path.read_bytes())

    expected_files = {
        "policy.onnx",
        "deploy_manifest.json",
        "joint_mapping.yaml",
        "sim2real_runner.py",
        "VERIFICATION_REPORT.md",
    }
    assert set(res["files"]) == expected_files

    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert set(zf.namelist()) == expected_files
        zf.extractall(extract_dir)

    # Validate manifest JSON & ONNX SHA-256 integrity
    manifest = json.loads((extract_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0"
    assert manifest["run_id"] == "l7_walk_v3"
    assert manifest["target_sdk"] == "robotera_sdk"
    onnx_sha = _sha256_bytes((extract_dir / "policy.onnx").read_bytes())
    assert manifest["onnx_sha256"] == onnx_sha
    assert manifest["contract"]["obs_dim"] == 141
    assert manifest["contract"]["action_dim"] == 12

    # Validate joint_mapping.yaml parses cleanly
    joint_map = yaml.safe_load((extract_dir / "joint_mapping.yaml").read_text(encoding="utf-8"))
    assert joint_map["policy_id"] == "l7_walk_v3"
    assert len(joint_map["joints"]) == 12
    assert joint_map["joints"][0]["name"] == "left_hip_roll_joint"

    # Validate VERIFICATION_REPORT.md contains SHA-256 and score
    report_md = (extract_dir / "VERIFICATION_REPORT.md").read_text(encoding="utf-8")
    assert onnx_sha in report_md
    assert "Sim2Real Verification Report" in report_md

    # Actually execute the generated sim2real_runner.py --self-test in a real subprocess!
    proc = subprocess.run(
        [sys.executable, str(extract_dir / "sim2real_runner.py"), "--self-test"],
        cwd=str(extract_dir),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"sim2real_runner.py --self-test failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    self_test_out = json.loads(proc.stdout)
    assert self_test_out["ok"] is True
    assert self_test_out["target_sdk"] == "robotera_sdk"
    assert self_test_out["adapter_class"] == "RoboteraSDKBridge"
    assert self_test_out["steps"] == 10
    assert self_test_out["all_finite"] is True
    assert self_test_out["within_torque_limit"] is True
    assert self_test_out["watchdog_verified"] is True


def test_export_all_target_sdks_produce_valid_python(tmp_path: Path) -> None:
    for sdk_key in SIM2REAL_TARGETS:
        res = export_sim2real_bundle("l7_walk_v3", target_sdk=sdk_key, exports_dir=tmp_path)
        with zipfile.ZipFile(res["path"], "r") as zf:
            runner_src = zf.read("sim2real_runner.py").decode("utf-8")
        ast.parse(runner_src)
        assert SIM2REAL_TARGETS[sdk_key]["adapter_class"] in runner_src

    with pytest.raises(ValueError):
        export_sim2real_bundle("l7_walk_v3", target_sdk="invalid_sdk_xyz", exports_dir=tmp_path)


# ----------------------------------------------------------------------
# 3. Unified ResearchAgentExecutor
# ----------------------------------------------------------------------


def test_research_agent_executor_unified_tools(tmp_path: Path) -> None:
    st = AppState(exports_dir=tmp_path)
    try:
        executor = ResearchAgentExecutor(st)

        # 1. inspect_local_environment
        env_res = executor.execute("inspect_local_environment", {"categories": ["runtime"]})
        assert env_res["ok"] is True
        assert "readiness" in env_res
        assert "components" in env_res

        # 2. list_compute_targets & probe_compute_target
        comp_res = executor.execute("list_compute_targets", {})
        assert comp_res["ok"] is True
        assert comp_res["count"] >= 1
        first_target_id = comp_res["targets"][0]["id"]

        probe_res = executor.execute("probe_compute_target", {"target_id": first_target_id})
        assert probe_res["ok"] is True
        assert probe_res["reachable"] is True

        # 3. propose_rl_experiment & start_rl_training (dry_run) & get_rl_training_status
        plan_res = executor.execute(
            "propose_rl_experiment",
            {"instruction": "提升 L7 行走速度追踪并减小打滑", "run_id": "l7_walk_v3"},
        )
        assert plan_res["ok"] is True

        dry_res = executor.execute(
            "start_rl_training",
            {"task": "walk", "iterations": 50, "num_envs": 1024, "dry_run": True},
        )
        assert dry_res["ok"] is True
        assert dry_res["dry_run"] is True
        assert dry_res["validated"] is True

        status_res = executor.execute("get_rl_training_status", {"run_id": "l7_walk_v3"})
        assert status_res["ok"] is True
        assert status_res["runs_count"] >= 1
        assert status_res["run_detail"]["run_id"] == "l7_walk_v3"

        # 4. check_sim2real_readiness
        ready_res = executor.execute("check_sim2real_readiness", {"run_id": "l7_walk_v3"})
        assert ready_res["ok"] is True
        assert len(ready_res["gates"]) == 7

        # 5. export_sim2real_bundle
        exp_res = executor.execute(
            "export_sim2real_bundle",
            {"run_id": "l7_walk_v3", "target_sdk": "generic_onnx"},
        )
        assert exp_res["ok"] is True
        assert Path(exp_res["path"]).is_file()

        # 6. Delegated SIM_TOOL: get_sim_telemetry
        tel_res = executor.execute("get_sim_telemetry", {})
        assert tel_res["ok"] is True
        assert "model_id" in tel_res
        assert "base_z" in tel_res

        # 7. Unknown tool handled gracefully
        bad_res = executor.execute("nonexistent_tool_xyz", {})
        assert bad_res["ok"] is False
    finally:
        st.close()


# ----------------------------------------------------------------------
# 4. MCP JSON-RPC 2.0 Server (Programmatic + CLI + Stdio Pipe)
# ----------------------------------------------------------------------


def test_mcp_jsonrpc_protocol_and_cli(tmp_path: Path) -> None:
    st = AppState(exports_dir=tmp_path)
    try:
        executor = ResearchAgentExecutor(st)

        # initialize
        init_resp = handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            executor,
        )
        assert init_resp is not None
        assert init_resp["id"] == 1
        assert init_resp["result"]["serverInfo"]["name"] == "mujolab"
        assert "tools" in init_resp["result"]["capabilities"]

        # notifications/initialized produces no response
        notif_resp = handle_jsonrpc_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            executor,
        )
        assert notif_resp is None

        # ping
        ping_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}, executor)
        assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

        # tools/list
        list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, executor)
        assert list_resp is not None
        mcp_tools = list_resp["result"]["tools"]
        tool_names = {t["name"] for t in mcp_tools}
        assert len(mcp_tools) == len(get_all_tools())
        assert "get_sim_telemetry" in tool_names
        assert "check_sim2real_readiness" in tool_names
        assert "export_sim2real_bundle" in tool_names
        assert "inspect_local_environment" in tool_names

        # tools/call on check_sim2real_readiness
        call_resp = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "check_sim2real_readiness", "arguments": {"run_id": "l7_walk_v3"}},
            },
            executor,
        )
        assert call_resp is not None
        assert call_resp["result"]["isError"] is False
        parsed_body = json.loads(call_resp["result"]["content"][0]["text"])
        assert parsed_body["ok"] is True
        assert parsed_body["run_id"] == "l7_walk_v3"
        assert len(parsed_body["gates"]) == 7

        # unknown method -> -32601
        err_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 5, "method": "unknown/method"}, executor)
        assert err_resp is not None
        assert err_resp["error"]["code"] == -32601
    finally:
        st.close()

    iso_env = os.environ.copy()
    iso_env["ROBOTERA_CONFIG_DIR"] = str(tmp_path / "mcp_cfg")
    iso_env.pop("ROBOTERA_STUDIO_URL", None)

    # Real CLI execution: python -m studio.agent.mcp_server --list-tools
    cli_proc = subprocess.run(
        [sys.executable, "-m", "studio.agent.mcp_server", "--list-tools"],
        cwd=str(ROOT_DIR),
        env=iso_env,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    cli_tools = json.loads(cli_proc.stdout)
    cli_names = {t["name"] for t in cli_tools}
    assert len(cli_tools) >= len(RESEARCH_TOOLS) + 12
    assert "check_sim2real_readiness" in cli_names
    assert "get_sim_telemetry" in cli_names

    # Real stdio JSON-RPC pipe execution
    stdio_input = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "tools/call",
                    "params": {"name": "check_sim2real_readiness", "arguments": {"run_id": "l7_walk_v3"}},
                }
            ),
        ]
    ) + "\n"
    pipe_proc = subprocess.run(
        [sys.executable, "-m", "studio.agent.mcp_server"],
        cwd=str(ROOT_DIR),
        env=iso_env,
        input=stdio_input,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert pipe_proc.returncode == 0, pipe_proc.stderr
    lines = [ln for ln in pipe_proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 3
    r_init, r_list, r_call = (json.loads(ln) for ln in lines)
    assert r_init["id"] == 10
    assert r_list["id"] == 11 and len(r_list["result"]["tools"]) >= 21
    assert r_call["id"] == 12 and r_call["result"]["isError"] is False


# ----------------------------------------------------------------------
# 5. FastAPI Routes (/api/sim2real/* & /api/agent/*)
# ----------------------------------------------------------------------


def test_fastapi_agent_and_sim2real_routes(tmp_path: Path) -> None:
    st = AppState(exports_dir=tmp_path)
    app = FastAPI()
    app.include_router(routes_agent.build_router(st))
    client = TestClient(app)
    try:
        # GET /api/sim2real/targets
        r_targets = client.get("/api/sim2real/targets")
        assert r_targets.status_code == 200
        d_targets = r_targets.json()
        assert d_targets["ok"] is True
        assert set(d_targets["target_ids"]) == set(SIM2REAL_TARGETS.keys())

        # GET & POST /api/sim2real/check/{run_id}
        r_chk_get = client.get("/api/sim2real/check/l7_walk_v3")
        assert r_chk_get.status_code == 200
        assert r_chk_get.json()["ready"] is True

        r_chk_post = client.post("/api/sim2real/check/l7_walk_v3")
        assert r_chk_post.status_code == 200
        assert len(r_chk_post.json()["gates"]) == 7

        # Error mappings: traversal -> 400, missing -> 404
        assert client.get("/api/sim2real/check/foo/bar").status_code == 400
        assert client.get("/api/sim2real/check/does_not_exist_xyz").status_code == 404

        # POST /api/sim2real/export/{run_id}
        r_exp = client.post("/api/sim2real/export/l7_walk_v3", json={"target_sdk": "unitree_sdk2"})
        assert r_exp.status_code == 200
        d_exp = r_exp.json()
        assert d_exp["ok"] is True
        assert d_exp["target_sdk"] == "unitree_sdk2"
        assert Path(d_exp["path"]).is_file()

        assert client.post("/api/sim2real/export/l7_walk_v3", json={"target_sdk": "bogus"}).status_code == 400

        # GET /api/agent/tools
        r_tools = client.get("/api/agent/tools")
        assert r_tools.status_code == 200
        d_tools = r_tools.json()
        assert d_tools["ok"] is True
        assert d_tools["research_tools_count"] == len(RESEARCH_TOOLS)
        assert d_tools["count"] >= len(RESEARCH_TOOLS) + 12

        # POST /api/agent/execute
        r_exec1 = client.post(
            "/api/agent/execute",
            json={"tool": "check_sim2real_readiness", "arguments": {"run_id": "l7_walk_v3"}},
        )
        assert r_exec1.status_code == 200
        assert r_exec1.json()["ok"] is True

        r_exec2 = client.post("/api/agent/execute", json={"tool": "get_sim_telemetry", "arguments": {}})
        assert r_exec2.status_code == 200
        assert r_exec2.json()["ok"] is True

        assert client.post("/api/agent/execute", json={"tool": ""}).status_code == 400

        # GET /api/agent/pipeline
        r_pipe = client.get("/api/agent/pipeline")
        assert r_pipe.status_code == 200
        d_pipe = r_pipe.json()
        assert d_pipe["ok"] is True
        for stage_key in ("env", "sim", "compute", "rl", "sim2real"):
            assert stage_key in d_pipe
            assert stage_key in d_pipe["stages"]
    finally:
        st.close()
