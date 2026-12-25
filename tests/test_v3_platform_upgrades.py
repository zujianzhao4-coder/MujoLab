"""Comprehensive end-to-end tests for MujoLab v3 platform upgrades:
1. BYOR Asset Compiler & Dynamic Custom Robot Registry (URDF/XML -> MjSpec clean MJCF)
2. Universal Policy Contract Engine (Isaac Lab / deploy.yaml) & Time-Travel Rewind Debugger
3. Real2Sim Hardware Log Replay & Bounded TRF SysID Dynamics Calibration (+ ±2σ DR bounds)
4. MjSpec Scene Composer, Multi-Modal Teleop Hub, True LeRobot v3.0 (+ GR00T), & VLA Sandbox
5. Cross-Robot mjlab Scaffold, Real SDK Bridges, Interop Exports (Rerun/MCAP/.mjz), CLI & 42 MCP Tools
"""

from __future__ import annotations

import http.server
import io
import json
import py_compile
import threading
import zipfile
from pathlib import Path

import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.agent.research_tools import ResearchAgentExecutor, get_all_tools
from studio.api.server import create_app
from studio.api.state import AppState
from studio.assets.compiler import (
    delete_custom_robot,
    export_clean_asset_zip,
    import_custom_robot,
    inspect_asset_diagnostics,
)
from studio.core.interop_export import export_live_mjz, export_mcap_or_foxglove, export_rerun_artifact
from studio.core.lerobot_v3 import LeRobotV3SessionManager
from studio.core.registry import BUILTIN_SANDBOX_MODEL_ID, get_model_spec
from studio.policy.contract import PolicyContractSpec, build_declarative_obs, parse_external_contract
from studio.policy.vla_client import VLAEvaluator
from studio.rl.scaffold import generate_mjlab_scaffold
from studio.rl.sim2real import _render_target_adapter_code
from studio.scene.composer import compose_scene_mjcf, ensure_so101_sandbox_model
from studio.sysid.log_loader import generate_demo_real_log, load_real_log_bytes
from studio.sysid.solver import run_sysid_calibration


BROKEN_URDF = """<?xml version="1.0"?>
<robot name="pytest_broken_arm">
  <link name="base_link">
    <visual><geometry><cylinder radius="0.06" length="0.08"/></geometry></visual>
    <collision><geometry><cylinder radius="0.06" length="0.08"/></geometry></collision>
  </link>
  <link name="arm_1">
    <inertial><mass value="0.0"/><inertia ixx="0" iyy="0" izz="0" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.14"/><geometry><box size="0.05 0.05 0.28"/></geometry></visual>
    <collision><origin xyz="0 0 0.14"/><geometry><box size="0.05 0.05 0.28"/></geometry></collision>
  </link>
  <joint name="shoulder_pitch" type="revolute">
    <parent link="base_link"/><child link="arm_1"/>
    <origin xyz="0 0 0.04"/><axis xyz="0 1 0"/>
    <limit lower="-1.8" upper="1.8" effort="40" velocity="6"/>
  </joint>
  <link name="arm_2">
    <inertial><mass value="0.5"/><inertia ixx="0.002" iyy="0.002" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.12"/><geometry><box size="0.04 0.04 0.24"/></geometry></visual>
    <collision><origin xyz="0 0 0.12"/><geometry><box size="0.04 0.04 0.24"/></geometry></collision>
  </link>
  <joint name="elbow_pitch" type="revolute">
    <parent link="arm_1"/><child link="arm_2"/>
    <origin xyz="0 0 0.26"/><axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="30" velocity="8"/>
  </joint>
</robot>
"""


def test_byor_compiler_fixes_broken_urdf_and_prevents_zip_slip(tmp_path: Path) -> None:
    res = import_custom_robot(
        filename="pytest_broken_arm.urdf",
        file_bytes=BROKEN_URDF.encode("utf-8"),
        name="pytest_broken_arm",
        auto_fix=True,
        root_dir=tmp_path,
    )
    assert res["ok"] is True
    assert res["model_id"] == "custom:pytest_broken_arm"
    after = res["after_audit"]
    assert after["rest_self_contact_count"] == 0
    assert after["stats"]["nu"] >= 2
    assert after["score"] >= 80.0
    assert len(after["inertia_ellipsoids"]) >= 2

    # Verify dynamic resolution under custom root_dir and valid MuJoCo compilation
    spec = get_model_spec("custom:pytest_broken_arm", root_dir=tmp_path)
    assert spec is not None
    clean_xml = tmp_path / spec.rel_path
    assert clean_xml.is_file()
    m = mujoco.MjModel.from_xml_path(str(clean_xml))
    assert m.nu >= 2
    assert m.nkey >= 1

    # Zip-slip traversal must be strictly rejected
    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../evil.xml", "<mujoco/>")
    with pytest.raises(ValueError, match="非法路径"):
        import_custom_robot(
            filename="evil.zip",
            file_bytes=bad_zip.getvalue(),
            name="evil_bot",
            root_dir=tmp_path,
        )

    # Clean delete
    del_res = delete_custom_robot("pytest_broken_arm", root_dir=tmp_path)
    assert del_res["deleted"] is True
    assert get_model_spec("custom:pytest_broken_arm", root_dir=tmp_path) is None


def test_declarative_policy_contract_importers_and_xyzw_conversion() -> None:
    isaac_yaml = """
sim:
  dt: 0.005
decimation: 4
observations:
  policy:
    history_length: 2
    base_ang_vel: {scale: 0.25}
    projected_gravity: {scale: 1.0}
    velocity_commands: {scale: [2.0, 2.0, 0.25]}
    joint_pos_rel: {scale: 1.0}
    joint_vel: {scale: 0.05}
    last_action: {scale: 1.0}
actions:
  joint_pos:
    scale: 0.25
    joint_names: [left_hip_pitch_joint, right_hip_pitch_joint]
"""
    parsed_isaac = parse_external_contract(isaac_yaml, model_id="unitree_g1")
    assert parsed_isaac["detected_format"] == "isaac_lab_env_yaml"
    assert parsed_isaac["contract"]["quat_order"] == "xyzw"
    assert parsed_isaac["contract"]["decimation"] == 4
    assert parsed_isaac["contract"]["frame_stack"] == 2

    deploy_yaml = """
simulation_dt: 0.002
control_decimation: 10
kps: [150, 150]
kds: [8, 8]
default_angles: [0.1, -0.1]
joint_names: [j0, j1]
action_scale: 0.25
"""
    parsed_dep = parse_external_contract(deploy_yaml)
    assert parsed_dep["detected_format"] == "deploy_yaml"
    assert parsed_dep["contract"]["kp"] == [150.0, 150.0]

    # Verify wxyz vs xyzw quaternion channel & joint sign override
    spec_xyzw = PolicyContractSpec.from_dict(
        {
            "quat_order": "xyzw",
            "source_joint_names": ["j0", "j1"],
            "joint_sign_override": {"j1": -1.0},
            "observations": [
                {"name": "base_quat", "scale": 1.0},
                {"name": "joint_pos_rel", "scale": 1.0},
            ],
        }
    )
    obs, labels = build_declarative_obs(
        spec_xyzw,
        q=np.array([0.3, 0.4]),
        dq=np.zeros(2),
        default_dof=np.zeros(2),
        last_action=np.zeros(2),
        quat_wxyz=np.array([0.9, 0.1, 0.2, 0.3]),
        omega=np.zeros(3),
        base_lin_vel=np.zeros(3),
        cmd_vel=np.zeros(3),
        phase=0.0,
    )
    assert labels[:4] == ["quat.x", "quat.y", "quat.z", "quat.w"]
    assert np.allclose(obs[:4], [0.1, 0.2, 0.3, 0.9], atol=1e-5)
    assert np.allclose(obs[4:6], [0.3, -0.4], atol=1e-5)


def test_policy_time_travel_rewind_and_channels_on_real_onnx(tmp_path: Path) -> None:
    st = AppState(motions_dir=tmp_path / "m", exports_dir=tmp_path / "e")
    try:
        runner = st.ensure_policy()
        policies = runner.list_policies()
        if not policies:
            pytest.skip("No pretrained ONNX policies present in policies/")
        pid = policies[0]["policy_id"]
        runner.load(pid)
        runner.step(12)

        rw_st = runner.rewind_status()
        assert rw_st["count"] == 12
        assert rw_st["cursor"] == 11

        # Scrub backward to step 4 and verify exact restoration
        scrub = runner.rewind_scrub(4)
        assert scrub["rewind"]["cursor"] == 4
        t4 = scrub["state"]["sim_time"]
        assert t4 > 0.0
        assert len(scrub["channels"]["obs_channels"]) > 0

        # Step back 1 and forward 1
        back = runner.rewind_step(-1)
        assert back["rewind"]["cursor"] == 3
        fwd = runner.rewind_step(1)
        assert fwd["rewind"]["cursor"] == 4
        assert fwd["state"]["sim_time"] == pytest.approx(t4, abs=1e-5)
    finally:
        st.close()


def test_real2sim_sysid_recovers_delay_and_reduces_rmse(tmp_path: Path) -> None:
    # Generate perturbed 'pseudo-real' log on built-in zero-mesh biped
    log = generate_demo_real_log(
        BUILTIN_SANDBOX_MODEL_ID,
        duration_s=1.0,
        control_hz=50.0,
        true_damping_scale=1.8,
        true_armature_scale=1.9,
        true_frictionloss=0.7,
        true_delay_steps=1,
        noise_std=0.0005,
    )
    assert log.n_frames >= 40

    # Also test CSV roundtrip parsing
    csv_buf = io.StringIO()
    cols = ["t"] + [f"q_{j}" for j in log.joint_names[:3]] + [f"u_{a}" for a in log.actuator_names[:3]]
    csv_buf.write(",".join(cols) + "\n")
    for k in range(15):
        row = [f"{log.timestamps[k]:.4f}"] + [f"{log.qpos_real[k, i]:.5f}" for i in range(3)] + [f"{log.ctrl_cmd[k, i]:.5f}" for i in range(3)]
        csv_buf.write(",".join(row) + "\n")
    csv_log = load_real_log_bytes(
        filename="bench.csv",
        file_bytes=csv_buf.getvalue().encode("utf-8"),
        model_id=BUILTIN_SANDBOX_MODEL_ID,
    )
    assert csv_log.n_frames == 15

    # Run bounded TRF SysID calibration
    res = run_sysid_calibration(log, max_nfev=25, export_xml=True, exports_dir=tmp_path)
    assert res["ok"] is True
    assert res["best_delay_steps"] == 1
    assert res["after_rmse_deg"] < res["before_rmse_deg"] * 0.5
    assert res["rmse_reduction_pct"] > 50.0
    assert "damping_scale" in res["dr_bounds_2sigma"]
    assert res["calibrated_xml"] is not None
    cal_path = Path(res["calibrated_xml"]["path"])
    assert cal_path.is_file()
    mujoco.MjModel.from_xml_path(str(cal_path))


def test_scene_composer_lerobot_v3_and_vla_http_server(tmp_path: Path) -> None:
    # 1. Materialize SO-101 tabletop scene + stairs scene in tmp_path
    so = ensure_so101_sandbox_model(root_dir=tmp_path)
    assert Path(so["xml_path"]).is_file()
    m_so = mujoco.MjModel.from_xml_path(so["xml_path"])
    assert m_so.ncam == 3
    assert m_so.nu == 7

    stairs = compose_scene_mjcf(
        base_model_id=BUILTIN_SANDBOX_MODEL_ID,
        preset_id="stairs_course",
        root_dir=tmp_path,
    )
    assert Path(stairs["xml_path"]).is_file()
    assert len(stairs["added_objects"]) >= 5

    # 2. Multi-episode true LeRobot v3.0 + GR00T modality export
    st = AppState(motions_dir=tmp_path / "m", exports_dir=tmp_path / "e")
    try:
        studio = st.ensure_studio()
        mgr = LeRobotV3SessionManager(exports_dir=tmp_path / "e")
        mgr.configure_session(dataset_name="pytest_v3", fps=15.0)
        mgr.record_demo_episode(studio, duration_sec=0.6, task_description="pick red cube", outcome="success", render_cameras=True, width=64, height=48)
        mgr.record_demo_episode(studio, duration_sec=0.6, task_description="recover dropped cube", outcome="recovery", render_cameras=True, width=64, height=48)
        exp = mgr.export_v3_zip(include_groot_modality=True, exports_dir=tmp_path / "e")
        assert exp["ok"] is True
        assert exp["episodes"] == 2
        assert exp["codebase_version"] == "v3.0"
        with zipfile.ZipFile(exp["path"], "r") as zf:
            names = set(zf.namelist())
            assert "meta/info.json" in names
            assert "meta/stats.json" in names
            assert "meta/modality.json" in names
            assert any(n.startswith("meta/tasks.") for n in names)
            assert any(n.startswith("meta/episodes/chunk-000/file-000.") for n in names)
            assert any(n.startswith("data/chunk-000/file-000.") for n in names)
            info = json.loads(zf.read("meta/info.json").decode("utf-8"))
            assert info["codebase_version"] == "v3.0"
            assert info["total_episodes"] == 2
            modality = json.loads(zf.read("meta/modality.json").decode("utf-8"))
            assert "state" in modality and "action" in modality
    finally:
        st.close()

    # 3. VLA Evaluator: local mock + real loopback HTTP JSON VLA server + SSRF guard
    vla = VLAEvaluator()
    with pytest.raises(ValueError, match="云元数据"):
        vla.configure(protocol="lerobot_http", endpoint_url="http://169.254.169.254/latest")

    vla.configure(protocol="mock_local_chunk", prompt="pick up the red cube")
    bench = vla.run_benchmark(episodes=2, max_chunks=3)
    assert bench["ok"] is True
    assert bench["episodes"] == 2
    assert len(bench["chunk_path_3d"]) > 0

    # Spin up tiny real HTTP VLA server on localhost
    class _VlaHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(n).decode("utf-8"))
            resp = json.dumps({"actions": [[0.0, 0.5, 1.0, 0.9, 0.0, 0.01, 0.01]] * 4}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _VlaHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        vla.configure(protocol="lerobot_http", endpoint_url=f"http://127.0.0.1:{port}/act", action_horizon=4)
        http_res = vla.run_benchmark(episodes=1, max_chunks=2, render_images=False)
        assert http_res["ok"] is True
        assert http_res["protocol"] == "lerobot_http"
    finally:
        srv.shutdown()
        srv.server_close()


def test_mjlab_scaffold_real_bridges_interop_and_mcp_api(tmp_path: Path) -> None:
    # 1. Cross-robot mjlab scaffold on built-in sandbox biped
    sc = generate_mjlab_scaffold(
        model_id=BUILTIN_SANDBOX_MODEL_ID,
        task_type="velocity_rough",
        sysid_dr_bounds={"damping_scale": [0.8, 1.4]},
        exports_dir=tmp_path,
    )
    assert sc["ok"] is True
    assert sc["joint_count"] == 21
    with zipfile.ZipFile(sc["path"], "r") as zf:
        names = set(zf.namelist())
        assert any(n.endswith("pyproject.toml") for n in names)
        assert any(n.endswith("robot_constants.py") for n in names)
        assert any(n.endswith("env_cfgs.py") for n in names)
        assert any(n.endswith("deploy_contract.yaml") for n in names)

    # 2. All 4 hardware SDK bridges compile cleanly & contain ZERO NotImplementedError stubs
    for sdk in ("generic_onnx", "robotera_sdk", "unitree_sdk2", "ros2_control"):
        cls_name, src = _render_target_adapter_code(sdk)
        assert "NotImplementedError" not in src, f"{cls_name} still contains stub NotImplementedError"
        tmp_py = tmp_path / f"{sdk}_bridge.py"
        tmp_py.write_text("from typing import Any\nimport json, time\nimport numpy as np\nclass HardwareBridge: pass\nclass RobotState: pass\nclass DryRunMockBridge: pass\n" + src, encoding="utf-8")
        py_compile.compile(str(tmp_py), doraise=True)

    # 3. Interop exports (Rerun / MCAP / .mjz) & FastAPI routes + 42 MCP tools
    st = AppState(motions_dir=tmp_path / "m", exports_dir=tmp_path / "e")
    try:
        studio = st.ensure_studio()
        rr_res = export_rerun_artifact(studio, duration_sec=0.5, fps=15.0, exports_dir=tmp_path / "e")
        assert Path(rr_res["path"]).is_file()
        mc_res = export_mcap_or_foxglove(studio, duration_sec=0.5, fps=15.0, exports_dir=tmp_path / "e")
        assert Path(mc_res["path"]).is_file()
        mjz_res = export_live_mjz(BUILTIN_SANDBOX_MODEL_ID, exports_dir=tmp_path / "e")
        assert Path(mjz_res["path"]).is_file() and mjz_res["filename"].endswith(".mjz")

        # 42 unified MCP tools & live FastAPI routes
        assert len(get_all_tools()) == 42
        executor = ResearchAgentExecutor(st)
        sc_mcp = executor.execute("generate_mjlab_scaffold", {"model_id": BUILTIN_SANDBOX_MODEL_ID})
        assert sc_mcp["ok"] is True

        app = create_app(state=st, motions_dir=tmp_path / "m")
        client = TestClient(app)
        assert client.get("/api/assets/custom").status_code == 200
        assert client.get(f"/api/assets/inspect/{BUILTIN_SANDBOX_MODEL_ID}").json()["ok"] is True
        assert client.get("/api/scene/presets").json()["ok"] is True
        assert client.get("/api/sysid/status").json()["ok"] is True
        assert client.get("/api/vla/status").json()["ok"] is True
        assert client.get("/api/lerobot/v3/session").json()["ok"] is True
        assert client.get("/api/policy/contract").json()["ok"] is True
        assert client.get("/api/policy/rewind/status").json()["ok"] is True
    finally:
        st.close()
