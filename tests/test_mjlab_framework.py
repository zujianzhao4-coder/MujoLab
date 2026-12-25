"""Tests for PyTorch / mjlab RL framework runner, compute dispatch, and API routes."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rl_lab.config import (
    ACTION_DIM,
    CONTROL_HZ,
    DECIMATION,
    FRAME_STACK,
    L7_KDS,
    L7_KPS,
    L7_LOWER_JOINTS,
    OBS_DIM,
    SIM_DT,
    SINGLE_OBS_DIM,
)
from studio.api.server import create_app
from studio.api.state import AppState
from studio.rl.compute import ComputeRegistry, list_rl_frameworks


def _fake_colab_probe(force: bool = False) -> dict[str, Any]:
    return {
        "installed": True,
        "available": True,
        "cli_path": "/mock/bin/colab",
        "balance": 1000.0,
        "usage_rate": 4.05,
        "active_assignments": 0,
        "sessions": [],
        "checked_at": time.time(),
        "cached": not force,
        "error": "",
    }


def _make_client(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AppState, TestClient]:
    cfg_dir = tmp_path / "studio_config"
    monkeypatch.setenv("ROBOTERA_CONFIG_DIR", str(cfg_dir))

    m_dir = tmp_path / "motions"
    m_dir.mkdir(exist_ok=True)
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(exist_ok=True)
    pol_dir = tmp_path / "policies"
    pol_dir.mkdir(exist_ok=True)
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    state = AppState(motions_dir=m_dir, exports_dir=exports_dir, policies_dir=pol_dir)
    mgr = state.ensure_rl()
    mgr.outputs_dir = outputs_dir
    mgr.probe_colab = _fake_colab_probe  # type: ignore[method-assign]
    app = create_app(state, motions_dir=m_dir, examples_dir=project_root / "examples")
    return state, TestClient(app)


# ---------------------------------------------------------------------------
# 1. GET /api/rl/frameworks & overview rl_frameworks structure
# ---------------------------------------------------------------------------
def test_rl_frameworks_endpoint_and_overview_structure(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client = _make_client(tmp_path, project_root, monkeypatch)
    try:
        with client:
            resp = client.get("/api/rl/frameworks")
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["ok"] is True
            assert body["default_framework"] == "mjx"

            fws = body["frameworks"]
            assert isinstance(fws, list) and len(fws) == 2
            by_id = {f["id"]: f for f in fws}
            assert set(by_id.keys()) == {"mjx", "pytorch_mjlab"}

            mjx = by_id["mjx"]
            assert mjx["name"] == "MuJoCo MJX (JAX)"
            assert isinstance(mjx["description"], str) and mjx["description"]
            assert isinstance(mjx["installed"], bool)
            assert set(mjx["packages"].keys()) == {"jax", "mujoco_mjx", "optax"}
            assert all(isinstance(v, bool) for v in mjx["packages"].values())
            assert "pip install jax mujoco-mjx optax onnx" in mjx["install_hint"]

            pt = by_id["pytorch_mjlab"]
            assert pt["name"] == "PyTorch / mjlab"
            assert isinstance(pt["description"], str) and pt["description"]
            assert isinstance(pt["installed"], bool)
            assert set(pt["packages"].keys()) == {"torch", "mjlab", "rsl_rl"}
            assert all(isinstance(v, bool) for v in pt["packages"].values())
            assert "uv pip install mjlab rsl-rl-lib" in pt["install_hint"]
            assert "pip install torch numpy==1.26.4" in pt["install_hint"]

            # Overview also surfaces rl_frameworks
            ov_resp = client.get("/api/rl/overview")
            assert ov_resp.status_code == 200, ov_resp.text
            ov = ov_resp.json()
            assert ov["ok"] is True
            assert [f["id"] for f in ov["rl_frameworks"]] == ["mjx", "pytorch_mjlab"]
            assert ov["rl_frameworks"] == list_rl_frameworks()
    finally:
        state.close()


# ---------------------------------------------------------------------------
# 2. rl_lab/mjlab_runner.py --dry-run and --export-script (141-dim / 12-DoF L7)
# ---------------------------------------------------------------------------
def test_mjlab_runner_dry_run_and_export_script(tmp_path: Path, project_root: Path) -> None:
    runner_script = project_root / "rl_lab" / "mjlab_runner.py"
    assert runner_script.is_file()

    reward_override_file = tmp_path / "reward_overrides.json"
    reward_override_file.write_text(
        json.dumps({"w_upright": 3.75, "w_foot_slip": -0.65, "push_force_max_n": 135.0}),
        encoding="utf-8",
    )

    # 2a. --dry-run exits 0 cleanly without requiring torch
    dry_out = tmp_path / "mjlab_dry"
    p_dry = subprocess.run(
        [
            sys.executable,
            str(runner_script),
            "--task",
            "walk",
            "--output-dir",
            str(dry_out),
            "--iterations",
            "80",
            "--num-envs",
            "1024",
            "--reward-config",
            str(reward_override_file),
            "--policy-id",
            "l7_walk_mjlab_dry",
            "--device",
            "auto",
            "--dry-run",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert p_dry.returncode == 0, p_dry.stderr
    assert "[MjlabRunner] DRY RUN" in p_dry.stdout
    dry_plan = json.loads(p_dry.stdout[p_dry.stdout.index("{") :])
    assert dry_plan["mode"] == "dry_run"
    assert dry_plan["framework"] == "pytorch_mjlab"
    assert dry_plan["task"] == "walk"
    assert dry_plan["policy_id"] == "l7_walk_mjlab_dry"
    assert isinstance(dry_plan["planned_steps"], list) and len(dry_plan["planned_steps"]) >= 3
    summary = dry_plan["task_config_summary"]
    assert summary["obs_dim"] == OBS_DIM == 141
    assert summary["single_obs_dim"] == SINGLE_OBS_DIM == 47
    assert summary["frame_stack"] == FRAME_STACK == 3
    assert summary["action_dim"] == ACTION_DIM == 12
    assert summary["control_hz"] == CONTROL_HZ == 50.0
    assert summary["joint_names"] == list(L7_LOWER_JOINTS)
    assert summary["kps"] == list(L7_KPS)
    assert summary["kds"] == list(L7_KDS)
    assert summary["reward_overrides"]["w_upright"] == 3.75
    assert (dry_out / "mjlab_task_config.json").is_file()

    # 2b. --export-script generates mjlab_task_config.json + syntax-valid train_mjlab_rsl_rl.py
    export_out = tmp_path / "mjlab_export"
    p_exp = subprocess.run(
        [
            sys.executable,
            str(runner_script),
            "--task",
            "stand",
            "--output-dir",
            str(export_out),
            "--iterations",
            "150",
            "--num-envs",
            "4096",
            "--reward-config",
            str(reward_override_file),
            "--policy-id",
            "l7_stand_mjlab_export",
            "--device",
            "cuda",
            "--export-script",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert p_exp.returncode == 0, p_exp.stderr
    cfg_path = export_out / "mjlab_task_config.json"
    script_path = export_out / "train_mjlab_rsl_rl.py"
    assert cfg_path.is_file()
    assert script_path.is_file()

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["framework"] == "pytorch_mjlab"
    assert cfg["task"] == "stand"
    assert cfg["model_id"] == "robotera_l7"
    assert cfg["obs_adapter"] == "unitree_rl_gym"
    assert cfg["obs_dim"] == 141
    assert cfg["single_obs_dim"] == 47
    assert cfg["frame_stack"] == 3
    assert cfg["action_dim"] == 12
    assert cfg["control_hz"] == 50.0
    assert cfg["sim_dt"] == SIM_DT
    assert cfg["decimation"] == DECIMATION
    assert cfg["joint_names"] == list(L7_LOWER_JOINTS)
    assert cfg["kps"] == list(L7_KPS)
    assert cfg["kds"] == list(L7_KDS)
    assert cfg["training"]["iterations"] == 150
    assert cfg["training"]["num_envs"] == 4096
    assert cfg["reward_config"]["w_upright"] == 3.75
    assert cfg["reward_config"]["w_foot_slip"] == -0.65
    assert cfg["reward_config"]["push_force_max_n"] == 135.0

    # Verify generated train_mjlab_rsl_rl.py parses, compiles, and runs --check-config cleanly
    script_src = script_path.read_text(encoding="utf-8")
    ast.parse(script_src)
    compile(script_src, str(script_path), "exec")
    assert "OnPolicyRunner" in script_src
    assert "uv pip install mjlab rsl-rl-lib" in script_src
    assert "left_hip_roll_joint" in script_src

    p_chk = subprocess.run(
        [sys.executable, str(script_path), "--config", str(cfg_path), "--check-config"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert p_chk.returncode == 0, p_chk.stderr
    chk_json = json.loads(p_chk.stdout)
    assert chk_json["env_cfg"]["observation"]["obs_dim"] == 141
    assert chk_json["env_cfg"]["robot"]["joint_names"] == list(L7_LOWER_JOINTS)
    assert chk_json["train_cfg"]["max_iterations"] == 150

    # 2c. Normal run without torch exits non-zero cleanly with actionable install instructions
    if importlib.util.find_spec("torch") is None:
        p_miss = subprocess.run(
            [
                sys.executable,
                str(runner_script),
                "--task",
                "stand",
                "--output-dir",
                str(tmp_path / "mjlab_no_torch"),
                "--iterations",
                "2",
                "--num-envs",
                "16",
            ],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        assert p_miss.returncode != 0
        assert "pip install torch numpy==1.26.4" in p_miss.stderr
        assert "uv pip install mjlab rsl-rl-lib" in p_miss.stderr


# ---------------------------------------------------------------------------
# 3. ComputeRegistry command resolution for framework="pytorch_mjlab" & "mjx"
# ---------------------------------------------------------------------------
def test_compute_registry_framework_command_resolution(tmp_path: Path, project_root: Path) -> None:
    reg = ComputeRegistry(
        config_path=tmp_path / "compute_targets.json",
        root_dir=project_root,
        colab_prober=_fake_colab_probe,
    )

    # Local + pytorch_mjlab dispatches mjlab_runner.py
    cmd_pt = reg.resolve_train_command(
        "local",
        {
            "task": "walk",
            "framework": "pytorch_mjlab",
            "iterations": 60,
            "num_envs": 512,
            "policy_id": "l7_walk_pt",
            "device": "cpu",
            "dry_run": True,
        },
    )
    assert Path(cmd_pt[2]).name == "mjlab_runner.py"
    assert "--task" in cmd_pt and "walk" in cmd_pt
    assert "--device" in cmd_pt and "cpu" in cmd_pt
    assert "--dry-run" in cmd_pt

    # Local + default (mjx) remains 100% backward compatible -> local_runner.py
    cmd_mjx = reg.resolve_train_command(
        "local",
        {"task": "walk", "iterations": 60, "num_envs": 512, "policy_id": "l7_walk_mjx"},
    )
    assert Path(cmd_mjx[2]).name == "local_runner.py"

    # SSH + pytorch_mjlab dispatches mjlab_runner.py with strict SSH args
    reg.upsert_target(
        {
            "id": "lab-cuda-node",
            "name": "Lab RTX 4090",
            "kind": "ssh",
            "host": "10.0.0.42",
            "port": 2222,
            "user": "ubuntu",
            "conda_env": "mjlab_env",
        }
    )
    cmd_ssh_pt = reg.resolve_train_command(
        "lab-cuda-node",
        {
            "task": "stand",
            "framework": "pytorch_mjlab",
            "iterations": 100,
            "num_envs": 2048,
            "policy_id": "l7_stand_ssh_pt",
            "dry_run": True,
        },
    )
    assert Path(cmd_ssh_pt[2]).name == "mjlab_runner.py"
    assert "--ssh-host" in cmd_ssh_pt and "10.0.0.42" in cmd_ssh_pt
    assert "--ssh-user" in cmd_ssh_pt and "ubuntu" in cmd_ssh_pt
    assert "--ssh-conda-env" in cmd_ssh_pt and "mjlab_env" in cmd_ssh_pt

    # SSH + default (mjx) stays on ssh_runner.py
    cmd_ssh_mjx = reg.resolve_train_command(
        "lab-cuda-node",
        {"task": "stand", "iterations": 100, "num_envs": 2048, "policy_id": "l7_stand_ssh_mjx"},
    )
    assert Path(cmd_ssh_mjx[2]).name == "ssh_runner.py"

    # Invalid framework rejected
    with pytest.raises(ValueError):
        reg.resolve_train_command("local", {"task": "walk", "framework": "invalid_fw"})


# ---------------------------------------------------------------------------
# 4. POST /api/rl/train/start framework validation & local/SSH dry-run launch
# ---------------------------------------------------------------------------
def test_train_start_framework_validation_and_pytorch_mjlab_dry_run(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client = _make_client(tmp_path, project_root, monkeypatch)
    mgr = state.ensure_rl()

    try:
        with client:
            # Invalid framework -> HTTP 400
            r_bad = client.post(
                "/api/rl/train/start",
                json={
                    "task": "walk",
                    "framework": "invalid_fw",
                    "compute_target": "local",
                    "dry_run": True,
                },
            )
            assert r_bad.status_code == 400, r_bad.text

            # Valid pytorch_mjlab on local with dry_run=True -> HTTP 200 and clean completion
            r_ok = client.post(
                "/api/rl/train/start",
                json={
                    "task": "walk",
                    "framework": "pytorch_mjlab",
                    "compute_target": "local",
                    "dry_run": True,
                    "iterations": 20,
                    "num_envs": 64,
                    "policy_id": "l7_mjlab_api_dry",
                },
            )
            assert r_ok.status_code == 200, r_ok.text
            body = r_ok.json()
            assert body["ok"] is True
            assert body["active_job"]["framework"] == "pytorch_mjlab"
            assert body["active_job"]["compute_target"] == "local"
            assert Path(body["cmd"][2]).name == "mjlab_runner.py"
            assert "--dry-run" in body["cmd"]

            deadline = time.monotonic() + 5.0
            snap: dict[str, Any] = {}
            while time.monotonic() < deadline:
                snap = mgr.get_active_job() or {}
                if snap.get("status") in ("completed", "failed"):
                    break
                time.sleep(0.05)
            assert snap.get("status") == "completed", snap
            assert snap.get("exit_code") == 0
            assert snap.get("framework") == "pytorch_mjlab"
            assert any("MjlabRunner" in ln and "DRY RUN" in ln for ln in snap.get("logs", []))

            # SSH target + pytorch_mjlab dry-run also completes cleanly via API
            r_add = client.post(
                "/api/rl/compute/targets",
                json={
                    "id": "ssh-mjlab-dry",
                    "name": "SSH mjlab Dry",
                    "kind": "ssh",
                    "host": "gpu.lab.internal",
                    "port": 22,
                    "user": "trainer",
                },
            )
            assert r_add.status_code == 200, r_add.text

            r_ssh = client.post(
                "/api/rl/train/start",
                json={
                    "task": "stand",
                    "framework": "pytorch_mjlab",
                    "compute_target": "ssh-mjlab-dry",
                    "dry_run": True,
                    "iterations": 15,
                    "num_envs": 128,
                    "policy_id": "l7_mjlab_ssh_dry",
                },
            )
            assert r_ssh.status_code == 200, r_ssh.text
            ssh_body = r_ssh.json()
            assert ssh_body["active_job"]["framework"] == "pytorch_mjlab"
            assert Path(ssh_body["cmd"][2]).name == "mjlab_runner.py"

            deadline = time.monotonic() + 5.0
            ssh_snap: dict[str, Any] = {}
            while time.monotonic() < deadline:
                ssh_snap = mgr.get_active_job() or {}
                if ssh_snap.get("status") in ("completed", "failed"):
                    break
                time.sleep(0.05)
            assert ssh_snap.get("status") == "completed", ssh_snap
            assert ssh_snap.get("exit_code") == 0
            assert any("MjlabRunner" in ln and "DRY RUN" in ln for ln in ssh_snap.get("logs", []))
    finally:
        state.close()


# ---------------------------------------------------------------------------
# 5. ONNX export parity (141->12), shanshenbu dry-run & SSH injection guard
# ---------------------------------------------------------------------------
def test_mjlab_onnx_export_parity_and_ssh_injection_guard(tmp_path: Path, project_root: Path) -> None:
    import numpy as np
    from rl_lab.mjlab_runner import export_actor_to_onnx

    rng = np.random.RandomState(7)
    w0 = rng.randn(OBS_DIM, 64).astype(np.float32) * 0.1
    b0 = np.zeros((64,), dtype=np.float32)
    w1 = rng.randn(64, ACTION_DIM).astype(np.float32) * 0.1
    b1 = np.zeros((ACTION_DIM,), dtype=np.float32)
    obs_mean = rng.randn(OBS_DIM).astype(np.float32) * 0.2
    obs_var = (rng.rand(OBS_DIM).astype(np.float32) + 0.5)
    test_obs = rng.randn(6, OBS_DIM).astype(np.float32)

    norm = np.clip((test_obs - obs_mean) / np.sqrt(obs_var + 1e-6), -10.0, 10.0)
    z0 = norm @ w0 + b0
    h0 = np.where(z0 > 0.0, z0, np.exp(np.clip(z0, -20.0, 0.0)) - 1.0)
    expected = (h0 @ w1 + b1).astype(np.float32)

    onnx_out = tmp_path / "policy.onnx"
    max_diff = export_actor_to_onnx(
        [(w0, b0), (w1, b1)],
        obs_mean,
        obs_var,
        onnx_out,
        verify_inputs=test_obs,
        expected_outputs=expected,
    )
    assert onnx_out.is_file() and onnx_out.stat().st_size > 100
    assert max_diff < 1e-5

    runner_script = project_root / "rl_lab" / "mjlab_runner.py"
    p_shan = subprocess.run(
        [
            sys.executable,
            str(runner_script),
            "--task",
            "shanshenbu",
            "--iterations",
            "10",
            "--num-envs",
            "32",
            "--dry-run",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert p_shan.returncode == 0, p_shan.stderr
    assert "[MjlabRunner] DRY RUN" in p_shan.stdout

    # Strict SSH host injection guards must reject unsafe hosts even in --dry-run
    for bad_host in ("-oProxyCommand=id", "10.0.0.1;rm -rf /"):
        p_bad = subprocess.run(
            [
                sys.executable,
                str(runner_script),
                "--task",
                "stand",
                "--ssh-host",
                bad_host,
                "--ssh-user",
                "ubuntu",
                "--dry-run",
            ],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        assert p_bad.returncode != 0

