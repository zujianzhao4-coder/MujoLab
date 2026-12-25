"""Tests for the Studio RL Cockpit backend (RLTrainingManager & /api/rl/* routes)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.rl.manager import (
    RLTrainingManager,
    parse_colab_sessions,
    parse_colab_usage,
)


def _fake_colab_probe(force: bool = False) -> dict[str, Any]:
    return {
        "installed": True,
        "available": True,
        "cli_path": "/mock/bin/colab",
        "balance": 2543.88,
        "usage_rate": 4.05,
        "active_assignments": 1,
        "sessions": [
            {
                "name": "l7-rl-lab",
                "gpu": "L4",
                "raw": "[l7-rl-lab] gpu-l4-s-mock | Hardware: L4 | Shape: Standard | Variant: GPU",
            }
        ],
        "checked_at": time.time(),
        "cached": not force,
        "error": "",
    }


def _make_client(
    tmp_path: Path,
    project_root: Path,
    *,
    policies_dir: Path | None = None,
    motions_dir: Path | None = None,
    mock_colab: bool = True,
) -> tuple[AppState, TestClient]:
    m_dir = motions_dir if motions_dir is not None else (tmp_path / "motions")
    m_dir.mkdir(exist_ok=True)
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(exist_ok=True)
    pol_dir = policies_dir if policies_dir is not None else (project_root / "policies")

    state = AppState(
        motions_dir=m_dir,
        exports_dir=exports_dir,
        policies_dir=pol_dir,
    )
    mgr = state.ensure_rl()
    if mock_colab:
        mgr.probe_colab = _fake_colab_probe  # type: ignore[method-assign]
    app = create_app(state, motions_dir=m_dir, examples_dir=project_root / "examples")
    return state, TestClient(app)


def test_rl_overview_discovers_real_runs_and_ablation_rows(tmp_path: Path, project_root: Path) -> None:
    state, client = _make_client(tmp_path, project_root)
    try:
        with client:
            resp = client.get("/api/rl/overview")
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["ok"] is True
            assert body["colab"]["installed"] is True
            assert body["colab"]["available"] is True
            assert body["active_job"] is None
            assert isinstance(body["policies"], list) and len(body["policies"]) >= 1

            runs_by_id = {r["run_id"]: r for r in body["runs"]}
            assert "baseline_pure_pd" in runs_by_id
            assert "l7_stand_v1" in runs_by_id

            stand = runs_by_id["l7_stand_v1"]
            assert stand["has_onnx"] is True
            assert stand["has_eval"] is True
            assert stand["installed_in_studio"] is True
            assert stand["task"] == "stand"
            assert stand["train_total_steps"] == 5898240

            baseline = runs_by_id["baseline_pure_pd"]
            assert baseline["has_onnx"] is True
            assert baseline["has_eval"] is True
            assert baseline["task"] == "baseline_pd"

            rows = body["ablation_rows"]
            assert len(rows) >= 2
            required_cols = {
                "policy_id",
                "label",
                "task",
                "survived_sec",
                "mean_tilt_deg",
                "max_tilt_deg",
                "mean_vel_err_mps",
                "mean_torque_rms_nm",
                "max_survived_push_n",
                "train_steps",
                "elapsed_sec",
            }
            for row in rows:
                assert required_cols.issubset(row.keys())

            # Pure PD baseline must be sorted before Stand RL
            row_ids = [r["run_id"] for r in rows]
            assert row_ids.index("baseline_pure_pd") < row_ids.index("l7_stand_v1")

            stand_row = next(r for r in rows if r["run_id"] == "l7_stand_v1")
            assert stand_row["survived_sec"] == 5.0
            assert stand_row["max_survived_push_n"] == 150.0
            assert stand_row["train_steps"] == 5898240
    finally:
        state.close()


def test_rl_run_detail_and_path_traversal_rejected(tmp_path: Path, project_root: Path) -> None:
    state, client = _make_client(tmp_path, project_root)
    try:
        with client:
            resp = client.get("/api/rl/runs/l7_stand_v1")
            assert resp.status_code == 200, resp.text
            detail = resp.json()
            assert detail["ok"] is True
            assert detail["run_id"] == "l7_stand_v1"
            assert isinstance(detail["policy_meta"], dict)
            assert detail["policy_meta"]["policy_id"] == "l7_stand_v1"
            assert isinstance(detail["metrics_history"], dict)
            assert len(detail["metrics_history"]["history"]) >= 10
            assert isinstance(detail["sim2sim_eval"], dict)
            assert detail["sim2sim_eval"]["max_survived_push_n"] == 150.0

            # Path traversal rejections via HTTP
            for bad_path in (
                "/api/rl/runs/..%2F..%2Fetc%2Fpasswd",
                "/api/rl/runs/foo/bar",
                "/api/rl/runs/..%5Csecret",
            ):
                r_bad = client.get(bad_path)
                assert r_bad.status_code == 400, (bad_path, r_bad.status_code, r_bad.text)

            # Direct manager path-traversal check
            mgr = state.ensure_rl()
            for bad_id in ("../", "..", "../l7_stand_v1", "a/b", "a\\b", ""):
                with pytest.raises(ValueError):
                    mgr.get_run_detail(bad_id)

            # Missing valid run_id -> 404
            r_miss = client.get("/api/rl/runs/nonexistent_run_999")
            assert r_miss.status_code == 404
    finally:
        state.close()


def test_rl_nl_plan_stand_walk_shanshenbu_and_eureka(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RL_DISABLE_LOCAL_GATEWAY", "1")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    state, client = _make_client(tmp_path, project_root)
    try:
        with client:
            cases = [
                ("训练一个 L7 真重力抗推站立策略，120轮", "stand"),
                ("帮我用 L4 训练 L7 全向行走步态策略，要求稳定迈步前进", "walk"),
                ("根据闪身步参考动作，训练一个全身模仿策略", "shanshenbu"),
            ]
            for prompt, expected_task in cases:
                resp = client.post("/api/rl/nl_plan", json={"instruction": prompt})
                assert resp.status_code == 200, resp.text
                body = resp.json()
                assert body["ok"] is True
                assert body["task"] == expected_task
                cfg = body["train_config"]
                assert cfg["task"] == expected_task
                assert cfg["gpu"] in ("T4", "L4", "A100", "H100")
                assert cfg["iterations"] > 0
                assert cfg["num_envs"] >= 16
                assert cfg["policy_id"]

            # Eureka iterative diagnosis prompt grounded on real l7_stand_v1 run (live eureka_coach)
            r_eureka = client.post(
                "/api/rl/nl_plan",
                json={
                    "instruction": "请用 Eureka 诊断上一轮策略，感觉脚底还有点打滑并且想把抗推能力再提稳一点",
                    "run_id": "l7_stand_v1",
                },
            )
            assert r_eureka.status_code == 200, r_eureka.text
            ebody = r_eureka.json()
            assert ebody["ok"] is True
            assert ebody["source"] == "eureka_coach"
            assert ebody["mode"] == "eureka_diagnose"
            assert ebody["based_on_run_id"] == "l7_stand_v1"
            assert isinstance(ebody["reward_overrides"], dict) and len(ebody["reward_overrides"]) >= 1
            assert isinstance(ebody["estimated_minutes"], (int, float))
            assert isinstance(ebody["estimated_compute_units"], (int, float))
            assert isinstance(ebody["explanation_zh"], str) and len(ebody["explanation_zh"]) > 0
            diag = ebody["diagnosis"]
            assert isinstance(diag, dict)
            assert isinstance(diag["summary_zh"], str) and len(diag["summary_zh"]) > 0
            assert isinstance(diag["issues"], list) and all(isinstance(x, str) for x in diag["issues"])
            assert isinstance(diag["suggestions"], list) and all(isinstance(x, str) for x in diag["suggestions"])
            assert ebody["train_config"]["reward_overrides"] == ebody["reward_overrides"]

            # Empty prompt rejected
            r_empty = client.post("/api/rl/nl_plan", json={"instruction": "   "})
            assert r_empty.status_code == 400
    finally:
        state.close()


def test_rl_telemetry_and_fallback_table_parser(tmp_path: Path, project_root: Path) -> None:
    mgr = RLTrainingManager(root_dir=project_root, policies_dir=tmp_path / "policies")

    # 1. Table header + fallback table row followed by [RL_TELEMETRY] on the SAME iter (should merge cleanly!)
    mgr.ingest_log_line(
        " Iter |    Steps |     FPS |  EpLen |    Rew |  QErr | Tilt° |  Z(m) | VelErr |  Slip | TauRMS |      KL |       LR"
    )
    mgr.ingest_log_line(
        "   10 |   491520 |   14200 |  240.5 |   6.85 | 0.215 |   4.8 | 0.861 |  0.145 | 0.092 |   31.4 | 0.00720 | 3.00e-04"
    )
    telem_10 = {
        "iter": 10,
        "max_iterations": 200,
        "env_steps": 491520,
        "fps": 14200.5,
        "ep_len": 240.5,
        "step_reward": 6.85,
        "reward_terms": {"q_lower": 2.4, "upright": 1.8, "reg": -0.3},
        "pelvis_z": 0.861,
        "tilt_deg": 4.8,
        "vel_err": 0.145,
        "joint_err_rad": 0.215,
        "slip_mps": 0.092,
        "torque_rms": 31.4,
        "fall_rate": 0.002,
        "approx_kl": 0.0072,
        "entropy": 9.81,
        "lr": 0.0003,
        "gpu": {
            "name": "NVIDIA L4",
            "util_pct": 94.0,
            "mem_used_mb": 14820.0,
            "mem_total_mb": 23034.0,
            "temp_c": 63.0,
        },
    }
    mgr.ingest_log_line(f"[RL_TELEMETRY] {json.dumps(telem_10)}")

    job = mgr.get_active_job()
    assert job is not None
    assert job["status"] == "running"
    assert job["iter"] == 10
    assert job["max_iterations"] == 200
    assert job["iterations"] == 200
    assert job["progress_pct"] == 5.0
    assert len(job["history"]) == 1  # merged iter=10, no duplicate
    assert job["latest_metrics"]["iter"] == 10
    assert job["latest_metrics"]["fps"] == 14200.5
    assert job["latest_metrics"]["joint_err_rad"] == 0.215
    assert job["latest_metrics"]["joint_err"] == 0.215
    assert job["latest_metrics"]["reward_terms"]["q_lower"] == 2.4
    assert job["gpu_stats"]["name"] == "NVIDIA L4"
    assert job["gpu_stats"]["util_pct"] == 94.0
    assert job["gpu_stats"]["mem_used_mb"] == 14820.0

    # 2. Next iteration via [RL_TELEMETRY] advances history & progress_pct
    telem_50 = {
        "iter": 50,
        "max_iterations": 200,
        "env_steps": 2457600,
        "fps": 14650.0,
        "ep_len": 410.0,
        "step_reward": 8.12,
        "tilt_deg": 2.9,
        "gpu": {"name": "NVIDIA L4", "util_pct": 97.0, "mem_used_mb": 15100.0, "temp_c": 66.0},
    }
    mgr.ingest_log_line(f"[RL_TELEMETRY] {json.dumps(telem_50)}")
    job2 = mgr.get_active_job()
    assert len(job2["history"]) == 2
    assert job2["latest_metrics"]["iter"] == 50
    assert job2["progress_pct"] == 25.0
    assert job2["gpu_stats"]["util_pct"] == 97.0

    # 3. Ring buffer caps logs at 250 lines
    for i in range(300):
        mgr.ingest_log_line(f"log-line-{i}")
    job3 = mgr.get_active_job()
    assert len(job3["logs"]) == 250
    assert job3["logs"][-1] == "log-line-299"


def test_colab_parsers_and_session_validation(tmp_path: Path, project_root: Path) -> None:
    sample_usage = """
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.

Current balance: 2543.88 compute units
Usage rate: 4.05/hr
Active assignments: 2
"""
    usage = parse_colab_usage(sample_usage)
    assert usage["balance"] == 2543.88
    assert usage["usage_rate"] == 4.05
    assert usage["active_assignments"] == 2

    sample_sessions = """
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.
[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json

[l7-rl-lab] gpu-l4-s-ass1a1-1iqhltl62ci15 | Hardware: L4 | Shape: Standard | Variant: GPU
[echo-tvc-gpu] gpu-t4-s-ass1c1-2zjq21rcp2fxz | Hardware: T4 | Shape: Standard | Variant: GPU
"""
    sessions = parse_colab_sessions(sample_sessions)
    assert len(sessions) == 2
    assert sessions[0]["name"] == "l7-rl-lab"
    assert sessions[0]["gpu"] == "L4"
    assert sessions[1]["name"] == "echo-tvc-gpu"
    assert sessions[1]["gpu"] == "T4"

    state, client = _make_client(tmp_path, project_root)
    try:
        with client:
            r_bad = client.post("/api/rl/colab/stop_session", json={"session": "bad;rm -rf /"})
            assert r_bad.status_code == 400
    finally:
        state.close()


def test_install_run_policy_into_studio(tmp_path: Path, project_root: Path) -> None:
    isolated_policies = tmp_path / "policies"
    isolated_policies.mkdir()
    state, client = _make_client(tmp_path, project_root, policies_dir=isolated_policies)
    try:
        with client:
            resp = client.post("/api/rl/install/l7_stand_v1")
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["ok"] is True
            assert body["policy_id"] == "l7_stand_v1"
            assert (isolated_policies / "l7_stand_v1" / "policy.onnx").is_file()
            assert (isolated_policies / "l7_stand_v1" / "policy_meta.json").is_file()
            assert any(p["policy_id"] == "l7_stand_v1" for p in body["policies"])
    finally:
        state.close()


def test_start_training_streaming_conflict_and_stop(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolated_policies = tmp_path / "policies"
    isolated_policies.mkdir()
    isolated_outputs = tmp_path / "outputs"
    isolated_outputs.mkdir()

    state, client = _make_client(tmp_path, project_root, policies_dir=isolated_policies)
    mgr = state.ensure_rl()
    mgr.outputs_dir = isolated_outputs

    # Fake long-running child emitting live [RL_TELEMETRY] lines
    real_popen = subprocess.Popen
    fake_script = (
        "import json, time\n"
        "for it in (5, 10):\n"
        "    print('[RL_TELEMETRY] ' + json.dumps({'iter': it, 'max_iterations': 100, 'fps': 12345.0, "
        "'step_reward': 5.5, 'gpu': {'name': 'NVIDIA L4', 'util_pct': 92.0}}), flush=True)\n"
        "    time.sleep(0.05)\n"
        "time.sleep(10.0)\n"
    )

    def _mock_popen(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        assert "colab_launcher.py" in cmd[2]
        assert "--reward-config" in cmd
        return real_popen([sys.executable, "-u", "-c", fake_script], *args, **kwargs)

    monkeypatch.setattr("studio.rl.manager.subprocess.Popen", _mock_popen)

    try:
        with client:
            r1 = client.post(
                "/api/rl/train/start",
                json={
                    "task": "stand",
                    "gpu": "L4",
                    "iterations": 100,
                    "policy_id": "l7_test_live",
                    "reward_overrides": {"w_upright": 4.2},
                },
            )
            assert r1.status_code == 200, r1.text
            assert (isolated_outputs / "l7_test_live" / "reward_config.json").is_file()

            # Wait briefly for telemetry lines to stream
            deadline = time.monotonic() + 3.0
            job_snap: dict[str, Any] = {}
            while time.monotonic() < deadline:
                job_snap = mgr.get_active_job()
                if job_snap["latest_metrics"].get("iter") == 10:
                    break
                time.sleep(0.05)

            assert job_snap["status"] == "running"
            assert job_snap["latest_metrics"]["iter"] == 10
            assert job_snap["progress_pct"] == 10.0
            assert job_snap["gpu_stats"]["util_pct"] == 92.0

            # Second concurrent start must return 409 Conflict
            r_dup = client.post("/api/rl/train/start", json={"task": "walk", "policy_id": "l7_dup"})
            assert r_dup.status_code == 409

            # Stop cleanly
            r_stop = client.post("/api/rl/train/stop", json={"stop_session": False})
            assert r_stop.status_code == 200, r_stop.text
            stop_body = r_stop.json()
            assert stop_body["ok"] is True
            assert stop_body["stopped"] is True
            assert stop_body["active_job"]["status"] == "stopped"
    finally:
        state.close()


def test_eval_run_endpoint_writes_sim2sim_report(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolated_outputs = tmp_path / "outputs"
    run_dir = isolated_outputs / "l7_eval_mock"
    run_dir.mkdir(parents=True)
    (run_dir / "policy.onnx").write_bytes(b"mock-onnx")
    (run_dir / "policy_meta.json").write_text(
        json.dumps({"policy_id": "l7_eval_mock", "model_id": "robotera_l7"}),
        encoding="utf-8",
    )

    state, client = _make_client(tmp_path, project_root)
    mgr = state.ensure_rl()
    mgr.outputs_dir = isolated_outputs

    def _mock_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "eval_local.py" in cmd[1]
        out_report = {
            "policy_id": "l7_eval_mock",
            "model_id": "robotera_l7",
            "cmd_vel": {"vx": 0.4, "vy": 0.0, "yaw_rate": 0.0},
            "unperturbed": {"survived_sec": 5.0, "survived_full": True, "mean_tilt_deg": 1.8},
            "max_survived_push_n": 120.0,
            "push_sweep": [],
            "mp4": None,
        }
        (run_dir / "sim2sim_eval.json").write_text(json.dumps(out_report), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out_report), stderr="")

    monkeypatch.setattr("studio.rl.manager.subprocess.run", _mock_run)

    try:
        with client:
            resp = client.post(
                "/api/rl/eval/l7_eval_mock",
                json={"vx": 0.4, "vy": 0.0, "yaw_rate": 0.0, "duration_sec": 5.0, "export_mp4": False},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["ok"] is True
            assert body["run_id"] == "l7_eval_mock"
            assert body["max_survived_push_n"] == 120.0
            assert body["sim2sim_eval"]["unperturbed"]["survived_sec"] == 5.0

            # Path traversal rejected
            r_bad = client.post("/api/rl/eval/..%2Fsecret", json={})
            assert r_bad.status_code == 400
    finally:
        state.close()


def test_rl_contract_endpoint(tmp_path: Path, project_root: Path) -> None:
    state, client = _make_client(tmp_path, project_root)
    try:
        with client:
            resp = client.get("/api/rl/contract")
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["ok"] is True
            assert set(body["obs_adapters"].keys()) >= {"unitree_rl_gym", "humanoid_gym", "mimic_tracking"}
            meta = body["minimal_policy_meta"]
            for key in ("policy_id", "model_id", "obs_adapter", "obs_dim", "action_dim", "joint_names", "kps", "kds"):
                assert key in meta
            assert body["api_examples"]["upload_policy"]["endpoint"] == "/api/policy/upload"
            assert body["api_examples"]["start_training"]["endpoint"] == "/api/rl/train/start"
            assert "train_colab_stand" in body["cli_commands"]
    finally:
        state.close()


def test_ep_len_warmup_spike_sanitization(tmp_path: Path, project_root: Path) -> None:
    # 1. Real historical runs via GET /api/rl/runs/{run_id}
    state, client = _make_client(tmp_path, project_root)
    try:
        with client:
            stand_detail = client.get("/api/rl/runs/l7_stand_v1").json()
            stand_hist = stand_detail["metrics_history"]["history"]
            assert stand_hist[0]["iter"] == 1
            assert stand_hist[0]["ep_len"] is None
            assert stand_hist[1]["iter"] == 2
            assert stand_hist[1]["ep_len"] is None
            assert stand_hist[2]["iter"] == 3
            assert stand_hist[2]["ep_len"] == 65.0

            mimic_detail = client.get("/api/rl/runs/l7_shanshenbu_v5").json()
            mimic_hist = mimic_detail["metrics_history"]["history"]
            assert len(mimic_hist) >= 10

            walk_detail = client.get("/api/rl/runs/l7_walk_v3").json()
            walk_hist = walk_detail["metrics_history"]["history"]
            assert len(walk_hist) >= 10
            late_full = [r for r in walk_hist if r.get("iter", 0) >= 200 and (r.get("ep_len") or 0) >= 350.0]
            assert len(late_full) >= 1
    finally:
        state.close()

    # 2. list_runs() final_metrics sanitization + live telemetry ingestion
    isolated_outputs = tmp_path / "outputs"
    run_dir = isolated_outputs / "l7_warmup_only"
    run_dir.mkdir(parents=True)
    spike_row = {"iter": 1, "env_steps": 49152, "ep_len": 500.0, "fall_rate": 0.0, "step_reward": 7.1}
    (run_dir / "policy_meta.json").write_text(
        json.dumps({"policy_id": "l7_warmup_only", "train_task": "stand", "final_metrics": spike_row}),
        encoding="utf-8",
    )
    (run_dir / "metrics_history.json").write_text(
        json.dumps({"policy_id": "l7_warmup_only", "task": "stand", "history": [spike_row]}),
        encoding="utf-8",
    )

    mgr = RLTrainingManager(root_dir=project_root, outputs_dir=isolated_outputs, policies_dir=tmp_path / "policies")
    runs = mgr.list_runs()
    assert len(runs) == 1
    assert runs[0]["final_metrics"]["ep_len"] is None

    # Live telemetry ingestion: iter 1 spike -> None; iter 1 real 24.0 -> preserved; iter 25 real 500.0 -> preserved
    mgr.ingest_log_line(
        "[RL_TELEMETRY] "
        + json.dumps({"iter": 1, "env_steps": 49152, "ep_len": 500.0, "fall_rate": 0.0, "step_reward": 7.0})
    )
    job = mgr.get_active_job()
    assert job is not None
    assert job["history"][0]["ep_len"] is None
    assert job["latest_metrics"]["ep_len"] is None

    mgr.ingest_log_line(
        "[RL_TELEMETRY] "
        + json.dumps({"iter": 25, "env_steps": 1228800, "ep_len": 500.0, "fall_rate": 0.0, "step_reward": 8.0})
    )
    job2 = mgr.get_active_job()
    assert job2 is not None
    assert job2["history"][-1]["ep_len"] == 500.0


def test_overview_deduplicates_active_job_run(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolated_policies = tmp_path / "policies"
    isolated_policies.mkdir()
    isolated_outputs = tmp_path / "outputs"
    isolated_outputs.mkdir()

    # Pre-existing completed run so overview always has at least one static run
    done_dir = isolated_outputs / "l7_done_run"
    done_dir.mkdir()
    (done_dir / "policy_meta.json").write_text(json.dumps({"policy_id": "l7_done_run", "train_task": "stand"}), encoding="utf-8")

    state, client = _make_client(tmp_path, project_root, policies_dir=isolated_policies)
    mgr = state.ensure_rl()
    mgr.outputs_dir = isolated_outputs

    real_popen = subprocess.Popen

    def _mock_popen(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        return real_popen([sys.executable, "-u", "-c", "import time; time.sleep(10.0)"], *args, **kwargs)

    monkeypatch.setattr("studio.rl.manager.subprocess.Popen", _mock_popen)

    try:
        with client:
            r_start = client.post(
                "/api/rl/train/start",
                json={"task": "stand", "gpu": "L4", "iterations": 50, "policy_id": "l7_active_dedup"},
            )
            assert r_start.status_code == 200, r_start.text
            assert (isolated_outputs / "l7_active_dedup").is_dir()

            ov = client.get("/api/rl/overview").json()
            assert ov["active_job"] is not None
            assert ov["active_job"]["run_id"] == "l7_active_dedup"
            run_ids = [r["run_id"] for r in ov["runs"]]
            assert "l7_active_dedup" not in run_ids
            assert "l7_done_run" in run_ids

            client.post("/api/rl/train/stop", json={"stop_session": False})
            ov_after = client.get("/api/rl/overview").json()
            run_ids_after = [r["run_id"] for r in ov_after["runs"]]
            assert "l7_active_dedup" in run_ids_after
    finally:
        state.close()


def test_eval_shanshenbu_dispatch(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolated_outputs = tmp_path / "outputs"
    run_dir = isolated_outputs / "l7_custom_29dof"
    run_dir.mkdir(parents=True)
    (run_dir / "policy.onnx").write_bytes(b"mock-onnx")
    (run_dir / "policy_meta.json").write_text(
        json.dumps({"policy_id": "l7_custom_29dof", "model_id": "robotera_l7", "action_dim": 29, "train_task": "shanshenbu"}),
        encoding="utf-8",
    )

    state, client = _make_client(tmp_path, project_root)
    mgr = state.ensure_rl()
    mgr.outputs_dir = isolated_outputs
    recorded_cmds: list[list[str]] = []

    def _mock_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        out_report = {
            "policy_id": "l7_custom_29dof",
            "model_id": "robotera_l7",
            "task": "shanshenbu",
            "unperturbed": {"survived_sec": 7.16, "survived_full": True, "mean_tilt_deg": 3.5},
            "max_survived_push_n": 100.0,
            "push_sweep": [],
            "mp4": None,
        }
        (run_dir / "sim2sim_eval.json").write_text(json.dumps(out_report), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out_report), stderr="")

    monkeypatch.setattr("studio.rl.manager.subprocess.run", _mock_run)

    try:
        with client:
            r1 = client.post("/api/rl/eval/l7_custom_29dof", json={"export_mp4": False})
            assert r1.status_code == 200, r1.text
            assert "eval_shanshenbu.py" in recorded_cmds[-1][1]
            assert "--no-mp4" in recorded_cmds[-1]

            r2 = client.post("/api/rl/eval/l7_custom_29dof", json={"export_mp4": True})
            assert r2.status_code == 200, r2.text
            assert "eval_shanshenbu.py" in recorded_cmds[-1][1]
            assert "--no-mp4" not in recorded_cmds[-1]
    finally:
        state.close()


def test_policy_upload_persists_with_meta(tmp_path: Path, project_root: Path) -> None:
    src_onnx = project_root / "rl_lab" / "outputs" / "l7_stand_v1" / "policy.onnx"
    src_meta = project_root / "rl_lab" / "outputs" / "l7_stand_v1" / "policy_meta.json"
    if not (src_onnx.is_file() and src_meta.is_file()):
        pytest.skip("Missing l7_stand_v1 policy bundle for upload test")

    isolated_policies = tmp_path / "policies"
    isolated_policies.mkdir()
    state, client = _make_client(tmp_path, project_root, policies_dir=isolated_policies)
    try:
        with client:
            meta_obj = json.loads(src_meta.read_text(encoding="utf-8"))
            meta_obj["policy_id"] = "custom_uploaded_l7"
            meta_obj["name"] = "Custom Uploaded L7"
            meta_bytes = json.dumps(meta_obj).encode("utf-8")
            onnx_bytes = src_onnx.read_bytes()

            # Default with meta_file persists into policies/<safe_id>/
            r_up = client.post(
                "/api/policy/upload",
                files={
                    "onnx_file": ("custom.onnx", onnx_bytes, "application/octet-stream"),
                    "meta_file": ("policy_meta.json", meta_bytes, "application/json"),
                },
            )
            assert r_up.status_code == 200, r_up.text
            body = r_up.json()
            assert body["ok"] is True
            assert body["policy_id"] == "custom_uploaded_l7"
            assert body["model_id"] == "robotera_l7"
            assert (isolated_policies / "custom_uploaded_l7" / "policy.onnx").is_file()
            assert (isolated_policies / "custom_uploaded_l7" / "policy_meta.json").is_file()

            listed = client.get("/api/policy/list").json()
            assert any(p["policy_id"] == "custom_uploaded_l7" for p in listed["policies"])

            # Explicit persist=false does NOT create a new persisted folder
            meta_obj["policy_id"] = "ephemeral_uploaded_l7"
            r_eph = client.post(
                "/api/policy/upload",
                data={"persist": "false"},
                files={
                    "onnx_file": ("ephemeral.onnx", onnx_bytes, "application/octet-stream"),
                    "meta_file": ("policy_meta.json", json.dumps(meta_obj).encode("utf-8"), "application/json"),
                },
            )
            assert r_eph.status_code == 200, r_eph.text
            assert not (isolated_policies / "ephemeral_uploaded_l7").exists()
    finally:
        state.close()


def test_mimic_tracking_163dim_runner_parity(tmp_path: Path, project_root: Path) -> None:
    import numpy as np
    from rl_lab.train_l7_mimic import (
        ACTION_DIM,
        OBS_DIM,
        build_mimic_policy_meta,
        build_mimic_tracking_obs_np,
        export_actor_to_onnx,
    )
    from studio.policy.runner import PolicyRunner

    ref_path = project_root / "rl_lab" / "assets" / "shanshenbu_ref.npz"
    if not ref_path.is_file():
        pytest.skip("Missing shanshenbu_ref.npz")
    ref = np.load(ref_path)

    w = [(np.zeros((OBS_DIM, ACTION_DIM), dtype=np.float32), np.zeros((ACTION_DIM,), dtype=np.float32))]
    onnx_p = tmp_path / "policy.onnx"
    export_actor_to_onnx(w, np.zeros(OBS_DIM, np.float32), np.ones(OBS_DIM, np.float32), onnx_p)
    meta = build_mimic_policy_meta("test_mimic_parity", "Parity Test", ref["q_joints"][0].tolist(), float(ref["duration"][0]))
    meta_p = tmp_path / "policy_meta.json"
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "ref_motion.npz").write_bytes(ref_path.read_bytes())

    runner = PolicyRunner()
    try:
        runner.load_uploaded(onnx_p, meta_p)
        obs0 = runner._build_single_obs()
        d = runner._data
        ref0 = build_mimic_tracking_obs_np(
            q_joints=d.qpos[runner._qpos_idx],
            dq_joints=d.qvel[runner._dof_idx],
            quat_wxyz=runner._read_quat(),
            ang_vel_body=runner._read_gyro(),
            pelvis_z=float(d.xpos[runner._base_body_id, 2]),
            last_action=runner._action,
            default_dof=runner._default_dof,
            ref_q_joints=ref["q_joints"],
            ref_v_heading=ref["v_heading"],
            ref_pelvis_z=ref["pelvis_z"],
            ref_lfoot_rel=ref["lfoot_rel"],
            ref_rfoot_rel=ref["rfoot_rel"],
            frame_idx=0,
            cycle_time=float(ref["duration"][0]),
        )
        assert obs0.shape == (163,)
        assert float(np.max(np.abs(obs0 - ref0))) < 1e-5
        assert meta["action_mode"] == "residual_ref"

        # Step 1: zero-output residual actor must command exact ref_q[1]
        st1 = runner.step(1)
        assert st1["finite"] is True
        assert float(np.max(np.abs(runner._target_q - ref["q_joints"][1]))) < 1e-5

        st50 = runner.step(49)
        assert st50["finite"] is True
        assert float(np.max(np.abs(runner._target_q - ref["q_joints"][50]))) < 1e-5
        obs50 = runner._build_single_obs()
        ref50 = build_mimic_tracking_obs_np(
            q_joints=d.qpos[runner._qpos_idx],
            dq_joints=d.qvel[runner._dof_idx],
            quat_wxyz=runner._read_quat(),
            ang_vel_body=runner._read_gyro(),
            pelvis_z=float(d.xpos[runner._base_body_id, 2]),
            last_action=runner._action,
            default_dof=runner._default_dof,
            ref_q_joints=ref["q_joints"],
            ref_v_heading=ref["v_heading"],
            ref_pelvis_z=ref["pelvis_z"],
            ref_lfoot_rel=ref["lfoot_rel"],
            ref_rfoot_rel=ref["rfoot_rel"],
            frame_idx=50,
            cycle_time=float(ref["duration"][0]),
        )
        assert float(np.max(np.abs(obs50 - ref50))) < 1e-5
    finally:
        runner.close()


def test_motion_fidelity_verdicts_and_shanshenbu_v1_audit(project_root: Path) -> None:
    import numpy as np
    from rl_lab.eval_shanshenbu import _compute_motion_fidelity, _heading_axes_from_quat_wxyz
    from rl_lab.train_l7_mimic import L7_ALL_JOINTS

    ref_path = project_root / "rl_lab" / "assets" / "shanshenbu_ref.npz"
    ref = np.load(ref_path)
    ref_q = np.asarray(ref["q_joints"], dtype=np.float64)
    ref_qpos = np.asarray(ref["qpos"], dtype=np.float64)
    ref_pz = np.asarray(ref["pelvis_z"], dtype=np.float64)
    ref_rf = np.asarray(ref["rfoot_rel"], dtype=np.float64)
    _, left0 = _heading_axes_from_quat_wxyz(ref_qpos[0, 3:7])
    lat_series = ((ref_qpos[:, :2] - ref_qpos[0, :2]) @ left0).tolist()

    # Perfect replay -> PASS
    f_pass = _compute_motion_fidelity(
        survived_full=True,
        q_hist=[ref_q[i] for i in range(len(ref_q))],
        pelvis_lat_hist=lat_series,
        pelvis_z_hist=ref_pz.tolist(),
        rfoot_z_hist=ref_rf[:, 2].tolist(),
        ref_q=ref_q,
        ref_qpos=ref_qpos,
        ref_pz=ref_pz,
        ref_rf=ref_rf,
        joint_names=list(L7_ALL_JOINTS),
        hz=50.0,
    )
    assert f_pass["pass_verdict"] == "PASS"
    assert f_pass["lower_span_ratio_pct"] >= 99.0
    assert f_pass["foot_lift_ratio_pct"] >= 99.0

    # Frozen posture -> UNDER_AMPLITUDE
    f_under = _compute_motion_fidelity(
        survived_full=True,
        q_hist=[ref_q[0] for _ in range(len(ref_q))],
        pelvis_lat_hist=[0.0] * len(ref_q),
        pelvis_z_hist=[float(ref_pz[0])] * len(ref_q),
        rfoot_z_hist=[0.0] * len(ref_q),
        ref_q=ref_q,
        ref_qpos=ref_qpos,
        ref_pz=ref_pz,
        ref_rf=ref_rf,
        joint_names=list(L7_ALL_JOINTS),
        hz=50.0,
    )
    assert f_under["pass_verdict"] == "UNDER_AMPLITUDE"
    assert len(f_under["worst_joints"]) == 5

    # Early fall -> FELL
    f_fell = _compute_motion_fidelity(
        survived_full=False,
        q_hist=[ref_q[0]] * 10,
        pelvis_lat_hist=[0.0] * 10,
        pelvis_z_hist=[0.95] * 10,
        rfoot_z_hist=[0.0] * 10,
        ref_q=ref_q,
        ref_qpos=ref_qpos,
        ref_pz=ref_pz,
        ref_rf=ref_rf,
        joint_names=list(L7_ALL_JOINTS),
        hz=50.0,
    )
    assert f_fell["pass_verdict"] == "FELL"


def test_eureka_coach_under_amplitude_task_routing_and_llm_passthrough(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rl_lab.eureka_coach as coach

    monkeypatch.setenv("RL_DISABLE_LOCAL_GATEWAY", "1")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    state, client = _make_client(tmp_path, project_root)
    try:
        with client:
            # Even if UI currently selected l7_stand_v1, asking "优化闪身步" must route context to newest shanshenbu run
            r_route = client.post(
                "/api/rl/nl_plan",
                json={"instruction": "优化闪身步，为什么动作幅度那么小？", "run_id": "l7_stand_v1"},
            )
            assert r_route.status_code == 200, r_route.text
            assert r_route.json()["task"] == "shanshenbu"
            assert str(r_route.json()["based_on_run_id"]).startswith("l7_shanshenbu_")

            # Directly diagnosing a synthetic UNDER_AMPLITUDE mimic run must prescribe tight sigmas & mild slip penalty
            under_amp_run = {
                "run_id": "l7_shanshenbu_underamp",
                "policy_id": "l7_shanshenbu_underamp",
                "task": "shanshenbu",
                "summary": {"ep_len": 430.0, "tilt_deg": 4.2, "slip_mps": 0.45, "torque_rms": 18.0},
                "metrics_history": {
                    "history": [
                        {
                            "iter": 240,
                            "ep_len": 430.0,
                            "tilt_deg": 4.2,
                            "slip_mps": 0.45,
                            "torque_rms": 18.0,
                            "joint_err_rad": 0.18,
                        }
                    ]
                },
                "sim2sim_eval": {
                    "motion_fidelity": {
                        "pass_verdict": "UNDER_AMPLITUDE",
                        "lower_span_ratio_pct": 31.3,
                        "upper_span_ratio_pct": 42.0,
                        "foot_lift_ratio_pct": 8.0,
                        "lat_travel_ratio_pct": 25.0,
                    }
                },
            }
            diag_ua, ov_ua, _rat_ua, notes_ua = coach.diagnose_run(under_amp_run, task="shanshenbu")
            assert diag_ua["status"] in ("warning", "critical")
            assert ov_ua["sigma_q_lower"] <= 0.025
            assert ov_ua["max_lower_mse"] <= 0.10
            assert ov_ua["max_feet_err2"] <= 0.20
            assert ov_ua["w_foot_slip"] >= -0.20
            assert isinstance(notes_ua, list) and len(notes_ua) >= 4

            # Verify ablation_rows surfaces honest motion_fidelity_verdict for flagship shanshenbu_v5
            ov = client.get("/api/rl/overview").json()
            shan_row = next((r for r in ov["ablation_rows"] if r["run_id"] == "l7_shanshenbu_v5"), None)
            assert shan_row is not None
            assert shan_row["motion_fidelity_verdict"] == "PASS"

            # Verify Colab transient SSL/disconnect detector
            from rl_lab.colab_launcher import _is_transient_colab_error

            assert _is_transient_colab_error("SSLError: UNEXPECTED_EOF_WHILE_READING") is True
            assert _is_transient_colab_error("RuntimeError: Connection was lost") is True
            assert _is_transient_colab_error("SyntaxError: invalid syntax") is False

            # Mocked live LLM response must surface planner_source="llm", planner_model, and reward_notes
            def _fake_llm(instruction: str, fallback: dict[str, Any], latest_run: dict[str, Any] | None) -> dict[str, Any]:
                out = dict(fallback)
                out["planner_source"] = "llm"
                out["planner_model"] = "auto/deepseek-v4.1-flash"
                out["reward_overrides"] = {"sigma_q_lower": 0.022, "w_feet_pos": 4.0, "w_foot_slip": -0.12}
                out["reward_notes"] = [
                    {"key": "sigma_q_lower", "value": 0.022, "reason": "实测下肢摆幅 31.3%，收紧下肢高斯核"},
                    {"key": "w_feet_pos", "value": 4.0, "reason": "实测右脚仅抬 0.7cm，强化足端轨迹奖励"},
                ]
                return out

            monkeypatch.setattr(coach, "_call_deepseek_planner", _fake_llm)
            r_llm = client.post("/api/rl/nl_plan", json={"instruction": "优化闪身步", "run_id": "l7_shanshenbu_v5"})
            assert r_llm.status_code == 200, r_llm.text
            lb = r_llm.json()
            assert lb["planner_source"] == "llm"
            assert lb["planner_model"] == "auto/deepseek-v4.1-flash"
            assert lb["reward_overrides"]["sigma_q_lower"] == 0.022
            assert len(lb["reward_notes"]) == 2
    finally:
        state.close()


def test_install_run_copies_ref_motion_npz(tmp_path: Path, project_root: Path) -> None:
    isolated_outputs = tmp_path / "outputs"
    isolated_policies = tmp_path / "policies"
    run_dir = isolated_outputs / "l7_shanshenbu_v2"
    run_dir.mkdir(parents=True)
    isolated_policies.mkdir(parents=True)

    (run_dir / "policy.onnx").write_bytes(b"fake-onnx")
    (run_dir / "ref_motion.npz").write_bytes(b"fake-npz")
    (run_dir / "policy_meta.json").write_text(
        json.dumps(
            {
                "policy_id": "l7_shanshenbu_v2",
                "name": "L7 Shanshenbu v2",
                "model_id": "robotera_l7",
                "obs_adapter": "mimic_tracking",
                "ref_motion_file": "ref_motion.npz",
            }
        ),
        encoding="utf-8",
    )

    mgr = RLTrainingManager(root_dir=project_root, outputs_dir=isolated_outputs, policies_dir=isolated_policies)
    res = mgr.install_run_policy("l7_shanshenbu_v2")
    assert res["ok"] is True
    assert (isolated_policies / "l7_shanshenbu_v2" / "policy.onnx").is_file()
    assert (isolated_policies / "l7_shanshenbu_v2" / "policy_meta.json").is_file()
    assert (isolated_policies / "l7_shanshenbu_v2" / "ref_motion.npz").is_file()


def test_policy_environment_camera_and_stress_suite(tmp_path: Path, project_root: Path) -> None:
    state, client = _make_client(tmp_path, project_root)
    try:
        with client:
            r_load = client.post("/api/policy/load", json={"policy_id": "l7_stand_v1"})
            assert r_load.status_code == 200, r_load.text

            r_env = client.post(
                "/api/policy/environment",
                json={
                    "surface_preset": "wet_tile",
                    "payload_kg": 6.0,
                    "wind_n": 15.0,
                    "kp_scale": 1.15,
                    "action_delay_steps": 1,
                    "obs_noise_scale": 0.5,
                },
            )
            assert r_env.status_code == 200, r_env.text
            env_body = r_env.json()["environment"]
            assert env_body["surface_preset"] == "wet_tile"
            assert abs(env_body["friction_mu"] - 0.30) < 0.02
            assert env_body["payload_kg"] == 6.0
            assert env_body["wind_n"] == 15.0
            assert env_body["action_delay_steps"] == 1

            r_reset_env = client.post("/api/policy/environment", json={"reset_defaults": True})
            assert r_reset_env.status_code == 200
            assert r_reset_env.json()["environment"]["payload_kg"] == 0.0
            assert r_reset_env.json()["environment"]["action_delay_steps"] == 0

            r_cam = client.post(
                "/api/policy/camera",
                json={"preset": "front", "d_azimuth": 12.0, "d_elevation": -4.0, "d_zoom": 0.9},
            )
            assert r_cam.status_code == 200, r_cam.text
            cam = r_cam.json()["camera"]
            assert isinstance(cam["azimuth"], float)
            assert cam["distance_scale"] < 2.0

            r_stress = client.post("/api/policy/stress_test", json={"policy_id": "l7_stand_v1"})
            assert r_stress.status_code == 200, r_stress.text
            rep = r_stress.json()
            assert rep["ok"] is True
            assert rep["total_count"] == 5
            assert len(rep["scenarios"]) == 5
            assert 0.0 <= rep["readiness_score"] <= 100.0
            assert rep["verdict"] in ("READY", "CONDITIONAL", "NOT_READY")
            assert any(s["id"] == "payload_8kg" for s in rep["scenarios"])
    finally:
        state.close()


def test_prepare_motion_and_deploy_bundle_export(tmp_path: Path, project_root: Path) -> None:
    import io
    import zipfile

    custom_refs_dir = project_root / "rl_lab" / "assets" / "custom_refs"
    pre_existing_refs = set(custom_refs_dir.glob("*")) if custom_refs_dir.is_dir() else set()
    state, client = _make_client(tmp_path, project_root, motions_dir=project_root / "motions")
    created_ref: Path | None = None
    try:
        with client:
            r_prep = client.post(
                "/api/rl/prepare_motion",
                json={"motion_id": "闪身步_原版视频_robotera_l7"},
            )
            assert r_prep.status_code == 200, r_prep.text
            pb = r_prep.json()
            assert pb["ok"] is True
            assert pb["frames"] > 100
            assert pb["duration_s"] > 5.0
            assert pb["ref_npz"].startswith("rl_lab/assets/custom_refs/")
            created_ref = project_root / pb["ref_npz"]
            assert created_ref.is_file()

            # Path traversal must be rejected
            r_bad = client.post("/api/rl/prepare_motion", json={"motion_id": "../secret"})
            assert r_bad.status_code in (400, 404)

            r_zip = client.get("/api/rl/export/l7_shanshenbu_v5")
            assert r_zip.status_code == 200, r_zip.text
            assert "application/zip" in r_zip.headers.get("content-type", "")
            zf = zipfile.ZipFile(io.BytesIO(r_zip.content))
            names = set(zf.namelist())
            assert {"policy.onnx", "policy_meta.json", "ref_motion.npz", "deploy_example.py", "README.md"}.issubset(names)
            compile(zf.read("deploy_example.py").decode("utf-8"), "deploy_example.py", "exec")
    finally:
        state.close()
        if created_ref is not None and created_ref not in pre_existing_refs and created_ref.is_file():
            try:
                created_ref.unlink()
            except OSError:
                pass


def test_showdown_three_way_rl_policy(tmp_path: Path, project_root: Path) -> None:
    state, client = _make_client(tmp_path, project_root, motions_dir=project_root / "motions")
    try:
        with client:
            r = client.post(
                "/api/sim/showdown/run",
                json={
                    "motion_id": "闪身步_原版视频_robotera_l7",
                    "controller": "rl_policy",
                    "max_duration_s": 3.0,
                },
            )
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["ok"] is True
            assert body["controller"] == "rl_policy"
            assert str(body["policy_id"]).startswith("l7_shanshenbu_")
            assert body["survival_pct"] == 100.0
            assert body["feasibility_score"] >= 60.0
            assert body["left_grf_peak_n"] + body["right_grf_peak_n"] > 200.0
            assert len(body["timeline"]) > 10
            assert len(body["timeline"][0]["phy_qpos"]) == 36
    finally:
        state.close()
