"""L2 true-gravity Sim2Sim ONNX closed-loop policy tests (>=500 steps + push)."""

from __future__ import annotations

from pathlib import Path

import cv2
import mujoco
import numpy as np
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.policy.runner import PolicyRunner


def test_builtin_policy_runs_500_steps_true_gravity_and_survives_push(project_root: Path) -> None:
    runner = PolicyRunner(policies_dir=project_root / "policies")
    try:
        items = runner.list_policies()
        assert len(items) >= 1
        pid = items[0]["policy_id"]

        loaded = runner.load(pid)
        assert loaded["policy_id"] == pid
        assert loaded["finite"] is True
        assert loaded["base_z"] > 0.6

        # Verify true -9.81 gravity and floating base (6 DoFs: 3 slide + ball/free)
        assert np.allclose(runner._model.opt.gravity, [0.0, 0.0, -9.81], atol=1e-5)
        free_or_ball = [
            int(runner._model.jnt_type[j])
            for j in range(runner._model.njnt)
            if int(runner._model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL))
        ]
        assert free_or_ball, "策略模型必须具备自由浮动基座"

        runner.set_command(vx=0.4, vy=0.0, yaw_rate=0.0)
        st1 = runner.step(250)
        assert st1["step_count"] == 250
        assert st1["finite"] is True
        assert st1["fell"] is False
        assert st1["base_z"] > 0.6

        # Apply real external push impulse mid-walk
        push_st = runner.apply_push(force_n=80.0, direction_deg=0.0, duration_s=0.15)
        assert push_st["last_push"] is not None
        assert push_st["last_push"]["force_n"] == 80.0

        st2 = runner.step(300)
        assert st2["step_count"] == 550
        assert st2["sim_time"] >= 5.0
        assert st2["finite"] is True
        assert st2["fell"] is False
        assert st2["base_z"] > 0.6
        assert min(st2["history"]["base_z"]) > 0.6
    finally:
        runner.close()


def test_policy_routes_and_exports_api(tmp_path: Path, tmp_motions: Path, project_root: Path) -> None:
    exports_dir = tmp_path / "exports"
    state = AppState(
        motions_dir=tmp_motions,
        exports_dir=exports_dir,
        policies_dir=project_root / "policies",
    )
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as client:
            plist = client.get("/api/policy/list").json()
            assert plist["ok"] is True and plist["count"] >= 1
            pid = plist["policies"][0]["policy_id"]

            r_load = client.post("/api/policy/load", json={"policy_id": pid})
            assert r_load.status_code == 200
            assert r_load.json()["base_z"] > 0.6

            assert client.post("/api/policy/start").status_code == 200
            assert client.post("/api/policy/command", json={"vx": 0.4, "vy": 0.0, "yaw_rate": 0.0}).status_code == 200
            r_push = client.post("/api/policy/push", json={"force_n": 60.0, "direction_deg": 45.0, "duration_s": 0.1})
            assert r_push.status_code == 200
            assert r_push.json()["last_push"]["force_n"] == 60.0

            r_exp = client.post("/api/policy/export_mp4", json={"duration_sec": 0.6, "fps": 12})
            assert r_exp.status_code == 200, r_exp.text
            exp_body = r_exp.json()
            assert exp_body["ok"] is True and exp_body["size_bytes"] > 0
            mp4_file = exports_dir / exp_body["filename"]
            assert mp4_file.is_file()

            cap = cv2.VideoCapture(str(mp4_file))
            assert cap.isOpened()
            try:
                ok, frame = cap.read()
                assert ok and frame is not None and float(frame.mean()) > 5.0
            finally:
                cap.release()

            r_list_exp = client.get("/api/exports").json()
            assert r_list_exp["count"] >= 1
            r_dl = client.get(f"/api/exports/{exp_body['filename']}")
            assert r_dl.status_code == 200 and len(r_dl.content) == exp_body["size_bytes"]
            assert client.post("/api/policy/stop").status_code == 200
    finally:
        state.close()
