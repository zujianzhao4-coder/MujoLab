"""Regression tests for the 60FPS WebGL Ghost Player, Friction DR, Stress-QA -> Eureka Flywheel, and 3D Showdown Replay."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from fastapi.testclient import TestClient

from rl_lab.config import RewardConfig
from rl_lab.train_l7_mimic import MimicRewardConfig
from rl_lab.eureka_coach import _deterministic_plan, diagnose_run
from studio.api.server import app
from studio.policy.runner import PolicyRunner
from studio.sim.playground import run_showdown


def test_friction_dr_config_ranges() -> None:
    walk_cfg = RewardConfig.for_task("walk")
    stand_cfg = RewardConfig.for_task("stand")
    mimic_cfg = MimicRewardConfig()
    assert walk_cfg.friction_min > 0.0 and walk_cfg.friction_max > walk_cfg.friction_min
    assert walk_cfg.friction_min <= 0.25 <= walk_cfg.friction_max
    assert stand_cfg.friction_min == 0.0 and stand_cfg.friction_max == 0.0
    assert mimic_cfg.slip_contact_z > 0.0
    assert isinstance(RewardConfig(), RewardConfig)


def test_policy_runner_floor_priority_overrides_foot_friction() -> None:
    runner = PolicyRunner()
    runner.load("l7_walk_v3")
    runner.set_environment(friction_mu=0.25)
    for _ in range(15):
        runner.step(1)
    assert runner._model is not None and runner._data is not None
    assert runner._data.ncon > 0
    contact_mu = float(runner._data.contact[0].friction[0])
    assert abs(contact_mu - 0.25) < 1e-4, f"Expected real contact friction 0.25, got {contact_mu}"
    runner.stop()


def test_policy_scene_meshes_and_webgl_ws_ghost_mode_switch() -> None:
    with TestClient(app) as client:
        r_load = client.post("/api/policy/load", json={"policy_id": "l7_shanshenbu_v5"})
        assert r_load.status_code == 200
        r_start = client.post("/api/policy/start")
        assert r_start.status_code == 200

        r_scene = client.get("/api/policy/scene")
        assert r_scene.status_code == 200
        scene = r_scene.json()
        assert scene["ngeom"] > 10
        assert len(scene["geoms"]) == scene["ngeom"]
        mesh_url = scene["mesh_buffer"]["url"]
        assert mesh_url.startswith("/api/policy/meshes.bin")

        r_bin = client.get(mesh_url)
        assert r_bin.status_code == 200
        assert len(r_bin.content) > 1024

        with client.websocket_connect("/ws/policy?mode=webgl") as ws:
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "policy_webgl_frame"
            assert msg["ngeom"] == scene["ngeom"]
            xpos = np.frombuffer(base64.b64decode(msg["geom_xpos_b64"]), dtype=np.float32)
            assert xpos.size == scene["ngeom"] * 3
            assert msg.get("ghost_geom_xpos_b64"), "Mimic policy must emit aligned Ghost Reference pose"
            assert msg.get("ghost_geom_xmat_b64")
            assert isinstance(msg.get("contacts"), list)
            assert len(msg.get("com_xyz", [])) == 3

            # Mid-stream seamless switch to server raytraced MJPEG and back to WebGL
            ws.send_text(json.dumps({"kind": "mode", "render_mode": "mjpeg"}))
            mjpeg_seen = False
            for _ in range(6):
                nxt = json.loads(ws.receive_text())
                if nxt.get("type") == "policy_frame" and nxt.get("frame_jpeg"):
                    mjpeg_seen = True
                    break
            assert mjpeg_seen, "Expected seamless switch from WebGL to MJPEG"

            ws.send_text(json.dumps({"kind": "mode", "render_mode": "webgl"}))
            webgl_back = False
            for _ in range(6):
                nxt = json.loads(ws.receive_text())
                if nxt.get("type") == "policy_webgl_frame" and nxt.get("geom_xpos_b64"):
                    webgl_back = True
                    break
            assert webgl_back, "Expected seamless switch back to WebGL"

        client.post("/api/policy/stop")


def test_stress_qa_flywheel_prescribes_targeted_dr() -> None:
    walk_stress = {
        "policy_id": "l7_walk_v2",
        "readiness_score": 76.2,
        "verdict": "CONDITIONAL",
        "passed_count": 4,
        "total_count": 5,
        "scenarios": [
            {"id": "nominal", "label": "标称平坦地面", "passed": True, "survived_s": 5.0, "max_tilt_deg": 4.2, "mean_slip_mm_s": 42.0, "torque_sat_pct": 0.0},
            {"id": "low_friction", "label": "湿滑瓷砖 (μ=0.25)", "passed": False, "survived_s": 1.56, "max_tilt_deg": 41.0, "mean_slip_mm_s": 210.0, "torque_sat_pct": 0.0},
        ],
        "bottlenecks": ["低摩擦湿砖 (μ=0.25) 下提前跌倒"],
    }
    diag_walk, ov_walk, _rat, _notes = diagnose_run(
        {"policy_id": "l7_walk_v2", "task": "walk", "summary": {}, "metrics_history": [], "stress_test": walk_stress},
        task="walk",
    )
    assert diag_walk["status"] in ("warning", "critical")
    assert "friction_min" in ov_walk and ov_walk["friction_min"] <= 0.25
    assert "friction_max" in ov_walk and ov_walk["friction_max"] >= 1.0

    # Offline deterministic plan must carry stress DR overrides through cleanly
    plan = _deterministic_plan(
        "基于 l7_walk_v2 的压测短板生成全地形行走方案",
        latest_run={"policy_id": "l7_walk_v2", "task": "walk", "summary": {}, "metrics_history": [], "stress_test": walk_stress},
    )
    assert plan["task"] == "walk"
    assert plan["reward_overrides"].get("friction_min", 1.0) <= 0.25


def test_showdown_emits_3d_ghost_and_physics_buffers() -> None:
    res = run_showdown("闪身步_原版视频_robotera_l7", controller="rl_policy", policy_id="l7_shanshenbu_v5")
    assert res["ngeom"] > 10
    assert res["scene_model_id"]
    timeline = res["timeline"]
    assert len(timeline) >= 20
    first = timeline[0]
    assert first.get("geom_xpos_b64")
    assert first.get("geom_xmat_b64")
    assert first.get("ghost_geom_xpos_b64")
    assert first.get("ghost_geom_xmat_b64")
    arr = np.frombuffer(base64.b64decode(first["geom_xpos_b64"]), dtype=np.float32)
    assert arr.size == res["ngeom"] * 3
