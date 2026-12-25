"""Comprehensive V3 Daylight Pro Studio, Three.js 3D, Physics Closure, Retarget Precision & AI-Native tests."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.desktop_app import WINDOW_BACKGROUND
from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.config import VideoRetargetSettings
from studio.core.studio_look import DEFAULT_VISUAL_PRESET
from studio.nl import controller as nl_controller
from studio.retarget.video_retarget import (
    HumanoidRetargeter,
    build_pose_track,
    build_trajectory,
    extract_pose_from_video,
    load_humanoid_layout,
)
from studio.sim.engine import SimStudio
from studio.sim.motion_library import save_motion


@pytest.fixture()
def v3_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(nl_controller, "CONFIG_DIR", tmp_path / "nl_cfg")
    monkeypatch.setattr(nl_controller, "CONFIG_FILE", tmp_path / "nl_cfg" / "llm_config.json")
    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    app = create_app(state=st, motions_dir=tmp_path / "motions")
    with TestClient(app) as client:
        yield client, st, tmp_path
    st.close()


def test_daylight_defaults_and_static_bundle(v3_client) -> None:
    client, _st, _tmp = v3_client
    assert DEFAULT_VISUAL_PRESET == "gallery_light"
    assert WINDOW_BACKGROUND.upper() == "#F6F8FB"

    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert 'data-theme="light"' in html
    assert "#F6F8FB" in html
    assert "/static/styles.css?v=" in html
    assert "/static/app.js?v=" in html

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "--studio-bg: #F6F8FB" in css.text or "#F6F8FB" in css.text

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert len(js.content) > 10_000


def test_threejs_scene_manifest_binary_meshes_and_webgl_ws(v3_client) -> None:
    client, _st, _tmp = v3_client
    scene_res = client.get("/api/sim/scene")
    assert scene_res.status_code == 200
    manifest = scene_res.json()
    assert manifest["ok"] is True
    assert manifest["model_id"] == "robotera_l7"
    assert manifest["ngeom"] >= 75
    roles = {g["role"] for g in manifest["geoms"]}
    assert {"visual", "collision", "floor", "prop"}.issubset(roles)

    bin_res = client.get("/api/sim/meshes/robotera_l7.bin")
    assert bin_res.status_code == 200
    raw = bin_res.content
    # TestClient may transparently decode gzip; check decompressed buffer length matches manifest
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    mb = manifest["mesh_buffer"]
    expected_len = mb["verts_byte_length"] + mb["faces_byte_length"]
    assert len(raw) == expected_len

    # WebGL 3D WS stream emits lightweight float32 poses and NO frame_jpeg
    with client.websocket_connect("/ws/sim") as ws:
        ws.send_text(json.dumps({"kind": "render_mode", "render_mode": "webgl"}))
        frame = None
        for _ in range(5):
            msg = json.loads(ws.receive_text())
            if msg.get("geom_xpos_b64"):
                frame = msg
                break
        assert frame is not None
        assert "frame_jpeg" not in frame or not frame["frame_jpeg"]
        xpos = np.frombuffer(base64.b64decode(frame["geom_xpos_b64"]), dtype=np.float32)
        assert xpos.size == manifest["ngeom"] * 3
        assert np.all(np.isfinite(xpos))
        assert "telemetry" in frame
        assert "left_grf_n" in frame["telemetry"]


def test_physics_closure_environment_push_ball_and_step(v3_client) -> None:
    client, _st, _tmp = v3_client

    # Environment controls (ice friction, moon gravity, slope, wind)
    env_r = client.post(
        "/api/sim/environment",
        json={"gravity_preset": "moon", "surface_preset": "ice", "slope_deg": 5.0, "wind_n": 10.0},
    )
    assert env_r.status_code == 200
    env = env_r.json()["environment"]
    assert env["gravity_preset"] == "moon"
    assert env["surface_preset"] == "ice"
    assert env["friction_mu"] <= 0.1
    assert env["slope_deg"] == pytest.approx(5.0)

    # Restore earth + asphalt
    assert client.post("/api/sim/environment", json={"gravity_preset": "earth", "surface_preset": "asphalt", "slope_deg": 0.0, "wind_n": 0.0}).status_code == 200

    # Push impulse auto-switches standing_hold -> pd_servo and stays finite
    push_r = client.post("/api/sim/push", json={"force_n": 65.0, "direction_deg": 90.0, "duration_s": 0.2})
    assert push_r.status_code == 200
    assert push_r.json()["control_mode"] == "pd_servo"

    # Throw physics softball and step physics without divergence
    ball_r = client.post(
        "/api/sim/throw_ball",
        json={"mass_kg": 3.0, "speed_mps": 9.0, "azimuth_deg": 0.0, "target_height_m": 1.0},
    )
    assert ball_r.status_code == 200
    assert ball_r.json()["ok"] is True

    # Pause & single-step works cleanly
    assert client.post("/api/sim/mode", json={"control_mode": "paused"}).status_code == 200
    step_r = client.post("/api/sim/step", json={"steps": 10})
    assert step_r.status_code == 200
    tel = client.get("/api/sim/telemetry").json()
    assert tel["ok"] is True
    assert np.isfinite(tel["base_z"])
    assert np.isfinite(tel["peak_torque_nm"])

    # Clear balls cleanly
    assert client.post("/api/sim/clear_balls").status_code == 200


def test_showdown_kinematic_vs_real_physics(v3_client) -> None:
    client, _st, _tmp = v3_client
    r_wbc = client.post(
        "/api/sim/showdown/run",
        json={"motion_id": "preset:squat", "controller": "pd_wbc", "kp": 140.0, "kd": 10.0, "max_duration_s": 2.4},
    )
    assert r_wbc.status_code == 200
    wbc = r_wbc.json()
    assert wbc["ok"] is True
    assert wbc["feasibility_score"] >= 70.0
    assert wbc["survival_pct"] == pytest.approx(100.0)
    assert len(wbc["timeline"]) >= 10
    assert len(wbc["diagnostics"]) >= 1

    r_pd = client.post(
        "/api/sim/showdown/run",
        json={"motion_id": "preset:squat", "controller": "pd_only", "kp": 140.0, "kd": 10.0, "max_duration_s": 2.4},
    )
    assert r_pd.status_code == 200
    pd_only = r_pd.json()
    assert pd_only["feasibility_score"] < wbc["feasibility_score"]


def test_video_retarget_precision_sync_scrubber_and_recalibrate(v3_client, demo_video: Path) -> None:
    client, _st, tmp_path = v3_client
    settings = VideoRetargetSettings(pose_backend="mediapipe_heavy", foot_lock=True)
    ex = extract_pose_from_video(demo_video, max_frames=36, pose_backend="mediapipe_heavy", capture_strip=True)
    track = build_pose_track(ex, settings)
    layout = load_humanoid_layout("robotera_l7")
    res = HumanoidRetargeter("robotera_l7", layout=layout, settings=settings).retarget(track)
    traj = build_trajectory("robotera_l7", res, layout=layout, fps=track.fps)

    # Exact generalized velocity shape (T, nv)
    assert traj.qvel.shape[1] == layout.model.nv
    assert res.foot_skating_mm_s < 25.0, f"foot skating too high: {res.foot_skating_mm_s}"
    assert res.mean_joint_err < 0.15

    meta = save_motion(
        res,
        traj,
        ex,
        track,
        "v3_precision_demo",
        "robotera_l7",
        layout.path,
        motions_dir=tmp_path / "motions",
        source_video_path=demo_video,
    )

    # Pose track + video streaming + frame seek + recalibration + reset
    pt_r = client.get(f"/api/motions/{meta.motion_id}/pose_track")
    assert pt_r.status_code == 200
    pt = pt_r.json()
    assert pt["ok"] is True
    assert pt["has_video"] is True
    assert len(pt["timestamps"]) >= 10
    assert len(pt["image_xy"]) == len(pt["timestamps"])
    assert len(pt["foot_contact"]) == len(pt["timestamps"])

    vid_r = client.get(f"/api/motions/{meta.motion_id}/video")
    assert vid_r.status_code == 200
    assert len(vid_r.content) > 1000

    seek_r = client.post(f"/api/motions/{meta.motion_id}/seek", json={"t": 0.3})
    assert seek_r.status_code == 200
    sk = seek_r.json()
    assert sk["ok"] is True
    assert sk["geom_xpos_b64"]
    assert sk["geom_xmat_b64"]

    cal_r = client.post(
        f"/api/motions/{meta.motion_id}/recalibrate",
        json={"height_offset_m": 0.02, "mirror": True, "trunk_pitch_deg": 3.0, "smooth_strength": 0.6},
    )
    assert cal_r.status_code == 200
    assert cal_r.json()["ok"] is True

    rst_r = client.post(f"/api/motions/{meta.motion_id}/recalibrate", json={"reset": True})
    assert rst_r.status_code == 200
    assert rst_r.json()["ok"] is True


def test_deepseek_tool_calling_sse_and_learn_ab_runner(v3_client) -> None:
    client, _st, _tmp = v3_client

    tools_r = client.get("/api/nl/tools")
    assert tools_r.status_code == 200
    assert tools_r.json()["count"] == 12

    gw_r = client.get("/api/nl/gateway_probe")
    assert gw_r.status_code == 200
    assert "local_gateway_available" in gw_r.json()

    # Streaming SSE offline co-pilot executes real tools + emits comparison_card + delta + done
    sse_r = client.post(
        "/api/nl/chat/stream",
        json={"message": "为什么深蹲会倒？帮我对比 Kp Kd 看看", "use_llm": False},
    )
    assert sse_r.status_code == 200
    assert "text/event-stream" in sse_r.headers["content-type"]
    body_text = sse_r.text
    for ev_type in ("event: meta", "event: tool_call", "event: tool_result", "event: comparison_card", "event: delta", "event: done"):
        assert ev_type in body_text, f"Missing SSE event: {ev_type}"

    # Automated Learning Lab A/B runner
    ab_r = client.post(
        "/api/learn/ab_run",
        json={"module_id": "lab_pd_control", "experiment_id": "pd_underdamped_vs_critical"},
    )
    assert ab_r.status_code == 200
    ab = ab_r.json()
    assert ab["ok"] is True
    assert len(ab["variant_a"]["curves"]["t"]) >= 5
    assert len(ab["variant_b"]["curves"]["t"]) >= 5
    assert ab["metrics_a"]["peak_torque_nm"] != ab["metrics_b"]["peak_torque_nm"]
