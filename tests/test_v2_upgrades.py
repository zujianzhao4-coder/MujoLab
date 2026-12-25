"""Comprehensive tests for MujoLab v2.0 upgrades.

Covers:
1. Menagerie-grade XHand1 Pro-U clean MJCF (zero rest self-contacts, 20 actuators,
   clean finger presets, stable tabletop grasp, tactile finger forces, wrist XYZ API).
2. GMR-style video pose & retargeting diagnostics (pose backends, skeleton_strip,
   foot-skating & limit-hit metrics, /api/motions/backends & diagnostics endpoints).
3. Interactive 3D viewport APIs (raycast pick, live physical perturb, Mink EE IK drag,
   MuJoCo overlays, camera presets, NPZ/CSV episode dataset export).
4. Embodied AI Learning Lab API (/api/learn/modules, /api/learn/launch/{id}).
5. v2.0 Studio Cockpit & Learning Lab HTML structure + backward compatibility.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.registry import MODEL_BY_ID
from studio.sim.engine import SimStudio
from studio.teleop.grasp_scene import GraspSceneManager


@pytest.fixture()
def v2_client(tmp_path: Path):
    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    app = create_app(state=st, motions_dir=tmp_path / "motions")
    with TestClient(app) as client:
        yield client, st, tmp_path
    st.close()


# ---------------------------------------------------------------------------
# 1. XHand1 Pro-U Menagerie-Grade Physics & Grasp Scene
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_id", ("robotera_xhand_right", "robotera_xhand_left"))
def test_xhand_clean_mjcf_zero_rest_self_contacts(model_id: str) -> None:
    spec = MODEL_BY_ID[model_id]
    assert spec.rel_path.endswith("_clean.xml"), spec.rel_path
    model = mujoco.MjModel.from_xml_path(str(spec.path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.nu == 20
    assert data.ncon == 0, f"{model_id} still has {data.ncon} rest self-contacts"


def test_xhand_presets_separated_and_no_clumping() -> None:
    studio = SimStudio(model_id="robotera_xhand_right", control_mode="standing_hold")
    try:
        for preset in ("open_hand", "peace", "ok_sign", "pinch", "fist"):
            studio.play_action(preset)
            studio.advance(0.6)
            assert np.all(np.isfinite(studio.data.qpos))
            if preset in ("open_hand", "peace", "ok_sign"):
                assert studio.data.ncon == 0, f"preset {preset} has self-contacts ({studio.data.ncon})"
    finally:
        studio.close()


def test_grasp_scene_rest_stability_and_tactile_api(v2_client) -> None:
    client, _st, _tmp = v2_client
    gm = GraspSceneManager()
    try:
        gm.set_enabled(True, model_id="robotera_xhand_right")
        gm.reset()
        max_qvel = 0.0
        for _ in range(40):
            mujoco.mj_step(gm.model, gm.data)
            max_qvel = max(max_qvel, float(np.max(np.abs(gm.data.qvel))))
        assert max_qvel < 2.0, f"GraspScene exploded at rest: max_qvel={max_qvel}"
        state = gm.status()
        assert "finger_forces" in state
        assert {"thumb", "index", "mid", "ring", "pinky"}.issubset(set(state["finger_forces"].keys()))
    finally:
        gm.close()

    r1 = client.post("/api/hand/grasp_scene", json={"enabled": True, "model_id": "robotera_xhand_right"})
    assert r1.status_code == 200
    r2 = client.post("/api/hand/grasp_wrist", json={"x": 0.02, "y": -0.01, "z": 0.01})
    assert r2.status_code == 200
    body = r2.json()
    assert body["ok"] is True
    assert body["wrist_target"] == pytest.approx([0.02, -0.01, 0.01], abs=1e-4)


# ---------------------------------------------------------------------------
# 2. Interactive 3D Viewport APIs (Pick, Perturb, Mink IK Drag, Overlays, Dataset)
# ---------------------------------------------------------------------------
def test_studio_v2_3d_interactions_and_overlays(v2_client) -> None:
    client, _st, _tmp = v2_client
    assert client.post("/api/sim/load", json={"model_id": "robotera_l7", "control_mode": "standing_hold"}).status_code == 200

    # Overlays toggle
    ov = client.post("/api/sim/overlays", json={"contact_forces": True, "com": True, "joint_axes": True})
    assert ov.status_code == 200
    assert ov.json()["overlays"]["contact_forces"] is True
    assert ov.json()["overlays"]["com"] is True

    # Camera presets + pan
    for preset in ("hero", "front", "side", "top", "reset"):
        cp = client.post("/api/sim/camera_preset", json={"preset": preset})
        assert cp.status_code == 200
        assert "azimuth" in cp.json()["camera"]
    pan_res = client.post("/api/sim/camera", json={"delta_pan": [0.1, -0.05]})
    assert pan_res.status_code == 200

    # Raycast pick near center of robot
    pick = client.post("/api/sim/pick", json={"relx": 0.5, "rely": 0.5})
    assert pick.status_code == 200
    pdata = pick.json()
    assert pdata["ok"] is True
    assert pdata["hit"] is True
    assert pdata["body_name"]

    # Live Mink EE IK drag
    ik = client.post("/api/sim/ik_drag", json={"body_name": "left_wrist_roll_link", "dx": 0.06, "dy": -0.05})
    assert ik.status_code == 200
    ik_data = ik.json()
    assert ik_data["ok"] is True
    assert ik_data["body_name"] == "left_wrist_roll_link"
    assert np.isfinite(ik_data["error_cm"])

    # Physical perturb (auto-switches standing_hold -> pd_servo)
    pt = client.post("/api/sim/perturb", json={"dx": 0.25, "dy": 0.0, "strength": 150.0})
    assert pt.status_code == 200
    assert pt.json()["active"] is True
    assert pt.json()["control_mode"] == "pd_servo"
    pt_clr = client.post("/api/sim/perturb", json={"clear": True})
    assert pt_clr.status_code == 200
    assert pt_clr.json()["active"] is False

    # Episode dataset export (NPZ + CSV)
    for fmt in ("npz", "csv"):
        exp = client.post("/api/sim/export_episode", json={"format": fmt, "duration_sec": 0.4, "fps": 15.0})
        assert exp.status_code == 200
        ed = exp.json()
        assert ed["ok"] is True
        assert ed["filename"].endswith(f".{fmt}")
        assert ed["frames"] >= 5
        dl = client.get(ed["download_url"])
        assert dl.status_code == 200
        assert len(dl.content) > 100


# ---------------------------------------------------------------------------
# 3. Video Pose Backends & Retarget Diagnostics API
# ---------------------------------------------------------------------------
def test_motion_pose_backends_and_skeleton_diagnostics(v2_client, demo_video: Path) -> None:
    from studio.core.config import VideoRetargetSettings
    from studio.retarget.video_retarget import (
        HumanoidRetargeter,
        build_pose_track,
        build_trajectory,
        extract_pose_from_video,
        load_humanoid_layout,
    )
    from studio.sim.motion_library import save_motion

    client, _st, tmp_path = v2_client

    b_res = client.get("/api/motions/backends")
    assert b_res.status_code == 200
    ids = {b["id"] for b in b_res.json()["backends"]}
    assert {"mediapipe_heavy", "rtmw3d", "mediapipe_fast"}.issubset(ids)

    settings = VideoRetargetSettings(pose_backend="mediapipe_heavy", foot_lock=True)
    ex = extract_pose_from_video(demo_video, max_frames=24, pose_backend="mediapipe_heavy", capture_strip=True)
    assert ex.skeleton_strip is not None and ex.skeleton_strip.ndim == 3
    track = build_pose_track(ex, settings)
    layout = load_humanoid_layout("robotera_l7")
    res = HumanoidRetargeter("robotera_l7", layout=layout, settings=settings).retarget(track)
    assert res.mean_joint_err < 0.15
    assert 0.0 <= res.limit_hit_rate <= 1.0
    traj = build_trajectory("robotera_l7", res, layout=layout, fps=track.fps)
    meta = save_motion(res, traj, ex, track, "v2_diag_test", "robotera_l7", layout.path, motions_dir=tmp_path / "motions")

    diag = client.get(f"/api/motions/{meta.motion_id}/diagnostics")
    assert diag.status_code == 200
    dd = diag.json()
    assert dd["ok"] is True
    assert dd["has_skeleton"] is True
    assert dd["mean_tracking_err_cm"] >= 0.0

    skel = client.get(f"/api/motions/{meta.motion_id}/skeleton")
    assert skel.status_code == 200
    assert skel.headers["content-type"].startswith("image/png")


# ---------------------------------------------------------------------------
# 4. Embodied AI Learning Lab & v2.0 Frontend Shell
# ---------------------------------------------------------------------------
def test_learning_lab_api_and_v2_html(v2_client) -> None:
    client, _st, _tmp = v2_client

    mods = client.get("/api/learn/modules")
    assert mods.status_code == 200
    data = mods.json()
    assert data["count"] == 6
    assert len(data["resources"]) >= 6

    for mod_id, expected_view in (
        ("lab_physics_mjcf", "studio"),
        ("lab_wholebody_ik", "studio"),
        ("lab_dexterous_hand", "hand"),
    ):
        lr = client.post(f"/api/learn/launch/{mod_id}")
        assert lr.status_code == 200
        assert lr.json()["target_view"] == expected_view

    assert client.post("/api/learn/launch/nonexistent_lab").status_code == 404

    html = client.get("/").text
    for marker in (
        'id="view-studio"',
        'id="view-learn"',
        'id="sim-pointer-mode"',
        'id="sim-overlay-pills"',
        'id="theme-toggle"',
        'id="hand-camera-select"',
        'id="hand-tactile-grid"',
        'id="motion-backend"',
        "互动仿真台",
        "学习实验室",
        "摄像头设备",
    ):
        assert marker in html, f"index.html missing marker: {marker}"


# ---------------------------------------------------------------------------
# 5. Regression Guards: Zero Hand Clumping, Flat-Foot Squat, Real WBC Physics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_id", ("robotera_xhand_right", "robotera_xhand_left"))
def test_hand_retargeter_never_clumps_fingers_and_opposes_thumb(model_id: str) -> None:
    from studio.retarget.hand_retarget import HandRetargeter
    from studio.teleop.synthetic_hand import synthetic_landmarks

    side = "left" if "left" in model_id else "right"
    ret = HandRetargeter(model_id)
    m = ret.layout.model
    d = mujoco.MjData(m)
    for pose in ("open", "spread"):
        for _ in range(15):
            ret.update(None, world_landmarks=synthetic_landmarks(pose, side), dt=1.0 / 30.0)
        d.qpos[:] = ret.qpos_from_norm()
        mujoco.mj_forward(m, d)
        assert d.ncon == 0, f"{model_id} {pose} uncalibrated still self-collides ({d.ncon})"
    # Active positive thumb opposition on fist/pinch
    ret.calibrate(np.array([synthetic_landmarks("open", side) for _ in range(3)]))
    for _ in range(18):
        ret.update(None, world_landmarks=synthetic_landmarks("pinch", side), dt=1.0 / 30.0)
    assert ret.state()["joints"]["thumb.mcp0"]["value"] > 0.35


@pytest.mark.parametrize("model_id", ("robotera_l7", "unitree_g1"))
def test_humanoid_flat_foot_squat_never_kneels_and_wbc_real_physics(model_id: str) -> None:
    import math

    # 1) Kinematic squat keeps feet flat (< 5 deg) and knees forward of hips (never kneeling)
    st_k = SimStudio(model_id, control_mode="standing_hold")
    try:
        z0 = st_k.current_base_z()
        st_k.play_action("squat", loop=True)
        for _ in range(60):  # 1.2s peak of 2.4s squat
            st_k.advance(0.02)
        assert st_k.current_base_z() < z0 - 0.10, "squat did not actually lower pelvis"
        f_up = st_k.data.xmat[st_k._wbc_lfoot_bid].reshape(3, 3)[:, 2]
        tilt_deg = math.degrees(math.acos(np.clip(float(f_up[2]), -1.0, 1.0)))
        assert tilt_deg < 5.0, f"{model_id} kinematic squat tilted foot by {tilt_deg:.1f} deg"
    finally:
        st_k.close()

    # 2) Real MuJoCo physics (pd_servo WBC, mj_step under -9.81 m/s^2 gravity):
    #    must stand upright, execute flat-foot deep squat, and survive a 40N push!
    st_p = SimStudio(model_id, control_mode="pd_servo")
    try:
        z0 = st_p.current_base_z()
        for _ in range(25):
            st_p.advance(0.02)
        assert not st_p.fell and st_p._upright_z() > 0.95
        st_p.play_action("squat", loop=True)
        for _ in range(60):
            st_p.advance(0.02)
        assert not st_p.fell and st_p._upright_z() > 0.92
        assert st_p.current_base_z() < z0 - 0.08
        f_up = st_p.data.xmat[st_p._wbc_lfoot_bid].reshape(3, 3)[:, 2]
        tilt_wbc = math.degrees(math.acos(np.clip(float(f_up[2]), -1.0, 1.0)))
        assert tilt_wbc < 6.0, f"{model_id} WBC squat foot tilt {tilt_wbc:.1f} deg"
        for _ in range(60):
            st_p.advance(0.02)
        st_p.play_action("stand")
        st_p.apply_push_impulse(force_n=40.0, direction_deg=90.0, duration_s=0.10)
        for _ in range(50):
            st_p.advance(0.02)
        assert not st_p.fell and st_p._upright_z() > 0.90
    finally:
        st_p.close()

