"""Level 1 studio look / PBR / camera engine, 9:16 & 16:9 exports, and Level 2 cloud sync tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.core import cloud_sync
from studio.core.render import OffscreenRenderer
from studio.core.studio_look import (
    CAMERA_MODES,
    COLOR_SCHEMES,
    VISUAL_PRESETS,
    StudioLookConfig,
    compute_studio_camera,
)
from studio.sim.engine import SimStudio
from studio.teleop.grasp_scene import GraspSceneManager


def test_studio_look_presets_color_schemes_and_non_destructive_restore() -> None:
    model = mujoco.MjModel.from_xml_path("models/robotera/l7/l7_29dof_neck_fixed.xml")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    orig_tex = model.tex_data.copy()
    orig_mat_refl = model.mat_reflectance.copy()

    rend = OffscreenRenderer(
        model,
        height=240,
        width=320,
        look=StudioLookConfig(visual_preset="classic_raw", material_override=False),
    )
    try:
        center = np.array([0.0, 0.0, 0.85])
        raw_img = rend.render(data, center=center, radius=1.0, azimuth=210.0, elevation=-10.0, distance_scale=2.5).copy()

        preset_imgs: dict[str, np.ndarray] = {}
        for preset_id in VISUAL_PRESETS:
            look = StudioLookConfig(visual_preset=preset_id, material_override=(preset_id != "classic_raw"))
            img = rend.render(
                data,
                center=center,
                radius=1.0,
                azimuth=210.0,
                elevation=-10.0,
                distance_scale=2.5,
                look=look,
            ).copy()
            assert img.shape == (240, 320, 3)
            assert float(img.mean()) > 5.0, preset_id
            preset_imgs[preset_id] = img

        # studio_dark must clearly transform the raw blue/white checkerboard look
        assert float(np.abs(preset_imgs["studio_dark"].astype(float) - raw_img.astype(float)).mean()) > 10.0
        # gallery_light must be bright warm gallery tone (including skybox update on live switch)
        assert float(preset_imgs["gallery_light"].mean()) > 80.0
        assert float(preset_imgs["gallery_light"][10, 15].mean()) > 180.0
        assert float(preset_imgs["studio_dark"][10, 15, 2]) > float(preset_imgs["studio_dark"][10, 15, 0]) + 10.0
        # cyber_neon vs studio_dark must visibly differ due to dual neon rim lights
        assert float(np.abs(preset_imgs["cyber_neon"].astype(float) - preset_imgs["studio_dark"].astype(float)).mean()) > 1.5

        # Color schemes & material_override toggle
        scheme_imgs = {}
        for scheme_id in COLOR_SCHEMES:
            scheme_imgs[scheme_id] = rend.render(
                data,
                center=center,
                radius=1.0,
                azimuth=210.0,
                elevation=-10.0,
                distance_scale=2.5,
                look=StudioLookConfig(visual_preset="studio_dark", material_override=True, color_scheme=scheme_id),
            ).copy()
        assert float(np.abs(scheme_imgs["star_titanium"].astype(float) - scheme_imgs["night_carbon"].astype(float)).mean()) > 1.0
        assert float(np.abs(scheme_imgs["space_silver"].astype(float) - scheme_imgs["night_carbon"].astype(float)).mean()) > 1.0

        # Toggling back to classic_raw restores original textures & floor reflectance
        restored = rend.render(
            data,
            center=center,
            radius=1.0,
            azimuth=210.0,
            elevation=-10.0,
            distance_scale=2.5,
            look=StudioLookConfig(visual_preset="classic_raw", material_override=False),
        ).copy()
        assert np.array_equal(model.tex_data, orig_tex)
        assert np.allclose(model.mat_reflectance, orig_mat_refl)
        assert float(np.abs(restored.astype(float) - raw_img.astype(float)).mean()) < 1.0
    finally:
        rend.close()


def test_camera_modes_behavior() -> None:
    model = mujoco.MjModel.from_xml_path("models/robotera/l7/l7_29dof_neck_fixed.xml")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    base_cam = {"azimuth": 210.0, "elevation": -8.0, "distance_scale": 2.9, "pan": [0.0, 0.0]}
    center = np.array([0.0, 0.0, 0.9])

    assert set(CAMERA_MODES) == {"static", "orbit", "hero", "tracking"}

    _, az0, el0, dist0, _ = compute_studio_camera("static", base_cam, center, 1.0, 2.0, model=model, data=data)
    assert az0 == pytest.approx(210.0)
    assert el0 == pytest.approx(-8.0)

    _, az_orb, _, _, _ = compute_studio_camera("orbit", base_cam, center, 1.0, 3.0, model=model, data=data)
    assert az_orb > 210.0

    _, _, el_hero, dist_hero, _ = compute_studio_camera("hero", base_cam, center, 1.0, 1.0, model=model, data=data)
    assert -12.0 <= el_hero <= -6.0
    assert dist_hero < dist0

    # Tracking follows pelvis translation
    data.qpos[0] = 1.25
    data.qpos[1] = -0.65
    mujoco.mj_forward(model, data)
    lookat_track, _, _, _, _ = compute_studio_camera("tracking", base_cam, center, 1.0, 0.5, model=model, data=data)
    assert lookat_track[0] > 0.8 and lookat_track[1] < -0.4

    # 9:16 framing expands distance_scale to prevent horizontal clipping
    _, _, _, dist_9_16, _ = compute_studio_camera("static", base_cam, center, 1.0, 0.0, aspect_ratio="9:16")
    _, _, _, dist_16_9, _ = compute_studio_camera("static", base_cam, center, 1.0, 0.0, aspect_ratio="16:9")
    assert dist_9_16 > dist_16_9


def test_grasp_scene_preserves_object_colors_under_studio_look() -> None:
    gm = GraspSceneManager()
    try:
        gm.set_enabled(True, "robotera_xhand_right")
        rgb = gm.render_rgb(width=320, height=240)
        assert rgb.shape == (240, 320, 3)
        assert float(rgb.mean()) > 5.0
        # Red cube must stay visibly red-dominant somewhere in the scene
        red_excess = rgb[:, :, 0].astype(float) - np.maximum(rgb[:, :, 1], rgb[:, :, 2]).astype(float)
        assert float(red_excess.max()) > 35.0
    finally:
        gm.close()


def test_grasp_scene_model_switch_and_export_isolation(tmp_path: Path) -> None:
    from studio.retarget.hand_retarget import HandRetargeter

    gm = GraspSceneManager()
    ret = HandRetargeter("robotera_xhand_right")
    ret.config.smoothing = 0.42
    try:
        gm.set_enabled(True, "robotera_xhand_right")
        right_geoms = set(gm._hand_geom_ids)
        assert right_geoms
        gm.set_enabled(True, "robotera_xhand_left")
        left_geoms = set(gm._hand_geom_ids)
        assert left_geoms
        assert len(left_geoms) <= gm.model.ngeom

        # Live retargeter smoothing filter state must not be overwritten by export_mp4
        ret_prev_smoothed = ret._smoothed.copy()
        out = gm.export_mp4(ret, duration_sec=0.5, fps=10, exports_dir=tmp_path, aspect_ratio="16:9")
        assert out["ok"] is True
        assert (out["width"], out["height"]) == (1920, 1080)
        assert ret._smoothed == pytest.approx(ret_prev_smoothed)
    finally:
        gm.close()


def test_sim_studio_look_epoch_and_export_restore(tmp_path: Path) -> None:
    st = SimStudio("robotera_l7", control_mode="standing_hold")
    try:
        ep0 = st._look_epoch
        st.set_visual(visual_preset="studio_dark", color_scheme="star_titanium", camera_mode="static")
        assert st._look_epoch > ep0
        ep1 = st._look_epoch
        res = st.export_mp4(
            aspect_ratio="9:16",
            duration_sec=0.5,
            fps=10,
            visual_preset="gallery_light",
            exports_dir=tmp_path,
        )
        assert res["ok"] is True
        assert (res["width"], res["height"]) == (1080, 1920)
        assert st._look_epoch > ep1
        assert st.look.visual_preset == "studio_dark"
        assert st.recording is False
    finally:
        st.close()


def test_visual_routes_and_aspect_ratio_exports_across_engines(
    tmp_path: Path,
    tmp_motions: Path,
    project_root: Path,
) -> None:
    exports_dir = tmp_path / "exports"
    state = AppState(
        motions_dir=tmp_motions,
        exports_dir=exports_dir,
        policies_dir=project_root / "policies",
    )
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as client:
            # 1) Visual GET/POST & validation
            vis0 = client.get("/api/sim/visual")
            assert vis0.status_code == 200
            b0 = vis0.json()
            assert b0["visual_preset"] == "gallery_light"
            assert b0["material_override"] is True
            assert b0["color_scheme"] == "star_titanium"
            assert b0["camera_mode"] == "static"
            assert len(b0["visual_presets"]) == 4
            assert len(b0["color_schemes"]) == 3
            assert len(b0["camera_modes"]) == 4

            assert client.post("/api/sim/visual", json={"visual_preset": "nope"}).status_code == 400
            vis1 = client.post(
                "/api/sim/visual",
                json={
                    "visual_preset": "cyber_neon",
                    "color_scheme": "night_carbon",
                    "camera_mode": "orbit",
                    "material_override": True,
                },
            )
            assert vis1.status_code == 200
            assert vis1.json()["visual_preset"] == "cyber_neon"
            assert vis1.json()["color_scheme"] == "night_carbon"
            assert vis1.json()["camera_mode"] == "orbit"

            # 2) SimStudio 9:16 (1080x1920) & 16:9 (1920x1080) MP4 export
            for ratio, exp_size in (("9:16", (1080, 1920)), ("16:9", (1920, 1080))):
                r_exp = client.post(
                    "/api/sim/export_mp4",
                    json={
                        "aspect_ratio": ratio,
                        "duration_sec": 0.5,
                        "fps": 10,
                        "action_id": "wave",
                        "camera_mode": "hero",
                        "visual_preset": "studio_dark",
                    },
                )
                assert r_exp.status_code == 200, r_exp.text
                body = r_exp.json()
                assert body["width"] == exp_size[0]
                assert body["height"] == exp_size[1]
                mp4 = exports_dir / body["filename"]
                cap = cv2.VideoCapture(str(mp4))
                assert cap.isOpened()
                try:
                    ok, frame = cap.read()
                    assert ok and frame is not None
                    assert frame.shape[1] == exp_size[0] and frame.shape[0] == exp_size[1]
                    assert float(frame.mean()) > 5.0
                finally:
                    cap.release()

            # 3) Arena 9:16 (1080x1920) MP4 export
            assert client.post(
                "/api/arena/start",
                json={"model_ids": ["robotera_l7", "unitree_g1"], "action_id": "wave"},
            ).status_code == 200
            r_arena = client.post(
                "/api/arena/export_mp4",
                json={"duration_sec": 0.5, "fps": 10, "aspect_ratio": "9:16"},
            )
            assert r_arena.status_code == 200, r_arena.text
            assert (r_arena.json()["width"], r_arena.json()["height"]) == (1080, 1920)
            assert client.post("/api/arena/stop").status_code == 200

            # 4) Policy 9:16 (1080x1920) with tracking camera
            plist = client.get("/api/policy/list").json()
            if plist["count"] > 0:
                pid = plist["policies"][0]["policy_id"]
                assert client.post("/api/policy/load", json={"policy_id": pid}).status_code == 200
                r_pol = client.post(
                    "/api/policy/export_mp4",
                    json={"duration_sec": 0.5, "fps": 10, "aspect_ratio": "9:16", "camera_mode": "tracking"},
                )
                assert r_pol.status_code == 200, r_pol.text
                assert (r_pol.json()["width"], r_pol.json()["height"]) == (1080, 1920)
                assert r_pol.json()["camera_mode"] == "tracking"

            # 5) Hand grasp 9:16 (1080x1920)
            assert client.post(
                "/api/hand/grasp_scene",
                json={"enabled": True, "model_id": "robotera_xhand_right"},
            ).status_code == 200
            r_hand = client.post(
                "/api/hand/export_mp4",
                json={"duration_sec": 0.5, "fps": 10, "aspect_ratio": "9:16"},
            )
            assert r_hand.status_code == 200, r_hand.text
            assert (r_hand.json()["width"], r_hand.json()["height"]) == (1080, 1920)

            # 6) Scene bundle export (.npz 6-DoF)
            r_bun = client.post(
                "/api/export/scene_bundle",
                json={"duration_sec": 0.6, "fps": 30, "action_id": "wave", "upload_to_cloud": False},
            )
            assert r_bun.status_code == 200, r_bun.text
            bun_body = r_bun.json()
            assert bun_body["ok"] is True
            assert bun_body["frames"] == 18
            bun_path = exports_dir / "bundles" / bun_body["filename"]
            assert bun_path.is_file()
            npz = np.load(bun_path, allow_pickle=True)
            assert npz["body_xpos"].shape == (18, bun_body["nbody"], 3)
            assert npz["body_xquat"].shape == (18, bun_body["nbody"], 4)
            assert len(npz["body_names"]) == bun_body["nbody"]
            assert float(npz["fps"]) == pytest.approx(30.0)
            meta = json.loads(str(npz["metadata_json"]))
            assert meta["model_id"] == "robotera_l7"
            assert "camera_params" in meta
    finally:
        state.close()


def test_cloud_sync_rclone_detection_and_mock_upload(
    tmp_path: Path,
    tmp_motions: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    clip = exports_dir / "demo_clip.mp4"
    clip.write_bytes(b"fake-mp4-data")

    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(list(cmd))
        if cmd[1] == "listremotes":
            return SimpleNamespace(returncode=0, stdout="nas-backup:\ngdrive-main:\n", stderr="")
        if cmd[1] == "copy":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

    monkeypatch.setattr(cloud_sync, "find_rclone", lambda: "/opt/homebrew/bin/rclone")
    monkeypatch.setattr(cloud_sync.subprocess, "run", fake_run)

    state = AppState(motions_dir=tmp_motions, exports_dir=exports_dir)
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as client:
            st_res = client.get("/api/cloud/status").json()
            assert st_res["ok"] is True
            assert st_res["rclone_available"] is True
            assert st_res["gdrive_main_ready"] is True
            assert st_res["remote_clips_dir"] == "gdrive-main:CreatorHub/03_Ready_Clips/"
            assert st_res["remote_bundles_dir"] == "gdrive-main:CreatorHub/02_Scene_Bundles/"

            sync_res = client.post("/api/cloud/sync_clip", json={"filename": "demo_clip.mp4"})
            assert sync_res.status_code == 200
            body = sync_res.json()
            assert body["ok"] is True
            assert body["synced_files"][0]["remote_path"] == "gdrive-main:CreatorHub/03_Ready_Clips/demo_clip.mp4"
            assert any("copy" in c and "gdrive-main:CreatorHub/03_Ready_Clips" in c[-1] for c in calls)

            # Path traversal rejected
            bad = client.post("/api/cloud/sync_clip", json={"filename": "../secret.mp4"})
            assert bad.status_code == 404
    finally:
        state.close()
