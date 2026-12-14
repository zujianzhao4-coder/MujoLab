"""XHAND tabletop cube-grasping physics scene and MP4 export tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.retarget.hand_retarget import HandRetargeter
from studio.teleop.grasp_scene import GraspSceneManager
from studio.teleop.synthetic_hand import synthetic_landmarks


def test_grasp_scene_physics_collision_and_reset() -> None:
    gm = GraspSceneManager()
    ret = HandRetargeter("robotera_xhand_right")
    try:
        st0 = gm.set_enabled(True, "robotera_xhand_right")
        assert st0["grasp_scene"] is True
        assert len(st0["objects"]) >= 2
        cube0_pos = list(st0["objects"][0]["pos"])

        peak_contacts = 0
        for i in range(14):
            pose = "open" if i < 3 else "fist"
            ret.update(None, world_landmarks=synthetic_landmarks(pose, "right"))
            st = gm.step_with_retargeter(ret, substeps=6)
            assert np.all(np.isfinite(gm.data.qpos))
            assert np.all(np.isfinite(gm.data.qvel))
            peak_contacts = max(peak_contacts, int(st["grasp_contacts"]))

        assert peak_contacts > 0, "握拳抓取过程中应产生真实物理碰撞接触"
        cube_after = gm.status()["objects"][0]["pos"]
        assert not np.allclose(cube_after, cube0_pos, atol=1e-4)

        reset_st = gm.reset()
        assert reset_st["grasp_contacts"] == 0
        assert np.allclose(reset_st["objects"][0]["pos"], cube0_pos, atol=1e-3)
    finally:
        gm.close()


def test_hand_grasp_api_and_export_mp4(tmp_path: Path, tmp_motions: Path, project_root: Path) -> None:
    exports_dir = tmp_path / "exports"
    state = AppState(motions_dir=tmp_motions, exports_dir=exports_dir, policies_dir=tmp_path / "policies")
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as client:
            r_on = client.post(
                "/api/hand/grasp_scene",
                json={"enabled": True, "model_id": "robotera_xhand_right"},
            )
            assert r_on.status_code == 200
            assert r_on.json()["grasp_scene"] is True

            status = client.get("/api/hand/status").json()
            assert status["grasp_scene"] is True

            r_exp = client.post("/api/hand/export_mp4", json={"duration_sec": 0.6, "fps": 12})
            assert r_exp.status_code == 200, r_exp.text
            body = r_exp.json()
            assert body["ok"] is True and body["size_bytes"] > 0
            mp4_file = exports_dir / body["filename"]
            assert mp4_file.is_file()

            cap = cv2.VideoCapture(str(mp4_file))
            assert cap.isOpened()
            try:
                ok, frame = cap.read()
                assert ok and frame is not None and float(frame.mean()) > 5.0
            finally:
                cap.release()
    finally:
        state.close()
