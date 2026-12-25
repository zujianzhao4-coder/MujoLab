"""Multi-robot side-by-side comparison Arena PK and MP4 export tests."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.sim.arena import MultiRobotArena, _ascii_safe_hud_text

FOUR_HUMANOIDS = ["robotera_l7", "unitree_g1", "agibot_x2", "fourier_gr2"]


def test_arena_four_robots_metrics_and_composite_jpeg(tmp_motions: Path) -> None:
    arena = MultiRobotArena(motions_dir=tmp_motions)
    try:
        started = arena.start(FOUR_HUMANOIDS, action_id="wave", loop=True)
        assert started["ok"] is True
        assert started["running"] is True
        assert started["models"] == FOUR_HUMANOIDS

        arena.step_all(0.4)
        frame = arena.render_frame()
        assert frame["type"] == "arena_frame"
        assert frame["frame_jpeg"], "拼接 JPEG 不能为空"
        raw = base64.b64decode(frame["frame_jpeg"])
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert img is not None and img.shape[0] >= 360 and img.shape[1] >= 480
        assert float(img.mean()) > 5.0

        metrics = frame["metrics"]
        assert len(metrics) == 4
        for m in metrics:
            for key in ("limit_hit_rate", "dof_utilization", "tracking_error_rad", "base_z"):
                assert np.isfinite(m[key]), f"{m['model_id']} {key} 非有限"
            assert m["dof"] > 0

        arena.set_action(action_id="squat", speed=1.2)
        arena.step_all(0.3)
        st2 = arena.state()
        assert st2["active_action_id"] == "squat"
    finally:
        arena.close()


def test_arena_export_mp4_via_api(tmp_path: Path, tmp_motions: Path, project_root: Path) -> None:
    exports_dir = tmp_path / "exports"
    state = AppState(motions_dir=tmp_motions, exports_dir=exports_dir, policies_dir=tmp_path / "policies")
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as client:
            r_start = client.post(
                "/api/arena/start",
                json={"model_ids": FOUR_HUMANOIDS, "action_id": "wave", "loop": True},
            )
            assert r_start.status_code == 200
            r_exp = client.post(
                "/api/arena/export_mp4",
                json={"duration_sec": 0.6, "fps": 12, "reveal_finder": False},
            )
            assert r_exp.status_code == 200, r_exp.text
            body = r_exp.json()
            assert body["ok"] is True
            assert body["size_bytes"] > 0
            mp4_file = exports_dir / body["filename"]
            assert mp4_file.is_file()

            cap = cv2.VideoCapture(str(mp4_file))
            assert cap.isOpened()
            try:
                ok, frame = cap.read()
                assert ok and frame is not None
                assert float(frame.mean()) > 5.0, "导出视频不能全黑"
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                assert count > 0
            finally:
                cap.release()
    finally:
        state.close()


def test_arena_chinese_hud_and_fourier_gr2_skybox(tmp_motions: Path) -> None:
    safe = _ascii_safe_hud_text("ARENA PK | 闪身步（原版视频） | progress 32%")
    assert "?" not in safe
    assert "shanshenbu" in safe

    arena = MultiRobotArena(motions_dir=tmp_motions)
    try:
        arena.start(["robotera_l7", "fourier_gr2"], action_id="wave", loop=True)
        arena.step_all(0.2)
        rgb = arena.render_grid_rgb()
        # Bottom HUD strip (last 26 rows) must have crisp light text rendered over dark bar
        hud_strip = rgb[-26:, :, :]
        assert int((hud_strip.max(axis=2) > 160).sum()) > 80

        # Right tile (fourier_gr2) below the 34px header bar must have bright daylight studio skybox, not pure black
        gr2_sky = rgb[42:80, arena.TILE_W + 10 : arena.TILE_W + 110, :]
        assert float(gr2_sky.mean()) > 180.0
        assert float(gr2_sky[:, :, 2].mean()) >= float(gr2_sky[:, :, 0].mean())
    finally:
        arena.close()
