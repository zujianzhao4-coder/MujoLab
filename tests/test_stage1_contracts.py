"""Stage 1 architecture, push-impulse, video exporter, and API contract skeleton tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.filters import ExponentialSmoother
from studio.core.video_export import VideoExporter, list_exports, validate_mp4
from studio.sim.engine import SimStudio


def test_exponential_smoother_and_video_exporter(tmp_path: Path) -> None:
    sm = ExponentialSmoother(alpha=0.5)
    assert sm(0.0) == 0.0
    assert sm(1.0) == 0.5
    sm.reset()
    assert sm(2.0) == 2.0

    exporter = VideoExporter(prefix="unit", fps=12.0, exports_dir=tmp_path)
    frames = [np.full((64, 96, 3), i * 30, dtype=np.uint8) for i in range(6)]
    res = exporter.write_frames(frames)
    assert res.ok is True
    assert res.frames == 6
    assert res.size_bytes > 0
    ok, count, w, h = validate_mp4(tmp_path / res.filename)
    assert ok is True and count >= 1 and (w, h) == (96, 64)
    listed = list_exports(tmp_path)
    assert [x["filename"] for x in listed] == [res.filename]


def test_sim_studio_apply_push_impulse() -> None:
    st = SimStudio("robotera_l7", control_mode="pd_servo")
    try:
        res = st.apply_push_impulse(force_n=60.0, direction_deg=90.0, duration_s=0.05)
        assert res["ok"] is True
        assert res["force_n"] == 60.0
        assert res["angle_deg"] == 90.0
        for _ in range(30):
            st.step()
        assert st.metrics()["finite"] is True
        assert st.last_push is not None
    finally:
        st.close()


def test_stage1_api_contract_routes(tmp_path: Path, tmp_motions: Path, project_root: Path) -> None:
    state = AppState(motions_dir=tmp_motions, exports_dir=tmp_path / "exports", policies_dir=tmp_path / "policies")
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as client:
            hand = client.get("/api/hand/status").json()
            assert "grasp_scene" in hand and "grasp_contacts" in hand

            grasp = client.post("/api/hand/grasp_scene", json={"enabled": True, "model_id": "robotera_xhand_right"})
            assert grasp.status_code == 200
            assert grasp.json()["grasp_scene"] is True
            assert len(grasp.json()["objects"]) >= 2
            assert client.post("/api/hand/grasp_reset").json()["grasp_scene"] is True

            arena = client.get("/api/arena/state").json()
            assert arena["ok"] is True and arena["available_humanoids"]
            assert client.post("/api/arena/start", json={"model_ids": ["robotera_l7"]}).status_code == 400
            started = client.post("/api/arena/start", json={"model_ids": ["robotera_l7", "unitree_g1"]})
            assert started.status_code == 200 and started.json()["running"] is True
            assert client.post("/api/arena/stop").json()["running"] is False

            pol_list = client.get("/api/policy/list").json()
            assert pol_list["ok"] is True and pol_list["count"] == 0
            pol_state = client.get("/api/policy/state").json()
            assert pol_state["ok"] is True and pol_state["running"] is False
            assert client.post("/api/policy/command", json={"vx": 0.4, "vy": 0.0, "yaw_rate": 0.1}).status_code == 200
            pushed = client.post("/api/policy/push", json={"force_n": 80.0, "direction_deg": 45.0}).json()
            assert pushed["last_push"]["force_n"] == 80.0

            exports = client.get("/api/exports").json()
            assert exports["ok"] is True and exports["count"] == 0
    finally:
        state.close()
