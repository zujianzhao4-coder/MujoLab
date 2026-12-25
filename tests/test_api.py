"""FastAPI backend tests (TestClient, no server process).

Every route is exercised, including the hand WebSocket in simulated mode. All
motion artefacts are written to a temporary motions dir so the real ``motions/``
library is never polluted.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app, versioned_assets
from studio.api.state import AppState

#: deliberately assembled at runtime so the value never looks like a real key
FAKE_KEY = "unit" + "-test" + "-key"


@pytest.fixture()
def client(tmp_motions: Path, project_root: Path):
    state = AppState()
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    with TestClient(app) as c:
        yield c
    state.close()


def test_health(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["details"]["mediapipe_solutions"] is True
    assert "mujoco" in body["details"]


def test_models_grouped_in_four_categories(client: TestClient) -> None:
    res = client.get("/api/models")
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 22
    categories = {c["key"]: c for c in body["categories"]}
    assert set(categories) == {"robotera", "humanoid", "hand_arm", "quadruped_fun", "custom"}
    assert sum(c["count"] for c in categories.values()) == 22
    first = body["models"][0]
    for key in ("id", "name", "category", "dof", "nq", "nu", "description", "model_path"):
        assert key in first
    assert categories["robotera"]["title"] == "星动纪元"
    assert all(m["exists"] for m in body["models"])


def test_launch_model_unknown_and_ok(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.post("/api/models/not_a_model/launch").status_code == 404

    launched: list[list[str]] = []

    def fake_launch(argv, cwd=None, log_name="viewer"):
        launched.append(argv)
        return {"pid": 4242, "argv": argv, "running": True}

    state = client.app.state.robotera
    monkeypatch.setattr(state, "launch_child", fake_launch)
    res = client.post("/api/models/unitree_g1/launch")
    assert res.status_code == 200
    assert res.json()["pid"] == 4242
    assert launched and launched[0][:2] == ["run_sim.py", "--model"]


def test_examples_listing(client: TestClient) -> None:
    body = client.get("/api/examples").json()
    assert body["count"] >= 1
    names = [e["name"] for e in body["examples"]]
    assert "sidestep_demo.mp4" in names
    stream = client.get("/api/examples/sidestep_demo.mp4")
    assert stream.status_code == 200
    assert len(stream.content) > 1000


def test_hand_lifecycle_and_websocket(client: TestClient) -> None:
    status = client.get("/api/hand/status").json()
    assert status["running"] is False
    assert "smoothing" in status["config"]
    start = client.post("/api/hand/start", json={"mode": "simulated", "model_id": "robotera_xhand_left"})
    assert start.status_code == 200
    assert start.json()["model_id"] == "robotera_xhand_left"
    # unsupported hand model is rejected
    assert client.post("/api/hand/start", json={"model_id": "franka_panda"}).status_code == 400
    time.sleep(1.2)
    live = client.get("/api/hand/status").json()
    assert live["running"] is True
    assert live["mode"] == "simulated"
    cfg = client.post("/api/hand/config", json={"smoothing": 0.3, "spread_max_deg": 20.0,
                                                "finger_scale": [1.0, 1.1, 0.9, 1.0]})
    assert cfg.status_code == 200
    assert cfg.json()["changed"]["smoothing"] == pytest.approx(0.3)
    with client.websocket_connect("/ws/hand") as ws:
        message = ws.receive_json()
        assert message["type"] == "hand_frame"
        assert message["gesture_jpeg"]
        assert message["hand_jpeg"]
        assert message["state"]["joints"]
        assert message["status"]["running"] is True
        assert message["calibration_samples"] >= 1
    calibrate = client.post("/api/hand/calibrate", json={}).json()
    assert calibrate["ok"] is True
    assert calibrate["calibration"]["captured"] is True
    reset = client.post("/api/hand/calibrate", json={"reset": True}).json()
    assert reset["calibration"]["captured"] is False
    stopped = client.post("/api/hand/stop").json()
    assert stopped["status"]["running"] is False


def test_hand_launch_3d_validation(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.post("/api/hand/launch_3d", json={"model_id": "unitree_g1"}).status_code == 400
    state = client.app.state.robotera
    captured: list[list[str]] = []
    monkeypatch.setattr(state, "launch_child",
                        lambda argv, cwd=None, log_name="viewer":
                        (captured.append(argv) or {"pid": 1, "argv": argv}))
    res = client.post("/api/hand/launch_3d", json={"model_id": "robotera_xhand_right"})
    assert res.status_code == 200
    assert "studio.teleop.hand_live_viewer" in captured[0]


def test_motion_extract_preview_delete(client: TestClient, tmp_motions: Path) -> None:
    assert client.get("/api/motions").json()["count"] == 0
    # bad model id / missing source are rejected up front
    assert client.post("/api/motions/extract", data={"example_name": "sidestep_demo.mp4",
                                                     "model_id": "nope"}).status_code == 400
    assert client.post("/api/motions/extract", data={"model_id": "robotera_l7"}).status_code == 400
    assert client.post("/api/motions/extract", data={"example_name": "missing.mp4",
                                                     "model_id": "robotera_l7"}).status_code == 404
    res = client.post("/api/motions/extract", data={
        "example_name": "sidestep_demo.mp4",
        "model_id": "robotera_l7",
        "motion_name": "test sidestep",
    })
    assert res.status_code == 200
    job = res.json()["job"]
    assert job["status"] in {"queued", "running"}
    deadline = time.time() + 180
    status = job
    while time.time() < deadline:
        status = client.get(f"/api/motions/jobs/{job['job_id']}").json()
        if status["status"] in {"done", "failed"}:
            break
        time.sleep(0.4)
    assert status["status"] == "done", status
    assert status["progress"] == pytest.approx(1.0)
    motion_id = status["motion_id"]
    assert motion_id == "test_sidestep_robotera_l7"
    listing = client.get("/api/motions").json()
    assert listing["count"] == 1
    preview = client.get(f"/api/motions/{motion_id}/preview").json()
    assert preview["summary"]["finite"] is True
    assert preview["summary"]["frame_count"] > 100
    assert preview["preview_jpeg_b64"]
    image = client.get(f"/api/motions/{motion_id}/preview?image=true")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    # 3D replay is a child process: assert the argv it would run
    assert client.post(f"/api/motions/{motion_id}/play", json={"mode": "bogus"}).status_code == 400
    assert client.delete(f"/api/motions/{motion_id}").status_code == 200
    assert client.get("/api/motions").json()["count"] == 0
    assert client.delete(f"/api/motions/{motion_id}").status_code == 404
    assert client.get("/api/motions/jobs/does_not_exist").status_code == 404


def test_static_placeholder_page(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "MujoLab" in res.text


# --------------------------------------------------------------------------
# interactive simulation studio (/api/sim/*, /ws/sim)
# --------------------------------------------------------------------------
def test_sim_state_and_load(client: TestClient) -> None:
    state = client.get("/api/sim/state")
    assert state.status_code == 200
    body = state.json()
    assert body["model_id"] == "robotera_l7"
    assert body["control_mode"] == "standing_hold"
    assert body["control_mode_label"] == "站立保持"
    assert body["robot_type"] == "humanoid"
    assert set(body["params"]) == {"gravity_preset", "gravity_z", "speed", "kp", "kd"}
    assert len(body["presets"]) == 7
    assert {p["id"] for p in body["presets"]} >= {"stand", "wave", "hands_up", "march", "squat", "twist", "reset"}
    assert body["joint_groups"], "必须返回中文分组关节"
    assert all(g["label"] for g in body["joint_groups"])
    assert body["camera"]["distance_scale"] > 0
    assert "motions" in body and isinstance(body["motions"], list)

    loaded = client.post("/api/sim/load", json={"model_id": "unitree_g1"})
    assert loaded.status_code == 200
    assert loaded.json()["model_id"] == "unitree_g1"
    assert loaded.json()["control_mode"] == "standing_hold"
    # loading always starts in standing hold, even if pd_servo was requested before
    assert client.post("/api/sim/load", json={"model_id": "unitree_g1",
                                              "control_mode": "pd_servo"}).json()["control_mode"] == "pd_servo"
    assert client.post("/api/sim/load", json={"model_id": "not_a_model"}).status_code == 404
    assert client.post("/api/sim/load", json={"model_id": "unitree_g1",
                                              "control_mode": "warp"}).status_code == 400


def test_sim_params_mode_action_joints_camera(client: TestClient) -> None:
    assert client.post("/api/sim/load", json={"model_id": "robotera_l7"}).status_code == 200
    params = client.post("/api/sim/params", json={"gravity_preset": "moon", "speed": 0.5,
                                                  "kp": 200, "kd": 15})
    assert params.status_code == 200
    assert params.json()["params"]["gravity_z"] == pytest.approx(-1.62)
    assert params.json()["params"]["speed"] == pytest.approx(0.5)
    assert client.post("/api/sim/params", json={}).status_code == 400
    assert client.post("/api/sim/params", json={"gravity_preset": "jupiter"}).status_code == 400

    mode = client.post("/api/sim/mode", json={"control_mode": "paused"})
    assert mode.status_code == 200
    assert mode.json()["control_mode"] == "paused"
    assert client.post("/api/sim/mode", json={"control_mode": "nope"}).status_code == 400

    action = client.post("/api/sim/action", json={"action_id": "wave"})
    assert action.status_code == 200
    assert action.json()["active_action"]["action_id"] == "wave"
    assert client.post("/api/sim/action", json={"action_id": "teleport"}).status_code == 400
    assert client.post("/api/sim/action", json={}).status_code == 400
    assert client.post("/api/sim/action", json={"motion_id": "missing_motion"}).status_code == 404

    # absolute joint write is clipped to jnt_range, group nudge works too
    joint = next(j for g in client.get("/api/sim/state").json()["joint_groups"]
                 for j in g["joints"] if j["name"] == "left_knee_joint")
    clipped = client.post("/api/sim/joints", json={"joints": {"left_knee_joint": 99.0}})
    assert clipped.status_code == 200
    assert clipped.json()["applied"]["left_knee_joint"] == pytest.approx(joint["max"], abs=1e-4)
    nudged = client.post("/api/sim/joints", json={"group": "left_arm", "delta": 0.05})
    assert nudged.status_code == 200
    assert nudged.json()["applied"]
    assert client.post("/api/sim/joints", json={}).status_code == 400

    before = client.get("/api/sim/state").json()["camera"]
    moved = client.post("/api/sim/camera", json={"delta_azimuth": 25.0, "delta_zoom": 1.2})
    assert moved.status_code == 200
    assert moved.json()["camera"]["azimuth"] != before["azimuth"]
    reset = client.post("/api/sim/camera", json={"reset": True})
    assert reset.json()["camera"] == before


def test_sim_launch_3d(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    state = client.app.state.robotera
    captured: list[list[str]] = []
    monkeypatch.setattr(state, "launch_child",
                        lambda argv, cwd=None, log_name="viewer":
                        (captured.append(argv) or {"pid": 7, "argv": argv}))
    res = client.post("/api/sim/launch_3d", json={})
    assert res.status_code == 200
    assert res.json()["pid"] == 7
    assert captured[0][:2] == ["run_sim.py", "--model"]
    assert client.post("/api/sim/launch_3d", json={"model_id": "nope"}).status_code == 404


def test_sim_websocket_stream(client: TestClient) -> None:
    with client.websocket_connect("/ws/sim") as ws:
        message = ws.receive_json()
        assert message["type"] == "sim_frame"
        assert message["frame_jpeg"], "必须推送实时 3D 帧"
        assert message["model_id"] == "robotera_l7"
        assert message["robot_type"] == "humanoid"
        assert message["control_mode"] == "standing_hold"
        assert set(message["params"]) == {"gravity_preset", "gravity_z", "speed", "kp", "kd"}
        assert isinstance(message["joint_values"], dict) and message["joint_values"]
        assert message["finite"] is True
        assert message["fell"] is False
        assert message["base_z"] > 0.7
        assert "camera" in message
        # an uplink camera command must take effect on a later frame
        ws.send_text(json.dumps({"type": "camera", "delta_azimuth": 30.0}))
        start = message["camera"]["azimuth"]
        for _ in range(4):
            message = ws.receive_json()
            if message["camera"]["azimuth"] != start:
                break
        assert message["camera"]["azimuth"] != start


# --------------------------------------------------------------------------
# camera devices / privacy / browser push fallback
# --------------------------------------------------------------------------
def test_hand_cameras_endpoint(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from studio.teleop import hand_tracker as ht

    fake = [
        ht.CameraDevice(0, "MacBook Pro相机", "MacBook Pro相机", "uid-mac", ht.BUILTIN_WIDE_TYPE, "builtin"),
        ht.CameraDevice(1, "Demo iPhone 相机", "iPhone-Continuity", "uid-phone", ht.EXTERNAL_TYPE, "continuity"),
    ]
    monkeypatch.setattr(ht, "list_cameras", lambda include_continuity=True: list(fake))
    body = client.get("/api/hand/cameras").json()
    assert body["ok"] is True
    assert [c["index"] for c in body["cameras"]] == [0, 1]
    assert body["cameras"][0]["is_builtin"] is True
    assert body["cameras"][1]["is_continuity"] is True
    assert body["auto_candidates"] == [0], "连续互通相机不能被自动选中"
    assert "auth" in body and "status" in body
    assert "Privacy" in body["privacy_url"]


def test_open_camera_privacy(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from studio.teleop import hand_tracker as ht

    calls: list[list[str]] = []
    monkeypatch.setattr(ht.subprocess, "run",
                        lambda argv, **kwargs: calls.append(list(argv)))
    res = client.post("/api/system/open_camera_privacy")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert "Privacy_Camera" in body["url"]
    assert calls and "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera" in calls[0]


def test_hand_push_frame_fallback(client: TestClient) -> None:
    import base64

    import cv2
    import numpy as np

    frame = np.full((120, 160, 3), 90, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    res = client.post("/api/hand/push_frame", json={"image": f"data:image/jpeg;base64,{encoded}"})
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["source"] == "browser"
    assert client.post("/api/hand/push_frame", json={"image": "not-an-image"}).status_code == 400


# --------------------------------------------------------------------------
# natural language endpoints
# --------------------------------------------------------------------------
def test_nl_config_and_command(client: TestClient, tmp_path: Path,
                               monkeypatch: pytest.MonkeyPatch) -> None:
    from studio.nl import controller as nl_controller

    monkeypatch.setattr(nl_controller, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(nl_controller, "CONFIG_FILE", tmp_path / "cfg" / "llm_config.json")

    config = client.get("/api/nl/config").json()
    assert config["configured"] is False
    assert "api_key" not in config
    assert config["providers"]

    saved = client.post("/api/nl/config", json={"provider": "deepseek",
                                                "api_key": FAKE_KEY,
                                                "use_llm": True})
    assert saved.status_code == 200
    assert saved.json()["configured"] is True
    assert FAKE_KEY not in json.dumps(saved.json())
    assert saved.json()["masked_key"].endswith("key")

    command = client.post("/api/nl/command", json={"text": "切换到月球重力并做深蹲",
                                                   "use_llm": False})
    assert command.status_code == 200
    body = command.json()
    assert body["mode"] == "local"
    assert body["params_changed"]["gravity_preset"] == "moon"
    assert any(a["type"] == "params" for a in body["actions"])
    assert any(a.get("action_id") == "squat" for a in body["actions"])
    assert body["reply"]

    switch = client.post("/api/nl/command", json={"text": "切到宇树 G1 并踏步", "use_llm": False}).json()
    assert switch["model_id"] == "unitree_g1"
    assert client.post("/api/nl/command", json={"text": ""}).status_code == 400

    suggestions = client.get("/api/nl/suggestions").json()
    assert suggestions["ok"] is True
    assert suggestions["suggestions"]


# --------------------------------------------------------------------------
# frontend freshness: no-store headers + per-start asset version
# --------------------------------------------------------------------------
def test_frontend_responses_are_never_cached(client: TestClient) -> None:
    """A rebuilt .app must not be shadowed by WKWebView's cached document."""
    for path in ("/", "/static/styles.css", "/static/app.js"):
        res = client.get(path)
        assert res.status_code == 200, path
        cache_control = res.headers.get("cache-control", "")
        assert "no-store" in cache_control, (path, cache_control)
        assert "no-cache" in cache_control, (path, cache_control)
        assert res.headers.get("pragma") == "no-cache", path
        assert res.headers.get("expires") == "0", path


def test_index_serves_versioned_assets_and_new_studio(client: TestClient) -> None:
    html = client.get("/").text
    assert re.search(r"/static/styles\.css\?v=[0-9][\w.\-]*", html)
    assert re.search(r"/static/app\.js\?v=[0-9][\w.\-]*", html)
    # the UI the owner actually needs to see after a rebuild
    assert 'id="view-studio"' in html
    assert 'id="hand-camera-select"' in html
    assert "互动仿真台" in html
    assert "摄像头设备" in html


def test_asset_version_differs_between_starts(tmp_motions: Path,
                                              project_root: Path) -> None:
    versions: list[str] = []
    for _ in range(2):
        app = create_app(AppState(), motions_dir=tmp_motions,
                         examples_dir=project_root / "examples")
        with TestClient(app) as c:
            match = re.search(r"/static/app\.js\?v=([\w.\-]+)", c.get("/").text)
            assert match is not None
            versions.append(match.group(1))
    assert versions[0] != versions[1], versions


def test_versioned_assets_replaces_existing_query() -> None:
    """Rewriting must not stack "?v=" tails (unit tests pass ?v= already)."""
    html = ('<link href="/static/styles.css?v=1" />'
            '<script src="/static/app.js"></script>')
    out = versioned_assets(html, "42")
    assert out.count("?v=") == 2
    assert "/static/styles.css?v=42" in out
    assert "/static/app.js?v=42" in out
    assert "?v=1" not in out


def test_concurrent_ensure_studio_and_nl_singleton(tmp_motions: Path, project_root: Path) -> None:
    """8 threads racing ensure_studio() + ensure_nl() must share one SimStudio."""
    from concurrent.futures import ThreadPoolExecutor

    state = AppState(motions_dir=tmp_motions)
    try:
        def grab(_i: int):
            s = state.ensure_studio()
            n = state.ensure_nl()
            return id(s), id(n), id(n.studio)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(grab, range(8)))
        assert len({r[0] for r in results}) == 1
        assert len({r[1] for r in results}) == 1
        assert len({r[2] for r in results}) == 1
        assert state.nl is not None and state.nl.studio is state.studio
    finally:
        state.close()


def test_nl_preempts_sidestep_motion_and_moves_arm_pixels(project_root: Path) -> None:
    """Scene 1: NL wave must cancel sidestep motion, move arm >= 0.8 rad & change pixels."""
    import base64

    import cv2

    motions_dir = project_root / "motions"
    if not (motions_dir / "闪身步演示_robotera_l7" / "trajectory.npz").exists():
        pytest.skip("缺少 闪身步演示_robotera_l7")

    state = AppState(motions_dir=motions_dir)
    app = create_app(state, motions_dir=motions_dir, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as c:
            stand_b64 = state.render_sim_jpeg()
            assert stand_b64

            play = c.post("/api/sim/action", json={"motion_id": "闪身步演示_robotera_l7"})
            assert play.status_code == 200
            assert play.json()["active_action"]["kind"] == "motion"
            assert state.studio.motion is not None

            nl = c.post("/api/nl/command", json={"text": "让 L7 站稳向我挥右手", "use_llm": False})
            assert nl.status_code == 200
            st = c.get("/api/sim/state").json()
            aa = st["active_action"]
            assert aa["kind"] == "preset"
            assert aa["action_id"] == "wave"
            assert state.studio.motion is None

            with state.studio.lock:
                for _ in range(4):
                    state.studio.advance(0.15)
            wave_b64 = state.render_sim_jpeg()
            joints = state.studio.joint_values()
            assert abs(joints["right_shoulder_roll_joint"]) >= 0.8
            assert abs(joints["right_elbow_pitch_joint"]) >= 0.8

            def decode_rgb(b64: str) -> np.ndarray:
                raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
                return cv2.imdecode(raw, cv2.IMREAD_COLOR)

            img_stand = decode_rgb(stand_b64)
            img_wave = decode_rgb(wave_b64)
            assert img_stand is not None and img_wave is not None
            diff = np.abs(img_wave.astype(float) - img_stand.astype(float))
            assert float(diff.mean()) > 1.0
            assert float((diff.max(axis=2) > 15).mean()) > 0.01
    finally:
        state.close()


def test_hand_mirror_and_filter_preset_api(client: TestClient) -> None:
    status = client.get("/api/hand/status").json()
    assert status["config"]["mirror"] is True
    assert status["config"]["filter_preset"] == "balanced"

    start = client.post("/api/hand/start", json={
        "mode": "simulated",
        "model_id": "robotera_xhand_right",
        "mirror": False,
        "filter_preset": "fast",
    })
    assert start.status_code == 200
    assert start.json()["config"]["mirror"] is False
    assert start.json()["config"]["filter_preset"] == "fast"
    assert start.json()["status"]["mirror"] is False

    bad = client.post("/api/hand/config", json={"filter_preset": "turbo"})
    assert bad.status_code == 400

    cfg = client.post("/api/hand/config", json={"mirror": True, "filter_preset": "smooth"})
    assert cfg.status_code == 200
    assert cfg.json()["changed"]["mirror"] is True
    assert cfg.json()["changed"]["filter_preset"] == "smooth"
    live = client.get("/api/hand/status").json()
    assert live["config"]["mirror"] is True
    assert live["config"]["filter_preset"] == "smooth"
    assert live["mirror"] is True
    client.post("/api/hand/stop")
