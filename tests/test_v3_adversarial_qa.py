"""Adversarial QA regression suite for MujoLab V3.

Covers security (DeepSeek key redaction, 0600 file perms, SSRF protection,
path traversal / NUL / shell-metacharacter rejection), physics extreme bounds
and NaN/Inf auto-recovery, strict JSON compliance, WebSocket concurrency &
abrupt disconnect hygiene, and Daylight Pro Studio light-theme invariants.
"""

from __future__ import annotations

import io
import json
import math
import socket
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.config import clamp, finite_float, safe_float
from studio.core.registry import MODEL_BY_ID
from studio.core.scene_export import export_scene_manifest, extract_3d_frame
from studio.core.video_export import resolve_export_path
from studio.nl import controller as nl_controller
from studio.nl.controller import redact_secrets, validate_llm_base_url
from studio.nl.tools import SimToolExecutor
from studio.sim.engine import SimStudio
from studio.sim.motion_library import motion_dir, validate_motion_id
from studio.sim.motion_player import MotionReplayer, ReplayConfig


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, AppState, Path]:
    cfg_dir = tmp_path / "cfg"
    cfg_file = cfg_dir / "llm_config.json"
    monkeypatch.setenv("ROBOTERA_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setattr(nl_controller, "CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(nl_controller, "CONFIG_FILE", cfg_file)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    motions_dir = tmp_path / "motions"
    exports_dir = tmp_path / "exports"
    motions_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)
    st = AppState()
    st.motions_dir = motions_dir
    st.exports_dir = exports_dir
    app = create_app(state=st, motions_dir=motions_dir)
    return app, st, cfg_file


def _seed_motion(motions_dir: Path, model_id: str = "robotera_l7", name: str = "qa_demo") -> str:
    studio = SimStudio(model_id=model_id, motions_dir=motions_dir)
    try:
        mid = f"{name}_{model_id}"
        target = motions_dir / mid
        target.mkdir(parents=True, exist_ok=True)
        nv = int(studio.model.nv)
        nu = int(studio.model.nu)
        n = 12
        qpos = np.tile(studio.data.qpos.copy(), (n, 1))
        qvel = np.zeros((n, nv), dtype=float)
        ctrl = np.zeros((n, nu), dtype=float)
        timestamps = np.linspace(0.0, 0.4, n)
        np.savez_compressed(
            target / "trajectory.npz",
            qpos=qpos,
            qvel=qvel,
            ctrl=ctrl,
            timestamps=timestamps,
            fps=np.array([30.0], dtype=float),
        )
        meta = {
            "motion_id": mid,
            "name": name,
            "model_id": model_id,
            "model_path": MODEL_BY_ID[model_id].rel_path,
            "fps": 30.0,
            "frame_count": n,
            "duration": 0.4,
            "nq": int(studio.model.nq),
            "nv": nv,
            "nu": nu,
            "playback_mode": "kinematic",
        }
        (target / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return mid
    finally:
        studio.close()


# ---------------------------------------------------------------------------
# 1. Security: DeepSeek Key Sanitization, 0600 Perms & SSRF Protection
# ---------------------------------------------------------------------------
def test_deepseek_key_0600_and_zero_plaintext_leakage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _st, cfg_file = _make_app(tmp_path, monkeypatch)
    monkeypatch.setattr(
        nl_controller.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443))],
    )
    secret = "sk-adversarial-99887766554433221100aabbcc"

    with TestClient(app) as client:
        r = client.post(
            "/api/nl/config",
            json={
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-chat",
                "api_key": secret,
                "use_llm": True,
            },
        )
        assert r.status_code == 200, r.text
        assert secret not in r.text
        assert cfg_file.exists()
        assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600

        # GET config and health must never expose plaintext secret
        cfg_resp = client.get("/api/nl/config")
        assert cfg_resp.status_code == 200
        assert secret not in cfg_resp.text
        assert cfg_resp.json()["configured"] is True
        assert cfg_resp.json()["masked_key"] != secret

        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        assert secret not in health_resp.text

        # Simulate upstream error containing secret; redact_secrets & /api/nl/test must scrub it
        leaked = f"Authorization: Bearer {secret} failed with api_key={secret}"
        redacted = redact_secrets(leaked, secret)
        assert secret not in redacted
        assert "sk-adversarial" not in redacted

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(f"upstream failed with Bearer {secret}")

        monkeypatch.setattr("studio.nl.controller._safe_urlopen", _boom)
        test_resp = client.post("/api/nl/test")
        assert test_resp.status_code == 200
        assert test_resp.json()["ok"] is False
        assert secret not in test_resp.text

        # NL handle fallback must also never echo the secret in warnings
        cmd_resp = client.post("/api/nl/command", json={"text": "挥手", "use_llm": True})
        assert cmd_resp.status_code == 200
        assert secret not in cmd_resp.text


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://api.deepseek.com/v1",
        "http://api.deepseek.com/v1",
        "http://169.254.169.254/latest/meta-data",
        "http://127.0.0.1:8765/v1",
        "http://localhost:8765/v1",
        "http://127.0.0.1/v1",
        "https://127.0.0.1/v1",
        "https://127.0.0.1:3425/v1",
        "http://10.0.0.1/v1",
        "https://192.168.1.10/v1",
        "https://[::1]/v1",
        "http://user:pass@127.0.0.1:3425/v1",
        "https://0x7f000001/v1",
        "https://2130706433/v1",
        "https://internal-host/v1",
        "https://api.deepseek.com/v1?key=123",
    ],
)
def test_ssrf_base_url_blocked(bad_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        validate_llm_base_url(bad_url)

    app, _st, _cfg = _make_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/api/nl/config", json={"base_url": bad_url})
        assert r.status_code == 400, f"Expected 400 for SSRF URL {bad_url}, got {r.status_code}: {r.text}"


@pytest.mark.parametrize(
    "good_url",
    [
        "https://api.deepseek.com/v1",
        "https://api.openai.com/v1",
        "http://127.0.0.1:3425/v1",
        "http://localhost:3425/v1",
    ],
)
def test_allowed_llm_base_urls_accepted(good_url: str) -> None:
    cleaned = validate_llm_base_url(good_url)
    assert cleaned == good_url.rstrip("/")


# ---------------------------------------------------------------------------
# 2. Path Traversal, NUL Byte & Filename Injection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        ".",
        "..",
        "../etc",
        "..\\windows",
        "a/b",
        "a\\b",
        ".hidden",
        "bad\x00id",
        "/etc/passwd",
        "foo;rm -rf /",
        "foo$(id)",
        "foo`id`",
    ],
)
def test_motion_id_and_export_path_reject_traversal(bad_id: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_motion_id(bad_id)
    with pytest.raises(ValueError):
        motion_dir(bad_id, tmp_path / "motions")
    with pytest.raises(ValueError):
        resolve_export_path(bad_id, tmp_path / "exports")


def test_http_routes_reject_path_traversal_and_nul(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, st, _cfg = _make_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        for url in [
            "/api/motions/..%2F..%2Fetc%2Fpasswd",
            "/api/motions/bad;id/pose_track",
            "/api/motions/bad%00id/video",
            "/api/examples/..%2Fpyproject.toml",
            "/api/examples/bad%00.mp4",
            "/api/exports/..%2Fpyproject.toml",
            "/api/exports/bad%00.mp4",
        ]:
            r = client.get(url)
            assert r.status_code in (400, 404), f"Unexpected {r.status_code} on GET {url}: {r.text}"

        r_del = client.delete("/api/motions/..%2Foutside")
        assert r_del.status_code in (400, 404)

        r_seek = client.post("/api/motions/bad;cmd/seek", json={"t": 0.1})
        assert r_seek.status_code == 400

        r_recal = client.post("/api/motions/bad;cmd/recalibrate", json={"reset": True})
        assert r_recal.status_code == 400

        # Upload with malicious filename must return 400 (never 500 or escape motions/)
        r_ext = client.post(
            "/api/motions/extract",
            files={"file": ("../../etc/passwd\x00.mp4", io.BytesIO(b"not-a-video"), "video/mp4")},
            data={"model_id": "robotera_l7", "name": "evil\x00name"},
        )
        assert r_ext.status_code == 400

        r_npz = client.post(
            "/api/motions/import_npz",
            files={"file": ("../../evil\x00.npz", io.BytesIO(b"bad"), "application/octet-stream")},
            data={"model_id": "robotera_l7", "name": "../../escape"},
        )
        assert r_npz.status_code == 400

        # launch_child log_name traversal must never escape log_dir
        st.log_dir = tmp_path / "logs"
        st.log_dir.mkdir(parents=True, exist_ok=True)
        # Validate sanitization logic without spawning external viewer
        safe_log = st._safe_log_name("../../outside\x00;rm") if hasattr(st, "_safe_log_name") else None
        assert safe_log is None or (".." not in safe_log and "/" not in safe_log)


# ---------------------------------------------------------------------------
# 3. Physics Extreme Bounds, NaN/Inf Rejection & Auto-Recovery
# ---------------------------------------------------------------------------
def test_numeric_helpers_handle_nan_and_inf() -> None:
    assert clamp(float("nan"), 0.0, 10.0) == 0.0
    assert clamp(float("inf"), 0.0, 10.0) == 10.0
    assert clamp(float("-inf"), 0.0, 10.0) == 0.0
    assert safe_float(float("nan"), 1.25, 2) == 1.25
    assert safe_float(float("inf"), 0.0) == 0.0
    for bad in (float("nan"), float("inf"), float("-inf"), True, False, None, "nan", "inf"):
        with pytest.raises(ValueError):
            finite_float(bad, "x", lo=0.0, hi=10.0)


def test_api_extreme_and_nan_inputs_rejected_or_clamped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _st, _cfg = _make_app(tmp_path, monkeypatch)
    mid = _seed_motion(tmp_path / "motions")

    with TestClient(app) as client:
        # 1. NaN / Inf / non-numeric string inputs must cleanly return HTTP 400
        bad_requests = [
            ("/api/sim/params", {"kp": "NaN"}),
            ("/api/sim/params", {"kd": "Infinity"}),
            ("/api/sim/params", {"kp_scale": "-Infinity"}),
            ("/api/sim/params", {"kd_scale": True}),
            ("/api/sim/params", {"gravity_z": "nan"}),
            ("/api/sim/environment", {"friction_mu": "nan"}),
            ("/api/sim/environment", {"slope_deg": "inf"}),
            ("/api/sim/environment", {"wind_n": "-inf"}),
            ("/api/sim/push", {"force_n": "nan", "direction_deg": 0}),
            ("/api/sim/push", {"force_n": 100, "duration_s": "inf"}),
            ("/api/sim/throw_ball", {"mass_kg": "nan"}),
            ("/api/sim/perturb", {"dx": "nan", "dy": 0.1}),
            ("/api/sim/ik_drag", {"dx": "inf"}),
            ("/api/sim/ik_drag", {"target_pos": [0.0, "nan", 1.0]}),
            ("/api/sim/joints", {"joints": {"waist_yaw_joint": "nan"}}),
            ("/api/sim/camera", {"azimuth": "inf"}),
            ("/api/sim/step", {"steps": True}),
            ("/api/sim/step", {"steps": 999}),
            ("/api/sim/showdown/run", {"motion_id": "preset:squat", "kp": "nan"}),
            (f"/api/motions/{mid}/seek", {"t": "nan"}),
            (f"/api/motions/{mid}/recalibrate", {"height_offset_m": "inf"}),
        ]
        for path, body in bad_requests:
            resp = client.post(path, json=body)
            assert resp.status_code == 400, f"Expected 400 for {path} {body}, got {resp.status_code}: {resp.text}"

        # 2. Extreme finite numbers must be safely clamped and JSON-compliant
        r_params = client.post(
            "/api/sim/params",
            json={"kp": 1e9, "kd": -500, "speed": 999, "gravity_z": -9999},
        )
        assert r_params.status_code == 200
        p = r_params.json()["params"]
        assert 5.0 <= p["kp"] <= 800.0
        assert 0.1 <= p["kd"] <= 80.0
        assert 0.25 <= p["speed"] <= 2.0
        assert -30.0 <= p["gravity_z"] <= 0.0

        r_scale = client.post("/api/sim/params", json={"kp_scale": 100.0, "kd_scale": -5.0})
        assert r_scale.status_code == 200
        ps = r_scale.json()["params"]
        assert 5.0 <= ps["kp"] <= 800.0
        assert 0.1 <= ps["kd"] <= 80.0

        r_env = client.post(
            "/api/sim/environment",
            json={"friction_mu": -100.0, "slope_deg": 900.0, "wind_n": 1e6},
        )
        assert r_env.status_code == 200
        env = r_env.json()["environment"]
        assert 0.01 <= env["friction_mu"] <= 2.5
        assert -30.0 <= env["slope_deg"] <= 30.0
        assert -150.0 <= env["wind_n"] <= 150.0

        r_push = client.post("/api/sim/push", json={"force_n": 1e9, "direction_deg": 720, "duration_s": 999})
        assert r_push.status_code == 200
        assert abs(r_push.json()["force_n"]) <= 400.0
        assert r_push.json()["duration_s"] <= 2.0

        # Frame index / timestamp out-of-bounds must clamp cleanly
        r_seek_lo = client.post(f"/api/motions/{mid}/seek", json={"t": -999.0, "apply": True})
        assert r_seek_lo.status_code == 200
        assert r_seek_lo.json()["frame_idx"] == 0

        r_seek_hi = client.post(f"/api/motions/{mid}/seek", json={"t": 999999.0, "apply": True})
        assert r_seek_hi.status_code == 200
        assert r_seek_hi.json()["frame_idx"] == 11


def test_physics_nan_recovery_and_strict_json_serialization(tmp_path: Path) -> None:
    mid = _seed_motion(tmp_path / "motions")
    studio = SimStudio(model_id="robotera_l7", control_mode="pd_servo", motions_dir=tmp_path / "motions")
    try:
        # Advance cleanly once to populate _last_safe_qpos
        studio.advance(0.02)
        assert np.all(np.isfinite(studio.data.qpos))

        # Inject NaN into qpos and trigger _track_metrics() auto-recovery
        studio.data.qpos[2] = float("nan")
        studio.data.qvel[:] = float("inf")
        studio._track_metrics()
        assert studio.fell is True
        assert np.all(np.isfinite(studio.data.qpos))
        assert np.all(np.isfinite(studio.data.qvel))

        # Strict JSON (allow_nan=False) must succeed on state, manifest, and 3D frame
        json.dumps(studio.state(), allow_nan=False)
        json.dumps(studio.telemetry(), allow_nan=False)
        json.dumps(export_scene_manifest(studio.model, studio.model_id, studio.look, studio.data), allow_nan=False)
        json.dumps(extract_3d_frame(studio), allow_nan=False)

        # Tool executor must reject NaN arguments safely without crashing or poisoning sim
        execu = SimToolExecutor(studio)
        res_bad = execu.execute("set_pd_gains", {"kp": float("nan")})
        assert res_bad["ok"] is False
        res_push_bad = execu.execute("apply_push_perturbation", {"force_n": float("inf"), "direction_deg": 0.0})
        assert res_push_bad["ok"] is False

        # MotionReplayer extreme frame index & kp_scale/kd_scale
        replayer = MotionReplayer(
            tmp_path / "motions" / mid,
            ReplayConfig(mode="pd_control", kp_scale=9999.0, kd_scale=-100.0),
        )
        replayer.apply_kinematic(-100)
        replayer.apply_kinematic(999999)
        replayer.step_pd(999999)
        replayer.config.kp_scale = float("nan")
        replayer.config.kd_scale = float("inf")
        replayer.step_pd(-5)
        assert np.all(np.isfinite(replayer.data.qpos))
        assert replayer.frame_at_time(float("nan")) == 0
        assert replayer.frame_at_time(float("inf")) == replayer.qpos.shape[0] - 1
    finally:
        studio.close()


# ---------------------------------------------------------------------------
# 4. WebSocket Concurrency, Rapid Switching & Clean Teardown
# ---------------------------------------------------------------------------
def test_ws_sim_rapid_commands_and_abrupt_disconnect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _st, _cfg = _make_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            ws.send_text(json.dumps({"kind": "render_mode", "render_mode": "webgl"}))
            # Flood valid + invalid commands rapidly
            for cmd in [
                {"kind": "action", "action_id": "wave"},
                {"kind": "params", "kp": "NaN"},
                {"kind": "params", "kp_scale": 1.2, "kd_scale": 1.1},
                {"kind": "environment", "gravity_preset": "moon", "surface_preset": "ice"},
                {"kind": "push", "force_n": 60, "direction_deg": 90, "duration_s": 0.15},
                {"kind": "throw_ball", "mass_kg": 2.5, "speed_mps": 8.0},
                {"kind": "load", "model_id": "unitree_g1"},
                {"kind": "load", "model_id": "robotera_l7"},
                {"kind": "nl", "text": "挥手"},
                {"kind": "unknown_cmd_xyz"},
            ]:
                ws.send_text(json.dumps(cmd))
            ws.send_text("not-even-json{{{")

            got_webgl = False
            for _ in range(8):
                raw = ws.receive_text()
                msg = json.loads(raw)
                # Ensure strict JSON round-trip with allow_nan=False
                json.dumps(msg, allow_nan=False)
                if msg.get("geom_xpos_b64"):
                    got_webgl = True
                    break
            assert got_webgl is True
            # Abruptly close socket mid-stream

        # Verify simulator remains healthy and a second WS client connects cleanly
        st_resp = client.get("/api/sim/state")
        assert st_resp.status_code == 200
        assert st_resp.json()["metrics"]["finite"] is True

        with client.websocket_connect("/ws/sim") as ws2:
            ws2.send_text(json.dumps({"kind": "render_mode", "render_mode": "webgl"}))
            frame = json.loads(ws2.receive_text())
            json.dumps(frame, allow_nan=False)
            assert frame.get("model_id") in ("robotera_l7", "unitree_g1")


# ---------------------------------------------------------------------------
# 5. Daylight Light Theme & Desktop Entry Hygiene
# ---------------------------------------------------------------------------
def test_daylight_light_theme_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import desktop_app

    assert desktop_app.WINDOW_BACKGROUND == "#F6F8FB"
    studio = SimStudio(model_id="robotera_l7", motions_dir=tmp_path / "motions")
    try:
        assert studio.visual_dict()["visual_preset"] == "gallery_light"
    finally:
        studio.close()

    app, _st, _cfg = _make_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        html = client.get("/").text
        assert 'data-theme="light"' in html
        assert "#F6F8FB" in html
