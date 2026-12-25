"""Simulation studio + natural language console tests.

These are the acceptance tests for stage 1: standing hold must never fall over,
every robot family must load and animate, the physics parameters must clamp, and
the Chinese command engine must drive the studio end to end without any API key.
"""

from __future__ import annotations

import math
import socket
import time
from pathlib import Path

import numpy as np
import pytest

from studio.nl import controller as nl_controller
from studio.nl.controller import NLController
from studio.sim.engine import (
    CONTROL_MODES,
    GRAVITY_PRESETS,
    MOTIONS_DIR,
    SimStudio,
    robot_type_of,
)

#: assembled at runtime so it can never be mistaken for a real credential
FAKE_KEY = "unit" + "-test" + "-key"

FOUR_TYPES = ("robotera_l7", "robotera_xhand_right", "unitree_go2", "franka_panda")


@pytest.fixture()
def studio() -> SimStudio:
    st = SimStudio("robotera_l7")
    try:
        yield st
    finally:
        st.close()


# --------------------------------------------------------------------------
# 1) standing hold
# --------------------------------------------------------------------------
def test_l7_standing_hold_survives_100_steps() -> None:
    st = SimStudio("robotera_l7")
    try:
        assert st.control_mode == "standing_hold"
        assert st.model_id == "robotera_l7"
        for _ in range(100):
            st.step()
        metrics = st.metrics()
        history = np.asarray(st.base_z_history, dtype=float)
        assert metrics["finite"] is True
        assert metrics["fell"] is False
        assert np.all(np.isfinite(st.data.qpos)) and np.all(np.isfinite(st.data.qvel))
        assert metrics["base_z"] > 0.7, metrics
        assert history.size >= 100
        assert float(history.std()) < 0.01, f"base_z 抖动过大: {history.std()}"
        assert float(history.min()) > 0.7
        # feet stay on the floor (no penetration, no floating)
        assert abs(st._lowest_surface_z()) < 0.01
    finally:
        st.close()


def test_standing_hold_recovers_after_free_physics() -> None:
    st = SimStudio("robotera_l7")
    try:
        st.set_mode("free_physics")
        st.set_params(gravity_preset="earth")
        for _ in range(300):
            st.step()
        assert st.metrics()["finite"] is True
        dropped = st.current_base_z()
        st.set_mode("standing_hold")
        for _ in range(20):
            st.step()
        assert st.current_base_z() > 0.7
        assert abs(st.current_base_z() - st.standing_base_z) < 0.02
        assert dropped <= st.standing_base_z + 1e-6
        assert st.metrics()["fell"] is False
    finally:
        st.close()


# --------------------------------------------------------------------------
# 2) every robot family: load, presets, parameters, joints
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model_id", FOUR_TYPES)
def test_four_robot_types_load_and_animate(model_id: str) -> None:
    st = SimStudio(model_id)
    try:
        state = st.state()
        assert state["model_id"] == model_id
        assert state["robot_type"] == robot_type_of(model_id)
        assert state["control_mode"] == "standing_hold"
        assert state["presets"], "预设动作列表不能为空"
        assert state["joint_groups"], "中文关节分组不能为空"
        for preset in state["presets"]:
            st.play_action(preset["id"], loop=True)
            for _ in range(25):
                st.step()
            assert np.all(np.isfinite(st.data.qpos)), preset
        # physics parameters
        params = st.set_params(gravity_preset="moon", speed=0.5, kp=200.0, kd=15.0)
        assert params["gravity_preset"] == "moon"
        assert params["gravity_z"] == pytest.approx(-1.62)
        assert params["speed"] == pytest.approx(0.5)
        assert params["kp"] == pytest.approx(200.0)
        assert params["kd"] == pytest.approx(15.0)
        assert float(st.model.opt.gravity[2]) == pytest.approx(-1.62)
        # out-of-range values are clamped, not rejected
        clamped = st.set_params(speed=9.0, kp=1.0, kd=999.0)
        assert clamped["speed"] == pytest.approx(2.0)
        assert clamped["kp"] == pytest.approx(10.0)
        assert clamped["kd"] == pytest.approx(40.0)
        # joint slider values are clipped to jnt_range
        joint = state["joints"][0]
        applied = st.set_joints({joint["name"]: joint["max"] + 5.0})
        assert applied["applied"][joint["name"]] == pytest.approx(joint["max"], abs=1e-4)
        low = st.set_joints({joint["name"]: joint["min"] - 5.0})
        assert low["applied"][joint["name"]] == pytest.approx(joint["min"], abs=1e-4)
        assert low["unknown"] == []
        # group nudge
        group = state["joint_groups"][0]["key"]
        nudged = st.nudge_group(group, 0.05)
        assert nudged["applied"]
        for preset in CONTROL_MODES:
            st.set_mode(preset)
            st.step(2)
        assert st.metrics()["finite"] is True
    finally:
        st.close()


def test_joint_groups_are_chinese_and_ordered() -> None:
    st = SimStudio("robotera_l7")
    try:
        groups = st.get_joint_groups()
        keys = [g["key"] for g in groups]
        assert keys == ["left_arm", "right_arm", "waist", "left_leg", "right_leg"]
        total = 0
        for group in groups:
            assert group["label"] in {"左臂", "右臂", "腰部躯干", "左腿", "右腿", "头部", "手指", "其他关节"}
            for joint in group["joints"]:
                assert joint["group"] == group["key"]
                assert any("\u4e00" <= ch <= "\u9fff" for ch in joint["label_zh"]), joint
                assert joint["min"] < joint["max"]
                assert joint["min"] - 1e-6 <= joint["value"] <= joint["max"] + 1e-6
                assert joint["deg"] == pytest.approx(math.degrees(joint["value"]), abs=0.2)
                total += 1
        assert total == int(st.model.njnt) - 1  # 29 hinge joints + 1 freejoint
        hand_groups = SimStudio("robotera_xhand_right").get_joint_groups()
        assert [g["key"] for g in hand_groups] == ["hand"]
        assert hand_groups[0]["count"] == 20
    finally:
        st.close()


def test_gravity_presets_write_model_opt() -> None:
    st = SimStudio("unitree_g1")
    try:
        for preset, value in GRAVITY_PRESETS.items():
            params = st.set_params(gravity_preset=preset)
            assert params["gravity_z"] == pytest.approx(value)
            assert float(st.model.opt.gravity[2]) == pytest.approx(value)
        st.set_params(gravity_z=-5.0)
        assert st.gravity_preset == "custom"
        assert st.params()["gravity_z"] == pytest.approx(-5.0)
        with pytest.raises(ValueError):
            st.set_params(gravity_preset="jupiter")
        with pytest.raises(ValueError):
            st.set_mode("warp_drive")
    finally:
        st.close()


def test_camera_orbit_and_presets_clamping() -> None:
    st = SimStudio("robotera_l7")
    try:
        start = st.camera_dict()
        moved = st.set_camera(delta_azimuth=20.0, delta_elevation=-5.0, delta_zoom=1.2)
        assert moved["azimuth"] != start["azimuth"]
        assert moved["elevation"] < start["elevation"]
        assert moved["distance_scale"] > start["distance_scale"]
        assert st.set_camera(elevation=-120.0)["elevation"] == pytest.approx(-89.0)
        reset = st.set_camera(reset=True)
        assert reset == start
        panned = st.set_camera(pan=[0.1, -0.2])
        assert panned["pan"] == [0.1, -0.2]
    finally:
        st.close()


# --------------------------------------------------------------------------
# 3) recorded motion playback inside the studio
# --------------------------------------------------------------------------
def test_motion_library_playback() -> None:
    motions = [m for m in MOTIONS_DIR.iterdir() if (m / "metadata.json").exists()] \
        if MOTIONS_DIR.exists() else []
    if not motions:
        pytest.skip("motions/ 里没有已烧录动作")
    st = SimStudio("unitree_g1")
    try:
        available = st.available_motions()
        assert available, "互动仿真台应能列出动作库"
        target = next((m for m in available if m["motion_id"] == "闪身步演示_robotera_l7"), None)
        if target is None:
            pytest.skip("缺少 闪身步演示_robotera_l7")
        result = st.play_motion(target["motion_id"], speed=0.5, loop=True)
        assert result["motion"]["frames"] > 100
        assert st.model_id == "robotera_l7"          # auto-loaded the matching model
        for _ in range(40):
            st.step()
        assert np.all(np.isfinite(st.data.qpos))
        assert st.metrics()["finite"] is True
        assert st.action is not None and st.action.kind == "motion"
        with pytest.raises(FileNotFoundError):
            st.play_motion("不存在的动作")
    finally:
        st.close()


# --------------------------------------------------------------------------
# 4) natural language console (local track)
# --------------------------------------------------------------------------
def _nl(studio: SimStudio) -> NLController:
    return NLController(studio)


def test_nl_command_switch_and_wave(studio: SimStudio) -> None:
    result = _nl(studio).handle("让 L7 站稳向我挥右手", use_llm=False)
    assert result["mode"] == "local"
    assert result["model_id"] == "robotera_l7"
    kinds = [a["type"] for a in result["actions"]]
    assert "action" in kinds
    action_ids = [a.get("action_id") for a in result["actions"] if a["type"] == "action"]
    assert "wave" in action_ids
    assert "挥手" in result["reply"]
    assert studio.action is not None and studio.action.action_id in {"wave", "stand"}


def test_nl_gravity_and_squat(studio: SimStudio) -> None:
    result = _nl(studio).handle("切换到月球重力并做深蹲", use_llm=False)
    assert result["params_changed"].get("gravity_preset") == "moon"
    assert studio.gravity_z == pytest.approx(-1.62)
    assert result["params_changed"] or any(a["type"] == "params" for a in result["actions"])
    assert studio.action is not None and studio.action.action_id == "squat"
    assert "月球重力" in result["reply"]


def test_nl_slow_motion_playback(studio: SimStudio) -> None:
    result = _nl(studio).handle("放慢到 0.5 倍速播放闪身步", use_llm=False)
    assert result["params_changed"].get("speed") == pytest.approx(0.5)
    assert studio.speed == pytest.approx(0.5)
    assert studio.action is not None and studio.action.kind == "motion"
    assert "闪身步" in result["reply"]
    assert any(a["type"] == "motion" for a in result["actions"])


def test_nl_hand_open_then_fist(studio: SimStudio) -> None:
    result = _nl(studio).handle("把右手张开再慢慢握拳", use_llm=False)
    assert studio.model_id == "robotera_xhand_right"
    action_ids = [a.get("action_id") for a in result["actions"] if a["type"] == "action"]
    assert action_ids[:2] == ["open_hand", "fist"]
    assert robot_type_of(studio.model_id) == "hand"
    assert studio.action is not None and studio.action.action_id == "fist"


def test_nl_switch_g1_and_march(studio: SimStudio) -> None:
    result = _nl(studio).handle("切到宇树 G1 并踏步", use_llm=False)
    assert result["model_id"] == "unitree_g1"
    assert studio.model_id == "unitree_g1"
    assert studio.action is not None and studio.action.action_id == "march"
    assert "G1" in result["reply"]


def test_nl_reset(studio: SimStudio) -> None:
    studio.play_action("wave")
    result = _nl(studio).handle("恢复默认站立", use_llm=False)
    assert studio.action is not None and studio.action.action_id == "reset"
    assert "恢复" in result["reply"]
    assert [a["type"] for a in result["actions"]].count("action") == 1


def test_nl_multi_step_order(studio: SimStudio) -> None:
    result = _nl(studio).handle("先挥手再深蹲", use_llm=False)
    action_ids = [a.get("action_id") for a in result["actions"] if a["type"] == "action"]
    assert action_ids == ["wave", "squat"]
    assert studio.action is not None and studio.action.action_id == "squat"


def test_nl_local_joint_nudge(studio: SimStudio) -> None:
    before = studio.joint_values()["left_shoulder_roll_joint"]
    result = _nl(studio).handle("左手抬高一点", use_llm=False)
    after = studio.joint_values()["left_shoulder_roll_joint"]
    assert after > before
    assert any(a["type"] == "joints" for a in result["actions"])
    assert "微调" in result["reply"]


def test_nl_params_and_modes(studio: SimStudio) -> None:
    nl = _nl(studio)
    assert nl.handle("刚度设为200", use_llm=False)["params_changed"]["kp"] == pytest.approx(200.0)
    assert nl.handle("阻尼设为15", use_llm=False)["params_changed"]["kd"] == pytest.approx(15.0)
    assert nl.handle("失重", use_llm=False)["params_changed"]["gravity_preset"] == "zero_g"
    nl.handle("切换到 PD 伺服", use_llm=False)
    assert studio.control_mode == "pd_servo"
    nl.handle("自由重力", use_llm=False)
    assert studio.control_mode == "free_physics"
    nl.handle("站立保持", use_llm=False)
    assert studio.control_mode == "standing_hold"
    nl.handle("暂停", use_llm=False)
    assert studio.control_mode == "paused"
    nl.handle("继续", use_llm=False)
    assert studio.control_mode == "standing_hold"
    nl.handle("2倍速", use_llm=False)
    assert studio.speed == pytest.approx(2.0)


def test_nl_unknown_command_is_honest(studio: SimStudio) -> None:
    result = _nl(studio).handle("帮我订一杯咖啡", use_llm=False)
    assert result["understood"] is False
    assert result["actions"] == []
    assert "没听懂" in result["reply"]


def test_nl_suggestions_and_config(studio: SimStudio, tmp_path: Path,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nl_controller, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(nl_controller, "CONFIG_FILE", tmp_path / "cfg" / "llm_config.json")
    nl = _nl(studio)
    config = nl.public_config()
    assert config["configured"] is False
    assert "api_key" not in config
    suggestions = nl.suggestions(6)
    assert 1 <= len(suggestions) <= 6
    assert all(isinstance(s, str) and s for s in suggestions)

    fake_key = FAKE_KEY
    saved = nl.save_config({"provider": "deepseek", "api_key": fake_key,
                            "use_llm": True})
    assert saved["configured"] is True
    assert saved["masked_key"] != fake_key
    assert fake_key not in saved["masked_key"]
    assert "api_key" not in saved
    config_file = tmp_path / "cfg" / "llm_config.json"
    assert config_file.exists()
    assert stat_mode(config_file) == 0o600
    again = nl.public_config()
    assert again["masked_key"] == saved["masked_key"]
    cleared = nl.save_config({"clear_key": True})
    assert cleared["configured"] is False


def stat_mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_nl_llm_failure_falls_back_locally(studio: SimStudio, tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nl_controller, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(nl_controller, "CONFIG_FILE", tmp_path / "cfg" / "llm_config.json")
    nl = _nl(studio)
    nl.save_config({"provider": "deepseek", "api_key": FAKE_KEY, "use_llm": True})

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(nl, "_call_llm", boom)
    result = nl.handle("切到宇树 G1")
    assert result["mode"] == "local_fallback"
    assert result["warning"]
    assert studio.model_id == "unitree_g1"


def test_nl_llm_plan_is_applied(studio: SimStudio) -> None:
    nl = _nl(studio)
    plan = {
        "reply": "已按计划执行：切换到月球重力并挥手",
        "model_id": "unitree_g1",
        "control_mode": "pd_servo",
        "params": {"gravity_preset": "moon", "speed": 0.75},
        "steps": [{"action": "wave", "duration": 2.0},
                  {"joints": {"left_elbow_joint": 0.4}}],
    }
    result = nl._apply_llm_plan(plan, "随便")
    assert result.mode == "llm"
    assert result.model_id == "unitree_g1"
    assert studio.control_mode == "pd_servo"
    assert studio.gravity_z == pytest.approx(-1.62)
    assert studio.speed == pytest.approx(0.75)
    assert result.actions[0]["type"] == "load_model"
    assert any(a.get("action_id") == "wave" for a in result.actions)
    assert result.reply.startswith("已按计划执行")


def test_nl_llm_keyframes_plan_interpolates_joints(studio: SimStudio, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock LLM keyframes plan must drive studio.action.kind == 'keyframes' and move joints."""
    monkeypatch.setattr(nl_controller, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(nl_controller, "CONFIG_FILE", tmp_path / "cfg" / "llm_config.json")
    monkeypatch.setattr(
        nl_controller.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443))],
    )
    nl = _nl(studio)
    nl.save_config({"provider": "deepseek", "api_key": FAKE_KEY, "use_llm": True})

    plan = {
        "reply": "已为你编排鞠躬并举左手的关键帧动作",
        "label": "鞠躬举左手",
        "loop": False,
        "keyframes": [
            {"duration": 0.6, "joints": {"waist_pitch": 0.5, "left_shoulder_pitch": -1.2}},
            {"duration": 0.6, "joints": {"waist_pitch": 0.0, "left_shoulder_pitch": 0.0}},
        ],
    }
    monkeypatch.setattr(nl, "_call_llm", lambda *_a, **_kw: plan)
    before = studio.joint_values()
    res = nl.handle("弯腰鞠躬并举左手", use_llm=True)
    assert res["mode"] == "llm"
    assert studio.action is not None and studio.action.kind == "keyframes"

    for _ in range(4):
        studio.advance(0.15)
    mid = studio.joint_values()
    assert abs(mid["waist_pitch_joint"] - before["waist_pitch_joint"]) > 0.35
    assert abs(mid["left_shoulder_pitch_joint"] - before["left_shoulder_pitch_joint"]) > 0.8


def test_sidestep_motion_displacement_and_leg_swing() -> None:
    """Scene 2: re-baked L7 sidestep must have >= 0.15m lateral displacement & >= 0.35rad leg swing."""
    traj_path = MOTIONS_DIR / "闪身步演示_robotera_l7" / "trajectory.npz"
    if not traj_path.exists():
        pytest.skip("缺少 闪身步演示_robotera_l7/trajectory.npz")
    data = np.load(traj_path)
    qpos = np.asarray(data["qpos"], dtype=float)
    x_span = float(qpos[:, 0].max() - qpos[:, 0].min())
    y_span = float(qpos[:, 1].max() - qpos[:, 1].min())
    assert max(x_span, y_span) >= 0.15

    st = SimStudio("robotera_l7")
    try:
        leg_spans = []
        for name in ("left_hip_pitch_joint", "left_knee_joint",
                     "right_hip_pitch_joint", "right_knee_joint"):
            adr = int(st.model.jnt_qposadr[st._joint_id(name)]) if hasattr(st, "_joint_id") else int(
                st.model.jnt_qposadr[__import__("mujoco").mj_name2id(st.model, __import__("mujoco").mjtObj.mjOBJ_JOINT, name)]
            )
            leg_spans.append(float(qpos[:, adr].max() - qpos[:, adr].min()))
        assert max(leg_spans) >= 0.35
        assert all(span >= 0.35 for span in leg_spans), leg_spans
    finally:
        st.close()
