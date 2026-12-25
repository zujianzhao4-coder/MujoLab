"""Physics Playground Arena session tracker and Kinematic-vs-Physics Showdown engine."""

from __future__ import annotations

import base64
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import MOTIONS_DIR, finite_float, safe_float
from studio.core.registry import MODEL_BY_ID

GAUNTLET_DIFFICULTIES: dict[str, dict[str, float]] = {
    "easy": {"base_force": 45.0, "step_force": 12.0, "interval_s": 2.6, "ball_mass": 2.0, "ball_speed": 7.5},
    "normal": {"base_force": 65.0, "step_force": 18.0, "interval_s": 2.1, "ball_mass": 3.2, "ball_speed": 9.5},
    "hard": {"base_force": 90.0, "step_force": 25.0, "interval_s": 1.6, "ball_mass": 4.8, "ball_speed": 12.0},
}


class PlaygroundArenaSession:
    """Stateful push-recovery & ball-impact survival gauntlet attached to ``SimStudio``."""

    def __init__(self) -> None:
        self.gauntlet_active: bool = False
        self.difficulty: str = "normal"
        self.wave: int = 0
        self.next_event_in_s: float = 0.0
        self.survived_s: float = 0.0
        self.max_tilt_deg: float = 0.0
        self.impacts_survived: int = 0
        self.max_impulse_ns: float = 0.0
        self.stability_score: float = 100.0
        self.last_event: dict[str, Any] | None = None
        self.ended_reason: str = ""
        self._pending_impact_s: float = 0.0
        self._pending_impulse_ns: float = 0.0

    def reset_stats(self) -> None:
        self.gauntlet_active = False
        self.wave = 0
        self.next_event_in_s = 0.0
        self.survived_s = 0.0
        self.max_tilt_deg = 0.0
        self.impacts_survived = 0
        self.max_impulse_ns = 0.0
        self.stability_score = 100.0
        self.last_event = None
        self.ended_reason = ""
        self._pending_impact_s = 0.0
        self._pending_impulse_ns = 0.0

    def start_gauntlet(self, difficulty: str = "normal") -> dict[str, Any]:
        diff = str(difficulty or "normal").strip().lower()
        if diff not in GAUNTLET_DIFFICULTIES:
            diff = "normal"
        self.reset_stats()
        self.difficulty = diff
        self.gauntlet_active = True
        self.next_event_in_s = 0.65
        return self.get_scorecard()

    def stop_gauntlet(self, reason: str = "stopped") -> dict[str, Any]:
        self.gauntlet_active = False
        if reason:
            self.ended_reason = reason
        return self.get_scorecard()

    def record_impact(self, impulse_ns: float, kind: str = "push") -> None:
        imp = max(0.0, float(impulse_ns))
        self._pending_impact_s = 0.75
        self._pending_impulse_ns = max(self._pending_impulse_ns, imp)
        self.last_event = {
            "kind": kind,
            "impulse_ns": round(imp, 2),
            "wave": int(self.wave),
        }

    def step_gauntlet(self, studio: Any, dt: float) -> dict[str, Any] | None:
        """Advance survival telemetry and fire escalating gauntlet waves."""
        dt_val = max(0.0, float(dt))
        upright = float(studio._upright_z())
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, upright))))

        if studio.control_mode == "pd_servo":
            if not studio.fell:
                self.survived_s += dt_val
                if tilt > self.max_tilt_deg:
                    self.max_tilt_deg = tilt
                if self._pending_impact_s > 0.0:
                    self._pending_impact_s -= dt_val
                    if self._pending_impact_s <= 0.0:
                        self.impacts_survived += 1
                        self.max_impulse_ns = max(self.max_impulse_ns, self._pending_impulse_ns)
                        self._pending_impulse_ns = 0.0
            else:
                self._pending_impact_s = 0.0
                self._pending_impulse_ns = 0.0

        # Composite 0-100 stability score
        tilt_pen = min(45.0, self.max_tilt_deg * 1.15)
        fall_pen = 55.0 if studio.fell else 0.0
        bonus = min(20.0, self.impacts_survived * 3.5 + self.survived_s * 0.6)
        self.stability_score = max(0.0, min(100.0, 95.0 - tilt_pen - fall_pen + bonus))

        if not self.gauntlet_active:
            return None

        if studio.fell:
            self.stop_gauntlet(reason="fell")
            return self.last_event

        self.next_event_in_s -= dt_val
        if self.next_event_in_s > 0.0:
            return None

        cfg = GAUNTLET_DIFFICULTIES[self.difficulty]
        self.wave += 1
        azimuth = float((self.wave * 67 + 25) % 360)
        from .engine import robot_type_of

        is_hand = robot_type_of(studio.model_id) == "hand"
        event: dict[str, Any]
        if self.wave % 2 == 0 and not is_hand:
            mass = min(8.0, cfg["ball_mass"] + 0.35 * (self.wave // 2))
            speed = min(16.0, cfg["ball_speed"] + 0.65 * (self.wave // 2))
            res = studio.throw_ball(
                mass_kg=mass,
                speed_mps=speed,
                azimuth_deg=azimuth,
                elevation_deg=10.0,
                target_height_m=max(0.45, studio.standing_base_z * 1.05),
                radius_m=0.12,
            )
            event = {
                "kind": "ball",
                "wave": self.wave,
                "mass_kg": res.get("mass_kg", mass),
                "speed_mps": res.get("speed_mps", speed),
                "azimuth_deg": azimuth,
            }
        else:
            force = min(260.0, cfg["base_force"] + cfg["step_force"] * (self.wave - 1))
            dur = 0.22
            studio.apply_push_impulse(force_n=force, direction_deg=azimuth, duration_s=dur)
            event = {
                "kind": "push",
                "wave": self.wave,
                "force_n": round(force, 1),
                "direction_deg": azimuth,
                "duration_s": dur,
            }

        self.last_event = event
        self.next_event_in_s = max(1.1, cfg["interval_s"] - 0.05 * min(self.wave, 10))
        return event

    def get_scorecard(self) -> dict[str, Any]:
        return {
            "survived_s": round(self.survived_s, 2),
            "max_tilt_deg": round(self.max_tilt_deg, 2),
            "impacts_survived": int(self.impacts_survived),
            "max_impulse_ns": round(self.max_impulse_ns, 2),
            "stability_score": round(self.stability_score, 1),
            "gauntlet_active": bool(self.gauntlet_active),
            "wave": int(self.wave),
            "difficulty": self.difficulty,
            "ended_reason": self.ended_reason,
            "last_event": self.last_event,
        }


def _sample_preset_reference(
    model_id: str,
    action_id: str,
    max_duration_s: float,
    eval_fps: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Generate a kinematic reference ``(qpos, timestamps, label)`` for a preset action."""
    from .engine import SimStudio

    ref = SimStudio(model_id=model_id, control_mode="standing_hold", enable_props=False)
    try:
        info = ref.play_action(action_id, loop=True)
        act = info["active_action"]
        label = str(act.get("label") or action_id)
        dur = float(act.get("duration") or 0.0)
        total_dur = min(max(float(max_duration_s), 1.0), max(dur, 2.4) if dur > 0.0 else 2.5)
        n_frames = max(10, int(round(total_dur * eval_fps)) + 1)
        dt = 1.0 / eval_fps
        ts = np.linspace(0.0, (n_frames - 1) * dt, n_frames, dtype=np.float64)
        qpos = np.empty((n_frames, ref.model.nq), dtype=np.float64)
        for i in range(n_frames):
            if i > 0:
                ref.advance(dt)
            qpos[i] = ref.data.qpos[: ref.model.nq]
        return qpos, ts, label
    finally:
        ref.close()


def _sample_trajectory_at(
    qpos_ref: np.ndarray,
    ts_ref: np.ndarray,
    t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate ``qpos(t)`` and finite-difference velocity ``dq/dt``."""
    n = qpos_ref.shape[0]
    if n <= 1:
        return qpos_ref[0].copy(), np.zeros_like(qpos_ref[0])
    t_clamped = float(np.clip(t, ts_ref[0], ts_ref[-1]))
    idx = int(np.searchsorted(ts_ref, t_clamped, side="right") - 1)
    idx = int(np.clip(idx, 0, n - 2))
    t0, t1 = float(ts_ref[idx]), float(ts_ref[idx + 1])
    span = max(t1 - t0, 1e-5)
    alpha = float(np.clip((t_clamped - t0) / span, 0.0, 1.0))
    q0, q1 = qpos_ref[idx], qpos_ref[idx + 1]
    q = q0 + (q1 - q0) * alpha
    qdot = (q1 - q0) / span
    return q, qdot


def _build_showdown_diagnostics(
    *,
    motion_name: str,
    controller: str,
    kp: float,
    kd: float,
    surface_preset: str,
    gravity_preset: str,
    survival_pct: float,
    fall_time_s: float | None,
    max_tilt_deg: float,
    joint_rmse_deg: float,
    root_drift_m: float,
    com_outside_pct: float,
    torque_saturation_pct: float,
    self_collision_frames: int,
    feasibility_score: float,
    policy_id: str | None = None,
) -> tuple[str, list[str]]:
    """Build a crisp Chinese verdict and actionable diagnostic bullets."""
    if fall_time_s is None and feasibility_score >= 80.0:
        verdict = "物理高度可行"
    elif fall_time_s is None and feasibility_score >= 58.0:
        verdict = "基本可行（建议微调增益）"
    elif survival_pct >= 50.0:
        verdict = "临界失稳（存在跌倒风险）"
    else:
        verdict = "真物理失稳跌倒"

    notes: list[str] = []
    if controller == "rl_policy":
        ctrl_label = f"System-0 RL 闭环策略（{policy_id or 'ONNX'}）"
    elif controller == "pd_wbc":
        ctrl_label = "PD + 全身平衡 (WBC)"
    else:
        ctrl_label = "纯关节 PD（无平衡反馈）"
    if fall_time_s is not None:
        notes.append(
            f"在 {ctrl_label} 下，动作「{motion_name}」于 t = {fall_time_s:.2f}s 失衡倒地"
            f"（全程存活率 {survival_pct:.0f}%，最大倾角 {max_tilt_deg:.1f}°）。"
        )
    else:
        notes.append(
            f"在 {ctrl_label} 下，动作「{motion_name}」完成全程真物理步进未跌倒"
            f"（最大躯干倾角 {max_tilt_deg:.1f}°，关节跟踪 RMSE {joint_rmse_deg:.1f}°）。"
        )

    if controller == "pd_only" and (fall_time_s is not None or max_tilt_deg > 18.0):
        notes.append("当前未启用 WBC 质心-踝髋平衡反馈；切换为 pd_wbc 或 System-0 RL 可显著抑制前倾/侧倒。")
    if controller == "rl_policy" and fall_time_s is None and joint_rmse_deg > 18.0:
        notes.append(
            f"RL 策略稳定保持平衡未倒地，但与当前参考轨迹关节差异较大（RMSE {joint_rmse_deg:.1f}°），"
            "可选择与该动作匹配的专用模仿策略或前往「RL 训练台」针对该动作微调。"
        )
    if com_outside_pct > 25.0:
        notes.append(
            f"质心投影有 {com_outside_pct:.0f}% 帧超出双足支撑区，建议降低动作速度或增大踝髋平衡刚度。"
        )
    if torque_saturation_pct > 15.0:
        notes.append(
            f"执行器有 {torque_saturation_pct:.0f}% 帧触及力矩上限（当前 Kp={kp:.0f}, Kd={kd:.1f}），"
            "建议适度下调 Kp 或放慢动作节拍以避免饱和振荡。"
        )
    elif controller != "rl_policy" and joint_rmse_deg > 12.0 and fall_time_s is None:
        notes.append(
            f"关节跟踪误差偏大（RMSE {joint_rmse_deg:.1f}°），可将 Kp 从 {kp:.0f} 提高至 {min(320.0, kp * 1.35):.0f} 提升跟踪精度。"
        )
    if surface_preset in ("ice", "wet_tile") and (root_drift_m > 0.15 or fall_time_s is not None):
        notes.append(
            f"低摩擦表面（{surface_preset}）导致足底侧滑（根节点偏移 {root_drift_m:.2f} m），"
            "可切换 asphalt / rubber 对比摩擦锥约束。"
        )
    if self_collision_frames > 0:
        notes.append(f"检测到 {self_collision_frames} 帧肢体自碰撞，建议在动作重定向阶段开启碰撞/限位保护。")
    if gravity_preset != "earth":
        notes.append(f"当前运行于 {gravity_preset} 重力环境，与地球标准重力下的支撑反力曲线存在显著差异。")
    return verdict, notes


def _pick_default_rl_policy(
    available: list[dict[str, Any]],
    *,
    target_model_id: str,
    motion_id: str,
    motion_name: str,
) -> str:
    """Pick the highest-version matching installed ONNX policy for a Showdown motion."""
    compatible = [p for p in available if str(p.get("model_id") or "") == target_model_id]
    if not compatible:
        raise ValueError(f"当前没有适用于模型 {target_model_id} 的已安装 RL ONNX 策略")
    ids = [str(p.get("policy_id") or "") for p in compatible]

    def _ver_key(pid: str) -> tuple[int, str]:
        m = re.search(r"[_-]v(\d+)$", pid.lower())
        return (int(m.group(1)) if m else 1, pid)

    def _latest_matching(keyword: str) -> str | None:
        cands = [i for i in ids if keyword in i.lower()]
        return max(cands, key=_ver_key) if cands else None

    hint = f"{motion_id} {motion_name}".lower()
    if "闪身" in hint or "shanshen" in hint or "mimic" in hint:
        order = ("shanshenbu", "mimic", "stand")
    elif any(tok in hint for tok in ("walk", "march", "步", "走")):
        order = ("walk", "stand")
    else:
        order = ("stand", "shanshenbu", "walk")
    for kw in order:
        hit = _latest_matching(kw)
        if hit:
            return hit
    return max(ids, key=_ver_key)


def _encode_geom_poses_b64(data: Any) -> tuple[str, str]:
    """Encode MuJoCo ``geom_xpos`` and ``geom_xmat`` as compact little-endian float32 base64."""
    xpos_safe = np.nan_to_num(
        np.asarray(data.geom_xpos, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    xmat_safe = np.nan_to_num(
        np.asarray(data.geom_xmat, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    xpos_b64 = base64.b64encode(
        np.ascontiguousarray(xpos_safe, dtype="<f4").tobytes()
    ).decode("ascii")
    xmat_b64 = base64.b64encode(
        np.ascontiguousarray(xmat_safe, dtype="<f4").tobytes()
    ).decode("ascii")
    return xpos_b64, xmat_b64


def _downsample_and_attach_3d_poses(
    model: Any,
    raw_timeline: list[dict[str, Any]],
    *,
    max_frames: int = 90,
    target_payload_bytes: int = 720_000,
) -> list[dict[str, Any]]:
    """Downsample Showdown timeline (<= ``max_frames``) and attach real & ghost 3D geom poses."""
    import mujoco

    if not raw_timeline:
        return []
    ngeom = max(1, int(model.ngeom))
    # 2 poses * (16*ngeom xpos + 48*ngeom xmat) = 128*ngeom base64 chars + ~900 bytes per frame
    est_bytes_per_frame = 128 * ngeom + 900
    budget_frames = max(24, min(int(max_frames), int(target_payload_bytes // max(est_bytes_per_frame, 1))))
    if len(raw_timeline) > budget_frames:
        idxs = np.linspace(0, len(raw_timeline) - 1, budget_frames).round().astype(int).tolist()
        timeline = [dict(raw_timeline[i]) for i in idxs]
    else:
        timeline = [dict(item) for item in raw_timeline]

    d_tmp = mujoco.MjData(model)
    nq = int(model.nq)
    qpos0 = np.asarray(model.qpos0, dtype=np.float64)
    for item in timeline:
        phy_q = item.get("phy_qpos")
        if phy_q:
            d_tmp.qpos[:] = qpos0
            arr = np.asarray(phy_q, dtype=np.float64)
            n = min(nq, arr.size)
            d_tmp.qpos[:n] = arr[:n]
            mujoco.mj_kinematics(model, d_tmp)
            xpos_b64, xmat_b64 = _encode_geom_poses_b64(d_tmp)
            item["geom_xpos_b64"] = xpos_b64
            item["geom_xmat_b64"] = xmat_b64

        kin_q = item.get("kin_qpos")
        if kin_q:
            d_tmp.qpos[:] = qpos0
            arr = np.asarray(kin_q, dtype=np.float64)
            n = min(nq, arr.size)
            d_tmp.qpos[:n] = arr[:n]
            mujoco.mj_kinematics(model, d_tmp)
            g_xpos_b64, g_xmat_b64 = _encode_geom_poses_b64(d_tmp)
            item["ghost_geom_xpos_b64"] = g_xpos_b64
            item["ghost_geom_xmat_b64"] = g_xmat_b64

    return timeline


def run_showdown(
    motion_id: str,
    motions_dir: Path | str | None = None,
    *,
    controller: str = "pd_wbc",
    kp: float = 120.0,
    kd: float = 8.0,
    gravity_preset: str = "earth",
    surface_preset: str = "asphalt",
    max_duration_s: float = 6.0,
    model_id: str | None = None,
    policy_id: str | None = None,
    policies_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run synchronized Kinematic Reference vs Real-Physics (``mj_step``) Showdown."""
    import mujoco

    from .engine import SimStudio
    from .motion_library import load_metadata, load_trajectory, motion_dir

    ctrl_mode = str(controller or "pd_wbc").strip().lower()
    if ctrl_mode not in ("pd_wbc", "pd_only", "rl_policy"):
        raise ValueError(f"不支持的控制器类型: {controller}（可选 pd_wbc / pd_only / rl_policy）")

    kp_val = finite_float(kp, "kp", lo=10.0, hi=400.0)
    kd_val = finite_float(kd, "kd", lo=0.5, hi=40.0)
    max_dur = finite_float(max_duration_s, "max_duration_s", lo=0.5, hi=15.0)
    eval_fps = 30.0
    eval_dt = 1.0 / eval_fps

    # 1) Load kinematic reference trajectory (either preset:* or burned motion library entry)
    mid_clean = str(motion_id or "").strip()
    if not mid_clean:
        raise ValueError("motion_id 不能为空")

    if mid_clean.startswith("preset:"):
        preset_action = mid_clean.split(":", 1)[1].strip() or "squat"
        if preset_action == "sidestep":
            preset_action = "march"
        target_model_id = str(model_id or "robotera_l7").strip()
        if target_model_id not in MODEL_BY_ID:
            raise KeyError(f"未知模型: {target_model_id}")
        qpos_ref, ts_ref, motion_name = _sample_preset_reference(
            target_model_id, preset_action, max_dur, eval_fps=eval_fps
        )
    else:
        mroot = Path(motions_dir) if motions_dir else MOTIONS_DIR
        mdir = motion_dir(mid_clean, mroot)
        if not (mdir / "metadata.json").exists():
            raise FileNotFoundError(f"未找到动作: {mid_clean}")
        meta = load_metadata(mdir)
        npz = load_trajectory(mdir)
        target_model_id = str(meta.get("model_id") or model_id or "robotera_l7")
        if target_model_id not in MODEL_BY_ID:
            raise KeyError(f"动作关联模型不存在: {target_model_id}")
        motion_name = str(meta.get("name") or mid_clean)
        qpos_ref = np.asarray(npz["qpos"], dtype=np.float64)
        ts_ref = np.asarray(npz["timestamps"], dtype=np.float64)
        if ts_ref.size > 0:
            ts_ref = ts_ref - float(ts_ref[0])

    if qpos_ref.shape[0] < 2:
        raise ValueError("参考轨迹帧数不足，无法进行物理对照")

    total_dur = min(max_dur, float(ts_ref[-1]) if ts_ref.size else max_dur)
    total_dur = max(total_dur, 0.5)
    n_eval = max(8, int(round(total_dur * eval_fps)) + 1)

    # 2) Spawn isolated kinematic & real-physics simulation studios (zero shared state)
    if ctrl_mode == "rl_policy":
        from studio.policy.runner import PolicyRunner

        kin = SimStudio(model_id=target_model_id, control_mode="standing_hold", enable_props=False)
        runner = PolicyRunner(policies_dir=Path(policies_dir) if policies_dir else None)
        try:
            if qpos_ref.shape[1] != kin.model.nq:
                raise ValueError(
                    f"参考轨迹 nq={qpos_ref.shape[1]} 与模型 {target_model_id} nq={kin.model.nq} 不匹配"
                )
            avail = runner.list_policies()
            chosen_pid = str(policy_id or "").strip() or _pick_default_rl_policy(
                avail,
                target_model_id=target_model_id,
                motion_id=mid_clean,
                motion_name=motion_name,
            )
            load_st = runner.load(chosen_pid)
            pol_model = str(load_st.get("model_id") or "")
            if pol_model and pol_model != target_model_id:
                raise ValueError(
                    f"RL 策略 {chosen_pid} 适用于 {pol_model}，与当前动作模型 {target_model_id} 不匹配"
                )
            runner.set_environment(gravity_preset=gravity_preset, surface_preset=surface_preset)
            runner.reset()
            pol_hint = f"{chosen_pid} {motion_name}".lower()
            if "walk" in chosen_pid.lower() and any(tok in pol_hint for tok in ("walk", "march", "步", "走")):
                runner.set_command(vx=0.5, vy=0.0, yaw_rate=0.0)

            # Map PolicyRunner joint names -> kin.model qpos indices for apples-to-apples RMSE & 3D replay
            rm = runner._model
            rd = runner._data
            assert rm is not None and rd is not None
            kin_qadrs: list[int] = []
            run_qadrs: list[int] = []
            for jn, k_adr in kin._qposadr.items():
                jid = mujoco.mj_name2id(rm, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    kin_qadrs.append(int(k_adr))
                    run_qadrs.append(int(rm.jnt_qposadr[jid]))
            kin_qadrs_arr = np.asarray(kin_qadrs, dtype=np.int32)
            run_qadrs_arr = np.asarray(run_qadrs, dtype=np.int32)

            kin.data.qpos[:] = qpos_ref[0]
            kin.data.qvel[:] = 0.0
            mujoco.mj_forward(kin.model, kin.data)
            kin_root0 = kin.data.qpos[0:3].copy()
            run_root0 = rd.qpos[0:3].copy()

            rmse_list: list[float] = []
            drift_list: list[float] = []
            tilt_list: list[float] = []
            com_outside_count = 0
            sat_count = 0
            self_col_frames = 0
            peak_torque = 0.0
            left_grf_peak = 0.0
            right_grf_peak = 0.0
            fall_time_s: float | None = None
            raw_timeline: list[dict[str, Any]] = []

            for step_idx in range(n_eval):
                t = step_idx * eval_dt
                q_ref, _ = _sample_trajectory_at(qpos_ref, ts_ref, t)
                kin.data.qpos[:] = q_ref
                kin.data.qvel[:] = 0.0
                mujoco.mj_forward(kin.model, kin.data)

                if step_idx > 0:
                    while float(rd.time) < t - 1e-6:
                        runner.step(1)
                st = runner.state()

                if bool(st.get("fell")) and fall_time_s is None:
                    fall_time_s = round(t, 3)

                if kin_qadrs_arr.size > 0:
                    diff = rd.qpos[run_qadrs_arr] - kin.data.qpos[kin_qadrs_arr]
                    rmse_deg = float(math.degrees(math.sqrt(float(np.mean(diff * diff)))))
                else:
                    rmse_deg = 0.0
                rmse_list.append(rmse_deg)

                d_run = rd.qpos[0:3] - run_root0
                d_kin = kin.data.qpos[0:3] - kin_root0
                drift = float(np.linalg.norm(d_run - d_kin))
                drift_list.append(drift)

                rpy = st.get("base_rpy") or [0.0, 0.0, 0.0]
                tilt_deg = float(math.degrees(math.hypot(float(rpy[0]), float(rpy[1]))))
                tilt_list.append(tilt_deg)
                if tilt_deg > 22.0 or bool(st.get("fell")):
                    com_outside_count += 1
                if float(st.get("torque_sat_pct") or 0.0) > 1.0:
                    sat_count += 1

                peak_torque = max(peak_torque, float(st.get("peak_torque_nm") or 0.0))
                l_grf = float(st.get("left_grf_n") or 0.0)
                r_grf = float(st.get("right_grf_n") or 0.0)
                left_grf_peak = max(left_grf_peak, l_grf)
                right_grf_peak = max(right_grf_peak, r_grf)

                # Project runner pose into kin.model qpos vector for 3D replay parity
                mapped_qpos = np.array(kin.data.qpos[: kin._robot_nq], dtype=np.float64)
                if kin._free_joint is not None and rm.nq >= 7:
                    mapped_qpos[0:7] = rd.qpos[0:7]
                if kin_qadrs_arr.size > 0:
                    mapped_qpos[kin_qadrs_arr] = rd.qpos[run_qadrs_arr]

                raw_timeline.append(
                    {
                        "t": round(t, 3),
                        "kin_base_z": round(kin.current_base_z(), 4),
                        "phy_base_z": round(float(st.get("base_z") or 0.0), 4),
                        "joint_rmse_deg": round(rmse_deg, 2),
                        "tilt_deg": round(tilt_deg, 2),
                        "grf_n": round(l_grf + r_grf, 1),
                        "fell": bool(st.get("fell")),
                        "kin_qpos": [round(float(v), 4) for v in kin.data.qpos[: kin._robot_nq]],
                        "phy_qpos": [round(float(v), 4) for v in mapped_qpos],
                    }
                )

            timeline = _downsample_and_attach_3d_poses(kin.model, raw_timeline)

            mean_rmse = float(np.mean(rmse_list)) if rmse_list else 0.0
            mean_drift = float(np.mean(drift_list)) if drift_list else 0.0
            max_tilt = float(np.max(tilt_list)) if tilt_list else 0.0
            com_outside_pct = 100.0 * com_outside_count / max(n_eval, 1)
            torque_sat_pct = 100.0 * sat_count / max(n_eval, 1)
            survival_pct = 100.0 if fall_time_s is None else float(np.clip(100.0 * fall_time_s / total_dur, 0.0, 99.9))

            if fall_time_s is not None:
                pre_n = max(1, sum(1 for item in raw_timeline if not item["fell"]))
                eff_rmse = float(np.mean(rmse_list[:pre_n]))
                eff_drift = float(np.mean(drift_list[:pre_n]))
                eff_tilt = float(np.max(tilt_list[:pre_n]))
                base = 65.0 * (survival_pct / 100.0)
                pen = (
                    min(16.0, eff_rmse * 0.8)
                    + min(10.0, torque_sat_pct * 0.14)
                    + min(8.0, eff_drift * 8.0)
                    + min(6.0, max(0.0, eff_tilt - 12.0) * 0.2)
                )
                feasibility_score = float(np.clip(base - pen, 2.0, 65.0))
            else:
                score = 100.0
                score -= min(28.0, mean_rmse * 1.1)
                score -= min(18.0, com_outside_pct * 0.22)
                score -= min(12.0, torque_sat_pct * 0.18)
                score -= min(15.0, max(0.0, max_tilt - 8.0) * 0.45)
                score -= min(10.0, mean_drift * 12.0)
                feasibility_score = float(np.clip(score, 0.0, 100.0))

            verdict, diagnostics = _build_showdown_diagnostics(
                motion_name=motion_name,
                controller=ctrl_mode,
                kp=kp_val,
                kd=kd_val,
                surface_preset=surface_preset,
                gravity_preset=gravity_preset,
                survival_pct=survival_pct,
                fall_time_s=fall_time_s,
                max_tilt_deg=max_tilt,
                joint_rmse_deg=mean_rmse,
                root_drift_m=mean_drift,
                com_outside_pct=com_outside_pct,
                torque_saturation_pct=torque_sat_pct,
                self_collision_frames=self_col_frames,
                feasibility_score=feasibility_score,
                policy_id=chosen_pid,
            )

            return {
                "ok": True,
                "motion_id": mid_clean,
                "motion_name": motion_name,
                "model_id": target_model_id,
                "scene_model_id": target_model_id,
                "ngeom": int(kin.model.ngeom),
                "controller": ctrl_mode,
                "policy_id": chosen_pid,
                "kp": round(kp_val, 2),
                "kd": round(kd_val, 2),
                "gravity_preset": gravity_preset,
                "surface_preset": surface_preset,
                "duration_s": safe_float(total_dur, 0.5, 3),
                "frames": n_eval,
                "feasibility_score": safe_float(feasibility_score, 0.0, 1),
                "joint_rmse_deg": safe_float(mean_rmse, 0.0, 2),
                "root_drift_m": safe_float(mean_drift, 0.0, 3),
                "com_outside_pct": safe_float(com_outside_pct, 0.0, 1),
                "torque_saturation_pct": safe_float(torque_sat_pct, 0.0, 1),
                "self_collision_frames": int(self_col_frames),
                "survival_pct": safe_float(survival_pct, 0.0, 1),
                "fall_time_s": fall_time_s,
                "max_tilt_deg": safe_float(max_tilt, 0.0, 2),
                "peak_torque_nm": safe_float(peak_torque, 0.0, 2),
                "left_grf_peak_n": safe_float(left_grf_peak, 0.0, 1),
                "right_grf_peak_n": safe_float(right_grf_peak, 0.0, 1),
                "verdict": verdict,
                "diagnostics": diagnostics,
                "timeline": timeline,
            }
        finally:
            kin.close()
            runner.close()

    kin = SimStudio(model_id=target_model_id, control_mode="standing_hold", enable_props=False)
    phy = SimStudio(model_id=target_model_id, control_mode="pd_servo", enable_props=False)
    try:
        if qpos_ref.shape[1] != kin.model.nq:
            raise ValueError(
                f"参考轨迹 nq={qpos_ref.shape[1]} 与模型 {target_model_id} nq={kin.model.nq} 不匹配"
            )
        phy.set_params(kp=kp_val, kd=kd_val)
        phy.set_environment(gravity_preset=gravity_preset, surface_preset=surface_preset)
        if ctrl_mode == "pd_only":
            phy._wbc_ready = False

        # Align both at t = 0
        q0 = qpos_ref[0]
        kin.data.qpos[:] = q0
        kin.data.qvel[:] = 0.0
        mujoco.mj_forward(kin.model, kin.data)

        phy.data.qpos[:] = q0
        phy.data.qvel[:] = 0.0
        mujoco.mj_forward(phy.model, phy.data)
        # Ensure physics model starts cleanly seated on floor (avoid initial underground spike)
        phy._lift_out_of_floor(tolerance=0.001)
        phy._wbc_prev_com = None
        phy.fell = False

        joint_names = list(phy._qposadr.keys())
        joint_qadrs = np.array([phy._qposadr[n] for n in joint_names], dtype=np.int32)
        sub_dt = max(float(phy._sub_dt), 1e-4)
        substeps_per_eval = max(1, int(round(eval_dt / sub_dt)))
        actual_sub_dt = eval_dt / substeps_per_eval

        rmse_list: list[float] = []
        drift_list: list[float] = []
        tilt_list: list[float] = []
        com_outside_count = 0
        sat_count = 0
        self_col_frames = 0
        peak_torque = 0.0
        left_grf_peak = 0.0
        right_grf_peak = 0.0
        fall_time_s: float | None = None
        raw_timeline: list[dict[str, Any]] = []

        # Pre-compute actuator limits for saturation check
        act_limits: list[tuple[int, float, float]] = []
        for info in phy._actuators.values():
            if info["limited"] and info["mode"] != "position":
                lo, hi = float(info["lo"]), float(info["hi"])
                if hi > lo:
                    act_limits.append((int(info["index"]), lo, hi))
        if not act_limits and phy.model.nu > 0:
            for ai in range(int(phy.model.nu)):
                if bool(phy.model.actuator_forcelimited[ai]):
                    lo, hi = float(phy.model.actuator_forcerange[ai, 0]), float(phy.model.actuator_forcerange[ai, 1])
                    if hi > lo:
                        act_limits.append((ai, lo, hi))

        for step_idx in range(n_eval):
            t = step_idx * eval_dt
            q_ref, qd_ref = _sample_trajectory_at(qpos_ref, ts_ref, t)

            # Kinematic reference pose
            kin.data.qpos[:] = q_ref
            kin.data.qvel[:] = 0.0
            mujoco.mj_forward(kin.model, kin.data)

            # Step real physics over eval_dt tracking q_ref(t)
            if step_idx > 0:
                t_start = (step_idx - 1) * eval_dt
                for s in range(substeps_per_eval):
                    tsub = t_start + (s + 1) * actual_sub_dt
                    qs, qds = _sample_trajectory_at(qpos_ref, ts_ref, tsub)
                    for jn, adr in phy._qposadr.items():
                        lo_j, hi_j = phy._range[jn]
                        val = float(qs[adr])
                        phy._target[jn] = lo_j if val < lo_j else hi_j if val > hi_j else val
                        phy._target_qvel[jn] = float(np.clip(qds[adr], -12.0, 12.0))
                    phy._apply_active_push(actual_sub_dt)
                    phy._write_ctrl()
                    mujoco.mj_step(phy.model, phy.data)
                    phy.steps += 1
                    phy._track_metrics()

            tel = phy.telemetry()
            if phy.fell and fall_time_s is None:
                fall_time_s = round(t, 3)

            # Joint tracking RMSE (degrees)
            if joint_qadrs.size > 0:
                diff = phy.data.qpos[joint_qadrs] - kin.data.qpos[joint_qadrs]
                rmse_deg = float(math.degrees(math.sqrt(float(np.mean(diff * diff)))))
            else:
                rmse_deg = 0.0
            rmse_list.append(rmse_deg)

            # Root drift (XY + Z distance)
            if phy._free_joint is not None:
                drift = float(np.linalg.norm(phy.data.qpos[0:3] - kin.data.qpos[0:3]))
            else:
                drift = 0.0
            drift_list.append(drift)

            tilt_deg = float(tel["tilt_deg"])
            tilt_list.append(tilt_deg)
            if float(tel["com_margin_cm"]) < 0.0:
                com_outside_count += 1
            if int(tel["self_collision_count"]) > 0:
                self_col_frames += 1

            peak_torque = max(peak_torque, float(tel["peak_torque_nm"]))
            left_grf_peak = max(left_grf_peak, float(tel["left_grf_n"]))
            right_grf_peak = max(right_grf_peak, float(tel["right_grf_n"]))

            # Actuator saturation check
            saturated = False
            for ai, lo, hi in act_limits:
                val = float(phy.data.actuator_force[ai]) if ai < phy.data.actuator_force.size else float(phy.data.ctrl[ai])
                span = max(hi - lo, 1e-6)
                if val <= lo + 0.025 * span or val >= hi - 0.025 * span:
                    saturated = True
                    break
            if saturated:
                sat_count += 1

            raw_timeline.append(
                {
                    "t": round(t, 3),
                    "kin_base_z": round(kin.current_base_z(), 4),
                    "phy_base_z": round(phy.current_base_z(), 4),
                    "joint_rmse_deg": round(rmse_deg, 2),
                    "tilt_deg": round(tilt_deg, 2),
                    "grf_n": round(float(tel["total_grf_n"]), 1),
                    "fell": bool(phy.fell),
                    "kin_qpos": [round(float(v), 4) for v in kin.data.qpos[: phy._robot_nq]],
                    "phy_qpos": [round(float(v), 4) for v in phy.data.qpos[: phy._robot_nq]],
                }
            )

        # Downsample timeline (<= 90 frames within JSON size budget) & attach CPU 3D real/ghost replay poses
        timeline = _downsample_and_attach_3d_poses(kin.model, raw_timeline)

        mean_rmse = float(np.mean(rmse_list)) if rmse_list else 0.0
        mean_drift = float(np.mean(drift_list)) if drift_list else 0.0
        max_tilt = float(np.max(tilt_list)) if tilt_list else 0.0
        com_outside_pct = 100.0 * com_outside_count / max(n_eval, 1)
        torque_sat_pct = 100.0 * sat_count / max(n_eval, 1)
        survival_pct = 100.0 if fall_time_s is None else float(np.clip(100.0 * fall_time_s / total_dur, 0.0, 99.9))

        # Composite physical feasibility score (0-100), avoiding post-fall double penalty
        if fall_time_s is not None:
            pre_n = max(1, sum(1 for item in raw_timeline if not item["fell"]))
            eff_rmse = float(np.mean(rmse_list[:pre_n]))
            eff_drift = float(np.mean(drift_list[:pre_n]))
            eff_tilt = float(np.max(tilt_list[:pre_n]))
            # Cap score at 65 when a fall occurs; reward longer survival and cleaner pre-fall tracking
            base = 65.0 * (survival_pct / 100.0)
            pen = (
                min(16.0, eff_rmse * 0.8)
                + min(10.0, torque_sat_pct * 0.14)
                + min(8.0, eff_drift * 8.0)
                + min(8.0, self_col_frames * 0.5)
                + min(6.0, max(0.0, eff_tilt - 12.0) * 0.2)
            )
            feasibility_score = float(np.clip(base - pen, 2.0, 65.0))
        else:
            score = 100.0
            score -= min(28.0, mean_rmse * 1.1)
            score -= min(18.0, com_outside_pct * 0.22)
            score -= min(12.0, torque_sat_pct * 0.18)
            score -= min(15.0, max(0.0, max_tilt - 8.0) * 0.45)
            score -= min(10.0, mean_drift * 12.0)
            score -= min(10.0, self_col_frames * 0.6)
            feasibility_score = float(np.clip(score, 0.0, 100.0))

        verdict, diagnostics = _build_showdown_diagnostics(
            motion_name=motion_name,
            controller=ctrl_mode,
            kp=kp_val,
            kd=kd_val,
            surface_preset=surface_preset,
            gravity_preset=gravity_preset,
            survival_pct=survival_pct,
            fall_time_s=fall_time_s,
            max_tilt_deg=max_tilt,
            joint_rmse_deg=mean_rmse,
            root_drift_m=mean_drift,
            com_outside_pct=com_outside_pct,
            torque_saturation_pct=torque_sat_pct,
            self_collision_frames=self_col_frames,
            feasibility_score=feasibility_score,
        )

        return {
            "ok": True,
            "motion_id": mid_clean,
            "motion_name": motion_name,
            "model_id": target_model_id,
            "scene_model_id": target_model_id,
            "ngeom": int(kin.model.ngeom),
            "controller": ctrl_mode,
            "kp": round(kp_val, 2),
            "kd": round(kd_val, 2),
            "gravity_preset": gravity_preset,
            "surface_preset": surface_preset,
            "duration_s": safe_float(total_dur, 0.5, 3),
            "frames": n_eval,
            "feasibility_score": safe_float(feasibility_score, 0.0, 1),
            "joint_rmse_deg": safe_float(mean_rmse, 0.0, 2),
            "root_drift_m": safe_float(mean_drift, 0.0, 3),
            "com_outside_pct": safe_float(com_outside_pct, 0.0, 1),
            "torque_saturation_pct": safe_float(torque_sat_pct, 0.0, 1),
            "self_collision_frames": int(self_col_frames),
            "survival_pct": safe_float(survival_pct, 0.0, 1),
            "fall_time_s": fall_time_s,
            "max_tilt_deg": safe_float(max_tilt, 0.0, 2),
            "peak_torque_nm": safe_float(peak_torque, 0.0, 2),
            "left_grf_peak_n": safe_float(left_grf_peak, 0.0, 1),
            "right_grf_peak_n": safe_float(right_grf_peak, 0.0, 1),
            "verdict": verdict,
            "diagnostics": diagnostics,
            "timeline": timeline,
        }
    finally:
        kin.close()
        phy.close()


__all__ = [
    "GAUNTLET_DIFFICULTIES",
    "PlaygroundArenaSession",
    "run_showdown",
]
