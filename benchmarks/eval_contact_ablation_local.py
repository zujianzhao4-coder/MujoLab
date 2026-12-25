#!/usr/bin/env python3
"""Track C: Deterministic Full-STL CPU MuJoCo 4.x Sim2Sim Evaluator (12 Policies).

Evaluates all trained ONNX checkpoints in ``benchmarks/ablation_checkpoints/``
on the full STL L7 model (``models/robotera/l7/l7_29dof_neck_fixed.xml``) under
true ``-9.81 m/s^2`` gravity against ``rl_lab/assets/shanshenbu_ref.npz``.

Notice: Because ``models/robotera/l7/meshes/`` is gitignored in fresh worktrees,
this script auto-locates the main repo's mesh directory via ``git rev-parse
--git-common-dir`` (zero hardcoded absolute user paths) and temporarily mounts
a symlink only if needed, cleaning it up in ``finally``.

Evaluation matrix across all 12 policies (4 conditions x 3 seeds):
  1. Nominal Full-STL Transfer: 1 cycle (7.16 s) and 2 cycles (14.32 s)
  2. 2D OOD Friction x Payload Grid: mu in {0.15, 0.22, 0.30, 0.50, 0.80, 1.10}
     x payload_kg in {0.0, 4.0, 8.0, 12.0} -> 24 x 12 = 288 full-STL rollouts
  3. Substep-Exact Actuation Latency Sweep: delay_ms in {0, 10, 20, 30, 40}
     (at 500 Hz physics, 2 ms/substep) -> 5 x 12 = 60 full-STL rollouts
  4. Omnidirectional Push Impulse Sweep: {60, 90, 120, 150, 180} N x {0, 90, 180, 270} deg
     (0.16 s impulse at t=2.0 s) -> 20 x 12 = 240 full-STL rollouts
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CKPT_DIR = ROOT_DIR / "benchmarks" / "ablation_checkpoints"
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
CURVES_DIR = RESULTS_DIR / "track_c_learning_curves"
REF_NPZ = ROOT_DIR / "rl_lab" / "assets" / "shanshenbu_ref.npz"
L7_XML = ROOT_DIR / "models" / "robotera" / "l7" / "l7_29dof_neck_fixed.xml"

CONDITIONS: tuple[str, ...] = (
    "C0_condim3_baseline",
    "C1_condim4_only",
    "C2_condim4_4corner_nodr",
    "C3_full_mujolab_dr",
)
SEEDS: tuple[int, ...] = (0, 1, 2)

FRICTION_GRID: tuple[float, ...] = (0.15, 0.22, 0.30, 0.50, 0.80, 1.10)
PAYLOAD_GRID_KG: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0)
DELAY_SWEEP_MS: tuple[int, ...] = (0, 10, 20, 30, 40)
PUSH_FORCES_N: tuple[float, ...] = (60.0, 90.0, 120.0, 150.0, 180.0)
PUSH_DIRS_DEG: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)

SOLE_LOCAL = np.array([0.0394, 0.0, -0.0680], dtype=np.float64)
FOOT_CORNERS_LOCAL = np.array(
    [
        [0.0394 + 0.1250, 0.0505, -0.0680],
        [0.0394 + 0.1250, -0.0505, -0.0680],
        [0.0394 - 0.1250, 0.0505, -0.0680],
        [0.0394 - 0.1250, -0.0505, -0.0680],
    ],
    dtype=np.float64,
)
LOOKAHEAD_STEPS = 5
STANCE_Z_THRESH_M = 0.015


def _find_main_repo_meshes_dir(rel_subpath: str) -> Path | None:
    """Locate gitignored meshes directory from the main git worktree if missing locally."""
    local = ROOT_DIR / rel_subpath
    if local.is_dir() and any(local.iterdir()):
        return local
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            common_raw = proc.stdout.strip()
            common_path = Path(common_raw)
            if not common_path.is_absolute():
                common_path = (ROOT_DIR / common_path).resolve()
            main_root = common_path.parent
            cand = main_root / rel_subpath
            if cand.is_dir() and any(cand.iterdir()):
                return cand
    except OSError:
        pass
    return None


def _ensure_l7_meshes_link() -> Path | None:
    """Temporarily symlink L7 STL meshes if absent in this worktree; return created symlink path."""
    rel = "models/robotera/l7/meshes"
    local = ROOT_DIR / rel
    if local.exists():
        return None
    src = _find_main_repo_meshes_dir(rel)
    if src is None:
        raise FileNotFoundError(
            "L7 STL meshes not found in worktree or main git repo. "
            "Run scripts/fetch_assets.py or copy models/robotera/l7/meshes."
        )
    local.symlink_to(src)
    return local


def _proj_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = (float(v) for v in quat_wxyz)
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


def _quat_to_roll_pitch_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
    w, x, y, z = (float(v) for v in quat_wxyz)
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return math.degrees(roll), math.degrees(pitch)


def _run_single_rollout(
    *,
    model: Any,
    session: Any,
    in_name: str,
    meta: dict[str, Any],
    ref: dict[str, np.ndarray],
    qpos_idx: np.ndarray,
    dof_idx: np.ndarray,
    act_idx: np.ndarray,
    ctrl_lo: np.ndarray,
    ctrl_hi: np.ndarray,
    ctrl_abs_lim: np.ndarray,
    pelvis_bid: int,
    torso_bid: int,
    base_torso_mass: float,
    lfoot_bid: int,
    rfoot_bid: int,
    floor_gid: int,
    duration_sec: float,
    friction_mu: float = 0.90,
    payload_kg: float = 0.0,
    delay_ms: int = 0,
    push_force_n: float = 0.0,
    push_dir_deg: float = 90.0,
    push_time_sec: float = 2.0,
    push_duration_sec: float = 0.16,
    collect_fidelity: bool = False,
) -> dict[str, Any]:
    """Deterministic Full-STL MuJoCo rollout matching PolicyRunner + substep-exact latency."""
    import mujoco

    # Apply environment parameters cleanly
    sim_dt = float(model.opt.timestep)
    decim = max(1, int(meta.get("decimation") or 10))
    hz = 1.0 / (sim_dt * decim)
    control_dt = 1.0 / hz
    total_steps = max(1, int(round(duration_sec * hz)))

    model.opt.gravity[:] = (0.0, 0.0, -9.81)
    model.geom_friction[floor_gid, 0] = float(friction_mu)
    model.geom_priority[floor_gid] = 1
    model.body_mass[torso_bid] = base_torso_mass + float(payload_kg)
    mujoco.mj_setConst(model, mujoco.MjData(model))

    data = mujoco.MjData(model)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)

    default_dof = np.asarray(meta["default_dof_pos"], dtype=np.float64)
    kps = np.asarray(meta["kps"], dtype=np.float64)
    kds = np.asarray(meta["kds"], dtype=np.float64)
    action_scale = float(meta.get("action_scale", 0.35))
    ang_vel_scale = float(meta.get("ang_vel_scale", 0.25))
    dof_pos_scale = float(meta.get("dof_pos_scale", 1.0))
    dof_vel_scale = float(meta.get("dof_vel_scale", 0.05))
    clip_obs = float(meta.get("clip_obs", 18.0))
    clip_actions = float(meta.get("clip_actions", 10.0))
    tau_limit = float(meta.get("tau_limit", 350.0))
    cycle_time = float(meta.get("cycle_time", 7.16))

    data.qpos[qpos_idx] = default_dof
    data.qvel[:] = 0.0
    data.xfrc_applied[:, :] = 0.0
    mujoco.mj_forward(model, data)

    ref_q = ref["q_joints"]
    ref_vh = ref["v_heading"]
    ref_pz = ref["pelvis_z"]
    ref_lf = ref["lfoot_rel"]
    ref_rf = ref["rfoot_rel"]
    ref_qpos = ref["qpos"]
    t_cyc = max(1, ref_q.shape[0] - 1)

    n_act = len(qpos_idx)
    last_action = np.zeros(n_act, dtype=np.float32)

    # Substep-exact FIFO torque/command delay ring buffer (2 ms resolution at 500 Hz)
    delay_substeps = max(0, int(round((float(delay_ms) * 1e-3) / max(sim_dt, 1e-6))))
    tau_queue: deque[np.ndarray] = deque()

    # Push schedule in physics substeps
    push_rad = math.radians(float(push_dir_deg))
    push_vec = np.array([push_force_n * math.cos(push_rad), push_force_n * math.sin(push_rad), 0.0], dtype=np.float64)
    push_start_sub = int(round(push_time_sec / sim_dt))
    push_end_sub = push_start_sub + int(round(push_duration_sec / sim_dt))

    def _foot_sole_and_minz_fwd(bid: int) -> tuple[np.ndarray, float, np.ndarray]:
        R = data.xmat[bid].reshape(3, 3)
        pos = data.xpos[bid]
        sole = pos + R @ SOLE_LOCAL
        corners = pos[None, :] + (FOOT_CORNERS_LOCAL @ R.T)
        min_z = float(np.min(corners[:, 2]))
        fwd = R[:2, 0]
        fn = float(np.linalg.norm(fwd))
        fwd = fwd / fn if fn > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        return sole, min_z, fwd

    prev_lp, _, prev_lfwd = _foot_sole_and_minz_fwd(lfoot_bid)
    prev_rp, _, prev_rfwd = _foot_sole_and_minz_fwd(rfoot_bid)
    p0_xy = data.xpos[pelvis_bid, :2].copy()
    R0 = data.xmat[pelvis_bid].reshape(3, 3)
    fwd0 = R0[:2, 0]
    fn0 = float(np.linalg.norm(fwd0))
    fwd0 = fwd0 / fn0 if fn0 > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
    left0 = np.array([-fwd0[1], fwd0[0]], dtype=np.float64)

    lower_sq: list[float] = []
    upper_sq: list[float] = []
    pz_err_sq: list[float] = []
    tilts: list[float] = []
    zs: list[float] = []
    vel_errs: list[float] = []
    stance_slip_mm_s: list[float] = []
    z25_slip_mm_s: list[float] = []
    stance_twist_deg_s: list[float] = []
    torque_rms_list: list[float] = []
    sat_hits = 0
    sat_total = 0

    q_hist: list[np.ndarray] = []
    lat_hist: list[float] = []
    rf_z_hist: list[float] = []

    substep_count = 0
    survived = 0
    fell = False
    finite_ok = True
    def_f32 = default_dof.astype(np.float32)

    for k in range(total_steps):
        frame_idx = (substep_count // decim) % t_cyc
        k_fut = (frame_idx + LOOKAHEAD_STEPS) % t_cyc

        q_now_f = data.qpos[qpos_idx].astype(np.float32)
        dq_now_f = data.qvel[dof_idx].astype(np.float32)
        quat = data.qpos[3:7]
        omega = data.qvel[3:6].astype(np.float32) * ang_vel_scale
        proj_g = _proj_gravity(quat)
        q_rel = (q_now_f - def_f32) * dof_pos_scale
        dq_scaled = dq_now_f * dof_vel_scale
        err_now = ref_q[frame_idx] - q_now_f
        err_fut = ref_q[k_fut] - q_now_f
        pelvis_z = float(data.qpos[2])
        dz_ref = np.array([float(ref_pz[frame_idx]) - pelvis_z], dtype=np.float32)
        phase = (float(frame_idx) * control_dt) / cycle_time
        sc = np.array([math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)], dtype=np.float32)
        obs = np.concatenate(
            [
                omega,
                proj_g,
                q_rel,
                dq_scaled,
                last_action,
                err_now,
                err_fut,
                ref_vh[frame_idx],
                dz_ref,
                ref_lf[frame_idx],
                ref_rf[frame_idx],
                sc,
            ]
        )
        obs = np.where(np.isfinite(obs), obs, 0.0)
        obs = np.clip(obs, -clip_obs, clip_obs).astype(np.float32)

        raw_act = session.run(None, {in_name: obs[None, :]})[0]
        act = np.clip(np.asarray(raw_act, dtype=np.float32).reshape(-1)[:n_act], -clip_actions, clip_actions)
        last_action = act.copy()

        k_target = ((substep_count // decim) + 1) % t_cyc
        target_q = ref_q[k_target].astype(np.float64) + act.astype(np.float64) * action_scale

        for _sub in range(decim):
            data.xfrc_applied[:, :] = 0.0
            if push_force_n > 0.0 and push_start_sub <= substep_count < push_end_sub:
                data.xfrc_applied[pelvis_bid, :3] = push_vec

            q_cur = data.qpos[qpos_idx]
            dq_cur = data.qvel[dof_idx]
            tau_cmd = np.clip((target_q - q_cur) * kps - dq_cur * kds, -tau_limit, tau_limit)
            tau_cmd = np.clip(tau_cmd, ctrl_lo, ctrl_hi)

            if delay_substeps > 0:
                tau_queue.append(tau_cmd.copy())
                if len(tau_queue) > delay_substeps:
                    tau_apply = tau_queue.popleft()
                else:
                    tau_apply = np.zeros_like(tau_cmd)
            else:
                tau_apply = tau_cmd

            data.ctrl[act_idx] = tau_apply
            sat_hits += int(np.sum(np.abs(tau_apply) >= 0.98 * ctrl_abs_lim))
            sat_total += n_act

            mujoco.mj_step(model, data)
            substep_count += 1

        mujoco.mj_forward(model, data)

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            finite_ok = False
            fell = True
            break

        q_after = data.qpos[qpos_idx]
        idx = (k + 1) % t_cyc
        lower_sq.append(float(np.mean((q_after[:12] - ref_q[idx, :12]) ** 2)))
        upper_sq.append(float(np.mean((q_after[12:] - ref_q[idx, 12:]) ** 2)))

        roll_deg, pitch_deg = _quat_to_roll_pitch_deg(data.qpos[3:7])
        tilt = math.hypot(roll_deg, pitch_deg)
        base_z = float(data.xpos[pelvis_bid, 2])
        tilts.append(tilt)
        zs.append(base_z)
        pz_err_sq.append((base_z - float(ref_pz[idx])) ** 2)

        R = data.xmat[pelvis_bid].reshape(3, 3)
        fwd = R[:2, 0]
        fn = float(np.linalg.norm(fwd))
        fwd = fwd / fn if fn > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        left = np.array([-fwd[1], fwd[0]], dtype=np.float64)
        vf = float(np.dot(data.qvel[:2], fwd))
        vl = float(np.dot(data.qvel[:2], left))
        vel_errs.append(math.hypot(vf - float(ref_vh[idx, 0]), vl - float(ref_vh[idx, 1])))

        lp, l_minz, lfwd = _foot_sole_and_minz_fwd(lfoot_bid)
        rp, r_minz, rfwd = _foot_sole_and_minz_fwd(rfoot_bid)
        lv_mm = float(np.linalg.norm((lp[:2] - prev_lp[:2]) / control_dt)) * 1000.0
        rv_mm = float(np.linalg.norm((rp[:2] - prev_rp[:2]) / control_dt)) * 1000.0
        if l_minz < STANCE_Z_THRESH_M:
            stance_slip_mm_s.append(lv_mm)
            dot_l = float(np.clip(np.dot(lfwd, prev_lfwd), -1.0, 1.0))
            stance_twist_deg_s.append(math.degrees(math.acos(dot_l)) / control_dt)
        if r_minz < STANCE_Z_THRESH_M:
            stance_slip_mm_s.append(rv_mm)
            dot_r = float(np.clip(np.dot(rfwd, prev_rfwd), -1.0, 1.0))
            stance_twist_deg_s.append(math.degrees(math.acos(dot_r)) / control_dt)
        if lp[2] < 0.025:
            z25_slip_mm_s.append(lv_mm)
        if rp[2] < 0.025:
            z25_slip_mm_s.append(rv_mm)
        prev_lp, prev_rp = lp, rp
        prev_lfwd, prev_rfwd = lfwd, rfwd

        torque_rms_list.append(float(np.sqrt(np.mean(np.square(data.ctrl[act_idx])))))

        if collect_fidelity:
            q_hist.append(q_after.copy())
            lat_hist.append(float(np.dot(data.xpos[pelvis_bid, :2] - p0_xy, left0)))
            rf_z_hist.append(float(rp[2]))

        # Fall check aligned with PolicyRunner
        if base_z < 0.45 or abs(roll_deg) > 65.0 or abs(pitch_deg) > 65.0:
            fell = True
            break
        survived += 1

    survived_full = (not fell) and finite_ok and (survived == total_steps)
    out: dict[str, Any] = {
        "survived_full": bool(survived_full),
        "fell": bool(fell),
        "survived_sec": round(survived / hz, 3),
        "target_sec": round(duration_sec, 3),
        "completion_pct": round(100.0 * survived / total_steps, 2),
        "lower_joint_rmse_deg": round(math.degrees(math.sqrt(float(np.mean(lower_sq)))) if lower_sq else 99.0, 3),
        "upper_joint_rmse_deg": round(math.degrees(math.sqrt(float(np.mean(upper_sq)))) if upper_sq else 99.0, 3),
        "root_height_rmse_cm": round(math.sqrt(float(np.mean(pz_err_sq))) * 100.0 if pz_err_sq else 99.0, 3),
        "mean_tilt_deg": round(float(np.mean(tilts)) if tilts else 90.0, 3),
        "max_tilt_deg": round(float(np.max(tilts)) if tilts else 90.0, 3),
        "mean_vel_err_mps": round(float(np.mean(vel_errs)) if vel_errs else 9.9, 4),
        "stance_slip_mm_s": round(float(np.mean(stance_slip_mm_s)) if stance_slip_mm_s else 0.0, 2),
        "z25_slip_mm_s": round(float(np.mean(z25_slip_mm_s)) if z25_slip_mm_s else 0.0, 2),
        "sole_yaw_twist_deg_s": round(float(np.mean(stance_twist_deg_s)) if stance_twist_deg_s else 0.0, 2),
        "torque_rms_nm": round(float(np.mean(torque_rms_list)) if torque_rms_list else 0.0, 2),
        "torque_sat_pct": round(100.0 * sat_hits / max(1, sat_total), 3),
    }

    if collect_fidelity:
        skip = min(int(round(0.4 * hz)), max(0, len(q_hist) // 4))
        ref_skip = min(int(round(0.4 * hz)), max(0, ref_q.shape[0] // 4))
        if len(q_hist) > skip + 2:
            w0, x0, y0, z0 = (float(v) for v in ref_qpos[0, 3:7])
            rfwd0 = np.array([1.0 - 2.0 * (y0 * y0 + z0 * z0), 2.0 * (x0 * y0 + w0 * z0)], dtype=np.float64)
            rfwd0 /= max(float(np.linalg.norm(rfwd0)), 1e-6)
            rleft0 = np.array([-rfwd0[1], rfwd0[0]], dtype=np.float64)
            ref_lat = (ref_qpos[:, :2] - ref_qpos[0, :2]) @ rleft0
            ref_lat_travel = float(np.max(ref_lat) - np.min(ref_lat))
            ref_crouch = float(np.max(ref_pz[ref_skip:]) - np.min(ref_pz[ref_skip:]))
            ref_lift = float(np.max(ref_rf[ref_skip:, 2]))

            q_arr = np.asarray(q_hist[skip:], dtype=np.float64)
            lat_arr = np.asarray(lat_hist[skip:], dtype=np.float64)
            z_arr = np.asarray(zs[skip:], dtype=np.float64)
            rf_arr = np.asarray(rf_z_hist[skip:], dtype=np.float64)
            lower_ratios, upper_ratios = [], []
            for j in range(q_arr.shape[1]):
                r_span = float(np.max(ref_q[ref_skip:, j]) - np.min(ref_q[ref_skip:, j]))
                if r_span < 0.08:
                    continue
                a_span = float(np.max(q_arr[:, j]) - np.min(q_arr[:, j]))
                ratio = min(100.0, 100.0 * a_span / r_span)
                if j < 12:
                    lower_ratios.append(ratio)
                else:
                    upper_ratios.append(ratio)
            out["fidelity"] = {
                "lower_span_ratio_pct": round(float(np.mean(lower_ratios)) if lower_ratios else 0.0, 2),
                "upper_span_ratio_pct": round(float(np.mean(upper_ratios)) if upper_ratios else 0.0, 2),
                "lat_travel_ratio_pct": round(100.0 * float(np.max(lat_arr) - np.min(lat_arr)) / max(ref_lat_travel, 1e-4), 2),
                "crouch_ratio_pct": round(100.0 * float(np.max(z_arr) - np.min(z_arr)) / max(ref_crouch, 1e-4), 2),
                "foot_lift_ratio_pct": round(100.0 * max(0.0, float(np.max(rf_arr))) / max(ref_lift, 1e-4), 2),
            }
        else:
            out["fidelity"] = {
                "lower_span_ratio_pct": 0.0,
                "upper_span_ratio_pct": 0.0,
                "lat_travel_ratio_pct": 0.0,
                "crouch_ratio_pct": 0.0,
                "foot_lift_ratio_pct": 0.0,
            }
    return out


def _evaluate_one_policy(task: tuple[str, int, str, str, str]) -> dict[str, Any]:
    """Worker evaluating one (condition_id, seed) policy across the complete Sim2Sim suite."""
    import mujoco
    import onnxruntime as ort

    cond_id, seed, policy_dir_str, xml_str, ref_str = task
    policy_dir = Path(policy_dir_str)
    onnx_path = policy_dir / "policy.onnx"
    meta_path = policy_dir / "policy_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    ref_npz = np.load(ref_str)
    ref = {k: np.asarray(ref_npz[k], dtype=np.float32) for k in ("q_joints", "v_heading", "pelvis_z", "lfoot_rel", "rfoot_rel", "qpos")}

    model = mujoco.MjModel.from_xml_path(xml_str)
    model.opt.timestep = float(meta.get("sim_dt", 0.002))

    jnames = list(meta["joint_names"])
    qpos_idx = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in jnames], dtype=int)
    dof_idx = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in jnames], dtype=int)
    act_idx = np.array([int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)) for jn in jnames], dtype=int)
    ctrl_lo = np.asarray(model.actuator_ctrlrange[act_idx, 0], dtype=np.float64)
    ctrl_hi = np.asarray(model.actuator_ctrlrange[act_idx, 1], dtype=np.float64)
    ctrl_abs_lim = np.maximum(np.maximum(np.abs(ctrl_lo), np.abs(ctrl_hi)), 1.0)

    pelvis_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))
    torso_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"))
    base_torso_mass = float(model.body_mass[torso_bid])
    lfoot_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    rfoot_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))
    floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name

    common_kw = dict(
        model=model,
        session=session,
        in_name=in_name,
        meta=meta,
        ref=ref,
        qpos_idx=qpos_idx,
        dof_idx=dof_idx,
        act_idx=act_idx,
        ctrl_lo=ctrl_lo,
        ctrl_hi=ctrl_hi,
        ctrl_abs_lim=ctrl_abs_lim,
        pelvis_bid=pelvis_bid,
        torso_bid=torso_bid,
        base_torso_mass=base_torso_mass,
        lfoot_bid=lfoot_bid,
        rfoot_bid=rfoot_bid,
        floor_gid=floor_gid,
    )

    t0 = time.perf_counter()
    # 1. Nominal Full-STL Transfer (1 cycle = 7.16s, 2 cycles = 14.32s)
    nom_1c = _run_single_rollout(duration_sec=7.16, friction_mu=0.90, payload_kg=0.0, delay_ms=0, collect_fidelity=True, **common_kw)
    nom_2c = _run_single_rollout(duration_sec=14.32, friction_mu=0.90, payload_kg=0.0, delay_ms=0, collect_fidelity=False, **common_kw)

    # 2. 2D OOD Friction x Payload Grid (24 cells)
    grid_rows: list[dict[str, Any]] = []
    for mu in FRICTION_GRID:
        for pkg in PAYLOAD_GRID_KG:
            res = _run_single_rollout(duration_sec=7.16, friction_mu=mu, payload_kg=pkg, delay_ms=0, **common_kw)
            grid_rows.append({"mu": mu, "payload_kg": pkg, **res})

    # 3. Actuation Latency Sweep (0, 10, 20, 30, 40 ms)
    delay_rows: list[dict[str, Any]] = []
    for dms in DELAY_SWEEP_MS:
        res = _run_single_rollout(duration_sec=7.16, friction_mu=0.90, payload_kg=0.0, delay_ms=dms, **common_kw)
        delay_rows.append({"delay_ms": dms, **res})

    # 4. Omnidirectional Push Impulse Sweep (60..180N x 4 dirs)
    push_rows: list[dict[str, Any]] = []
    max_omni_push_n = 0.0
    for fn in PUSH_FORCES_N:
        dir_ok = []
        for deg in PUSH_DIRS_DEG:
            res = _run_single_rollout(
                duration_sec=7.16, friction_mu=0.90, payload_kg=0.0, delay_ms=0,
                push_force_n=fn, push_dir_deg=deg, **common_kw,
            )
            push_rows.append({"force_n": fn, "dir_deg": deg, **res})
            dir_ok.append(res["survived_full"])
        if all(dir_ok):
            max_omni_push_n = fn

    # Load corresponding training learning curve if downloaded
    rid = f"{cond_id}_seed{seed}"
    curve_file = CURVES_DIR / f"{rid}_metrics_history.json"
    learning_curve: list[dict[str, Any]] = []
    train_elapsed_sec = float(meta.get("train_elapsed_sec", 0.0))
    if curve_file.is_file():
        curve_obj = json.loads(curve_file.read_text(encoding="utf-8"))
        learning_curve = list(curve_obj.get("history", []))
        train_elapsed_sec = float(curve_obj.get("elapsed_sec", train_elapsed_sec))

    return {
        "run_id": rid,
        "condition_id": cond_id,
        "seed": int(seed),
        "onnx_verify_max_diff": meta.get("onnx_verify_max_diff"),
        "best_checkpoint_iter": meta.get("best_checkpoint_iter"),
        "train_iterations": meta.get("train_iterations"),
        "train_num_envs": meta.get("train_num_envs"),
        "train_total_steps": meta.get("train_total_steps"),
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "eval_elapsed_sec": round(time.perf_counter() - t0, 2),
        "ablation_meta": {
            k: v for k, v in (meta.get("ablation") or {}).items()
            if k in ("run_id", "condition_id", "condition_label", "seed", "condim", "nominal_mu", "gpu", "wall_clock_sec")
        },
        "reward_config": meta.get("reward_config", {}),
        "nominal_1cycle": nom_1c,
        "nominal_2cycle": nom_2c,
        "friction_payload_grid": grid_rows,
        "latency_sweep": delay_rows,
        "push_sweep": push_rows,
        "max_omnidir_push_n": max_omni_push_n,
        "learning_curve": learning_curve,
    }


def _stat_block(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(n) if n > 0 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_half": round(ci95, 4),
        "ci95_lo": round(mean - ci95, 4),
        "ci95_hi": round(mean + ci95, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _aggregate_results(run_records: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in CONDITIONS}
    for r in run_records:
        by_cond[r["condition_id"]].append(r)

    scalar_keys = (
        "stance_slip_mm_s",
        "z25_slip_mm_s",
        "sole_yaw_twist_deg_s",
        "lower_joint_rmse_deg",
        "upper_joint_rmse_deg",
        "root_height_rmse_cm",
        "mean_tilt_deg",
        "max_tilt_deg",
        "mean_vel_err_mps",
        "torque_rms_nm",
        "torque_sat_pct",
        "completion_pct",
    )

    agg: dict[str, Any] = {}
    for cid in CONDITIONS:
        recs = sorted(by_cond[cid], key=lambda x: x["seed"])
        nom1 = {k: _stat_block([r["nominal_1cycle"][k] for r in recs]) for k in scalar_keys}
        nom1["survival_rate_pct"] = _stat_block([100.0 if r["nominal_1cycle"]["survived_full"] else 0.0 for r in recs])
        nom2 = {k: _stat_block([r["nominal_2cycle"][k] for r in recs]) for k in scalar_keys}
        nom2["survival_rate_pct"] = _stat_block([100.0 if r["nominal_2cycle"]["survived_full"] else 0.0 for r in recs])

        # Grid summary per seed -> condition stats
        grid_surv_rates = [100.0 * sum(1 for row in r["friction_payload_grid"] if row["survived_full"]) / len(r["friction_payload_grid"]) for r in recs]
        grid_mean_slips = [float(np.mean([row["stance_slip_mm_s"] for row in r["friction_payload_grid"] if row["survived_full"]])) if any(row["survived_full"] for row in r["friction_payload_grid"]) else float("nan") for r in recs]
        grid_cells: dict[str, Any] = {}
        for mu in FRICTION_GRID:
            for pkg in PAYLOAD_GRID_KG:
                cell_rows = [
                    next(row for row in r["friction_payload_grid"] if abs(row["mu"] - mu) < 1e-6 and abs(row["payload_kg"] - pkg) < 1e-6)
                    for r in recs
                ]
                ckey = f"mu_{mu:.2f}_kg_{pkg:.0f}"
                grid_cells[ckey] = {
                    "mu": mu,
                    "payload_kg": pkg,
                    "survival_rate_pct": _stat_block([100.0 if cr["survived_full"] else 0.0 for cr in cell_rows]),
                    "stance_slip_mm_s": _stat_block([cr["stance_slip_mm_s"] for cr in cell_rows]),
                    "lower_joint_rmse_deg": _stat_block([cr["lower_joint_rmse_deg"] for cr in cell_rows]),
                }

        # Latency summary
        lat_summary: dict[str, Any] = {}
        for dms in DELAY_SWEEP_MS:
            drows = [next(row for row in r["latency_sweep"] if row["delay_ms"] == dms) for r in recs]
            lat_summary[str(dms)] = {
                "delay_ms": dms,
                "survival_rate_pct": _stat_block([100.0 if dr["survived_full"] else 0.0 for dr in drows]),
                "stance_slip_mm_s": _stat_block([dr["stance_slip_mm_s"] for dr in drows]),
                "lower_joint_rmse_deg": _stat_block([dr["lower_joint_rmse_deg"] for dr in drows]),
                "completion_pct": _stat_block([dr["completion_pct"] for dr in drows]),
            }

        # Push summary
        push_summary: dict[str, Any] = {}
        for fn in PUSH_FORCES_N:
            all_dir_surv = [
                100.0 * sum(1 for row in r["push_sweep"] if abs(row["force_n"] - fn) < 1e-6 and row["survived_full"]) / len(PUSH_DIRS_DEG)
                for r in recs
            ]
            push_summary[f"{int(fn)}N"] = {
                "force_n": fn,
                "omnidir_survival_rate_pct": _stat_block(all_dir_surv),
            }

        agg[cid] = {
            "n_seeds": len(recs),
            "nominal_1cycle": nom1,
            "nominal_2cycle": nom2,
            "grid_overall_survival_pct": _stat_block(grid_surv_rates),
            "grid_cells": grid_cells,
            "latency_sweep": lat_summary,
            "push_sweep": push_summary,
            "max_omnidir_push_n": _stat_block([r["max_omnidir_push_n"] for r in recs]),
            "mean_train_elapsed_sec": _stat_block([r["train_elapsed_sec"] for r in recs]),
            "grid_survived_mean_slip_mm_s": _stat_block([v for v in grid_mean_slips if math.isfinite(v)]) if any(math.isfinite(v) for v in grid_mean_slips) else None,
        }

    # Relative improvement (%) vs C0_condim3_baseline
    rel_vs_c0: dict[str, Any] = {}
    c0 = agg["C0_condim3_baseline"]
    for cid in CONDITIONS[1:]:
        cur = agg[cid]
        deltas: dict[str, float] = {}
        for key in ("stance_slip_mm_s", "sole_yaw_twist_deg_s", "lower_joint_rmse_deg", "upper_joint_rmse_deg", "root_height_rmse_cm", "torque_rms_nm"):
            b = c0["nominal_1cycle"][key]["mean"]
            v = cur["nominal_1cycle"][key]["mean"]
            deltas[f"nom1_{key}_delta_pct"] = round(100.0 * (v - b) / max(abs(b), 1e-6), 2)
        b_grid = c0["grid_overall_survival_pct"]["mean"]
        v_grid = cur["grid_overall_survival_pct"]["mean"]
        deltas["grid_survival_pp_delta"] = round(v_grid - b_grid, 2)
        rel_vs_c0[cid] = deltas

    return agg, rel_vs_c0


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate 12 Track C ablation policies on Full-STL CPU MuJoCo")
    p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "track_c_contact_ablation_12runs.json")
    args = p.parse_args()

    created_link = _ensure_l7_meshes_link()
    t_all0 = time.perf_counter()
    try:
        tasks: list[tuple[str, int, str, str, str]] = []
        for cid in CONDITIONS:
            for seed in SEEDS:
                pdir = CKPT_DIR / f"{cid}_seed{seed}"
                if not (pdir / "policy.onnx").is_file() or not (pdir / "policy_meta.json").is_file():
                    raise FileNotFoundError(f"Missing checkpoint bundle: {pdir}")
                tasks.append((cid, seed, str(pdir), str(L7_XML), str(REF_NPZ)))

        print(f"[Eval] Running Full-STL CPU MuJoCo 4.x suite on {len(tasks)} policies (workers={args.workers})...", flush=True)
        run_records: list[dict[str, Any]] = []
        if args.workers <= 1:
            for t in tasks:
                rec = _evaluate_one_policy(t)
                run_records.append(rec)
                print(
                    f"  done {rec['run_id']}: 1c_surv={rec['nominal_1cycle']['survived_full']} "
                    f"slip={rec['nominal_1cycle']['stance_slip_mm_s']:.1f}mm/s "
                    f"lowRMSE={rec['nominal_1cycle']['lower_joint_rmse_deg']:.2f}deg "
                    f"grid={sum(1 for r in rec['friction_payload_grid'] if r['survived_full'])}/24 "
                    f"({rec['eval_elapsed_sec']:.1f}s)",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_evaluate_one_policy, t): f"{t[0]}_seed{t[1]}" for t in tasks}
                for fut in as_completed(futs):
                    rec = fut.result()
                    run_records.append(rec)
                    print(
                        f"  done {rec['run_id']}: 1c_surv={rec['nominal_1cycle']['survived_full']} "
                        f"slip={rec['nominal_1cycle']['stance_slip_mm_s']:.1f}mm/s "
                        f"lowRMSE={rec['nominal_1cycle']['lower_joint_rmse_deg']:.2f}deg "
                        f"grid={sum(1 for r in rec['friction_payload_grid'] if r['survived_full'])}/24 "
                        f"({rec['eval_elapsed_sec']:.1f}s)",
                        flush=True,
                    )

        run_records.sort(key=lambda r: (CONDITIONS.index(r["condition_id"]), r["seed"]))
        agg, rel_vs_c0 = _aggregate_results(run_records)

        import mujoco
        import onnxruntime as ort

        payload = {
            "benchmark": "track_c_contact_ablation_12runs",
            "model_id": "robotera_l7",
            "eval_xml": "models/robotera/l7/l7_29dof_neck_fixed.xml",
            "ref_motion": "rl_lab/assets/shanshenbu_ref.npz",
            "mujoco_version": mujoco.__version__,
            "onnxruntime_version": ort.__version__,
            "conditions": list(CONDITIONS),
            "seeds": list(SEEDS),
            "n_total_runs": len(run_records),
            "eval_matrix": {
                "nominal_durations_sec": [7.16, 14.32],
                "friction_grid": list(FRICTION_GRID),
                "payload_grid_kg": list(PAYLOAD_GRID_KG),
                "grid_rollouts_total": len(run_records) * len(FRICTION_GRID) * len(PAYLOAD_GRID_KG),
                "delay_sweep_ms": list(DELAY_SWEEP_MS),
                "delay_rollouts_total": len(run_records) * len(DELAY_SWEEP_MS),
                "push_forces_n": list(PUSH_FORCES_N),
                "push_dirs_deg": list(PUSH_DIRS_DEG),
                "push_rollouts_total": len(run_records) * len(PUSH_FORCES_N) * len(PUSH_DIRS_DEG),
            },
            "eval_wall_clock_sec": round(time.perf_counter() - t_all0, 2),
            "aggregated_by_condition": agg,
            "relative_improvement_vs_c0": rel_vs_c0,
            "runs": run_records,
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[Done] Wrote {args.out} in {payload['eval_wall_clock_sec']:.1f}s", flush=True)
        for cid in CONDITIONS:
            c = agg[cid]
            print(
                f"  {cid:24s} | surv1c={c['nominal_1cycle']['survival_rate_pct']['mean']:5.1f}% "
                f"| slip={c['nominal_1cycle']['stance_slip_mm_s']['mean']:6.1f}±{c['nominal_1cycle']['stance_slip_mm_s']['std']:4.1f} mm/s "
                f"| twist={c['nominal_1cycle']['sole_yaw_twist_deg_s']['mean']:5.1f}±{c['nominal_1cycle']['sole_yaw_twist_deg_s']['std']:4.1f} deg/s "
                f"| lowRMSE={c['nominal_1cycle']['lower_joint_rmse_deg']['mean']:5.2f}±{c['nominal_1cycle']['lower_joint_rmse_deg']['std']:4.2f} deg "
                f"| grid={c['grid_overall_survival_pct']['mean']:5.1f}±{c['grid_overall_survival_pct']['std']:4.1f}%",
                flush=True,
            )
    finally:
        if created_link is not None and created_link.is_symlink():
            created_link.unlink()


if __name__ == "__main__":
    main()
