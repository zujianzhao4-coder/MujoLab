#!/usr/bin/env python3
"""Procedural physically grounded 29-DoF RL skill reference generator for Robotera L7.

Generates smooth, periodic, CoM-balanced 50 Hz DeepMimic reference packs compatible with
``rl_lab/train_l7_mimic.py`` and ``studio/policy/runner.py``:
  1. ``kungfu_kick_ref.npz``  — Martial-arts guard + single-leg right high front kick + left angled kick
  2. ``athletic_jump_ref.npz`` — Deep countermovement squat + ballistic two-foot vertical jump + soft landing + V-raise
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from rl_lab.prepare_mimic_ref import SOLE_LOCAL, prepare_reference

ROOT_DIR = Path(__file__).resolve().parent.parent
XML_PATH = ROOT_DIR / "rl_lab" / "assets" / "l7_mjx.xml"
ASSETS_DIR = ROOT_DIR / "rl_lab" / "assets"

JOINT_NAMES: tuple[str, ...] = (
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_arm_yaw_joint",
    "left_elbow_pitch_joint",
    "left_elbow_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_arm_yaw_joint",
    "right_elbow_pitch_joint",
    "right_elbow_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
)
JIDX = {name: i for i, name in enumerate(JOINT_NAMES)}


def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _pose(vals: dict[str, float]) -> np.ndarray:
    q = np.zeros(29, dtype=np.float64)
    for k, v in vals.items():
        q[JIDX[k]] = float(v)
    return q


def _interp_keyframes(
    times: Sequence[float],
    values: Sequence[np.ndarray],
    t_grid: np.ndarray,
) -> np.ndarray:
    out = np.zeros((len(t_grid), len(values[0])), dtype=np.float64)
    for i, t in enumerate(t_grid):
        if t <= times[0]:
            out[i] = values[0]
            continue
        if t >= times[-1]:
            out[i] = values[-1]
            continue
        for seg in range(len(times) - 1):
            t0, t1 = times[seg], times[seg + 1]
            if t0 <= t <= t1:
                w = _smootherstep((t - t0) / max(t1 - t0, 1e-6))
                out[i] = (1.0 - w) * values[seg] + w * values[seg + 1]
                break
    return out


def _sole_pos(d: mujoco.MjData, bid: int) -> np.ndarray:
    return d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ SOLE_LOCAL


def _ground_and_balance_qpos(
    m: mujoco.MjModel,
    q_joints_seq: np.ndarray,
    rpy_seq: np.ndarray,
    *,
    stance_mode: Sequence[str],
    air_dz: np.ndarray | None = None,
    com_x_offset: np.ndarray | None = None,
) -> np.ndarray:
    """Solve pelvis XYZ each frame so stance sole(s) sit cleanly at z=0.002m and CoM tracks support."""
    d = mujoco.MjData(m)
    lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    # Clamp joint angles strictly inside 95% of XML limits
    lo = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)][0] for n in JOINT_NAMES])
    hi = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)][1] for n in JOINT_NAMES])
    margin = 0.03 * (hi - lo)
    q_clamped = np.clip(q_joints_seq, lo + margin, hi - margin)

    T = len(q_clamped)
    qpos = np.zeros((T, m.nq), dtype=np.float64)

    # First pass: compute grounded pelvis XYZ for each frame
    raw_pelvis_xy = np.zeros((T, 2), dtype=np.float64)
    raw_pelvis_z = np.zeros(T, dtype=np.float64)

    for t in range(T):
        d.qpos[:] = 0.0
        d.qpos[2] = 0.92
        d.qpos[3:7] = _quat_from_rpy(rpy_seq[t, 0], rpy_seq[t, 1], rpy_seq[t, 2])
        d.qpos[7:] = q_clamped[t]
        mujoco.mj_forward(m, d)

        lp = _sole_pos(d, lb)
        rp = _sole_pos(d, rb)
        com = d.subtree_com[1].copy()
        mode = stance_mode[t]

        if mode == "left":
            anchor = lp
            target_xy = np.array([0.0394, +0.105], dtype=np.float64)
            z_ground = lp[2]
        elif mode == "right":
            anchor = rp
            target_xy = np.array([0.0394, -0.105], dtype=np.float64)
            z_ground = rp[2]
        elif mode == "air":
            anchor = 0.5 * (lp + rp)
            target_xy = np.array([0.0394, 0.0], dtype=np.float64)
            z_ground = min(lp[2], rp[2])
        else:  # "both"
            anchor = 0.5 * (lp + rp)
            target_xy = np.array([0.0394, 0.0], dtype=np.float64)
            z_ground = min(lp[2], rp[2])

        # Pin stance foot(s) cleanly at target_xy while keeping CoM centered over support
        d_pelvis_xy = target_xy - anchor[:2]
        if mode in ("left", "right"):
            # Slightly bias pelvis so CoM sits directly over the planted stance foot
            com_after = com[:2] + d_pelvis_xy
            support_err = target_xy - com_after
            d_pelvis_xy += 0.55 * support_err
        if com_x_offset is not None:
            d_pelvis_xy[0] += float(com_x_offset[t])

        extra_z = float(air_dz[t]) if air_dz is not None else 0.0
        raw_pelvis_xy[t] = d.qpos[:2] + d_pelvis_xy
        raw_pelvis_z[t] = d.qpos[2] + (0.002 - z_ground) + extra_z

    # Gentle zero-phase periodic smoothing on pelvis XY so transitions between double/single stance are silky smooth
    kernel = np.array([0.05, 0.12, 0.20, 0.26, 0.20, 0.12, 0.05], dtype=np.float64)
    pad = len(kernel) // 2
    for axis in range(2):
        ext = np.concatenate([raw_pelvis_xy[-pad:, axis], raw_pelvis_xy[:, axis], raw_pelvis_xy[:pad, axis]])
        raw_pelvis_xy[:, axis] = np.convolve(ext, kernel, mode="valid")

    # Enforce true ballistic pelvis Z parabola across contiguous "air" segments (free-fall under g=9.81)
    air_idx = [i for i, mode in enumerate(stance_mode) if mode == "air"]
    if air_idx and air_dz is not None:
        i0 = max(0, air_idx[0] - 1)
        i1 = min(T - 1, air_idx[-1] + 1)
        z0 = raw_pelvis_z[i0]
        z1 = raw_pelvis_z[i1]
        span = max(1, i1 - i0)
        for i in air_idx:
            frac = (i - i0) / span
            raw_pelvis_z[i] = (1.0 - frac) * z0 + frac * z1 + float(air_dz[i])

    for t in range(T):
        qpos[t, :2] = raw_pelvis_xy[t]
        qpos[t, 2] = raw_pelvis_z[t]
        qpos[t, 3:7] = _quat_from_rpy(rpy_seq[t, 0], rpy_seq[t, 1], rpy_seq[t, 2])
        qpos[t, 7:] = q_clamped[t]

        # Final exact floor safety guard: never let either sole penetrate below z=0.001m
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        min_z = min(float(_sole_pos(d, lb)[2]), float(_sole_pos(d, rb)[2]))
        if min_z < 0.0015 and stance_mode[t] != "air":
            qpos[t, 2] += (0.002 - min_z)

    return qpos


def build_kungfu_kick_ref(out_npz: Path, fps: float = 50.0) -> dict[str, float]:
    """29-DoF Martial-Arts Double Kick Combo: guard -> right high front kick -> left snap/side kick -> guard."""
    m = mujoco.MjModel.from_xml_path(str(XML_PATH))
    duration = 6.0
    T = int(round(duration * fps)) + 1
    t_grid = np.linspace(0.0, duration, T)

    guard = _pose({
        "left_hip_pitch_joint": -0.14, "left_knee_joint": 0.28, "left_ankle_pitch_joint": -0.14,
        "right_hip_pitch_joint": -0.14, "right_knee_joint": 0.28, "right_ankle_pitch_joint": -0.14,
        "waist_pitch_joint": 0.04,
        "left_shoulder_pitch_joint": -0.78, "left_shoulder_roll_joint": 0.18, "left_arm_yaw_joint": -0.25,
        "left_elbow_pitch_joint": -1.35,
        "right_shoulder_pitch_joint": -0.78, "right_shoulder_roll_joint": -0.18, "right_arm_yaw_joint": 0.25,
        "right_elbow_pitch_joint": -1.35,
    })

    # Shift weight cleanly over left foot (left ankle/hip roll keeps left sole flat)
    shift_left = _pose({
        "left_hip_roll_joint": -0.05, "left_hip_pitch_joint": -0.16, "left_knee_joint": 0.30,
        "left_ankle_pitch_joint": -0.14, "left_ankle_roll_joint": 0.05,
        "right_hip_roll_joint": -0.06, "right_hip_pitch_joint": -0.24, "right_knee_joint": 0.42,
        "right_ankle_pitch_joint": -0.16,
        "waist_yaw_joint": -0.12, "waist_roll_joint": -0.06, "waist_pitch_joint": 0.04,
        "left_shoulder_pitch_joint": -0.88, "left_shoulder_roll_joint": 0.26, "left_elbow_pitch_joint": -1.40,
        "right_shoulder_pitch_joint": -0.68, "right_shoulder_roll_joint": -0.22, "right_elbow_pitch_joint": -1.30,
    })

    # Right knee chamber (high tucked knee, flat left foot)
    r_chamber = _pose({
        "left_hip_roll_joint": -0.04, "left_hip_pitch_joint": -0.10, "left_knee_joint": 0.18,
        "left_ankle_pitch_joint": -0.08, "left_ankle_roll_joint": 0.04,
        "right_hip_roll_joint": -0.05, "right_hip_pitch_joint": -1.05, "right_knee_joint": 0.68,
        "right_ankle_pitch_joint": 0.25,
        "waist_yaw_joint": -0.18, "waist_roll_joint": -0.08, "waist_pitch_joint": 0.02,
        "left_shoulder_pitch_joint": -0.95, "left_shoulder_roll_joint": 0.42, "left_elbow_pitch_joint": -1.25,
        "right_shoulder_pitch_joint": -0.60, "right_shoulder_roll_joint": -0.35, "right_elbow_pitch_joint": -1.35,
    })

    # Right high front snap kick! (foot snaps up to ~0.62m!)
    r_kick = _pose({
        "left_hip_roll_joint": -0.04, "left_hip_pitch_joint": -0.06, "left_knee_joint": 0.12,
        "left_ankle_pitch_joint": -0.06, "left_ankle_roll_joint": 0.04,
        "right_hip_roll_joint": -0.04, "right_hip_pitch_joint": -1.24, "right_knee_joint": -0.35,
        "right_ankle_pitch_joint": 0.20,
        "waist_yaw_joint": -0.22, "waist_roll_joint": -0.09, "waist_pitch_joint": -0.05,
        "left_shoulder_pitch_joint": -1.05, "left_shoulder_roll_joint": 0.52, "left_elbow_pitch_joint": -1.15,
        "right_shoulder_pitch_joint": -0.45, "right_shoulder_roll_joint": -0.45, "right_elbow_pitch_joint": -1.30,
    })

    # Shift weight cleanly over right foot
    shift_right = _pose({
        "right_hip_roll_joint": 0.05, "right_hip_pitch_joint": -0.16, "right_knee_joint": 0.30,
        "right_ankle_pitch_joint": -0.14, "right_ankle_roll_joint": -0.05,
        "left_hip_roll_joint": 0.06, "left_hip_pitch_joint": -0.24, "left_knee_joint": 0.42,
        "left_ankle_pitch_joint": -0.16,
        "waist_yaw_joint": 0.12, "waist_roll_joint": 0.06, "waist_pitch_joint": 0.04,
        "right_shoulder_pitch_joint": -0.88, "right_shoulder_roll_joint": -0.26, "right_elbow_pitch_joint": -1.40,
        "left_shoulder_pitch_joint": -0.68, "left_shoulder_roll_joint": 0.22, "left_elbow_pitch_joint": -1.30,
    })

    # Left knee chamber
    l_chamber = _pose({
        "right_hip_roll_joint": 0.04, "right_hip_pitch_joint": -0.10, "right_knee_joint": 0.18,
        "right_ankle_pitch_joint": -0.08, "right_ankle_roll_joint": -0.04,
        "left_hip_roll_joint": 0.18, "left_hip_yaw_joint": 0.14, "left_hip_pitch_joint": -0.96,
        "left_knee_joint": 0.65, "left_ankle_pitch_joint": 0.22,
        "waist_yaw_joint": 0.20, "waist_roll_joint": 0.08, "waist_pitch_joint": 0.02,
        "right_shoulder_pitch_joint": -0.95, "right_shoulder_roll_joint": -0.45, "right_elbow_pitch_joint": -1.20,
        "left_shoulder_pitch_joint": -0.58, "left_shoulder_roll_joint": 0.38, "left_elbow_pitch_joint": -1.35,
    })

    # Left angled martial-arts snap/side kick!
    l_kick = _pose({
        "right_hip_roll_joint": 0.04, "right_hip_pitch_joint": -0.06, "right_knee_joint": 0.12,
        "right_ankle_pitch_joint": -0.06, "right_ankle_roll_joint": -0.04,
        "left_hip_roll_joint": 0.34, "left_hip_yaw_joint": 0.22, "left_hip_pitch_joint": -1.14,
        "left_knee_joint": -0.32, "left_ankle_pitch_joint": 0.18,
        "waist_yaw_joint": 0.26, "waist_roll_joint": 0.10, "waist_pitch_joint": -0.04,
        "right_shoulder_pitch_joint": -1.08, "right_shoulder_roll_joint": -0.58, "right_elbow_pitch_joint": -1.10,
        "left_shoulder_pitch_joint": -0.45, "left_shoulder_roll_joint": 0.48, "left_elbow_pitch_joint": -1.25,
    })

    kf_t = [0.0, 0.55, 1.15, 1.55, 1.95, 2.35, 2.85, 3.15, 3.75, 4.15, 4.55, 4.95, 5.45, 6.00]
    kf_q = [guard, guard, shift_left, r_chamber, r_kick, r_chamber, guard, guard, shift_right, l_chamber, l_kick, l_chamber, guard, guard]
    kf_rpy = [
        np.array([0.00, 0.02, 0.00]),
        np.array([0.00, 0.02, 0.00]),
        np.array([-0.03, 0.02, 0.00]),
        np.array([-0.04, -0.02, 0.00]),
        np.array([-0.05, -0.08, 0.00]),  # subtle counter-lean during right high kick
        np.array([-0.04, -0.02, 0.00]),
        np.array([0.00, 0.02, 0.00]),
        np.array([0.00, 0.02, 0.00]),
        np.array([+0.03, 0.02, 0.00]),
        np.array([+0.04, -0.02, 0.00]),
        np.array([+0.06, -0.06, 0.00]),  # subtle counter-lean during left angled kick
        np.array([+0.04, -0.02, 0.00]),
        np.array([0.00, 0.02, 0.00]),
        np.array([0.00, 0.02, 0.00]),
    ]

    q_seq = _interp_keyframes(kf_t, kf_q, t_grid)
    rpy_seq = _interp_keyframes(kf_t, kf_rpy, t_grid)
    stance_mode = []
    for t in t_grid:
        if 1.10 <= t <= 2.45:
            stance_mode.append("left")
        elif 3.70 <= t <= 5.05:
            stance_mode.append("right")
        else:
            stance_mode.append("both")

    qpos = _ground_and_balance_qpos(m, q_seq, rpy_seq, stance_mode=stance_mode)
    tmp_raw = out_npz.with_suffix(".raw.npz")
    np.savez_compressed(tmp_raw, qpos=qpos.astype(np.float32), fps=np.array([fps], dtype=np.float32))
    prepare_reference(tmp_raw, XML_PATH, out_npz, target_hz=fps)
    tmp_raw.unlink(missing_ok=True)

    pack = np.load(out_npz)
    return {
        "frames": float(len(pack["qpos"])),
        "duration_s": float(pack["duration"][0]),
        "max_rfoot_z": float(np.max(pack["rfoot_rel"][:, 2])),
        "max_lfoot_z": float(np.max(pack["lfoot_rel"][:, 2])),
        "min_pelvis_z": float(np.min(pack["pelvis_z"])),
        "max_pelvis_z": float(np.max(pack["pelvis_z"])),
        "max_dq": float(np.max(np.abs(pack["dq_joints"]))),
    }


def build_athletic_jump_ref(out_npz: Path, fps: float = 50.0) -> dict[str, float]:
    """29-DoF Deep Countermovement Squat -> Ballistic Vertical Jump -> Soft Landing -> V-Raise."""
    m = mujoco.MjModel.from_xml_path(str(XML_PATH))
    duration = 4.8
    T = int(round(duration * fps)) + 1
    t_grid = np.linspace(0.0, duration, T)

    ready = _pose({
        "left_hip_pitch_joint": -0.14, "left_knee_joint": 0.28, "left_ankle_pitch_joint": -0.14,
        "right_hip_pitch_joint": -0.14, "right_knee_joint": 0.28, "right_ankle_pitch_joint": -0.14,
        "left_shoulder_pitch_joint": -0.22, "left_shoulder_roll_joint": 0.14, "left_elbow_pitch_joint": -0.55,
        "right_shoulder_pitch_joint": -0.22, "right_shoulder_roll_joint": -0.14, "right_elbow_pitch_joint": -0.55,
    })

    # Deep balanced squat (arms loaded behind)
    deep_squat = _pose({
        "left_hip_pitch_joint": -0.68, "left_knee_joint": 0.96, "left_ankle_pitch_joint": -0.40,
        "right_hip_pitch_joint": -0.68, "right_knee_joint": 0.96, "right_ankle_pitch_joint": -0.40,
        "waist_pitch_joint": 0.18,
        "left_shoulder_pitch_joint": 0.62, "left_shoulder_roll_joint": 0.18, "left_elbow_pitch_joint": -0.45,
        "right_shoulder_pitch_joint": 0.62, "right_shoulder_roll_joint": -0.18, "right_elbow_pitch_joint": -0.45,
    })

    # Explosive takeoff (triple extension + arms driving up)
    takeoff = _pose({
        "left_hip_pitch_joint": -0.02, "left_knee_joint": -0.18, "left_ankle_pitch_joint": 0.24,
        "right_hip_pitch_joint": -0.02, "right_knee_joint": -0.18, "right_ankle_pitch_joint": 0.24,
        "waist_pitch_joint": -0.02,
        "left_shoulder_pitch_joint": -1.75, "left_shoulder_roll_joint": 0.24, "left_elbow_pitch_joint": -0.35,
        "right_shoulder_pitch_joint": -1.75, "right_shoulder_roll_joint": -0.24, "right_elbow_pitch_joint": -0.35,
    })

    # Mid-air apex tuck (both legs cleanly lifted in air!)
    apex_tuck = _pose({
        "left_hip_pitch_joint": -0.34, "left_knee_joint": 0.42, "left_ankle_pitch_joint": 0.10,
        "right_hip_pitch_joint": -0.34, "right_knee_joint": 0.42, "right_ankle_pitch_joint": 0.10,
        "waist_pitch_joint": 0.03,
        "left_shoulder_pitch_joint": -2.05, "left_shoulder_roll_joint": 0.34, "left_elbow_pitch_joint": -0.35,
        "right_shoulder_pitch_joint": -2.05, "right_shoulder_roll_joint": -0.34, "right_elbow_pitch_joint": -0.35,
    })

    # Pre-landing reach
    touchdown = _pose({
        "left_hip_pitch_joint": -0.18, "left_knee_joint": 0.28, "left_ankle_pitch_joint": -0.06,
        "right_hip_pitch_joint": -0.18, "right_knee_joint": 0.28, "right_ankle_pitch_joint": -0.06,
        "waist_pitch_joint": 0.05,
        "left_shoulder_pitch_joint": -1.10, "left_shoulder_roll_joint": 0.28, "left_elbow_pitch_joint": -0.60,
        "right_shoulder_pitch_joint": -1.10, "right_shoulder_roll_joint": -0.28, "right_elbow_pitch_joint": -0.60,
    })

    # Soft knee-absorbing landing crouch
    absorb = _pose({
        "left_hip_pitch_joint": -0.56, "left_knee_joint": 0.84, "left_ankle_pitch_joint": -0.34,
        "right_hip_pitch_joint": -0.56, "right_knee_joint": 0.84, "right_ankle_pitch_joint": -0.34,
        "waist_pitch_joint": 0.14,
        "left_shoulder_pitch_joint": -0.65, "left_shoulder_roll_joint": 0.24, "left_elbow_pitch_joint": -0.80,
        "right_shoulder_pitch_joint": -0.65, "right_shoulder_roll_joint": -0.24, "right_elbow_pitch_joint": -0.80,
    })

    # Victory upright V-raise celebration!
    victory = _pose({
        "left_hip_pitch_joint": -0.06, "left_knee_joint": 0.12, "left_ankle_pitch_joint": -0.06,
        "right_hip_pitch_joint": -0.06, "right_knee_joint": 0.12, "right_ankle_pitch_joint": -0.06,
        "waist_pitch_joint": -0.02,
        "left_shoulder_pitch_joint": -2.35, "left_shoulder_roll_joint": 0.45, "left_elbow_pitch_joint": -0.22,
        "right_shoulder_pitch_joint": -2.35, "right_shoulder_roll_joint": -0.45, "right_elbow_pitch_joint": -0.22,
    })

    t_to = 1.80   # takeoff time
    t_land = 2.12 # touchdown time (0.32s real ballistic flight -> apex +12.5cm pelvis lift!)
    t_apex = 0.5 * (t_to + t_land)

    kf_t = [0.0, 0.55, 1.45, t_to, t_apex, t_land, 2.55, 3.35, 4.05, 4.80]
    kf_q = [ready, ready, deep_squat, takeoff, apex_tuck, touchdown, absorb, victory, victory, ready]
    kf_rpy = [
        np.array([0.0, 0.02, 0.0]),
        np.array([0.0, 0.02, 0.0]),
        np.array([0.0, 0.10, 0.0]),
        np.array([0.0, 0.00, 0.0]),
        np.array([0.0, 0.02, 0.0]),
        np.array([0.0, 0.04, 0.0]),
        np.array([0.0, 0.09, 0.0]),
        np.array([0.0, -0.01, 0.0]),
        np.array([0.0, -0.01, 0.0]),
        np.array([0.0, 0.02, 0.0]),
    ]

    q_seq = _interp_keyframes(kf_t, kf_q, t_grid)
    rpy_seq = _interp_keyframes(kf_t, kf_rpy, t_grid)

    # Exact ballistic parabola during [t_to, t_land]: z(tau) = 0.5 * g * tau * (T_air - tau)
    T_air = t_land - t_to
    g = 9.81
    air_dz = np.zeros(T, dtype=np.float64)
    stance_mode = []
    for i, t in enumerate(t_grid):
        if t_to < t < t_land:
            tau = t - t_to
            air_dz[i] = 0.5 * g * tau * (T_air - tau)
            stance_mode.append("air")
        else:
            stance_mode.append("both")

    qpos = _ground_and_balance_qpos(m, q_seq, rpy_seq, stance_mode=stance_mode, air_dz=air_dz)
    tmp_raw = out_npz.with_suffix(".raw.npz")
    np.savez_compressed(tmp_raw, qpos=qpos.astype(np.float32), fps=np.array([fps], dtype=np.float32))
    prepare_reference(tmp_raw, XML_PATH, out_npz, target_hz=fps)
    tmp_raw.unlink(missing_ok=True)

    pack = np.load(out_npz)
    return {
        "frames": float(len(pack["qpos"])),
        "duration_s": float(pack["duration"][0]),
        "max_rfoot_z": float(np.max(pack["rfoot_rel"][:, 2])),
        "max_lfoot_z": float(np.max(pack["lfoot_rel"][:, 2])),
        "min_pelvis_z": float(np.min(pack["pelvis_z"])),
        "max_pelvis_z": float(np.max(pack["pelvis_z"])),
        "max_dq": float(np.max(np.abs(pack["dq_joints"]))),
    }


if __name__ == "__main__":
    s1 = build_kungfu_kick_ref(ASSETS_DIR / "kungfu_kick_ref.npz")
    print("[kungfu_kick_ref]", s1)
    s2 = build_athletic_jump_ref(ASSETS_DIR / "athletic_jump_ref.npz")
    print("[athletic_jump_ref]", s2)
