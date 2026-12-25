#!/usr/bin/env python3
"""Preprocess a retargeted L7 trajectory.npz into a compact 50 Hz DeepMimic reference pack.

Computes exact yaw-invariant heading-frame reference features on ``l7_mjx.xml``:
  - ref_qpos (T, 36), ref_qvel (T, 35)
  - ref_q_joints (T, 29), ref_dq_joints (T, 29)
  - ref_pelvis_z (T,), ref_proj_g (T, 3), ref_v_heading (T, 3), ref_omega_z (T,)
  - ref_lfoot_rel (T, 3), ref_rfoot_rel (T, 3) in pelvis heading frame
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SRC = ROOT_DIR / "motions" / "闪身步_原版视频_robotera_l7" / "trajectory.npz"
DEFAULT_XML = ROOT_DIR / "rl_lab" / "assets" / "l7_mjx.xml"
DEFAULT_OUT = ROOT_DIR / "rl_lab" / "assets" / "shanshenbu_ref.npz"
SOLE_LOCAL = np.array([0.0394, 0.0, -0.0680], dtype=np.float64)


def _projected_gravity(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _yaw_frame(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fwd = R[:2, 0].copy()
    fn = float(np.linalg.norm(fwd))
    fwd = fwd / fn if fn > 1e-8 else np.array([1.0, 0.0])
    left = np.array([-fwd[1], fwd[0]])
    return fwd, left


def _world_to_heading_rel(pt: np.ndarray, pelvis_xy: np.ndarray, fwd: np.ndarray, left: np.ndarray) -> np.ndarray:
    dxy = pt[:2] - pelvis_xy
    return np.array([float(np.dot(dxy, fwd)), float(np.dot(dxy, left)), float(pt[2])], dtype=np.float32)


def prepare_reference(src_npz: Path, xml_path: Path, out_npz: Path, target_hz: float = 50.0) -> Path:
    raw = np.load(src_npz, allow_pickle=True)
    qpos_raw = np.asarray(raw["qpos"], dtype=np.float64)
    src_fps = float(raw["fps"][0]) if "fps" in raw else 500.0
    stride = max(1, int(round(src_fps / target_hz)))
    qpos = qpos_raw[::stride].copy()
    T = len(qpos)
    dt = 1.0 / target_hz

    # Normalize quaternion lengths and align initial xy to (0, 0) + yaw to +X cleanly
    for t in range(T):
        qpos[t, 3:7] /= max(float(np.linalg.norm(qpos[t, 3:7])), 1e-8)

    # Rotate whole trajectory around Z so frame 0 faces +X (matches l7_mjx.xml home orientation)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    d.qpos[:] = qpos[0]
    mujoco.mj_forward(m, d)
    R0 = d.xmat[1].reshape(3, 3)
    yaw0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
    cy, sy = np.cos(-yaw0), np.sin(-yaw0)
    Rz = np.array([[cy, -sy], [sy, cy]], dtype=np.float64)
    qz_inv = np.array([np.cos(-yaw0 / 2.0), 0.0, 0.0, np.sin(-yaw0 / 2.0)], dtype=np.float64)
    p0_xy = qpos[0, :2].copy()
    for t in range(T):
        qpos[t, :2] = Rz @ (qpos[t, :2] - p0_xy)
        qpos[t, 3:7] = _quat_mul(qz_inv, qpos[t, 3:7])
        qpos[t, 3:7] /= max(float(np.linalg.norm(qpos[t, 3:7])), 1e-8)

    # Compute smooth finite-difference generalized velocities qvel (T, 35)
    qvel = np.zeros((T, m.nv), dtype=np.float64)
    for t in range(T - 1):
        # Freejoint world linvel
        qvel[t, 0:3] = (qpos[t + 1, 0:3] - qpos[t, 0:3]) / dt
        # Freejoint body-frame angvel from dq = q_t^{-1} * q_{t+1}
        dq = _quat_mul(_quat_conj(qpos[t, 3:7]), qpos[t + 1, 3:7])
        if dq[0] < 0.0:
            dq = -dq
        qvel[t, 3:6] = 2.0 * dq[1:4] / dt
        # Hinge joint velocities
        qvel[t, 6:] = (qpos[t + 1, 7:] - qpos[t, 7:]) / dt
    qvel[-1] = qvel[-2]
    # Clip extreme finite-diff spikes gently
    qvel[:, 0:3] = np.clip(qvel[:, 0:3], -3.0, 3.0)
    qvel[:, 3:6] = np.clip(qvel[:, 3:6], -6.0, 6.0)
    qvel[:, 6:] = np.clip(qvel[:, 6:], -12.0, 12.0)

    pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    ref_pelvis_z = np.zeros(T, dtype=np.float32)
    ref_proj_g = np.zeros((T, 3), dtype=np.float32)
    ref_v_heading = np.zeros((T, 3), dtype=np.float32)
    ref_omega_z = np.zeros(T, dtype=np.float32)
    ref_lfoot_rel = np.zeros((T, 3), dtype=np.float32)
    ref_rfoot_rel = np.zeros((T, 3), dtype=np.float32)
    min_sole_z = 99.0

    for t in range(T):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        R = d.xmat[pb].reshape(3, 3)
        fwd, left = _yaw_frame(R)
        ref_pelvis_z[t] = float(d.xpos[pb, 2])
        ref_proj_g[t] = _projected_gravity(qpos[t, 3:7])
        ref_v_heading[t] = [
            float(np.dot(qvel[t, 0:2], fwd)),
            float(np.dot(qvel[t, 0:2], left)),
            float(qvel[t, 2]),
        ]
        ref_omega_z[t] = float(qvel[t, 5])
        lp = d.xpos[lb] + d.xmat[lb].reshape(3, 3) @ SOLE_LOCAL
        rp = d.xpos[rb] + d.xmat[rb].reshape(3, 3) @ SOLE_LOCAL
        min_sole_z = min(min_sole_z, float(lp[2]), float(rp[2]))
        ref_lfoot_rel[t] = _world_to_heading_rel(lp, d.xpos[pb, :2], fwd, left)
        ref_rfoot_rel[t] = _world_to_heading_rel(rp, d.xpos[pb, :2], fwd, left)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        qpos=qpos.astype(np.float32),
        qvel=qvel.astype(np.float32),
        q_joints=qpos[:, 7:].astype(np.float32),
        dq_joints=qvel[:, 6:].astype(np.float32),
        pelvis_z=ref_pelvis_z,
        proj_g=ref_proj_g,
        v_heading=ref_v_heading,
        omega_z=ref_omega_z,
        lfoot_rel=ref_lfoot_rel,
        rfoot_rel=ref_rfoot_rel,
        fps=np.array([target_hz], dtype=np.float32),
        duration=np.array([(T - 1) * dt], dtype=np.float32),
    )
    print(
        f"Prepared {out_npz} ({out_npz.stat().st_size} bytes) | T={T} frames ({(T-1)*dt:.2f}s @ {target_hz:.0f}Hz) "
        f"| min_sole_z={min_sole_z:.4f}m | v_lat=[{ref_v_heading[:,1].min():.2f}, {ref_v_heading[:,1].max():.2f}] m/s"
    )
    return out_npz


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=DEFAULT_SRC)
    p.add_argument("--xml", type=Path, default=DEFAULT_XML)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    prepare_reference(args.src, args.xml, args.out)
