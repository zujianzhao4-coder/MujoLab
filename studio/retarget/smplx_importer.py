"""SMPL-X / GVHMR ``.npz`` loader, Rodrigues FK, and Mink IK motion burner."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import MOTIONS_DIR, clamp
from studio.core.registry import MODEL_BY_ID
from studio.retarget.ik_solver import (
    DifferentialIKSolver,
    IKConfig,
    clip_qpos_to_limits,
    ground_align_qpos,
    lowest_vertex_z,
)
from studio.retarget.video_retarget import (
    RetargetResult,
    TrajectoryData,
    VideoExtraction,
    PoseTrack,
    load_humanoid_layout,
)
from studio.sim.motion_library import save_motion

# Standard 24-joint SMPL kinematic tree (parent index per joint; -1 = pelvis root)
SMPL_PARENTS: tuple[int, ...] = (
    -1,  # 0 pelvis
    0,   # 1 left_hip
    0,   # 2 right_hip
    0,   # 3 spine1
    1,   # 4 left_knee
    2,   # 5 right_knee
    3,   # 6 spine2
    4,   # 7 left_ankle
    5,   # 8 right_ankle
    6,   # 9 spine3
    7,   # 10 left_foot
    8,   # 11 right_foot
    9,   # 12 neck
    9,   # 13 left_collar
    9,   # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
    20,  # 22 left_hand
    21,  # 23 right_hand
)

# Canonical SMPL Y-up rest bone offsets (parent -> child in metres; T-pose)
SMPL_REST_OFFSETS: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],       # 0 pelvis
        [0.095, -0.06, 0.0],   # 1 left_hip
        [-0.095, -0.06, 0.0],  # 2 right_hip
        [0.0, 0.11, 0.0],      # 3 spine1
        [0.0, -0.40, 0.0],     # 4 left_knee
        [0.0, -0.40, 0.0],     # 5 right_knee
        [0.0, 0.13, 0.0],      # 6 spine2
        [0.0, -0.40, 0.0],     # 7 left_ankle
        [0.0, -0.40, 0.0],     # 8 right_ankle
        [0.0, 0.14, 0.0],      # 9 spine3
        [0.0, -0.05, 0.12],    # 10 left_foot
        [0.0, -0.05, 0.12],    # 11 right_foot
        [0.0, 0.14, 0.0],      # 12 neck
        [0.08, 0.10, 0.0],     # 13 left_collar
        [-0.08, 0.10, 0.0],    # 14 right_collar
        [0.0, 0.16, 0.0],      # 15 head
        [0.11, 0.0, 0.0],      # 16 left_shoulder
        [-0.11, 0.0, 0.0],     # 17 right_shoulder
        [0.27, 0.0, 0.0],      # 18 left_elbow
        [-0.27, 0.0, 0.0],     # 19 right_elbow
        [0.25, 0.0, 0.0],      # 20 left_wrist
        [-0.25, 0.0, 0.0],     # 21 right_wrist
        [0.08, 0.0, 0.0],      # 22 left_hand
        [-0.08, 0.0, 0.0],     # 23 right_hand
    ],
    dtype=np.float64,
)

# Right-handed SO(3) mapping SMPL Y-up (x_left, y_up, z_fwd) -> MuJoCo Z-up (x_fwd, y_left, z_up)
M_YUP_TO_ZUP: np.ndarray = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def rodrigues(axis_angle: np.ndarray) -> np.ndarray:
    """Convert axis-angle vector(s) ``(..., 3)`` into rotation matrices ``(..., 3, 3)``."""
    aa = np.asarray(axis_angle, dtype=np.float64)
    shape = aa.shape[:-1]
    aa_flat = aa.reshape(-1, 3)
    theta = np.linalg.norm(aa_flat, axis=-1, keepdims=True)
    small = theta[..., 0] < 1e-8
    safe_theta = np.where(theta > 1e-8, theta, 1.0)
    k = aa_flat / safe_theta
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zeros = np.zeros_like(kx)
    K = np.stack(
        [
            zeros, -kz, ky,
            kz, zeros, -kx,
            -ky, kx, zeros,
        ],
        axis=-1,
    ).reshape(-1, 3, 3)
    c = np.cos(theta)[..., None]
    s = np.sin(theta)[..., None]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    R = eye + s * K + (1.0 - c) * (K @ K)
    if np.any(small):
        R[small] = np.eye(3, dtype=np.float64)
    return R.reshape(*shape, 3, 3)


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def smpl_fk_joints(
    body_pose: np.ndarray,
    global_orient: np.ndarray | None = None,
    transl: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 24-joint SMPL forward kinematics returning ``(joints_3d, root_mats)``."""
    bp = np.asarray(body_pose, dtype=np.float64)
    if bp.ndim == 2:
        t_steps = bp.shape[0]
        bp = bp.reshape(t_steps, -1, 3)
    elif bp.ndim == 3:
        t_steps = bp.shape[0]
    else:
        raise ValueError(f"不支持的 body_pose 维度: {bp.shape}")

    n_body_j = min(bp.shape[1], 23)
    full_aa = np.zeros((t_steps, 24, 3), dtype=np.float64)
    full_aa[:, 1 : 1 + n_body_j, :] = bp[:, :n_body_j, :]

    if global_orient is not None:
        go = np.asarray(global_orient, dtype=np.float64)
        if go.ndim == 1:
            go = np.broadcast_to(go[None, :], (t_steps, go.shape[0]))
        if go.shape[-1] == 4:
            R0 = np.stack([_quat_wxyz_to_mat(go[i]) for i in range(t_steps)], axis=0)
        else:
            R0 = rodrigues(go[:, :3])
    else:
        R0 = np.broadcast_to(np.eye(3, dtype=np.float64), (t_steps, 3, 3)).copy()

    R_local = rodrigues(full_aa)
    R_local[:, 0] = R0

    if transl is not None:
        tr = np.asarray(transl, dtype=np.float64).reshape(t_steps, 3)
    else:
        tr = np.zeros((t_steps, 3), dtype=np.float64)

    joints = np.zeros((t_steps, 24, 3), dtype=np.float64)
    R_global = np.zeros((t_steps, 24, 3, 3), dtype=np.float64)
    R_global[:, 0] = R_local[:, 0]
    joints[:, 0] = tr
    for j in range(1, 24):
        p = SMPL_PARENTS[j]
        R_global[:, j] = R_global[:, p] @ R_local[:, j]
        joints[:, j] = joints[:, p] + (R_global[:, p] @ SMPL_REST_OFFSETS[j])
    return joints, R_global[:, 0]


@dataclass
class SMPLXImportResult:
    motion_id: str
    name: str
    model_id: str
    frames: int
    fps: float
    mean_joint_err: float
    backend: str = "mink"
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "motion": {
                "motion_id": self.motion_id,
                "name": self.name,
                "model_id": self.model_id,
                "frame_count": int(self.frames),
                "duration": round(float(self.frames) / max(float(self.fps), 1e-6), 4),
                "target_fps": float(self.fps),
            },
            "stats": {
                "frames": int(self.frames),
                "fps": float(self.fps),
                "mean_joint_err": round(float(self.mean_joint_err), 5),
                "backend": self.backend,
            },
        }


def load_gvhmr_npz(npz_path: Path | str) -> dict[str, Any]:
    """Load SMPL-X / GVHMR arrays from ``.npz`` and normalize nested dicts."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"未找到 NPZ 文件: {path}")
    try:
        with np.load(path, allow_pickle=False) as raw:
            data: dict[str, Any] = {k: np.asarray(raw[k]) for k in raw.files}
    except ValueError:
        with np.load(path, allow_pickle=True) as raw:
            data = {}
            for k in raw.files:
                val = raw[k]
                if isinstance(val, np.ndarray) and val.dtype == object and val.ndim == 0 and isinstance(val.item(), dict):
                    for sub_k, sub_v in val.item().items():
                        data[str(sub_k)] = np.asarray(sub_v)
                else:
                    data[k] = np.asarray(val)
    if not data:
        raise ValueError("NPZ 文件为空")
    return data


def _extract_fps(arrays: dict[str, Any], default: float = 30.0) -> float:
    if "fps" in arrays:
        arr = np.asarray(arrays["fps"], dtype=float).reshape(-1)
        if arr.size and np.isfinite(arr[0]) and arr[0] > 0:
            return float(arr[0])
    return float(default)


def _extract_coord_system(arrays: dict[str, Any]) -> str:
    raw = arrays.get("coord_system")
    if raw is None:
        return "smpl_yup"
    val = str(np.asarray(raw).reshape(-1)[0]).strip().lower()
    if val in ("z_up", "mujoco", "mujoco_zup", "zup"):
        return "mujoco_zup"
    return "smpl_yup"


def _extract_joints_and_orient(arrays: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
    """Parse ``joints_3d`` (T, J, 3) and optional ``root_mats`` (T, 3, 3) in MuJoCo Z-up."""
    coord = _extract_coord_system(arrays)
    root_mats: np.ndarray | None = None

    if "joints_3d" in arrays:
        joints = np.asarray(arrays["joints_3d"], dtype=np.float64)
        if joints.ndim != 3 or joints.shape[1] < 22 or joints.shape[2] != 3:
            raise ValueError(f"joints_3d 形状需为 (T, >=22, 3)，收到 {joints.shape}")
        t_steps = joints.shape[0]
        if "root_trans" in arrays:
            rt = np.asarray(arrays["root_trans"], dtype=np.float64).reshape(t_steps, 3)
            joints = joints + (rt - joints[:, 0, :])[:, None, :]
        elif "transl" in arrays:
            rt = np.asarray(arrays["transl"], dtype=np.float64).reshape(t_steps, 3)
            joints = joints + (rt - joints[:, 0, :])[:, None, :]
        orient = arrays.get("root_orient", arrays.get("global_orient"))
        if orient is not None:
            ori = np.asarray(orient, dtype=np.float64)
            if ori.ndim == 1:
                ori = np.broadcast_to(ori[None, :], (t_steps, ori.shape[0]))
            if ori.shape[-1] == 4:
                root_mats = np.stack([_quat_wxyz_to_mat(ori[i]) for i in range(t_steps)], axis=0)
            else:
                root_mats = rodrigues(ori[:, :3])
    elif "body_pose" in arrays:
        bp = np.asarray(arrays["body_pose"], dtype=np.float64)
        go = arrays.get("global_orient", arrays.get("root_orient"))
        tr = arrays.get("transl", arrays.get("root_trans"))
        joints, root_mats = smpl_fk_joints(bp, global_orient=go, transl=tr)
    else:
        raise ValueError("NPZ 缺少 joints_3d 或 body_pose（支持的 GVHMR / SMPL-X 键名）")

    if coord == "smpl_yup":
        joints = joints @ M_YUP_TO_ZUP.T
        if root_mats is not None:
            root_mats = M_YUP_TO_ZUP @ root_mats @ M_YUP_TO_ZUP.T

    if not np.all(np.isfinite(joints)):
        raise ValueError("NPZ 关节坐标包含 NaN/Inf")
    return joints, root_mats


def _robot_heading_matrix(model: Any, solver: DifferentialIKSolver) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Measure the robot's neutral body positions and world heading rotation at ``qpos0``."""
    import mujoco

    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0
    mujoco.mj_forward(model, d)
    parts: dict[str, np.ndarray] = {}
    for key, bid in solver._body_ids.items():
        parts[key] = d.xpos[bid].copy()

    lhip = parts.get("left_hip")
    rhip = parts.get("right_hip")
    if lhip is not None and rhip is not None and np.linalg.norm(lhip - rhip) > 1e-4:
        left_ax = lhip - rhip
        left_ax[2] = 0.0
        nrm = float(np.linalg.norm(left_ax))
        left_ax = left_ax / nrm if nrm > 1e-6 else np.array([0.0, 1.0, 0.0])
    else:
        left_ax = np.array([0.0, 1.0, 0.0])
    up_ax = np.array([0.0, 0.0, 1.0])
    fwd_ax = np.cross(left_ax, up_ax)
    fn = float(np.linalg.norm(fwd_ax))
    fwd_ax = fwd_ax / fn if fn > 1e-6 else np.array([1.0, 0.0, 0.0])
    R_heading = np.column_stack([fwd_ax, left_ax, up_ax])
    return R_heading, parts


def _build_frame_targets(
    joints_mj: np.ndarray,
    root_mats: np.ndarray | None,
    model: Any,
    solver: DifferentialIKSolver,
    has_freejoint: bool,
) -> list[dict[str, np.ndarray]]:
    """Convert SMPL-24 MuJoCo-Z-up joints into proportional robot task-space targets."""
    R_head, parts0 = _robot_heading_matrix(model, solver)

    pelvis0_r = parts0.get("pelvis", np.array([0.0, 0.0, 0.85]))
    lhip_r = parts0.get("left_hip", pelvis0_r)
    rhip_r = parts0.get("right_hip", pelvis0_r)
    lfoot_r = parts0.get("left_foot", np.array([0.0, 0.1, 0.05]))
    rfoot_r = parts0.get("right_foot", np.array([0.0, -0.1, 0.05]))
    torso_r = parts0.get("torso", pelvis0_r + np.array([0.0, 0.0, 0.35]))
    lwrist_r = parts0.get("left_wrist")
    rwrist_r = parts0.get("right_wrist")

    r_leg = 0.5 * (float(np.linalg.norm(lhip_r - lfoot_r)) + float(np.linalg.norm(rhip_r - rfoot_r)))
    h_leg = 0.5 * (
        float(np.linalg.norm(joints_mj[0, 1] - joints_mj[0, 7]))
        + float(np.linalg.norm(joints_mj[0, 2] - joints_mj[0, 8]))
    )
    leg_scale = clamp(r_leg / max(h_leg, 0.3), 0.45, 1.5)

    r_torso = float(np.linalg.norm(torso_r - pelvis0_r))
    h_torso = float(np.linalg.norm(joints_mj[0, 9] - joints_mj[0, 0]))
    torso_scale = clamp(r_torso / max(h_torso, 0.2), 0.45, 1.5)

    if lwrist_r is not None and rwrist_r is not None:
        h_arm = 0.5 * (
            float(np.linalg.norm(joints_mj[0, 20] - joints_mj[0, 16]))
            + float(np.linalg.norm(joints_mj[0, 21] - joints_mj[0, 17]))
        )
        lsh_r = parts0.get("left_elbow", lwrist_r)
        rsh_r = parts0.get("right_elbow", rwrist_r)
        r_arm = float(np.linalg.norm(lwrist_r - torso_r)) * 0.85
        arm_scale = clamp(r_arm / max(h_arm, 0.2), 0.45, 1.4)
        _ = (lsh_r, rsh_r)
    else:
        arm_scale = leg_scale

    # Neutral pelvis orientation at qpos0
    import mujoco

    d0 = mujoco.MjData(model)
    d0.qpos[:] = model.qpos0
    mujoco.mj_forward(model, d0)
    pelvis_bid = solver._body_ids.get("pelvis")
    pelvis_rot0 = d0.xmat[pelvis_bid].reshape(3, 3).copy() if pelvis_bid is not None else np.eye(3)

    # Human indices -> canonical IK target keys
    idx_map: list[tuple[str, int, float]] = [
        ("left_knee", 4, leg_scale),
        ("right_knee", 5, leg_scale),
        ("left_foot", 7, leg_scale),
        ("right_foot", 8, leg_scale),
        ("torso", 9, torso_scale),
        ("head", 15, torso_scale),
        ("left_elbow", 18, arm_scale),
        ("right_elbow", 19, arm_scale),
        ("left_wrist", 20, arm_scale),
        ("right_wrist", 21, arm_scale),
    ]

    pelvis_h0 = joints_mj[0, 0]
    frame_targets: list[dict[str, np.ndarray]] = []
    for t in range(joints_mj.shape[0]):
        targets: dict[str, np.ndarray] = {}
        if has_freejoint:
            pelvis_pos = pelvis0_r + leg_scale * (R_head @ (joints_mj[t, 0] - pelvis_h0))
        else:
            pelvis_pos = pelvis0_r.copy()

        if root_mats is not None:
            delta_rot = root_mats[t] @ root_mats[0].T
            rot_target = R_head @ delta_rot @ R_head.T @ pelvis_rot0
            se3 = np.eye(4, dtype=np.float64)
            se3[:3, :3] = rot_target
            se3[:3, 3] = pelvis_pos
            targets["pelvis"] = se3
        else:
            targets["pelvis"] = pelvis_pos

        for key, h_idx, scale in idx_map:
            if key not in solver._body_ids:
                continue
            rel_t = R_head @ (joints_mj[t, h_idx] - joints_mj[t, 0]) * scale
            rel_0 = R_head @ (joints_mj[0, h_idx] - joints_mj[0, 0]) * scale
            # Preserve the robot's exact resting attachment offset while tracking full 3D delta
            base_part = parts0[key] - pelvis0_r
            targets[key] = pelvis_pos + base_part + (rel_t - rel_0)
        frame_targets.append(targets)
    return frame_targets


def _sample_trajectory_from_qpos(
    model_id: str,
    qpos_frames: np.ndarray,
    fps: float,
    layout: Any,
) -> tuple[RetargetResult, TrajectoryData]:
    """Interpolate solved ``qpos`` frames at ``model.opt.timestep`` and ground-align."""
    import mujoco

    model = layout.model
    timestep = float(model.opt.timestep) if model.opt.timestep > 0 else 0.002
    n_src = qpos_frames.shape[0]
    duration = float(n_src - 1) / max(fps, 1e-6)
    if duration <= 0:
        duration = 1.0 / max(fps, 1e-6)
    n_steps = max(2, int(round(duration / timestep)) + 1)
    step_times = np.arange(n_steps) * timestep
    src_times = np.arange(n_src) / max(fps, 1e-6)

    qpos = np.empty((n_steps, model.nq), dtype=np.float64)
    for k in range(model.nq):
        qpos[:, k] = np.interp(step_times, src_times, qpos_frames[:, k])

    if layout.free_qpos_adr is not None:
        adr = layout.free_qpos_adr
        for k in range(1, n_steps):
            if float(np.dot(qpos[k, adr + 3 : adr + 7], qpos[k - 1, adr + 3 : adr + 7])) < 0:
                qpos[k, adr + 3 : adr + 7] *= -1.0
        norms = np.linalg.norm(qpos[:, adr + 3 : adr + 7], axis=1, keepdims=True)
        qpos[:, adr + 3 : adr + 7] /= np.where(norms > 1e-9, norms, 1.0)
        # Sample exact vertex-level ground alignment at <= 45 keyframes and interpolate
        probe_idx = np.unique(np.linspace(0, n_steps - 1, min(n_steps, 45)).round().astype(int))
        probe_dz = np.empty(len(probe_idx), dtype=np.float64)
        probe_data = mujoco.MjData(model)
        for pi, k in enumerate(probe_idx):
            probe_data.qpos[:] = qpos[k]
            mujoco.mj_forward(model, probe_data)
            probe_dz[pi] = -lowest_vertex_z(model, probe_data)
        qpos[:, adr + 2] += np.interp(np.arange(n_steps), probe_idx, probe_dz)
    for k in range(n_steps):
        qpos[k] = clip_qpos_to_limits(model, qpos[k])

    qvel = np.zeros((n_steps, model.nv), dtype=np.float64)
    if n_steps > 1:
        dq_dt = np.gradient(qpos, timestep, axis=0)
        for j in range(model.njnt):
            jt = int(model.jnt_type[j])
            qadr = int(model.jnt_qposadr[j])
            dadr = int(model.jnt_dofadr[j])
            if jt == int(mujoco.mjtJoint.mjJNT_FREE):
                qvel[:, dadr : dadr + 3] = dq_dt[:, qadr : qadr + 3]
            elif jt in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                qvel[:, dadr] = dq_dt[:, qadr]

    ctrl = np.zeros((n_steps, model.nu), dtype=np.float64)
    for name, act in layout.actuator_joint.items():
        j = layout.names.get(name)
        if j is None:
            continue
        qadr = layout.qpos_adr[j]
        lo_c = float(model.actuator_ctrlrange[act, 0])
        hi_c = float(model.actuator_ctrlrange[act, 1])
        ctrl[:, act] = np.clip(qpos[:, qadr], lo_c, hi_c)

    joint_names = [
        n for n in layout.raw
        if int(model.jnt_type[layout.names[n]]) != int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    angles = np.zeros((n_src, len(joint_names)), dtype=np.float64)
    for c, name in enumerate(joint_names):
        angles[:, c] = qpos_frames[:, layout.qpos_adr[layout.names[name]]]

    data = mujoco.MjData(model)
    probe_idx = np.unique(np.linspace(0, n_steps - 1, min(n_steps, 45)).round().astype(int))
    probe_clr = np.empty(len(probe_idx), dtype=np.float64)
    for pi, k in enumerate(probe_idx):
        data.qpos[:] = qpos[k]
        mujoco.mj_forward(model, data)
        probe_clr[pi] = lowest_vertex_z(model, data)
    clearance = np.interp(np.arange(n_steps), probe_idx, probe_clr)

    joint_positions = {
        name: qpos[:, layout.qpos_adr[layout.names[name]]].copy()
        for name in joint_names
    }
    if layout.free_qpos_adr is not None:
        adr = layout.free_qpos_adr
        root_src = qpos_frames[:, adr : adr + 3].copy()
        quat_src = qpos_frames[:, adr + 3 : adr + 7].copy()
        root_positions = qpos[:, adr : adr + 3].copy()
    else:
        root_src = np.zeros((n_src, 3), dtype=np.float64)
        quat_src = np.tile([1.0, 0.0, 0.0, 0.0], (n_src, 1))
        root_positions = np.zeros((n_steps, 3), dtype=np.float64)

    ret_res = RetargetResult(
        model_id=model_id,
        joint_names=joint_names,
        angles=angles,
        root_xyz=root_src,
        root_quat=quat_src,
        used={n: n for n in joint_names},
    )
    traj = TrajectoryData(
        qpos=qpos,
        qvel=qvel,
        ctrl=ctrl,
        timestamps=step_times,
        fps=1.0 / timestep,
        joint_names=joint_names,
        joint_positions=joint_positions,
        root_positions=root_positions,
        ground_clearance=clearance,
    )
    return ret_res, traj


def import_npz_motion(
    npz_path: Path | str,
    model_id: str,
    motion_name: str = "",
    motions_dir: Path | None = None,
    ik_backend: str = "mink",
) -> SMPLXImportResult:
    """Import a GVHMR/SMPL-X ``.npz`` clip, solve Mink IK, and burn into ``motions/``."""
    if model_id not in MODEL_BY_ID:
        raise KeyError(f"未知模型: {model_id}")
    root_motions = Path(motions_dir) if motions_dir else MOTIONS_DIR
    arrays = load_gvhmr_npz(npz_path)
    fps = _extract_fps(arrays, default=30.0)
    joints_mj, root_mats = _extract_joints_and_orient(arrays)

    layout = load_humanoid_layout(model_id)
    solver = DifferentialIKSolver(
        layout.model,
        IKConfig(backend=ik_backend, dt=1.0 / max(fps, 1.0), ground_align=True),
    )
    frame_targets = _build_frame_targets(
        joints_mj,
        root_mats,
        layout.model,
        solver,
        has_freejoint=(layout.free_qpos_adr is not None),
    )
    ik_res = solver.solve_track(layout.model.qpos0, frame_targets)

    name = motion_name.strip() or Path(npz_path).stem
    ret_res, traj = _sample_trajectory_from_qpos(model_id, ik_res.qpos, fps=fps, layout=layout)

    # Lightweight extraction/track stubs for save_motion metadata compatibility
    n_f = int(joints_mj.shape[0])
    dur = float(n_f) / max(fps, 1e-6)
    ext_stub = VideoExtraction(
        frames=[],
        source_fps=fps,
        frame_count=n_f,
        width=0,
        height=0,
        duration=dur,
        detected_frames=n_f,
        detection_rate=1.0,
        video_name=Path(npz_path).name,
    )
    track_stub = PoseTrack(
        t=np.arange(n_f, dtype=float) / max(fps, 1e-6),
        world=np.zeros((n_f, 33, 3), dtype=float),
        image=np.zeros((n_f, 33, 3), dtype=float),
        source_fps=fps,
        fps=fps,
    )
    meta = save_motion(
        ret_res,
        traj,
        ext_stub,
        track_stub,
        name,
        model_id,
        MODEL_BY_ID[model_id].path,
        motions_dir=root_motions,
        extra={"ik_backend": ik_res.backend, "mean_joint_err": round(ik_res.mean_joint_err, 5)},
    )
    return SMPLXImportResult(
        motion_id=meta.motion_id,
        name=name,
        model_id=model_id,
        frames=int(joints_mj.shape[0]),
        fps=fps,
        mean_joint_err=ik_res.mean_joint_err,
        backend=ik_res.backend,
    )
