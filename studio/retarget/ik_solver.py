"""Whole-body differential IK solver (``mink`` QP-IK + MuJoCo DLS-IK fallback)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BODY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "pelvis": ("pelvis", "base_link", "waist_yaw_link"),
    "torso": ("torso_link", "chest_link", "waist_roll_link", "waist_yaw_link"),
    "head": ("head_pitch_link", "neck_pitch_link", "head_link", "neck_yaw_link"),
    "left_hip": ("left_hip_pitch_link", "left_hip_roll_link", "left_thigh_pitch_link", "left_hip_yaw_link"),
    "right_hip": ("right_hip_pitch_link", "right_hip_roll_link", "right_thigh_pitch_link", "right_hip_yaw_link"),
    "left_knee": ("left_knee_link", "left_shank_pitch_link"),
    "right_knee": ("right_knee_link", "right_shank_pitch_link"),
    "left_foot": ("left_ankle_roll_link", "left_ankle_link", "left_foot_roll_link", "left_ankle_pitch_link", "left_foot_link"),
    "right_foot": ("right_ankle_roll_link", "right_ankle_link", "right_foot_roll_link", "right_ankle_pitch_link", "right_foot_link"),
    "left_elbow": ("left_elbow_pitch_link", "left_elbow_link", "left_lower_arm_pitch_link"),
    "right_elbow": ("right_elbow_pitch_link", "right_elbow_link", "right_lower_arm_pitch_link"),
    "left_wrist": ("left_wrist_roll_link", "left_wrist_yaw_link", "left_end_effector_link", "left_elbow_link"),
    "right_wrist": ("right_wrist_roll_link", "right_wrist_yaw_link", "right_end_effector_link", "right_elbow_link"),
}

TASK_WEIGHTS: dict[str, tuple[float, float]] = {
    "pelvis": (8.0, 4.0),
    "torso": (2.5, 3.0),
    "head": (1.0, 0.5),
    "left_foot": (10.0, 0.5),
    "right_foot": (10.0, 0.5),
    "left_knee": (3.0, 0.0),
    "right_knee": (3.0, 0.0),
    "left_elbow": (1.5, 0.0),
    "right_elbow": (1.5, 0.0),
    "left_wrist": (3.5, 0.0),
    "right_wrist": (3.5, 0.0),
}


@dataclass
class IKConfig:
    backend: str = "mink"  # "mink" | "dls_ik"
    damping: float = 1e-2
    max_iters: int = 6
    dt: float = 1.0 / 30.0
    solver: str = "daqp"
    ground_align: bool = True
    posture_cost: float = 0.05


@dataclass
class IKResult:
    qpos: np.ndarray
    backend: str
    mean_joint_err: float = 0.0
    converged: bool = True
    warnings: list[str] = field(default_factory=list)


def resolve_body_targets(model: Any) -> dict[str, str]:
    """Map canonical human body keys onto real MuJoCo body names in ``model``."""
    import mujoco

    by_name: dict[str, str] = {}
    for b in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if name:
            by_name[name] = name
    resolved: dict[str, str] = {}
    for key, cands in BODY_CANDIDATES.items():
        for cand in cands:
            if cand in by_name:
                resolved[key] = by_name[cand]
                break
    return resolved


def clip_qpos_to_limits(model: Any, qpos: np.ndarray) -> np.ndarray:
    """Clamp all limited joints to ``model.jnt_range`` and normalize free/ball quats."""
    import mujoco

    out = np.asarray(qpos, dtype=float).copy()
    for j in range(model.njnt):
        jt = int(model.jnt_type[j])
        adr = int(model.jnt_qposadr[j])
        if jt == int(mujoco.mjtJoint.mjJNT_FREE):
            q = out[adr + 3 : adr + 7]
            nrm = float(np.linalg.norm(q))
            out[adr + 3 : adr + 7] = q / nrm if nrm > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])
            continue
        if jt == int(mujoco.mjtJoint.mjJNT_BALL):
            q = out[adr : adr + 4]
            nrm = float(np.linalg.norm(q))
            out[adr : adr + 4] = q / nrm if nrm > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])
            continue
        if int(model.jnt_limited[j]) == 1:
            lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
            if np.isfinite(lo) and np.isfinite(hi) and hi >= lo:
                out[adr] = float(np.clip(out[adr], lo, hi))
    return out


def lowest_vertex_z(model: Any, data: Any) -> float:
    """Compute exact lowest mesh/primitive vertex z (ignoring floor planes)."""
    import mujoco

    lowest = math.inf
    verts = getattr(model, "mesh_vert", None)
    for g in range(model.ngeom):
        gt = int(model.geom_type[g])
        if gt == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        xpos = np.asarray(data.geom_xpos[g], dtype=float)
        xmat = np.asarray(data.geom_xmat[g], dtype=float).reshape(3, 3)
        size = np.asarray(model.geom_size[g], dtype=float)
        if gt == int(mujoco.mjtGeom.mjGEOM_MESH) and verts is not None and int(model.geom_dataid[g]) >= 0:
            mid = int(model.geom_dataid[g])
            adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            if num > 0:
                pts = np.asarray(verts[adr : adr + num], dtype=float) @ xmat.T + xpos
                lowest = min(lowest, float(pts[:, 2].min()))
                continue
        if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            lowest = min(lowest, float(xpos[2] - size[0]))
        elif gt in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            lowest = min(lowest, float(xpos[2] - max(size[0], size[1])))
        elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            signs = np.array(
                [[sx * size[0], sy * size[1], sz * size[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            )
            pts = signs @ xmat.T + xpos
            lowest = min(lowest, float(pts[:, 2].min()))
        else:
            lowest = min(lowest, float(xpos[2] - float(np.max(size))))
    return float(lowest) if np.isfinite(lowest) else 0.0


def ground_align_qpos(model: Any, qpos: np.ndarray, neutral_z_offset: float = 0.0) -> np.ndarray:
    """Shift freejoint z so the lowest foot/mesh vertex sits on ``z = 0``."""
    import mujoco

    free_adr: int | None = None
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            free_adr = int(model.jnt_qposadr[j])
            break
    if free_adr is None:
        return qpos
    out = qpos.copy()
    data = mujoco.MjData(model)
    data.qpos[:] = out
    mujoco.mj_forward(model, data)
    zmin = lowest_vertex_z(model, data)
    out[free_adr + 2] += float(neutral_z_offset) - zmin
    return out


def _parse_target(val: Any) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.asarray(val, dtype=float)
    if arr.shape == (4, 4):
        return arr[:3, 3].copy(), arr[:3, :3].copy()
    if arr.shape == (7,):
        import mujoco

        mat = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(mat, arr[3:7])
        return arr[:3].copy(), mat.reshape(3, 3)
    return arr.reshape(3).copy(), None


class DifferentialIKSolver:
    """Whole-body differential IK solver wrapping ``mink`` with DLS-IK fallback."""

    def __init__(self, model: Any, config: IKConfig | None = None) -> None:
        self.model = model
        self.config = config or IKConfig()
        self.backend = self._select_backend(self.config.backend)
        self.body_map = resolve_body_targets(model)
        self._body_ids: dict[str, int] = {}
        import mujoco

        for key, bname in self.body_map.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                self._body_ids[key] = bid
        self._neutral_zmin = self._compute_neutral_zmin()

    def _compute_neutral_zmin(self) -> float:
        import mujoco

        d = mujoco.MjData(self.model)
        d.qpos[:] = self.model.qpos0
        mujoco.mj_forward(self.model, d)
        return lowest_vertex_z(self.model, d)

    @staticmethod
    def _select_backend(preferred: str) -> str:
        if preferred == "mink":
            try:
                import mink  # noqa: F401

                return "mink"
            except Exception:
                return "dls_ik"
        return "dls_ik"

    def _task_error(self, qpos: np.ndarray, targets: dict[str, Any]) -> float:
        import mujoco

        d = mujoco.MjData(self.model)
        d.qpos[:] = qpos
        mujoco.mj_forward(self.model, d)
        errs: list[float] = []
        for key, raw in targets.items():
            bid = self._body_ids.get(key)
            if bid is None:
                continue
            pos, _ = _parse_target(raw)
            errs.append(float(np.linalg.norm(d.xpos[bid] - pos)))
        return float(np.mean(errs)) if errs else 0.0

    def _solve_frame_mink(
        self,
        q_init: np.ndarray,
        targets: dict[str, Any],
        iters: int,
    ) -> tuple[np.ndarray, float]:
        import mink

        cfg = mink.Configuration(self.model, q=q_init.copy())
        tasks: list[Any] = []
        active_keys: list[str] = []
        for key, raw in targets.items():
            bname = self.body_map.get(key)
            if not bname:
                continue
            pos, rot = _parse_target(raw)
            w_pos, w_ori = TASK_WEIGHTS.get(key, (2.0, 0.0))
            ori_cost = w_ori if rot is not None else 0.0
            task = mink.FrameTask(
                frame_name=bname,
                frame_type="body",
                position_cost=w_pos,
                orientation_cost=ori_cost,
                gain=1.0,
                lm_damping=1e-3,
            )
            if rot is not None:
                se3 = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot), pos)
            else:
                se3 = mink.SE3.from_translation(pos)
            task.set_target(se3)
            tasks.append(task)
            active_keys.append(key)

        if not tasks:
            return clip_qpos_to_limits(self.model, q_init), 0.0

        posture = mink.PostureTask(self.model, cost=self.config.posture_cost)
        posture.set_target(self.model.qpos0)
        tasks.append(posture)
        limits = [mink.ConfigurationLimit(self.model)]

        dt = max(float(self.config.dt), 1e-3)
        for _ in range(max(1, iters)):
            vel = mink.solve_ik(
                cfg,
                tasks,
                dt,
                solver=self.config.solver,
                damping=float(self.config.damping),
                limits=limits,
            )
            if not np.all(np.isfinite(vel)):
                raise RuntimeError("mink 返回非有限速度")
            cfg.integrate_inplace(vel, dt)
            err = self._task_error(cfg.q, {k: targets[k] for k in active_keys})
            if err < 0.005:
                break

        q_out = clip_qpos_to_limits(self.model, cfg.q)
        if not np.all(np.isfinite(q_out)):
            raise RuntimeError("mink 输出包含 NaN/Inf")
        err = self._task_error(q_out, targets)
        return q_out, err

    def _solve_frame_dls(
        self,
        q_init: np.ndarray,
        targets: dict[str, Any],
        iters: int,
    ) -> tuple[np.ndarray, float]:
        import mujoco

        m = self.model
        d = mujoco.MjData(m)
        q = clip_qpos_to_limits(m, q_init)
        lam2 = float(self.config.damping) ** 2 + 1e-3
        jacp = np.zeros((3, m.nv), dtype=float)
        jacr = np.zeros((3, m.nv), dtype=float)

        parsed: list[tuple[int, np.ndarray, np.ndarray | None, float, float]] = []
        for key, raw in targets.items():
            bid = self._body_ids.get(key)
            if bid is None:
                continue
            pos, rot = _parse_target(raw)
            w_pos, w_ori = TASK_WEIGHTS.get(key, (2.0, 0.0))
            parsed.append((bid, pos, rot, w_pos, w_ori if rot is not None else 0.0))

        if not parsed:
            return q, 0.0

        for _ in range(max(1, iters)):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            rows_j: list[np.ndarray] = []
            rows_e: list[np.ndarray] = []
            for bid, t_pos, t_rot, w_pos, w_ori in parsed:
                jacp[:] = 0.0
                jacr[:] = 0.0
                mujoco.mj_jacBody(m, d, jacp, jacr, bid)
                rows_j.append(w_pos * jacp)
                rows_e.append(w_pos * (t_pos - d.xpos[bid]))
                if t_rot is not None and w_ori > 0.0:
                    cur_rot = d.xmat[bid].reshape(3, 3)
                    r_err_mat = t_rot @ cur_rot.T
                    # Skew-symmetric axis-angle approximation
                    r_err = 0.5 * np.array(
                        [
                            r_err_mat[2, 1] - r_err_mat[1, 2],
                            r_err_mat[0, 2] - r_err_mat[2, 0],
                            r_err_mat[1, 0] - r_err_mat[0, 1],
                        ],
                        dtype=float,
                    )
                    rows_j.append(w_ori * jacr)
                    rows_e.append(w_ori * r_err)
            J = np.vstack(rows_j)
            e = np.concatenate(rows_e)
            # Damped least squares in nv space
            H = J.T @ J + lam2 * np.eye(m.nv)
            rhs = J.T @ e
            # Add small posture pull for hinge/slide joints toward qpos0
            for j in range(m.njnt):
                jt = int(m.jnt_type[j])
                if jt in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    qadr = int(m.jnt_qposadr[j])
                    dadr = int(m.jnt_dofadr[j])
                    rhs[dadr] += self.config.posture_cost * (float(m.qpos0[qadr]) - float(q[qadr]))
            dq = np.linalg.solve(H, rhs)
            dq = np.clip(dq, -0.5, 0.5)
            mujoco.mj_integratePos(m, q, dq, 0.8)
            q = clip_qpos_to_limits(m, q)
            if self._task_error(q, targets) < 0.005:
                break

        q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
        q = clip_qpos_to_limits(m, q)
        return q, self._task_error(q, targets)

    def solve_frame(
        self,
        q_init: np.ndarray,
        targets: dict[str, Any],
        iters: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Solve one frame of task-space targets -> joint configuration ``qpos``."""
        n_iters = int(iters or self.config.max_iters)
        if self.backend == "mink":
            try:
                q_out, err = self._solve_frame_mink(q_init, targets, iters=n_iters)
            except Exception:
                self.backend = "dls_ik"
                q_out, err = self._solve_frame_dls(q_init, targets, iters=max(n_iters, 20))
        else:
            q_out, err = self._solve_frame_dls(q_init, targets, iters=max(n_iters, 20))
        if self.config.ground_align:
            q_out = ground_align_qpos(self.model, q_out, neutral_z_offset=0.0)
            q_out = clip_qpos_to_limits(self.model, q_out)
        return q_out, float(err)

    def solve_track(
        self,
        q_init: np.ndarray,
        frame_targets: list[dict[str, Any]],
    ) -> IKResult:
        """Solve a sequence of frames with warm-started differential IK."""
        q_curr = clip_qpos_to_limits(self.model, np.asarray(q_init, dtype=float))
        out = np.empty((len(frame_targets), q_curr.shape[0]), dtype=float)
        errs: list[float] = []
        warnings: list[str] = []
        for idx, targets in enumerate(frame_targets):
            iters = max(self.config.max_iters, 14) if idx == 0 else self.config.max_iters
            q_curr, err = self.solve_frame(q_curr, targets, iters=iters)
            if not np.all(np.isfinite(q_curr)):
                q_curr = clip_qpos_to_limits(self.model, self.model.qpos0)
                warnings.append(f"frame {idx}: non-finite qpos recovered")
            out[idx] = q_curr
            errs.append(err)
        mean_err = float(np.mean(errs)) if errs else 0.0
        return IKResult(
            qpos=out,
            backend=self.backend,
            mean_joint_err=mean_err,
            converged=bool(np.all(np.isfinite(out))),
            warnings=warnings,
        )
