"""Whole-body differential IK solver (``mink`` QP-IK + MuJoCo DLS-IK fallback)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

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
    "left_shoulder": ("left_shoulder_roll_link", "left_shoulder_pitch_link", "left_arm_yaw_link", "left_upper_arm_pitch_link"),
    "right_shoulder": ("right_shoulder_roll_link", "right_shoulder_pitch_link", "right_arm_yaw_link", "right_upper_arm_pitch_link"),
    "left_elbow": ("left_elbow_pitch_link", "left_elbow_link", "left_lower_arm_pitch_link"),
    "right_elbow": ("right_elbow_pitch_link", "right_elbow_link", "right_lower_arm_pitch_link"),
    "left_wrist": ("left_wrist_roll_link", "left_wrist_yaw_link", "left_end_effector_link", "left_elbow_link"),
    "right_wrist": ("right_wrist_roll_link", "right_wrist_yaw_link", "right_end_effector_link", "right_elbow_link"),
}

TASK_WEIGHTS: dict[str, tuple[float, float]] = {
    "pelvis": (8.0, 5.0),
    "torso": (4.0, 4.5),
    "head": (1.5, 0.8),
    "left_foot": (12.0, 1.8),
    "right_foot": (12.0, 1.8),
    "left_knee": (4.5, 0.0),
    "right_knee": (4.5, 0.0),
    "left_shoulder": (2.2, 0.0),
    "right_shoulder": (2.2, 0.0),
    "left_elbow": (3.2, 0.0),
    "right_elbow": (3.2, 0.0),
    "left_wrist": (6.5, 0.0),
    "right_wrist": (6.5, 0.0),
    "__drag__": (11.0, 0.0),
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
    max_joint_vel: float = 10.0  # rad/s (hinge); <= 0 disables mink.VelocityLimit


@dataclass
class IKResult:
    qpos: np.ndarray
    backend: str
    mean_joint_err: float = 0.0
    converged: bool = True
    warnings: list[str] = field(default_factory=list)
    frame_errs: np.ndarray | None = None
    self_collisions: np.ndarray | None = None
    self_collision_rate: float = 0.0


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


def lowest_vertex_z(
    model: Any,
    data: Any,
    geom_ids: Sequence[int] | None = None,
) -> float:
    """Compute exact lowest mesh/primitive vertex z (ignoring floor planes).

    When ``geom_ids`` is provided, only those geoms (e.g. foot soles) are tested.
    """
    import mujoco

    lowest = math.inf
    verts = getattr(model, "mesh_vert", None)
    indices = geom_ids if geom_ids is not None else range(model.ngeom)
    for g in indices:
        g = int(g)
        if g < 0 or g >= model.ngeom:
            continue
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
            # Exact lowest point of a rotated capsule/cylinder along its local Z axis
            z_half = float(size[1]) * abs(float(xmat[2, 2]))
            if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                lowest = min(lowest, float(xpos[2] - z_half - size[0]))
            else:
                rad_z = float(size[0]) * math.sqrt(max(0.0, 1.0 - float(xmat[2, 2]) ** 2))
                lowest = min(lowest, float(xpos[2] - z_half - rad_z))
        elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            ext_z = (
                abs(float(xmat[2, 0])) * float(size[0])
                + abs(float(xmat[2, 1])) * float(size[1])
                + abs(float(xmat[2, 2])) * float(size[2])
            )
            lowest = min(lowest, float(xpos[2] - ext_z))
        else:
            lowest = min(lowest, float(xpos[2] - float(np.max(size))))
    return float(lowest) if np.isfinite(lowest) else 0.0


def count_self_collisions(model: Any, data: Any) -> int:
    """Count robot-robot contacts (``body1 > 0 and body2 > 0 and body1 != body2``)."""
    ncon = int(getattr(data, "ncon", 0))
    if ncon <= 0:
        return 0
    count = 0
    for ci in range(ncon):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 < 0 or g2 < 0 or g1 >= model.ngeom or g2 >= model.ngeom:
            continue
        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])
        if b1 > 0 and b2 > 0 and b1 != b2:
            count += 1
    return count


def ground_align_qpos(
    model: Any,
    qpos: np.ndarray,
    neutral_z_offset: float = 0.0,
    *,
    data: Any | None = None,
    geom_ids: Sequence[int] | None = None,
) -> np.ndarray:
    """Shift freejoint z so the lowest foot/mesh vertex sits on ``z = neutral_z_offset``."""
    import mujoco

    free_adr: int | None = None
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            free_adr = int(model.jnt_qposadr[j])
            break
    if free_adr is None:
        return qpos
    out = qpos.copy()
    d = data if data is not None else mujoco.MjData(model)
    d.qpos[:] = out
    mujoco.mj_forward(model, d)
    zmin = lowest_vertex_z(model, d, geom_ids=geom_ids)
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

        self._data = mujoco.MjData(self.model)
        for key, bname in self.body_map.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                self._body_ids[key] = bid
        self._mink_limits: list[Any] | None = None
        self._mink_cfg_limits: list[Any] | None = None
        self._neutral_zmin = self._compute_neutral_zmin()

    def _compute_neutral_zmin(self) -> float:
        import mujoco

        self._data.qpos[:] = self.model.qpos0
        mujoco.mj_forward(self.model, self._data)
        return lowest_vertex_z(self.model, self._data)

    def _get_mink_limits(self, include_velocity: bool = True) -> list[Any]:
        import mink
        import mujoco

        if self._mink_cfg_limits is None:
            self._mink_cfg_limits = [mink.ConfigurationLimit(self.model)]
        if not include_velocity:
            return self._mink_cfg_limits
        if self._mink_limits is not None:
            return self._mink_limits
        limits: list[Any] = list(self._mink_cfg_limits)
        max_vel = float(getattr(self.config, "max_joint_vel", 10.0))
        if max_vel > 0.0 and hasattr(mink, "VelocityLimit"):
            vel_map: dict[str, float] = {}
            for j in range(self.model.njnt):
                jt = int(self.model.jnt_type[j])
                if jt in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
                    if jname:
                        vel_map[jname] = min(max_vel, 3.0) if jt == int(mujoco.mjtJoint.mjJNT_SLIDE) else max_vel
            if vel_map:
                try:
                    limits.append(mink.VelocityLimit(self.model, vel_map))
                except Exception:
                    pass
        self._mink_limits = limits
        return self._mink_limits

    @staticmethod
    def _resolve_task_weight(
        key: str,
        override: dict[str, float | tuple[float, float]] | None,
    ) -> tuple[float, float]:
        w_pos, w_ori = TASK_WEIGHTS.get(key, (2.0, 0.0))
        if override and key in override:
            ov = override[key]
            if isinstance(ov, (tuple, list)) and len(ov) >= 2:
                return max(float(ov[0]), 0.0), max(float(ov[1]), 0.0)
            scale = max(float(ov), 0.0)
            return w_pos * scale, w_ori * scale
        return w_pos, w_ori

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

        d = self._data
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

    def count_self_collisions(self, qpos: np.ndarray) -> int:
        """Evaluate robot-robot self-collision contact count for ``qpos``."""
        import mujoco

        d = self._data
        d.qpos[:] = qpos
        mujoco.mj_forward(self.model, d)
        return count_self_collisions(self.model, d)

    def _solve_frame_mink(
        self,
        q_init: np.ndarray,
        targets: dict[str, Any],
        iters: int,
        task_weights_override: dict[str, float | tuple[float, float]] | None = None,
        use_velocity_limit: bool = True,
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
            w_pos, w_ori = self._resolve_task_weight(key, task_weights_override)
            ori_cost = w_ori if rot is not None else 0.0
            if w_pos <= 0.0 and ori_cost <= 0.0:
                continue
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
        limits = self._get_mink_limits(include_velocity=use_velocity_limit)

        dt = max(float(self.config.dt), 1e-3)
        active_targets = {k: targets[k] for k in active_keys}
        for _ in range(max(1, iters)):
            try:
                vel = mink.solve_ik(
                    cfg,
                    tasks,
                    dt,
                    solver=self.config.solver,
                    damping=float(self.config.damping),
                    limits=limits,
                )
            except Exception:
                if len(limits) > 1:
                    limits = self._get_mink_limits(include_velocity=False)
                    vel = mink.solve_ik(
                        cfg,
                        tasks,
                        dt,
                        solver=self.config.solver,
                        damping=float(self.config.damping),
                        limits=limits,
                    )
                else:
                    raise
            if not np.all(np.isfinite(vel)):
                raise RuntimeError("mink 返回非有限速度")
            cfg.integrate_inplace(vel, dt)
            err = self._task_error(cfg.q, active_targets)
            if err < 0.004:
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
        task_weights_override: dict[str, float | tuple[float, float]] | None = None,
    ) -> tuple[np.ndarray, float]:
        import mujoco

        m = self.model
        d = self._data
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
            w_pos, w_ori = self._resolve_task_weight(key, task_weights_override)
            eff_ori = w_ori if rot is not None else 0.0
            if w_pos <= 0.0 and eff_ori <= 0.0:
                continue
            parsed.append((bid, pos, rot, w_pos, eff_ori))

        if not parsed:
            return q, 0.0

        max_step = min(0.5, max(0.08, float(getattr(self.config, "max_joint_vel", 10.0)) * float(self.config.dt)))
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
                    H[dadr, dadr] += self.config.posture_cost
                    rhs[dadr] += self.config.posture_cost * (float(m.qpos0[qadr]) - float(q[qadr]))
            dq = np.linalg.solve(H, rhs)
            dq = np.clip(dq, -max_step, max_step)
            mujoco.mj_integratePos(m, q, dq, 0.8)
            q = clip_qpos_to_limits(m, q)
            if self._task_error(q, targets) < 0.004:
                break

        q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
        q = clip_qpos_to_limits(m, q)
        return q, self._task_error(q, targets)

    def solve_frame(
        self,
        q_init: np.ndarray,
        targets: dict[str, Any],
        iters: int | None = None,
        task_weights_override: dict[str, float | tuple[float, float]] | None = None,
        use_velocity_limit: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Solve one frame of task-space targets -> joint configuration ``qpos``."""
        n_iters = int(iters or self.config.max_iters)
        if self.backend == "mink":
            try:
                q_out, err = self._solve_frame_mink(
                    q_init,
                    targets,
                    iters=n_iters,
                    task_weights_override=task_weights_override,
                    use_velocity_limit=use_velocity_limit,
                )
            except Exception:
                # Fall back to DLS for this frame only (do not permanently disable Mink)
                q_out, err = self._solve_frame_dls(
                    q_init,
                    targets,
                    iters=max(n_iters, 20),
                    task_weights_override=task_weights_override,
                )
        else:
            q_out, err = self._solve_frame_dls(
                q_init,
                targets,
                iters=max(n_iters, 20),
                task_weights_override=task_weights_override,
            )
        if self.config.ground_align:
            q_out = ground_align_qpos(self.model, q_out, neutral_z_offset=0.0, data=self._data)
            q_out = clip_qpos_to_limits(self.model, q_out)
        return q_out, float(err)

    def solve_track(
        self,
        q_init: np.ndarray,
        frame_targets: list[dict[str, Any]],
        frame_weights: list[dict[str, float | tuple[float, float]] | None] | None = None,
    ) -> IKResult:
        """Solve a sequence of frames with warm-started differential IK."""
        q_curr = clip_qpos_to_limits(self.model, np.asarray(q_init, dtype=float))
        n = len(frame_targets)
        out = np.empty((n, q_curr.shape[0]), dtype=float)
        errs = np.zeros(n, dtype=float)
        self_cols = np.zeros(n, dtype=np.int32)
        warnings: list[str] = []
        for idx, targets in enumerate(frame_targets):
            iters = max(self.config.max_iters, 14) if idx == 0 else self.config.max_iters
            w_ov = frame_weights[idx] if (frame_weights is not None and idx < len(frame_weights)) else None
            q_curr, err = self.solve_frame(
                q_curr,
                targets,
                iters=iters,
                task_weights_override=w_ov,
                use_velocity_limit=(idx > 0),
            )
            if not np.all(np.isfinite(q_curr)):
                q_curr = clip_qpos_to_limits(self.model, self.model.qpos0)
                warnings.append(f"frame {idx}: non-finite qpos recovered")
            out[idx] = q_curr
            errs[idx] = float(err)
            self_cols[idx] = int(self.count_self_collisions(q_curr))
        mean_err = float(np.mean(errs)) if n else 0.0
        sc_rate = float(np.mean(self_cols > 0)) if n else 0.0
        return IKResult(
            qpos=out,
            backend=self.backend,
            mean_joint_err=mean_err,
            converged=bool(np.all(np.isfinite(out))),
            warnings=warnings,
            frame_errs=errs,
            self_collisions=self_cols,
            self_collision_rate=sc_rate,
        )

    def solve_body_target(
        self,
        q_init: np.ndarray,
        body_name: str,
        target_pos: np.ndarray,
        *,
        lock_base: bool = True,
        iters: int = 10,
    ) -> tuple[np.ndarray, float]:
        """Interactive single-body 3D target IK (for live viewport EE dragging)."""
        import mujoco

        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"未知刚体: {body_name}")
        pos = np.asarray(target_pos, dtype=float).reshape(3)
        q_curr = clip_qpos_to_limits(self.model, np.asarray(q_init, dtype=float))

        # Preserve current base / stance feet so dragging a hand doesn't launch the robot
        d0 = self._data
        d0.qpos[:] = q_curr
        mujoco.mj_forward(self.model, d0)

        saved_map = dict(self.body_map)
        saved_ids = dict(self._body_ids)
        try:
            self.body_map["__drag__"] = body_name
            self._body_ids["__drag__"] = bid
            targets: dict[str, Any] = {"__drag__": pos}
            if lock_base and "pelvis" in self._body_ids and self._body_ids["pelvis"] != bid:
                pbid = self._body_ids["pelvis"]
                se3 = np.eye(4, dtype=float)
                se3[:3, :3] = d0.xmat[pbid].reshape(3, 3)
                se3[:3, 3] = d0.xpos[pbid]
                targets["pelvis"] = se3
            for foot_key in ("left_foot", "right_foot"):
                fbid = self._body_ids.get(foot_key)
                if fbid is not None and fbid != bid:
                    targets[foot_key] = d0.xpos[fbid].copy()

            orig_ground = self.config.ground_align
            orig_posture = self.config.posture_cost
            self.config.ground_align = False
            self.config.posture_cost = 0.08
            try:
                q_out, _ = self.solve_frame(q_curr, targets, iters=max(4, int(iters)))
            finally:
                self.config.ground_align = orig_ground
                self.config.posture_cost = orig_posture
        finally:
            self.body_map = saved_map
            self._body_ids = saved_ids

        # Re-check target error on the dragged body specifically
        d1 = self._data
        d1.qpos[:] = q_out
        mujoco.mj_forward(self.model, d1)
        err = float(np.linalg.norm(d1.xpos[bid] - pos))
        return q_out, err
