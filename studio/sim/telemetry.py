"""Real-time physics telemetry and compact metrics helpers for ``SimStudio``."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from studio.core.config import safe_float
from .sim_constants import clamp


def compute_telemetry(studio: Any) -> dict[str, Any]:
    """Compute per-foot GRF, CoP, CoM margin, slip, friction cone, tilt, and collisions."""
    import mujoco

    with studio.lock:
        m, d = studio.model, studio.data
        if m is None or d is None:
            return {}
        root_bid = studio._wbc_root_bid if 0 < studio._wbc_root_bid < m.nbody else (1 if m.nbody > 1 else 0)
        com = np.asarray(d.subtree_com[root_bid], dtype=float)
        upright = float(studio._upright_z())
        tilt_deg = math.degrees(math.acos(clamp(upright, -1.0, 1.0)))

        left_grf = 0.0
        right_grf = 0.0
        total_grf = 0.0
        cop_num = np.zeros(2, dtype=float)
        cop_den = 0.0
        self_col = 0
        max_fric_util = 0.0
        foot_contact_bids: set[int] = set()

        plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
        cf = np.zeros(6, dtype=np.float64)
        mu_eff = max(float(studio.friction_mu), 0.02)

        for i in range(int(d.ncon)):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 in studio._robot_body_ids and b2 in studio._robot_body_ids:
                self_col += 1
                continue
            is_floor_1 = b1 == 0 or int(m.geom_type[g1]) == plane_t or b1 == studio._ramp_body_id
            is_floor_2 = b2 == 0 or int(m.geom_type[g2]) == plane_t or b2 == studio._ramp_body_id
            if not (is_floor_1 or is_floor_2):
                continue
            other_b = b2 if is_floor_1 else b1
            if other_b not in studio._robot_body_ids:
                continue
            mujoco.mj_contactForce(m, d, i, cf)
            fn = float(max(0.0, cf[0]))
            ft = float(math.hypot(float(cf[1]), float(cf[2])))
            total_grf += fn
            if fn > 1e-2:
                cop_num += np.asarray(con.pos[:2], dtype=float) * fn
                cop_den += fn
                max_fric_util = max(max_fric_util, ft / max(mu_eff * fn, 1e-3))
                foot_contact_bids.add(other_b)
            bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b) or "").lower()
            if any(tok in bname for tok in ("left", "l_foot", "lfoot", "fl_", "rl_")):
                left_grf += fn
            elif any(tok in bname for tok in ("right", "r_foot", "rfoot", "fr_", "rr_")):
                right_grf += fn

        cop_xyz: list[float] | None = (
            [round(float(cop_num[0] / cop_den), 4), round(float(cop_num[1] / cop_den), 4), 0.0]
            if cop_den > 1e-2
            else None
        )

        # Foot slip speed (m/s) among bodies currently touching the floor
        foot_slip = 0.0
        vel6 = np.zeros(6, dtype=np.float64)
        for fbid in foot_contact_bids:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, fbid, vel6, 0)
            slip_xy = float(math.hypot(float(vel6[3]), float(vel6[4])))
            if slip_xy > foot_slip:
                foot_slip = slip_xy

        # CoM stability margin (cm) relative to bipedal foot support segment + foot half-length
        com_xy = com[:2]
        if studio._wbc_lfoot_bid >= 0 and studio._wbc_rfoot_bid >= 0:
            p_l = np.asarray(d.xpos[studio._wbc_lfoot_bid][:2], dtype=float)
            p_r = np.asarray(d.xpos[studio._wbc_rfoot_bid][:2], dtype=float)
            seg = p_r - p_l
            seg_len2 = float(np.dot(seg, seg))
            if seg_len2 > 1e-6:
                proj = clamp(float(np.dot(com_xy - p_l, seg) / seg_len2), 0.0, 1.0)
                closest = p_l + proj * seg
            else:
                closest = 0.5 * (p_l + p_r)
            dist_m = float(np.linalg.norm(com_xy - closest))
            com_margin_cm = (0.11 - dist_m) * 100.0
        elif cop_xyz is not None:
            dist_m = float(np.linalg.norm(com_xy - np.asarray(cop_xyz[:2], dtype=float)))
            com_margin_cm = (0.12 - dist_m) * 100.0
        else:
            com_margin_cm = 0.0

        peak_torque = (
            safe_float(np.max(np.abs(d.actuator_force)), 0.0, 2)
            if (m.nu > 0 and d.actuator_force.size > 0)
            else 0.0
        )
        return {
            "left_grf_n": safe_float(left_grf, 0.0, 2),
            "right_grf_n": safe_float(right_grf, 0.0, 2),
            "total_grf_n": safe_float(total_grf, 0.0, 2),
            "cop_xyz": [safe_float(v, 0.0, 4) for v in cop_xyz] if cop_xyz is not None else None,
            "com_xyz": [safe_float(v, 0.0, 4) for v in com],
            "com_margin_cm": safe_float(com_margin_cm, 0.0, 2),
            "foot_slip_mps": safe_float(foot_slip, 0.0, 4),
            "friction_utilization": safe_float(clamp(max_fric_util, 0.0, 2.0), 0.0, 3),
            "tilt_deg": safe_float(tilt_deg, 0.0, 2),
            "self_collision_count": int(self_col),
            "peak_torque_nm": peak_torque,
            "base_z": safe_float(studio.current_base_z(), 0.0, 4),
            "fell": bool(studio.fell),
            "upright_z": safe_float(upright, 1.0, 4),
            "contacts_count": int(d.ncon),
            "environment": studio.get_environment(),
            "arena_stats": studio.arena_session.get_scorecard(),
        }


def compute_metrics(studio: Any) -> dict[str, Any]:
    """Compute compact live simulation health metrics for WS frames & REST state."""
    finite = bool(
        studio.model is not None
        and np.all(np.isfinite(studio.data.qpos))
        and np.all(np.isfinite(studio.data.qvel))
    )
    com_bid = 1 if (studio.model is not None and studio.model.nbody > 1) else 0
    com_xyz = (
        [safe_float(v, 0.0, 3) for v in studio.data.subtree_com[com_bid]]
        if studio.data is not None and studio.model is not None
        else [0.0, 0.0, 0.0]
    )
    peak_torque = (
        safe_float(np.max(np.abs(studio.data.actuator_force)), 0.0, 2)
        if (studio.model is not None and studio.model.nu > 0 and studio.data is not None)
        else 0.0
    )
    return {
        "base_z": safe_float(studio.current_base_z(), 0.0, 4),
        "fell": bool(studio.fell),
        "finite": finite,
        "steps": int(studio.steps),
        "contacts_count": int(studio.data.ncon) if studio.data is not None else 0,
        "com_xyz": com_xyz,
        "peak_torque_nm": peak_torque,
        "active_action": studio.action.as_dict() if studio.action else None,
        "control_mode": studio.control_mode,
        "model_id": studio.model_id,
        "error": studio.last_error,
    }
