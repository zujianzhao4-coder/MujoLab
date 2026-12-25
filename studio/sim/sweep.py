"""Scientific Robotics Simulation Primitives for Agent2Sim (v3.5).

Provides five fast, verifiable, isolated scientific primitives:
1. ``capture_sim_filmstrip``: Multi-view / multi-timestamp annotated diagnostic contact-sheet PNG.
2. ``get_joint_diagnostics``: Ranked per-joint torque saturation & joint-limit proximity diagnostics.
3. ``run_dr_robustness_sweep``: Isolated 2D Domain Randomization grid & 8-direction polar push recovery sweeps.
4. ``audit_mjcf_asset``: Menagerie-grade static + 1.0s dynamic MJCF physical asset auditor.
5. ``audit_sim2sim_contract``: 3-second community Sim2Sim triage checklist (Zero-Action hold probe,
   joint-order alignment, obs/action/decimation/gravity contract, and MuJoCo solver fingerprint).
"""

from __future__ import annotations

import base64
import io
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import EXPORTS_DIR, ROOT_DIR, ensure_dir, finite_float
from studio.core.registry import MODEL_BY_ID, get_model_spec
from studio.core.render import OffscreenRenderer
from studio.rl.sim2real import (
    _extract_contract,
    _get_physics_fingerprint,
    _probe_onnx_model,
    _read_json_optional,
    locate_policy_run,
)
from studio.sim.curriculum import apply_environment_to_studio
from studio.sim.engine import (
    DEFAULT_DISTANCE_BY_TYPE,
    SimStudio,
    robot_type_of,
)

_SUPPORTED_VIEWS = ("front", "side", "hero", "back", "top")

_DEFAULT_SWEEP_AXES: dict[str, list[float]] = {
    "friction_mu": [0.1, 0.3, 0.6, 0.9],
    "push_force_n": [40.0, 70.0, 100.0, 130.0],
    "kp": [60.0, 120.0, 180.0, 260.0],
    "kd": [2.0, 8.0, 14.0, 24.0],
    "gravity_z": [-1.62, -3.72, -9.81, -14.0],
    "slope_deg": [0.0, 5.0, 10.0, 15.0],
    "wind_n": [0.0, 15.0, 35.0, 60.0],
    "payload_kg": [0.0, 4.0, 8.0, 14.0],
    "push_dir_deg": [0.0, 90.0, 180.0, 270.0],
}

_AXIS_BOUNDS: dict[str, tuple[float, float]] = {
    "friction_mu": (0.02, 2.5),
    "push_force_n": (0.0, 350.0),
    "kp": (10.0, 400.0),
    "kd": (0.5, 40.0),
    "gravity_z": (-25.0, 0.0),
    "slope_deg": (-25.0, 25.0),
    "wind_n": (-120.0, 120.0),
    "payload_kg": (0.0, 30.0),
    "push_dir_deg": (-360.0, 360.0),
}

_POLAR_ANGLES_DEG: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
_DEFAULT_POLAR_FORCES_N: tuple[float, ...] = (40.0, 70.0, 100.0, 130.0, 160.0)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _actuator_torque_limit(model: Any, act_info: dict[str, Any]) -> float:
    ai = int(act_info["index"])
    jid = int(act_info["jid"])
    if bool(model.actuator_forcelimited[ai]):
        lo, hi = float(model.actuator_forcerange[ai, 0]), float(model.actuator_forcerange[ai, 1])
        lim = max(abs(lo), abs(hi))
        if math.isfinite(lim) and lim > 1e-6:
            return lim
    if act_info.get("mode") == "torque" and bool(act_info.get("limited")):
        lim = max(abs(float(act_info.get("lo", 0.0))), abs(float(act_info.get("hi", 0.0))))
        if math.isfinite(lim) and lim > 1e-6:
            return lim
    if hasattr(model, "jnt_actfrclimited") and 0 <= jid < int(model.njnt) and bool(model.jnt_actfrclimited[jid]):
        lo, hi = float(model.jnt_actfrcrange[jid, 0]), float(model.jnt_actfrcrange[jid, 1])
        lim = max(abs(lo), abs(hi))
        if math.isfinite(lim) and lim > 1e-6:
            return lim
    lo, hi = float(model.actuator_forcerange[ai, 0]), float(model.actuator_forcerange[ai, 1])
    lim = max(abs(lo), abs(hi))
    if math.isfinite(lim) and lim > 1e-6:
        return lim
    return 150.0


def _check_torque_saturation(sim: SimStudio) -> tuple[bool, float]:
    """Return ``(any_saturated, max_sat_pct)`` across all actuated joints."""
    m, d = sim.model, sim.data
    if m is None or d is None or int(m.nu) <= 0:
        return False, 0.0
    max_sat = 0.0
    for info in sim._actuators.values():
        ai = int(info["index"])
        lim = _actuator_torque_limit(m, info)
        if lim <= 1e-6:
            continue
        tau = abs(float(d.actuator_force[ai]))
        sat = min(100.0, (tau / lim) * 100.0)
        if sat > max_sat:
            max_sat = sat
    return max_sat >= 95.0, round(max_sat, 1)


def _view_camera_angles(view: str, front_az: float, robot_type: str) -> tuple[float, float, float]:
    base_dist = float(DEFAULT_DISTANCE_BY_TYPE.get(robot_type, 2.9))
    key = str(view or "front").strip().lower()
    if key == "side":
        return (front_az - 90.0) % 360.0, -8.0, base_dist
    if key == "back":
        return (front_az + 180.0) % 360.0, -10.0, base_dist
    if key == "top":
        return front_az, -78.0, base_dist * 1.15
    if key == "hero":
        return (front_az - 26.0) % 360.0, (-12.0 if robot_type != "hand" else -18.0), base_dist
    return front_az, -8.0, base_dist


# ---------------------------------------------------------------------------
# 1. Diagnostic Filmstrip Contact Sheet
# ---------------------------------------------------------------------------
def capture_sim_filmstrip(
    studio: Any,
    *,
    views: tuple[str, ...] | list[str] = ("front", "side"),
    num_frames: int = 4,
    duration_s: float = 0.8,
    exports_dir: Path | None = None,
    include_base64: bool = False,
    gl_dispatch: Any = None,
) -> dict[str, Any]:
    """Render an annotated multi-view / multi-timestamp diagnostic contact-sheet PNG.

    Steps an isolated ephemeral copy of ``studio`` so the live viewport and GL thread
    are never mutated or blocked. Saves directly under ``exports/`` so
    ``/api/exports/<filename>`` serves it immediately.
    """
    import mujoco
    from PIL import Image, ImageDraw

    n_frames = max(1, min(int(num_frames), 8))
    dur = max(0.0, min(float(duration_s), 5.0))
    raw_views = [str(v).strip().lower() for v in (views or ("front", "side")) if str(v).strip()]
    view_list = [v for v in raw_views if v in _SUPPORTED_VIEWS][:3] or ["front"]

    # Snapshot live studio safely under lock
    with studio.lock:
        model_id = str(studio.model_id)
        control_mode = str(studio.control_mode)
        params = dict(studio.params())
        env_cfg = dict(studio.get_environment()) if hasattr(studio, "get_environment") else {}
        robot_nq = int(getattr(studio, "_robot_nq", studio.model.nq))
        robot_nv = int(getattr(studio, "_robot_nv", studio.model.nv))
        qpos_snap = np.asarray(studio.data.qpos[:robot_nq], dtype=float).copy()
        qvel_snap = np.asarray(studio.data.qvel[:robot_nv], dtype=float).copy()
        ctrl_snap = np.asarray(studio.data.ctrl, dtype=float).copy() if int(studio.model.nu) > 0 else np.zeros(0)
        target_snap = dict(getattr(studio, "_target", {}))
        overlays_snap = dict(getattr(studio, "overlays", {}))
        look_snap = studio.look.copy()
        front_az = float(studio._robot_front_azimuth())
        active_action = studio.action
        action_kind = getattr(active_action, "kind", None) if active_action is not None else None
        action_id = getattr(active_action, "action_id", None) if active_action is not None else None
        action_t = float(getattr(active_action, "t", 0.0)) if active_action is not None else 0.0
        motions_dir = getattr(studio, "motions_dir", None)

    robot_type = robot_type_of(model_id)
    tile_w, tile_h = 320, 240
    header_h = 30

    sim = SimStudio(
        model_id=model_id,
        control_mode=control_mode,
        width=tile_w,
        height=tile_h,
        motions_dir=motions_dir,
        look=look_snap,
    )
    renderer: OffscreenRenderer | None = None

    def _run_gl(fn: Any) -> Any:
        return gl_dispatch(fn) if callable(gl_dispatch) else fn()

    try:
        std_params = {
            k: params[k]
            for k in ("gravity_preset", "gravity_z", "speed", "kp", "kd")
            if params.get(k) is not None
        }
        if std_params:
            sim.set_params(**std_params)
        if env_cfg:
            apply_environment_to_studio(sim, env_cfg)
        sim.set_overlays(**overlays_snap)

        # Replay active action if preset/motion
        if action_kind == "preset" and action_id:
            try:
                sim.play_action(str(action_id), loop=True)
                if sim.action is not None:
                    sim.action.t = action_t
            except Exception:
                pass
        elif action_kind == "motion" and action_id:
            try:
                sim.play_motion(str(action_id), loop=True)
                if sim.action is not None:
                    sim.action.t = action_t
            except Exception:
                pass

        # Restore exact live robot generalized state even when live studio has props
        sim_robot_nq = int(getattr(sim, "_robot_nq", sim.model.nq))
        sim_robot_nv = int(getattr(sim, "_robot_nv", sim.model.nv))
        if qpos_snap.size > 0 and qpos_snap.size <= sim_robot_nq:
            sim.data.qpos[: qpos_snap.size] = qpos_snap
        if qvel_snap.size > 0 and qvel_snap.size <= sim_robot_nv:
            sim.data.qvel[: qvel_snap.size] = qvel_snap
        if ctrl_snap.size == int(sim.model.nu) and ctrl_snap.size > 0:
            sim.data.ctrl[:] = ctrl_snap
        if target_snap:
            for k, v in target_snap.items():
                if k in sim._target:
                    sim._target[k] = float(v)
        mujoco.mj_forward(sim.model, sim.data)

        renderer = _run_gl(lambda: OffscreenRenderer(sim.model, height=tile_h, width=tile_w, look=look_snap))
        center, radius = sim._movable_bounds()

        is_static = control_mode == "paused" or dur <= 1e-4 or n_frames == 1
        dt_step = 0.0 if is_static else (dur / float(n_frames - 1))

        # Capture tiles: grid[row_view][col_frame]
        grid_tiles: list[list[Image.Image]] = [[] for _ in view_list]
        frame_metrics: list[dict[str, Any]] = []
        observed_failures: set[str] = set()

        for col_idx in range(n_frames):
            t_cur = round(col_idx * dt_step, 3)
            if col_idx > 0 and dt_step > 1e-6:
                sub_chunks = max(1, int(math.ceil(dt_step / 0.02)))
                chunk_dt = dt_step / float(sub_chunks)
                for _ in range(sub_chunks):
                    sim.advance(chunk_dt)

            tel = sim.telemetry()
            tilt_deg = float(tel.get("tilt_deg", 0.0))
            left_grf = float(tel.get("left_grf_n", 0.0))
            right_grf = float(tel.get("right_grf_n", 0.0))
            peak_tau = float(tel.get("peak_torque_nm", 0.0))
            base_z = float(tel.get("base_z", 0.0))
            self_col = int(tel.get("self_collision_count", 0))
            fell = bool(tel.get("fell", False))
            if robot_type == "humanoid" and base_z > 0.0 and base_z < 0.35:
                fell = True
            tau_sat, max_sat_pct = _check_torque_saturation(sim)

            f_tags: list[str] = []
            if fell:
                f_tags.append("fell")
                observed_failures.add("fell")
            if robot_type == "humanoid" and tilt_deg >= 25.0:
                f_tags.append("high_tilt")
                observed_failures.add("high_tilt")
            if self_col > 0:
                f_tags.append("self_contact")
                observed_failures.add("self_contact")
            if tau_sat:
                f_tags.append("torque_saturation")
                observed_failures.add("torque_saturation")
            if not f_tags:
                f_tags.append("upright_ok")

            frame_metrics.append(
                {
                    "frame_index": col_idx,
                    "t_s": t_cur,
                    "base_z": round(base_z, 4),
                    "tilt_deg": round(tilt_deg, 2),
                    "left_grf_n": round(left_grf, 1),
                    "right_grf_n": round(right_grf, 1),
                    "peak_torque_nm": round(peak_tau, 2),
                    "torque_sat_pct": max_sat_pct,
                    "self_collision_count": self_col,
                    "fell": fell,
                    "tags": f_tags,
                }
            )

            badge_text = "OK" if f_tags == ["upright_ok"] else ",".join(f_tags[:2]).upper()
            badge_bg = (22, 138, 86) if f_tags == ["upright_ok"] else ((204, 51, 51) if fell else (212, 130, 18))

            for row_idx, view_name in enumerate(view_list):
                az, el, dist_scale = _view_camera_angles(view_name, front_az, robot_type)
                rgb = _run_gl(
                    lambda _az=az, _el=el, _ds=dist_scale: renderer.render(  # type: ignore[union-attr]
                        sim.data,
                        center=center,
                        radius=radius,
                        azimuth=_az,
                        elevation=_el,
                        distance_scale=_ds,
                        look=look_snap,
                        overlays=overlays_snap,
                    )
                )
                img = Image.fromarray(rgb)
                draw = ImageDraw.Draw(img)

                # Top HUD strip
                draw.rectangle([(0, 0), (tile_w, 20)], fill=(18, 24, 34))
                draw.text((6, 4), f"t={t_cur:.2f}s | {view_name}", fill=(240, 244, 248))
                badge_w = min(130, max(36, len(badge_text) * 6 + 12))
                draw.rectangle([(tile_w - badge_w - 4, 2), (tile_w - 4, 18)], fill=badge_bg)
                draw.text((tile_w - badge_w + 2, 4), badge_text[:18], fill=(255, 255, 255))

                # Bottom telemetry strip
                draw.rectangle([(0, tile_h - 20), (tile_w, tile_h)], fill=(18, 24, 34))
                hud_line = f"tilt:{tilt_deg:.1f}deg GRF:{left_grf:.0f}/{right_grf:.0f}N tau:{peak_tau:.1f}Nm"
                draw.text((6, tile_h - 16), hud_line, fill=(226, 232, 240))

                grid_tiles[row_idx].append(img)

        failure_tags = sorted(observed_failures) if observed_failures else ["upright_ok"]

        # Composite horizontal contact sheet
        sheet_w = tile_w * n_frames
        sheet_h = header_h + tile_h * len(view_list)
        sheet = Image.new("RGB", (sheet_w, sheet_h), color=(246, 248, 251))
        sdraw = ImageDraw.Draw(sheet)
        sdraw.rectangle([(0, 0), (sheet_w, header_h)], fill=(20, 26, 36))
        summary_hdr = (
            f"Filmstrip | model={model_id} | mode={control_mode} | "
            f"frames={n_frames} | dur={dur:.2f}s | tags={','.join(failure_tags)}"
        )
        sdraw.text((10, 8), summary_hdr, fill=(242, 246, 250))

        for r_idx, row_imgs in enumerate(grid_tiles):
            for c_idx, tile_img in enumerate(row_imgs):
                sheet.paste(tile_img, (c_idx * tile_w, header_h + r_idx * tile_h))

        out_root = ensure_dir(Path(exports_dir) if exports_dir is not None else EXPORTS_DIR)
        safe_model = re.sub(r"[^A-Za-z0-9_-]+", "_", model_id).strip("_") or "sim"
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"filmstrip_{safe_model}_{ts}.png"
        out_path = (out_root / filename).resolve()
        if out_path.exists():
            ms = int((time.time() % 1.0) * 1000)
            filename = f"filmstrip_{safe_model}_{ts}_{ms:03d}.png"
            out_path = (out_root / filename).resolve()
        if not out_path.is_relative_to(out_root.resolve()):
            raise ValueError("非法导出路径")

        sheet.save(out_path, format="PNG", optimize=True)
        size_bytes = int(out_path.stat().st_size)

        result: dict[str, Any] = {
            "ok": True,
            "model_id": model_id,
            "control_mode": control_mode,
            "views": view_list,
            "num_frames": n_frames,
            "duration_s": round(dur, 3),
            "filename": filename,
            "path": str(out_path),
            "url": f"/api/exports/{filename}",
            "download_url": f"/api/exports/{filename}",
            "size_bytes": size_bytes,
            "width": int(sheet.width),
            "height": int(sheet.height),
            "failure_tags": failure_tags,
            "frame_metrics": frame_metrics,
        }

        if include_base64:
            thumb = sheet.copy()
            thumb.thumbnail((768, 768), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=82, optimize=True)
            result["image_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            result["image_mime"] = "image/jpeg"
            result["thumb_width"] = int(thumb.width)
            result["thumb_height"] = int(thumb.height)

        return result
    finally:
        if renderer is not None:
            try:
                _run_gl(renderer.close)
            except Exception:
                pass
        sim.close()


# ---------------------------------------------------------------------------
# 2. Per-Joint Torque & Limit Margin Diagnostics
# ---------------------------------------------------------------------------
def get_joint_diagnostics(studio: Any, *, top_k: int = 8) -> dict[str, Any]:
    """Inspect per-joint torque saturation, velocity, and joint-limit margins."""
    with studio.lock:
        m, d = studio.model, studio.data
        if m is None or d is None:
            raise RuntimeError("仿真模型尚未初始化")

        tel = studio.telemetry()
        rows: list[dict[str, Any]] = []
        for jname, qadr in studio._qposadr.items():
            dadr = int(studio._dofadr[jname])
            qpos = float(d.qpos[qadr])
            qvel = float(d.qvel[dadr])
            lo, hi = studio._range[jname]
            limit_margin = min(qpos - float(lo), float(hi) - qpos)
            at_limit = bool((hi - lo) > 0.05 and limit_margin <= 0.035)

            act_info = studio._actuators.get(jname)
            if act_info is not None:
                ai = int(act_info["index"])
                torque_nm = float(d.actuator_force[ai])
                torque_lim = _actuator_torque_limit(m, act_info)
                torque_sat_pct = min(100.0, (abs(torque_nm) / max(torque_lim, 1e-6)) * 100.0) if torque_lim > 0 else 0.0
            else:
                torque_nm = float(d.qfrc_actuator[dadr])
                torque_lim = 0.0
                torque_sat_pct = 0.0

            rows.append(
                {
                    "name": jname,
                    "qpos": round(qpos, 4),
                    "qvel": round(qvel, 4),
                    "torque_nm": round(torque_nm, 2),
                    "torque_limit_nm": round(torque_lim, 2),
                    "torque_sat_pct": round(torque_sat_pct, 1),
                    "range": [round(float(lo), 4), round(float(hi), 4)],
                    "limit_margin_rad": round(limit_margin, 4),
                    "at_limit": at_limit,
                }
            )

        rows_sorted = sorted(
            rows,
            key=lambda r: (
                -float(r["torque_sat_pct"]),
                -int(bool(r["at_limit"])),
                float(r["limit_margin_rad"]),
                -abs(float(r["torque_nm"])),
            ),
        )
        k = max(1, min(int(top_k), len(rows_sorted))) if rows_sorted else 0

        peak_joint_row = max(rows, key=lambda r: abs(float(r["torque_nm"])), default=None)
        worst_limit_row = min(rows, key=lambda r: float(r["limit_margin_rad"]), default=None)

        return {
            "ok": True,
            "model_id": str(studio.model_id),
            "control_mode": str(studio.control_mode),
            "joints": rows_sorted[:k],
            "total_joints": len(rows),
            "at_limit_count": sum(1 for r in rows if r["at_limit"]),
            "saturated_count": sum(1 for r in rows if float(r["torque_sat_pct"]) >= 85.0),
            "com_margin_cm": float(tel.get("com_margin_cm", 0.0)),
            "foot_slip_mps": float(tel.get("foot_slip_mps", 0.0)),
            "self_collision_count": int(tel.get("self_collision_count", 0)),
            "tilt_deg": float(tel.get("tilt_deg", 0.0)),
            "peak_torque_nm": float(tel.get("peak_torque_nm", 0.0)),
            "peak_torque_joint": (
                {
                    "name": peak_joint_row["name"],
                    "torque_nm": peak_joint_row["torque_nm"],
                    "torque_limit_nm": peak_joint_row["torque_limit_nm"],
                    "torque_sat_pct": peak_joint_row["torque_sat_pct"],
                }
                if peak_joint_row is not None
                else None
            ),
            "worst_limit_joint": (
                {
                    "name": worst_limit_row["name"],
                    "limit_margin_rad": worst_limit_row["limit_margin_rad"],
                    "range": worst_limit_row["range"],
                    "at_limit": worst_limit_row["at_limit"],
                }
                if worst_limit_row is not None
                else None
            ),
        }


# ---------------------------------------------------------------------------
# 3. Domain Randomization 2D Grid & 8-Direction Polar Push Recovery Sweep
# ---------------------------------------------------------------------------
def _resolve_axis_values(axis: str, values: list[float] | None) -> list[float]:
    if axis not in _DEFAULT_SWEEP_AXES:
        raise ValueError(f"不支持的扫描参数轴: {axis!r}，可选: {', '.join(sorted(_DEFAULT_SWEEP_AXES.keys()))}")
    lo, hi = _AXIS_BOUNDS[axis]
    if values is None:
        return list(_DEFAULT_SWEEP_AXES[axis])
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        raise ValueError(f"参数轴 {axis} 的取值列表不能为空")
    if len(values) > 6:
        raise ValueError(f"参数轴 {axis} 最多支持 6 个采样点（收到 {len(values)} 个）")
    return [finite_float(v, axis, lo=lo, hi=hi) for v in values]


def _run_ephemeral_sweep_rollout(
    sim: SimStudio,
    *,
    orig_friction: np.ndarray,
    orig_gravity: np.ndarray,
    orig_body_mass: np.ndarray,
    payload_bid: int,
    overrides: dict[str, float],
    duration_s: float,
    seeds: int,
) -> dict[str, Any]:
    import mujoco

    m = sim.model
    root_bid = int(m.jnt_bodyid[sim._free_joint]) if sim._free_joint is not None else (1 if m.nbody > 1 else 0)
    sub_dt = max(float(sim._sub_dt), 1e-4)
    sample_dt = 0.02
    substeps = max(1, int(round(sample_dt / sub_dt)))
    n_samples = max(8, int(round(duration_s / sample_dt)))

    all_survived = True
    worst_tilt = 0.0
    worst_torque = 0.0
    final_zs: list[float] = []

    push_force = float(overrides.get("push_force_n", 0.0))
    push_dir = float(overrides.get("push_dir_deg", 90.0))
    wind_n = float(overrides.get("wind_n", 0.0))
    payload_kg = float(overrides.get("payload_kg", 0.0))

    for seed_idx in range(seeds):
        # Cleanly restore physics baseline before each trial
        m.geom_friction[:] = orig_friction
        m.opt.gravity[:] = orig_gravity
        m.body_mass[:] = orig_body_mass
        if payload_kg > 0.0 and 0 < payload_bid < int(m.nbody):
            m.body_mass[payload_bid] = float(orig_body_mass[payload_bid]) + payload_kg
        mujoco.mj_setConst(m, sim.data)

        sim.control_mode = "pd_servo"
        sim.kp = float(overrides.get("kp", 140.0))
        sim.kd = float(overrides.get("kd", 12.0))
        sim.gravity_z = float(overrides.get("gravity_z", -9.81))
        sim.friction_mu = float(overrides.get("friction_mu", 0.90))
        sim.slope_deg = float(overrides.get("slope_deg", 0.0))
        sim.wind_n = wind_n
        sim.fell = False
        sim.steps = 0
        sim._push_state = None
        sim._perturb_state = None
        sim.action = None
        sim._sync_position_actuator_gains(free_mode=False)
        sim._init_standing()

        apply_environment_to_studio(
            sim,
            {
                "gravity_z": sim.gravity_z,
                "friction_mu": sim.friction_mu,
                "slope_deg": sim.slope_deg,
                "wind_n": wind_n,
            },
        )

        if seed_idx > 0:
            rng = np.random.default_rng(1000 + seed_idx)
            for adr in sim._qposadr.values():
                sim.data.qpos[adr] += float(rng.normal(0.0, 0.004))
            mujoco.mj_forward(sim.model, sim.data)

        pushed = False
        push_at = min(0.14, duration_s * 0.25)
        seed_max_tilt = 0.0
        seed_peak_torque = 0.0

        for k in range(n_samples):
            t_cur = k * sample_dt
            if push_force > 0.0 and not pushed and t_cur >= push_at:
                sim.apply_push_impulse(force_n=push_force, direction_deg=push_dir, duration_s=0.14)
                pushed = True

            for _ in range(substeps):
                sim._substep(sub_dt)
                if abs(wind_n) > 1e-3 and root_bid > 0:
                    sim.data.xfrc_applied[root_bid, 1] += wind_n

            upright = float(sim._upright_z())
            tilt = math.degrees(math.acos(_clamp(upright, -1.0, 1.0)))
            pk_t = (
                float(np.max(np.abs(sim.data.actuator_force)))
                if (int(m.nu) > 0 and sim.data.actuator_force.size > 0)
                else 0.0
            )
            if tilt > seed_max_tilt:
                seed_max_tilt = tilt
            if pk_t > seed_peak_torque:
                seed_peak_torque = pk_t
            if sim.fell or not bool(np.all(np.isfinite(sim.data.qpos))):
                sim.fell = True
                break

        survived_seed = (not sim.fell) and bool(np.all(np.isfinite(sim.data.qpos))) and seed_max_tilt < 50.0
        all_survived = all_survived and survived_seed
        worst_tilt = max(worst_tilt, seed_max_tilt)
        worst_torque = max(worst_torque, seed_peak_torque)
        final_zs.append(float(sim.current_base_z()))

    mean_final_z = float(np.mean(final_zs)) if final_zs else 0.0
    if not all_survived:
        cell_score = 0.0
    else:
        cell_score = _clamp(100.0 - worst_tilt * 2.2 - max(0.0, worst_torque - 180.0) * 0.15, 5.0, 100.0)

    return {
        "survived": bool(all_survived),
        "max_tilt_deg": round(worst_tilt, 2),
        "peak_torque_nm": round(worst_torque, 2),
        "final_z": round(mean_final_z, 4),
        "score": round(cell_score, 1),
    }


def run_dr_robustness_sweep(
    model_id: str = "robotera_l7",
    *,
    mode: str = "grid",
    axis_x: str = "friction_mu",
    axis_y: str = "push_force_n",
    values_x: list[float] | None = None,
    values_y: list[float] | None = None,
    duration_s: float = 1.0,
    seeds: int = 1,
) -> dict[str, Any]:
    """Run an isolated MuJoCo Domain Randomization robustness sweep.

    - ``mode="grid"``: 2D parameter grid sweep (e.g. ``friction_mu × push_force_n`` or ``kp × kd``).
    - ``mode="polar_push"``: 8-direction polar push recovery envelope (0°..315°).
    """
    import mujoco

    clean_model = str(model_id or "robotera_l7").strip()
    if clean_model not in MODEL_BY_ID:
        raise ValueError(f"未知模型: {clean_model!r}")
    clean_mode = str(mode or "grid").strip().lower()
    if clean_mode not in ("grid", "polar_push"):
        raise ValueError(f"不支持的扫描模式: {mode!r}（可选 grid / polar_push）")

    dur = finite_float(duration_s, "duration_s", lo=0.3, hi=5.0)
    n_seeds = max(1, min(int(seeds), 3))

    sim = SimStudio(model_id=clean_model, control_mode="pd_servo")
    try:
        m = sim.model
        orig_friction = np.asarray(m.geom_friction, dtype=float).copy()
        orig_gravity = np.asarray(m.opt.gravity, dtype=float).copy()
        orig_body_mass = np.asarray(m.body_mass, dtype=float).copy()

        payload_bid = -1
        for cand in ("torso_link", "waist_pitch_link", "pelvis", "base_link"):
            idx = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand))
            if idx > 0:
                payload_bid = idx
                break
        if payload_bid < 0:
            payload_bid = 1 if int(m.nbody) > 1 else 0

        if clean_mode == "grid":
            vals_x = _resolve_axis_values(axis_x, values_x)
            vals_y = _resolve_axis_values(axis_y, values_y)
            need_probe_push = axis_x != "push_force_n" and axis_y != "push_force_n"

            matrix: list[list[dict[str, Any]]] = []
            survived_count = 0
            failed_points: list[tuple[float, float]] = []

            for yv in vals_y:
                row_cells: list[dict[str, Any]] = []
                for xv in vals_x:
                    ov: dict[str, float] = {axis_x: float(xv), axis_y: float(yv)}
                    if need_probe_push:
                        ov["push_force_n"] = 60.0
                    cell = _run_ephemeral_sweep_rollout(
                        sim,
                        orig_friction=orig_friction,
                        orig_gravity=orig_gravity,
                        orig_body_mass=orig_body_mass,
                        payload_bid=payload_bid,
                        overrides=ov,
                        duration_s=dur,
                        seeds=n_seeds,
                    )
                    cell_entry = {"x": round(float(xv), 4), "y": round(float(yv), 4), **cell}
                    row_cells.append(cell_entry)
                    if cell["survived"]:
                        survived_count += 1
                    else:
                        failed_points.append((float(xv), float(yv)))
                matrix.append(row_cells)

            total_cells = len(vals_x) * len(vals_y)
            pass_rate = survived_count / float(max(total_cells, 1))
            if not failed_points:
                summary = (
                    f"全网格 {total_cells}/{total_cells} 工况全部稳定通过"
                    f"（{axis_x}∈[{min(vals_x):g}, {max(vals_x):g}], "
                    f"{axis_y}∈[{min(vals_y):g}, {max(vals_y):g}]）。"
                )
            else:
                fx_vals = sorted({p[0] for p in failed_points})
                fy_vals = sorted({p[1] for p in failed_points})
                summary = (
                    f"通过率 {pass_rate * 100.0:.1f}%（{survived_count}/{total_cells}），"
                    f"失稳边界集中于 {axis_x}∈[{min(fx_vals):g}, {max(fx_vals):g}] × "
                    f"{axis_y}∈[{min(fy_vals):g}, {max(fy_vals):g}]。"
                )

            return {
                "ok": True,
                "mode": "grid",
                "model_id": clean_model,
                "axis_x": axis_x,
                "axis_y": axis_y,
                "values_x": [round(float(v), 4) for v in vals_x],
                "values_y": [round(float(v), 4) for v in vals_y],
                "matrix": matrix,
                "pass_rate": round(pass_rate, 4),
                "survived_count": survived_count,
                "total_cells": total_cells,
                "duration_s": round(dur, 3),
                "seeds": n_seeds,
                "failure_boundary_summary": summary,
            }

        # mode == "polar_push": 8-direction push recovery envelope
        if values_x is not None:
            forces = sorted(set(_resolve_axis_values("push_force_n", values_x)))
        else:
            forces = list(_DEFAULT_POLAR_FORCES_N)

        directions: list[dict[str, Any]] = []
        for ang in _POLAR_ANGLES_DEG:
            max_survived = 0.0
            last_tilt = 0.0
            survived_all = True
            for f_n in forces:
                cell = _run_ephemeral_sweep_rollout(
                    sim,
                    orig_friction=orig_friction,
                    orig_gravity=orig_gravity,
                    orig_body_mass=orig_body_mass,
                    payload_bid=payload_bid,
                    overrides={"push_force_n": float(f_n), "push_dir_deg": float(ang)},
                    duration_s=dur,
                    seeds=n_seeds,
                )
                last_tilt = float(cell["max_tilt_deg"])
                if cell["survived"]:
                    max_survived = float(f_n)
                else:
                    survived_all = False
                    break
            directions.append(
                {
                    "angle_deg": float(ang),
                    "max_survived_n": round(max_survived, 1),
                    "max_tilt_deg": round(last_tilt, 2),
                    "survived_all": bool(survived_all),
                }
            )

        weakest = min(directions, key=lambda d: (float(d["max_survived_n"]), -float(d["max_tilt_deg"])))
        mean_max_force = float(np.mean([float(d["max_survived_n"]) for d in directions]))
        return {
            "ok": True,
            "mode": "polar_push",
            "model_id": clean_model,
            "force_levels_n": [round(float(f), 1) for f in forces],
            "directions": directions,
            "weakest_direction_deg": float(weakest["angle_deg"]),
            "mean_max_force_n": round(mean_max_force, 2),
            "duration_s": round(dur, 3),
            "seeds": n_seeds,
        }
    finally:
        sim.close()


# ---------------------------------------------------------------------------
# 4. Menagerie-Grade Static + Dynamic MJCF Asset Auditor
# ---------------------------------------------------------------------------
def _resolve_mjcf_target(model_id_or_path: str) -> tuple[str, Path]:
    raw = str(model_id_or_path or "").strip()
    if not raw:
        raise ValueError("model_id_or_path 不能为空")
    if "\x00" in raw:
        raise ValueError("非法模型路径")

    spec = get_model_spec(raw)
    if spec is not None:
        xml_path = spec.path.resolve()
        if not xml_path.is_file():
            raise FileNotFoundError(f"模型文件缺失: {spec.rel_path}")
        return spec.model_id, xml_path

    if Path(raw).is_absolute() or ".." in Path(raw).parts:
        raise ValueError(f"非法模型路径（禁止绝对路径或路径遍历）: {raw!r}")
    root_resolved = ROOT_DIR.resolve()
    cand = (root_resolved / raw).resolve()
    if not cand.is_relative_to(root_resolved):
        raise ValueError(f"路径越界被拒绝: {raw!r}")
    if not cand.is_file():
        raise FileNotFoundError(f"未找到模型文件: {raw}")
    return cand.stem, cand


def audit_mjcf_asset(model_id_or_path: str, *, allow_external_path: bool = False) -> dict[str, Any]:
    """Run Menagerie-grade static + 1.0s dynamic MJCF physical audit."""
    import mujoco

    if allow_external_path and Path(str(model_id_or_path)).is_file():
        xml_path = Path(str(model_id_or_path)).resolve()
        resolved_id = xml_path.stem
    else:
        resolved_id, xml_path = _resolve_mjcf_target(model_id_or_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    checks: list[dict[str, Any]] = []
    mjx_warnings: list[str] = []

    # 1) Visual / Collision separation & raw mesh collision count
    plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
    mesh_t = int(mujoco.mjtGeom.mjGEOM_MESH)
    visual_geoms = 0
    collision_geoms = 0
    raw_mesh_collisions = 0
    primitive_collisions = 0
    heavy_mesh_collisions = 0

    for g in range(int(model.ngeom)):
        gtype = int(model.geom_type[g])
        if gtype == plane_t:
            continue
        is_colliding = int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0
        if not is_colliding:
            visual_geoms += 1
        else:
            collision_geoms += 1
            if gtype == mesh_t:
                raw_mesh_collisions += 1
                mid = int(model.geom_dataid[g])
                if 0 <= mid < int(model.nmesh) and int(model.mesh_facenum[mid]) > 2000:
                    heavy_mesh_collisions += 1
            else:
                primitive_collisions += 1

    if raw_mesh_collisions > 0:
        mjx_warnings.append(
            f"存在 {raw_mesh_collisions} 个开启碰撞的原始 Mesh 几何体，MJX/Warp GPU 仿真建议替换为胶囊/盒体原语。"
        )
    if int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        mjx_warnings.append("求解器使用椭圆摩擦锥 (elliptic)，MJX 高并发训练通常推荐使用 pyramidal 摩擦锥。")

    if collision_geoms == 0:
        mc_status = "warn"
        mc_detail = "未检测到任何激活的物理碰撞体（所有非地面几何体均为视觉层）。"
    elif raw_mesh_collisions == 0 and visual_geoms > 0:
        mc_status = "pass"
        mc_detail = f"视觉 ({visual_geoms}) 与原语碰撞体 ({primitive_collisions}) 完全分离，0 个原始 Mesh 碰撞体（符合 Menagerie 规范）。"
    elif heavy_mesh_collisions > 0 and visual_geoms == 0:
        mc_status = "fail"
        mc_detail = f"未分离视觉与碰撞层，且包含 {heavy_mesh_collisions} 个高面数 (>2000 faces) 原始 Mesh 碰撞体。"
    elif raw_mesh_collisions == 0:
        mc_status = "pass"
        mc_detail = f"全部 {primitive_collisions} 个碰撞体均采用基础几何原语（无高开销 Mesh 碰撞）。"
    else:
        mc_status = "warn"
        mc_detail = (
            f"视觉层 {visual_geoms} 个，碰撞体 {collision_geoms} 个"
            f"（原语 {primitive_collisions}，原始 Mesh {raw_mesh_collisions}）。"
        )
    checks.append(
        {
            "id": "mesh_collision_separation",
            "name": "视觉与碰撞几何体分离（Menagerie 规范）",
            "status": mc_status,
            "measured": {
                "visual_geoms": visual_geoms,
                "collision_geoms": collision_geoms,
                "primitive_collisions": primitive_collisions,
                "raw_mesh_collisions": raw_mesh_collisions,
                "heavy_mesh_collisions": heavy_mesh_collisions,
            },
            "detail": mc_detail,
        }
    )

    # 2) Inertial & Mass sanity
    total_mass = float(np.sum(model.body_mass[1:])) if int(model.nbody) > 1 else 0.0
    degenerate_bodies: list[str] = []
    extreme_mass_ratios: list[str] = []
    for b in range(1, int(model.nbody)):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
        mass = float(model.body_mass[b])
        inertia = np.asarray(model.body_inertia[b], dtype=float)
        has_geom_or_dof = int(model.body_geomnum[b]) > 0 or int(model.body_dofnum[b]) > 0
        if has_geom_or_dof and (not math.isfinite(mass) or mass <= 1e-6 or not np.all(np.isfinite(inertia)) or np.any(inertia <= 1e-10)):
            degenerate_bodies.append(bname)
        p = int(model.body_parentid[b])
        if p > 0 and mass > 1e-5 and float(model.body_mass[p]) > 1e-5:
            ratio = max(mass / float(model.body_mass[p]), float(model.body_mass[p]) / mass)
            if ratio > 500.0:
                extreme_mass_ratios.append(f"{bname} ({ratio:.0f}x)")

    if degenerate_bodies:
        in_status = "fail"
        in_detail = f"检测到 {len(degenerate_bodies)} 个退化质量/惯量刚体：{', '.join(degenerate_bodies[:5])}。"
    elif extreme_mass_ratios:
        in_status = "warn"
        in_detail = f"总质量 {total_mass:.2f} kg，但存在极端父子质量比（>500x）：{', '.join(extreme_mass_ratios[:4])}。"
    else:
        in_status = "pass"
        in_detail = f"全部 {max(0, int(model.nbody) - 1)} 个刚体质量与主惯量均正定有效（总质量 {total_mass:.2f} kg）。"
    checks.append(
        {
            "id": "inertial_sanity",
            "name": "刚体质量与惯量张量正定性",
            "status": in_status,
            "measured": {
                "total_mass_kg": round(total_mass, 3),
                "body_count": max(0, int(model.nbody) - 1),
                "degenerate_bodies": degenerate_bodies,
                "extreme_mass_ratios": extreme_mass_ratios,
            },
            "detail": in_detail,
        }
    )

    # 3) Joint armature & damping
    hinge_slide_types = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    articulated_joints = 0
    zero_armature = 0
    zero_damping = 0
    undamped_unarmored: list[str] = []
    for j in range(int(model.njnt)):
        if int(model.jnt_type[j]) not in hinge_slide_types:
            continue
        articulated_joints += 1
        dadr = int(model.jnt_dofadr[j])
        arm = float(model.dof_armature[dadr])
        damp = float(model.dof_damping[dadr])
        if arm <= 0.0:
            zero_armature += 1
        if damp <= 0.0:
            zero_damping += 1
        if arm <= 0.0 and damp <= 0.0:
            undamped_unarmored.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}")

    if articulated_joints == 0:
        jd_status = "pass"
        jd_detail = "模型不含铰链/滑动关节（纯刚体或无自由度资产）。"
    elif not undamped_unarmored:
        jd_status = "pass"
        jd_detail = (
            f"全部 {articulated_joints} 个关节均配置了有效 armature 或 damping"
            f"（零 armature={zero_armature}, 零 damping={zero_damping}）。"
        )
    elif len(undamped_unarmored) <= max(2, articulated_joints // 4):
        jd_status = "warn"
        jd_detail = f"{len(undamped_unarmored)}/{articulated_joints} 个关节同时缺少 armature 与 damping：{', '.join(undamped_unarmored[:4])}。"
    else:
        jd_status = "warn"
        jd_detail = f"{len(undamped_unarmored)}/{articulated_joints} 个关节未设置 armature 与 damping，高刚度 PD 下易出现数值高频抖振。"
        mjx_warnings.append("多个关节同时缺少 armature 与 damping，建议补充 dof armature (>=0.01) 以稳定显式/MJX 积分器。")
    checks.append(
        {
            "id": "joint_dynamics",
            "name": "关节转子惯量 (armature) 与阻尼配置",
            "status": jd_status,
            "measured": {
                "articulated_joints": articulated_joints,
                "zero_armature_count": zero_armature,
                "zero_damping_count": zero_damping,
                "undamped_unarmored_count": len(undamped_unarmored),
            },
            "detail": jd_detail,
        }
    )

    # 4) Rest-pose self-contact detector & auto-synthesized <contact><exclude/>
    if int(model.nkey) > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    rest_self_contacts: list[dict[str, Any]] = []
    exclude_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    deep_self_contacts = 0

    for i in range(int(data.ncon)):
        con = data.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        if b1 > 0 and b2 > 0:
            b1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1) or f"body_{b1}"
            b2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2) or f"body_{b2}"
            g1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
            g2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
            dist_mm = round(float(con.dist) * 1000.0, 3)
            if dist_mm < -2.0:
                deep_self_contacts += 1
            rest_self_contacts.append(
                {
                    "geom1": g1_name,
                    "geom2": g2_name,
                    "body1": b1_name,
                    "body2": b2_name,
                    "dist_mm": dist_mm,
                }
            )
            pair_key = tuple(sorted((b1_name, b2_name)))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                exclude_pairs.append((pair_key[0], pair_key[1]))

    if exclude_pairs:
        lines = ["<contact>"]
        for p1, p2 in exclude_pairs:
            lines.append(f'  <exclude body1="{p1}" body2="{p2}"/>')
        lines.append("</contact>")
        suggested_excludes_xml = "\n".join(lines)
    else:
        suggested_excludes_xml = ""

    if len(rest_self_contacts) == 0:
        sc_status = "pass"
        sc_detail = "初始静止姿态下零自碰撞（0 对内部穿透），碰撞包络洁净。"
    elif len(rest_self_contacts) <= 2 and deep_self_contacts == 0:
        sc_status = "warn"
        sc_detail = f"初始姿态存在 {len(rest_self_contacts)} 对浅层自接触（已自动生成 <contact><exclude/></contact> 修复片段）。"
    else:
        sc_status = "fail"
        sc_detail = f"初始姿态存在 {len(rest_self_contacts)} 对自碰撞（其中 {deep_self_contacts} 对深度穿透 >2mm），需添加碰撞排除或收紧包络。"
    checks.append(
        {
            "id": "rest_self_contacts",
            "name": "静止姿态零自碰撞检查",
            "status": sc_status,
            "measured": {
                "self_contact_count": len(rest_self_contacts),
                "deep_penetration_count": deep_self_contacts,
                "unique_body_pairs": len(exclude_pairs),
            },
            "detail": sc_detail,
        }
    )

    # 5) Passive 1.0s free-drop stability probe
    dt = max(float(model.opt.timestep), 1e-4)
    n_steps = min(600, max(50, int(round(1.0 / dt))))
    if int(model.nu) > 0:
        data.ctrl[:] = 0.0
    all_finite = True
    max_abs_qvel = 0.0
    failed_step: int | None = None

    for s in range(n_steps):
        mujoco.mj_step(model, data)
        if not (
            bool(np.all(np.isfinite(data.qpos)))
            and bool(np.all(np.isfinite(data.qvel)))
            and bool(np.all(np.isfinite(data.qacc)))
        ):
            all_finite = False
            failed_step = s + 1
            break
        if data.qvel.size > 0:
            v_max = float(np.max(np.abs(data.qvel)))
            if v_max > max_abs_qvel:
                max_abs_qvel = v_max
            if v_max > 250.0:
                failed_step = s + 1
                break

    sim_probed_s = round((failed_step if failed_step is not None else n_steps) * dt, 3)
    if not all_finite or max_abs_qvel > 120.0:
        ps_status = "fail"
        ps_detail = (
            f"被动积分在 {sim_probed_s}s 处出现数值发散/速度爆炸 "
            f"(all_finite={all_finite}, max|qvel|={max_abs_qvel:.1f} rad/s)。"
        )
    elif max_abs_qvel > 60.0:
        ps_status = "warn"
        ps_detail = f"被动积分 {sim_probed_s}s 全程有限，但峰值关节速度偏高 ({max_abs_qvel:.1f} rad/s)。"
    else:
        ps_status = "pass"
        ps_detail = f"被动自由动力学积分 {sim_probed_s}s 全程有限稳定（峰值 |qvel|={max_abs_qvel:.2f} rad/s）。"
    checks.append(
        {
            "id": "passive_stability",
            "name": "1.0s 被动动力学数值稳定性探针",
            "status": ps_status,
            "measured": {
                "probed_seconds": sim_probed_s,
                "steps": failed_step if failed_step is not None else n_steps,
                "all_finite": all_finite,
                "max_abs_qvel": round(max_abs_qvel, 3),
            },
            "detail": ps_detail,
        }
    )

    weights = {
        "mesh_collision_separation": 20.0,
        "inertial_sanity": 20.0,
        "joint_dynamics": 15.0,
        "rest_self_contacts": 25.0,
        "passive_stability": 20.0,
    }
    score = 0.0
    for chk in checks:
        w = weights.get(chk["id"], 0.0)
        if chk["status"] == "pass":
            score += w
        elif chk["status"] == "warn":
            score += w * 0.55
    score = round(_clamp(score, 0.0, 100.0), 1)
    grade = "A" if score >= 85.0 else "B" if score >= 70.0 else "C" if score >= 55.0 else "F"

    rel_xml = str(xml_path.relative_to(ROOT_DIR.resolve())) if xml_path.is_relative_to(ROOT_DIR.resolve()) else str(xml_path)
    return {
        "ok": True,
        "model_id": resolved_id,
        "xml_path": rel_xml,
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "stats": {
            "nbody": int(model.nbody),
            "njnt": int(model.njnt),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "ngeom": int(model.ngeom),
            "total_mass_kg": round(total_mass, 3),
            "sim_dt": float(model.opt.timestep),
        },
        "score": score,
        "grade": grade,
        "checks": checks,
        "rest_self_contacts": rest_self_contacts,
        "rest_self_contact_count": len(rest_self_contacts),
        "suggested_excludes_xml": suggested_excludes_xml,
        "mjx_warnings": mjx_warnings,
    }


# ---------------------------------------------------------------------------
# 5. Community Sim2Sim 3-Second Triage Contract Audit
# ---------------------------------------------------------------------------
def audit_sim2sim_contract(
    run_id: str,
    *,
    rl_outputs_dir: Path | None = None,
    policies_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the 3-second community Sim2Sim triage checklist on an ONNX policy.

    Verifies:
    1. Joint-order alignment against target MuJoCo MJCF (``policy_to_mujoco_indices``).
    2. Observation / action / decimation / gravity-sign contract consistency.
    3. 2.0s Zero-Action open-loop PD hold probe under real ``-9.81 m/s²`` gravity.
    4. MuJoCo version & solver fingerprint.
    """
    import mujoco

    clean_id, primary_dir, artifacts = locate_policy_run(
        run_id,
        rl_outputs_dir=rl_outputs_dir,
        policies_dir=policies_dir,
    )
    meta, meta_err = _read_json_optional(artifacts["meta"])
    expected_obs = int(meta["obs_dim"]) if isinstance(meta, dict) and isinstance(meta.get("obs_dim"), int) else None
    onnx_info = _probe_onnx_model(artifacts["onnx"], expected_obs)
    contract = _extract_contract(meta, onnx_info)

    model_id = str(contract["model_id"] or "robotera_l7")
    if model_id not in MODEL_BY_ID:
        raise ValueError(f"策略目标模型未在注册表中: {model_id!r}")
    spec = MODEL_BY_ID[model_id]
    if not spec.path.is_file():
        raise FileNotFoundError(f"目标模型文件缺失: {spec.rel_path}")

    model = mujoco.MjModel.from_xml_path(str(spec.path))
    data = mujoco.MjData(model)

    checks: list[dict[str, Any]] = []
    recommendations: list[str] = []

    # 1) Joint-order alignment check against MuJoCo MJCF
    hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    mj_articulated_names: list[str] = []
    mj_order_by_name: dict[str, int] = {}
    for j in range(int(model.njnt)):
        if int(model.jnt_type[j]) in hinge_slide:
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jn:
                mj_order_by_name[jn] = len(mj_articulated_names)
                mj_articulated_names.append(jn)

    act_by_joint: dict[int, int] = {}
    for a in range(int(model.nu)):
        if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jid = int(model.actuator_trnid[a, 0])
            if jid >= 0 and jid not in act_by_joint:
                act_by_joint[jid] = a

    policy_joints = list(contract["joint_names"] or [])
    policy_to_mujoco_indices: list[int] = []
    qpos_idx: list[int] = []
    dof_idx: list[int] = []
    act_idx: list[int] = []
    missing_joints: list[str] = []
    missing_actuators: list[str] = []
    duplicate_joints: list[str] = []
    seen_j: set[str] = set()

    for jn in policy_joints:
        if jn in seen_j:
            duplicate_joints.append(jn)
        seen_j.add(jn)
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
        if jid < 0:
            missing_joints.append(jn)
            policy_to_mujoco_indices.append(-1)
            continue
        policy_to_mujoco_indices.append(int(mj_order_by_name.get(jn, -1)))
        qpos_idx.append(int(model.jnt_qposadr[jid]))
        dof_idx.append(int(model.jnt_dofadr[jid]))
        aid = act_by_joint.get(jid, -1)
        act_idx.append(aid)
        if aid < 0:
            missing_actuators.append(jn)

    is_identity_prefix = (
        len(policy_to_mujoco_indices) > 0
        and all(idx == i for i, idx in enumerate(policy_to_mujoco_indices))
    )

    if not policy_joints or missing_joints or duplicate_joints or missing_actuators:
        jo_status = "fail"
        issues = []
        if not policy_joints:
            issues.append("policy_meta.json 缺少 joint_names")
        if missing_joints:
            issues.append(f"MJCF 缺失关节: {', '.join(missing_joints[:5])}")
        if duplicate_joints:
            issues.append(f"存在重复关节名: {', '.join(duplicate_joints[:5])}")
        if missing_actuators:
            issues.append(f"缺少执行器映射: {', '.join(missing_actuators[:5])}")
        jo_detail = "；".join(issues)
        recommendations.append(f"修复关节顺序与执行器映射：{jo_detail}。")
    else:
        jo_status = "pass"
        order_note = "与 MJCF 关节定义顺序完全一致 (identity)" if is_identity_prefix else "已生成精确重排索引 policy_to_mujoco_indices"
        jo_detail = f"全部 {len(policy_joints)} 个策略关节与执行器均在 {model_id} MJCF 中精确对齐，{order_note}。"
    checks.append(
        {
            "id": "joint_order_alignment",
            "name": "策略与 MJCF 关节顺序对齐",
            "status": jo_status,
            "measured": {
                "policy_joint_count": len(policy_joints),
                "mjcf_articulated_count": len(mj_articulated_names),
                "is_identity_prefix": is_identity_prefix,
                "missing_joints": missing_joints,
                "missing_actuators": missing_actuators,
                "policy_to_mujoco_indices": policy_to_mujoco_indices,
            },
            "detail": jo_detail,
        }
    )

    # 2) Observation / action / decimation / gravity-sign contract check
    oa_issues: list[str] = []
    oa_warns: list[str] = []
    if meta is None:
        oa_issues.append(meta_err or "缺少 policy_meta.json")
    if not (onnx_info["loaded"] and onnx_info["finite_output"]):
        oa_issues.append(onnx_info["error"] or "policy.onnx 加载或前向推理失败")
    else:
        if onnx_info["inferred_obs_dim"] != contract["obs_dim"]:
            oa_issues.append(f"ONNX obs_dim ({onnx_info['inferred_obs_dim']}) != meta ({contract['obs_dim']})")
        if onnx_info["inferred_action_dim"] != contract["action_dim"]:
            oa_issues.append(f"ONNX action_dim ({onnx_info['inferred_action_dim']}) != meta ({contract['action_dim']})")

    if contract["single_obs_dim"] * max(1, contract["frame_stack"]) != contract["obs_dim"]:
        oa_issues.append(
            f"帧堆叠不匹配: {contract['single_obs_dim']}×{contract['frame_stack']} != {contract['obs_dim']}"
        )
    if contract["sim_dt"] and contract["decimation"] and contract["control_hz"]:
        expected_hz = 1.0 / (contract["sim_dt"] * contract["decimation"])
        if abs(expected_hz - contract["control_hz"]) > max(0.05, 0.01 * contract["control_hz"]):
            oa_issues.append(f"控制周期冲突: control_hz={contract['control_hz']} vs 1/(dt·decim)={expected_hz:.2f}Hz")
    else:
        oa_warns.append("未完整声明 sim_dt / decimation / control_hz")

    grav_z = float(model.opt.gravity[2])
    gravity_sign_ok = grav_z < -1.0
    if not gravity_sign_ok:
        oa_issues.append(f"MJCF 重力方向异常: gravity_z={grav_z}（投影重力约定需为负 Z）")

    adapter = str(contract["obs_adapter"] or "")
    if adapter not in ("unitree_rl_gym", "humanoid_gym", "mimic_tracking"):
        oa_warns.append(f"非标准 obs_adapter: {adapter!r}")
    if adapter == "mimic_tracking":
        ref_name = str((meta or {}).get("ref_motion_file") or "ref_motion.npz")
        ref_exists = (primary_dir / ref_name).is_file() or (ROOT_DIR / "rl_lab" / "assets" / ref_name).is_file()
        if not ref_exists:
            oa_issues.append(f"mimic_tracking 缺少参考轨迹文件: {ref_name}")

    if oa_issues:
        oa_status = "fail"
        oa_detail = "；".join(oa_issues)
        recommendations.append(f"修复观测/动作/时序契约问题：{oa_detail}。")
    elif oa_warns:
        oa_status = "warn"
        oa_detail = "；".join(oa_warns)
    else:
        oa_status = "pass"
        oa_detail = (
            f"obs={contract['obs_dim']} ({contract['single_obs_dim']}×{contract['frame_stack']}), "
            f"act={contract['action_dim']}, {contract['control_hz']:.0f}Hz "
            f"(dt={contract['sim_dt']}s × decim={contract['decimation']}), "
            f"adapter={adapter}, gravity_z={grav_z:.2f} m/s² 全部一致。"
        )
    checks.append(
        {
            "id": "obs_action_contract",
            "name": "观测/动作/降频与重力符号契约",
            "status": oa_status,
            "measured": {
                "obs_adapter": adapter,
                "obs_dim": contract["obs_dim"],
                "single_obs_dim": contract["single_obs_dim"],
                "frame_stack": contract["frame_stack"],
                "action_dim": contract["action_dim"],
                "control_hz": contract["control_hz"],
                "sim_dt": contract["sim_dt"],
                "decimation": contract["decimation"],
                "gravity_z": round(grav_z, 3),
                "gravity_sign_ok": gravity_sign_ok,
            },
            "detail": oa_detail,
        }
    )

    # 3) Zero-Action Open-Loop Hold Probe (2.0s under -9.81 m/s² real gravity on upright gantry)
    zero_action_probe: dict[str, Any]
    if jo_status == "fail" or not qpos_idx:
        za_status = "fail"
        za_detail = "关节映射失败，无法执行零动作开环保持探针。"
        zero_action_probe = {
            "executed": False,
            "all_finite": False,
            "sag_m": None,
            "z_ratio": None,
            "mean_joint_err_rad": None,
            "max_joint_err_rad": None,
            "buzzing_rms_rad_s": None,
        }
    else:
        sim_dt = float(contract["sim_dt"] or model.opt.timestep or 0.002)
        model.opt.timestep = sim_dt
        model.opt.gravity[:] = (0.0, 0.0, -9.81)
        if int(model.nkey) > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        else:
            mujoco.mj_resetData(model, data)

        qidx_arr = np.asarray(qpos_idx, dtype=int)
        didx_arr = np.asarray(dof_idx, dtype=int)
        aidx_arr = np.asarray(act_idx, dtype=int)
        n_act = len(qidx_arr)
        def_q = np.asarray((contract["default_dof_pos"] or [0.0] * n_act)[:n_act], dtype=np.float64)
        kps = np.asarray((contract["kps"] or [150.0] * n_act)[:n_act], dtype=np.float64)
        kds = np.asarray((contract["kds"] or [8.0] * n_act)[:n_act], dtype=np.float64)
        tau_lim = float(contract["tau_limit"] or 350.0)

        ctrl_set = {int(a) for a in aidx_arr if a >= 0}
        upper_acts, upper_q, upper_d = [], [], []
        for a in range(int(model.nu)):
            if a not in ctrl_set and int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                jid = int(model.actuator_trnid[a, 0])
                if jid >= 0:
                    upper_acts.append(a)
                    upper_q.append(int(model.jnt_qposadr[jid]))
                    upper_d.append(int(model.jnt_dofadr[jid]))
        u_aidx = np.asarray(upper_acts, dtype=int)
        u_qidx = np.asarray(upper_q, dtype=int)
        u_didx = np.asarray(upper_d, dtype=int)

        pos_mode = []
        for a in aidx_arr:
            if a >= 0:
                g_fix = int(model.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
                b_aff = int(model.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                pos_mode.append(g_fix and b_aff)
            else:
                pos_mode.append(False)

        data.qpos[qidx_arr] = def_q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        base_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(contract["base_body"] or "pelvis")))
        if base_bid < 0:
            base_bid = 1 if int(model.nbody) > 1 else 0
        z0 = float(data.xpos[base_bid, 2])
        u_def = data.qpos[u_qidx].copy() if u_qidx.size else np.zeros(0)
        has_free_root = int(model.njnt) > 0 and int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)

        probe_s = 2.0
        n_steps = max(100, int(round(probe_s / max(sim_dt, 1e-4))))
        dq_late_rms: list[float] = []
        all_finite = True

        for s in range(n_steps):
            if has_free_root:
                # Upright gantry tether: prevents rigid-body tip-over while leaving Z & legs 100% loaded by gravity
                data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
                data.qvel[3:6] = 0.0

            q_cur = data.qpos[qidx_arr]
            dq_cur = data.qvel[didx_arr]
            tau = kps * (def_q - q_cur) - kds * dq_cur
            for i, a in enumerate(aidx_arr):
                if a < 0:
                    continue
                cmd_val = float(def_q[i]) if pos_mode[i] else float(np.clip(tau[i], -tau_lim, tau_lim))
                if bool(model.actuator_ctrllimited[a]):
                    lo, hi = float(model.actuator_ctrlrange[a, 0]), float(model.actuator_ctrlrange[a, 1])
                    cmd_val = _clamp(cmd_val, lo, hi)
                data.ctrl[a] = cmd_val

            for i, a in enumerate(u_aidx):
                val = float((u_def[i] - data.qpos[u_qidx[i]]) * 80.0 - data.qvel[u_didx[i]] * 4.0)
                if bool(model.actuator_ctrllimited[a]):
                    lo, hi = float(model.actuator_ctrlrange[a, 0]), float(model.actuator_ctrlrange[a, 1])
                    val = _clamp(val, lo, hi)
                data.ctrl[a] = val

            mujoco.mj_step(model, data)
            if not (bool(np.all(np.isfinite(data.qpos))) and bool(np.all(np.isfinite(data.qvel)))):
                all_finite = False
                break
            if s >= n_steps // 2:
                dq_late_rms.append(float(np.sqrt(np.mean(data.qvel[didx_arr] ** 2))))

        z_end = float(data.xpos[base_bid, 2]) if all_finite else 0.0
        sag_m = max(0.0, z0 - z_end)
        z_ratio = (z_end / z0) if z0 > 1e-4 else 1.0
        q_errs = np.abs(data.qpos[qidx_arr] - def_q) if all_finite else np.full(n_act, 99.0)
        mean_qerr = float(np.mean(q_errs))
        max_qerr = float(np.max(q_errs))
        buzz_rms = float(np.mean(dq_late_rms)) if dq_late_rms else 0.0

        zero_action_probe = {
            "executed": True,
            "duration_s": probe_s,
            "all_finite": all_finite,
            "z_start_m": round(z0, 4),
            "z_end_m": round(z_end, 4),
            "sag_m": round(sag_m, 4),
            "z_ratio": round(z_ratio, 3),
            "mean_joint_err_rad": round(mean_qerr, 4),
            "max_joint_err_rad": round(max_qerr, 4),
            "buzzing_rms_rad_s": round(buzz_rms, 4),
        }

        if not all_finite or z_ratio < 0.50 or buzz_rms > 1.0 or mean_qerr > 0.50:
            za_status = "fail"
            za_detail = (
                f"2.0s 零动作重力保持失败：finite={all_finite}, 支撑高度比 {z_ratio:.2f}, "
                f"均值关节误差 {mean_qerr:.3f} rad, 稳态抖振 {buzz_rms:.3f} rad/s（请检查 Kp/Kd/default_dof_pos/armature）。"
            )
            recommendations.append("零动作保持探针未通过：排查 PD 刚度/阻尼配比、默认关节位与执行器方向符号。")
        elif z_ratio < 0.70 or buzz_rms > 0.50 or mean_qerr > 0.25:
            za_status = "warn"
            za_detail = (
                f"2.0s 零动作保持存在轻度下沉或抖动：高度比 {z_ratio:.2f} (下沉 {sag_m:.3f} m), "
                f"均值关节误差 {mean_qerr:.3f} rad, 抖振 RMS {buzz_rms:.3f} rad/s。"
            )
            recommendations.append("可微调下肢 Kp/Kd 或默认屈膝位，减小零动作重力静态下沉。")
        else:
            za_status = "pass"
            za_detail = (
                f"2.0s 真重力零动作保持稳定：高度维持 {z_end:.3f} m (比值 {z_ratio:.2f}), "
                f"均值误差 {mean_qerr:.3f} rad, 无高频抖振 (RMS {buzz_rms:.3f} rad/s)。"
            )
    checks.append(
        {
            "id": "zero_action_hold_probe",
            "name": "2.0s 零动作开环重力保持探针",
            "status": za_status,
            "measured": zero_action_probe,
            "detail": za_detail,
        }
    )

    # 4) MuJoCo version & solver fingerprint
    fp = _get_physics_fingerprint(contract)
    integrator_names = {0: "euler", 1: "rk4", 2: "implicit", 3: "implicitfast"}
    solver_names = {0: "pgs", 1: "cg", 2: "newton"}
    cone_names = {0: "pyramidal", 1: "elliptic"}
    fp.update(
        {
            "integrator": integrator_names.get(int(model.opt.integrator), str(int(model.opt.integrator))),
            "solver": solver_names.get(int(model.opt.solver), str(int(model.opt.solver))),
            "iterations": int(model.opt.iterations),
            "cone": cone_names.get(int(model.opt.cone), str(int(model.opt.cone))),
            "gravity": [round(float(v), 3) for v in model.opt.gravity],
        }
    )
    meta_mj_ver = str((meta or {}).get("mujoco_version") or "").strip()
    if meta_mj_ver and meta_mj_ver != fp["mujoco_version"]:
        fp_status = "warn"
        fp_detail = f"MuJoCo 版本偏移：策略记录 {meta_mj_ver}，当前运行时 {fp['mujoco_version']}（求解器 {fp['solver']}/{fp['integrator']}）。"
        recommendations.append(f"注意 MuJoCo 版本差异 ({meta_mj_ver} -> {fp['mujoco_version']})，建议重跑 Sim2Sim 验证接触一致性。")
    else:
        fp_status = "pass"
        fp_detail = (
            f"MuJoCo {fp['mujoco_version']} · ORT {fp['onnxruntime_version']} · "
            f"solver={fp['solver']}/{fp['integrator']} (iter={fp['iterations']}, cone={fp['cone']})。"
        )
    checks.append(
        {
            "id": "physics_fingerprint",
            "name": "MuJoCo 版本与物理求解器指纹",
            "status": fp_status,
            "measured": fp,
            "detail": fp_detail,
        }
    )

    weights = {
        "joint_order_alignment": 30.0,
        "obs_action_contract": 25.0,
        "zero_action_hold_probe": 35.0,
        "physics_fingerprint": 10.0,
    }
    score = 0.0
    for chk in checks:
        w = weights.get(chk["id"], 0.0)
        if chk["status"] == "pass":
            score += w
        elif chk["status"] == "warn":
            score += w * 0.6
    score = round(_clamp(score, 0.0, 100.0), 1)
    grade = "A" if score >= 85.0 else "B" if score >= 70.0 else "C" if score >= 55.0 else "F"
    passed = all(chk["status"] != "fail" for chk in checks)

    return {
        "ok": True,
        "run_id": clean_id,
        "policy_id": contract["policy_id"] or clean_id,
        "model_id": model_id,
        "passed": passed,
        "score": score,
        "grade": grade,
        "checks": checks,
        "policy_to_mujoco_indices": policy_to_mujoco_indices,
        "zero_action_probe": zero_action_probe,
        "physics_fingerprint": fp,
        "recommendations": recommendations,
    }


__all__ = [
    "audit_mjcf_asset",
    "audit_sim2sim_contract",
    "capture_sim_filmstrip",
    "get_joint_diagnostics",
    "run_dr_robustness_sweep",
]
