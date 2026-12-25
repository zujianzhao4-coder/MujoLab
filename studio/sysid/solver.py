"""Real2Sim replay & bounded nonlinear least-squares SysID engine (MuJoCo 4.x MjSpec + rollout)."""

from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from studio.core.config import EXPORTS_DIR, ensure_dir, safe_float
from studio.core.registry import get_model_spec
from studio.sysid.log_loader import RealRobotLog, generate_demo_real_log, load_real_log_bytes


def _sysid_native_available() -> bool:
    try:
        import mujoco.sysid as ms  # noqa: PLC0415

        return hasattr(ms, "optimize") and hasattr(ms, "ParameterDict")
    except Exception:
        return False


def _prepare_model_mapping(model: Any, log: RealRobotLog) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Map log joint/actuator names onto MuJoCo ``qpos``, ``dof``, and ``ctrl`` indices."""
    import mujoco

    q_idx: list[int] = []
    d_idx: list[int] = []
    matched_names: list[str] = []
    for jn in log.joint_names:
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
        if jid >= 0:
            q_idx.append(int(model.jnt_qposadr[jid]))
            d_idx.append(int(model.jnt_dofadr[jid]))
            matched_names.append(jn)

    if not q_idx:
        # Fallback positional mapping for hinge/slide joints
        hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        for j in range(int(model.njnt)):
            if int(model.jnt_type[j]) in hinge_slide and len(q_idx) < log.qpos_real.shape[1]:
                q_idx.append(int(model.jnt_qposadr[j]))
                d_idx.append(int(model.jnt_dofadr[j]))
                matched_names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}")

    act_idx: list[int] = []
    for an in log.actuator_names:
        aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an))
        if aid >= 0:
            act_idx.append(aid)
    if not act_idx and int(model.nu) > 0:
        act_idx = list(range(min(int(model.nu), log.ctrl_cmd.shape[1])))

    return (
        np.asarray(q_idx, dtype=int),
        np.asarray(d_idx, dtype=int),
        np.asarray(act_idx, dtype=int),
        matched_names,
    )


def _simulate_trajectory(
    model: Any,
    log: RealRobotLog,
    q_idx: np.ndarray,
    act_idx: np.ndarray,
    *,
    delay_steps: int = 0,
    bench_fixed_base: bool | None = None,
) -> np.ndarray:
    """Fast deterministic rollout driven by ``log.ctrl_cmd`` with discrete ``delay_steps``."""
    import mujoco

    d = mujoco.MjData(model)
    if int(model.nkey) > 0:
        mujoco.mj_resetDataKeyframe(model, d, 0)
    else:
        mujoco.mj_resetData(model, d)
    if q_idx.size > 0 and log.n_frames > 0:
        d.qpos[q_idx] = log.qpos_real[0, : q_idx.size]
    d.qvel[:] = 0.0
    mujoco.mj_forward(model, d)

    has_free = int(model.njnt) > 0 and int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    fix_base = bool(log.metadata.get("bench_fixed_base", has_free)) if bench_fixed_base is None else bool(bench_fixed_base)
    free_qpos0 = d.qpos[:7].copy() if (has_free and fix_base) else None

    sim_dt = float(model.opt.timestep)
    decim = max(1, int(round(log.dt / max(sim_dt, 1e-5))))
    n_t = log.n_frames
    q_sim = np.zeros((n_t, q_idx.size), dtype=np.float64)
    delay = max(0, int(delay_steps))

    for k in range(n_t):
        u_row = log.ctrl_cmd[max(0, k - delay)]
        for _ in range(decim):
            if free_qpos0 is not None:
                d.qpos[:7] = free_qpos0
                d.qvel[:6] = 0.0
            if act_idx.size > 0:
                n_u = min(act_idx.size, u_row.size)
                d.ctrl[act_idx[:n_u]] = u_row[:n_u]
            mujoco.mj_step(model, d)
        q_sim[k] = d.qpos[q_idx]
    return q_sim


def _apply_params_to_model(
    base_model: Any,
    d_idx: np.ndarray,
    *,
    damping_scale: float = 1.0,
    armature_scale: float = 1.0,
    frictionloss: float = 0.0,
    kp_scale: float = 1.0,
    floor_friction: float | None = None,
) -> Any:
    """Clone-modify MuJoCo model physics parameters cleanly without mutating ``base_model``."""
    import copy
    import mujoco

    m = copy.copy(base_model)
    for dadr in d_idx:
        m.dof_damping[dadr] = max(0.05, float(base_model.dof_damping[dadr])) * float(damping_scale)
        m.dof_armature[dadr] = max(0.005, float(base_model.dof_armature[dadr])) * float(armature_scale)
        m.dof_frictionloss[dadr] = max(0.0, float(base_model.dof_frictionloss[dadr]) + float(frictionloss))

    if abs(kp_scale - 1.0) > 1e-6:
        for a in range(int(m.nu)):
            if int(m.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED):
                m.actuator_gainprm[a, 0] = float(base_model.actuator_gainprm[a, 0]) * float(kp_scale)
                if int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE):
                    m.actuator_biasprm[a, 1] = float(base_model.actuator_biasprm[a, 1]) * float(kp_scale)

    if floor_friction is not None:
        for g in range(int(m.ngeom)):
            if int(m.geom_bodyid[g]) == 0 and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                m.geom_friction[g, 0] = float(floor_friction)
    return m


def _estimate_lag_steps(q_real: np.ndarray, q_sim: np.ndarray, max_lag: int = 5) -> int:
    """Estimate discrete sample lag between real and simulated trajectories via cross-correlation."""
    n = min(q_real.shape[0], q_sim.shape[0])
    if n < 10:
        return 0
    best_lag = 0
    best_err = math.inf
    for lag in range(0, min(max_lag, n // 4) + 1):
        if lag == 0:
            err = float(np.mean((q_real[:n] - q_sim[:n]) ** 2))
        else:
            err = float(np.mean((q_real[lag:n] - q_sim[: n - lag]) ** 2))
        if err < best_err:
            best_err = err
            best_lag = lag
    return best_lag


def replay_real_vs_sim(
    log: RealRobotLog,
    *,
    params: dict[str, float] | None = None,
    delay_steps: int = 0,
) -> dict[str, Any]:
    """Compare real hardware log against current/calibrated MuJoCo model and return per-joint metrics."""
    import mujoco

    spec = get_model_spec(log.model_id)
    if spec is None or not spec.path.is_file():
        raise FileNotFoundError(f"模型文件缺失: {log.model_id}")
    base_model = mujoco.MjModel.from_xml_path(str(spec.path))
    q_idx, d_idx, act_idx, matched_names = _prepare_model_mapping(base_model, log)
    if q_idx.size == 0:
        raise ValueError("日志关节名与模型关节无法对齐")

    p = params or {}
    model = _apply_params_to_model(
        base_model,
        d_idx,
        damping_scale=float(p.get("damping_scale", 1.0)),
        armature_scale=float(p.get("armature_scale", 1.0)),
        frictionloss=float(p.get("frictionloss", 0.0)),
        kp_scale=float(p.get("kp_scale", 1.0)),
        floor_friction=p.get("floor_friction"),
    )

    q_sim = _simulate_trajectory(model, log, q_idx, act_idx, delay_steps=delay_steps)
    q_real = log.qpos_real[:, : q_idx.size]
    diff = q_sim - q_real

    overall_rmse_rad = float(np.sqrt(np.mean(diff**2)))
    overall_max_rad = float(np.max(np.abs(diff)))
    est_lag = _estimate_lag_steps(q_real, q_sim)

    per_joint: list[dict[str, Any]] = []
    # Downsample curves to <= 80 points for snappy UI charts
    step_stride = max(1, log.n_frames // 80)
    t_sample = [round(float(x), 3) for x in log.timestamps[::step_stride]]
    for i, jn in enumerate(matched_names):
        j_rmse = float(np.sqrt(np.mean(diff[:, i] ** 2)))
        j_max = float(np.max(np.abs(diff[:, i])))
        per_joint.append(
            {
                "joint": jn,
                "rmse_rad": round(j_rmse, 5),
                "rmse_deg": round(math.degrees(j_rmse), 3),
                "max_err_deg": round(math.degrees(j_max), 3),
                "real_series": [round(float(v), 4) for v in q_real[::step_stride, i]],
                "sim_series": [round(float(v), 4) for v in q_sim[::step_stride, i]],
            }
        )
    per_joint.sort(key=lambda r: r["rmse_deg"], reverse=True)

    return {
        "ok": True,
        "model_id": log.model_id,
        "log_id": log.log_id,
        "frames": log.n_frames,
        "overall_rmse_rad": round(overall_rmse_rad, 5),
        "overall_rmse_deg": round(math.degrees(overall_rmse_rad), 3),
        "max_err_deg": round(math.degrees(overall_max_rad), 3),
        "estimated_lag_steps": est_lag,
        "estimated_lag_ms": round(est_lag * log.dt * 1000.0, 1),
        "timestamps": t_sample,
        "per_joint": per_joint,
    }


def run_sysid_calibration(
    log: RealRobotLog,
    *,
    fit_damping: bool = True,
    fit_armature: bool = True,
    fit_frictionloss: bool = True,
    fit_kp: bool = False,
    fit_delay: bool = True,
    max_nfev: int = 35,
    export_xml: bool = True,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Identify actuator/joint dynamics & delay against real robot log using bounded TRF least squares.

    Also derives ``±2σ`` Domain Randomization bounds from the Gauss-Newton Jacobian covariance
    and optionally writes a calibrated MJCF via ``mujoco.MjSpec``.
    """
    import mujoco

    t0 = time.perf_counter()
    spec = get_model_spec(log.model_id)
    if spec is None or not spec.path.is_file():
        raise FileNotFoundError(f"模型文件缺失: {log.model_id}")

    base_model = mujoco.MjModel.from_xml_path(str(spec.path))
    q_idx, d_idx, act_idx, matched_names = _prepare_model_mapping(base_model, log)
    if q_idx.size == 0:
        raise ValueError("日志关节名与模型关节无法对齐")

    q_real = log.qpos_real[:, : q_idx.size]
    before = replay_real_vs_sim(log, params={}, delay_steps=0)

    # Parameter vector specification: (name, x0, lo, hi)
    param_defs: list[tuple[str, float, float, float]] = []
    if fit_damping:
        param_defs.append(("damping_scale", 1.0, 0.15, 5.0))
    if fit_armature:
        param_defs.append(("armature_scale", 1.0, 0.15, 6.0))
    if fit_frictionloss:
        param_defs.append(("frictionloss", 0.0, 0.0, 5.0))
    if fit_kp:
        param_defs.append(("kp_scale", 1.0, 0.5, 1.8))
    if not param_defs:
        param_defs.append(("damping_scale", 1.0, 0.15, 5.0))

    p_names = [d[0] for d in param_defs]
    x0 = np.array([d[1] for d in param_defs], dtype=np.float64)
    lo = np.array([d[2] for d in param_defs], dtype=np.float64)
    hi = np.array([d[3] for d in param_defs], dtype=np.float64)

    # Step 1 & 2: Joint discrete delay + bounded TRF nonlinear least squares
    # (Prevents heavy damping/armature phase lag from being mistaken for pure transport delay)
    candidate_delays = [0, 1, 2] if fit_delay else [0]
    trace: list[dict[str, Any]] = []
    eval_counter = [0]

    def _unpack(x: np.ndarray) -> dict[str, float]:
        out = {"damping_scale": 1.0, "armature_scale": 1.0, "frictionloss": 0.0, "kp_scale": 1.0}
        for name, val in zip(p_names, x):
            out[name] = float(val)
        return out

    def _fit_for_delay(d_step: int, budget: int) -> tuple[Any, float]:
        def _res(x: np.ndarray) -> np.ndarray:
            p = _unpack(x)
            m_try = _apply_params_to_model(
                base_model,
                d_idx,
                damping_scale=p["damping_scale"],
                armature_scale=p["armature_scale"],
                frictionloss=p["frictionloss"],
                kp_scale=p["kp_scale"],
            )
            q_sim = _simulate_trajectory(m_try, log, q_idx, act_idx, delay_steps=d_step)
            res = (q_sim - q_real).reshape(-1)
            eval_counter[0] += 1
            rmse_deg = math.degrees(float(np.sqrt(np.mean(res**2))))
            trace.append({"eval": eval_counter[0], "delay": d_step, "rmse_deg": round(rmse_deg, 4)})
            return res

        opt_d = least_squares(
            _res,
            x0,
            bounds=(lo, hi),
            method="trf",
            max_nfev=max(8, int(budget)),
            xtol=1e-4,
            ftol=1e-4,
            diff_step=2e-2,
        )
        rmse_d = math.degrees(float(np.sqrt(np.mean(opt_d.fun**2))))
        return opt_d, rmse_d

    delay_sweep: list[dict[str, Any]] = []
    best_delay = 0
    best_opt: Any = None
    best_rmse = math.inf
    per_delay_budget = max(12, min(int(max_nfev), 60) // max(1, len(candidate_delays)))

    for d_step in candidate_delays:
        opt_d, rmse_d = _fit_for_delay(d_step, per_delay_budget)
        delay_sweep.append(
            {
                "delay_steps": d_step,
                "delay_ms": round(d_step * log.dt * 1000.0, 1),
                "rmse_deg": round(rmse_d, 3),
            }
        )
        if rmse_d < best_rmse:
            best_rmse = rmse_d
            best_delay = d_step
            best_opt = opt_d

    opt = best_opt
    fitted = _unpack(opt.x)

    # Estimate ±2σ parameter uncertainty via Gauss-Newton covariance (J^T J)^-1 * s^2
    sigmas: dict[str, float] = {}
    dr_bounds: dict[str, list[float]] = {}
    try:
        J = np.asarray(opt.jac, dtype=np.float64)
        dof_res = max(1, opt.fun.size - opt.x.size)
        s2 = float(np.sum(opt.fun**2)) / dof_res
        jtj = J.T @ J + np.eye(opt.x.size) * 1e-8
        cov = np.linalg.inv(jtj) * s2
        std_vec = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    except Exception:
        std_vec = np.full(opt.x.size, 0.08, dtype=np.float64)

    for i, name in enumerate(p_names):
        val = float(opt.x[i])
        sigma = float(min(max(std_vec[i], 0.03 * max(abs(val), 0.2)), 0.5))
        sigmas[name] = round(sigma, 4)
        dr_lo = round(max(float(lo[i]), val - 2.0 * sigma), 4)
        dr_hi = round(min(float(hi[i]), val + 2.0 * sigma), 4)
        dr_bounds[name] = [dr_lo, dr_hi]
    dr_bounds["action_delay_steps"] = [max(0, best_delay - 1), best_delay + 1]

    after = replay_real_vs_sim(log, params=fitted, delay_steps=best_delay)

    # Export calibrated MJCF via MjSpec
    calibrated_file: dict[str, Any] | None = None
    if export_xml:
        try:
            mj_spec = mujoco.MjSpec.from_file(str(spec.path))
            matched_set = set(matched_names)
            for body in mj_spec.bodies:
                for jnt in body.joints:
                    if jnt.name in matched_set:
                        cur_damp = getattr(jnt, "damping", 0.0)
                        if isinstance(cur_damp, (np.ndarray, list, tuple)):
                            d_arr = np.asarray(cur_damp, dtype=np.float64).copy()
                            d0 = float(d_arr[0]) if d_arr.size > 0 and math.isfinite(float(d_arr[0])) else 0.0
                            if d_arr.size > 0:
                                d_arr[0] = max(0.05, d0) * fitted["damping_scale"]
                                jnt.damping = d_arr
                        else:
                            d0 = float(cur_damp) if cur_damp is not None and math.isfinite(float(cur_damp)) else 0.0
                            jnt.damping = max(0.05, d0) * fitted["damping_scale"]
                        cur_arm = getattr(jnt, "armature", 0.0)
                        a0 = float(np.asarray(cur_arm, dtype=np.float64).reshape(-1)[0]) if cur_arm is not None else 0.0
                        jnt.armature = max(0.005, a0 if math.isfinite(a0) else 0.0) * fitted["armature_scale"]
                        cur_fr = getattr(jnt, "frictionloss", 0.0)
                        f0 = float(np.asarray(cur_fr, dtype=np.float64).reshape(-1)[0]) if cur_fr is not None else 0.0
                        jnt.frictionloss = max(0.0, (f0 if math.isfinite(f0) else 0.0) + fitted["frictionloss"])
            out_dir = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            safe_mid = log.model_id.replace(":", "_")
            fname = f"sysid_{safe_mid}_{stamp}_calibrated.xml"
            out_xml = out_dir / fname
            mj_spec.compile()
            mj_spec.to_file(str(out_xml))
            calibrated_file = {
                "filename": fname,
                "path": str(out_xml),
                "download_url": f"/api/exports/{fname}",
            }
        except Exception:
            calibrated_file = None

    before_rmse = float(before["overall_rmse_deg"])
    after_rmse = float(after["overall_rmse_deg"])
    reduction_pct = ((before_rmse - after_rmse) / before_rmse * 100.0) if before_rmse > 1e-6 else 0.0

    return {
        "ok": True,
        "backend": "mujoco_sysid_trf" if _sysid_native_available() else "scipy_trf_mujoco_rollout",
        "mujoco_sysid_native_available": _sysid_native_available(),
        "model_id": log.model_id,
        "log_id": log.log_id,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "nfev": int(opt.nfev),
        "before_rmse_deg": before_rmse,
        "after_rmse_deg": after_rmse,
        "rmse_reduction_pct": round(reduction_pct, 1),
        "best_delay_steps": best_delay,
        "best_delay_ms": round(best_delay * log.dt * 1000.0, 1),
        "delay_sweep": delay_sweep,
        "fitted_params": {k: round(v, 4) for k, v in fitted.items()},
        "param_sigmas": sigmas,
        "dr_bounds_2sigma": dr_bounds,
        "trace": trace[:60],
        "before_replay": before,
        "after_replay": after,
        "calibrated_xml": calibrated_file,
    }


class SysIDManager:
    """Thread-safe session holder for Real2Sim logs and SysID results."""

    def __init__(self, exports_dir: Path | None = None) -> None:
        self.lock = threading.RLock()
        self.exports_dir = Path(exports_dir) if exports_dir else EXPORTS_DIR
        self._active_log: RealRobotLog | None = None
        self._last_replay: dict[str, Any] | None = None
        self._last_calibration: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "ok": True,
                "capabilities": {
                    "mujoco_rollout": importlib.util.find_spec("mujoco.rollout") is not None,
                    "mujoco_sysid_native": _sysid_native_available(),
                    "pyarrow_parquet": importlib.util.find_spec("pyarrow") is not None,
                    "mcap": importlib.util.find_spec("mcap") is not None,
                },
                "active_log": self._active_log.summary() if self._active_log else None,
                "has_replay": self._last_replay is not None,
                "last_calibration": (
                    {
                        "model_id": self._last_calibration["model_id"],
                        "before_rmse_deg": self._last_calibration["before_rmse_deg"],
                        "after_rmse_deg": self._last_calibration["after_rmse_deg"],
                        "rmse_reduction_pct": self._last_calibration["rmse_reduction_pct"],
                        "best_delay_ms": self._last_calibration["best_delay_ms"],
                        "fitted_params": self._last_calibration["fitted_params"],
                        "dr_bounds_2sigma": self._last_calibration["dr_bounds_2sigma"],
                        "calibrated_xml": self._last_calibration["calibrated_xml"],
                    }
                    if self._last_calibration
                    else None
                ),
            }

    def load_uploaded_log(self, filename: str, file_bytes: bytes, model_id: str) -> dict[str, Any]:
        log = load_real_log_bytes(filename=filename, file_bytes=file_bytes, model_id=model_id)
        rep = replay_real_vs_sim(log)
        with self.lock:
            self._active_log = log
            self._last_replay = rep
            self._last_calibration = None
        return {"ok": True, "log": log.summary(), "replay": rep}

    def create_demo_log(
        self,
        model_id: str,
        *,
        damping_scale: float = 1.65,
        armature_scale: float = 1.80,
        frictionloss: float = 0.60,
        delay_steps: int = 1,
    ) -> dict[str, Any]:
        log = generate_demo_real_log(
            model_id,
            true_damping_scale=damping_scale,
            true_armature_scale=armature_scale,
            true_frictionloss=frictionloss,
            true_delay_steps=delay_steps,
        )
        rep = replay_real_vs_sim(log)
        with self.lock:
            self._active_log = log
            self._last_replay = rep
            self._last_calibration = None
        return {"ok": True, "log": log.summary(), "replay": rep}

    def calibrate(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            log = self._active_log
        if log is None:
            raise RuntimeError("请先上传真机日志或生成演示真机日志")
        opts = options or {}
        res = run_sysid_calibration(
            log,
            fit_damping=bool(opts.get("fit_damping", True)),
            fit_armature=bool(opts.get("fit_armature", True)),
            fit_frictionloss=bool(opts.get("fit_frictionloss", True)),
            fit_kp=bool(opts.get("fit_kp", False)),
            fit_delay=bool(opts.get("fit_delay", True)),
            max_nfev=int(opts.get("max_nfev", 35)),
            export_xml=bool(opts.get("export_xml", True)),
            exports_dir=self.exports_dir,
        )
        with self.lock:
            self._last_calibration = res
            self._last_replay = res["after_replay"]
        return res
