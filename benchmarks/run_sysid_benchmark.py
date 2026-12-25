#!/usr/bin/env python3
"""Track C: 15-Trial Controlled Real2Sim Nonlinear SysID Benchmark.

Benchmarks ``studio.sysid.solver.run_sysid_calibration`` across 15 reproducible
randomized ground-truth dynamics trials (``seeds 0..14``) on ``robotera_l7``:
  - ``damping_scale``  in [0.55, 2.10]
  - ``armature_scale`` in [0.60, 1.80]
  - ``frictionloss``   in [0.08, 0.95] Nm
  - ``kp_scale``       in [0.82, 1.18]
  - ``delay_steps``    in {0, 1, 2} (at 50 Hz control, i.e., 0/20/40 ms)
  - Encoder Gaussian noise ``sigma_q = 0.003 rad``

Excitation trajectory combines swept-frequency chirps, step transitions, and
low-frequency squat/walk joint phasing. Each trial is split chronologically into:
  - Calibration Window: first 60% (fed into ``run_sysid_calibration``)
  - Held-Out Validation Window: final 40% (never seen during optimization!)

Saves all 15 trial records plus summary statistics (mean, std, median, IQR,
exact lag-match accuracy) to ``benchmarks/results/track_c_sysid_15trials.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio.core.registry import get_model_spec
from studio.sysid.log_loader import RealRobotLog
from studio.sysid.solver import (
    _apply_params_to_model,
    _prepare_model_mapping,
    _simulate_trajectory,
    run_sysid_calibration,
)

RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"


def _ensure_meshes_link_for_model(model_id: str) -> Path | None:
    """Temporarily symlink gitignored mesh/asset dir from main repo if absent in worktree."""
    rel_map = {
        "robotera_l7": "models/robotera/l7/meshes",
        "unitree_go2": "models/menagerie/unitree_go2/assets",
    }
    rel = rel_map.get(model_id)
    if not rel:
        return None
    local = ROOT_DIR / rel
    if local.exists():
        return None
    proc = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise FileNotFoundError(f"Missing {rel} and cannot locate main git repo.")
    common_path = Path(proc.stdout.strip())
    if not common_path.is_absolute():
        common_path = (ROOT_DIR / common_path).resolve()
    cand = common_path.parent / rel
    if not cand.is_dir():
        raise FileNotFoundError(f"Missing mesh directory in main repo: {cand}")
    local.symlink_to(cand)
    return local


def _build_rich_excitation(model: Any, timestamps: np.ndarray, seed: int) -> np.ndarray:
    """Generate chirp + step + squat/walk multi-frequency actuator commands."""
    import mujoco

    rng = np.random.default_rng(seed + 1000)
    n_t = timestamps.size
    dur = max(float(timestamps[-1] - timestamps[0]), 1e-3)
    nu = int(model.nu)
    u = np.zeros((n_t, nu), dtype=np.float64)

    for a in range(nu):
        is_pos = (
            int(model.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
            and int(model.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
        )
        # Scale excitation gently for high-torque zero-damping humanoids so joints stay off hard stops
        if is_pos:
            base_amp = 0.42
        elif model.dof_damping[6:].size > 0 and float(np.median(model.dof_damping[6:])) < 0.05:
            base_amp = 3.5
        else:
            base_amp = 18.0
        if bool(model.actuator_ctrllimited[a]):
            lo, hi = float(model.actuator_ctrlrange[a, 0]), float(model.actuator_ctrlrange[a, 1])
            span = 0.5 * (hi - lo)
            base_amp = min(base_amp, max(0.08, span * 0.35))

        # 1. Logarithmic/linear chirp spanning 0.35 Hz -> 2.8 Hz
        f0 = 0.35 + 0.08 * (a % 4)
        f1 = 2.20 + 0.25 * (a % 3)
        k_chirp = (f1 - f0) / dur
        phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
        chirp = np.sin(2.0 * math.pi * (f0 * timestamps + 0.5 * k_chirp * timestamps**2) + phase0)

        # 2. Squat/walk harmonic component (0.7 Hz + 1.4 Hz)
        walk_phase = 0.5 * math.pi * (a % 2)
        gait = 0.6 * np.sin(2.0 * math.pi * 0.70 * timestamps + walk_phase) + 0.4 * np.cos(2.0 * math.pi * 1.40 * timestamps)

        # 3. Piecewise step excitation (smooth-edged via tanh to avoid unphysical impulses)
        t1 = 0.22 * dur + rng.uniform(-0.04, 0.04) * dur
        t2 = 0.50 * dur + rng.uniform(-0.04, 0.04) * dur
        t3 = 0.78 * dur + rng.uniform(-0.04, 0.04) * dur
        s_dir = 1.0 if (a % 2 == 0) else -1.0
        step_sig = s_dir * (
            0.5 * np.tanh(12.0 * (timestamps - t1))
            - 0.8 * np.tanh(12.0 * (timestamps - t2))
            + 0.6 * np.tanh(12.0 * (timestamps - t3))
        )

        sig = base_amp * (0.45 * chirp + 0.30 * gait + 0.25 * step_sig)
        if bool(model.actuator_ctrllimited[a]):
            sig = np.clip(sig, float(model.actuator_ctrlrange[a, 0]), float(model.actuator_ctrlrange[a, 1]))
        u[:, a] = sig
    return u


def _generate_trial_log(
    model_id: str,
    *,
    seed: int,
    duration_s: float,
    control_hz: float,
    noise_std_rad: float,
) -> tuple[RealRobotLog, dict[str, Any]]:
    """Generate a randomized hidden-hardware rollout log with realistic encoder noise."""
    import mujoco

    rng = np.random.default_rng(seed)
    true_params = {
        "damping_scale": round(float(rng.uniform(0.55, 2.10)), 4),
        "armature_scale": round(float(rng.uniform(0.60, 1.80)), 4),
        "frictionloss": round(float(rng.uniform(0.08, 0.95)), 4),
        "kp_scale": round(float(rng.uniform(0.82, 1.18)), 4),
        "delay_steps": int(rng.integers(0, 3)),  # {0, 1, 2}
    }

    spec = get_model_spec(model_id)
    if spec is None or not spec.path.is_file():
        raise FileNotFoundError(f"Model not found: {model_id}")
    base_model = mujoco.MjModel.from_xml_path(str(spec.path))

    hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    jnames: list[str] = []
    d_idx_list: list[int] = []
    for j in range(int(base_model.njnt)):
        if int(base_model.jnt_type[j]) in hinge_slide:
            jnames.append(mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}")
            d_idx_list.append(int(base_model.jnt_dofadr[j]))
    anames = [mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"act_{a}" for a in range(int(base_model.nu))]
    d_idx = np.asarray(d_idx_list, dtype=int)

    sim_dt = float(base_model.opt.timestep)
    ctrl_dt = 1.0 / float(control_hz)
    decim = max(1, int(round(ctrl_dt / max(sim_dt, 1e-5))))
    n_steps = int(round(duration_s / (decim * sim_dt)))
    ts = np.arange(n_steps, dtype=np.float64) * (decim * sim_dt)
    ctrl_seq = _build_rich_excitation(base_model, ts, seed=seed)

    has_free = int(base_model.njnt) > 0 and int(base_model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    m_true = _apply_params_to_model(
        base_model,
        d_idx,
        damping_scale=true_params["damping_scale"],
        armature_scale=true_params["armature_scale"],
        frictionloss=true_params["frictionloss"],
        kp_scale=true_params["kp_scale"],
    )

    dummy_log = RealRobotLog(
        log_id=f"trial_{seed}",
        model_id=model_id,
        source_name=f"sysid_trial_{seed:02d}.npz",
        timestamps=ts,
        qpos_real=np.zeros((n_steps, len(jnames)), dtype=np.float64),
        ctrl_cmd=ctrl_seq,
        joint_names=jnames,
        actuator_names=anames,
        metadata={"bench_fixed_base": has_free},
    )
    q_idx, _d_idx_map, act_idx, _ = _prepare_model_mapping(m_true, dummy_log)
    # Initialize at nominal keyframe/zero
    d0 = mujoco.MjData(m_true)
    if int(m_true.nkey) > 0:
        mujoco.mj_resetDataKeyframe(m_true, d0, 0)
    else:
        mujoco.mj_resetData(m_true, d0)
    dummy_log.qpos_real[0] = d0.qpos[q_idx]

    q_clean = _simulate_trajectory(
        m_true,
        dummy_log,
        q_idx,
        act_idx,
        delay_steps=true_params["delay_steps"],
        bench_fixed_base=has_free,
    )
    noise_rng = np.random.default_rng(seed + 50000)
    q_noisy = q_clean + noise_rng.normal(0.0, noise_std_rad, size=q_clean.shape)

    full_log = RealRobotLog(
        log_id=f"sysid_trial_{seed:02d}",
        model_id=model_id,
        source_name=f"sysid_trial_{seed:02d}.npz",
        timestamps=ts,
        qpos_real=q_noisy,
        ctrl_cmd=ctrl_seq,
        joint_names=jnames,
        actuator_names=anames,
        metadata={
            "format": "controlled_real2sim_benchmark",
            "bench_fixed_base": has_free,
            "encoder_noise_std_rad": noise_std_rad,
            "seed": seed,
            "ground_truth": true_params,
        },
    )
    return full_log, true_params


def _summary_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 4),
        "median": round(float(q50), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _load_l7_pd_gains(model: Any, joint_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load nominal per-joint PD gains and neutral pose for Robotera L7 closed-loop tracking."""
    import mujoco

    meta_path = ROOT_DIR / "policies" / "l7_shanshenbu_v5" / "policy_meta.json"
    kp_map: dict[str, float] = {}
    kd_map: dict[str, float] = {}
    q0_map: dict[str, float] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for jn, kp, kd, q0 in zip(
            meta.get("joint_names", []),
            meta.get("kps", []),
            meta.get("kds", []),
            meta.get("default_dof_pos", []),
        ):
            kp_map[str(jn)] = float(kp)
            kd_map[str(jn)] = float(kd)
            q0_map[str(jn)] = float(q0)
    kps = np.array([kp_map.get(jn, 60.0) for jn in joint_names], dtype=np.float64)
    kds = np.array([kd_map.get(jn, 4.0) for jn in joint_names], dtype=np.float64)
    q0 = np.array([q0_map.get(jn, 0.0) for jn in joint_names], dtype=np.float64)
    # Clamp neutral pose inside strict joint limits when present
    for i, jn in enumerate(joint_names):
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
        if jid >= 0 and bool(model.jnt_limited[jid]):
            lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            q0[i] = float(np.clip(q0[i], lo + 0.08, hi - 0.08))
    return kps, kds, q0


def _build_closed_loop_qref(
    model: Any,
    joint_names: list[str],
    timestamps: np.ndarray,
    q0: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Generate smooth multi-frequency position references staying safely inside joint limits."""
    import mujoco

    rng = np.random.default_rng(seed + 1000)
    n_t = timestamps.size
    dur = max(float(timestamps[-1] - timestamps[0]), 1e-3)
    q_ref = np.zeros((n_t, len(joint_names)), dtype=np.float64)

    for i, jn in enumerate(joint_names):
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
        amp = 0.28
        lo, hi = -1.5, 1.5
        if jid >= 0 and bool(model.jnt_limited[jid]):
            lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            margin = min(0.12, 0.15 * max(hi - lo, 1e-3))
            lo += margin
            hi -= margin
            amp = min(amp, max(0.08, 0.35 * (hi - lo)))
        f0 = 0.35 + 0.08 * (i % 4)
        f1 = 2.20 + 0.25 * (i % 3)
        k_chirp = (f1 - f0) / dur
        phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
        chirp = np.sin(2.0 * math.pi * (f0 * timestamps + 0.5 * k_chirp * timestamps**2) + phase0)
        walk_phase = 0.5 * math.pi * (i % 2)
        gait = 0.6 * np.sin(2.0 * math.pi * 0.70 * timestamps + walk_phase) + 0.4 * np.cos(2.0 * math.pi * 1.40 * timestamps)
        t1 = 0.22 * dur + rng.uniform(-0.04, 0.04) * dur
        t2 = 0.50 * dur + rng.uniform(-0.04, 0.04) * dur
        t3 = 0.78 * dur + rng.uniform(-0.04, 0.04) * dur
        s_dir = 1.0 if (i % 2 == 0) else -1.0
        step_sig = s_dir * (
            0.5 * np.tanh(12.0 * (timestamps - t1))
            - 0.8 * np.tanh(12.0 * (timestamps - t2))
            + 0.6 * np.tanh(12.0 * (timestamps - t3))
        )
        sig = q0[i] + amp * (0.45 * chirp + 0.30 * gait + 0.25 * step_sig)
        q_ref[:, i] = np.clip(sig, lo, hi)
    return q_ref


def _simulate_closed_loop_pd(
    model: Any,
    q_ref: np.ndarray,
    q_init: np.ndarray,
    q_idx: np.ndarray,
    d_idx: np.ndarray,
    act_idx: np.ndarray,
    kps: np.ndarray,
    kds: np.ndarray,
    *,
    kp_scale: float = 1.0,
    delay_steps: int = 0,
    control_hz: float = 50.0,
    bench_fixed_base: bool = True,
) -> np.ndarray:
    """Deterministic closed-loop PD trajectory tracking rollout with discrete command delay."""
    import mujoco

    d = mujoco.MjData(model)
    if int(model.nkey) > 0:
        mujoco.mj_resetDataKeyframe(model, d, 0)
    else:
        mujoco.mj_resetData(model, d)
    d.qpos[q_idx] = q_init
    d.qvel[:] = 0.0
    mujoco.mj_forward(model, d)

    has_free = int(model.njnt) > 0 and int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    free_qpos0 = d.qpos[:7].copy() if (has_free and bench_fixed_base) else None
    ctrl_lo = np.asarray(model.actuator_ctrlrange[act_idx, 0], dtype=np.float64)
    ctrl_hi = np.asarray(model.actuator_ctrlrange[act_idx, 1], dtype=np.float64)

    sim_dt = float(model.opt.timestep)
    ctrl_dt = 1.0 / float(control_hz)
    decim = max(1, int(round(ctrl_dt / max(sim_dt, 1e-5))))
    n_t = q_ref.shape[0]
    q_sim = np.zeros((n_t, q_idx.size), dtype=np.float64)
    delay = max(0, int(delay_steps))
    kp_eff = kps * float(kp_scale)

    for k in range(n_t):
        q_tgt = q_ref[max(0, k - delay)]
        for _ in range(decim):
            if free_qpos0 is not None:
                d.qpos[:7] = free_qpos0
                d.qvel[:6] = 0.0
            tau = kp_eff * (q_tgt - d.qpos[q_idx]) - kds * d.qvel[d_idx]
            d.ctrl[act_idx] = np.clip(tau, ctrl_lo, ctrl_hi)
            mujoco.mj_step(model, d)
        q_sim[k] = d.qpos[q_idx]
    return q_sim


def _run_closed_loop_pd_suite(
    model_id: str,
    *,
    n_trials: int,
    duration_s: float,
    control_hz: float,
    noise_std_rad: float,
    cal_frac: float,
    max_nfev: int,
) -> dict[str, Any]:
    """Run 15-trial closed-loop PD trajectory tracking SysID on identical ground-truth seeds."""
    import mujoco
    from scipy.optimize import least_squares

    t_bench0 = time.perf_counter()
    spec = get_model_spec(model_id)
    if spec is None or not spec.path.is_file():
        raise FileNotFoundError(f"Model missing: {model_id}")
    base_model = mujoco.MjModel.from_xml_path(str(spec.path))

    hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    jnames: list[str] = []
    q_idx_list: list[int] = []
    d_idx_list: list[int] = []
    for j in range(int(base_model.njnt)):
        if int(base_model.jnt_type[j]) in hinge_slide:
            jnames.append(mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}")
            q_idx_list.append(int(base_model.jnt_qposadr[j]))
            d_idx_list.append(int(base_model.jnt_dofadr[j]))
    q_idx = np.asarray(q_idx_list, dtype=int)
    d_idx = np.asarray(d_idx_list, dtype=int)
    act_idx = np.asarray(
        [int(mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)) for jn in jnames],
        dtype=int,
    )
    kps, kds, q0 = _load_l7_pd_gains(base_model, jnames)
    has_free = int(base_model.njnt) > 0 and int(base_model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)

    sim_dt = float(base_model.opt.timestep)
    ctrl_dt = 1.0 / float(control_hz)
    decim = max(1, int(round(ctrl_dt / max(sim_dt, 1e-5))))
    n_steps = int(round(duration_s / (decim * sim_dt)))
    ts = np.arange(n_steps, dtype=np.float64) * (decim * sim_dt)

    trials: list[dict[str, Any]] = []
    print(
        f"[SysID closed-loop PD] Running {n_trials} trials on {model_id} "
        f"(dur={duration_s:.1f}s, cal={int(cal_frac*100)}%, val={int((1-cal_frac)*100)}%, "
        f"noise={noise_std_rad} rad)...",
        flush=True,
    )

    p_names = ("damping_scale", "armature_scale", "frictionloss", "kp_scale")
    x0 = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float64)
    lo = np.array([0.15, 0.15, 0.0, 0.5], dtype=np.float64)
    hi = np.array([5.0, 6.0, 5.0, 1.8], dtype=np.float64)
    per_delay_budget = max(12, min(int(max_nfev), 60) // 3)

    for seed in range(n_trials):
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        truth = {
            "damping_scale": round(float(rng.uniform(0.55, 2.10)), 4),
            "armature_scale": round(float(rng.uniform(0.60, 1.80)), 4),
            "frictionloss": round(float(rng.uniform(0.08, 0.95)), 4),
            "kp_scale": round(float(rng.uniform(0.82, 1.18)), 4),
            "delay_steps": int(rng.integers(0, 3)),
        }
        q_ref = _build_closed_loop_qref(base_model, jnames, ts, q0, seed=seed)
        m_true = _apply_params_to_model(
            base_model,
            d_idx,
            damping_scale=truth["damping_scale"],
            armature_scale=truth["armature_scale"],
            frictionloss=truth["frictionloss"],
            kp_scale=1.0,
        )
        q_clean = _simulate_closed_loop_pd(
            m_true,
            q_ref,
            q0,
            q_idx,
            d_idx,
            act_idx,
            kps,
            kds,
            kp_scale=truth["kp_scale"],
            delay_steps=truth["delay_steps"],
            control_hz=control_hz,
            bench_fixed_base=has_free,
        )
        noise_rng = np.random.default_rng(seed + 50000)
        q_noisy = q_clean + noise_rng.normal(0.0, noise_std_rad, size=q_clean.shape)
        split_idx = int(round(n_steps * cal_frac))
        q_ref_cal = q_ref[:split_idx]
        q_real_cal = q_noisy[:split_idx]
        q_init_cal = q_real_cal[0]

        delay_sweep: list[dict[str, Any]] = []
        best_delay = 0
        best_opt: Any = None
        best_rmse = math.inf
        for d_step in (0, 1, 2):
            def _res(x: np.ndarray, _ds: int = d_step) -> np.ndarray:
                m_try = _apply_params_to_model(
                    base_model,
                    d_idx,
                    damping_scale=float(x[0]),
                    armature_scale=float(x[1]),
                    frictionloss=float(x[2]),
                    kp_scale=1.0,
                )
                q_sim = _simulate_closed_loop_pd(
                    m_try,
                    q_ref_cal,
                    q_init_cal,
                    q_idx,
                    d_idx,
                    act_idx,
                    kps,
                    kds,
                    kp_scale=float(x[3]),
                    delay_steps=_ds,
                    control_hz=control_hz,
                    bench_fixed_base=has_free,
                )
                return (q_sim - q_real_cal).reshape(-1)

            opt_d = least_squares(
                _res,
                x0,
                bounds=(lo, hi),
                method="trf",
                max_nfev=max(8, per_delay_budget),
                xtol=1e-4,
                ftol=1e-4,
                diff_step=2e-2,
            )
            rmse_d = math.degrees(float(np.sqrt(np.mean(opt_d.fun**2))))
            delay_sweep.append({"delay_steps": d_step, "delay_ms": round(d_step * ctrl_dt * 1000.0, 1), "rmse_deg": round(rmse_d, 3)})
            if rmse_d < best_rmse:
                best_rmse = rmse_d
                best_delay = d_step
                best_opt = opt_d

        fitted = {name: round(float(best_opt.x[i]), 4) for i, name in enumerate(p_names)}
        q_sim_nom = _simulate_closed_loop_pd(
            base_model, q_ref, q_init_cal, q_idx, d_idx, act_idx, kps, kds,
            kp_scale=1.0, delay_steps=0, control_hz=control_hz, bench_fixed_base=has_free,
        )
        m_fit = _apply_params_to_model(
            base_model,
            d_idx,
            damping_scale=fitted["damping_scale"],
            armature_scale=fitted["armature_scale"],
            frictionloss=fitted["frictionloss"],
            kp_scale=1.0,
        )
        q_sim_fit = _simulate_closed_loop_pd(
            m_fit, q_ref, q_init_cal, q_idx, d_idx, act_idx, kps, kds,
            kp_scale=fitted["kp_scale"], delay_steps=best_delay, control_hz=control_hz, bench_fixed_base=has_free,
        )

        diff_nom_cal = q_sim_nom[:split_idx] - q_real_cal
        diff_fit_cal = q_sim_fit[:split_idx] - q_real_cal
        diff_nom_val = q_sim_nom[split_idx:] - q_noisy[split_idx:]
        diff_fit_val = q_sim_fit[split_idx:] - q_noisy[split_idx:]

        cal_before = math.degrees(float(np.sqrt(np.mean(diff_nom_cal**2))))
        cal_after = math.degrees(float(np.sqrt(np.mean(diff_fit_cal**2))))
        cal_red = 100.0 * (cal_before - cal_after) / max(cal_before, 1e-6)
        pre_val = math.degrees(float(np.sqrt(np.mean(diff_nom_val**2))))
        post_val = math.degrees(float(np.sqrt(np.mean(diff_fit_val**2))))
        pre_peak = math.degrees(float(np.max(np.abs(diff_nom_val))))
        post_peak = math.degrees(float(np.max(np.abs(diff_fit_val))))
        val_red = 100.0 * (pre_val - post_val) / max(pre_val, 1e-6)
        val_cost_red = 100.0 * (float(np.sum(diff_nom_val**2)) - float(np.sum(diff_fit_val**2))) / max(float(np.sum(diff_nom_val**2)), 1e-9)

        rel_err = {
            k: round(abs(float(fitted[k]) - float(truth[k])) / max(abs(float(truth[k])), 1e-6), 4)
            for k in p_names
        }
        delay_exact = best_delay == int(truth["delay_steps"])
        elapsed = round(time.perf_counter() - t0, 2)
        trials.append(
            {
                "seed": seed,
                "n_frames_total": n_steps,
                "n_frames_cal": split_idx,
                "n_frames_val": n_steps - split_idx,
                "ground_truth": truth,
                "fitted_params": {**fitted, "delay_steps": best_delay},
                "param_rel_error": rel_err,
                "delay_exact_match": bool(delay_exact),
                "cal_before_rmse_deg": round(cal_before, 3),
                "cal_after_rmse_deg": round(cal_after, 3),
                "cal_rmse_reduction_pct": round(cal_red, 2),
                "val_before_rmse_deg": round(pre_val, 4),
                "val_after_rmse_deg": round(post_val, 4),
                "val_before_peak_deg": round(pre_peak, 4),
                "val_after_peak_deg": round(post_peak, 4),
                "val_rmse_reduction_pct": round(val_red, 2),
                "val_cost_reduction_pct": round(val_cost_red, 2),
                "nfev": int(best_opt.nfev),
                "runtime_sec": elapsed,
                "backend": "scipy_trf_closed_loop_pd_rollout",
                "delay_sweep": delay_sweep,
            }
        )
        print(
            f"  [PD] trial {seed:02d} | delay {truth['delay_steps']}->{best_delay} ({'OK' if delay_exact else 'MISS'}) "
            f"| val RMSE {pre_val:.3f}->{post_val:.3f} deg ({val_red:+.1f}%) "
            f"| damp={rel_err['damping_scale']*100:.1f}% arm={rel_err['armature_scale']*100:.1f}% "
            f"fric={rel_err['frictionloss']*100:.1f}% kp={rel_err['kp_scale']*100:.1f}% "
            f"| {elapsed:.2f}s",
            flush=True,
        )

    summary = {
        "val_before_rmse_deg": _summary_stats([t["val_before_rmse_deg"] for t in trials]),
        "val_after_rmse_deg": _summary_stats([t["val_after_rmse_deg"] for t in trials]),
        "val_before_peak_deg": _summary_stats([t["val_before_peak_deg"] for t in trials]),
        "val_after_peak_deg": _summary_stats([t["val_after_peak_deg"] for t in trials]),
        "val_rmse_reduction_pct": _summary_stats([t["val_rmse_reduction_pct"] for t in trials]),
        "val_cost_reduction_pct": _summary_stats([t["val_cost_reduction_pct"] for t in trials]),
        "cal_rmse_reduction_pct": _summary_stats([t["cal_rmse_reduction_pct"] for t in trials]),
        "param_rel_error": {
            k: _summary_stats([t["param_rel_error"][k] for t in trials])
            for k in p_names
        },
        "delay_exact_match_pct": round(100.0 * sum(1 for t in trials if t["delay_exact_match"]) / len(trials), 2),
        "delay_exact_match_count": sum(1 for t in trials if t["delay_exact_match"]),
        "runtime_sec": _summary_stats([t["runtime_sec"] for t in trials]),
    }

    return {
        "benchmark": "track_c_sysid_15trials_closed_loop_pd",
        "model_id": model_id,
        "excitation_mode": "closed_loop_pd_tracking",
        "mujoco_version": mujoco.__version__,
        "n_trials": len(trials),
        "duration_s": duration_s,
        "control_hz": control_hz,
        "calibration_fraction": cal_frac,
        "validation_fraction": round(1.0 - cal_frac, 4),
        "encoder_noise_std_rad": noise_std_rad,
        "max_nfev_per_delay": max_nfev,
        "parameter_ranges": {
            "damping_scale": [0.55, 2.10],
            "armature_scale": [0.60, 1.80],
            "frictionloss_nm": [0.08, 0.95],
            "kp_scale": [0.82, 1.18],
            "delay_steps": [0, 1, 2],
        },
        "total_wall_clock_sec": round(time.perf_counter() - t_bench0, 2),
        "summary": summary,
        "trials": trials,
    }


def _run_open_loop_suite(
    model_id: str,
    *,
    n_trials: int,
    duration_s: float,
    control_hz: float,
    noise_std_rad: float,
    cal_frac: float,
    max_nfev: int,
) -> dict[str, Any]:
    import mujoco

    spec = get_model_spec(model_id)
    if spec is None or not spec.path.is_file():
        raise FileNotFoundError(f"Model missing: {model_id}")
    base_model = mujoco.MjModel.from_xml_path(str(spec.path))

    trials: list[dict[str, Any]] = []
    t_bench0 = time.perf_counter()
    print(
        f"[SysID] Running {n_trials} trials on {model_id} "
        f"(dur={duration_s:.1f}s, cal={int(cal_frac*100)}%, val={int((1-cal_frac)*100)}%, "
        f"noise={noise_std_rad} rad)...",
        flush=True,
    )

    for seed in range(n_trials):
        full_log, truth = _generate_trial_log(
            model_id,
            seed=seed,
            duration_s=duration_s,
            control_hz=control_hz,
            noise_std_rad=noise_std_rad,
        )
        split_idx = int(round(full_log.n_frames * cal_frac))

        cal_log = RealRobotLog(
            log_id=f"{full_log.log_id}_cal",
            model_id=full_log.model_id,
            source_name=full_log.source_name,
            timestamps=full_log.timestamps[:split_idx],
            qpos_real=full_log.qpos_real[:split_idx],
            ctrl_cmd=full_log.ctrl_cmd[:split_idx],
            joint_names=full_log.joint_names,
            actuator_names=full_log.actuator_names,
            metadata=dict(full_log.metadata),
        )

        cal_res = run_sysid_calibration(
            cal_log,
            fit_damping=True,
            fit_armature=True,
            fit_frictionloss=True,
            fit_kp=True,
            fit_delay=True,
            max_nfev=max_nfev,
            export_xml=False,
        )

        fitted = cal_res["fitted_params"]
        best_delay = int(cal_res["best_delay_steps"])

        # Evaluate full open-loop rollout (zero peeking at validation state) on held-out final 40%
        q_idx, d_idx, act_idx, _ = _prepare_model_mapping(base_model, full_log)
        fix_base = bool(full_log.metadata.get("bench_fixed_base", True))

        q_sim_nom = _simulate_trajectory(base_model, full_log, q_idx, act_idx, delay_steps=0, bench_fixed_base=fix_base)
        m_fit = _apply_params_to_model(
            base_model,
            d_idx,
            damping_scale=fitted["damping_scale"],
            armature_scale=fitted["armature_scale"],
            frictionloss=fitted["frictionloss"],
            kp_scale=fitted["kp_scale"],
        )
        q_sim_fit = _simulate_trajectory(m_fit, full_log, q_idx, act_idx, delay_steps=best_delay, bench_fixed_base=fix_base)

        diff_nom_val = q_sim_nom[split_idx:] - full_log.qpos_real[split_idx:]
        diff_fit_val = q_sim_fit[split_idx:] - full_log.qpos_real[split_idx:]

        pre_val_rmse_deg = math.degrees(float(np.sqrt(np.mean(diff_nom_val**2))))
        post_val_rmse_deg = math.degrees(float(np.sqrt(np.mean(diff_fit_val**2))))
        pre_val_peak_deg = math.degrees(float(np.max(np.abs(diff_nom_val))))
        post_val_peak_deg = math.degrees(float(np.max(np.abs(diff_fit_val))))
        val_rmse_reduction_pct = 100.0 * (pre_val_rmse_deg - post_val_rmse_deg) / max(pre_val_rmse_deg, 1e-6)
        val_cost_reduction_pct = 100.0 * (float(np.sum(diff_nom_val**2)) - float(np.sum(diff_fit_val**2))) / max(float(np.sum(diff_nom_val**2)), 1e-9)

        rel_err = {
            k: round(abs(float(fitted[k]) - float(truth[k])) / max(abs(float(truth[k])), 1e-6), 4)
            for k in ("damping_scale", "armature_scale", "frictionloss", "kp_scale")
        }
        delay_exact = (best_delay == int(truth["delay_steps"]))

        row = {
            "seed": seed,
            "n_frames_total": full_log.n_frames,
            "n_frames_cal": split_idx,
            "n_frames_val": full_log.n_frames - split_idx,
            "ground_truth": truth,
            "fitted_params": {**fitted, "delay_steps": best_delay},
            "param_rel_error": rel_err,
            "delay_exact_match": bool(delay_exact),
            "cal_before_rmse_deg": float(cal_res["before_rmse_deg"]),
            "cal_after_rmse_deg": float(cal_res["after_rmse_deg"]),
            "cal_rmse_reduction_pct": float(cal_res["rmse_reduction_pct"]),
            "val_before_rmse_deg": round(pre_val_rmse_deg, 4),
            "val_after_rmse_deg": round(post_val_rmse_deg, 4),
            "val_before_peak_deg": round(pre_val_peak_deg, 4),
            "val_after_peak_deg": round(post_val_peak_deg, 4),
            "val_rmse_reduction_pct": round(val_rmse_reduction_pct, 2),
            "val_cost_reduction_pct": round(val_cost_reduction_pct, 2),
            "nfev": int(cal_res["nfev"]),
            "runtime_sec": float(cal_res["elapsed_s"]),
            "backend": cal_res["backend"],
            "delay_sweep": cal_res["delay_sweep"],
            "dr_bounds_2sigma": cal_res["dr_bounds_2sigma"],
        }
        trials.append(row)
        print(
            f"  trial {seed:02d} | delay {truth['delay_steps']}->{best_delay} ({'OK' if delay_exact else 'MISS'}) "
            f"| val RMSE {pre_val_rmse_deg:.3f}->{post_val_rmse_deg:.3f} deg ({val_rmse_reduction_pct:+.1f}%) "
            f"| damp_err={rel_err['damping_scale']*100:.1f}% arm_err={rel_err['armature_scale']*100:.1f}% "
            f"fric_err={rel_err['frictionloss']*100:.1f}% kp_err={rel_err['kp_scale']*100:.1f}% "
            f"| {row['runtime_sec']:.2f}s",
            flush=True,
        )

    summary = {
        "val_before_rmse_deg": _summary_stats([t["val_before_rmse_deg"] for t in trials]),
        "val_after_rmse_deg": _summary_stats([t["val_after_rmse_deg"] for t in trials]),
        "val_before_peak_deg": _summary_stats([t["val_before_peak_deg"] for t in trials]),
        "val_after_peak_deg": _summary_stats([t["val_after_peak_deg"] for t in trials]),
        "val_rmse_reduction_pct": _summary_stats([t["val_rmse_reduction_pct"] for t in trials]),
        "val_cost_reduction_pct": _summary_stats([t["val_cost_reduction_pct"] for t in trials]),
        "cal_rmse_reduction_pct": _summary_stats([t["cal_rmse_reduction_pct"] for t in trials]),
        "param_rel_error": {
            k: _summary_stats([t["param_rel_error"][k] for t in trials])
            for k in ("damping_scale", "armature_scale", "frictionloss", "kp_scale")
        },
        "delay_exact_match_pct": round(100.0 * sum(1 for t in trials if t["delay_exact_match"]) / len(trials), 2),
        "delay_exact_match_count": sum(1 for t in trials if t["delay_exact_match"]),
        "runtime_sec": _summary_stats([t["runtime_sec"] for t in trials]),
    }

    return {
        "benchmark": "track_c_sysid_15trials",
        "model_id": model_id,
        "mujoco_version": mujoco.__version__,
        "n_trials": len(trials),
        "duration_s": duration_s,
        "control_hz": control_hz,
        "calibration_fraction": cal_frac,
        "validation_fraction": round(1.0 - cal_frac, 4),
        "encoder_noise_std_rad": noise_std_rad,
        "max_nfev_per_delay": max_nfev,
        "parameter_ranges": {
            "damping_scale": [0.55, 2.10],
            "armature_scale": [0.60, 1.80],
            "frictionloss_nm": [0.08, 0.95],
            "kp_scale": [0.82, 1.18],
            "delay_steps": [0, 1, 2],
        },
        "total_wall_clock_sec": round(time.perf_counter() - t_bench0, 2),
        "summary": summary,
        "trials": trials,
    }


def _print_suite_summary(label: str, payload: dict[str, Any]) -> None:
    s = payload["summary"]
    n = payload["n_trials"]
    print(
        f"\n  [{label}] Held-out RMSE: {s['val_before_rmse_deg']['mean']:.3f} -> {s['val_after_rmse_deg']['mean']:.3f} deg "
        f"(reduction {s['val_rmse_reduction_pct']['mean']:.1f}% ± {s['val_rmse_reduction_pct']['std']:.1f}%, "
        f"median {s['val_rmse_reduction_pct']['median']:.1f}%, IQR {s['val_rmse_reduction_pct']['iqr']:.1f}%)\n"
        f"    Delay exact match: {s['delay_exact_match_count']}/{n} ({s['delay_exact_match_pct']:.1f}%)\n"
        f"    Median rel error: damp={s['param_rel_error']['damping_scale']['median']*100:.2f}%, "
        f"arm={s['param_rel_error']['armature_scale']['median']*100:.2f}%, "
        f"fric={s['param_rel_error']['frictionloss']['median']*100:.2f}%, "
        f"kp={s['param_rel_error']['kp_scale']['median']*100:.2f}%",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Run 15-Trial Controlled Real2Sim Nonlinear SysID Benchmark")
    p.add_argument("--model-id", type=str, default="both", choices=["both", "all", "unitree_go2", "robotera_l7"])
    p.add_argument("--n-trials", "--trials", dest="n_trials", type=int, default=15)
    p.add_argument("--duration-s", type=float, default=4.0)
    p.add_argument("--control-hz", type=float, default=50.0)
    p.add_argument("--noise-std-rad", type=float, default=0.003)
    p.add_argument("--cal-frac", type=float, default=0.60)
    p.add_argument("--max-nfev", type=int, default=60)
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "track_c_sysid_15trials.json")
    args = p.parse_args()

    created_links: list[Path] = []
    try:
        common_kw = dict(
            n_trials=args.n_trials,
            duration_s=args.duration_s,
            control_hz=args.control_hz,
            noise_std_rad=args.noise_std_rad,
            cal_frac=args.cal_frac,
            max_nfev=args.max_nfev,
        )
        if args.model_id in ("both", "all"):
            for mid in ("unitree_go2", "robotera_l7"):
                lk = _ensure_meshes_link_for_model(mid)
                if lk is not None:
                    created_links.append(lk)
            payload = _run_open_loop_suite("unitree_go2", **common_kw)
            l7_open = _run_open_loop_suite("robotera_l7", **common_kw)
            l7_pd = _run_closed_loop_pd_suite("robotera_l7", **common_kw)
            payload["secondary_embodiment_robotera_l7"] = l7_open
            payload["robotera_l7_closed_loop_pd"] = l7_pd
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\n[Done] Wrote unified 3-regime SysID benchmark to {args.out}", flush=True)
            _print_suite_summary("unitree_go2", payload)
            _print_suite_summary("robotera_l7 (open-loop)", l7_open)
            _print_suite_summary("robotera_l7 (closed-loop PD)", l7_pd)
        else:
            lk = _ensure_meshes_link_for_model(args.model_id)
            if lk is not None:
                created_links.append(lk)
            payload = _run_open_loop_suite(args.model_id, **common_kw)
            if args.model_id == "robotera_l7":
                payload["closed_loop_pd"] = _run_closed_loop_pd_suite("robotera_l7", **common_kw)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\n[Done] Wrote {args.out}", flush=True)
            _print_suite_summary(args.model_id, payload)
    finally:
        for lk in created_links:
            if lk.is_symlink():
                lk.unlink()


if __name__ == "__main__":
    main()
