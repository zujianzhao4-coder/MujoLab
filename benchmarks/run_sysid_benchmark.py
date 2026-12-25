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


def main() -> None:
    p = argparse.ArgumentParser(description="Run 15-Trial Controlled Real2Sim Nonlinear SysID Benchmark")
    p.add_argument("--model-id", type=str, default="robotera_l7")
    p.add_argument("--n-trials", type=int, default=15)
    p.add_argument("--duration-s", type=float, default=4.0)
    p.add_argument("--control-hz", type=float, default=50.0)
    p.add_argument("--noise-std-rad", type=float, default=0.003)
    p.add_argument("--cal-frac", type=float, default=0.60)
    p.add_argument("--max-nfev", type=int, default=45)
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "track_c_sysid_15trials.json")
    args = p.parse_args()

    created_link = _ensure_meshes_link_for_model(args.model_id)
    try:
        import mujoco

        spec = get_model_spec(args.model_id)
        if spec is None or not spec.path.is_file():
            raise FileNotFoundError(f"Model missing: {args.model_id}")
        base_model = mujoco.MjModel.from_xml_path(str(spec.path))

        trials: list[dict[str, Any]] = []
        t_bench0 = time.perf_counter()
        print(
            f"[SysID] Running {args.n_trials} trials on {args.model_id} "
            f"(dur={args.duration_s:.1f}s, cal={int(args.cal_frac*100)}%, val={int((1-args.cal_frac)*100)}%, "
            f"noise={args.noise_std_rad} rad)...",
            flush=True,
        )

        for seed in range(args.n_trials):
            full_log, truth = _generate_trial_log(
                args.model_id,
                seed=seed,
                duration_s=args.duration_s,
                control_hz=args.control_hz,
                noise_std_rad=args.noise_std_rad,
            )
            split_idx = int(round(full_log.n_frames * args.cal_frac))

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
                max_nfev=args.max_nfev,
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

        payload = {
            "benchmark": "track_c_sysid_15trials",
            "model_id": args.model_id,
            "mujoco_version": mujoco.__version__,
            "n_trials": len(trials),
            "duration_s": args.duration_s,
            "control_hz": args.control_hz,
            "calibration_fraction": args.cal_frac,
            "validation_fraction": round(1.0 - args.cal_frac, 4),
            "encoder_noise_std_rad": args.noise_std_rad,
            "max_nfev_per_delay": args.max_nfev,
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
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[Done] Wrote {args.out} in {payload['total_wall_clock_sec']:.1f}s", flush=True)
        print(
            f"  Held-out RMSE: {summary['val_before_rmse_deg']['mean']:.3f} -> {summary['val_after_rmse_deg']['mean']:.3f} deg "
            f"(reduction {summary['val_rmse_reduction_pct']['mean']:.1f}% ± {summary['val_rmse_reduction_pct']['std']:.1f}%, "
            f"median {summary['val_rmse_reduction_pct']['median']:.1f}%, IQR {summary['val_rmse_reduction_pct']['iqr']:.1f}%)\n"
            f"  Delay exact match: {summary['delay_exact_match_count']}/{len(trials)} ({summary['delay_exact_match_pct']:.1f}%)\n"
            f"  Median rel error: damp={summary['param_rel_error']['damping_scale']['median']*100:.2f}%, "
            f"arm={summary['param_rel_error']['armature_scale']['median']*100:.2f}%, "
            f"fric={summary['param_rel_error']['frictionloss']['median']*100:.2f}%, "
            f"kp={summary['param_rel_error']['kp_scale']['median']*100:.2f}%",
            flush=True,
        )
    finally:
        if created_link is not None and created_link.is_symlink():
            created_link.unlink()


if __name__ == "__main__":
    main()
