#!/usr/bin/env python3
"""Standardized Full-STL CPU MuJoCo 4.x Sim2Sim benchmark for 29-DoF agile skills.

Evaluates installed Robotera L7 whole-body BeyondMimic policies under an identical protocol:
  - 10.0 s multi-cycle nominal rollout (survival, peak swing/airborne foot clearance,
    lower/upper joint tracking RMSE, stance-foot skating velocity, mechanical power,
    dimensionless Cost of Transport, torque RMS, peak torque & saturation %)
  - Friction robustness sweep: mu in {0.20, 0.25, 0.40, 0.60, 0.90, 1.20}
  - Payload robustness sweep: delta_m in {0, 4, 8, 12} kg
  - 8-direction impulse push recovery envelope: 0..315 deg (45 deg steps), 0.15 s pulse
  - Sim2Real 7-gate readiness assessment (studio.rl.sim2real.evaluate_sim2real_readiness)
  - Training curve summary from metrics_history.json / policy_meta.json / live_status.json

Writes structured JSON to ``benchmarks/results/track_a_agile_skills.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio.policy.runner import PolicyRunner
from studio.rl.sim2real import evaluate_sim2real_readiness

DEFAULT_POLICIES: tuple[str, ...] = (
    "l7_shanshenbu_v5",
    "l7_athletic_jump_v1",
    "l7_kungfu_kick_v1",
)
FRICTION_SWEEP_MUS: tuple[float, ...] = (0.20, 0.25, 0.40, 0.60, 0.90, 1.20)
PAYLOAD_SWEEP_KGS: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0)
PUSH_ANGLES_DEG: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
PUSH_FORCES_N: tuple[float, ...] = (
    40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0, 200.0,
    240.0, 280.0, 320.0, 360.0, 400.0,
)
PUSH_DURATION_S: float = 0.15
PUSH_TIME_S: float = 2.0
SETTLE_SKIP_S: float = 0.4
SOLE_LOCAL = np.array([0.0394, 0.0, -0.0680], dtype=np.float64)
GRAVITY_MPS2: float = 9.81
STANCE_Z_THRESH_M: float = 0.025


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _resolve_ref_npz(policy_dir: Path, meta: dict[str, Any]) -> Path:
    candidates: list[Path] = []
    meta_ref = str(meta.get("ref_motion_file") or meta.get("ref_motion") or "").strip()
    if meta_ref:
        candidates.append(policy_dir / meta_ref)
        candidates.append(ROOT_DIR / "rl_lab" / "assets" / meta_ref)
    candidates.append(policy_dir / "ref_motion.npz")
    task = str(meta.get("train_task") or "").strip().lower()
    if task:
        candidates.append(ROOT_DIR / "rl_lab" / "assets" / f"{task}_ref.npz")
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate reference motion npz for {policy_dir.name}")


def _extract_training_summary(policy_id: str, policy_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    out_dir = ROOT_DIR / "rl_lab" / "outputs" / policy_id
    hist_obj = (
        _read_json(policy_dir / "metrics_history.json")
        or _read_json(out_dir / "metrics_history.json")
        or {}
    )
    live_obj = _read_json(out_dir / "live_status.json") or {}
    history = hist_obj.get("history") if isinstance(hist_obj.get("history"), list) else []

    gpu_name = str(
        hist_obj.get("gpu_name")
        or meta.get("gpu_name")
        or (live_obj.get("gpu_stats") or {}).get("name")
        or live_obj.get("gpu")
        or "unknown"
    )
    wall_clock_s = float(
        hist_obj.get("wall_clock_s")
        or meta.get("wall_clock_s")
        or hist_obj.get("elapsed_sec")
        or meta.get("train_elapsed_sec")
        or 0.0
    )
    total_env_steps = int(
        hist_obj.get("total_env_steps")
        or meta.get("total_env_steps")
        or meta.get("train_total_steps")
        or (history[-1].get("env_steps", 0) if history else 0)
    )
    steps_per_sec = float(
        hist_obj.get("steps_per_sec")
        or meta.get("steps_per_sec")
        or (total_env_steps / wall_clock_s if wall_clock_s > 0 else 0.0)
    )

    curve_keys = (
        "iter",
        "env_steps",
        "fps",
        "ep_len",
        "step_reward",
        "joint_err_rad",
        "lower_err_rad",
        "upper_err_rad",
        "feet_err_m",
        "lfoot_z_max",
        "rfoot_z_max",
        "slip_mps",
        "torque_rms",
        "fall_rate",
        "approx_kl",
        "lr",
    )
    # Keep every iteration (<= ~500 rows) compactly for curve plotting
    curve_rows = [
        {k: row[k] for k in curve_keys if k in row}
        for row in history
        if isinstance(row, dict)
    ]

    best_iter = int(hist_obj.get("best_checkpoint_iter") or meta.get("best_checkpoint_iter") or 0)
    final_row = history[-1] if history and isinstance(history[-1], dict) else (meta.get("final_metrics") or {})

    return {
        "gpu_name": gpu_name,
        "seed": meta.get("seed", hist_obj.get("seed")),
        "num_envs": int(hist_obj.get("num_envs") or meta.get("train_num_envs") or 0),
        "iterations": int(hist_obj.get("iterations") or meta.get("train_iterations") or len(history)),
        "best_checkpoint_iter": best_iter,
        "total_env_steps": total_env_steps,
        "wall_clock_s": round(wall_clock_s, 1),
        "steps_per_sec": round(steps_per_sec, 1),
        "onnx_verify_max_diff": meta.get("onnx_verify_max_diff"),
        "reward_config": hist_obj.get("reward_config") or meta.get("reward_config") or {},
        "final_metrics": final_row,
        "per_iter_count": len(curve_rows),
        "curve": curve_rows,
    }


def _run_rollout(
    runner: PolicyRunner,
    *,
    ref_q: np.ndarray,
    lb_id: int,
    rb_id: int,
    duration_s: float,
    friction_mu: float = 0.90,
    payload_kg: float = 0.0,
    push_force_n: float = 0.0,
    push_dir_deg: float = 0.0,
    push_time_s: float = PUSH_TIME_S,
    push_duration_s: float = PUSH_DURATION_S,
) -> dict[str, Any]:
    runner.set_environment(
        reset_defaults=True,
        friction_mu=float(friction_mu),
        payload_kg=float(payload_kg),
    )
    runner.reset()
    runner.set_command(vx=0.0, vy=0.0, yaw_rate=0.0)

    m = runner._model
    d = runner._data
    hz = float(runner._meta.get("control_hz") or 50.0)
    dt = 1.0 / hz
    total_steps = max(1, int(round(duration_s * hz)))
    skip_steps = min(int(round(SETTLE_SKIP_S * hz)), max(0, total_steps // 4))
    push_step = int(round(push_time_s * hz))
    t_cyc = max(1, len(ref_q) - 1)
    n_act = min(29, int(m.nu))
    tau_lims = np.maximum(np.max(np.abs(m.actuator_ctrlrange[:n_act]), axis=1), 1.0)
    total_mass_kg = float(np.sum(m.body_mass))

    prev_lp = d.xpos[lb_id] + d.xmat[lb_id].reshape(3, 3) @ SOLE_LOCAL
    prev_rp = d.xpos[rb_id] + d.xmat[rb_id].reshape(3, 3) @ SOLE_LOCAL

    tilts: list[float] = []
    zs: list[float] = []
    lower_sq: list[float] = []
    upper_sq: list[float] = []
    all_sq: list[float] = []
    slips_mm_s: list[float] = []
    torques_rms: list[float] = []
    sat_pcts: list[float] = []
    abs_powers_w: list[float] = []
    pos_powers_w: list[float] = []
    horiz_speeds: list[float] = []
    lf_zs: list[float] = []
    rf_zs: list[float] = []
    peak_tau_nm = 0.0
    survived = 0
    fell = False
    finite = True

    for k in range(total_steps):
        if push_force_n > 0.0 and k == push_step:
            runner.apply_push(force_n=push_force_n, direction_deg=push_dir_deg, duration_s=push_duration_s)
        st = runner.step(1)
        d = runner._data

        if not bool(st["finite"]):
            finite = False
            fell = True
            break

        idx = (k + 1) % t_cyc
        q_now = d.qpos[7 : 7 + n_act]
        dq_now = d.qvel[6 : 6 + n_act]
        tau = d.ctrl[:n_act]
        q_err2 = (q_now - ref_q[idx, :n_act]) ** 2
        lower_sq.append(float(np.mean(q_err2[:12])))
        upper_sq.append(float(np.mean(q_err2[12:])))
        all_sq.append(float(np.mean(q_err2)))

        roll, pitch = float(st["base_rpy"][0]), float(st["base_rpy"][1])
        tilts.append(math.degrees(math.hypot(roll, pitch)))
        zs.append(float(st["base_z"]))

        lp = d.xpos[lb_id] + d.xmat[lb_id].reshape(3, 3) @ SOLE_LOCAL
        rp = d.xpos[rb_id] + d.xmat[rb_id].reshape(3, 3) @ SOLE_LOCAL
        lf_zs.append(float(lp[2]))
        rf_zs.append(float(rp[2]))
        if lp[2] < STANCE_Z_THRESH_M:
            slips_mm_s.append(float(np.linalg.norm((lp[:2] - prev_lp[:2]) / dt)) * 1000.0)
        if rp[2] < STANCE_Z_THRESH_M:
            slips_mm_s.append(float(np.linalg.norm((rp[:2] - prev_rp[:2]) / dt)) * 1000.0)
        prev_lp, prev_rp = lp.copy(), rp.copy()

        abs_tau = np.abs(tau)
        torques_rms.append(float(np.sqrt(np.mean(np.square(tau)))))
        peak_tau_nm = max(peak_tau_nm, float(np.max(abs_tau)))
        sat_pcts.append(float(100.0 * np.mean(abs_tau >= 0.98 * tau_lims)))
        inst_power = tau * dq_now
        abs_powers_w.append(float(np.sum(np.abs(inst_power))))
        pos_powers_w.append(float(np.sum(np.maximum(inst_power, 0.0))))
        horiz_speeds.append(float(math.hypot(float(d.qvel[0]), float(d.qvel[1]))))

        if bool(st["fell"]):
            fell = True
            break
        survived += 1

    survived_full = (not fell) and finite and (survived == total_steps)
    lf_post = np.asarray(lf_zs[skip_steps:], dtype=np.float64) if len(lf_zs) > skip_steps else np.zeros(1)
    rf_post = np.asarray(rf_zs[skip_steps:], dtype=np.float64) if len(rf_zs) > skip_steps else np.zeros(1)

    mean_abs_power_w = float(np.mean(abs_powers_w)) if abs_powers_w else 0.0
    mean_pos_power_w = float(np.mean(pos_powers_w)) if pos_powers_w else 0.0
    mean_v = float(np.mean(horiz_speeds)) if horiz_speeds else 0.0
    cot_abs = (mean_abs_power_w / (total_mass_kg * GRAVITY_MPS2 * mean_v)) if mean_v >= 0.02 else None
    cot_pos = (mean_pos_power_w / (total_mass_kg * GRAVITY_MPS2 * mean_v)) if mean_v >= 0.02 else None

    return {
        "survival_rate": 1.0 if survived_full else 0.0,
        "survived_full": survived_full,
        "fell": fell,
        "finite": finite,
        "survived_sec": round(survived / hz, 2),
        "target_sec": round(duration_s, 2),
        "completion_pct": round(100.0 * survived / total_steps, 1),
        "peak_left_foot_clearance_cm": round(max(0.0, float(np.max(lf_post))) * 100.0, 2),
        "peak_right_foot_clearance_cm": round(max(0.0, float(np.max(rf_post))) * 100.0, 2),
        "peak_swing_foot_clearance_cm": round(max(0.0, float(np.max(lf_post)), float(np.max(rf_post))) * 100.0, 2),
        "peak_both_feet_air_cm": round(max(0.0, float(np.max(np.minimum(lf_post, rf_post)))) * 100.0, 2),
        "lower_joint_rmse_deg": round(math.degrees(math.sqrt(float(np.mean(lower_sq)))) if lower_sq else 99.0, 2),
        "upper_joint_rmse_deg": round(math.degrees(math.sqrt(float(np.mean(upper_sq)))) if upper_sq else 99.0, 2),
        "all_joint_rmse_deg": round(math.degrees(math.sqrt(float(np.mean(all_sq)))) if all_sq else 99.0, 2),
        "stance_foot_slip_mm_s": round(float(np.mean(slips_mm_s)) if slips_mm_s else 0.0, 2),
        "mean_tilt_deg": round(float(np.mean(tilts)) if tilts else 90.0, 2),
        "max_tilt_deg": round(float(np.max(tilts)) if tilts else 90.0, 2),
        "mean_base_z_m": round(float(np.mean(zs)) if zs else 0.0, 4),
        "min_base_z_m": round(float(np.min(zs)) if zs else 0.0, 4),
        "max_base_z_m": round(float(np.max(zs)) if zs else 0.0, 4),
        "total_mass_kg": round(total_mass_kg, 2),
        "mean_horiz_speed_mps": round(mean_v, 4),
        "mean_mechanical_power_w": round(mean_abs_power_w, 2),
        "mean_positive_power_w": round(mean_pos_power_w, 2),
        "cost_of_transport": round(cot_abs, 3) if cot_abs is not None else None,
        "cost_of_transport_positive": round(cot_pos, 3) if cot_pos is not None else None,
        "torque_rms_nm": round(float(np.mean(torques_rms)) if torques_rms else 0.0, 2),
        "peak_torque_nm": round(peak_tau_nm, 2),
        "mean_torque_saturation_pct": round(float(np.mean(sat_pcts)) if sat_pcts else 0.0, 3),
        "peak_torque_saturation_pct": round(float(np.max(sat_pcts)) if sat_pcts else 0.0, 3),
    }


def benchmark_policy(
    policy_id: str,
    *,
    nominal_duration_s: float = 10.0,
    sweep_duration_s: float = 8.0,
    push_duration_s: float = PUSH_DURATION_S,
    push_forces_n: tuple[float, ...] = PUSH_FORCES_N,
) -> dict[str, Any]:
    import mujoco

    t0 = time.perf_counter()
    policy_dir = ROOT_DIR / "policies" / policy_id
    onnx_path = policy_dir / "policy.onnx"
    meta_path = policy_dir / "policy_meta.json"
    if not onnx_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Installed policy missing in {policy_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ref_npz = _resolve_ref_npz(policy_dir, meta)
    with np.load(ref_npz) as ref:
        ref_q = np.asarray(ref["q_joints"], dtype=np.float64)
        cycle_time_s = float(ref["duration"][0]) if "duration" in ref else (len(ref_q) - 1) * 0.02

    runner = PolicyRunner()
    try:
        runner.load_uploaded(onnx_path, meta_path)
        m = runner._model
        lb_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        rb_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        print(f"[{policy_id}] Nominal {nominal_duration_s:.1f}s rollout (cycle={cycle_time_s:.2f}s)...", flush=True)
        nominal = _run_rollout(
            runner,
            ref_q=ref_q,
            lb_id=lb_id,
            rb_id=rb_id,
            duration_s=nominal_duration_s,
            friction_mu=0.90,
            payload_kg=0.0,
        )
        print(
            f"  -> surv={nominal['survived_sec']:.2f}/{nominal_duration_s:.1f}s fell={nominal['fell']} "
            f"L={nominal['peak_left_foot_clearance_cm']:.1f}cm R={nominal['peak_right_foot_clearance_cm']:.1f}cm "
            f"lowRMSE={nominal['lower_joint_rmse_deg']:.2f}deg slip={nominal['stance_foot_slip_mm_s']:.1f}mm/s "
            f"P={nominal['mean_mechanical_power_w']:.1f}W tauRMS={nominal['torque_rms_nm']:.1f}Nm",
            flush=True,
        )

        print(f"[{policy_id}] Friction sweep mu={list(FRICTION_SWEEP_MUS)}...", flush=True)
        friction_sweep: list[dict[str, Any]] = []
        for mu in FRICTION_SWEEP_MUS:
            r = _run_rollout(
                runner,
                ref_q=ref_q,
                lb_id=lb_id,
                rb_id=rb_id,
                duration_s=sweep_duration_s,
                friction_mu=mu,
                payload_kg=0.0,
            )
            friction_sweep.append(
                {
                    "friction_mu": mu,
                    "survived_full": r["survived_full"],
                    "fell": r["fell"],
                    "survived_sec": r["survived_sec"],
                    "max_tilt_deg": r["max_tilt_deg"],
                    "stance_foot_slip_mm_s": r["stance_foot_slip_mm_s"],
                    "peak_swing_foot_clearance_cm": r["peak_swing_foot_clearance_cm"],
                    "lower_joint_rmse_deg": r["lower_joint_rmse_deg"],
                    "torque_rms_nm": r["torque_rms_nm"],
                }
            )

        print(f"[{policy_id}] Payload sweep dm={list(PAYLOAD_SWEEP_KGS)} kg...", flush=True)
        payload_sweep: list[dict[str, Any]] = []
        for kg in PAYLOAD_SWEEP_KGS:
            r = _run_rollout(
                runner,
                ref_q=ref_q,
                lb_id=lb_id,
                rb_id=rb_id,
                duration_s=sweep_duration_s,
                friction_mu=0.90,
                payload_kg=kg,
            )
            payload_sweep.append(
                {
                    "payload_kg": kg,
                    "survived_full": r["survived_full"],
                    "fell": r["fell"],
                    "survived_sec": r["survived_sec"],
                    "max_tilt_deg": r["max_tilt_deg"],
                    "stance_foot_slip_mm_s": r["stance_foot_slip_mm_s"],
                    "peak_swing_foot_clearance_cm": r["peak_swing_foot_clearance_cm"],
                    "lower_joint_rmse_deg": r["lower_joint_rmse_deg"],
                    "torque_rms_nm": r["torque_rms_nm"],
                    "peak_torque_saturation_pct": r["peak_torque_saturation_pct"],
                }
            )

        print(f"[{policy_id}] 8-dir push envelope ({push_duration_s:.2f}s @ t={PUSH_TIME_S:.1f}s)...", flush=True)
        push_directions: list[dict[str, Any]] = []
        push_dur = min(sweep_duration_s, max(5.0, cycle_time_s))
        for angle in PUSH_ANGLES_DEG:
            max_ok = 0.0
            trials: list[dict[str, Any]] = []
            for f_n in push_forces_n:
                r = _run_rollout(
                    runner,
                    ref_q=ref_q,
                    lb_id=lb_id,
                    rb_id=rb_id,
                    duration_s=push_dur,
                    friction_mu=0.90,
                    payload_kg=0.0,
                    push_force_n=f_n,
                    push_dir_deg=angle,
                    push_time_s=PUSH_TIME_S,
                    push_duration_s=push_duration_s,
                )
                trials.append(
                    {
                        "force_n": f_n,
                        "survived_full": r["survived_full"],
                        "max_tilt_deg": r["max_tilt_deg"],
                    }
                )
                if r["survived_full"]:
                    max_ok = f_n
                else:
                    break
            push_directions.append(
                {
                    "angle_deg": angle,
                    "max_survived_force_n": max_ok,
                    "trials": trials,
                }
            )
    finally:
        runner.close()

    max_forces = [d["max_survived_force_n"] for d in push_directions]
    weakest = min(push_directions, key=lambda x: x["max_survived_force_n"])
    readiness = evaluate_sim2real_readiness(policy_id)
    readiness_compact = {
        "verdict": readiness.get("verdict"),
        "ready": readiness.get("ready"),
        "summary": readiness.get("summary"),
        "gates": [
            {
                "id": g.get("id"),
                "name": g.get("name"),
                "status": g.get("status"),
                "measured_display": g.get("measured_display"),
                "threshold_display": g.get("threshold_display"),
            }
            for g in (readiness.get("gates") or [])
        ],
    }

    training = _extract_training_summary(policy_id, policy_dir, meta)
    elapsed_s = round(time.perf_counter() - t0, 1)

    return {
        "policy_id": policy_id,
        "task": str(meta.get("train_task") or policy_id),
        "ref_motion": ref_npz.name,
        "cycle_time_s": round(cycle_time_s, 3),
        "cycles_in_nominal": round(nominal_duration_s / max(cycle_time_s, 1e-4), 2),
        "eval_elapsed_s": elapsed_s,
        "nominal": nominal,
        "friction_sweep": friction_sweep,
        "friction_pass_count": sum(1 for x in friction_sweep if x["survived_full"]),
        "payload_sweep": payload_sweep,
        "payload_pass_count": sum(1 for x in payload_sweep if x["survived_full"]),
        "push_envelope": {
            "push_time_s": PUSH_TIME_S,
            "push_duration_s": push_duration_s,
            "rollout_duration_s": round(push_dur, 2),
            "forces_tested_n": list(push_forces_n),
            "mean_max_force_n": round(float(np.mean(max_forces)), 1),
            "min_max_force_n": round(float(np.min(max_forces)), 1),
            "max_max_force_n": round(float(np.max(max_forces)), 1),
            "weakest_angle_deg": weakest["angle_deg"],
            "directions": push_directions,
        },
        "sim2real_readiness": readiness_compact,
        "training": training,
    }


def main() -> None:
    import mujoco

    p = argparse.ArgumentParser(description="Benchmark 29-DoF Robotera L7 agile skills in Full-STL CPU MuJoCo")
    p.add_argument("--policies", nargs="+", default=list(DEFAULT_POLICIES))
    p.add_argument("--nominal-duration", type=float, default=10.0)
    p.add_argument("--sweep-duration", type=float, default=8.0)
    p.add_argument("--push-duration", type=float, default=PUSH_DURATION_S)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "benchmarks" / "results" / "track_a_agile_skills.json",
    )
    args = p.parse_args()

    t_all0 = time.perf_counter()
    results: dict[str, Any] = {}
    for pid in args.policies:
        results[pid] = benchmark_policy(
            pid,
            nominal_duration_s=args.nominal_duration,
            sweep_duration_s=args.sweep_duration,
            push_duration_s=args.push_duration,
        )

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_xml": "models/robotera/l7/l7_29dof_neck_fixed.xml",
        "mujoco_version": mujoco.__version__,
        "protocol": {
            "nominal_duration_s": args.nominal_duration,
            "sweep_duration_s": args.sweep_duration,
            "friction_mus": list(FRICTION_SWEEP_MUS),
            "payload_kgs": list(PAYLOAD_SWEEP_KGS),
            "push_angles_deg": list(PUSH_ANGLES_DEG),
            "push_forces_n": list(PUSH_FORCES_N),
            "push_time_s": PUSH_TIME_S,
            "push_duration_s": args.push_duration,
            "stance_z_threshold_m": STANCE_Z_THRESH_M,
            "settle_skip_s": SETTLE_SKIP_S,
            "cot_definition": "mean(sum(|tau * qdot|)) / (m * g * mean(v_horiz)); null when mean(v_horiz) < 0.02 m/s",
        },
        "total_eval_elapsed_s": round(time.perf_counter() - t_all0, 1),
        "policies": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {args.out} ({args.out.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
