#!/usr/bin/env python3
"""3-Morphology Cross-Embodiment Sim2Sim Reality-Gap & Energetics Benchmark.

Compares three distinct embodiments side by side under identical physical protocols
in Full-Mesh CPU MuJoCo 4.x via ``studio.policy.runner.PolicyRunner``:
  1. Full-Size Humanoid : ``robotera_l7`` (``l7_walk_v3``)
  2. Compact Humanoid   : ``unitree_g1``  (``g1_walk_v1``)
  3. Quadruped          : ``unitree_go2`` (``go2_trot_v1``)

Outputs ``benchmarks/results/track_b_cross_embodiment.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl_lab.eval_cross_embodiment import apply_true_floor_friction, compute_foot_state
from studio.policy.runner import PolicyRunner

GRAVITY = 9.81
PUSH_DURATION_S = 0.16
PUSH_AZIMUTHS_DEG = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
SPECIFIC_IMPULSE_GRID = (0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50)  # N·s / kg
FRICTION_SWEEP = (1.0, 0.6, 0.4, 0.25, 0.18, 0.12)

BENCH_TARGETS = (
    {
        "morphology_class": "full_size_humanoid",
        "model_id": "robotera_l7",
        "policy_id": "l7_walk_v3",
        "hip_bodies": ("left_hip_pitch_link", "right_hip_pitch_link"),
    },
    {
        "morphology_class": "compact_humanoid",
        "model_id": "unitree_g1",
        "policy_id": "g1_walk_v1",
        "hip_bodies": ("left_hip_pitch_link", "right_hip_pitch_link"),
    },
    {
        "morphology_class": "quadruped",
        "model_id": "unitree_go2",
        "policy_id": "go2_trot_v1",
        "hip_bodies": ("FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh"),
    },
)


def _measure_hip_height(runner: PolicyRunner, hip_bodies: tuple[str, ...]) -> float:
    import mujoco

    m, d = runner._model, runner._data
    zs = []
    for bn in hip_bodies:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)
        if bid >= 0:
            zs.append(float(d.xpos[bid, 2]))
    return float(np.mean(zs)) if zs else float(d.xpos[runner._base_body_id, 2])


def _load_mjx_training_summary(policies_dir: Path, policy_id: str) -> dict[str, Any]:
    meta_path = policies_dir / policy_id / "policy_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    hist_path = REPO_ROOT / "rl_lab" / "outputs" / policy_id / "metrics_history.json"
    hist_doc = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else {}

    tp = meta.get("mjx_throughput") or hist_doc.get("mjx_throughput")
    if isinstance(tp, dict):
        throughput = {
            "gpu_model": tp.get("gpu_model"),
            "mean_steps_per_sec": tp.get("mean_steps_per_sec"),
            "jit_compile_sec": tp.get("jit_compile_sec"),
            "wall_clock_sec": tp.get("wall_clock_sec"),
            "num_envs": tp.get("num_envs"),
            "iterations": tp.get("iterations"),
            "total_env_steps": tp.get("total_env_steps"),
            "peak_vram_mb": tp.get("peak_vram_mb"),
        }
    else:
        fm = meta.get("final_metrics") or {}
        throughput = {
            "gpu_model": None,
            "mean_steps_per_sec": fm.get("fps"),
            "jit_compile_sec": None,
            "wall_clock_sec": meta.get("train_elapsed_sec"),
            "num_envs": meta.get("train_num_envs"),
            "iterations": meta.get("train_iterations"),
            "total_env_steps": meta.get("train_total_steps"),
            "peak_vram_mb": None,
        }

    mjx_metrics = meta.get("best_metrics") or meta.get("final_metrics") or {}
    return {
        "throughput": throughput,
        "onnx_verify_max_diff": meta.get("onnx_verify_max_diff"),
        "mjx_steady": {
            "vel_err_mps": mjx_metrics.get("vel_err"),
            "tilt_deg": mjx_metrics.get("tilt_deg"),
            "slip_mm_s": round(float(mjx_metrics["slip_mps"]) * 1000.0, 1) if mjx_metrics.get("slip_mps") is not None else None,
            "base_z_m": mjx_metrics.get("base_z", mjx_metrics.get("pelvis_z")),
            "v_fwd_mps": mjx_metrics.get("v_fwd"),
        },
    }


def _run_steady_energetics(
    runner: PolicyRunner,
    model_id: str,
    hip_bodies: tuple[str, ...],
    *,
    vx_cmd: float,
    duration_sec: float = 10.0,
    warmup_sec: float = 1.5,
    mu: float = 0.90,
) -> dict[str, Any]:
    """Run closed-loop steady locomotion and compute CoT, Froude, slip, tilt, vel error."""
    import mujoco

    runner.set_environment(
        friction_mu=mu,
        payload_kg=0.0,
        action_delay_steps=0,
        obs_noise_scale=0.0,
        kp_scale=1.0,
        wind_n=0.0,
    )
    runner.reset()
    apply_true_floor_friction(runner, mu)
    runner.set_command(vx=vx_cmd, vy=0.0, yaw_rate=0.0)

    m, d = runner._model, runner._data
    mass_kg = float(np.sum(m.body_mass))
    h_hip_m = _measure_hip_height(runner, hip_bodies)
    hz = float(runner._meta.get("control_hz") or 50.0)
    ctrl_dt = 1.0 / hz
    decimation = max(1, int(runner._meta.get("decimation") or 10))
    total_steps = max(1, int(round(duration_sec * hz)))
    warmup_steps = min(total_steps - 1, int(round(warmup_sec * hz)))

    leg_act_ids = [int(a) for a in runner._act_idx if a >= 0]
    leg_dof_ids = [int(m.jnt_dofadr[int(m.actuator_trnid[a, 0])]) for a in leg_act_ids]
    all_act_ids = [a for a in range(m.nu) if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)]
    all_dof_ids = [int(m.jnt_dofadr[int(m.actuator_trnid[a, 0])]) for a in all_act_ids]

    prev_feet, _ = compute_foot_state(runner, model_id)
    tilts: list[float] = []
    zs: list[float] = []
    v_fwds: list[float] = []
    v_errs: list[float] = []
    slips_mm_s: list[float] = []
    p_mech_leg_samples: list[float] = []
    p_mech_total_samples: list[float] = []
    torques_rms: list[float] = []
    survived_steps = 0
    fell = False

    # Step manually inside lock so we integrate positive mechanical power at 500 Hz physics rate
    for step_idx in range(total_steps):
        with runner.lock:
            runner._infer_action()
            eff_kps = runner._kps * float(runner._env.get("kp_scale", 1.0))
            step_p_leg = 0.0
            step_p_tot = 0.0
            for _sub in range(decimation):
                d.xfrc_applied[:, :] = 0.0
                q = d.qpos[runner._qpos_idx]
                dq = d.qvel[runner._dof_idx]
                tau = (runner._target_q - q) * eff_kps - dq * runner._kds
                for i, act_id in enumerate(runner._act_idx):
                    if act_id < 0:
                        continue
                    val = float(runner._target_q[i]) if runner._act_position_mode[i] else float(np.clip(tau[i], -runner._tau_limit, runner._tau_limit))
                    if bool(m.actuator_ctrllimited[act_id]):
                        lo, hi = float(m.actuator_ctrlrange[act_id, 0]), float(m.actuator_ctrlrange[act_id, 1])
                        val = max(lo, min(hi, val))
                    d.ctrl[act_id] = val
                if runner._upper_act_idx.size:
                    uq = d.qpos[runner._upper_qpos_idx]
                    udq = d.qvel[runner._upper_dof_idx]
                    for i, act_id in enumerate(runner._upper_act_idx):
                        val = float(runner._upper_default[i]) if runner._upper_act_position_mode[i] else (runner._upper_default[i] - uq[i]) * 80.0 - udq[i] * 4.0
                        if bool(m.actuator_ctrllimited[act_id]):
                            lo, hi = float(m.actuator_ctrlrange[act_id, 0]), float(m.actuator_ctrlrange[act_id, 1])
                            val = max(lo, min(hi, val))
                        d.ctrl[act_id] = val
                mujoco.mj_step(m, d)
                runner._substep_count += 1
                if step_idx >= warmup_steps:
                    f_all = d.actuator_force
                    step_p_leg += sum(max(0.0, float(f_all[a]) * float(d.qvel[di])) for a, di in zip(leg_act_ids, leg_dof_ids))
                    step_p_tot += sum(max(0.0, float(f_all[a]) * float(d.qvel[di])) for a, di in zip(all_act_ids, all_dof_ids))
            mujoco.mj_forward(m, d)
            runner._record_telemetry()
            st = runner.state()

        feet, contacts = compute_foot_state(runner, model_id)
        if step_idx >= warmup_steps:
            if np.any(contacts):
                vel_xy = np.linalg.norm((feet[:, :2] - prev_feet[:, :2]) / ctrl_dt, axis=-1) * 1000.0
                slips_mm_s.append(float(np.mean(vel_xy[contacts])))
            p_mech_leg_samples.append(step_p_leg / decimation)
            p_mech_total_samples.append(step_p_tot / decimation)
            roll, pitch = float(st["base_rpy"][0]), float(st["base_rpy"][1])
            tilts.append(math.degrees(math.hypot(roll, pitch)))
            zs.append(float(st["base_z"]))
            R = d.xmat[runner._base_body_id].reshape(3, 3)
            fwd_xy = R[:2, 0]
            fn = float(np.linalg.norm(fwd_xy))
            fwd_xy = fwd_xy / fn if fn > 1e-6 else np.array([1.0, 0.0])
            left_xy = np.array([-fwd_xy[1], fwd_xy[0]])
            v_fwd = float(np.dot(d.qvel[:2], fwd_xy))
            v_lat = float(np.dot(d.qvel[:2], left_xy))
            v_fwds.append(v_fwd)
            v_errs.append(math.hypot(v_fwd - vx_cmd, v_lat))
            torques_rms.append(float(st["torque_rms_nm"]))
        prev_feet = feet

        if st["fell"] or not st["finite"]:
            fell = True
            break
        survived_steps += 1

    mean_v = float(np.mean(v_fwds)) if v_fwds else 0.0
    p_leg_w = float(np.mean(p_mech_leg_samples)) if p_mech_leg_samples else 0.0
    p_tot_w = float(np.mean(p_mech_total_samples)) if p_mech_total_samples else 0.0
    denom = max(mass_kg * GRAVITY * max(abs(mean_v), 1e-3), 1e-6)
    cot_total = p_tot_w / denom if abs(mean_v) > 0.05 else None
    cot_legs = p_leg_w / denom if abs(mean_v) > 0.05 else None
    froude = (mean_v ** 2) / max(GRAVITY * h_hip_m, 1e-6)
    return {
        "survived_steps": survived_steps,
        "target_steps": total_steps,
        "survived_sec": round(survived_steps / hz, 2),
        "survived_full": (not fell) and (survived_steps == total_steps),
        "fell": fell,
        "mass_kg": round(mass_kg, 3),
        "h_hip_m": round(h_hip_m, 4),
        "vx_cmd_mps": round(vx_cmd, 3),
        "mean_v_fwd_mps": round(mean_v, 4),
        "abs_vfwd_err_mps": round(abs(mean_v - vx_cmd), 4),
        "mean_vel_err_mps": round(float(np.mean(v_errs)) if v_errs else 9.9, 4),
        "mean_base_z_m": round(float(np.mean(zs)) if zs else 0.0, 4),
        "mean_tilt_deg": round(float(np.mean(tilts)) if tilts else 90.0, 2),
        "max_tilt_deg": round(float(np.max(tilts)) if tilts else 90.0, 2),
        "mean_slip_mm_s": round(float(np.mean(slips_mm_s)) if slips_mm_s else 0.0, 1),
        "torque_rms_nm": round(float(np.mean(torques_rms)) if torques_rms else 0.0, 2),
        "p_mech_pos_total_w": round(p_tot_w, 2),
        "p_mech_pos_legs_w": round(p_leg_w, 2),
        "cot_total": round(cot_total, 4) if cot_total is not None else None,
        "cot_legs": round(cot_legs, 4) if cot_legs is not None else None,
        "froude_number": round(froude, 4),
    }


def _run_8dir_push_tolerance(runner: PolicyRunner, *, vx_cmd: float, mass_kg: float) -> dict[str, Any]:
    hz = float(runner._meta.get("control_hz") or 50.0)
    total_steps = int(round(4.5 * hz))
    push_step = int(round(1.5 * hz))

    per_dir: dict[str, dict[str, float]] = {}
    j_norm_vals: list[float] = []
    for deg in PUSH_AZIMUTHS_DEG:
        best_j_per_kg = 0.0
        for j_per_kg in SPECIFIC_IMPULSE_GRID:
            force_n = (j_per_kg * mass_kg) / PUSH_DURATION_S
            runner.set_environment(friction_mu=0.90, payload_kg=0.0, action_delay_steps=0, obs_noise_scale=0.0, kp_scale=1.0, wind_n=0.0)
            runner.reset()
            apply_true_floor_friction(runner, 0.90)
            runner.set_command(vx=vx_cmd, vy=0.0, yaw_rate=0.0)
            ok = True
            for k in range(total_steps):
                if k == push_step:
                    runner.apply_push(force_n=force_n, direction_deg=deg, duration_s=PUSH_DURATION_S)
                st = runner.step(1)
                if st["fell"] or not st["finite"]:
                    ok = False
                    break
            if ok:
                best_j_per_kg = j_per_kg
            else:
                break
        per_dir[f"{int(deg)}deg"] = {
            "j_max_per_kg": round(best_j_per_kg, 3),
            "j_max_ns": round(best_j_per_kg * mass_kg, 2),
            "force_max_n": round((best_j_per_kg * mass_kg) / PUSH_DURATION_S, 1),
        }
        j_norm_vals.append(best_j_per_kg)

    return {
        "push_duration_s": PUSH_DURATION_S,
        "tested_grid_ns_per_kg": list(SPECIFIC_IMPULSE_GRID),
        "per_azimuth": per_dir,
        "mean_j_max_per_kg": round(float(np.mean(j_norm_vals)), 3),
        "min_j_max_per_kg": round(float(np.min(j_norm_vals)), 3),
        "max_j_max_per_kg": round(float(np.max(j_norm_vals)), 3),
    }


def _run_wet_surface_sweep(runner: PolicyRunner, model_id: str, *, vx_cmd: float) -> dict[str, Any]:
    hz = float(runner._meta.get("control_hz") or 50.0)
    ctrl_dt = 1.0 / hz
    total_steps = int(round(6.0 * hz))
    warmup_steps = int(round(1.0 * hz))
    results = []
    mu_min: float | None = None

    for mu in FRICTION_SWEEP:
        runner.set_environment(friction_mu=mu, payload_kg=0.0, action_delay_steps=0, obs_noise_scale=0.0, kp_scale=1.0, wind_n=0.0)
        runner.reset()
        apply_true_floor_friction(runner, mu)
        runner.set_command(vx=vx_cmd, vy=0.0, yaw_rate=0.0)

        prev_feet, _ = compute_foot_state(runner, model_id)
        slips = []
        vfs = []
        tilts = []
        fell = False
        survived_steps = 0
        for k in range(total_steps):
            st = runner.step(1)
            feet, contacts = compute_foot_state(runner, model_id)
            if k >= warmup_steps:
                if np.any(contacts):
                    vxy = np.linalg.norm((feet[:, :2] - prev_feet[:, :2]) / ctrl_dt, axis=-1) * 1000.0
                    slips.append(float(np.mean(vxy[contacts])))
                vfs.append(float(st["v_fwd"]))
                tilts.append(math.degrees(math.hypot(float(st["base_rpy"][0]), float(st["base_rpy"][1]))))
            prev_feet = feet
            if st["fell"] or not st["finite"]:
                fell = True
                break
            survived_steps += 1

        survived = (not fell) and (survived_steps == total_steps)
        if survived:
            mu_min = mu
        results.append(
            {
                "mu": mu,
                "survived": survived,
                "fell": fell,
                "survived_sec": round(survived_steps / hz, 2),
                "mean_v_fwd_mps": round(float(np.mean(vfs)) if vfs else 0.0, 4),
                "mean_slip_mm_s": round(float(np.mean(slips)) if slips else 0.0, 1),
                "max_tilt_deg": round(float(np.max(tilts)) if tilts else 90.0, 2),
            }
        )
    return {
        "friction_grid": list(FRICTION_SWEEP),
        "floor_priority_enforced": 2,
        "mu_min_survived": mu_min,
        "trials": results,
    }


def run_benchmark(out_path: Path, policies_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    embodiments: dict[str, Any] = {}

    for target in BENCH_TARGETS:
        model_id = target["model_id"]
        policy_id = target["policy_id"]
        pdir = policies_dir / policy_id
        meta = json.loads((pdir / "policy_meta.json").read_text(encoding="utf-8"))
        vx_cmd = float((meta.get("cmd_default") or [0.45, 0.0, 0.0])[0])
        print(f"[Bench] Evaluating {model_id} / {policy_id} (vx_cmd={vx_cmd:.2f} m/s)...", flush=True)

        runner = PolicyRunner(policies_dir=policies_dir)
        try:
            runner.load_uploaded(pdir / "policy.onnx", pdir / "policy_meta.json")
            steady = _run_steady_energetics(runner, model_id, target["hip_bodies"], vx_cmd=vx_cmd)
            push = _run_8dir_push_tolerance(runner, vx_cmd=vx_cmd, mass_kg=steady["mass_kg"])
            wet = _run_wet_surface_sweep(runner, model_id, vx_cmd=vx_cmd)
        finally:
            runner.close()

        train_info = _load_mjx_training_summary(policies_dir, policy_id)
        mjx_s = train_info["mjx_steady"]
        sim2sim_gap = {
            "vel_err_gap_mps": round(steady["mean_vel_err_mps"] - float(mjx_s["vel_err_mps"]), 4) if mjx_s.get("vel_err_mps") is not None else None,
            "tilt_gap_deg": round(steady["mean_tilt_deg"] - float(mjx_s["tilt_deg"]), 2) if mjx_s.get("tilt_deg") is not None else None,
            "slip_gap_mm_s": round(steady["mean_slip_mm_s"] - float(mjx_s["slip_mm_s"]), 1) if mjx_s.get("slip_mm_s") is not None else None,
        }

        embodiments[model_id] = {
            "morphology_class": target["morphology_class"],
            "model_id": model_id,
            "policy_id": policy_id,
            "mass_kg": steady["mass_kg"],
            "h_hip_m": steady["h_hip_m"],
            "mjx_training": train_info["throughput"],
            "onnx_verify_max_diff": train_info["onnx_verify_max_diff"],
            "mjx_steady_metrics": mjx_s,
            "full_mesh_cpu_steady": steady,
            "sim2sim_gap_cpu_minus_mjx": sim2sim_gap,
            "energetics": {
                "cot_total": steady["cot_total"],
                "cot_legs": steady["cot_legs"],
                "p_mech_pos_total_w": steady["p_mech_pos_total_w"],
                "p_mech_pos_legs_w": steady["p_mech_pos_legs_w"],
                "froude_number": steady["froude_number"],
            },
            "specific_push_tolerance_8dir": push,
            "wet_surface_sweep": wet,
        }
        print(
            f"  -> survived={steady['survived_full']} v_fwd={steady['mean_v_fwd_mps']:.3f} (cmd {vx_cmd:.2f}) "
            f"tilt={steady['mean_tilt_deg']:.2f}deg slip={steady['mean_slip_mm_s']:.1f}mm/s "
            f"CoT={steady['cot_total']} Fr={steady['froude_number']:.3f} "
            f"J/M(mean/min)={push['mean_j_max_per_kg']:.2f}/{push['min_j_max_per_kg']:.2f} "
            f"mu_min={wet['mu_min_survived']}",
            flush=True,
        )

    payload = {
        "benchmark": "track_b_cross_embodiment",
        "generated_at": time.time(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "protocol": {
            "gravity_mps2": GRAVITY,
            "steady_duration_sec": 10.0,
            "steady_warmup_sec": 1.5,
            "nominal_friction_mu": 0.90,
            "floor_priority_enforced": 2,
            "push_duration_s": PUSH_DURATION_S,
            "push_azimuths_deg": list(PUSH_AZIMUTHS_DEG),
            "specific_impulse_grid_ns_per_kg": list(SPECIFIC_IMPULSE_GRID),
            "friction_sweep": list(FRICTION_SWEEP),
            "cot_formula": "P_mech_pos / (M * g * v_fwd), P_mech_pos = mean_substep(sum(max(0, tau_i * dq_i)))",
            "froude_formula": "v_fwd^2 / (g * h_hip)",
        },
        "embodiments": embodiments,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path} in {payload['elapsed_sec']:.1f}s", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Run 3-morphology cross-embodiment Sim2Sim benchmark")
    p.add_argument("--policies-dir", type=str, default=str(REPO_ROOT / "policies"))
    p.add_argument("--out", type=str, default=str(REPO_ROOT / "benchmarks" / "results" / "track_b_cross_embodiment.json"))
    args = p.parse_args()
    run_benchmark(Path(args.out).resolve(), Path(args.policies_dir).resolve())


if __name__ == "__main__":
    main()
