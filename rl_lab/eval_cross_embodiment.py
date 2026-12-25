#!/usr/bin/env python3
"""Local Full-Mesh CPU MuJoCo 4.x Sim2Sim Evaluator for Cross-Embodiment ONNX Policies.

Evaluates policies via ``studio.policy.runner.PolicyRunner`` and writes:
  - ``sim2sim_eval.json`` (10s / 500-step steady walk + tracking error + foot slip + push sweep)
  - ``stress_test.json``  (nominal, lateral push, true low-friction μ=0.25 with floor priority=2,
    mass-scaled payload, and 20ms latency + noise)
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

from studio.policy.runner import PolicyRunner

GO2_FOOT_GEOMS = ("FL", "FR", "RL", "RR")
G1_FOOT_CORNERS = np.array(
    [
        [-0.05, 0.025, -0.03],
        [-0.05, -0.025, -0.03],
        [0.12, 0.03, -0.03],
        [0.12, -0.03, -0.03],
    ],
    dtype=np.float64,
)
L7_FOOT_SOLE_LOCAL = np.array([0.0394, 0.0, -0.0680], dtype=np.float64)


def apply_true_floor_friction(runner: PolicyRunner, mu: float) -> None:
    """Force floor geom priority=2 so Menagerie feet (priority=1) honor exact floor μ."""
    import mujoco

    m, d = runner._model, runner._data
    for gid in runner._floor_geom_ids:
        if 0 <= gid < m.ngeom:
            m.geom_friction[gid, 0] = float(mu)
            m.geom_priority[gid] = 2
    mujoco.mj_collision(m, d)


def compute_foot_state(runner: PolicyRunner, model_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (foot_pos_xyz [K,3] at sole bottom, contact_bool [K])."""
    import mujoco

    m, d = runner._model, runner._data
    if model_id == "unitree_go2":
        pts = []
        for gn in GO2_FOOT_GEOMS:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
            p = d.geom_xpos[gid].copy()
            p[2] -= float(m.geom_size[gid, 0])
            pts.append(p)
        arr = np.asarray(pts, dtype=np.float64)
        return arr, arr[:, 2] < 0.015

    if model_id == "unitree_g1":
        pts = []
        for bid in (runner._left_foot_bid, runner._right_foot_bid):
            R = d.xmat[bid].reshape(3, 3)
            corners = d.xpos[bid][None, :] + (G1_FOOT_CORNERS @ R.T)
            center = np.mean(corners, axis=0)
            center[2] = float(np.min(corners[:, 2])) - 0.005
            pts.append(center)
        arr = np.asarray(pts, dtype=np.float64)
        return arr, arr[:, 2] < 0.015

    pts = []
    for bid in (runner._left_foot_bid, runner._right_foot_bid):
        R = d.xmat[bid].reshape(3, 3)
        pts.append(d.xpos[bid] + R @ L7_FOOT_SOLE_LOCAL)
    arr = np.asarray(pts, dtype=np.float64)
    contacts = np.asarray(runner._detect_foot_contacts(), dtype=bool)
    return arr, contacts


def eval_episode(
    runner: PolicyRunner,
    model_id: str,
    *,
    vx: float,
    vy: float = 0.0,
    yaw_rate: float = 0.0,
    duration_sec: float = 10.0,
    friction_mu: float | None = None,
    payload_kg: float = 0.0,
    action_delay_steps: int = 0,
    obs_noise_scale: float = 0.0,
    push_force_n: float = 0.0,
    push_time_sec: float = 3.0,
    push_dir_deg: float = 90.0,
    push_dur_sec: float = 0.16,
    warmup_sec: float = 1.5,
) -> dict[str, Any]:
    runner.set_environment(
        friction_mu=0.90 if friction_mu is None else float(friction_mu),
        payload_kg=float(payload_kg),
        action_delay_steps=int(action_delay_steps),
        obs_noise_scale=float(obs_noise_scale),
        kp_scale=1.0,
        wind_n=0.0,
    )
    runner.reset()
    apply_true_floor_friction(runner, 0.90 if friction_mu is None else float(friction_mu))
    runner.set_command(vx=vx, vy=vy, yaw_rate=yaw_rate)

    hz = float(runner._meta.get("control_hz") or 50.0)
    ctrl_dt = 1.0 / hz
    total_steps = max(1, int(round(duration_sec * hz)))
    warmup_steps = min(total_steps - 1, int(round(warmup_sec * hz)))
    push_step = int(round(push_time_sec * hz))

    prev_feet, _ = compute_foot_state(runner, model_id)
    tilts: list[float] = []
    zs: list[float] = []
    v_fwds: list[float] = []
    v_errs: list[float] = []
    slips_mm_s: list[float] = []
    foot_hs: list[float] = []
    torques_rms: list[float] = []
    torques_peak: list[float] = []
    sat_pcts: list[float] = []
    survived_steps = 0
    fell = False

    for step_idx in range(total_steps):
        if push_force_n > 0.0 and step_idx == push_step:
            runner.apply_push(force_n=push_force_n, direction_deg=push_dir_deg, duration_s=push_dur_sec)
        st = runner.step(1)
        d = runner._data
        feet, contacts = compute_foot_state(runner, model_id)
        if np.any(contacts):
            vel_xy = np.linalg.norm((feet[:, :2] - prev_feet[:, :2]) / ctrl_dt, axis=-1) * 1000.0
            slips_mm_s.append(float(np.mean(vel_xy[contacts])))
        prev_feet = feet

        roll, pitch = float(st["base_rpy"][0]), float(st["base_rpy"][1])
        tilt_deg = math.degrees(math.hypot(roll, pitch))
        if step_idx >= warmup_steps:
            tilts.append(tilt_deg)
            zs.append(float(st["base_z"]))
            R = d.xmat[runner._base_body_id].reshape(3, 3)
            fwd_xy = R[:2, 0]
            fn = float(np.linalg.norm(fwd_xy))
            fwd_xy = fwd_xy / fn if fn > 1e-6 else np.array([1.0, 0.0])
            left_xy = np.array([-fwd_xy[1], fwd_xy[0]])
            v_fwd = float(np.dot(d.qvel[:2], fwd_xy))
            v_lat = float(np.dot(d.qvel[:2], left_xy))
            v_fwds.append(v_fwd)
            v_errs.append(math.hypot(v_fwd - vx, v_lat - vy))
            foot_hs.append(float(np.max(feet[:, 2])))
            torques_rms.append(float(st["torque_rms_nm"]))
            torques_peak.append(float(st["peak_torque_nm"]))
            sat_pcts.append(float(st["torque_sat_pct"]))

        if st["fell"] or not st["finite"]:
            fell = True
            break
        survived_steps += 1

    mean_vfwd = float(np.mean(v_fwds)) if v_fwds else 0.0
    return {
        "survived_steps": survived_steps,
        "target_steps": total_steps,
        "survived_sec": round(survived_steps / hz, 2),
        "target_sec": round(duration_sec, 2),
        "survived_full": (not fell) and (survived_steps == total_steps),
        "fell": fell,
        "mean_tilt_deg": round(float(np.mean(tilts)) if tilts else 90.0, 2),
        "max_tilt_deg": round(float(np.max(tilts)) if tilts else 90.0, 2),
        "mean_base_z": round(float(np.mean(zs)) if zs else 0.0, 4),
        "mean_v_fwd": round(mean_vfwd, 4),
        "abs_vfwd_err_mps": round(abs(mean_vfwd - vx), 4),
        "mean_vel_err_mps": round(float(np.mean(v_errs)) if v_errs else 9.9, 4),
        "mean_slip_mm_s": round(float(np.mean(slips_mm_s)) if slips_mm_s else 0.0, 1),
        "max_foot_h_m": round(float(np.max(foot_hs)) if foot_hs else 0.0, 4),
        "torque_rms_nm": round(float(np.mean(torques_rms)) if torques_rms else 0.0, 2),
        "peak_torque_nm": round(max(torques_peak) if torques_peak else 0.0, 2),
        "torque_sat_pct": round(float(np.mean(sat_pcts)) if sat_pcts else 0.0, 2),
    }


def evaluate_policy_dir(policy_dir: Path, *, duration_sec: float = 10.0) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = json.loads((policy_dir / "policy_meta.json").read_text(encoding="utf-8"))
    policy_id = str(meta["policy_id"])
    model_id = str(meta["model_id"])
    cmd_def = meta.get("cmd_default") or [0.45, 0.0, 0.0]
    vx = float(cmd_def[0])

    runner = PolicyRunner(policies_dir=policy_dir.parent)
    try:
        runner.load_uploaded(policy_dir / "policy.onnx", policy_dir / "policy_meta.json")
        robot_mass_kg = float(np.sum(runner._model.body_mass))
        unperturbed = eval_episode(runner, model_id, vx=vx, duration_sec=duration_sec, friction_mu=0.90)

        # Lateral push sweep scaled by body mass
        if model_id == "unitree_go2":
            push_forces = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0]
            payload_test_kg = 3.0
        elif model_id == "unitree_g1":
            push_forces = [40.0, 60.0, 80.0, 100.0, 120.0, 150.0]
            payload_test_kg = 5.0
        else:
            push_forces = [60.0, 80.0, 100.0, 120.0, 150.0, 180.0]
            payload_test_kg = 8.0

        push_sweep = []
        max_lat_push = 0.0
        for pf in push_forces:
            res_lat = eval_episode(
                runner, model_id, vx=vx, duration_sec=5.0, push_force_n=pf, push_time_sec=2.0, push_dir_deg=90.0, warmup_sec=0.5
            )
            res_fwd = eval_episode(
                runner, model_id, vx=vx, duration_sec=5.0, push_force_n=pf, push_time_sec=2.0, push_dir_deg=0.0, warmup_sec=0.5
            )
            both_ok = bool(res_lat["survived_full"] and res_fwd["survived_full"])
            if res_lat["survived_full"]:
                max_lat_push = pf
            push_sweep.append(
                {
                    "force_n": pf,
                    "forward_ok": res_fwd["survived_full"],
                    "lateral_ok": res_lat["survived_full"],
                    "both_ok": both_ok,
                }
            )

        lat_push_n = push_forces[2]  # mid-level push (Go2: 60N, G1: 80N, L7: 100N)
        stress_specs = [
            ("nominal", "Nominal (1G, mu=0.90)", {"friction_mu": 0.90}),
            ("lateral_push", f"Lateral Push ({lat_push_n:.0f}N, 90deg)", {"friction_mu": 0.90, "push_force_n": lat_push_n, "push_time_sec": 1.6, "push_dir_deg": 90.0}),
            ("low_friction", "Low Friction (mu=0.25)", {"friction_mu": 0.25}),
            (f"payload_{int(payload_test_kg)}kg", f"Torso/Base Payload (+{payload_test_kg:.0f} kg)", {"friction_mu": 0.90, "payload_kg": payload_test_kg}),
            ("latency_20ms", "Latency (+20ms) + Obs Noise", {"friction_mu": 0.90, "action_delay_steps": 1, "obs_noise_scale": 1.0}),
        ]
        scenarios = []
        bottlenecks = []
        for sid, label, kw in stress_specs:
            r = eval_episode(runner, model_id, vx=vx, duration_sec=4.0, warmup_sec=0.5, **kw)
            passed = bool(r["survived_full"] and r["max_tilt_deg"] < 35.0)
            note = "Pass" if passed else f"Fail (fell={r['fell']}, max_tilt={r['max_tilt_deg']}deg)"
            if not passed:
                bottlenecks.append(f"{label}: {note}")
            elif r["mean_slip_mm_s"] > 150.0:
                bottlenecks.append(f"{label}: elevated foot slip ({r['mean_slip_mm_s']:.1f} mm/s)")
            scenarios.append(
                {
                    "id": sid,
                    "label": label,
                    "passed": passed,
                    "fell": r["fell"],
                    "survived_s": r["survived_sec"],
                    "target_s": r["target_sec"],
                    "max_tilt_deg": r["max_tilt_deg"],
                    "torque_rms_nm": r["torque_rms_nm"],
                    "peak_torque_nm": r["peak_torque_nm"],
                    "torque_sat_pct": r["torque_sat_pct"],
                    "mean_slip_mm_s": r["mean_slip_mm_s"],
                    "v_fwd_mean": r["mean_v_fwd"],
                    "note": note,
                }
            )

        passed_n = sum(1 for s in scenarios if s["passed"])
        sim2sim = {
            "policy_id": policy_id,
            "model_id": model_id,
            "robot_mass_kg": round(robot_mass_kg, 3),
            "cmd_vel": {"vx": vx, "vy": 0.0, "yaw_rate": 0.0},
            "unperturbed": unperturbed,
            "max_lateral_push_n": max_lat_push,
            "push_sweep": push_sweep,
        }
        stress = {
            "ok": True,
            "policy_id": policy_id,
            "model_id": model_id,
            "tested_at": time.time(),
            "passed_count": passed_n,
            "total_count": len(scenarios),
            "verdict": "READY" if passed_n == len(scenarios) else "NEEDS_TUNING",
            "scenarios": scenarios,
            "bottlenecks": bottlenecks,
        }
        return sim2sim, stress
    finally:
        runner.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate cross-embodiment ONNX policy via PolicyRunner")
    p.add_argument("--policy-dir", type=str, required=True)
    p.add_argument("--duration", type=float, default=10.0)
    args = p.parse_args()

    pdir = Path(args.policy_dir).resolve()
    sim2sim, stress = evaluate_policy_dir(pdir, duration_sec=float(args.duration))
    (pdir / "sim2sim_eval.json").write_text(json.dumps(sim2sim, ensure_ascii=False, indent=2), encoding="utf-8")
    (pdir / "stress_test.json").write_text(json.dumps(stress, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"sim2sim": sim2sim, "stress_verdict": stress["verdict"], "passed": f"{stress['passed_count']}/{stress['total_count']}"}, indent=2))


if __name__ == "__main__":
    main()
