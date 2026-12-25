#!/usr/bin/env python3
"""Local CPU Sim2Sim evaluator for Robotera L7 ONNX policies on the full STL XML.

Evaluates Sim2Sim transfer (primitive-collision MJX training -> full STL MuJoCo model)
via ``studio.policy.runner.PolicyRunner``:
  1. Unperturbed standing / velocity tracking metrics (survival, tilt, height, vel error, torque RMS)
  2. Progressive external push-recovery benchmark (40N -> 180N)
  3. Optional HD MP4 export + ``sim2sim_eval.json`` report for ablation tables and Eureka diagnosis.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rl_lab.config import FOOT_SOLE_LOCAL
from studio.policy.runner import PolicyRunner

_FOOT_SOLE_LOCAL = np.asarray(FOOT_SOLE_LOCAL, dtype=np.float64)


def eval_episode(
    runner: PolicyRunner,
    *,
    vx: float,
    vy: float,
    yaw_rate: float,
    duration_sec: float = 5.0,
    push_force_n: float = 0.0,
    push_time_sec: float = 1.8,
    push_dir_deg: float = 0.0,
    push_dur_sec: float = 0.16,
) -> dict[str, Any]:
    runner.reset()
    runner.set_command(vx=vx, vy=vy, yaw_rate=yaw_rate)
    hz = float(runner._meta.get("control_hz") or 50.0)
    total_steps = max(1, int(round(duration_sec * hz)))
    push_step = int(round(push_time_sec * hz))

    tilts: list[float] = []
    zs: list[float] = []
    v_fwds: list[float] = []
    foot_hs: list[float] = []
    v_errs: list[float] = []
    torques: list[float] = []
    survived_steps = 0
    fell = False

    for step_idx in range(total_steps):
        if push_force_n > 0.0 and step_idx == push_step:
            runner.apply_push(force_n=push_force_n, direction_deg=push_dir_deg, duration_s=push_dur_sec)
        st = runner.step(1)
        d = runner._data
        roll, pitch = float(st["base_rpy"][0]), float(st["base_rpy"][1])
        tilt_deg = math.degrees(math.hypot(roll, pitch))
        tilts.append(tilt_deg)
        zs.append(float(st["base_z"]))

        # Heading-frame forward/lateral velocity error
        R = d.xmat[runner._base_body_id].reshape(3, 3)
        fwd_xy = R[:2, 0]
        fn = float(np.linalg.norm(fwd_xy))
        fwd_xy = fwd_xy / fn if fn > 1e-6 else np.array([1.0, 0.0])
        left_xy = np.array([-fwd_xy[1], fwd_xy[0]])
        v_fwd = float(np.dot(d.qvel[:2], fwd_xy))
        v_lat = float(np.dot(d.qvel[:2], left_xy))
        v_fwds.append(v_fwd)
        v_errs.append(math.hypot(v_fwd - vx, v_lat - vy))
        torques.append(float(np.sqrt(np.mean(np.square(d.ctrl[:12])))))

        lf_z = 0.0
        rf_z = 0.0
        if runner._left_foot_bid >= 0:
            lp = d.xpos[runner._left_foot_bid] + d.xmat[runner._left_foot_bid].reshape(3, 3) @ _FOOT_SOLE_LOCAL
            lf_z = float(lp[2])
        if runner._right_foot_bid >= 0:
            rp = d.xpos[runner._right_foot_bid] + d.xmat[runner._right_foot_bid].reshape(3, 3) @ _FOOT_SOLE_LOCAL
            rf_z = float(rp[2])
        foot_hs.append(max(lf_z, rf_z))

        if st["fell"] or not st["finite"]:
            fell = True
            break
        survived_steps += 1

    return {
        "survived_sec": round(survived_steps / hz, 2),
        "target_sec": round(duration_sec, 2),
        "survived_full": (not fell) and (survived_steps == total_steps),
        "fell": fell,
        "mean_tilt_deg": round(float(np.mean(tilts)) if tilts else 90.0, 2),
        "max_tilt_deg": round(float(np.max(tilts)) if tilts else 90.0, 2),
        "mean_base_z": round(float(np.mean(zs)) if zs else 0.0, 4),
        "mean_v_fwd": round(float(np.mean(v_fwds)) if v_fwds else 0.0, 4),
        "max_foot_h_m": round(float(np.max(foot_hs)) if foot_hs else 0.0, 4),
        "mean_vel_err_mps": round(float(np.mean(v_errs)) if v_errs else 9.9, 4),
        "mean_torque_rms_nm": round(float(np.mean(torques)) if torques else 0.0, 2),
    }


def run_benchmark(
    policy_dir: Path,
    *,
    vx: float | None = None,
    vy: float = 0.0,
    yaw_rate: float = 0.0,
    duration_sec: float = 5.0,
    push_sweep: list[float] | None = None,
    export_mp4: bool = False,
) -> dict[str, Any]:
    onnx_files = sorted(policy_dir.glob("*.onnx"))
    meta_file = policy_dir / "policy_meta.json"
    if not onnx_files or not meta_file.is_file():
        raise FileNotFoundError(f"Missing policy.onnx or policy_meta.json in {policy_dir}")

    policy_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if vx is None:
        cmd_def = policy_meta.get("cmd_default") or [0.0]
        vx = float(cmd_def[0]) if len(cmd_def) > 0 else 0.0

    runner = PolicyRunner()
    try:
        init_state = runner.load_uploaded(onnx_files[0], meta_file)
        base_res = eval_episode(runner, vx=vx, vy=vy, yaw_rate=yaw_rate, duration_sec=duration_sec)

        sweep_forces = push_sweep if push_sweep is not None else [40.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0]
        push_results: list[dict[str, Any]] = []
        max_survived_push_n = 0.0
        for f_n in sweep_forces:
            r_fwd = eval_episode(runner, vx=vx, vy=vy, yaw_rate=yaw_rate, duration_sec=4.0, push_force_n=f_n, push_dir_deg=0.0)
            r_lat = eval_episode(runner, vx=vx, vy=vy, yaw_rate=yaw_rate, duration_sec=4.0, push_force_n=f_n, push_dir_deg=90.0)
            both_ok = r_fwd["survived_full"] and r_lat["survived_full"]
            push_results.append({"force_n": f_n, "forward_ok": r_fwd["survived_full"], "lateral_ok": r_lat["survived_full"], "both_ok": both_ok})
            if both_ok:
                max_survived_push_n = f_n

        mp4_info: dict[str, Any] | None = None
        if export_mp4:
            runner.reset()
            runner.set_command(vx=vx, vy=vy, yaw_rate=yaw_rate)
            mp4_info = runner.export_mp4(duration_sec=duration_sec, fps=24.0, aspect_ratio="16:9", camera_mode="tracking")
    finally:
        runner.close()

    report = {
        "policy_id": init_state.get("policy_id"),
        "model_id": init_state.get("model_id"),
        "cmd_vel": {"vx": vx, "vy": vy, "yaw_rate": yaw_rate},
        "unperturbed": base_res,
        "max_survived_push_n": max_survived_push_n,
        "push_sweep": push_results,
        "mp4": mp4_info,
    }
    report_path = policy_dir / "sim2sim_eval.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate L7 ONNX policy on original MuJoCo STL XML")
    p.add_argument("policy_dir", type=str, help="Directory containing policy.onnx and policy_meta.json")
    p.add_argument("--vx", type=float, default=None, help="Forward velocity command (defaults to policy_meta.cmd_default[0])")
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--yaw-rate", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--export-mp4", action="store_true")
    args = p.parse_args()

    rep = run_benchmark(
        Path(args.policy_dir),
        vx=args.vx,
        vy=args.vy,
        yaw_rate=args.yaw_rate,
        duration_sec=args.duration,
        export_mp4=args.export_mp4,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
