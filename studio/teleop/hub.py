"""Multi-modal browser & XR teleoperation router (Gamepad / WebXR / VisionPro / Keyboard)."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np


class TeleopHub:
    """Routes Gamepad, Phone WebXR, VisionPro/AVP, or Keyboard inputs into SimStudio or PolicyRunner."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.source: str = "idle"
        self.mode: str = "ee_ik"  # ee_ik | policy_vel | joint_delta
        self.target_body: str = ""
        self.gripper_value: float = 0.0
        self.last_cmd_ts: float = 0.0
        self.cmd_count: int = 0
        self.last_cmd: dict[str, Any] = {}

    def status(self) -> dict[str, Any]:
        with self.lock:
            age_s = round(time.time() - self.last_cmd_ts, 2) if self.last_cmd_ts > 0 else None
            return {
                "ok": True,
                "active": bool(age_s is not None and age_s < 3.0),
                "source": self.source,
                "mode": self.mode,
                "target_body": self.target_body,
                "gripper_value": round(self.gripper_value, 3),
                "cmd_count": self.cmd_count,
                "last_age_s": age_s,
                "last_cmd": dict(self.last_cmd),
            }

    def apply_command(
        self,
        *,
        studio: Any,
        policy_runner: Any | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        source = str(payload.get("source") or "gamepad").strip().lower()
        mode = str(payload.get("mode") or "ee_ik").strip().lower()

        with self.lock:
            self.source = source
            self.mode = mode
            self.last_cmd_ts = time.time()
            self.cmd_count += 1
            self.last_cmd = dict(payload)

        if mode == "policy_vel" and policy_runner is not None:
            vx = float(np.clip(float(payload.get("vx", 0.0)), -1.5, 1.5))
            vy = float(np.clip(float(payload.get("vy", 0.0)), -1.0, 1.0))
            yaw = float(np.clip(float(payload.get("yaw_rate", 0.0)), -1.5, 1.5))
            st = policy_runner.set_command(vx=vx, vy=vy, yaw_rate=yaw)
            return {"ok": True, "mode": mode, "applied": {"vx": vx, "vy": vy, "yaw_rate": yaw}, "policy_state": st}

        # End-effector 6-DoF IK + gripper actuation inside SimStudio
        dx = float(np.clip(float(payload.get("dx", 0.0)), -0.15, 0.15))
        dy = float(np.clip(float(payload.get("dy", 0.0)), -0.15, 0.15))
        dz = float(np.clip(float(payload.get("dz", 0.0)), -0.15, 0.15))
        gripper = payload.get("gripper")
        body_name = str(payload.get("body_name") or "").strip()

        res_ik: dict[str, Any] = {}
        with studio.lock:
            m, d = studio.model, studio.data
            import mujoco

            if not body_name:
                # Auto-pick end-effector body (gripper / wrist / hand)
                for cand in ("gripper_base", "right_wrist_yaw_link", "right_hand", "hand", "ee_link", "wrist_pitch_link"):
                    bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand))
                    if bid > 0:
                        body_name = cand
                        break
                if not body_name and int(m.nbody) > 1:
                    body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.nbody) - 1) or ""
            self.target_body = body_name

            if body_name and (abs(dx) > 1e-5 or abs(dy) > 1e-5 or abs(dz) > 1e-5):
                bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name))
                if bid > 0:
                    cur_pos = np.asarray(d.xpos[bid], dtype=np.float64)
                    tgt = [float(cur_pos[0] + dx), float(cur_pos[1] + dy), float(cur_pos[2] + dz)]
                    try:
                        res_ik = studio.drag_ik_target(body_name=body_name, target_pos=tgt)
                    except Exception as exc:
                        res_ik = {"ok": False, "error": str(exc)}

            if gripper is not None:
                g_val = float(np.clip(float(gripper), 0.0, 1.0))
                self.gripper_value = g_val
                j_patch: dict[str, float] = {}
                for j in range(int(m.njnt)):
                    jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                    if any(tok in jn.lower() for tok in ("gripper", "finger", "jaw")):
                        lo = float(m.jnt_range[j, 0]) if bool(m.jnt_limited[j]) else 0.0
                        hi = float(m.jnt_range[j, 1]) if bool(m.jnt_limited[j]) else 0.04
                        j_patch[jn] = lo + (hi - lo) * g_val
                if j_patch:
                    studio.set_joints(j_patch)

        return {"ok": True, "mode": mode, "body_name": body_name, "ik": res_ik, "teleop": self.status()}
