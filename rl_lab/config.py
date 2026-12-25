"""Shared Robotera L7 System-0 RL contract, default PD gains, and reward configs.

Every parameter here matches ``studio/policy/runner.py`` (``obs_adapter="unitree_rl_gym"``)
so that ONNX policies trained in MJX transfer directly to the local MujoLab studio
with zero observation or actuator mismatch.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Lower-body 12-DoF System-0 controlled joints (exact order in l7_29dof_neck_fixed.xml)
L7_LOWER_JOINTS: tuple[str, ...] = (
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

# Default standing joint angles (L7 XML already encodes athletic bent-knee stance at q=0)
L7_DEFAULT_DOF_POS: tuple[float, ...] = (0.0,) * 12

# Lower-body PD gains (matched to L7 motor torque limits: hip/knee ±255..350 Nm, ankle ±50 Nm)
L7_KPS: tuple[float, ...] = (
    200.0, 150.0, 250.0, 250.0, 40.0, 40.0,
    200.0, 150.0, 250.0, 250.0, 40.0, 40.0,
)
L7_KDS: tuple[float, ...] = (
    10.0, 8.0, 12.0, 12.0, 4.0, 4.0,
    10.0, 8.0, 12.0, 12.0, 4.0, 4.0,
)

# Upper-body 17-DoF passive hold gains (aligned with studio/policy/runner.py)
L7_UPPER_KP: float = 80.0
L7_UPPER_KD: float = 4.0

# Control loop contract (500 Hz physics, 50 Hz RL policy)
SIM_DT: float = 0.002
DECIMATION: int = 10
CONTROL_HZ: float = 1.0 / (SIM_DT * DECIMATION)  # 50.0 Hz
FRAME_STACK: int = 3
SINGLE_OBS_DIM: int = 47  # 3(gyro) + 3(proj_g) + 3(cmd) + 12(q) + 12(dq) + 12(act) + 2(phase)
OBS_DIM: int = SINGLE_OBS_DIM * FRAME_STACK  # 141
ACTION_DIM: int = 12

ACTION_SCALE: float = 0.25
ANG_VEL_SCALE: float = 0.25
DOF_POS_SCALE: float = 1.0
DOF_VEL_SCALE: float = 0.05
CMD_SCALE: tuple[float, float, float] = (2.0, 2.0, 1.0)
CYCLE_TIME: float = 0.70
CLIP_OBS: float = 18.0
CLIP_ACTIONS: float = 10.0
TAU_LIMIT: float = 350.0

# Foot sole point in ankle_roll_link body frame (measured directly from STL vertices)
FOOT_SOLE_LOCAL: tuple[float, float, float] = (0.0394, 0.0, -0.0680)


@dataclass
class RewardConfig:
    """Editable reward & domain randomization parameters (supports LLM-Eureka iteration)."""

    # Task & tracking rewards (anti-standstill calibrated for real bipedal walking)
    w_alive: float = 0.25
    w_lin_vel: float = 6.5
    lin_vel_sigma: float = 0.15
    w_vel_progress: float = 3.0
    w_standstill: float = 0.0
    w_ang_vel: float = 1.5
    ang_vel_sigma: float = 0.15
    w_upright: float = 1.0
    w_base_height: float = 0.8
    target_height: float = 0.87

    # Gait & contact shaping (zero free standing points during walk commands)
    w_gait_phase: float = 2.4
    w_foot_clearance: float = 2.0
    target_foot_height: float = 0.09
    w_foot_slip: float = -0.35
    w_foot_slip_l1: float = 0.0
    w_foot_twist: float = 0.0
    w_yaw_straight: float = 0.0
    w_feet_distance: float = 0.25
    min_feet_dist: float = 0.16
    max_feet_dist: float = 0.50

    # Smoothness, posture & energy regularization (prevents reward hacking without blocking steps)
    w_default_pos: float = -0.05
    w_hip_roll_yaw: float = -0.18
    w_ang_vel_xy: float = -0.08
    w_lin_vel_z: float = -0.35
    w_action_rate: float = -0.015
    w_torque: float = -0.025
    w_dof_vel: float = -0.001
    w_termination: float = -10.0

    # Velocity command ranges (m/s and rad/s)
    cmd_vx_min: float = -0.25
    cmd_vx_max: float = 0.85
    cmd_vy_max: float = 0.30
    cmd_yaw_max: float = 0.65
    stand_prob: float = 0.08

    # Domain randomization & external push disturbances
    init_z_min: float = 0.916
    init_z_max: float = 0.980
    init_q_noise: float = 0.05
    obs_noise_scale: float = 1.0
    push_interval_steps: int = 140  # every 2.8s at 50 Hz
    push_duration_steps: int = 8    # 0.16s impulse
    push_force_max_n: float = 95.0
    action_delay_prob: float = 0.0
    kp_rand_range: float = 0.0
    ext_down_force_max_n: float = 0.0
    friction_min: float = 0.0
    friction_max: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def for_task(cls, task: str) -> "RewardConfig":
        if task == "stand":
            return cls(
                w_alive=1.5,
                w_lin_vel=2.0,
                lin_vel_sigma=0.12,
                w_vel_progress=0.0,
                w_standstill=0.0,
                w_ang_vel=1.0,
                w_upright=3.0,
                w_base_height=2.0,
                target_height=0.87,
                w_gait_phase=0.0,
                w_foot_clearance=0.0,
                w_foot_slip=-0.8,
                w_feet_distance=0.4,
                max_feet_dist=0.36,
                w_default_pos=-0.60,
                w_hip_roll_yaw=-0.50,
                w_ang_vel_xy=-0.15,
                w_lin_vel_z=-0.60,
                w_action_rate=-0.04,
                w_torque=-0.05,
                w_dof_vel=-0.003,
                w_termination=-8.0,
                cmd_vx_min=0.0,
                cmd_vx_max=0.0,
                cmd_vy_max=0.0,
                cmd_yaw_max=0.0,
                stand_prob=1.0,
                push_interval_steps=100,
                push_duration_steps=8,
                push_force_max_n=110.0,
                action_delay_prob=0.0,
                kp_rand_range=0.0,
                ext_down_force_max_n=0.0,
                friction_min=0.0,
                friction_max=0.0,
            )
        return cls(
            w_alive=0.25,
            w_lin_vel=6.5,
            lin_vel_sigma=0.15,
            w_vel_progress=3.0,
            w_standstill=-1.5,
            w_ang_vel=2.0,
            ang_vel_sigma=0.10,
            w_yaw_straight=-0.50,
            w_upright=1.0,
            w_base_height=0.8,
            w_gait_phase=2.4,
            w_foot_clearance=2.0,
            w_foot_slip=-0.85,
            w_foot_slip_l1=-0.35,
            w_foot_twist=-0.10,
            w_hip_roll_yaw=-0.20,
            w_feet_distance=0.25,
            max_feet_dist=0.50,
            stand_prob=0.08,
            push_force_max_n=110.0,
            action_delay_prob=0.35,
            kp_rand_range=0.12,
            ext_down_force_max_n=98.0,
            friction_min=0.22,
            friction_max=1.20,
        )

    @classmethod
    def from_json(cls, path: Path, base_task: str = "walk") -> "RewardConfig":
        base = cls.for_task(base_task).to_dict()
        overrides = json.loads(path.read_text(encoding="utf-8"))
        for k, v in overrides.items():
            if k in base:
                base[k] = v
        return cls(**base)


def get_walk_reward_config() -> RewardConfig:
    """Return the calibrated Walk v2 anti-standstill & Sim2Real DR reward config."""
    return RewardConfig.for_task("walk")


def build_policy_meta(
    policy_id: str,
    name: str,
    task: str = "walk",
    cmd_default: tuple[float, float, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a ``policy_meta.json`` compatible with ``studio/policy/runner.py``."""
    if cmd_default is None:
        cmd_default = (0.0, 0.0, 0.0) if task == "stand" else (0.5, 0.0, 0.0)
    meta: dict[str, Any] = {
        "policy_id": policy_id,
        "name": name,
        "model_id": "robotera_l7",
        "source_repo": "local/rl_lab (MuJoCo MJX PPO)",
        "license": "MIT",
        "obs_adapter": "unitree_rl_gym",
        "obs_dim": OBS_DIM,
        "single_obs_dim": SINGLE_OBS_DIM,
        "frame_stack": FRAME_STACK,
        "action_dim": ACTION_DIM,
        "control_hz": CONTROL_HZ,
        "sim_dt": SIM_DT,
        "decimation": DECIMATION,
        "cycle_time": CYCLE_TIME,
        "action_scale": ACTION_SCALE,
        "ang_vel_scale": ANG_VEL_SCALE,
        "lin_vel_scale": 2.0,
        "dof_pos_scale": DOF_POS_SCALE,
        "dof_vel_scale": DOF_VEL_SCALE,
        "cmd_scale": list(CMD_SCALE),
        "clip_obs": CLIP_OBS,
        "clip_actions": CLIP_ACTIONS,
        "tau_limit": TAU_LIMIT,
        "joint_names": list(L7_LOWER_JOINTS),
        "default_dof_pos": list(L7_DEFAULT_DOF_POS),
        "kps": list(L7_KPS),
        "kds": list(L7_KDS),
        "cmd_default": list(cmd_default),
        "left_foot_body": "left_ankle_roll_link",
        "right_foot_body": "right_ankle_roll_link",
        "base_body": "pelvis",
    }
    if extra:
        meta.update(extra)
    return meta
