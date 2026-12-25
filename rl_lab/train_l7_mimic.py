#!/usr/bin/env python3
"""Robotera L7 (29-DoF) Whole-Body BeyondMimic Motion-Tracking RL Trainer (Pure-JAX MJX + PPO).

Trains a 29-DoF whole-body motion-tracking policy (e.g., ``shanshenbu``) using MuJoCo MJX
in pure JAX + Optax and exports an ONNX bundle compatible with ``studio/policy/runner.py``
(``obs_adapter="mimic_tracking"``).

Key features:
  - Full 29-DoF actuation (12 legs + 3 waist + 14 arms) in L7 XML joint order
  - BeyondMimic goal-conditioned obs: ``single_obs_dim = 163``, ``frame_stack = 1`` -> ``obs_dim = 163``
    (includes explicit current & 5-step lookahead joint tracking errors, reference heading velocity,
    pelvis height delta, and target foot positions)
  - Reference State Initialization (RSI): 85% random reference frames + 15% frame-0
    zero-velocity spawns with ``init_z in [0.975, 1.005]`` aligned with PolicyRunner spawn
  - Phase clock synced to ``k = (k_0 + step_count) % (T - 1)``
  - Tight-sigma multi-term DeepMimic/BeyondMimic reward (configurable via ``--reward-config`` JSON)
  - Live structured ``[RL_TELEMETRY] <json>`` streaming with GPU stats via ``nvidia-smi``
  - Baked RunningMeanStd ONNX export verified against JAX via ``onnxruntime``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, fields as dataclass_fields, is_dataclass
from pathlib import Path
from typing import Any, NamedTuple

# Ensure repo root and rl_lab dir are importable locally and on Colab
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np

# ==============================================================================
# 29-DoF Whole-Body L7 Control Contract (aligned with studio/policy/runner.py)
# ==============================================================================
L7_ALL_JOINTS: tuple[str, ...] = (
    # Left leg (6)
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right leg (6)
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist (3)
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # Left arm (7)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_arm_yaw_joint",
    "left_elbow_pitch_joint",
    "left_elbow_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    # Right arm (7)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_arm_yaw_joint",
    "right_elbow_pitch_joint",
    "right_elbow_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
)

MIMIC_KPS: tuple[float, ...] = (
    # Legs (12)
    200.0, 150.0, 250.0, 250.0, 40.0, 40.0,
    200.0, 150.0, 250.0, 250.0, 40.0, 40.0,
    # Waist (3)
    120.0, 120.0, 120.0,
    # Arms (14)
    80.0, 80.0, 60.0, 60.0, 30.0, 25.0, 25.0,
    80.0, 80.0, 60.0, 60.0, 30.0, 25.0, 25.0,
)

MIMIC_KDS: tuple[float, ...] = (
    # Legs (12)
    10.0, 8.0, 12.0, 12.0, 4.0, 4.0,
    10.0, 8.0, 12.0, 12.0, 4.0, 4.0,
    # Waist (3)
    6.0, 6.0, 6.0,
    # Arms (14)
    4.0, 4.0, 3.0, 3.0, 2.0, 1.5, 1.5,
    4.0, 4.0, 3.0, 3.0, 2.0, 1.5, 1.5,
)

SIM_DT: float = 0.002
DECIMATION: int = 10
CONTROL_HZ: float = 1.0 / (SIM_DT * DECIMATION)  # 50.0 Hz
OBS_ADAPTER: str = "mimic_tracking"
ACTION_MODE: str = "residual_ref"
FRAME_STACK: int = 1
LOOKAHEAD_STEPS: int = 5
ACTION_DIM: int = 29
# 3(omega) + 3(proj_g) + 29(q_rel) + 29(dq_scaled) + 29(last_act)
# + 29(err_now) + 29(err_fut) + 3(ref_v_heading) + 1(ref_pelvis_z - pelvis_z)
# + 3(ref_lfoot_rel) + 3(ref_rfoot_rel) + 2(sin/cos) = 163
SINGLE_OBS_DIM: int = 163
OBS_DIM: int = SINGLE_OBS_DIM * FRAME_STACK  # 163

ACTION_SCALE: float = 0.35
ANG_VEL_SCALE: float = 0.25
DOF_POS_SCALE: float = 1.0
DOF_VEL_SCALE: float = 0.05
CMD_SCALE: tuple[float, float, float] = (2.0, 2.0, 1.0)
CMD_DEFAULT: tuple[float, float, float] = (0.0, 0.0, 0.0)
CLIP_OBS: float = 18.0
CLIP_ACTIONS: float = 10.0
TAU_LIMIT: float = 350.0

FOOT_SOLE_LOCAL: tuple[float, float, float] = (0.0394, 0.0, -0.0680)
# 4 corners of the L7 foot box sole in ankle_roll_link frame (catches tiptoe / heel / rolled-ankle scuffing)
FOOT_CORNERS_LOCAL: tuple[tuple[float, float, float], ...] = (
    (0.0394 + 0.1250,  0.0505, -0.0680),
    (0.0394 + 0.1250, -0.0505, -0.0680),
    (0.0394 - 0.1250,  0.0505, -0.0680),
    (0.0394 - 0.1250, -0.0505, -0.0680),
)


@dataclass
class MimicRewardConfig:
    """Configurable BeyondMimic reward & RSI parameters (supports --reward-config JSON)."""

    # Survival & tight tracking weights (mean-MSE calibrated against shanshenbu_ref.npz)
    w_alive: float = 0.4
    w_q_lower: float = 5.0
    sigma_q_lower: float = 0.018
    w_q_upper: float = 3.0
    sigma_q_upper: float = 0.035
    w_dq: float = 1.2
    sigma_dq: float = 2.5
    w_root_vel: float = 3.8
    sigma_root_vel: float = 0.18
    w_omega_z: float = 0.8
    sigma_omega_z: float = 0.30
    w_root_z: float = 2.2
    sigma_root_z: float = 0.004
    w_root_ori: float = 2.0
    sigma_root_ori: float = 0.05
    w_feet_pos: float = 4.0
    sigma_feet_pos: float = 0.012

    # Regularization & penalties (negative weights)
    w_foot_slip: float = -0.06
    w_foot_slip_l1: float = 0.0
    w_foot_twist: float = 0.0
    w_contact_match: float = 0.0
    w_action_rate: float = -0.01
    w_torque: float = -0.012
    w_termination: float = -8.0

    # Early termination thresholds (frozen statue peaks at low_mse=0.106, feet_err2=0.323)
    min_pelvis_z: float = 0.52
    max_proj_g_z: float = -0.55
    max_lower_mse: float = 0.08
    max_feet_err2: float = 0.16

    # Dynamic-weighted RSI & domain randomization
    rsi_prob: float = 0.85
    dynamic_rsi_boost: float = 3.0
    init_z_min: float = 0.975
    init_z_max: float = 1.005
    init_q_noise: float = 0.03
    init_dq_noise: float = 0.05
    obs_noise_scale: float = 0.4

    # Optional external pushes (0.0 by default for clean motion tracking)
    push_interval_steps: int = 150
    push_duration_steps: int = 8
    push_force_max_n: float = 0.0

    # Optional Sim2Real domain randomization (all 0.0 by default for backward compatibility)
    action_delay_prob: float = 0.0
    kp_rand_range: float = 0.0
    kd_rand_range: float = 0.0
    ext_down_force_max_n: float = 0.0
    friction_min: float = 0.0
    friction_max: float = 0.0
    slip_contact_z: float = 0.012

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: Path) -> "MimicRewardConfig":
        base = cls().to_dict()
        overrides = json.loads(path.read_text(encoding="utf-8"))
        for k, v in overrides.items():
            if k in base:
                base[k] = v
        return cls(**base)


def build_mimic_tracking_obs_np(
    *,
    q_joints: np.ndarray,
    dq_joints: np.ndarray,
    quat_wxyz: np.ndarray,
    ang_vel_body: np.ndarray,
    pelvis_z: float,
    last_action: np.ndarray,
    default_dof: np.ndarray,
    ref_q_joints: np.ndarray,
    ref_v_heading: np.ndarray,
    ref_pelvis_z: np.ndarray,
    ref_lfoot_rel: np.ndarray,
    ref_rfoot_rel: np.ndarray,
    frame_idx: int,
    cycle_time: float,
    control_dt: float = SIM_DT * DECIMATION,
    lookahead_steps: int = LOOKAHEAD_STEPS,
) -> np.ndarray:
    """Reference NumPy implementation of the exact 163-dim BeyondMimic observation vector.

    Matches ``build_single_obs`` in ``run_training`` and ``studio/policy/runner.py``
    (``obs_adapter="mimic_tracking"``) bit-for-bit (zero noise).
    """
    qw, qx, qy, qz = (float(v) for v in quat_wxyz)
    proj_g = np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )
    omega = np.asarray(ang_vel_body, dtype=np.float32) * ANG_VEL_SCALE
    q_arr = np.asarray(q_joints, dtype=np.float32)
    dq_arr = np.asarray(dq_joints, dtype=np.float32)
    def_arr = np.asarray(default_dof, dtype=np.float32)
    q_rel = (q_arr - def_arr) * DOF_POS_SCALE
    dq_scaled = dq_arr * DOF_VEL_SCALE
    act_arr = np.asarray(last_action, dtype=np.float32)

    cycle_len = max(1, len(ref_q_joints) - 1)
    k_now = int(frame_idx) % cycle_len
    k_fut = (int(frame_idx) + int(lookahead_steps)) % cycle_len
    err_now = np.asarray(ref_q_joints[k_now], dtype=np.float32) - q_arr
    err_fut = np.asarray(ref_q_joints[k_fut], dtype=np.float32) - q_arr
    dz_ref = np.array([float(ref_pelvis_z[k_now]) - float(pelvis_z)], dtype=np.float32)

    phase = (float(frame_idx) * float(control_dt)) / max(float(cycle_time), 1e-4)
    sin_p = math.sin(2.0 * math.pi * phase)
    cos_p = math.cos(2.0 * math.pi * phase)

    obs = np.concatenate(
        [
            omega,
            proj_g,
            q_rel,
            dq_scaled,
            act_arr,
            err_now,
            err_fut,
            np.asarray(ref_v_heading[k_now], dtype=np.float32),
            dz_ref,
            np.asarray(ref_lfoot_rel[k_now], dtype=np.float32),
            np.asarray(ref_rfoot_rel[k_now], dtype=np.float32),
            np.array([sin_p, cos_p], dtype=np.float32),
        ]
    ).astype(np.float32, copy=False)
    obs = np.where(np.isfinite(obs), obs, 0.0).astype(np.float32)
    return np.clip(obs, -CLIP_OBS, CLIP_OBS)


MIMIC_TASK_NAMES: dict[str, str] = {
    "shanshenbu": "RobotEra L7 全身 BeyondMimic (闪身步 29-DoF)",
    "athletic_jump": "RobotEra L7 全身 BeyondMimic (蓄力深蹲纵跳 29-DoF)",
    "kungfu_kick": "RobotEra L7 全身 BeyondMimic (单腿高鞭腿连击 29-DoF)",
}


def build_mimic_policy_meta(
    policy_id: str,
    name: str,
    default_dof_pos: list[float],
    cycle_time: float,
    ref_motion_file: str = "ref_motion.npz",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a 29-DoF ``policy_meta.json`` compatible with ``studio/policy/runner.py``."""
    meta: dict[str, Any] = {
        "policy_id": policy_id,
        "name": name,
        "model_id": "robotera_l7",
        "source_repo": "local/rl_lab (MuJoCo MJX BeyondMimic PPO)",
        "license": "MIT",
        "obs_adapter": OBS_ADAPTER,
        "action_mode": ACTION_MODE,
        "ref_motion_file": ref_motion_file,
        "lookahead_steps": LOOKAHEAD_STEPS,
        "obs_dim": OBS_DIM,
        "single_obs_dim": SINGLE_OBS_DIM,
        "frame_stack": FRAME_STACK,
        "action_dim": ACTION_DIM,
        "control_hz": CONTROL_HZ,
        "sim_dt": SIM_DT,
        "decimation": DECIMATION,
        "cycle_time": round(float(cycle_time), 4),
        "action_scale": ACTION_SCALE,
        "ang_vel_scale": ANG_VEL_SCALE,
        "lin_vel_scale": 2.0,
        "dof_pos_scale": DOF_POS_SCALE,
        "dof_vel_scale": DOF_VEL_SCALE,
        "cmd_scale": list(CMD_SCALE),
        "clip_obs": CLIP_OBS,
        "clip_actions": CLIP_ACTIONS,
        "tau_limit": TAU_LIMIT,
        "joint_names": list(L7_ALL_JOINTS),
        "default_dof_pos": [float(x) for x in default_dof_pos],
        "kps": list(MIMIC_KPS),
        "kds": list(MIMIC_KDS),
        "cmd_default": list(CMD_DEFAULT),
        "left_foot_body": "left_ankle_roll_link",
        "right_foot_body": "right_ankle_roll_link",
        "base_body": "pelvis",
    }
    if extra:
        meta.update(extra)
    return meta


# ==============================================================================
# Live GPU Telemetry Helper (safe fallback on CPU / macOS)
# ==============================================================================
def query_gpu_telemetry() -> dict[str, Any]:
    """Query live NVIDIA GPU telemetry safely via nvidia-smi."""
    fallback: dict[str, Any] = {
        "name": "unknown",
        "util_pct": 0.0,
        "mem_used_mb": 0.0,
        "mem_total_mb": 0.0,
        "temp_c": 0.0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return fallback
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 5:
            return fallback
        return {
            "name": parts[0],
            "util_pct": float(parts[1]),
            "mem_used_mb": float(parts[2]),
            "mem_total_mb": float(parts[3]),
            "temp_c": float(parts[4]),
        }
    except Exception:
        return fallback


# ==============================================================================
# Self-Contained ONNX Exporter (bakes RunningMeanStd into opset-14 ONNX graph)
# ==============================================================================
def export_actor_to_onnx(
    weights: list[tuple[np.ndarray, np.ndarray]],
    obs_mean: np.ndarray,
    obs_var: np.ndarray,
    out_path: Path,
    verify_inputs: np.ndarray | None = None,
    expected_outputs: np.ndarray | None = None,
) -> float:
    """Export Actor MLP + baked observation normalization to opset-14 ONNX."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    obs_dim = int(obs_mean.shape[0])
    act_dim = int(weights[-1][1].shape[0])
    inv_std = (1.0 / np.sqrt(np.maximum(obs_var, 0.0) + 1e-6)).astype(np.float32)

    initializers = [
        numpy_helper.from_array(obs_mean.astype(np.float32), name="obs_mean"),
        numpy_helper.from_array(inv_std, name="obs_inv_std"),
        numpy_helper.from_array(np.array(-10.0, dtype=np.float32), name="clip_min"),
        numpy_helper.from_array(np.array(10.0, dtype=np.float32), name="clip_max"),
    ]
    nodes = [
        helper.make_node("Sub", ["obs", "obs_mean"], ["obs_centered"]),
        helper.make_node("Mul", ["obs_centered", "obs_inv_std"], ["obs_scaled"]),
        helper.make_node("Clip", ["obs_scaled", "clip_min", "clip_max"], ["h_0"]),
    ]

    prev = "h_0"
    for idx, (w, b) in enumerate(weights):
        w_name = f"W_{idx}"
        b_name = f"b_{idx}"
        initializers.append(numpy_helper.from_array(w.astype(np.float32), name=w_name))
        initializers.append(numpy_helper.from_array(b.astype(np.float32), name=b_name))
        mm_out = f"mm_{idx}"
        is_last = idx == len(weights) - 1
        add_out = "action" if is_last else f"z_{idx}"
        nodes.append(helper.make_node("MatMul", [prev, w_name], [mm_out]))
        nodes.append(helper.make_node("Add", [mm_out, b_name], [add_out]))
        if not is_last:
            act_out = f"h_{idx + 1}"
            nodes.append(helper.make_node("Elu", [add_out], [act_out], alpha=1.0))
            prev = act_out

    graph = helper.make_graph(
        nodes,
        "robotera_l7_deepmimic_29dof_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", obs_dim])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", act_dim])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))

    max_diff = 0.0
    if verify_inputs is not None and expected_outputs is not None:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"obs": verify_inputs.astype(np.float32)})[0]
        max_diff = float(np.max(np.abs(ort_out - expected_outputs)))
    return max_diff


# ==============================================================================
# Native MJX Per-Env Ground-Friction Domain Randomization Helpers
# ==============================================================================
def _find_floor_geom_id(mj_model: Any) -> int:
    """Locate the ground plane geom ID on a CPU MuJoCo MjModel."""
    import mujoco

    gid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    if gid >= 0:
        return gid
    for g in range(int(mj_model.ngeom)):
        if int(mj_model.geom_bodyid[g]) == 0 and int(mj_model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            return g
    for g in range(int(mj_model.ngeom)):
        if int(mj_model.geom_bodyid[g]) == 0:
            return g
    return 0


def _geom_friction_field_key(mjx_model: Any) -> str:
    """Return the dataclass field path for geom_friction (handles Model and Model._impl)."""
    if is_dataclass(mjx_model):
        top_fields = {f.name for f in dataclass_fields(mjx_model)}
        if "geom_friction" in top_fields:
            return "geom_friction"
        if "_impl" in top_fields and hasattr(mjx_model, "_impl"):
            impl = getattr(mjx_model, "_impl")
            if is_dataclass(impl) and any(f.name == "geom_friction" for f in dataclass_fields(impl)):
                return "_impl.geom_friction"
    return "geom_friction"


def _replace_model_field(model_obj: Any, field_key: str, value: Any) -> Any:
    """Functionally replace a field on an mjx.Model or its matching vmap in_axes PyTree."""
    if hasattr(model_obj, "tree_replace"):
        return model_obj.tree_replace({field_key: value})
    if "." in field_key:
        head, tail = field_key.split(".", 1)
        return model_obj.replace(**{head: _replace_model_field(getattr(model_obj, head), tail, value)})
    return model_obj.replace(**{field_key: value})


def _build_friction_randomized_model(
    mjx_model: Any,
    *,
    floor_gid: int,
    num_envs: int,
    friction_min: float,
    friction_max: float,
    seed: int,
) -> tuple[Any, Any]:
    """Build a batched mjx.Model with per-env floor sliding friction and matching vmap in_axes."""
    import jax

    r_fric = jax.random.PRNGKey(int(seed) + 10007)
    base_gf = mjx_model.geom_friction
    env_mus = jax.random.uniform(
        r_fric,
        (int(num_envs),),
        minval=float(friction_min),
        maxval=float(friction_max),
        dtype=base_gf.dtype,
    )
    batched_gf = jax.vmap(lambda mu: base_gf.at[int(floor_gid), 0].set(mu))(env_mus)
    field_key = _geom_friction_field_key(mjx_model)
    mjx_model_batch = _replace_model_field(mjx_model, field_key, batched_gf)
    model_in_axes = _replace_model_field(jax.tree.map(lambda _: None, mjx_model), field_key, 0)
    return mjx_model_batch, model_in_axes


# ==============================================================================
# Pure-JAX MJX DeepMimic PPO Training Pipeline
# ==============================================================================
def run_training(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    import optax

    print(f"[Env] JAX devices: {jax.devices()} | MuJoCo: {mujoco.__version__}", flush=True)
    xml_path = Path(args.xml).resolve()
    ref_path = Path(args.ref_npz).resolve()
    if not xml_path.is_file():
        raise FileNotFoundError(f"MJX XML not found: {xml_path}")
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference motion npz not found: {ref_path}")

    rcfg = MimicRewardConfig.from_json(Path(args.reward_config)) if args.reward_config else MimicRewardConfig()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load reference trajectory pack
    ref = np.load(ref_path)
    ref_qpos_np = np.asarray(ref["qpos"], dtype=np.float32)          # (T, 36)
    ref_qvel_np = np.asarray(ref["qvel"], dtype=np.float32)          # (T, 35)
    ref_q_joints_np = np.asarray(ref["q_joints"], dtype=np.float32)  # (T, 29)
    ref_dq_joints_np = np.asarray(ref["dq_joints"], dtype=np.float32)  # (T, 29)
    ref_pelvis_z_np = np.asarray(ref["pelvis_z"], dtype=np.float32)  # (T,)
    ref_proj_g_np = np.asarray(ref["proj_g"], dtype=np.float32)      # (T, 3)
    ref_v_heading_np = np.asarray(ref["v_heading"], dtype=np.float32)  # (T, 3)
    ref_omega_z_np = np.asarray(ref["omega_z"], dtype=np.float32)    # (T,)
    ref_lfoot_rel_np = np.asarray(ref["lfoot_rel"], dtype=np.float32)  # (T, 3)
    ref_rfoot_rel_np = np.asarray(ref["rfoot_rel"], dtype=np.float32)  # (T, 3)

    num_ref_frames = int(ref_qpos_np.shape[0])
    cycle_len = num_ref_frames - 1  # T - 1 = 358
    cycle_time = float(ref["duration"][0]) if "duration" in ref else float(cycle_len * SIM_DT * DECIMATION)
    default_dof_list = ref_q_joints_np[0].tolist()
    print(
        f"[Ref] Loaded {ref_path.name}: T={num_ref_frames} frames, cycle_time={cycle_time:.2f}s, "
        f"action_dim={ACTION_DIM}, obs_dim={OBS_DIM}",
        flush=True,
    )

    # Load MuJoCo model and transfer to MJX
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_model.opt.timestep = SIM_DT
    dr_fric_min = float(rcfg.friction_min)
    dr_fric_max = float(rcfg.friction_max)
    use_friction_dr = (dr_fric_min > 0.0) and (dr_fric_max > dr_fric_min)
    floor_gid = _find_floor_geom_id(mj_model)
    if use_friction_dr:
        # Give floor geom higher contact priority so MuJoCo/MJX uses floor's exact sliding mu
        # instead of max(floor, foot=1.0), matching PolicyRunner._apply_environment_locked().
        mj_model.geom_priority[floor_gid] = 1
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = ref_qpos_np[0]
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    mjx_model = mjx.put_model(mj_model)
    mjx_data_template = mjx.put_data(mj_model, mj_data)
    if use_friction_dr:
        mjx_model_batch, model_in_axes = _build_friction_randomized_model(
            mjx_model,
            floor_gid=floor_gid,
            num_envs=int(args.num_envs),
            friction_min=dr_fric_min,
            friction_max=dr_fric_max,
            seed=int(args.seed),
        )
    else:
        mjx_model_batch, model_in_axes = None, None

    pelvis_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    # Constants on device
    kps_j = jnp.asarray(MIMIC_KPS, dtype=jnp.float32)
    kds_j = jnp.asarray(MIMIC_KDS, dtype=jnp.float32)
    default_dof_j = jnp.asarray(default_dof_list, dtype=jnp.float32)
    ctrl_lo = jnp.asarray(mj_model.actuator_ctrlrange[:, 0], dtype=jnp.float32)
    ctrl_hi = jnp.asarray(mj_model.actuator_ctrlrange[:, 1], dtype=jnp.float32)
    tau_scale_norm = jnp.maximum(jnp.abs(ctrl_hi), 1.0)
    # Joint angle limits for 29 hinge joints (skipping index 0 freejoint)
    jnt_lo = jnp.asarray(mj_model.jnt_range[1:, 0], dtype=jnp.float32)
    jnt_hi = jnp.asarray(mj_model.jnt_range[1:, 1], dtype=jnp.float32)
    foot_sole_local_j = jnp.asarray(FOOT_SOLE_LOCAL, dtype=jnp.float32)
    control_dt = SIM_DT * DECIMATION
    max_ep_steps = int(args.episode_steps)

    # Reference tensors on device
    ref_qpos_j = jnp.asarray(ref_qpos_np, dtype=jnp.float32)
    ref_qvel_j = jnp.asarray(ref_qvel_np, dtype=jnp.float32)
    ref_q_joints_j = jnp.asarray(ref_q_joints_np, dtype=jnp.float32)
    ref_dq_joints_j = jnp.asarray(ref_dq_joints_np, dtype=jnp.float32)
    ref_pelvis_z_j = jnp.asarray(ref_pelvis_z_np, dtype=jnp.float32)
    ref_proj_g_j = jnp.asarray(ref_proj_g_np, dtype=jnp.float32)
    ref_v_heading_j = jnp.asarray(ref_v_heading_np, dtype=jnp.float32)
    ref_omega_z_j = jnp.asarray(ref_omega_z_np, dtype=jnp.float32)
    ref_lfoot_rel_j = jnp.asarray(ref_lfoot_rel_np, dtype=jnp.float32)
    ref_rfoot_rel_j = jnp.asarray(ref_rfoot_rel_np, dtype=jnp.float32)

    # Dynamic-frame weighted RSI distribution (concentrates resets on explosive bursts & kicks)
    f0_low_mse = np.mean((ref_q_joints_np[:cycle_len, :12] - ref_q_joints_np[0, :12]) ** 2, axis=1)
    f0_up_mse = np.mean((ref_q_joints_np[:cycle_len, 12:] - ref_q_joints_np[0, 12:]) ** 2, axis=1)
    is_dyn = (
        (ref_lfoot_rel_np[:cycle_len, 2] > 0.02)
        | (ref_rfoot_rel_np[:cycle_len, 2] > 0.02)
        | (np.abs(ref_v_heading_np[:cycle_len, 1]) > 0.25)
        | (f0_low_mse > 0.015)
        | (f0_up_mse > 0.03)
    ).astype(np.float32)
    rsi_weights = 1.0 + max(0.0, float(rcfg.dynamic_rsi_boost)) * is_dyn
    rsi_probs = rsi_weights / np.sum(rsi_weights)
    rsi_cdf_j = jnp.asarray(np.cumsum(rsi_probs), dtype=jnp.float32)
    dyn_share = float(np.sum(rsi_probs[is_dyn > 0.5])) * 100.0
    print(
        f"[RSI] action_mode={ACTION_MODE} (scale={ACTION_SCALE}), dynamic frames={int(is_dyn.sum())}/{cycle_len}, "
        f"dynamic RSI sampling share={dyn_share:.1f}%",
        flush=True,
    )

    dr_delay_prob = float(np.clip(rcfg.action_delay_prob, 0.0, 1.0))
    dr_kp_range = float(np.clip(rcfg.kp_rand_range, 0.0, 0.8))
    dr_kd_range = float(np.clip(rcfg.kd_rand_range, 0.0, 0.8))
    dr_down_max = float(max(0.0, rcfg.ext_down_force_max_n))
    slip_contact_z = float(rcfg.slip_contact_z)
    fric_str = f"[{dr_fric_min:.2f},{dr_fric_max:.2f}] (floor_gid={floor_gid}, prio=1)" if use_friction_dr else "fixed"
    print(
        f"[DR] obs_noise={rcfg.obs_noise_scale:.2f}, action_delay_prob={dr_delay_prob:.2f}, "
        f"kp_rand=±{dr_kp_range * 100.0:.0f}%, kd_rand=±{dr_kd_range * 100.0:.0f}%, "
        f"down_force=[0,{dr_down_max:.0f}]N, push=[0,{rcfg.push_force_max_n:.0f}]N, "
        f"friction={fric_str}, slip_z={slip_contact_z:.3f}m",
        flush=True,
    )

    # --- Observation and kinematics helpers aligned with studio/policy/runner.py ---
    def projected_gravity(quat_wxyz: jax.Array) -> jax.Array:
        qw, qx, qy, qz = quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3]
        return jnp.array(
            [
                2.0 * (-qz * qx + qw * qy),
                -2.0 * (qz * qy + qw * qx),
                1.0 - 2.0 * (qw * qw + qz * qz),
            ],
            dtype=jnp.float32,
        )

    foot_corners_local_j = jnp.asarray(FOOT_CORNERS_LOCAL, dtype=jnp.float32)  # (4, 3)

    def foot_sole_world(d: mjx.Data, bid: int) -> jax.Array:
        R = d.xmat[bid].reshape(3, 3)
        return d.xpos[bid] + R @ foot_sole_local_j

    def foot_min_corner_z(d: mjx.Data, bid: int) -> jax.Array:
        R = d.xmat[bid].reshape(3, 3)
        corners_w = d.xpos[bid][None, :] + (foot_corners_local_j @ R.T)
        return jnp.min(corners_w[:, 2])

    def foot_fwd_xy(d: mjx.Data, bid: int) -> jax.Array:
        R = d.xmat[bid].reshape(3, 3)
        f = R[:2, 0]
        return f / (jnp.linalg.norm(f) + 1e-6)

    def world_to_heading_rel(
        pt: jax.Array,
        pelvis_xy: jax.Array,
        fwd_xy: jax.Array,
        left_xy: jax.Array,
    ) -> jax.Array:
        dxy = pt[:2] - pelvis_xy
        return jnp.array([jnp.dot(dxy, fwd_xy), jnp.dot(dxy, left_xy), pt[2]], dtype=jnp.float32)

    def build_single_obs(
        d: mjx.Data,
        last_action: jax.Array,
        frame_idx: jax.Array,
        rng_noise: jax.Array,
    ) -> jax.Array:
        n1, n2, n3, n4 = jax.random.split(rng_noise, 4)
        ns = float(rcfg.obs_noise_scale)
        omega = (d.qvel[3:6] + ns * 0.05 * jax.random.normal(n1, (3,))) * ANG_VEL_SCALE
        proj_g = projected_gravity(d.qpos[3:7]) + ns * 0.02 * jax.random.normal(n2, (3,))
        q_noisy = d.qpos[7:36] + ns * 0.01 * jax.random.normal(n3, (ACTION_DIM,))
        q_rel = (q_noisy - default_dof_j) * DOF_POS_SCALE
        dq_scaled = (d.qvel[6:35] + ns * 0.15 * jax.random.normal(n4, (ACTION_DIM,))) * DOF_VEL_SCALE

        k_now = frame_idx % cycle_len
        k_fut = (frame_idx + LOOKAHEAD_STEPS) % cycle_len
        err_now = ref_q_joints_j[k_now] - q_noisy
        err_fut = ref_q_joints_j[k_fut] - q_noisy
        pelvis_z = d.qpos[2]
        dz_ref = jnp.array([ref_pelvis_z_j[k_now] - pelvis_z], dtype=jnp.float32)

        phase = (frame_idx.astype(jnp.float32) * control_dt) / cycle_time
        sin_p = jnp.sin(2.0 * math.pi * phase)
        cos_p = jnp.cos(2.0 * math.pi * phase)
        obs = jnp.concatenate(
            [
                omega,
                proj_g,
                q_rel,
                dq_scaled,
                last_action,
                err_now,
                err_fut,
                ref_v_heading_j[k_now],
                dz_ref,
                ref_lfoot_rel_j[k_now],
                ref_rfoot_rel_j[k_now],
                jnp.array([sin_p, cos_p], dtype=jnp.float32),
            ]
        )
        obs = jnp.where(jnp.isfinite(obs), obs, 0.0)
        return jnp.clip(obs, -CLIP_OBS, CLIP_OBS)

    class EnvState(NamedTuple):
        mjx_data: mjx.Data
        hist_obs: jax.Array         # (FRAME_STACK, SINGLE_OBS_DIM)
        last_action: jax.Array      # (29,) last policy-emitted action (1-slot FIFO queue for 1-step delay)
        action_delay: jax.Array     # () int32 in {0, 1} (1 = 1-step / 20ms actuator communication latency)
        kp_scale: jax.Array         # () float32 in [1 - kp_rand_range, 1 + kp_rand_range]
        kd_scale: jax.Array         # () float32 in [1 - kd_rand_range, 1 + kd_rand_range]
        down_force_n: jax.Array     # () float32 in [-ext_down_force_max_n, 0.0] N (torso payload F_z)
        start_frame: jax.Array      # () int32 k_0 in [0, T-2]
        step_count: jax.Array       # () int32
        prev_lfoot: jax.Array       # (3,)
        prev_rfoot: jax.Array       # (3,)
        prev_lfoot_fwd: jax.Array   # (2,)
        prev_rfoot_fwd: jax.Array   # (2,)
        push_force: jax.Array       # (3,)
        push_steps_left: jax.Array  # () int32
        ep_return: jax.Array        # () float32
        rng: jax.Array

    def reset_single(m: mjx.Model, rng: jax.Array) -> tuple[EnvState, jax.Array]:
        rng, r_mode, r_k, r_z0, r_zr, r_q, r_dq, r_obs, r_delay, r_kp, r_kd, r_down = jax.random.split(rng, 12)
        is_rsi = jax.random.uniform(r_mode, ()) < rcfg.rsi_prob
        k_rand = jnp.clip(
            jnp.searchsorted(rsi_cdf_j, jax.random.uniform(r_k, ())),
            0,
            cycle_len - 1,
        ).astype(jnp.int32)
        k_0 = jnp.where(is_rsi, k_rand, jnp.int32(0))

        # Branch A (rsi_prob=85%): Dynamic-weighted Reference State Initialization
        q_noise = jax.random.uniform(r_q, (ACTION_DIM,), minval=-rcfg.init_q_noise, maxval=rcfg.init_q_noise)
        dq_noise = jax.random.uniform(r_dq, (ACTION_DIM,), minval=-rcfg.init_dq_noise, maxval=rcfg.init_dq_noise)
        qpos_rsi = ref_qpos_j[k_rand]
        qpos_rsi = qpos_rsi.at[2].add(jax.random.uniform(r_zr, (), minval=-0.005, maxval=0.005))
        qpos_rsi = qpos_rsi.at[7:36].set(jnp.clip(qpos_rsi[7:36] + q_noise, jnt_lo, jnt_hi))
        qvel_rsi = ref_qvel_j[k_rand].at[6:35].add(dq_noise)
        # Under residual_ref, zero residual directly targets ref_q[k_next]
        last_act_rsi = jnp.zeros(ACTION_DIM, dtype=jnp.float32)

        # Branch B (1-rsi_prob=15%): Frame-0 spawn matching PolicyRunner (qvel=0, init_z in [0.975, 1.005])
        init_z0 = jax.random.uniform(r_z0, (), minval=rcfg.init_z_min, maxval=rcfg.init_z_max)
        qpos_zero = ref_qpos_j[0]
        qpos_zero = qpos_zero.at[0:2].set(0.0)
        qpos_zero = qpos_zero.at[2].set(init_z0)
        qpos_zero = qpos_zero.at[3:7].set(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32))
        qpos_zero = qpos_zero.at[7:36].set(jnp.clip(default_dof_j + 0.35 * q_noise, jnt_lo, jnt_hi))
        qvel_zero = jnp.zeros_like(mjx_data_template.qvel)
        last_act_zero = jnp.zeros(ACTION_DIM, dtype=jnp.float32)

        qpos = jnp.where(is_rsi, qpos_rsi, qpos_zero)
        qvel = jnp.where(is_rsi, qvel_rsi, qvel_zero)
        last_action = jnp.where(is_rsi, last_act_rsi, last_act_zero)

        d = mjx_data_template.replace(
            qpos=qpos,
            qvel=qvel,
            ctrl=jnp.zeros_like(mjx_data_template.ctrl),
            xfrc_applied=jnp.zeros_like(mjx_data_template.xfrc_applied),
        )
        d = mjx.forward(m, d)
        step_count = jnp.int32(0)
        single = build_single_obs(d, last_action, k_0, r_obs)
        # Match PolicyRunner._reset_sim_state + first _infer_action: [0, 0, obs_0]
        hist = jnp.zeros((FRAME_STACK, SINGLE_OBS_DIM), dtype=jnp.float32).at[-1].set(single)
        action_delay = (
            (jax.random.uniform(r_delay, ()) < dr_delay_prob).astype(jnp.int32)
            if dr_delay_prob > 0.0
            else jnp.int32(0)
        )
        kp_scale = (
            jax.random.uniform(r_kp, (), minval=1.0 - dr_kp_range, maxval=1.0 + dr_kp_range, dtype=jnp.float32)
            if dr_kp_range > 0.0
            else jnp.float32(1.0)
        )
        kd_scale = (
            jax.random.uniform(r_kd, (), minval=1.0 - dr_kd_range, maxval=1.0 + dr_kd_range, dtype=jnp.float32)
            if dr_kd_range > 0.0
            else jnp.float32(1.0)
        )
        down_force_n = (
            jax.random.uniform(r_down, (), minval=-dr_down_max, maxval=0.0, dtype=jnp.float32)
            if dr_down_max > 0.0
            else jnp.float32(0.0)
        )
        lf = foot_sole_world(d, lfoot_bid)
        rf = foot_sole_world(d, rfoot_bid)
        lf_fwd = foot_fwd_xy(d, lfoot_bid)
        rf_fwd = foot_fwd_xy(d, rfoot_bid)
        st = EnvState(
            mjx_data=d,
            hist_obs=hist,
            last_action=last_action,
            action_delay=action_delay,
            kp_scale=kp_scale,
            kd_scale=kd_scale,
            down_force_n=down_force_n,
            start_frame=k_0,
            step_count=step_count,
            prev_lfoot=lf,
            prev_rfoot=rf,
            prev_lfoot_fwd=lf_fwd,
            prev_rfoot_fwd=rf_fwd,
            push_force=jnp.zeros(3, dtype=jnp.float32),
            push_steps_left=jnp.int32(0),
            ep_return=jnp.float32(0.0),
            rng=rng,
        )
        return st, hist.reshape(-1)

    def step_single(
        m: mjx.Model, st: EnvState, raw_action: jax.Array
    ) -> tuple[EnvState, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        rng, r_push_ang, r_push_mag, r_obs, r_rst = jax.random.split(st.rng, 5)
        action = jnp.clip(raw_action, -CLIP_ACTIONS, CLIP_ACTIONS)
        # Exact PolicyRunner action_delay_steps=1 FIFO queue parity:
        # st.last_action holds the previously emitted action (zeros at reset).
        # When action_delay==1: step 0 executes zeros, step t>=1 executes action_{t-1},
        # and applied_action is written into the next observation (matching PolicyRunner._action).
        applied_action = jnp.where(st.action_delay > 0, st.last_action, action)
        next_step = st.step_count + 1
        next_frame = (st.start_frame + next_step) % cycle_len
        # BeyondMimic residual action: target_q = ref_q[k+1] + applied_action * ACTION_SCALE
        target_q = ref_q_joints_j[next_frame] + applied_action * ACTION_SCALE

        # Optional push disturbance + per-episode downward torso payload force on pelvis F_z
        trigger_push = (rcfg.push_force_max_n > 1.0) & (next_step > 25) & ((next_step % rcfg.push_interval_steps) == 0)
        p_ang = jax.random.uniform(r_push_ang, (), minval=0.0, maxval=2.0 * math.pi)
        p_mag = jax.random.uniform(r_push_mag, (), minval=0.25 * rcfg.push_force_max_n, maxval=rcfg.push_force_max_n)
        new_push_vec = jnp.array([p_mag * jnp.cos(p_ang), p_mag * jnp.sin(p_ang), 0.0], dtype=jnp.float32)

        push_force = jnp.where(trigger_push, new_push_vec, st.push_force)
        push_left = jnp.where(trigger_push, jnp.int32(rcfg.push_duration_steps), jnp.maximum(st.push_steps_left - 1, 0))
        active_push = jnp.where(push_left > 0, push_force, jnp.zeros(3, dtype=jnp.float32))
        pelvis_ext_f = active_push.at[2].add(st.down_force_n)
        xfrc = jnp.zeros_like(st.mjx_data.xfrc_applied).at[pelvis_bid, :3].set(pelvis_ext_f)

        eff_kps = kps_j * st.kp_scale
        eff_kds = kds_j * st.kd_scale

        def substep_fn(d_cur: mjx.Data, _: None) -> tuple[mjx.Data, jax.Array]:
            q_cur = d_cur.qpos[7:36]
            dq_cur = d_cur.qvel[6:35]
            tau = (target_q - q_cur) * eff_kps - dq_cur * eff_kds
            tau = jnp.clip(tau, -TAU_LIMIT, TAU_LIMIT)
            tau = jnp.clip(tau, ctrl_lo, ctrl_hi)
            d_next = mjx.step(m, d_cur.replace(ctrl=tau, xfrc_applied=xfrc))
            return d_next, tau

        d_next, taus = jax.lax.scan(substep_fn, st.mjx_data, None, length=DECIMATION)
        is_finite = jnp.all(jnp.isfinite(d_next.qpos)) & jnp.all(jnp.isfinite(d_next.qvel))

        # --- Reference targets at next_frame ---
        ref_q = ref_q_joints_j[next_frame]
        ref_dq = ref_dq_joints_j[next_frame]
        ref_pz = ref_pelvis_z_j[next_frame]
        ref_pg = ref_proj_g_j[next_frame]
        ref_vh = ref_v_heading_j[next_frame]
        ref_wz = ref_omega_z_j[next_frame]
        ref_lf_rel = ref_lfoot_rel_j[next_frame]
        ref_rf_rel = ref_rfoot_rel_j[next_frame]

        # --- Physical telemetry ---
        q_cur = d_next.qpos[7:36]
        dq_cur = d_next.qvel[6:35]
        pelvis_pos = d_next.xpos[pelvis_bid]
        pelvis_z = pelvis_pos[2]
        proj_g = projected_gravity(d_next.qpos[3:7])

        R_pelvis = d_next.xmat[pelvis_bid].reshape(3, 3)
        fwd_xy = R_pelvis[:2, 0]
        fwd_xy = fwd_xy / (jnp.linalg.norm(fwd_xy) + 1e-6)
        left_xy = jnp.array([-fwd_xy[1], fwd_xy[0]], dtype=jnp.float32)
        v_fwd = jnp.dot(d_next.qvel[:2], fwd_xy)
        v_lat = jnp.dot(d_next.qvel[:2], left_xy)
        omega_z = d_next.qvel[5]

        lfoot = foot_sole_world(d_next, lfoot_bid)
        rfoot = foot_sole_world(d_next, rfoot_bid)
        lfoot_min_z = foot_min_corner_z(d_next, lfoot_bid)
        rfoot_min_z = foot_min_corner_z(d_next, rfoot_bid)
        lfoot_fwd = foot_fwd_xy(d_next, lfoot_bid)
        rfoot_fwd = foot_fwd_xy(d_next, rfoot_bid)
        lfoot_rel = world_to_heading_rel(lfoot, pelvis_pos[:2], fwd_xy, left_xy)
        rfoot_rel = world_to_heading_rel(rfoot, pelvis_pos[:2], fwd_xy, left_xy)
        v_lfoot_xy = (lfoot[:2] - st.prev_lfoot[:2]) / control_dt
        v_rfoot_xy = (rfoot[:2] - st.prev_rfoot[:2]) / control_dt
        # 4-corner sole contact catches tiptoe / heel / rolled-ankle scuffing
        l_contact = (lfoot_min_z < rcfg.slip_contact_z).astype(jnp.float32)
        r_contact = (rfoot_min_z < rcfg.slip_contact_z).astype(jnp.float32)

        # --- Multi-term DeepMimic Reward ---
        q_low_err2 = jnp.mean((q_cur[:12] - ref_q[:12]) ** 2)
        q_up_err2 = jnp.mean((q_cur[12:] - ref_q[12:]) ** 2)
        dq_err2 = jnp.mean((dq_cur - ref_dq) ** 2)

        r_alive = jnp.float32(rcfg.w_alive)
        r_q_lower = rcfg.w_q_lower * jnp.exp(-q_low_err2 / rcfg.sigma_q_lower)
        r_q_upper = rcfg.w_q_upper * jnp.exp(-q_up_err2 / rcfg.sigma_q_upper)
        r_dq = rcfg.w_dq * jnp.exp(-dq_err2 / rcfg.sigma_dq)

        vel_err2 = (v_fwd - ref_vh[0]) ** 2 + (v_lat - ref_vh[1]) ** 2
        r_root_vel = rcfg.w_root_vel * jnp.exp(-vel_err2 / rcfg.sigma_root_vel)
        r_omega_z = rcfg.w_omega_z * jnp.exp(-((omega_z - ref_wz) ** 2) / rcfg.sigma_omega_z)
        r_root_z = rcfg.w_root_z * jnp.exp(-((pelvis_z - ref_pz) ** 2) / rcfg.sigma_root_z)
        r_root_ori = rcfg.w_root_ori * jnp.exp(-jnp.sum((proj_g - ref_pg) ** 2) / rcfg.sigma_root_ori)

        feet_err2 = jnp.sum((lfoot_rel - ref_lf_rel) ** 2) + jnp.sum((rfoot_rel - ref_rf_rel) ** 2)
        r_feet_pos = rcfg.w_feet_pos * jnp.exp(-feet_err2 / rcfg.sigma_feet_pos)

        l_v = jnp.linalg.norm(v_lfoot_xy)
        r_v = jnp.linalg.norm(v_rfoot_xy)
        slip_speed = l_contact * l_v + r_contact * r_v
        l_twist = jnp.linalg.norm(lfoot_fwd - st.prev_lfoot_fwd) / control_dt
        r_twist = jnp.linalg.norm(rfoot_fwd - st.prev_rfoot_fwd) / control_dt
        r_slip = (
            rcfg.w_foot_slip * (l_contact * jnp.sum(v_lfoot_xy ** 2) + r_contact * jnp.sum(v_rfoot_xy ** 2))
            + rcfg.w_foot_slip_l1 * (l_contact * l_v + r_contact * r_v)
            + rcfg.w_foot_twist * (l_contact * l_twist + r_contact * r_twist)
        )
        # Reference contact-schedule matching: planted when ref_z < 0.014m, airborne when ref_z > 0.025m
        ref_l_planted = (ref_lf_rel[2] < 0.014).astype(jnp.float32)
        ref_r_planted = (ref_rf_rel[2] < 0.014).astype(jnp.float32)
        ref_l_air = (ref_lf_rel[2] > 0.025).astype(jnp.float32)
        ref_r_air = (ref_rf_rel[2] > 0.025).astype(jnp.float32)
        contact_match_score = 0.5 * (
            ref_l_planted * l_contact
            + ref_l_air * (1.0 - l_contact)
            + ref_r_planted * r_contact
            + ref_r_air * (1.0 - r_contact)
        )
        r_contact_match = rcfg.w_contact_match * contact_match_score
        act_diff2 = jnp.sum((action - st.last_action) ** 2)
        r_act_rate = rcfg.w_action_rate * act_diff2
        tau_mean_sq = jnp.mean(jnp.sum((taus / tau_scale_norm) ** 2, axis=-1))
        r_torque = rcfg.w_torque * tau_mean_sq

        # Early termination on fall OR severe lower-body / foot-placement drift
        fell = (~is_finite) | (pelvis_z < rcfg.min_pelvis_z) | (proj_g[2] > rcfg.max_proj_g_z)
        drift_term = (q_low_err2 > rcfg.max_lower_mse) | (feet_err2 > rcfg.max_feet_err2)
        terminated = fell | drift_term
        timeout = next_step >= max_ep_steps
        done = terminated | timeout

        r_term = jnp.where(terminated, rcfg.w_termination, 0.0)
        reward = (
            r_alive
            + r_q_lower
            + r_q_upper
            + r_dq
            + r_root_vel
            + r_omega_z
            + r_root_z
            + r_root_ori
            + r_feet_pos
            + r_contact_match
            + r_slip
            + r_act_rate
            + r_torque
            + r_term
        )
        reward = jnp.where(is_finite, reward, rcfg.w_termination)

        # Next observation (matches PolicyRunner._infer_action: self._action = applied_act -> obs)
        single_obs = build_single_obs(d_next, applied_action, next_frame, r_obs)
        next_hist = (
            single_obs[None, :]
            if FRAME_STACK == 1
            else jnp.concatenate([st.hist_obs[1:], single_obs[None, :]], axis=0)
        )
        ep_ret_next = st.ep_return + reward

        next_st = EnvState(
            mjx_data=d_next,
            hist_obs=next_hist,
            last_action=action,
            action_delay=st.action_delay,
            kp_scale=st.kp_scale,
            kd_scale=st.kd_scale,
            down_force_n=st.down_force_n,
            start_frame=st.start_frame,
            step_count=next_step,
            prev_lfoot=lfoot,
            prev_rfoot=rfoot,
            prev_lfoot_fwd=lfoot_fwd,
            prev_rfoot_fwd=rfoot_fwd,
            push_force=push_force,
            push_steps_left=push_left,
            ep_return=ep_ret_next,
            rng=rng,
        )

        # Auto-reset terminated envs
        rst_st, rst_obs = reset_single(m, r_rst)
        final_st = jax.tree.map(lambda a, b: jnp.where(done, a, b), rst_st, next_st)
        final_obs = jnp.where(done, rst_obs, next_hist.reshape(-1))

        joint_err_rad = jnp.sqrt(jnp.mean((q_cur - ref_q) ** 2) + 1e-8)
        metrics = {
            "reward": reward,
            "r_alive": r_alive,
            "r_q_lower": r_q_lower,
            "r_q_upper": r_q_upper,
            "r_dq": r_dq,
            "r_root_vel": r_root_vel + r_omega_z,
            "r_feet_pos": r_feet_pos,
            "r_contact_match": r_contact_match,
            "r_upright": r_root_ori + r_root_z,
            "r_reg": r_slip + r_act_rate + r_torque,
            "pelvis_z": jnp.where(is_finite, pelvis_z, 0.0),
            "tilt_deg": jnp.where(is_finite, jnp.degrees(jnp.arccos(jnp.clip(-proj_g[2], -1.0, 1.0))), 90.0),
            "vel_err": jnp.where(is_finite, jnp.sqrt(vel_err2 + 1e-8), 2.0),
            "joint_err_rad": jnp.where(is_finite, joint_err_rad, 2.0),
            "lower_err_rad": jnp.where(is_finite, jnp.sqrt(q_low_err2 + 1e-8), 2.0),
            "upper_err_rad": jnp.where(is_finite, jnp.sqrt(q_up_err2 + 1e-8), 2.0),
            "feet_err_m": jnp.where(is_finite, jnp.sqrt(0.5 * feet_err2 + 1e-8), 1.0),
            "lfoot_z": jnp.where(is_finite, lfoot[2], 0.0),
            "rfoot_z": jnp.where(is_finite, rfoot[2], 0.0),
            "abs_v_lat": jnp.where(is_finite, jnp.abs(v_lat), 0.0),
            "slip_mps": jnp.where(is_finite, slip_speed, 0.0),
            "torque_rms": jnp.where(is_finite, jnp.sqrt(jnp.mean(taus ** 2) + 1e-8), 0.0),
            "fell": fell.astype(jnp.float32),
            "terminated": terminated.astype(jnp.float32),
            "done": done.astype(jnp.float32),
            "ep_len_done": jnp.where(done, next_step.astype(jnp.float32), 0.0),
            "ep_ret_done": jnp.where(done, ep_ret_next, 0.0),
        }
        return final_st, final_obs, reward, terminated.astype(jnp.float32), done.astype(jnp.float32), metrics

    if use_friction_dr:
        vec_reset = jax.jit(jax.vmap(reset_single, in_axes=(model_in_axes, 0)))
        vec_step = jax.jit(jax.vmap(step_single, in_axes=(model_in_axes, 0, 0)))
        mjx_model_active = mjx_model_batch
    else:
        vec_reset = jax.jit(jax.vmap(reset_single, in_axes=(None, 0)))
        vec_step = jax.jit(jax.vmap(step_single, in_axes=(None, 0, 0)))
        mjx_model_active = mjx_model

    # --- Pure-JAX Actor-Critic Network [512, 256, 128] (ELU + orthogonal init) ---
    def ortho_init(rng_k: jax.Array, in_dim: int, out_dim: int, scale: float) -> jax.Array:
        mat = jax.random.normal(rng_k, (in_dim, out_dim), dtype=jnp.float32)
        if in_dim >= out_dim:
            q, r = jnp.linalg.qr(mat)
            d = jnp.sign(jnp.diag(r))
            q = q * d[None, :]
        else:
            q, r = jnp.linalg.qr(mat.T)
            d = jnp.sign(jnp.diag(r))
            q = (q * d[None, :]).T
        return (scale * q).astype(jnp.float32)

    def init_mlp(rng_k: jax.Array, dims: list[int], out_scale: float) -> list[tuple[jax.Array, jax.Array]]:
        layers: list[tuple[jax.Array, jax.Array]] = []
        keys = jax.random.split(rng_k, len(dims) - 1)
        for idx in range(len(dims) - 1):
            sc = out_scale if idx == len(dims) - 2 else math.sqrt(2.0)
            w = ortho_init(keys[idx], dims[idx], dims[idx + 1], sc)
            b = jnp.zeros((dims[idx + 1],), dtype=jnp.float32)
            layers.append((w, b))
        return layers

    def apply_mlp(layers: list[tuple[jax.Array, jax.Array]], x: jax.Array) -> jax.Array:
        h = x
        for idx, (w, b) in enumerate(layers):
            h = jnp.dot(h, w) + b
            if idx < len(layers) - 1:
                h = jax.nn.elu(h)
        return h

    def init_params(rng_k: jax.Array) -> dict[str, Any]:
        k_a, k_c = jax.random.split(rng_k)
        return {
            "actor": init_mlp(k_a, [OBS_DIM, 512, 256, 128, ACTION_DIM], out_scale=0.01),
            "critic": init_mlp(k_c, [OBS_DIM, 512, 256, 128, 1], out_scale=1.0),
            "log_std": jnp.full((ACTION_DIM,), -1.0, dtype=jnp.float32),
        }

    def forward_ac(p: dict[str, Any], x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        mean = apply_mlp(p["actor"], x)
        log_std = jnp.clip(p["log_std"], -3.0, 0.5)
        val = apply_mlp(p["critic"], x).squeeze(-1)
        return mean, log_std, val

    rng = jax.random.PRNGKey(args.seed)
    rng, r_init, r_env = jax.random.split(rng, 3)
    params = init_params(r_init)

    # RunningMeanStd observation normalizer
    obs_mean = jnp.zeros((OBS_DIM,), dtype=jnp.float32)
    obs_var = jnp.ones((OBS_DIM,), dtype=jnp.float32)
    obs_count = jnp.float32(1e-4)

    init_onnx_arg = getattr(args, "init_onnx", "")
    if init_onnx_arg:
        import onnx
        from onnx import numpy_helper

        init_onnx_path = Path(init_onnx_arg).resolve()
        if not init_onnx_path.is_file():
            raise FileNotFoundError(f"Init ONNX not found: {init_onnx_path}")
        model_onnx = onnx.load(str(init_onnx_path))
        init_map = {t.name: numpy_helper.to_array(t) for t in model_onnx.graph.initializer}
        loaded_layers = []
        idx = 0
        while f"W_{idx}" in init_map and f"b_{idx}" in init_map:
            loaded_layers.append((jnp.asarray(init_map[f"W_{idx}"], dtype=jnp.float32), jnp.asarray(init_map[f"b_{idx}"], dtype=jnp.float32)))
            idx += 1
        if len(loaded_layers) != len(params["actor"]):
            raise ValueError(f"Init ONNX layer count mismatch: {len(loaded_layers)} vs {len(params['actor'])}")
        params = {
            "actor": loaded_layers,
            "critic": params["critic"],
            "log_std": jnp.full((ACTION_DIM,), float(getattr(args, "init_log_std", -1.6)), dtype=jnp.float32),
        }
        obs_mean = jnp.asarray(init_map["obs_mean"], dtype=jnp.float32)
        inv_std_np = np.maximum(np.asarray(init_map["obs_inv_std"], dtype=np.float32), 1e-6)
        obs_var = jnp.asarray(np.maximum((1.0 / inv_std_np) ** 2 - 1e-6, 1e-6), dtype=jnp.float32)
        obs_count = jnp.float32(1e6)
        print(
            f"[WarmStart] Loaded actor ({len(loaded_layers)} layers) + RunningMeanStd from {init_onnx_path.name} "
            f"(init_log_std={float(getattr(args, 'init_log_std', -1.6)):.2f}, critic_warmup={int(getattr(args, 'critic_warmup', 0))})",
            flush=True,
        )

    def normalize_obs(obs: jax.Array, mean: jax.Array, var: jax.Array) -> jax.Array:
        return jnp.clip((obs - mean) / jnp.sqrt(jnp.maximum(var, 0.0) + 1e-6), -10.0, 10.0)

    def update_rms(
        mean: jax.Array, var: jax.Array, count: jax.Array, batch: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        flat = batch.reshape(-1, OBS_DIM)
        b_mean = jnp.mean(flat, axis=0)
        b_var = jnp.var(flat, axis=0)
        b_count = jnp.float32(flat.shape[0])
        delta = b_mean - mean
        tot = count + b_count
        new_mean = mean + delta * (b_count / tot)
        m2 = var * count + b_var * b_count + (delta ** 2) * count * b_count / tot
        new_var = m2 / tot
        return new_mean, new_var, tot

    optimizer = optax.scale_by_adam()
    opt_state = optimizer.init(params)

    def _clip_tree_norm(tree: Any, max_norm: float = 1.0) -> Any:
        sq = sum(jnp.sum(x ** 2) for x in jax.tree.leaves(tree))
        g_norm = jnp.sqrt(sq + 1e-12)
        scale = jnp.minimum(1.0, max_norm / g_norm)
        return jax.tree.map(lambda x: x * scale, tree)

    def gaussian_log_prob(act: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
        std = jnp.exp(log_std)
        return jnp.sum(-0.5 * (((act - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi)), axis=-1)

    @jax.jit
    def collect_rollout(
        m_active: mjx.Model,
        params: Any,
        obs_mean: jax.Array,
        obs_var: jax.Array,
        env_state: EnvState,
        obs: jax.Array,
        rng: jax.Array,
    ):
        def step_fn(carry, _):
            st, cur_obs, k = carry
            k, k_act = jax.random.split(k)
            norm_obs = normalize_obs(cur_obs, obs_mean, obs_var)
            mean, log_std, val = forward_ac(params, norm_obs)
            std = jnp.exp(log_std)
            act = mean + std * jax.random.normal(k_act, mean.shape)
            logp = gaussian_log_prob(act, mean, log_std)
            next_st, next_obs, rew, term, done, info = vec_step(m_active, st, act)
            return (next_st, next_obs, k), (cur_obs, act, logp, val, rew, term, done, info)

        (final_st, final_obs, final_rng), traj = jax.lax.scan(
            step_fn, (env_state, obs, rng), None, length=args.rollout_steps
        )
        _, _, last_val = forward_ac(params, normalize_obs(final_obs, obs_mean, obs_var))
        return final_st, final_obs, final_rng, traj, last_val

    @jax.jit
    def ppo_update(
        params: Any,
        opt_state: Any,
        obs_mean: jax.Array,
        obs_var: jax.Array,
        traj: Any,
        last_val: jax.Array,
        lr: jax.Array,
        actor_lr_scale: jax.Array,
        rng: jax.Array,
    ):
        obs_b, act_b, logp_b, val_b, rew_b, term_b, done_b, _ = traj
        gamma = 0.99
        gae_lambda = 0.95
        rew_scaled_b = rew_b * 0.05

        def gae_step(carry, inp):
            gae, next_v = carry
            rew, val, term, done = inp
            next_non_term = 1.0 - term
            delta = rew + gamma * next_v * next_non_term - val
            gae = delta + gamma * gae_lambda * (1.0 - done) * gae
            return (gae, val), gae

        _, adv_rev = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(last_val), last_val),
            (rew_scaled_b[::-1], val_b[::-1], term_b[::-1], done_b[::-1]),
        )
        adv_b = adv_rev[::-1]
        ret_b = adv_b + val_b

        n_total = obs_b.shape[0] * obs_b.shape[1]
        flat_obs = normalize_obs(obs_b.reshape(n_total, OBS_DIM), obs_mean, obs_var)
        flat_act = act_b.reshape(n_total, ACTION_DIM)
        flat_logp = logp_b.reshape(n_total)
        flat_adv = adv_b.reshape(n_total)
        flat_adv = (flat_adv - jnp.mean(flat_adv)) / (jnp.std(flat_adv) + 1e-8)
        flat_ret = ret_b.reshape(n_total)
        flat_val = val_b.reshape(n_total)

        mb_size = max(1, n_total // max(1, args.num_minibatches))

        def loss_fn(p, mb_obs, mb_act, mb_old_logp, mb_adv, mb_ret, mb_old_val):
            mean, log_std, val = forward_ac(p, mb_obs)
            new_logp = gaussian_log_prob(mb_act, mean, log_std)
            log_ratio = new_logp - mb_old_logp
            ratio = jnp.exp(jnp.clip(log_ratio, -10.0, 10.0))
            pg1 = -mb_adv * ratio
            pg2 = -mb_adv * jnp.clip(ratio, 1.0 - 0.2, 1.0 + 0.2)
            pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

            v_loss = 0.5 * jnp.mean((val - mb_ret) ** 2)
            entropy = jnp.mean(jnp.sum(log_std + 0.5 * math.log(2.0 * math.pi * math.e), axis=-1))
            approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
            total_loss = pg_loss + 0.5 * v_loss - args.ent_coef * entropy
            return total_loss, (pg_loss, v_loss, entropy, approx_kl)

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

        def epoch_step(carry, _):
            p, os_cur, k = carry
            k, k_perm = jax.random.split(k)
            perm = jax.random.permutation(k_perm, n_total)
            idx_batches = perm[: mb_size * args.num_minibatches].reshape(args.num_minibatches, mb_size)

            def mb_step(c2, idx):
                p2, os2 = c2
                (loss, aux), grads = grad_fn(
                    p2,
                    flat_obs[idx],
                    flat_act[idx],
                    flat_logp[idx],
                    flat_adv[idx],
                    flat_ret[idx],
                    flat_val[idx],
                )
                # Clip actor+log_std and critic independently so critic scale never squashes policy updates
                actor_g = _clip_tree_norm({"actor": grads["actor"], "log_std": grads["log_std"]}, 1.0)
                critic_g = _clip_tree_norm(grads["critic"], 1.0)
                grads = {"actor": actor_g["actor"], "log_std": actor_g["log_std"], "critic": critic_g}
                updates, os2 = optimizer.update(grads, os2, p2)
                updates = {
                    "actor": jax.tree.map(lambda u: -lr * actor_lr_scale * u, updates["actor"]),
                    "log_std": -lr * actor_lr_scale * updates["log_std"],
                    "critic": jax.tree.map(lambda u: -lr * u, updates["critic"]),
                }
                p2 = optax.apply_updates(p2, updates)
                return (p2, os2), (loss, *aux)

            (p, os_cur), stats = jax.lax.scan(mb_step, (p, os_cur), idx_batches)
            return (p, os_cur, k), stats

        (params, opt_state, rng), all_stats = jax.lax.scan(
            epoch_step, (params, opt_state, rng), None, length=args.epochs
        )
        mean_stats = jax.tree.map(jnp.mean, all_stats)
        return params, opt_state, rng, mean_stats

    print(
        f"[Init] Spawning {args.num_envs} parallel MJX L7 29-DoF DeepMimic environments (task={args.task})...",
        flush=True,
    )
    t_compile0 = time.perf_counter()
    env_keys = jax.random.split(r_env, args.num_envs)
    env_state, obs = vec_reset(mjx_model_active, env_keys)
    obs_mean, obs_var, obs_count = update_rms(obs_mean, obs_var, obs_count, obs)

    history: list[dict[str, Any]] = []
    cur_lr = float(args.lr)
    desired_kl = 0.01
    best_score = -1e9
    best_iter = 0
    best_actor_weights: list[tuple[np.ndarray, np.ndarray]] | None = None
    best_obs_mean_np: np.ndarray | None = None
    best_obs_var_np: np.ndarray | None = None

    print(
        f"{'Iter':>5s} | {'Steps':>8s} | {'FPS':>7s} | {'EpLen':>6s} | {'Rew':>6s} | "
        f"{'QErr':>5s} | {'FtErr':>5s} | {'RFZcm':>5s} | {'Tilt°':>5s} | {'VelErr':>6s} | {'Slip':>5s} | {'TauRMS':>6s} | {'KL':>7s} | {'LR':>8s}",
        flush=True,
    )
    print("-" * 136, flush=True)

    t_loop0 = time.perf_counter()
    total_env_steps = 0
    for it in range(1, args.iterations + 1):
        t_it0 = time.perf_counter()
        pre_actor = params["actor"]
        pre_mean = obs_mean
        pre_var = obs_var
        env_state, obs, rng, traj, last_val = collect_rollout(
            mjx_model_active, params, obs_mean, obs_var, env_state, obs, rng
        )
        actor_lr_scale = 0.0 if it <= int(getattr(args, "critic_warmup", 0)) else 1.0
        params, opt_state, rng, stats = ppo_update(
            params, opt_state, obs_mean, obs_var, traj, last_val, jnp.float32(cur_lr), jnp.float32(actor_lr_scale), rng
        )
        obs_mean, obs_var, obs_count = update_rms(obs_mean, obs_var, obs_count, traj[0])
        jax.block_until_ready(params)
        dt_it = max(time.perf_counter() - t_it0, 1e-6)

        if it == 1:
            compile_s = time.perf_counter() - t_compile0
            print(
                f"[JIT] Compiled & completed iter 1 in {compile_s:.1f}s (subsequent iters run at full GPU speed)",
                flush=True,
            )

        steps_this_iter = args.num_envs * args.rollout_steps
        total_env_steps += steps_this_iter
        fps = steps_this_iter / dt_it

        loss_val, pg_loss, v_loss, entropy, approx_kl = [float(x) for x in stats]
        if actor_lr_scale > 0.0:
            if approx_kl > desired_kl * 2.0:
                cur_lr = max(1e-5, cur_lr / 1.5)
            elif approx_kl < desired_kl * 0.5 and approx_kl > 0.0:
                cur_lr = min(3e-3, cur_lr * 1.5)

        info = traj[7]
        done_sum = float(jnp.sum(info["done"]))
        if done_sum > 0:
            ep_len = float(jnp.sum(info["ep_len_done"]) / done_sum)
            ep_ret = float(jnp.sum(info["ep_ret_done"]) / done_sum)
        else:
            ep_len = float(jnp.mean(env_state.step_count))
            ep_ret = float(jnp.mean(env_state.ep_return))

        reward_terms = {
            "alive": round(float(jnp.mean(info["r_alive"])), 3),
            "q_lower": round(float(jnp.mean(info["r_q_lower"])), 3),
            "q_upper": round(float(jnp.mean(info["r_q_upper"])), 3),
            "dq": round(float(jnp.mean(info["r_dq"])), 3),
            "root_vel": round(float(jnp.mean(info["r_root_vel"])), 3),
            "feet_pos": round(float(jnp.mean(info["r_feet_pos"])), 3),
            "contact_match": round(float(jnp.mean(info["r_contact_match"])), 3),
            "upright": round(float(jnp.mean(info["r_upright"])), 3),
            "reg": round(float(jnp.mean(info["r_reg"])), 3),
        }

        row: dict[str, Any] = {
            "iter": it,
            "max_iterations": int(args.iterations),
            "env_steps": total_env_steps,
            "fps": round(fps, 1),
            "ep_len": round(ep_len, 1),
            "ep_ret": round(ep_ret, 2),
            "step_reward": round(float(jnp.mean(info["reward"])), 3),
            "reward_terms": reward_terms,
            "r_q_lower": reward_terms["q_lower"],
            "r_q_upper": reward_terms["q_upper"],
            "r_dq": reward_terms["dq"],
            "r_root_vel": reward_terms["root_vel"],
            "r_feet_pos": reward_terms["feet_pos"],
            "r_contact_match": reward_terms["contact_match"],
            "r_upright": reward_terms["upright"],
            "r_reg": reward_terms["reg"],
            "pelvis_z": round(float(jnp.mean(info["pelvis_z"])), 3),
            "tilt_deg": round(float(jnp.mean(info["tilt_deg"])), 2),
            "vel_err": round(float(jnp.mean(info["vel_err"])), 3),
            "joint_err_rad": round(float(jnp.mean(info["joint_err_rad"])), 4),
            "lower_err_rad": round(float(jnp.mean(info["lower_err_rad"])), 4),
            "upper_err_rad": round(float(jnp.mean(info["upper_err_rad"])), 4),
            "feet_err_m": round(float(jnp.mean(info["feet_err_m"])), 4),
            "lfoot_z_max": round(float(jnp.max(info["lfoot_z"])), 4),
            "rfoot_z_max": round(float(jnp.max(info["rfoot_z"])), 4),
            "v_lat_p95": round(float(jnp.percentile(info["abs_v_lat"], 95)), 3),
            "slip_mps": round(float(jnp.mean(info["slip_mps"])), 3),
            "torque_rms": round(float(jnp.mean(info["torque_rms"])), 2),
            "fall_rate": round(float(jnp.mean(info["fell"])), 4),
            "term_rate": round(float(jnp.mean(info["terminated"])), 4),
            "approx_kl": round(approx_kl, 5),
            "entropy": round(entropy, 3),
            "lr": cur_lr,
        }
        history.append(row)

        # Track best stable tracking checkpoint (guards against late PPO oscillation)
        if it >= max(10, args.iterations // 5) or it == args.iterations:
            surv_factor = min(1.0, ep_len / max(150.0, 0.70 * max_ep_steps))
            raw_track = (
                reward_terms["q_lower"]
                + reward_terms["q_upper"]
                + reward_terms["feet_pos"]
                + reward_terms["contact_match"]
                + reward_terms["root_vel"]
                + reward_terms["upright"]
                + reward_terms["reg"]
            )
            track_score = surv_factor * raw_track if raw_track >= 0.0 else raw_track / max(surv_factor, 0.1)
            if track_score > best_score:
                best_score = track_score
                best_iter = it
                best_actor_weights = [(np.asarray(w).copy(), np.asarray(b).copy()) for (w, b) in pre_actor]
                best_obs_mean_np = np.asarray(pre_mean, dtype=np.float32).copy()
                best_obs_var_np = np.asarray(pre_var, dtype=np.float32).copy()

        if it == 1 or it % args.log_every == 0 or it == args.iterations:
            print(
                f"{it:5d} | {total_env_steps:8d} | {fps:7.0f} | {ep_len:6.1f} | {row['step_reward']:6.2f} | "
                f"{row['joint_err_rad']:5.3f} | {row['feet_err_m']:5.3f} | {row['rfoot_z_max']*100:5.1f} | {row['tilt_deg']:5.1f} | "
                f"{row['vel_err']:6.3f} | {row['slip_mps']:5.3f} | {row['torque_rms']:6.1f} | "
                f"{approx_kl:7.5f} | {cur_lr:8.2e}",
                flush=True,
            )
            telemetry = {
                "iter": it,
                "max_iterations": int(args.iterations),
                "env_steps": total_env_steps,
                "fps": row["fps"],
                "ep_len": row["ep_len"],
                "step_reward": row["step_reward"],
                "reward_terms": reward_terms,
                "pelvis_z": row["pelvis_z"],
                "tilt_deg": row["tilt_deg"],
                "vel_err": row["vel_err"],
                "joint_err_rad": row["joint_err_rad"],
                "lower_err_rad": row["lower_err_rad"],
                "upper_err_rad": row["upper_err_rad"],
                "feet_err_m": row["feet_err_m"],
                "lfoot_z_max": row["lfoot_z_max"],
                "rfoot_z_max": row["rfoot_z_max"],
                "v_lat_p95": row["v_lat_p95"],
                "slip_mps": row["slip_mps"],
                "torque_rms": row["torque_rms"],
                "fall_rate": row["fall_rate"],
                "approx_kl": row["approx_kl"],
                "entropy": row["entropy"],
                "lr": row["lr"],
                "gpu": query_gpu_telemetry(),
            }
            print(f"[RL_TELEMETRY] {json.dumps(telemetry, ensure_ascii=False)}", flush=True)

    total_time = time.perf_counter() - t_loop0

    # --- Export Best Actor MLP + Baked RunningMeanStd to ONNX ---
    if best_actor_weights is not None and best_obs_mean_np is not None and best_obs_var_np is not None:
        actor_weights = best_actor_weights
        obs_mean_np = best_obs_mean_np
        obs_var_np = best_obs_var_np
        export_params = {"actor": [(jnp.asarray(w), jnp.asarray(b)) for (w, b) in actor_weights], "critic": params["critic"], "log_std": params["log_std"]}
        print(f"[Best] Selecting best tracking checkpoint from iter {best_iter}/{args.iterations} (score={best_score:.3f})", flush=True)
    else:
        actor_weights = [(np.asarray(w), np.asarray(b)) for (w, b) in params["actor"]]
        obs_mean_np = np.asarray(obs_mean, dtype=np.float32)
        obs_var_np = np.asarray(obs_var, dtype=np.float32)
        export_params = params
        best_iter = int(args.iterations)

    test_obs = np.random.RandomState(42).randn(16, OBS_DIM).astype(np.float32)
    jax_mean_out, _, _ = forward_ac(
        export_params,
        normalize_obs(jnp.asarray(test_obs), jnp.asarray(obs_mean_np), jnp.asarray(obs_var_np)),
    )
    onnx_path = out_dir / "policy.onnx"
    max_diff = export_actor_to_onnx(
        actor_weights,
        obs_mean_np,
        obs_var_np,
        onnx_path,
        verify_inputs=test_obs,
        expected_outputs=np.asarray(jax_mean_out),
    )

    ref_bundle_path = out_dir / ref_path.name
    if ref_path.resolve() != ref_bundle_path.resolve():
        shutil.copy2(ref_path, ref_bundle_path)

    gpu_info = query_gpu_telemetry()
    gpu_name = str(gpu_info.get("name") or "unknown")
    steps_per_sec = round(total_env_steps / max(total_time, 1e-6), 1)
    policy_id = args.policy_id or f"l7_{args.task}_v1"
    policy_name = args.policy_name or MIMIC_TASK_NAMES.get(
        args.task, f"RobotEra L7 全身 BeyondMimic ({args.task} 29-DoF)"
    )
    meta = build_mimic_policy_meta(
        policy_id=policy_id,
        name=policy_name,
        default_dof_pos=default_dof_list,
        cycle_time=cycle_time,
        ref_motion_file=ref_path.name,
        extra={
            "obs_adapter": OBS_ADAPTER,
            "action_mode": ACTION_MODE,
            "ref_motion_file": ref_path.name,
            "lookahead_steps": LOOKAHEAD_STEPS,
            "single_obs_dim": SINGLE_OBS_DIM,
            "frame_stack": FRAME_STACK,
            "obs_dim": OBS_DIM,
            "train_task": args.task,
            "ref_motion": ref_path.name,
            "seed": int(args.seed),
            "gpu_name": gpu_name,
            "train_iterations": int(args.iterations),
            "best_checkpoint_iter": int(best_iter),
            "train_num_envs": int(args.num_envs),
            "train_total_steps": int(total_env_steps),
            "total_env_steps": int(total_env_steps),
            "train_elapsed_sec": round(total_time, 1),
            "wall_clock_s": round(total_time, 1),
            "steps_per_sec": steps_per_sec,
            "onnx_verify_max_diff": float(f"{max_diff:.2e}"),
            "reward_config": rcfg.to_dict(),
            "final_metrics": history[-1] if history else {},
        },
    )
    meta_path = out_dir / "policy_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_path = out_dir / "metrics_history.json"
    metrics_path.write_text(
        json.dumps(
            {
                "policy_id": policy_id,
                "task": args.task,
                "ref_motion": ref_path.name,
                "seed": int(args.seed),
                "gpu_name": gpu_name,
                "num_envs": int(args.num_envs),
                "iterations": int(args.iterations),
                "best_checkpoint_iter": int(best_iter),
                "total_env_steps": int(total_env_steps),
                "wall_clock_s": round(total_time, 1),
                "steps_per_sec": steps_per_sec,
                "elapsed_sec": round(total_time, 1),
                "reward_config": rcfg.to_dict(),
                "history": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 72, flush=True)
    print(f"[Done] DeepMimic training completed in {total_time:.1f}s ({total_env_steps:,} env steps)", flush=True)
    print(f"[ONNX] Saved {onnx_path} (JAX vs ONNXRuntime max_diff = {max_diff:.2e})", flush=True)
    print(f"[Meta] Saved {meta_path}", flush=True)
    print(f"[Logs] Saved {metrics_path}", flush=True)
    print("=" * 72, flush=True)
    return {
        "onnx_path": str(onnx_path),
        "meta_path": str(meta_path),
        "max_diff": max_diff,
        "final": history[-1] if history else {},
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Robotera L7 29-DoF DeepMimic MJX PPO Trainer & ONNX Exporter")
    p.add_argument("--xml", type=str, default=str(THIS_DIR / "assets" / "l7_mjx.xml"), help="Path to l7_mjx.xml")
    p.add_argument(
        "--ref-npz",
        type=str,
        default=str(THIS_DIR / "assets" / "shanshenbu_ref.npz"),
        help="Path to 50Hz DeepMimic reference npz",
    )
    p.add_argument("--task", type=str, default="shanshenbu", help="Motion tracking task identifier")
    p.add_argument("--num-envs", type=int, default=2048, help="Parallel GPU MJX environments")
    p.add_argument("--iterations", type=int, default=200, help="Number of PPO iterations")
    p.add_argument("--rollout-steps", type=int, default=24, help="Control steps per env per iteration")
    p.add_argument("--episode-steps", type=int, default=500, help="Max control steps per episode (500 = 10s)")
    p.add_argument("--epochs", type=int, default=4, help="PPO epochs per iteration")
    p.add_argument("--num-minibatches", type=int, default=8, help="Minibatches per epoch")
    p.add_argument("--lr", type=float, default=3e-4, help="Initial Adam learning rate")
    p.add_argument("--ent-coef", type=float, default=0.0008, help="Entropy bonus coefficient")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--log-every", type=int, default=5, help="Log every N iterations")
    p.add_argument("--reward-config", type=str, default="", help="Optional JSON reward config override (LLM-Eureka)")
    p.add_argument("--init-onnx", type=str, default="", help="Optional ONNX actor+RMS checkpoint for warm-start PPO")
    p.add_argument("--init-log-std", type=float, default=-1.6, help="Initial action log_std when warm-starting")
    p.add_argument("--critic-warmup", type=int, default=0, help="Initial iters updating critic only during warm-start")
    p.add_argument("--policy-id", type=str, default="", help="Exported policy_id")
    p.add_argument("--policy-name", type=str, default="", help="Human-readable policy name")
    p.add_argument("--out-dir", type=str, default=str(THIS_DIR / "outputs" / "l7_shanshenbu_v1"), help="Output dir")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
