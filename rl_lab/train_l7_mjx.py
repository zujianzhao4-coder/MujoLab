#!/usr/bin/env python3
"""Robotera L7 (29-DoF) System-0 RL Trainer — Pure-JAX MuJoCo MJX + PPO + ONNX Export.

Components:
  1. Vectorized physics environment (L7Env): runs 2048-4096 parallel L7 instances in
     MuJoCo MJX, aligned with ``studio/policy/runner.py`` (``obs_adapter="unitree_rl_gym"``).
  2. PPO optimizer: Actor-Critic MLP with GAE(lambda), clipped surrogate objective,
     RunningMeanStd observation normalization, and adaptive KL learning-rate scheduling.
  3. Diagnostics: logs per-iteration survival length, posture tilt, velocity error,
     foot slip, torque RMS, KL divergence, and reward breakdown to ``metrics_history.json``
     and ``[RL_TELEMETRY]`` stdout lines for automated reward diagnosis.
  4. Self-contained ONNX export: bakes RunningMeanStd normalization into the opset-14
     graph and verifies parity against JAX with ``onnxruntime``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
from pathlib import Path
from typing import Any, NamedTuple

# Ensure repo root or rl_lab dir is importable whether run locally or uploaded to Colab
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np

try:
    from rl_lab.config import (
        ACTION_DIM,
        ACTION_SCALE,
        ANG_VEL_SCALE,
        CLIP_ACTIONS,
        CLIP_OBS,
        CMD_SCALE,
        CONTROL_HZ,
        CYCLE_TIME,
        DECIMATION,
        DOF_POS_SCALE,
        DOF_VEL_SCALE,
        FOOT_SOLE_LOCAL,
        FRAME_STACK,
        L7_DEFAULT_DOF_POS,
        L7_KDS,
        L7_KPS,
        L7_UPPER_KD,
        L7_UPPER_KP,
        OBS_DIM,
        SIM_DT,
        SINGLE_OBS_DIM,
        RewardConfig,
        build_policy_meta,
    )
except ImportError:
    from config import (  # type: ignore[no-redef]
        ACTION_DIM,
        ACTION_SCALE,
        ANG_VEL_SCALE,
        CLIP_ACTIONS,
        CLIP_OBS,
        CMD_SCALE,
        CONTROL_HZ,
        CYCLE_TIME,
        DECIMATION,
        DOF_POS_SCALE,
        DOF_VEL_SCALE,
        FOOT_SOLE_LOCAL,
        FRAME_STACK,
        L7_DEFAULT_DOF_POS,
        L7_KDS,
        L7_KPS,
        L7_UPPER_KD,
        L7_UPPER_KP,
        OBS_DIM,
        SIM_DT,
        SINGLE_OBS_DIM,
        RewardConfig,
        build_policy_meta,
    )


# ==============================================================================
# Live GPU Telemetry Helper (safe fallback on CPU / macOS)
# ==============================================================================
def query_gpu_telemetry() -> dict[str, Any]:
    """Safely query live NVIDIA GPU stats via nvidia-smi."""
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
# ONNX Exporter (bakes RunningMeanStd normalization into the graph)
# ==============================================================================
def export_actor_to_onnx(
    weights: list[tuple[np.ndarray, np.ndarray]],
    obs_mean: np.ndarray,
    obs_var: np.ndarray,
    out_path: Path,
    verify_inputs: np.ndarray | None = None,
    expected_outputs: np.ndarray | None = None,
) -> float:
    """Export Actor MLP and baked observation normalization to opset-14 ONNX."""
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
        "robotera_l7_system0_policy",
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
# JAX / MJX Training Pipeline
# ==============================================================================
def run_training(args: argparse.Namespace) -> dict[str, Any]:
    # Avoid pre-allocating all GPU VRAM on shared cloud runtimes
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    import optax

    print(f"[Env] JAX devices: {jax.devices()} | MuJoCo: {mujoco.__version__}")
    xml_path = Path(args.xml).resolve()
    if not xml_path.is_file():
        raise FileNotFoundError(f"MJX XML not found: {xml_path}")

    rcfg = (
        RewardConfig.from_json(Path(args.reward_config), base_task=args.task)
        if args.reward_config
        else RewardConfig.for_task(args.task)
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load MuJoCo model and transfer to MJX GPU model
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
    if mj_model.nkey > 0:
        mujoco.mj_resetDataKeyframe(mj_model, mj_data, 0)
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
    torso_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    payload_bid = torso_bid if torso_bid > 0 else pelvis_bid
    lfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    # Constants on device
    kps_j = jnp.asarray(L7_KPS, dtype=jnp.float32)
    kds_j = jnp.asarray(L7_KDS, dtype=jnp.float32)
    default_dof_j = jnp.asarray(L7_DEFAULT_DOF_POS, dtype=jnp.float32)
    ctrl_lo = jnp.asarray(mj_model.actuator_ctrlrange[:, 0], dtype=jnp.float32)
    ctrl_hi = jnp.asarray(mj_model.actuator_ctrlrange[:, 1], dtype=jnp.float32)
    tau_scale_norm = jnp.maximum(jnp.abs(ctrl_hi[:12]), 1.0)
    cmd_scale_j = jnp.asarray(CMD_SCALE, dtype=jnp.float32)
    foot_sole_local_j = jnp.asarray(FOOT_SOLE_LOCAL, dtype=jnp.float32)
    foot_corners_local_j = jnp.asarray(
        (
            (0.0394 + 0.1250,  0.0505, -0.0680),
            (0.0394 + 0.1250, -0.0505, -0.0680),
            (0.0394 - 0.1250,  0.0505, -0.0680),
            (0.0394 - 0.1250, -0.0505, -0.0680),
        ),
        dtype=jnp.float32,
    )
    control_dt = SIM_DT * DECIMATION
    max_ep_steps = int(args.episode_steps)

    # Static Python DR guards (zero trace/runtime overhead for stand when 0.0)
    use_action_delay = float(rcfg.action_delay_prob) > 0.0
    use_kp_rand = float(rcfg.kp_rand_range) > 0.0
    use_down_force = float(rcfg.ext_down_force_max_n) > 0.0
    push_min_step = 140 if args.task == "walk" else 25
    fric_str = f"[{dr_fric_min:.2f},{dr_fric_max:.2f}] (floor_gid={floor_gid}, prio=1)" if use_friction_dr else "fixed"
    print(
        f"[DR] obs_noise={rcfg.obs_noise_scale:.2f}, action_delay_prob={float(rcfg.action_delay_prob):.2f}, "
        f"kp_rand=±{float(rcfg.kp_rand_range) * 100.0:.0f}%, "
        f"down_force=[0,{float(rcfg.ext_down_force_max_n):.0f}]N, "
        f"push=[0,{float(rcfg.push_force_max_n):.0f}]N, friction={fric_str}",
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

    def sample_command(rng: jax.Array) -> jax.Array:
        if args.task == "walk":
            r_mode, r_fvx, r_fyaw, r_fyaw_p, r_ovx, r_ovy, r_oyaw, r_obump = jax.random.split(rng, 8)
            u_mode = jax.random.uniform(r_mode, ())
            stand_p = float(np.clip(rcfg.stand_prob, 0.0, 1.0))
            # Forward-focused curriculum mix: 8% pure stand, 57% clean forward walk, 35% omnidirectional
            fwd_cut = stand_p + (1.0 - stand_p) * (0.57 / 0.92)
            is_stand = u_mode < stand_p
            is_fwd = (u_mode >= stand_p) & (u_mode < fwd_cut)

            vx_lo_fwd = max(0.20, float(rcfg.cmd_vx_min))
            vx_hi_fwd = max(vx_lo_fwd + 0.05, float(rcfg.cmd_vx_max))
            yaw_hi = max(0.10, float(rcfg.cmd_yaw_max))
            vy_hi = max(0.05, float(rcfg.cmd_vy_max))

            vx_fwd = jax.random.uniform(r_fvx, (), minval=vx_lo_fwd, maxval=vx_hi_fwd)
            vyaw_turn = jax.random.uniform(r_fyaw, (), minval=-0.6 * yaw_hi, maxval=0.6 * yaw_hi)
            vyaw_fwd = jnp.where(jax.random.uniform(r_fyaw_p, ()) < 0.5, jnp.float32(0.0), vyaw_turn)
            cmd_fwd = jnp.array([vx_fwd, 0.0, vyaw_fwd], dtype=jnp.float32)

            vx_o = jax.random.uniform(r_ovx, (), minval=float(rcfg.cmd_vx_min), maxval=vx_hi_fwd)
            vy_o = jax.random.uniform(r_ovy, (), minval=-vy_hi, maxval=vy_hi)
            vyaw_o = jax.random.uniform(r_oyaw, (), minval=-yaw_hi, maxval=yaw_hi)
            norm_xy = jnp.hypot(vx_o, vy_o)
            vx_bump = jax.random.uniform(r_obump, (), minval=vx_lo_fwd, maxval=vx_hi_fwd)
            vx_o = jnp.where(norm_xy < 0.25, vx_bump, vx_o)
            cmd_omni = jnp.array([vx_o, vy_o, vyaw_o], dtype=jnp.float32)

            cmd = jnp.where(is_fwd, cmd_fwd, cmd_omni)
            return jnp.where(is_stand, jnp.zeros(3, dtype=jnp.float32), cmd)

        r1, r2, r3, r4 = jax.random.split(rng, 4)
        vx = jax.random.uniform(r1, (), minval=rcfg.cmd_vx_min, maxval=rcfg.cmd_vx_max)
        vy = jax.random.uniform(r2, (), minval=-rcfg.cmd_vy_max, maxval=rcfg.cmd_vy_max)
        vyaw = jax.random.uniform(r3, (), minval=-rcfg.cmd_yaw_max, maxval=rcfg.cmd_yaw_max)
        is_stand = jax.random.uniform(r4, ()) < rcfg.stand_prob
        cmd = jnp.array([vx, vy, vyaw], dtype=jnp.float32)
        return jnp.where(is_stand, jnp.zeros(3, dtype=jnp.float32), cmd)

    def build_single_obs(
        d: mjx.Data,
        cmd: jax.Array,
        last_action: jax.Array,
        step_count: jax.Array,
        rng_noise: jax.Array,
    ) -> jax.Array:
        n1, n2, n3, n4 = jax.random.split(rng_noise, 4)
        ns = float(rcfg.obs_noise_scale)
        omega = (d.qvel[3:6] + ns * 0.05 * jax.random.normal(n1, (3,))) * ANG_VEL_SCALE
        proj_g = projected_gravity(d.qpos[3:7]) + ns * 0.02 * jax.random.normal(n2, (3,))
        cmd_scaled = cmd * cmd_scale_j
        q_rel = (d.qpos[7:19] - default_dof_j + ns * 0.01 * jax.random.normal(n3, (12,))) * DOF_POS_SCALE
        dq_scaled = (d.qvel[6:18] + ns * 0.15 * jax.random.normal(n4, (12,))) * DOF_VEL_SCALE
        phase = (step_count.astype(jnp.float32) * control_dt) / CYCLE_TIME
        sin_p = jnp.sin(2.0 * math.pi * phase)
        cos_p = jnp.cos(2.0 * math.pi * phase)
        obs = jnp.concatenate(
            [omega, proj_g, cmd_scaled, q_rel, dq_scaled, last_action, jnp.array([sin_p, cos_p], dtype=jnp.float32)]
        )
        obs = jnp.where(jnp.isfinite(obs), obs, 0.0)
        return jnp.clip(obs, -CLIP_OBS, CLIP_OBS)

    class EnvState(NamedTuple):
        mjx_data: mjx.Data
        hist_obs: jax.Array         # (FRAME_STACK, SINGLE_OBS_DIM)
        last_action: jax.Array      # (12,)
        cmd: jax.Array              # (3,)
        step_count: jax.Array       # () int32
        prev_lfoot: jax.Array       # (3,)
        prev_rfoot: jax.Array       # (3,)
        prev_lfoot_fwd: jax.Array   # (2,)
        prev_rfoot_fwd: jax.Array   # (2,)
        push_force: jax.Array       # (3,)
        push_steps_left: jax.Array  # () int32
        action_delay: jax.Array     # () int32 (0 or 1 control step)
        kp_scale: jax.Array         # () float32
        down_force_n: jax.Array     # () float32 (<= 0.0, world Z load)
        ep_return: jax.Array        # () float32
        rng: jax.Array

    def reset_single(m: mjx.Model, rng: jax.Array) -> tuple[EnvState, jax.Array]:
        rng, r_z, r_q, r_dq, r_cmd, r_obs = jax.random.split(rng, 6)
        if use_action_delay:
            rng, r_del = jax.random.split(rng)
            action_delay = (jax.random.uniform(r_del, ()) < rcfg.action_delay_prob).astype(jnp.int32)
        else:
            action_delay = jnp.int32(0)
        if use_kp_rand:
            rng, r_kp = jax.random.split(rng)
            kp_scale = jax.random.uniform(
                r_kp, (), minval=1.0 - rcfg.kp_rand_range, maxval=1.0 + rcfg.kp_rand_range
            ).astype(jnp.float32)
        else:
            kp_scale = jnp.float32(1.0)
        if use_down_force:
            rng, r_df = jax.random.split(rng)
            down_force_n = jax.random.uniform(
                r_df, (), minval=-rcfg.ext_down_force_max_n, maxval=0.0
            ).astype(jnp.float32)
        else:
            down_force_n = jnp.float32(0.0)

        init_z = jax.random.uniform(r_z, (), minval=rcfg.init_z_min, maxval=rcfg.init_z_max)
        qpos = mjx_data_template.qpos.at[2].set(init_z)
        q_noise = jax.random.uniform(r_q, (12,), minval=-rcfg.init_q_noise, maxval=rcfg.init_q_noise)
        qpos = qpos.at[7:19].set(default_dof_j + q_noise)
        qvel = jnp.zeros_like(mjx_data_template.qvel)
        qvel = qvel.at[6:18].set(jax.random.uniform(r_dq, (12,), minval=-0.05, maxval=0.05))
        d = mjx_data_template.replace(
            qpos=qpos,
            qvel=qvel,
            ctrl=jnp.zeros_like(mjx_data_template.ctrl),
            xfrc_applied=jnp.zeros_like(mjx_data_template.xfrc_applied),
        )
        d = mjx.forward(m, d)
        cmd = sample_command(r_cmd)
        last_action = jnp.zeros(ACTION_DIM, dtype=jnp.float32)
        step_count = jnp.int32(0)
        single = build_single_obs(d, cmd, last_action, step_count, r_obs)
        # Match PolicyRunner._reset_sim_state + first _infer_action: [0, 0, obs_0]
        hist = jnp.zeros((FRAME_STACK, SINGLE_OBS_DIM), dtype=jnp.float32).at[-1].set(single)
        lf = foot_sole_world(d, lfoot_bid)
        rf = foot_sole_world(d, rfoot_bid)
        lf_fwd = foot_fwd_xy(d, lfoot_bid)
        rf_fwd = foot_fwd_xy(d, rfoot_bid)
        st = EnvState(
            mjx_data=d,
            hist_obs=hist,
            last_action=last_action,
            cmd=cmd,
            step_count=step_count,
            prev_lfoot=lf,
            prev_rfoot=rf,
            prev_lfoot_fwd=lf_fwd,
            prev_rfoot_fwd=rf_fwd,
            push_force=jnp.zeros(3, dtype=jnp.float32),
            push_steps_left=jnp.int32(0),
            action_delay=action_delay,
            kp_scale=kp_scale,
            down_force_n=down_force_n,
            ep_return=jnp.float32(0.0),
            rng=rng,
        )
        return st, hist.reshape(-1)

    def step_single(
        m: mjx.Model, st: EnvState, raw_action: jax.Array
    ) -> tuple[EnvState, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        rng, r_push_ang, r_push_mag, r_obs, r_rst = jax.random.split(st.rng, 5)
        action = jnp.clip(raw_action, -CLIP_ACTIONS, CLIP_ACTIONS)
        applied_action = jnp.where(st.action_delay > 0, st.last_action, action) if use_action_delay else action
        target_q = applied_action * ACTION_SCALE + default_dof_j
        eff_kps = kps_j * st.kp_scale if use_kp_rand else kps_j

        # Periodic random horizontal push impulses for push-recovery robustness
        next_step = st.step_count + 1
        trigger_push = (
            (rcfg.push_force_max_n > 1.0)
            & (next_step > push_min_step)
            & ((next_step % rcfg.push_interval_steps) == 0)
        )
        p_ang = jax.random.uniform(r_push_ang, (), minval=0.0, maxval=2.0 * math.pi)
        p_mag = jax.random.uniform(r_push_mag, (), minval=0.25 * rcfg.push_force_max_n, maxval=rcfg.push_force_max_n)
        new_push_vec = jnp.array([p_mag * jnp.cos(p_ang), p_mag * jnp.sin(p_ang), 0.0], dtype=jnp.float32)

        push_force = jnp.where(trigger_push, new_push_vec, st.push_force)
        push_left = jnp.where(trigger_push, jnp.int32(rcfg.push_duration_steps), jnp.maximum(st.push_steps_left - 1, 0))
        active_push = jnp.where(push_left > 0, push_force, jnp.zeros(3, dtype=jnp.float32))
        xfrc = jnp.zeros_like(st.mjx_data.xfrc_applied).at[pelvis_bid, :3].set(active_push)
        if use_down_force:
            xfrc = xfrc.at[payload_bid, 2].add(st.down_force_n)

        def substep_fn(d_cur: mjx.Data, _: None) -> tuple[mjx.Data, jax.Array]:
            q_low = d_cur.qpos[7:19]
            dq_low = d_cur.qvel[6:18]
            tau_low = (target_q - q_low) * eff_kps - dq_low * kds_j
            q_up = d_cur.qpos[19:36]
            dq_up = d_cur.qvel[18:35]
            tau_up = -q_up * L7_UPPER_KP - dq_up * L7_UPPER_KD
            tau = jnp.clip(jnp.concatenate([tau_low, tau_up]), ctrl_lo, ctrl_hi)
            d_next = mjx.step(m, d_cur.replace(ctrl=tau, xfrc_applied=xfrc))
            return d_next, tau[:12]

        d_next, taus = jax.lax.scan(substep_fn, st.mjx_data, None, length=DECIMATION)
        is_finite = jnp.all(jnp.isfinite(d_next.qpos)) & jnp.all(jnp.isfinite(d_next.qvel))

        # --- Physical telemetry & reward terms ---
        pelvis_z = d_next.qpos[2]
        proj_g = projected_gravity(d_next.qpos[3:7])
        R_pelvis = d_next.xmat[pelvis_bid].reshape(3, 3)
        fwd_xy = R_pelvis[:2, 0]
        fwd_xy = fwd_xy / (jnp.linalg.norm(fwd_xy) + 1e-6)
        left_xy = jnp.array([-fwd_xy[1], fwd_xy[0]], dtype=jnp.float32)
        v_fwd = jnp.dot(d_next.qvel[:2], fwd_xy)
        v_lat = jnp.dot(d_next.qvel[:2], left_xy)
        v_z = d_next.qvel[2]
        omega_body = d_next.qvel[3:6]

        lfoot = foot_sole_world(d_next, lfoot_bid)
        rfoot = foot_sole_world(d_next, rfoot_bid)
        lfoot_min_z = foot_min_corner_z(d_next, lfoot_bid)
        rfoot_min_z = foot_min_corner_z(d_next, rfoot_bid)
        lfoot_fwd = foot_fwd_xy(d_next, lfoot_bid)
        rfoot_fwd = foot_fwd_xy(d_next, rfoot_bid)
        v_lfoot_xy = (lfoot[:2] - st.prev_lfoot[:2]) / control_dt
        v_rfoot_xy = (rfoot[:2] - st.prev_rfoot[:2]) / control_dt
        l_contact = (lfoot[2] < 0.018).astype(jnp.float32)
        r_contact = (rfoot[2] < 0.018).astype(jnp.float32)
        l_slip_c = (lfoot_min_z < 0.012).astype(jnp.float32)
        r_slip_c = (rfoot_min_z < 0.012).astype(jnp.float32)

        # 1) Velocity tracking (heading frame) + directional progress gradient (breaks standstill local optimum)
        is_moving = (jnp.linalg.norm(st.cmd) > 0.08).astype(jnp.float32)
        lin_err2 = (v_fwd - st.cmd[0]) ** 2 + (v_lat - st.cmd[1]) ** 2
        r_lin_vel = rcfg.w_lin_vel * jnp.exp(-lin_err2 / rcfg.lin_vel_sigma)
        cmd_xy_norm = jnp.sqrt(st.cmd[0] ** 2 + st.cmd[1] ** 2 + 1e-6)
        v_proj = (v_fwd * st.cmd[0] + v_lat * st.cmd[1]) / cmd_xy_norm
        r_vel_prog = rcfg.w_vel_progress * is_moving * jnp.clip(v_proj / jnp.maximum(cmd_xy_norm, 0.25), -0.3, 1.0)
        r_still = (
            rcfg.w_standstill
            * is_moving
            * (cmd_xy_norm > 0.20).astype(jnp.float32)
            * jnp.maximum(0.0, 1.0 - jnp.maximum(v_proj, 0.0) / 0.25)
        )
        ang_err2 = (omega_body[2] - st.cmd[2]) ** 2
        r_ang_vel = rcfg.w_ang_vel * jnp.exp(-ang_err2 / rcfg.ang_vel_sigma)
        is_straight = (jnp.abs(st.cmd[2]) < 0.05).astype(jnp.float32)
        r_yaw_straight = rcfg.w_yaw_straight * is_straight * (omega_body[2] ** 2)

        # 2) Uprightness & base height
        tilt_xy2 = proj_g[0] ** 2 + proj_g[1] ** 2
        r_upright = rcfg.w_upright * jnp.exp(-tilt_xy2 / 0.08)
        r_height = rcfg.w_base_height * jnp.exp(-((pelvis_z - rcfg.target_height) ** 2) / 0.025)

        # 3) Periodic gait phase & dense swing foot clearance (zero free points for double-stance standing)
        phase = (next_step.astype(jnp.float32) * control_dt) / CYCLE_TIME
        sin_p = jnp.sin(2.0 * math.pi * phase)
        l_swing = (sin_p > 0.22).astype(jnp.float32)
        r_swing = (sin_p < -0.22).astype(jnp.float32)
        single_support_match = l_swing * (1.0 - l_contact) * r_contact + r_swing * (1.0 - r_contact) * l_contact
        double_stance_during_swing = (l_swing + r_swing) * l_contact * r_contact
        gait_walk = single_support_match - 0.45 * double_stance_during_swing
        gait_stand = 0.5 * (l_contact + r_contact)
        r_gait = rcfg.w_gait_phase * (is_moving * gait_walk + (1.0 - is_moving) * gait_stand)

        # Dense linear-to-target foot lift reward (strong gradient right from z=0, unlike narrow Gaussian)
        th = jnp.maximum(rcfg.target_foot_height, 0.03)
        l_lift_ratio = jnp.clip(lfoot[2] / th, 0.0, 1.0) * (1.0 - 0.5 * jnp.clip((lfoot[2] - th) / th, 0.0, 1.0))
        r_lift_ratio = jnp.clip(rfoot[2] / th, 0.0, 1.0) * (1.0 - 0.5 * jnp.clip((rfoot[2] - th) / th, 0.0, 1.0))
        r_clearance = rcfg.w_foot_clearance * is_moving * (l_swing * l_lift_ratio + r_swing * r_lift_ratio)

        # 4) Foot slip (L1 + L2 + sole yaw-twist using 4-corner sole contact) & feet spacing
        l_v2 = jnp.sum(v_lfoot_xy ** 2)
        r_v2 = jnp.sum(v_rfoot_xy ** 2)
        l_v = jnp.sqrt(l_v2 + 1e-8)
        r_v = jnp.sqrt(r_v2 + 1e-8)
        slip_speed = l_slip_c * l_v + r_slip_c * r_v
        l_twist = jnp.sqrt(jnp.sum((lfoot_fwd - st.prev_lfoot_fwd) ** 2) + 1e-8) / control_dt
        r_twist = jnp.sqrt(jnp.sum((rfoot_fwd - st.prev_rfoot_fwd) ** 2) + 1e-8) / control_dt
        r_slip = (
            rcfg.w_foot_slip * (l_slip_c * l_v2 + r_slip_c * r_v2)
            + rcfg.w_foot_slip_l1 * (l_slip_c * l_v + r_slip_c * r_v)
            + rcfg.w_foot_twist * (l_slip_c * l_twist + r_slip_c * r_twist)
        )
        feet_dist = jnp.linalg.norm(lfoot[:2] - rfoot[:2])
        too_close = jnp.maximum(rcfg.min_feet_dist - feet_dist, 0.0)
        too_far = jnp.maximum(feet_dist - rcfg.max_feet_dist, 0.0)
        r_feet_dist = rcfg.w_feet_distance * jnp.exp(-((too_close + too_far) ** 2) / 0.01)

        # 5) Posture, smoothness & energy regularization
        q_low = d_next.qpos[7:19]
        dq_low = d_next.qvel[6:18]
        r_default_pos = rcfg.w_default_pos * jnp.sum((q_low - default_dof_j) ** 2)
        # Penalize excessive hip roll & yaw specifically (indices 0,1,6,7)
        hip_ry = jnp.array([q_low[0], q_low[1], q_low[6], q_low[7]])
        r_hip_ry = rcfg.w_hip_roll_yaw * jnp.sum(hip_ry ** 2)
        r_ang_xy = rcfg.w_ang_vel_xy * (omega_body[0] ** 2 + omega_body[1] ** 2)
        r_vz = rcfg.w_lin_vel_z * (v_z ** 2)
        act_diff2 = jnp.sum((action - st.last_action) ** 2)
        r_act_rate = rcfg.w_action_rate * act_diff2
        tau_mean_sq = jnp.mean(jnp.sum((taus / tau_scale_norm) ** 2, axis=-1))
        r_torque = rcfg.w_torque * tau_mean_sq
        r_dof_vel = rcfg.w_dof_vel * jnp.sum(dq_low ** 2)

        # Early termination on fall or NaN
        fell = (~is_finite) | (pelvis_z < 0.52) | (proj_g[2] > -0.55)
        timeout = next_step >= max_ep_steps
        done = fell | timeout

        r_term = jnp.where(fell, rcfg.w_termination, 0.0)
        reward = (
            rcfg.w_alive
            + r_lin_vel
            + r_vel_prog
            + r_still
            + r_ang_vel
            + r_yaw_straight
            + r_upright
            + r_height
            + r_gait
            + r_clearance
            + r_slip
            + r_feet_dist
            + r_default_pos
            + r_hip_ry
            + r_ang_xy
            + r_vz
            + r_act_rate
            + r_torque
            + r_dof_vel
            + r_term
        )
        reward = jnp.where(is_finite, reward, rcfg.w_termination)

        # Next observation (matches PolicyRunner FIFO delay queue: obs sees applied_action, state stores raw action)
        single_obs = build_single_obs(d_next, st.cmd, applied_action, next_step, r_obs)
        next_hist = jnp.concatenate([st.hist_obs[1:], single_obs[None, :]], axis=0)
        ep_ret_next = st.ep_return + reward

        next_st = EnvState(
            mjx_data=d_next,
            hist_obs=next_hist,
            last_action=action,
            cmd=st.cmd,
            step_count=next_step,
            prev_lfoot=lfoot,
            prev_rfoot=rfoot,
            prev_lfoot_fwd=lfoot_fwd,
            prev_rfoot_fwd=rfoot_fwd,
            push_force=push_force,
            push_steps_left=push_left,
            action_delay=st.action_delay,
            kp_scale=st.kp_scale,
            down_force_n=st.down_force_n,
            ep_return=ep_ret_next,
            rng=rng,
        )

        # Auto-reset terminated envs
        rst_st, rst_obs = reset_single(m, r_rst)
        final_st = jax.tree.map(lambda a, b: jnp.where(done, a, b), rst_st, next_st)
        final_obs = jnp.where(done, rst_obs, next_hist.reshape(-1))

        metrics = {
            "reward": reward,
            "r_alive": jnp.float32(rcfg.w_alive),
            "r_lin_vel": r_lin_vel,
            "r_vel_prog": r_vel_prog,
            "r_still": r_still,
            "r_ang_vel": r_ang_vel,
            "r_upright": r_upright,
            "r_height": r_height,
            "r_gait": r_gait + r_clearance,
            "r_reg": r_default_pos + r_hip_ry + r_act_rate + r_torque + r_slip,
            "pelvis_z": jnp.where(is_finite, pelvis_z, 0.0),
            "tilt_deg": jnp.where(is_finite, jnp.degrees(jnp.arccos(jnp.clip(-proj_g[2], -1.0, 1.0))), 90.0),
            "vel_err": jnp.where(is_finite, jnp.sqrt(lin_err2 + 1e-8), 2.0),
            "joint_err_rad": jnp.where(is_finite, jnp.sqrt(jnp.mean((q_low - default_dof_j) ** 2) + 1e-8), 0.0),
            "v_fwd": jnp.where(is_finite, v_fwd, 0.0),
            "foot_h_max": jnp.where(is_finite, jnp.maximum(lfoot[2], rfoot[2]), 0.0),
            "slip_mps": jnp.where(is_finite, slip_speed, 0.0),
            "torque_rms": jnp.where(is_finite, jnp.sqrt(jnp.mean(taus ** 2) + 1e-8), 0.0),
            "tau_norm_sq": jnp.where(is_finite, tau_mean_sq, 0.0),
            "fell": fell.astype(jnp.float32),
            "done": done.astype(jnp.float32),
            "ep_len_done": jnp.where(done, next_step.astype(jnp.float32), 0.0),
            "ep_ret_done": jnp.where(done, ep_ret_next, 0.0),
        }
        return final_st, final_obs, reward, fell.astype(jnp.float32), done.astype(jnp.float32), metrics

    if use_friction_dr:
        vec_reset = jax.jit(jax.vmap(reset_single, in_axes=(model_in_axes, 0)))
        vec_step = jax.jit(jax.vmap(step_single, in_axes=(model_in_axes, 0, 0)))
        mjx_model_active = mjx_model_batch
    else:
        vec_reset = jax.jit(jax.vmap(reset_single, in_axes=(None, 0)))
        vec_step = jax.jit(jax.vmap(step_single, in_axes=(None, 0, 0)))
        mjx_model_active = mjx_model

    # --- Pure-JAX Actor-Critic Network ---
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
            "actor": init_mlp(k_a, [OBS_DIM, 256, 256, 128, ACTION_DIM], out_scale=0.01),
            "critic": init_mlp(k_c, [OBS_DIM, 256, 256, 128, 1], out_scale=1.0),
            "log_std": jnp.full((ACTION_DIM,), -0.5, dtype=jnp.float32),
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

    def normalize_obs(obs: jax.Array, mean: jax.Array, var: jax.Array) -> jax.Array:
        return jnp.clip((obs - mean) / jnp.sqrt(jnp.maximum(var, 0.0) + 1e-6), -10.0, 10.0)

    def update_rms(mean: jax.Array, var: jax.Array, count: jax.Array, batch: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        flat = batch.reshape(-1, OBS_DIM)
        b_mean = jnp.mean(flat, axis=0)
        b_var = jnp.var(flat, axis=0)
        b_count = jnp.float32(flat.shape[0])
        delta = b_mean - mean
        tot = count + b_count
        new_mean = mean + delta * (b_count / tot)
        m_a = var * count
        m_b = b_var * b_count
        m2 = m_a + m_b + (delta ** 2) * count * b_count / tot
        new_var = m2 / tot
        return new_mean, new_var, tot

    # Optimizer with explicit learning-rate scaling for adaptive KL scheduling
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
            next_st, next_obs, rew, fell, done, info = vec_step(m_active, st, act)
            return (next_st, next_obs, k), (cur_obs, act, logp, val, rew, fell, done, info)

        (final_st, final_obs, final_rng), traj = jax.lax.scan(
            step_fn, (env_state, obs, rng), None, length=args.rollout_steps
        )
        # Bootstrap last value for GAE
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
        rng: jax.Array,
    ):
        obs_b, act_b, logp_b, val_b, rew_b, fell_b, done_b, _ = traj
        # Generalized Advantage Estimation (GAE): cut value bootstrap on fall, keep on timeout
        gamma = 0.99
        gae_lambda = 0.95
        rew_scaled_b = rew_b * 0.05

        def gae_step(carry, inp):
            gae, next_v = carry
            rew, val, fell, done = inp
            # If fell: no bootstrap; if timeout (done & ~fell): keep value estimate
            next_non_term = 1.0 - fell
            delta = rew + gamma * next_v * next_non_term - val
            gae = delta + gamma * gae_lambda * (1.0 - done) * gae
            return (gae, val), gae

        _, adv_rev = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(last_val), last_val),
            (rew_scaled_b[::-1], val_b[::-1], fell_b[::-1], done_b[::-1]),
        )
        adv_b = adv_rev[::-1]
        ret_b = adv_b + val_b

        # Flatten (T, N, ...) -> (T*N, ...)
        n_total = obs_b.shape[0] * obs_b.shape[1]
        flat_obs = normalize_obs(obs_b.reshape(n_total, OBS_DIM), obs_mean, obs_var)
        flat_act = act_b.reshape(n_total, ACTION_DIM)
        flat_logp = logp_b.reshape(n_total)
        flat_adv = adv_b.reshape(n_total)
        flat_adv = (flat_adv - jnp.mean(flat_adv)) / (jnp.std(flat_adv) + 1e-8)
        flat_ret = ret_b.reshape(n_total)

        mb_size = max(1, n_total // max(1, args.num_minibatches))

        def loss_fn(p, mb_obs, mb_act, mb_old_logp, mb_adv, mb_ret):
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
                )
                # Clip actor+log_std and critic independently so critic scale never squashes policy updates
                actor_g = _clip_tree_norm({"actor": grads["actor"], "log_std": grads["log_std"]}, 1.0)
                critic_g = _clip_tree_norm(grads["critic"], 1.0)
                grads = {"actor": actor_g["actor"], "log_std": actor_g["log_std"], "critic": critic_g}
                updates, os2 = optimizer.update(grads, os2, p2)
                updates = jax.tree.map(lambda u: -lr * u, updates)
                p2 = optax.apply_updates(p2, updates)
                return (p2, os2), (loss, *aux)

            (p, os_cur), stats = jax.lax.scan(mb_step, (p, os_cur), idx_batches)
            return (p, os_cur, k), stats

        (params, opt_state, rng), all_stats = jax.lax.scan(epoch_step, (params, opt_state, rng), None, length=args.epochs)
        mean_stats = jax.tree.map(jnp.mean, all_stats)
        return params, opt_state, rng, mean_stats

    # Initialize vectorized environments
    print(f"[Init] Spawning {args.num_envs} parallel MJX L7 environments (task={args.task})...", flush=True)
    t_compile0 = time.perf_counter()
    env_keys = jax.random.split(r_env, args.num_envs)
    env_state, obs = vec_reset(mjx_model_active, env_keys)
    obs_mean, obs_var, obs_count = update_rms(obs_mean, obs_var, obs_count, obs)
    # Warm-up JIT compilation on first iteration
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
        f"{'Tilt°':>5s} | {'Z(m)':>5s} | {'VelErr':>6s} | {'FootH':>5s} | {'Slip':>5s} | {'TauRMS':>6s} | {'KL':>7s} | {'LR':>8s}",
        flush=True,
    )
    print("-" * 118, flush=True)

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
        params, opt_state, rng, stats = ppo_update(
            params, opt_state, obs_mean, obs_var, traj, last_val, jnp.float32(cur_lr), rng
        )
        obs_mean, obs_var, obs_count = update_rms(obs_mean, obs_var, obs_count, traj[0])
        jax.block_until_ready(params)
        dt_it = max(time.perf_counter() - t_it0, 1e-6)

        if it == 1:
            compile_s = time.perf_counter() - t_compile0
            print(f"[JIT] Compiled & completed iter 1 in {compile_s:.1f}s (subsequent iters run at full GPU speed)", flush=True)

        steps_this_iter = args.num_envs * args.rollout_steps
        total_env_steps += steps_this_iter
        fps = steps_this_iter / dt_it

        # Adaptive KL learning-rate schedule
        loss_val, pg_loss, v_loss, entropy, approx_kl = [float(x) for x in stats]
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
            "lin_vel": round(float(jnp.mean(info["r_lin_vel"])), 3),
            "vel_prog": round(float(jnp.mean(info["r_vel_prog"])), 3),
            "still": round(float(jnp.mean(info["r_still"])), 3),
            "upright": round(float(jnp.mean(info["r_upright"])), 3),
            "height": round(float(jnp.mean(info["r_height"])), 3),
            "gait": round(float(jnp.mean(info["r_gait"])), 3),
            "reg": round(float(jnp.mean(info["r_reg"])), 3),
        }
        row = {
            "iter": it,
            "max_iterations": int(args.iterations),
            "env_steps": total_env_steps,
            "fps": round(fps, 1),
            "ep_len": round(ep_len, 1),
            "ep_ret": round(ep_ret, 2),
            "step_reward": round(float(jnp.mean(info["reward"])), 3),
            "reward_terms": reward_terms,
            "r_lin_vel": reward_terms["lin_vel"],
            "r_vel_prog": reward_terms["vel_prog"],
            "r_still": reward_terms["still"],
            "r_upright": reward_terms["upright"],
            "r_height": reward_terms["height"],
            "r_gait": reward_terms["gait"],
            "r_reg": reward_terms["reg"],
            "pelvis_z": round(float(jnp.mean(info["pelvis_z"])), 3),
            "tilt_deg": round(float(jnp.mean(info["tilt_deg"])), 2),
            "vel_err": round(float(jnp.mean(info["vel_err"])), 3),
            "joint_err_rad": round(float(jnp.mean(info["joint_err_rad"])), 4),
            "v_fwd": round(float(jnp.mean(info["v_fwd"])), 3),
            "foot_h_max": round(float(jnp.mean(info["foot_h_max"])), 3),
            "slip_mps": round(float(jnp.mean(info["slip_mps"])), 3),
            "torque_rms": round(float(jnp.mean(info["torque_rms"])), 2),
            "fall_rate": round(float(jnp.mean(info["fell"])), 4),
            "approx_kl": round(approx_kl, 5),
            "entropy": round(entropy, 3),
            "lr": cur_lr,
        }
        history.append(row)

        # Track best stable tracking checkpoint (guards against late PPO oscillation)
        if it >= max(10, args.iterations // 5) or it == args.iterations:
            surv_factor = min(1.0, ep_len / max(150.0, 0.70 * max_ep_steps))
            raw_track = (
                reward_terms["lin_vel"]
                + float(jnp.mean(info["r_vel_prog"]))
                + float(jnp.mean(info["r_still"]))
                + float(jnp.mean(info["r_ang_vel"]))
                + reward_terms["upright"]
                + reward_terms["height"]
                + reward_terms["gait"]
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
                f"{row['tilt_deg']:5.1f} | {row['pelvis_z']:5.3f} | {row['vel_err']:6.3f} | "
                f"{row['foot_h_max']:5.3f} | {row['slip_mps']:5.3f} | {row['torque_rms']:6.1f} | {approx_kl:7.5f} | {cur_lr:8.2e}",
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
        export_params = {
            "actor": [(jnp.asarray(w), jnp.asarray(b)) for (w, b) in actor_weights],
            "critic": params["critic"],
            "log_std": params["log_std"],
        }
        print(
            f"[Best] Selecting best tracking checkpoint from iter {best_iter}/{args.iterations} (score={best_score:.3f})",
            flush=True,
        )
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

    policy_id = args.policy_id or f"l7_{args.task}_v1"
    policy_name = args.policy_name or f"RobotEra L7 自训 System-0 ({'真重力抗推站立' if args.task == 'stand' else '真重力全向行走'})"
    meta = build_policy_meta(
        policy_id=policy_id,
        name=policy_name,
        task=args.task,
        extra={
            "train_task": args.task,
            "train_iterations": int(args.iterations),
            "best_checkpoint_iter": int(best_iter),
            "train_num_envs": int(args.num_envs),
            "train_total_steps": int(total_env_steps),
            "train_elapsed_sec": round(total_time, 1),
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
                "elapsed_sec": round(total_time, 1),
                "reward_config": rcfg.to_dict(),
                "history": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print(f"[Done] Training completed in {total_time:.1f}s ({total_env_steps:,} env steps)")
    print(f"[ONNX] Saved {onnx_path} (JAX vs ONNXRuntime max_diff = {max_diff:.2e})")
    print(f"[Meta] Saved {meta_path}")
    print(f"[Logs] Saved {metrics_path}")
    print("=" * 72)
    return {"onnx_path": str(onnx_path), "meta_path": str(meta_path), "max_diff": max_diff, "final": history[-1] if history else {}}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Robotera L7 MJX PPO Trainer & ONNX Exporter")
    p.add_argument("--xml", type=str, default=str(THIS_DIR / "assets" / "l7_mjx.xml"), help="Path to l7_mjx.xml")
    p.add_argument("--task", type=str, choices=("stand", "walk"), default="stand", help="Training task")
    p.add_argument("--num-envs", type=int, default=2048, help="Parallel GPU MJX environments")
    p.add_argument("--iterations", type=int, default=120, help="Number of PPO iterations")
    p.add_argument("--rollout-steps", type=int, default=24, help="Control steps per env per iteration")
    p.add_argument("--episode-steps", type=int, default=500, help="Max control steps per episode (500 = 10s)")
    p.add_argument("--epochs", type=int, default=4, help="PPO epochs per iteration")
    p.add_argument("--num-minibatches", type=int, default=8, help="Minibatches per epoch")
    p.add_argument("--lr", type=float, default=3e-4, help="Initial Adam learning rate")
    p.add_argument("--ent-coef", type=float, default=0.0015, help="Entropy bonus coefficient")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--log-every", type=int, default=5, help="Log every N iterations")
    p.add_argument("--reward-config", type=str, default="", help="Optional JSON reward config override (LLM-Eureka)")
    p.add_argument("--policy-id", type=str, default="", help="Exported policy_id")
    p.add_argument("--policy-name", type=str, default="", help="Human-readable policy name")
    p.add_argument("--out-dir", type=str, default=str(THIS_DIR / "outputs" / "l7_stand_v1"), help="Output bundle dir")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
