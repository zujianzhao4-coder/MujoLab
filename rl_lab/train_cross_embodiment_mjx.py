#!/usr/bin/env python3
"""Cross-Embodiment Pure-JAX MuJoCo MJX PPO Trainer & ONNX Exporter.

Supports distinct morphologies aligned 1:1 with ``studio.policy.runner.PolicyRunner``
(``obs_adapter="unitree_rl_gym"``, ``frame_stack=3``, ``single_obs_dim=47``):
  - ``unitree_go2`` (12-DoF Quadruped, ``<motor>`` explicit PD torque law, diagonal trot)
  - ``unitree_g1``  (Compact Humanoid, ``<position kp="500" dampratio="1">`` native PD
    with 17-DoF upper-body posture hold aligned to ``PolicyRunner._upper_act_idx``)

Can generate self-contained, mesh-free MJX XMLs directly from the Menagerie XMLs via
``--dump-xml`` so Colab GPU workers never require large ``.stl``/``.obj`` assets.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, fields as dataclass_fields, is_dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ==============================================================================
# Embodiment Contract Registry (mirrors studio/policy/runner.py 1:1)
# ==============================================================================
@dataclass(frozen=True)
class EmbodimentSpec:
    model_id: str
    policy_id_default: str
    display_name: str
    gait_type: str  # "quadruped_trot" | "biped_walk"
    source_xml_rel: str
    mjx_collision_xml_rel: str
    base_body: str
    payload_body: str
    left_foot_body: str
    right_foot_body: str
    joint_names: tuple[str, ...]
    default_dof_pos: tuple[float, ...]
    kps: tuple[float, ...]
    kds: tuple[float, ...]
    position_mode: bool
    action_scale: float | tuple[float, ...]
    tau_limit: float
    sim_dt: float
    decimation: int
    cycle_time: float
    fall_min_z: float
    target_height: float
    target_foot_height: float
    init_z_min: float
    init_z_max: float
    cmd_default: tuple[float, float, float]
    cmd_vx_min: float
    cmd_vx_max: float
    cmd_vy_max: float
    cmd_yaw_max: float
    stand_prob: float
    # Foot contact geometry (for reward shaping & slip metrics)
    foot_geom_names: tuple[str, ...]
    foot_radius: float
    biped_foot_corners_local: tuple[tuple[float, float, float], ...]
    min_feet_dist: float
    max_feet_dist: float
    # Domain randomization & disturbances
    friction_min: float
    friction_max: float
    payload_force_max_n: float
    push_force_max_n: float
    push_interval_steps: int
    push_duration_steps: int
    kp_rand_range: float
    action_delay_prob: float
    obs_noise_scale: float
    # Reward weights
    w_alive: float
    w_lin_vel: float
    lin_vel_sigma: float
    w_vel_progress: float
    w_standstill: float
    w_ang_vel: float
    ang_vel_sigma: float
    w_yaw_straight: float
    w_upright: float
    w_base_height: float
    height_sigma: float
    w_gait_phase: float
    w_foot_clearance: float
    w_foot_slip: float
    w_foot_slip_l1: float
    w_feet_distance: float
    w_default_pos: float
    w_hip_roll_yaw: float
    w_ang_vel_xy: float
    w_lin_vel_z: float
    w_action_rate: float
    w_torque: float
    w_dof_vel: float
    w_termination: float
    default_iterations: int
    init_log_std: float = -0.5


FRAME_STACK: int = 3
ANG_VEL_SCALE: float = 0.25
DOF_POS_SCALE: float = 1.0
DOF_VEL_SCALE: float = 0.05
CMD_SCALE: tuple[float, float, float] = (2.0, 2.0, 1.0)
CLIP_OBS: float = 18.0
CLIP_ACTIONS: float = 10.0

EMBODIMENT_SPECS: dict[str, EmbodimentSpec] = {
    "unitree_go2": EmbodimentSpec(
        model_id="unitree_go2",
        policy_id_default="go2_trot_v1",
        display_name="Unitree Go2 12-DoF Quadruped Trot v1 (MJX DR)",
        gait_type="quadruped_trot",
        source_xml_rel="models/menagerie/unitree_go2/go2.xml",
        mjx_collision_xml_rel="models/menagerie/unitree_go2/go2.xml",
        base_body="base",
        payload_body="base",
        left_foot_body="FL_calf",
        right_foot_body="FR_calf",
        joint_names=(
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        ),
        default_dof_pos=(0.0, 0.9, -1.8) * 4,
        kps=(40.0,) * 12,
        kds=(0.5,) * 12,
        position_mode=False,
        action_scale=0.25,
        tau_limit=45.43,
        sim_dt=0.002,
        decimation=10,
        cycle_time=0.50,
        fall_min_z=0.15,
        target_height=0.295,
        target_foot_height=0.06,
        init_z_min=0.285,
        init_z_max=0.315,
        cmd_default=(0.6, 0.0, 0.0),
        cmd_vx_min=0.0,
        cmd_vx_max=0.9,
        cmd_vy_max=0.30,
        cmd_yaw_max=0.65,
        stand_prob=0.08,
        foot_geom_names=("FL", "FR", "RL", "RR"),
        foot_radius=0.022,
        biped_foot_corners_local=(),
        min_feet_dist=0.12,
        max_feet_dist=0.55,
        friction_min=0.22,
        friction_max=1.25,
        payload_force_max_n=39.2,
        push_force_max_n=65.0,
        push_interval_steps=130,
        push_duration_steps=8,
        kp_rand_range=0.15,
        action_delay_prob=0.35,
        obs_noise_scale=1.0,
        w_alive=0.25,
        w_lin_vel=8.0,
        lin_vel_sigma=0.06,
        w_vel_progress=2.0,
        w_standstill=-1.5,
        w_ang_vel=2.0,
        ang_vel_sigma=0.12,
        w_yaw_straight=-0.25,
        w_upright=1.8,
        w_base_height=1.2,
        height_sigma=0.004,
        w_gait_phase=2.4,
        w_foot_clearance=2.2,
        w_foot_slip=-0.50,
        w_foot_slip_l1=-0.25,
        w_feet_distance=0.0,
        w_default_pos=-0.06,
        w_hip_roll_yaw=-0.18,
        w_ang_vel_xy=-0.08,
        w_lin_vel_z=-1.0,
        w_action_rate=-0.025,
        w_torque=-0.03,
        w_dof_vel=-0.0005,
        w_termination=-12.0,
        default_iterations=320,
    ),
    "unitree_g1": EmbodimentSpec(
        model_id="unitree_g1",
        policy_id_default="g1_walk_v1",
        display_name="Unitree G1 Compact Humanoid Walk v1 (MJX DR)",
        gait_type="biped_walk",
        source_xml_rel="models/menagerie/unitree_g1/g1.xml",
        mjx_collision_xml_rel="models/menagerie/unitree_g1/g1_mjx.xml",
        base_body="pelvis",
        payload_body="torso_link",
        left_foot_body="left_ankle_roll_link",
        right_foot_body="right_ankle_roll_link",
        joint_names=(
            "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
            "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
            "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
            "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        ),
        default_dof_pos=(-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2,
        kps=(500.0,) * 12,
        kds=(10.3, 15.8, 5.8, 9.1, 4.9, 4.5) * 2,
        position_mode=True,
        action_scale=(0.18, 0.18, 0.18, 0.18, 0.06, 0.06) * 2,
        tau_limit=139.0,
        sim_dt=0.002,
        decimation=10,
        cycle_time=0.65,
        fall_min_z=0.48,
        target_height=0.76,
        target_foot_height=0.075,
        init_z_min=0.785,
        init_z_max=0.815,
        cmd_default=(0.45, 0.0, 0.0),
        cmd_vx_min=0.0,
        cmd_vx_max=0.7,
        cmd_vy_max=0.25,
        cmd_yaw_max=0.55,
        stand_prob=0.08,
        foot_geom_names=(),
        foot_radius=0.005,
        biped_foot_corners_local=(
            (-0.05, 0.025, -0.03),
            (-0.05, -0.025, -0.03),
            (0.12, 0.03, -0.03),
            (0.12, -0.03, -0.03),
        ),
        min_feet_dist=0.13,
        max_feet_dist=0.42,
        friction_min=0.22,
        friction_max=1.25,
        payload_force_max_n=58.9,
        push_force_max_n=75.0,
        push_interval_steps=135,
        push_duration_steps=8,
        kp_rand_range=0.0,
        action_delay_prob=0.35,
        obs_noise_scale=1.0,
        w_alive=1.0,
        w_lin_vel=8.0,
        lin_vel_sigma=0.06,
        w_vel_progress=2.0,
        w_standstill=-0.8,
        w_ang_vel=2.0,
        ang_vel_sigma=0.12,
        w_yaw_straight=-0.25,
        w_upright=2.4,
        w_base_height=1.2,
        height_sigma=0.012,
        w_gait_phase=1.8,
        w_foot_clearance=1.8,
        w_foot_slip=-0.45,
        w_foot_slip_l1=-0.25,
        w_feet_distance=0.35,
        w_default_pos=-0.06,
        w_hip_roll_yaw=-0.20,
        w_ang_vel_xy=-0.10,
        w_lin_vel_z=-0.50,
        w_action_rate=-0.05,
        w_torque=-0.04,
        w_dof_vel=-0.001,
        w_termination=-20.0,
        default_iterations=360,
        init_log_std=-0.9,
    ),
}


# ==============================================================================
# Self-Contained Mesh-Free MJX XML Builder (exact physics parity with Menagerie)
# ==============================================================================
def _strip_visuals_and_meshes(root: ET.Element) -> None:
    compiler = root.find("compiler")
    if compiler is not None and "meshdir" in compiler.attrib:
        del compiler.attrib["meshdir"]

    asset = root.find("asset")
    if asset is not None:
        for child in list(asset):
            if child.tag in ("mesh", "material", "texture"):
                asset.remove(child)
        if len(asset) == 0:
            root.remove(asset)

    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom":
                cls = child.attrib.get("class", "")
                gtype = child.attrib.get("type", "")
                if cls == "visual" or ("mesh" in child.attrib and cls != "collision") or gtype == "mesh":
                    parent.remove(child)


def _add_floor_plane(worldbody: ET.Element, *, condim: int = 3, priority: int = 2) -> None:
    for g in worldbody.findall("geom"):
        if g.attrib.get("name") == "floor":
            worldbody.remove(g)
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "size": "0 0 0.05",
            "condim": str(condim),
            "priority": str(priority),
            "friction": "0.9 0.005 0.0001",
            "contype": "1",
            "conaffinity": "1",
        },
    )


def build_aligned_mjx_xml(embodiment: str, out_path: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Build a standalone, mesh-free MJX XML whose dynamics match PolicyRunner 1:1."""
    if embodiment not in EMBODIMENT_SPECS:
        raise KeyError(f"Unsupported embodiment: {embodiment}")
    spec = EMBODIMENT_SPECS[embodiment]
    src_xml = repo_root / spec.source_xml_rel
    if not src_xml.is_file():
        raise FileNotFoundError(f"Source XML not found: {src_xml}")

    tree = ET.parse(src_xml)
    root = tree.getroot()
    _strip_visuals_and_meshes(root)

    if embodiment == "unitree_go2":
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.attrib.update(
            {
                "cone": "pyramidal",
                "impratio": "100",
                "iterations": "1",
                "ls_iterations": "5",
                "timestep": str(spec.sim_dt),
            }
        )
        flag = opt.find("flag")
        if flag is None:
            flag = ET.SubElement(opt, "flag")
        flag.attrib["eulerdamp"] = "disable"

        # Strip non-foot/non-base collision geoms for fast MJX GPU contact (6 geoms total vs 24),
        # while keeping exact inertias, joints, motors, and 4 spherical feet.
        for body in root.iter("body"):
            bname = body.attrib.get("name", "")
            for child in list(body):
                if child.tag == "geom" and child.attrib.get("class") == "collision":
                    if bname == "base" and child.attrib.get("type") == "box":
                        child.attrib["contype"] = "2"
                        child.attrib["conaffinity"] = "1"
                    else:
                        body.remove(child)

        # Route all collision geoms to collide with floor only (fast GPU contact, exact floor friction DR)
        for default in root.iter("default"):
            cls = default.attrib.get("class", "")
            g = default.find("geom")
            if g is not None and cls in ("collision", "foot"):
                g.attrib["contype"] = "2"
                g.attrib["conaffinity"] = "1"
            if g is not None and cls == "foot":
                g.attrib["condim"] = "3"
                g.attrib["priority"] = "1"

        for geom in root.iter("geom"):
            cls = geom.attrib.get("class", "")
            if cls in ("collision", "foot"):
                geom.attrib["contype"] = "2"
                geom.attrib["conaffinity"] = "1"
                if cls == "foot":
                    geom.attrib["condim"] = "3"
                    geom.attrib["priority"] = "1"

    elif embodiment == "unitree_g1":
        # Merge primitive body collisions from g1_mjx.xml while preserving exact g1.xml
        # <position kp="500" dampratio="1" inheritrange="1"/> actuators, inertias & 4 foot spheres.
        coll_xml = repo_root / spec.mjx_collision_xml_rel
        if not coll_xml.is_file():
            raise FileNotFoundError(f"G1 MJX collision XML not found: {coll_xml}")
        coll_root = ET.parse(coll_xml).getroot()
        prim_by_body: dict[str, list[ET.Element]] = {}
        for body in coll_root.iter("body"):
            bname = body.attrib.get("name", "")
            prims: list[ET.Element] = []
            for g in body.findall("geom"):
                gname = g.attrib.get("name", "")
                cls = g.attrib.get("class", "")
                if cls == "collision" and "foot" not in gname:
                    ge = copy.deepcopy(g)
                    ge.attrib["contype"] = "2"
                    ge.attrib["conaffinity"] = "1"
                    if "type" not in ge.attrib:
                        ge.attrib["type"] = "capsule"
                    prims.append(ge)
            if prims:
                prim_by_body[bname] = prims

        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.attrib.update(
            {
                "integrator": "implicitfast",
                "iterations": "2",
                "ls_iterations": "5",
                "timestep": str(spec.sim_dt),
            }
        )
        flag = opt.find("flag")
        if flag is None:
            flag = ET.SubElement(opt, "flag")
        flag.attrib["eulerdamp"] = "disable"

        # Strip mesh-based collision geoms; keep exact 4 foot spheres per ankle_roll_link
        # plus pelvis/torso fallback primitives (11 geoms total vs 28) for fast MJX GPU stepping.
        keep_prim_bodies = {"pelvis", "torso_link"}
        for body in root.iter("body"):
            for child in list(body):
                if child.tag == "geom":
                    cls = child.attrib.get("class", "")
                    if cls == "collision":
                        body.remove(child)
                    elif cls == "foot":
                        child.attrib["contype"] = "2"
                        child.attrib["conaffinity"] = "1"
                        child.attrib["condim"] = "3"
                        child.attrib["priority"] = "1"
            bname = body.attrib.get("name", "")
            if bname in keep_prim_bodies:
                for pe in prim_by_body.get(bname, []):
                    body.append(pe)

        # Strip default mesh type from class="collision" so injected primitives compile cleanly
        for default in root.iter("default"):
            if default.attrib.get("class") == "collision":
                g = default.find("geom")
                if g is not None:
                    g.attrib["type"] = "capsule"
                    g.attrib["contype"] = "2"
                    g.attrib["conaffinity"] = "1"
            elif default.attrib.get("class") == "foot":
                g = default.find("geom")
                if g is not None:
                    g.attrib["contype"] = "2"
                    g.attrib["conaffinity"] = "1"
                    g.attrib["condim"] = "3"
                    g.attrib["priority"] = "1"

        # Drop unused sensors (PolicyRunner reads qpos/qvel directly for G1)
        sensor = root.find("sensor")
        if sensor is not None:
            root.remove(sensor)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("XML missing <worldbody>")
    _add_floor_plane(worldbody, condim=3, priority=2)

    # Remove any explicit <contact> pairs so floor priority=2 governs friction DR directly
    contact = root.find("contact")
    if contact is not None:
        root.remove(contact)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=False)
    return out_path


# ==============================================================================
# GPU Telemetry & ONNX Exporter (FP32-verified max abs diff < 1e-5)
# ==============================================================================
def query_gpu_telemetry() -> dict[str, Any]:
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


def export_actor_to_onnx(
    weights: list[tuple[np.ndarray, np.ndarray]],
    obs_mean: np.ndarray,
    obs_var: np.ndarray,
    out_path: Path,
    graph_name: str,
    verify_inputs: np.ndarray | None = None,
    expected_outputs: np.ndarray | None = None,
) -> float:
    """Export Actor MLP + baked RunningMeanStd normalization to opset-14 ONNX."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    obs_dim = int(obs_mean.shape[0])
    act_dim = int(weights[-1][1].shape[0])
    inv_std = (1.0 / np.sqrt(np.maximum(obs_var, 0.0).astype(np.float32) + np.float32(1e-6))).astype(np.float32)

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
        graph_name,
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
# MJX Per-Env Ground Friction DR Helpers
# ==============================================================================
def _find_floor_geom_id(mj_model: Any) -> int:
    import mujoco

    gid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    if gid >= 0:
        return gid
    for g in range(int(mj_model.ngeom)):
        if int(mj_model.geom_bodyid[g]) == 0 and int(mj_model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            return g
    return 0


def _geom_friction_field_key(mjx_model: Any) -> str:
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
# Pure-JAX MJX PPO Training Loop
# ==============================================================================
def run_training(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/content/jax_xla_cache")
    Path(os.environ["JAX_COMPILATION_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    import optax

    spec = EMBODIMENT_SPECS[args.embodiment]
    if args.g1_polish and args.embodiment == "unitree_g1":
        from dataclasses import replace as dc_replace
        spec = dc_replace(
            spec,
            w_lin_vel=10.0,
            lin_vel_sigma=0.035,
            w_vel_progress=0.6,
            w_standstill=-0.4,
            w_foot_slip=-2.0,
            w_foot_slip_l1=-1.2,
            w_gait_phase=3.2,
            w_foot_clearance=3.5,
            target_foot_height=0.070,
            init_log_std=-1.2,
        )
    if args.xml:
        xml_path = Path(args.xml).resolve()
    else:
        xml_path = Path(args.out_dir).resolve() / f"{args.embodiment}_mjx_aligned.xml"
        build_aligned_mjx_xml(args.embodiment, xml_path)

    if not xml_path.is_file():
        raise FileNotFoundError(f"MJX XML not found: {xml_path}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = query_gpu_telemetry()
    print(
        f"[Env] Embodiment={args.embodiment} | JAX={jax.__version__} devices={jax.devices()} "
        f"| MuJoCo={mujoco.__version__} | GPU={gpu_info['name']}",
        flush=True,
    )

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_model.opt.timestep = float(spec.sim_dt)
    if args.solver:
        mj_model.opt.solver = getattr(mujoco.mjtSolver, f"mjSOL_{args.solver.upper()}")
    if args.solver_iters is not None:
        mj_model.opt.iterations = int(args.solver_iters)
    if args.ls_iters is not None:
        mj_model.opt.ls_iterations = int(args.ls_iters)
    floor_gid = _find_floor_geom_id(mj_model)
    mj_model.geom_priority[floor_gid] = 2

    mj_data = mujoco.MjData(mj_model)
    if mj_model.nkey > 0:
        mujoco.mj_resetDataKeyframe(mj_model, mj_data, 0)
    mujoco.mj_forward(mj_model, mj_data)

    # Bind exact joint/dof/actuator indices mirroring PolicyRunner._bind_model_indices()
    act_by_joint: dict[int, int] = {}
    for a in range(mj_model.nu):
        if int(mj_model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jid = int(mj_model.actuator_trnid[a, 0])
            if jid >= 0 and jid not in act_by_joint:
                act_by_joint[jid] = a

    qpos_idx_list, dof_idx_list, act_idx_list = [], [], []
    for jn in spec.joint_names:
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise KeyError(f"Joint {jn} missing in {xml_path}")
        qpos_idx_list.append(int(mj_model.jnt_qposadr[jid]))
        dof_idx_list.append(int(mj_model.jnt_dofadr[jid]))
        act_idx_list.append(act_by_joint[jid])

    controlled_set = set(act_idx_list)
    upper_act_list, upper_q_list = [], []
    for a in range(mj_model.nu):
        if a in controlled_set:
            continue
        if int(mj_model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jid = int(mj_model.actuator_trnid[a, 0])
            if jid >= 0:
                upper_act_list.append(a)
                upper_q_list.append(int(mj_model.jnt_qposadr[jid]))

    # Verify actuator mode matches EmbodimentSpec 1:1
    detected_pos_mode = [
        int(mj_model.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
        and int(mj_model.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
        for a in act_idx_list
    ]
    assert all(m == spec.position_mode for m in detected_pos_mode), (
        f"Actuator mode mismatch for {args.embodiment}: expected position_mode={spec.position_mode}, got {detected_pos_mode}"
    )

    action_dim = len(spec.joint_names)
    single_obs_dim = 11 + 3 * action_dim
    obs_dim = single_obs_dim * FRAME_STACK
    control_dt = spec.sim_dt * spec.decimation
    max_ep_steps = int(args.episode_steps)

    # Set upper-body default from keyframe 0 (mirrors PolicyRunner._reset_sim_state)
    upper_default_np = mj_data.qpos[upper_q_list].copy() if upper_q_list else np.zeros(0, dtype=np.float64)
    if upper_act_list:
        print(
            f"[Upper] Holding {len(upper_act_list)} upper-body position actuators at keyframe default "
            f"(min={upper_default_np.min():.3f}, max={upper_default_np.max():.3f})",
            flush=True,
        )

    base_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, spec.base_body)
    payload_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, spec.payload_body)
    if base_bid < 0:
        base_bid = 1
    if payload_bid < 0:
        payload_bid = base_bid

    is_quad = spec.gait_type == "quadruped_trot"
    if is_quad:
        foot_gids = tuple(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gn) for gn in spec.foot_geom_names)
        assert all(g >= 0 for g in foot_gids), f"Missing Go2 foot geoms: {spec.foot_geom_names} -> {foot_gids}"
        lfoot_bid = rfoot_bid = -1
    else:
        foot_gids = ()
        lfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, spec.left_foot_body)
        rfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, spec.right_foot_body)
        assert lfoot_bid >= 0 and rfoot_bid >= 0

    mjx_model = mjx.put_model(mj_model)
    mjx_data_template = mjx.put_data(mj_model, mj_data)
    use_friction_dr = spec.friction_max > spec.friction_min > 0.0
    if use_friction_dr:
        mjx_model_batch, model_in_axes = _build_friction_randomized_model(
            mjx_model,
            floor_gid=floor_gid,
            num_envs=int(args.num_envs),
            friction_min=spec.friction_min,
            friction_max=spec.friction_max,
            seed=int(args.seed),
        )
        mjx_model_active = mjx_model_batch
    else:
        model_in_axes = None
        mjx_model_active = mjx_model

    # Override hyperparams from CLI if supplied
    cmd_vx_max = float(args.cmd_vx_max) if args.cmd_vx_max is not None else spec.cmd_vx_max
    iterations = int(args.iterations) if args.iterations is not None else spec.default_iterations

    # Device arrays
    qpos_idx_j = jnp.asarray(qpos_idx_list, dtype=jnp.int32)
    dof_idx_j = jnp.asarray(dof_idx_list, dtype=jnp.int32)
    act_idx_j = jnp.asarray(act_idx_list, dtype=jnp.int32)
    upper_act_idx_j = jnp.asarray(upper_act_list, dtype=jnp.int32)
    upper_default_j = jnp.asarray(upper_default_np, dtype=jnp.float32)
    default_dof_j = jnp.asarray(spec.default_dof_pos, dtype=jnp.float32)
    action_scale_j = (
        jnp.asarray(spec.action_scale, dtype=jnp.float32)
        if isinstance(spec.action_scale, (tuple, list))
        else jnp.full((action_dim,), float(spec.action_scale), dtype=jnp.float32)
    )
    kps_j = jnp.asarray(spec.kps, dtype=jnp.float32)
    kds_j = jnp.asarray(spec.kds, dtype=jnp.float32)
    ctrl_lo_j = jnp.asarray(mj_model.actuator_ctrlrange[:, 0], dtype=jnp.float32)
    ctrl_hi_j = jnp.asarray(mj_model.actuator_ctrlrange[:, 1], dtype=jnp.float32)
    act_lo_j = ctrl_lo_j[act_idx_j]
    act_hi_j = ctrl_hi_j[act_idx_j]
    if spec.position_mode:
        tau_scale_norm = jnp.maximum(jnp.abs(jnp.asarray(mj_model.actuator_forcerange[act_idx_list, 1], dtype=jnp.float32)), 1.0)
    else:
        tau_scale_norm = jnp.maximum(jnp.abs(act_hi_j), 1.0)
    cmd_scale_j = jnp.asarray(CMD_SCALE, dtype=jnp.float32)
    foot_gids_j = jnp.asarray(foot_gids, dtype=jnp.int32) if is_quad else jnp.zeros(0, dtype=jnp.int32)
    foot_corners_local_j = jnp.asarray(spec.biped_foot_corners_local, dtype=jnp.float32) if not is_quad else jnp.zeros((1, 3), dtype=jnp.float32)
    foot_sole_mid_j = jnp.array([0.035, 0.0, -0.030], dtype=jnp.float32)
    hip_ry_idx = jnp.array([0, 3, 6, 9] if is_quad else [1, 2, 7, 8], dtype=jnp.int32)

    use_action_delay = spec.action_delay_prob > 0.0
    use_kp_rand = (not spec.position_mode) and spec.kp_rand_range > 0.0
    use_payload_dr = spec.payload_force_max_n > 0.0
    push_min_step = 110
    total_mass_kg = float(np.sum(mj_model.body_mass))
    print(
        f"[Spec] mass={total_mass_kg:.3f}kg | obs_dim={obs_dim} ({single_obs_dim}x{FRAME_STACK}) act_dim={action_dim} "
        f"| pos_mode={spec.position_mode} | cycle={spec.cycle_time}s | vx=[{spec.cmd_vx_min},{cmd_vx_max}] "
        f"| default={spec.cmd_default[0]} | fric=[{spec.friction_min},{spec.friction_max}] (prio=2) "
        f"| push={spec.push_force_max_n}N | payload={spec.payload_force_max_n}N | envs={args.num_envs} iters={iterations}",
        flush=True,
    )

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

    def sample_command(rng: jax.Array) -> jax.Array:
        r_mode, r_fvx, r_fyaw, r_fyaw_p, r_ovx, r_ovy, r_oyaw, r_obump = jax.random.split(rng, 8)
        u_mode = jax.random.uniform(r_mode, ())
        stand_p = float(np.clip(spec.stand_prob, 0.0, 1.0))
        fwd_cut = stand_p + (1.0 - stand_p) * (0.57 / 0.92)
        is_stand = u_mode < stand_p
        is_fwd = (u_mode >= stand_p) & (u_mode < fwd_cut)

        vx_lo_fwd = max(0.18, float(spec.cmd_vx_min))
        vx_hi_fwd = max(vx_lo_fwd + 0.05, cmd_vx_max)
        vx_fwd = jax.random.uniform(r_fvx, (), minval=vx_lo_fwd, maxval=vx_hi_fwd)
        vyaw_turn = jax.random.uniform(r_fyaw, (), minval=-0.5 * spec.cmd_yaw_max, maxval=0.5 * spec.cmd_yaw_max)
        vyaw_fwd = jnp.where(jax.random.uniform(r_fyaw_p, ()) < 0.55, jnp.float32(0.0), vyaw_turn)
        cmd_fwd = jnp.array([vx_fwd, 0.0, vyaw_fwd], dtype=jnp.float32)

        vx_o = jax.random.uniform(r_ovx, (), minval=float(spec.cmd_vx_min), maxval=vx_hi_fwd)
        vy_o = jax.random.uniform(r_ovy, (), minval=-spec.cmd_vy_max, maxval=spec.cmd_vy_max)
        vyaw_o = jax.random.uniform(r_oyaw, (), minval=-spec.cmd_yaw_max, maxval=spec.cmd_yaw_max)
        norm_xy = jnp.hypot(vx_o, vy_o)
        vx_bump = jax.random.uniform(r_obump, (), minval=vx_lo_fwd, maxval=vx_hi_fwd)
        vx_o = jnp.where(norm_xy < 0.20, vx_bump, vx_o)
        cmd_omni = jnp.array([vx_o, vy_o, vyaw_o], dtype=jnp.float32)

        cmd = jnp.where(is_fwd, cmd_fwd, cmd_omni)
        return jnp.where(is_stand, jnp.zeros(3, dtype=jnp.float32), cmd)

    def build_single_obs(
        d: mjx.Data,
        cmd: jax.Array,
        last_action: jax.Array,
        step_count: jax.Array,
        rng_noise: jax.Array,
    ) -> jax.Array:
        n1, n2, n3, n4 = jax.random.split(rng_noise, 4)
        ns = float(spec.obs_noise_scale)
        omega = (d.qvel[3:6] + ns * 0.05 * jax.random.normal(n1, (3,))) * ANG_VEL_SCALE
        proj_g = projected_gravity(d.qpos[3:7]) + ns * 0.02 * jax.random.normal(n2, (3,))
        cmd_scaled = cmd * cmd_scale_j
        q_rel = (d.qpos[qpos_idx_j] - default_dof_j + ns * 0.01 * jax.random.normal(n3, (action_dim,))) * DOF_POS_SCALE
        dq_scaled = (d.qvel[dof_idx_j] + ns * 0.15 * jax.random.normal(n4, (action_dim,))) * DOF_VEL_SCALE
        phase = (step_count.astype(jnp.float32) * control_dt) / spec.cycle_time
        sin_p = jnp.sin(2.0 * math.pi * phase)
        cos_p = jnp.cos(2.0 * math.pi * phase)
        obs = jnp.concatenate(
            [omega, proj_g, cmd_scaled, q_rel, dq_scaled, last_action, jnp.array([sin_p, cos_p], dtype=jnp.float32)]
        )
        obs = jnp.where(jnp.isfinite(obs), obs, 0.0)
        return jnp.clip(obs, -CLIP_OBS, CLIP_OBS)

    def get_feet_pos(d: mjx.Data) -> jax.Array:
        if is_quad:
            # (4, 3) bottom center of each spherical foot geom
            centers = d.geom_xpos[foot_gids_j]
            return centers.at[:, 2].add(-spec.foot_radius)
        Rl = d.xmat[lfoot_bid].reshape(3, 3)
        Rr = d.xmat[rfoot_bid].reshape(3, 3)
        cl = d.xpos[lfoot_bid][None, :] + (foot_corners_local_j @ Rl.T)
        cr = d.xpos[rfoot_bid][None, :] + (foot_corners_local_j @ Rr.T)
        lp = (d.xpos[lfoot_bid] + Rl @ foot_sole_mid_j).at[2].set(jnp.min(cl[:, 2]) - spec.foot_radius)
        rp = (d.xpos[rfoot_bid] + Rr @ foot_sole_mid_j).at[2].set(jnp.min(cr[:, 2]) - spec.foot_radius)
        return jnp.stack([lp, rp], axis=0)

    class EnvState(NamedTuple):
        mjx_data: mjx.Data
        hist_obs: jax.Array
        last_action: jax.Array
        cmd: jax.Array
        step_count: jax.Array
        prev_feet: jax.Array
        push_force: jax.Array
        push_steps_left: jax.Array
        action_delay: jax.Array
        kp_scale: jax.Array
        down_force_n: jax.Array
        ep_return: jax.Array
        rng: jax.Array

    def reset_single(m: mjx.Model, rng: jax.Array) -> tuple[EnvState, jax.Array]:
        rng, r_z, r_q, r_dq, r_cmd, r_obs, r_del, r_kp, r_df = jax.random.split(rng, 9)
        action_delay = (
            (jax.random.uniform(r_del, ()) < spec.action_delay_prob).astype(jnp.int32)
            if use_action_delay
            else jnp.int32(0)
        )
        kp_scale = (
            jax.random.uniform(r_kp, (), minval=1.0 - spec.kp_rand_range, maxval=1.0 + spec.kp_rand_range).astype(jnp.float32)
            if use_kp_rand
            else jnp.float32(1.0)
        )
        down_force_n = (
            jax.random.uniform(r_df, (), minval=-spec.payload_force_max_n, maxval=0.0).astype(jnp.float32)
            if use_payload_dr
            else jnp.float32(0.0)
        )

        init_z = jax.random.uniform(r_z, (), minval=spec.init_z_min, maxval=spec.init_z_max)
        qpos = mjx_data_template.qpos.at[2].set(init_z)
        q_noise = jax.random.uniform(r_q, (action_dim,), minval=-0.04, maxval=0.04)
        qpos = qpos.at[qpos_idx_j].set(default_dof_j + q_noise)
        qvel = jnp.zeros_like(mjx_data_template.qvel)
        qvel = qvel.at[dof_idx_j].set(jax.random.uniform(r_dq, (action_dim,), minval=-0.05, maxval=0.05))
        init_ctrl = mjx_data_template.ctrl.at[act_idx_j].set(default_dof_j if spec.position_mode else jnp.zeros(action_dim))
        if upper_act_list:
            init_ctrl = init_ctrl.at[upper_act_idx_j].set(upper_default_j)
        d = mjx_data_template.replace(
            qpos=qpos,
            qvel=qvel,
            ctrl=init_ctrl,
            xfrc_applied=jnp.zeros_like(mjx_data_template.xfrc_applied),
        )
        d = mjx.forward(m, d)
        cmd = sample_command(r_cmd)
        last_action = jnp.zeros(action_dim, dtype=jnp.float32)
        step_count = jnp.int32(0)
        single = build_single_obs(d, cmd, last_action, step_count, r_obs)
        # Match PolicyRunner._reset_sim_state + first _infer_action: [0, 0, obs_0]
        hist = jnp.zeros((FRAME_STACK, single_obs_dim), dtype=jnp.float32).at[-1].set(single)
        st = EnvState(
            mjx_data=d,
            hist_obs=hist,
            last_action=last_action,
            cmd=cmd,
            step_count=step_count,
            prev_feet=get_feet_pos(d),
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
        target_q = applied_action * action_scale_j + default_dof_j
        eff_kps = kps_j * st.kp_scale if use_kp_rand else kps_j

        next_step = st.step_count + 1
        trigger_push = (
            (spec.push_force_max_n > 1.0)
            & (next_step > push_min_step)
            & ((next_step % spec.push_interval_steps) == 0)
        )
        p_ang = jax.random.uniform(r_push_ang, (), minval=0.0, maxval=2.0 * math.pi)
        p_mag = jax.random.uniform(r_push_mag, (), minval=0.25 * spec.push_force_max_n, maxval=spec.push_force_max_n)
        new_push_vec = jnp.array([p_mag * jnp.cos(p_ang), p_mag * jnp.sin(p_ang), 0.0], dtype=jnp.float32)

        push_force = jnp.where(trigger_push, new_push_vec, st.push_force)
        push_left = jnp.where(trigger_push, jnp.int32(spec.push_duration_steps), jnp.maximum(st.push_steps_left - 1, 0))
        active_push = jnp.where(push_left > 0, push_force, jnp.zeros(3, dtype=jnp.float32))
        xfrc = jnp.zeros_like(st.mjx_data.xfrc_applied).at[base_bid, :3].set(active_push)
        if use_payload_dr:
            xfrc = xfrc.at[payload_bid, 2].add(st.down_force_n)

        def substep_fn(d_cur: mjx.Data, _: None) -> tuple[mjx.Data, jax.Array]:
            ctrl = jnp.zeros(mj_model.nu, dtype=jnp.float32)
            if spec.position_mode:
                cmd_act = jnp.clip(target_q, act_lo_j, act_hi_j)
                ctrl = ctrl.at[act_idx_j].set(cmd_act)
                if upper_act_list:
                    ctrl = ctrl.at[upper_act_idx_j].set(jnp.clip(upper_default_j, ctrl_lo_j[upper_act_idx_j], ctrl_hi_j[upper_act_idx_j]))
            else:
                q_a = d_cur.qpos[qpos_idx_j]
                dq_a = d_cur.qvel[dof_idx_j]
                tau_a = jnp.clip((target_q - q_a) * eff_kps - dq_a * kds_j, -spec.tau_limit, spec.tau_limit)
                cmd_act = jnp.clip(tau_a, act_lo_j, act_hi_j)
                ctrl = ctrl.at[act_idx_j].set(cmd_act)
            d_next = mjx.step(m, d_cur.replace(ctrl=ctrl, xfrc_applied=xfrc))
            tau_obs = d_next.actuator_force[act_idx_j] if spec.position_mode else cmd_act
            return d_next, tau_obs

        d_next, taus = jax.lax.scan(substep_fn, st.mjx_data, None, length=spec.decimation)
        is_finite = jnp.all(jnp.isfinite(d_next.qpos)) & jnp.all(jnp.isfinite(d_next.qvel))

        base_z = d_next.qpos[2]
        proj_g = projected_gravity(d_next.qpos[3:7])
        R_base = d_next.xmat[base_bid].reshape(3, 3)
        fwd_xy = R_base[:2, 0]
        fwd_xy = fwd_xy / (jnp.linalg.norm(fwd_xy) + 1e-6)
        left_xy = jnp.array([-fwd_xy[1], fwd_xy[0]], dtype=jnp.float32)
        v_fwd = jnp.dot(d_next.qvel[:2], fwd_xy)
        v_lat = jnp.dot(d_next.qvel[:2], left_xy)
        v_z = d_next.qvel[2]
        omega_body = d_next.qvel[3:6]

        feet = get_feet_pos(d_next)
        feet_v_xy = (feet[:, :2] - st.prev_feet[:, :2]) / control_dt
        feet_z = feet[:, 2]
        feet_c = (feet_z < (0.015 if is_quad else 0.012)).astype(jnp.float32)
        feet_v2 = jnp.sum(feet_v_xy ** 2, axis=-1)
        feet_v = jnp.sqrt(feet_v2 + 1e-8)
        slip_speed = jnp.sum(feet_c * feet_v) / jnp.maximum(jnp.sum(feet_c), 1.0)

        # 1) Velocity tracking (tight Gaussian for < 0.15 m/s Sim2Sim tracking accuracy)
        is_moving = (jnp.linalg.norm(st.cmd) > 0.06).astype(jnp.float32)
        lin_err2 = (v_fwd - st.cmd[0]) ** 2 + (v_lat - st.cmd[1]) ** 2
        r_lin_vel = spec.w_lin_vel * jnp.exp(-lin_err2 / spec.lin_vel_sigma)
        cmd_xy_norm = jnp.sqrt(st.cmd[0] ** 2 + st.cmd[1] ** 2 + 1e-6)
        v_proj = (v_fwd * st.cmd[0] + v_lat * st.cmd[1]) / cmd_xy_norm
        r_vel_prog = spec.w_vel_progress * is_moving * jnp.clip(v_proj / jnp.maximum(cmd_xy_norm, 0.25), -0.3, 1.0)
        r_still = (
            spec.w_standstill
            * is_moving
            * (cmd_xy_norm > 0.18).astype(jnp.float32)
            * jnp.maximum(0.0, 1.0 - jnp.maximum(v_proj, 0.0) / 0.22)
        )
        ang_err2 = (omega_body[2] - st.cmd[2]) ** 2
        r_ang_vel = spec.w_ang_vel * jnp.exp(-ang_err2 / spec.ang_vel_sigma)
        is_straight = (jnp.abs(st.cmd[2]) < 0.05).astype(jnp.float32)
        r_yaw_straight = spec.w_yaw_straight * is_straight * (omega_body[2] ** 2)

        # 2) Uprightness & base height
        tilt_xy2 = proj_g[0] ** 2 + proj_g[1] ** 2
        r_upright = spec.w_upright * jnp.exp(-tilt_xy2 / 0.06)
        r_height = spec.w_base_height * jnp.exp(-((base_z - spec.target_height) ** 2) / spec.height_sigma)

        # 3) Phase-synchronized gait & swing clearance
        phase = (next_step.astype(jnp.float32) * control_dt) / spec.cycle_time
        sin_p = jnp.sin(2.0 * math.pi * phase)
        th = max(spec.target_foot_height, 0.03)
        lift_ratio = jnp.clip(feet_z / th, 0.0, 1.0) * (1.0 - 0.5 * jnp.clip((feet_z - th) / th, 0.0, 1.0))

        if is_quad:
            # Diagonal trot pairs: (FL=0, RR=3) vs (FR=1, RL=2)
            pair_a_swing = (sin_p > 0.15).astype(jnp.float32)
            pair_b_swing = (sin_p < -0.15).astype(jnp.float32)
            swing_mask = jnp.array([pair_a_swing, pair_b_swing, pair_b_swing, pair_a_swing], dtype=jnp.float32)
            stance_mask = jnp.array([pair_b_swing, pair_a_swing, pair_a_swing, pair_b_swing], dtype=jnp.float32)
            gait_match = 0.5 * (
                jnp.sum(swing_mask * (1.0 - feet_c)) * 0.5 + jnp.sum(stance_mask * feet_c) * 0.5
            )
            all_down_pen = 0.45 * (pair_a_swing + pair_b_swing) * jnp.prod(feet_c)
            gait_walk = gait_match - all_down_pen
            gait_stand = jnp.mean(feet_c)
            r_gait = spec.w_gait_phase * (is_moving * gait_walk + (1.0 - is_moving) * gait_stand)
            r_clearance = spec.w_foot_clearance * is_moving * (0.5 * jnp.sum(swing_mask * lift_ratio))
            r_feet_dist = jnp.float32(0.0)
        else:
            l_swing = (sin_p > 0.20).astype(jnp.float32)
            r_swing = (sin_p < -0.20).astype(jnp.float32)
            single_support = l_swing * (1.0 - feet_c[0]) * feet_c[1] + r_swing * (1.0 - feet_c[1]) * feet_c[0]
            double_stance_pen = 0.45 * (l_swing + r_swing) * feet_c[0] * feet_c[1]
            gait_walk = single_support - double_stance_pen
            gait_stand = 0.5 * (feet_c[0] + feet_c[1])
            r_gait = spec.w_gait_phase * (is_moving * gait_walk + (1.0 - is_moving) * gait_stand)
            r_clearance = spec.w_foot_clearance * is_moving * (l_swing * lift_ratio[0] + r_swing * lift_ratio[1])
            feet_dist = jnp.linalg.norm(feet[0, :2] - feet[1, :2])
            too_close = jnp.maximum(spec.min_feet_dist - feet_dist, 0.0)
            too_far = jnp.maximum(feet_dist - spec.max_feet_dist, 0.0)
            r_feet_dist = spec.w_feet_distance * jnp.exp(-((too_close + too_far) ** 2) / 0.01)

        r_slip = spec.w_foot_slip * jnp.sum(feet_c * feet_v2) + spec.w_foot_slip_l1 * jnp.sum(feet_c * feet_v)

        # 4) Posture, smoothness & energy regularization
        q_a = d_next.qpos[qpos_idx_j]
        dq_a = d_next.qvel[dof_idx_j]
        r_default_pos = spec.w_default_pos * jnp.sum((q_a - default_dof_j) ** 2)
        r_hip_ry = spec.w_hip_roll_yaw * jnp.sum((q_a[hip_ry_idx] - default_dof_j[hip_ry_idx]) ** 2)
        r_ang_xy = spec.w_ang_vel_xy * (omega_body[0] ** 2 + omega_body[1] ** 2)
        r_vz = spec.w_lin_vel_z * (v_z ** 2)
        r_act_rate = spec.w_action_rate * jnp.sum((action - st.last_action) ** 2)
        tau_mean_sq = jnp.mean(jnp.sum((taus / tau_scale_norm) ** 2, axis=-1))
        r_torque = spec.w_torque * tau_mean_sq
        r_dof_vel = spec.w_dof_vel * jnp.sum(dq_a ** 2)

        fell = (~is_finite) | (base_z < spec.fall_min_z) | (proj_g[2] > -0.55)
        timeout = next_step >= max_ep_steps
        done = fell | timeout

        r_term = jnp.where(fell, spec.w_termination, 0.0)
        reward = (
            spec.w_alive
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
        reward = jnp.where(is_finite, reward, spec.w_termination)

        single_obs = build_single_obs(d_next, st.cmd, applied_action, next_step, r_obs)
        next_hist = jnp.concatenate([st.hist_obs[1:], single_obs[None, :]], axis=0)
        ep_ret_next = st.ep_return + reward

        next_st = EnvState(
            mjx_data=d_next,
            hist_obs=next_hist,
            last_action=action,
            cmd=st.cmd,
            step_count=next_step,
            prev_feet=feet,
            push_force=push_force,
            push_steps_left=push_left,
            action_delay=st.action_delay,
            kp_scale=st.kp_scale,
            down_force_n=st.down_force_n,
            ep_return=ep_ret_next,
            rng=rng,
        )

        rst_st, rst_obs = reset_single(m, r_rst)
        final_st = jax.tree.map(lambda a, b: jnp.where(done, a, b), rst_st, next_st)
        final_obs = jnp.where(done, rst_obs, next_hist.reshape(-1))

        metrics = {
            "reward": reward,
            "r_lin_vel": r_lin_vel,
            "r_vel_prog": r_vel_prog,
            "r_still": r_still,
            "r_ang_vel": r_ang_vel,
            "r_upright": r_upright,
            "r_height": r_height,
            "r_gait": r_gait + r_clearance,
            "r_reg": r_default_pos + r_hip_ry + r_act_rate + r_torque + r_slip,
            "base_z": jnp.where(is_finite, base_z, 0.0),
            "tilt_deg": jnp.where(is_finite, jnp.degrees(jnp.arccos(jnp.clip(-proj_g[2], -1.0, 1.0))), 90.0),
            "vel_err": jnp.where(is_finite, jnp.sqrt(lin_err2 + 1e-8), 2.0),
            "v_fwd": jnp.where(is_finite, v_fwd, 0.0),
            "foot_h_max": jnp.where(is_finite, jnp.max(feet_z), 0.0),
            "slip_mps": jnp.where(is_finite, slip_speed, 0.0),
            "torque_rms": jnp.where(is_finite, jnp.sqrt(jnp.mean(taus ** 2) + 1e-8), 0.0),
            "fell": fell.astype(jnp.float32),
            "done": done.astype(jnp.float32),
            "ep_len_done": jnp.where(done, next_step.astype(jnp.float32), 0.0),
            "ep_ret_done": jnp.where(done, ep_ret_next, 0.0),
        }
        return final_st, final_obs, reward, fell.astype(jnp.float32), done.astype(jnp.float32), metrics

    if use_friction_dr:
        vec_reset = jax.jit(jax.vmap(reset_single, in_axes=(model_in_axes, 0)))
        vec_step = jax.jit(jax.vmap(step_single, in_axes=(model_in_axes, 0, 0)))
    else:
        vec_reset = jax.jit(jax.vmap(reset_single, in_axes=(None, 0)))
        vec_step = jax.jit(jax.vmap(step_single, in_axes=(None, 0, 0)))

    # --- Pure-JAX Actor-Critic Network ---
    def ortho_init(rng_k: jax.Array, in_dim: int, out_dim: int, scale: float) -> jax.Array:
        mat = jax.random.normal(rng_k, (in_dim, out_dim), dtype=jnp.float32)
        if in_dim >= out_dim:
            q, r = jnp.linalg.qr(mat)
            q = q * jnp.sign(jnp.diag(r))[None, :]
        else:
            q, r = jnp.linalg.qr(mat.T)
            q = (q * jnp.sign(jnp.diag(r))[None, :]).T
        return (scale * q).astype(jnp.float32)

    def init_mlp(rng_k: jax.Array, dims: list[int], out_scale: float) -> list[tuple[jax.Array, jax.Array]]:
        keys = jax.random.split(rng_k, len(dims) - 1)
        return [
            (
                ortho_init(keys[i], dims[i], dims[i + 1], out_scale if i == len(dims) - 2 else math.sqrt(2.0)),
                jnp.zeros((dims[i + 1],), dtype=jnp.float32),
            )
            for i in range(len(dims) - 1)
        ]

    def apply_mlp(layers: list[tuple[jax.Array, jax.Array]], x: jax.Array, *, highest_precision: bool = False) -> jax.Array:
        h = x
        prec = jax.lax.Precision.HIGHEST if highest_precision else None
        for idx, (w, b) in enumerate(layers):
            h = jnp.dot(h, w, precision=prec) + b
            if idx < len(layers) - 1:
                h = jax.nn.elu(h)
        return h

    def init_params(rng_k: jax.Array) -> dict[str, Any]:
        k_a, k_c = jax.random.split(rng_k)
        return {
            "actor": init_mlp(k_a, [obs_dim, 256, 256, 128, action_dim], out_scale=0.01),
            "critic": init_mlp(k_c, [obs_dim, 256, 256, 128, 1], out_scale=1.0),
            "log_std": jnp.full((action_dim,), float(spec.init_log_std), dtype=jnp.float32),
        }

    def forward_ac(p: dict[str, Any], x: jax.Array, *, highest_precision: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
        mean = apply_mlp(p["actor"], x, highest_precision=highest_precision)
        log_std = jnp.clip(p["log_std"], -3.0, 0.5)
        val = apply_mlp(p["critic"], x, highest_precision=highest_precision).squeeze(-1)
        return mean, log_std, val

    def normalize_obs(obs: jax.Array, mean: jax.Array, var: jax.Array) -> jax.Array:
        inv_std = jnp.float32(1.0) / jnp.sqrt(jnp.maximum(var, jnp.float32(0.0)) + jnp.float32(1e-6))
        return jnp.clip((obs - mean) * inv_std, jnp.float32(-10.0), jnp.float32(10.0))

    def update_rms(mean: jax.Array, var: jax.Array, count: jax.Array, batch: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        flat = batch.reshape(-1, obs_dim)
        b_mean = jnp.mean(flat, axis=0)
        b_var = jnp.var(flat, axis=0)
        b_count = jnp.float32(flat.shape[0])
        delta = b_mean - mean
        tot = count + b_count
        new_mean = mean + delta * (b_count / tot)
        m2 = var * count + b_var * b_count + (delta ** 2) * count * b_count / tot
        return new_mean, m2 / tot, tot

    rng = jax.random.PRNGKey(args.seed)
    rng, r_init, r_env = jax.random.split(rng, 3)
    params = init_params(r_init)
    obs_mean = jnp.zeros((obs_dim,), dtype=jnp.float32)
    obs_var = jnp.ones((obs_dim,), dtype=jnp.float32)
    obs_count = jnp.float32(1e-4)
    if args.init_onnx:
        import onnx
        from onnx import numpy_helper
        init_path = Path(args.init_onnx).resolve()
        om = onnx.load(str(init_path))
        inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in om.graph.initializer}
        loaded_actor = [(jnp.asarray(inits[f"W_{i}"]), jnp.asarray(inits[f"b_{i}"])) for i in range(4)]
        params = {
            "actor": loaded_actor,
            "critic": params["critic"],
            "log_std": jnp.full((action_dim,), float(spec.init_log_std), dtype=jnp.float32),
        }
        obs_mean = jnp.asarray(inits["obs_mean"], dtype=jnp.float32)
        obs_inv_std = inits["obs_inv_std"]
        obs_var = jnp.asarray(np.maximum((1.0 / np.maximum(obs_inv_std, 1e-6)) ** 2 - 1e-6, 1e-6), dtype=jnp.float32)
        obs_count = jnp.float32(1e6)
        print(f"[WarmStart] Loaded actor + RunningMeanStd from {init_path} (log_std={spec.init_log_std})", flush=True)

    optimizer = optax.scale_by_adam()
    opt_state = optimizer.init(params)

    def _clip_tree_norm(tree: Any, max_norm: float = 1.0) -> Any:
        g_norm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree.leaves(tree)) + 1e-12)
        scale = jnp.minimum(1.0, max_norm / g_norm)
        return jax.tree.map(lambda x: x * scale, tree)

    def gaussian_log_prob(act: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
        std = jnp.exp(log_std)
        return jnp.sum(-0.5 * (((act - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi)), axis=-1)

    @jax.jit
    def collect_rollout(m_active: mjx.Model, p: Any, om: jax.Array, ov: jax.Array, es: EnvState, o: jax.Array, k_in: jax.Array):
        def step_fn(carry, _):
            st, cur_obs, k = carry
            k, k_act = jax.random.split(k)
            mean, log_std, val = forward_ac(p, normalize_obs(cur_obs, om, ov))
            act = mean + jnp.exp(log_std) * jax.random.normal(k_act, mean.shape)
            logp = gaussian_log_prob(act, mean, log_std)
            next_st, next_obs, rew, fell, done, info = vec_step(m_active, st, act)
            return (next_st, next_obs, k), (cur_obs, act, logp, val, rew, fell, done, info)

        (final_st, final_obs, final_rng), traj = jax.lax.scan(
            step_fn, (es, o, k_in), None, length=args.rollout_steps
        )
        _, _, last_val = forward_ac(p, normalize_obs(final_obs, om, ov))
        return final_st, final_obs, final_rng, traj, last_val

    @jax.jit
    def ppo_update(p: Any, os_cur: Any, om: jax.Array, ov: jax.Array, traj: Any, last_val: jax.Array, lr: jax.Array, k_in: jax.Array):
        obs_b, act_b, logp_b, val_b, rew_b, fell_b, done_b, _ = traj
        gamma = 0.99
        gae_lambda = 0.95
        rew_scaled_b = rew_b * 0.05

        def gae_step(carry, inp):
            gae, next_v = carry
            rew, val, fell, done = inp
            delta = rew + gamma * next_v * (1.0 - fell) - val
            gae = delta + gamma * gae_lambda * (1.0 - done) * gae
            return (gae, val), gae

        _, adv_rev = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(last_val), last_val),
            (rew_scaled_b[::-1], val_b[::-1], fell_b[::-1], done_b[::-1]),
        )
        adv_b = adv_rev[::-1]
        ret_b = adv_b + val_b

        n_total = obs_b.shape[0] * obs_b.shape[1]
        flat_obs = normalize_obs(obs_b.reshape(n_total, obs_dim), om, ov)
        flat_act = act_b.reshape(n_total, action_dim)
        flat_logp = logp_b.reshape(n_total)
        flat_adv = adv_b.reshape(n_total)
        flat_adv = (flat_adv - jnp.mean(flat_adv)) / (jnp.std(flat_adv) + 1e-8)
        flat_ret = ret_b.reshape(n_total)
        mb_size = max(1, n_total // max(1, args.num_minibatches))

        def loss_fn(p2, mb_obs, mb_act, mb_old_logp, mb_adv, mb_ret):
            mean, log_std, val = forward_ac(p2, mb_obs)
            new_logp = gaussian_log_prob(mb_act, mean, log_std)
            log_ratio = new_logp - mb_old_logp
            ratio = jnp.exp(jnp.clip(log_ratio, -10.0, 10.0))
            pg_loss = jnp.mean(jnp.maximum(-mb_adv * ratio, -mb_adv * jnp.clip(ratio, 0.8, 1.2)))
            v_loss = 0.5 * jnp.mean((val - mb_ret) ** 2)
            entropy = jnp.mean(jnp.sum(log_std + 0.5 * math.log(2.0 * math.pi * math.e), axis=-1))
            approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
            return pg_loss + 0.5 * v_loss - args.ent_coef * entropy, (pg_loss, v_loss, entropy, approx_kl)

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

        def epoch_step(carry, _):
            p2, os2, k = carry
            k, k_perm = jax.random.split(k)
            perm = jax.random.permutation(k_perm, n_total)
            idx_batches = perm[: mb_size * args.num_minibatches].reshape(args.num_minibatches, mb_size)

            def mb_step(c2, idx):
                p3, os3 = c2
                (loss, aux), grads = grad_fn(
                    p3, flat_obs[idx], flat_act[idx], flat_logp[idx], flat_adv[idx], flat_ret[idx]
                )
                actor_g = _clip_tree_norm({"actor": grads["actor"], "log_std": grads["log_std"]}, 1.0)
                critic_g = _clip_tree_norm(grads["critic"], 1.0)
                grads = {"actor": actor_g["actor"], "log_std": actor_g["log_std"], "critic": critic_g}
                updates, os3 = optimizer.update(grads, os3, p3)
                p3 = optax.apply_updates(p3, jax.tree.map(lambda u: -lr * u, updates))
                return (p3, os3), (loss, *aux)

            (p2, os2), stats = jax.lax.scan(mb_step, (p2, os2), idx_batches)
            return (p2, os2, k), stats

        (p, os_cur, k_in), all_stats = jax.lax.scan(epoch_step, (p, os_cur, k_in), None, length=args.epochs)
        return p, os_cur, k_in, jax.tree.map(jnp.mean, all_stats)

    print(f"[Init] Spawning {args.num_envs} parallel MJX {args.embodiment} envs...", flush=True)
    t_compile0 = time.perf_counter()
    env_state, obs = vec_reset(mjx_model_active, jax.random.split(r_env, args.num_envs))
    obs_mean, obs_var, obs_count = update_rms(obs_mean, obs_var, obs_count, obs)

    history: list[dict[str, Any]] = []
    cur_lr = float(args.lr)
    desired_kl = 0.01
    best_score = -1e9
    best_iter = 0
    best_actor_weights: list[tuple[np.ndarray, np.ndarray]] | None = None
    best_obs_mean_np: np.ndarray | None = None
    best_obs_var_np: np.ndarray | None = None
    compile_s = 0.0
    steady_fps_samples: list[float] = []
    peak_vram_mb = float(gpu_info["mem_used_mb"])

    print(
        f"{'Iter':>5s} | {'Steps':>9s} | {'FPS':>8s} | {'EpLen':>6s} | {'Rew':>6s} | "
        f"{'Tilt°':>5s} | {'Z(m)':>5s} | {'VelErr':>6s} | {'FootH':>5s} | {'Slip':>5s} | {'TauRMS':>6s} | {'KL':>7s} | {'LR':>8s}",
        flush=True,
    )
    print("-" * 120, flush=True)

    policy_id = args.policy_id or spec.policy_id_default
    t_loop0 = time.perf_counter()
    total_env_steps = 0
    for it in range(1, iterations + 1):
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
            print(f"[JIT] Compiled & completed iter 1 in {compile_s:.1f}s", flush=True)
        else:
            steady_fps_samples.append((args.num_envs * args.rollout_steps) / dt_it)

        steps_this_iter = args.num_envs * args.rollout_steps
        total_env_steps += steps_this_iter
        fps = steps_this_iter / dt_it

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

        row = {
            "iter": it,
            "max_iterations": iterations,
            "env_steps": total_env_steps,
            "fps": round(fps, 1),
            "ep_len": round(ep_len, 1),
            "ep_ret": round(ep_ret, 2),
            "step_reward": round(float(jnp.mean(info["reward"])), 3),
            "r_lin_vel": round(float(jnp.mean(info["r_lin_vel"])), 3),
            "r_vel_prog": round(float(jnp.mean(info["r_vel_prog"])), 3),
            "r_still": round(float(jnp.mean(info["r_still"])), 3),
            "r_upright": round(float(jnp.mean(info["r_upright"])), 3),
            "r_height": round(float(jnp.mean(info["r_height"])), 3),
            "r_gait": round(float(jnp.mean(info["r_gait"])), 3),
            "r_reg": round(float(jnp.mean(info["r_reg"])), 3),
            "base_z": round(float(jnp.mean(info["base_z"])), 4),
            "tilt_deg": round(float(jnp.mean(info["tilt_deg"])), 2),
            "vel_err": round(float(jnp.mean(info["vel_err"])), 3),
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

        if it >= max(10, iterations // 5) or it == iterations:
            surv_factor = min(1.0, ep_len / max(150.0, 0.72 * max_ep_steps))
            raw_track = (
                row["r_lin_vel"]
                + row["r_vel_prog"]
                + row["r_still"]
                + float(jnp.mean(info["r_ang_vel"]))
                + row["r_upright"]
                + row["r_height"]
                + row["r_gait"]
                + row["r_reg"]
            )
            track_score = surv_factor * raw_track if raw_track >= 0.0 else raw_track / max(surv_factor, 0.1)
            if track_score > best_score:
                best_score = track_score
                best_iter = it
                best_actor_weights = [(np.asarray(w).copy(), np.asarray(b).copy()) for (w, b) in pre_actor]
                best_obs_mean_np = np.asarray(pre_mean, dtype=np.float32).copy()
                best_obs_var_np = np.asarray(pre_var, dtype=np.float32).copy()

        if it == 1 or it % args.log_every == 0 or it == iterations:
            live_gpu = query_gpu_telemetry()
            peak_vram_mb = max(peak_vram_mb, float(live_gpu["mem_used_mb"]))
            print(
                f"{it:5d} | {total_env_steps:9d} | {fps:8.0f} | {ep_len:6.1f} | {row['step_reward']:6.2f} | "
                f"{row['tilt_deg']:5.1f} | {row['base_z']:5.3f} | {row['vel_err']:6.3f} | "
                f"{row['foot_h_max']:5.3f} | {row['slip_mps']:5.3f} | {row['torque_rms']:6.1f} | {approx_kl:7.5f} | {cur_lr:8.2e}",
                flush=True,
            )
        if args.save_every > 0 and it % args.save_every == 0 and best_actor_weights is not None and best_obs_mean_np is not None and best_obs_var_np is not None:
            export_actor_to_onnx(
                best_actor_weights,
                best_obs_mean_np,
                best_obs_var_np,
                out_dir / "policy_best_ckpt.onnx",
                graph_name=f"{policy_id}_ckpt",
            )
            (out_dir / "metrics_history_ckpt.json").write_text(
                json.dumps({"policy_id": policy_id, "best_iter": best_iter, "history": history}, indent=2),
                encoding="utf-8",
            )

    total_time = time.perf_counter() - t_loop0
    mean_steady_fps = float(np.mean(steady_fps_samples)) if steady_fps_samples else (total_env_steps / max(total_time, 1e-6))

    if best_actor_weights is not None and best_obs_mean_np is not None and best_obs_var_np is not None:
        actor_weights = best_actor_weights
        obs_mean_np = best_obs_mean_np
        obs_var_np = best_obs_var_np
        print(f"[Best] Selected iter {best_iter}/{iterations} (score={best_score:.3f})", flush=True)
    else:
        actor_weights = [(np.asarray(w).copy(), np.asarray(b).copy()) for (w, b) in params["actor"]]
        obs_mean_np = np.asarray(obs_mean, dtype=np.float32)
        obs_var_np = np.asarray(obs_var, dtype=np.float32)
        best_iter = iterations

    export_params = {
        "actor": [(jnp.asarray(w), jnp.asarray(b)) for (w, b) in actor_weights],
        "critic": params["critic"],
        "log_std": params["log_std"],
    }
    test_obs = np.random.RandomState(42).randn(32, obs_dim).astype(np.float32)
    jax_mean_out, _, _ = forward_ac(
        export_params,
        normalize_obs(jnp.asarray(test_obs), jnp.asarray(obs_mean_np), jnp.asarray(obs_var_np)),
        highest_precision=True,
    )
    onnx_path = out_dir / "policy.onnx"
    max_diff = export_actor_to_onnx(
        actor_weights,
        obs_mean_np,
        obs_var_np,
        onnx_path,
        graph_name=f"{policy_id}_policy",
        verify_inputs=test_obs,
        expected_outputs=np.asarray(jax_mean_out, dtype=np.float32),
    )
    assert max_diff < 1e-5, f"JAX-vs-ONNXRuntime max_diff {max_diff:.2e} exceeded 1e-5!"

    best_row = next((r for r in history if r["iter"] == best_iter), history[-1] if history else {})
    throughput = {
        "gpu_model": gpu_info["name"],
        "jit_compile_sec": round(compile_s, 2),
        "wall_clock_sec": round(total_time, 2),
        "mean_steps_per_sec": round(mean_steady_fps, 1),
        "total_env_steps": int(total_env_steps),
        "num_envs": int(args.num_envs),
        "iterations": iterations,
        "peak_vram_mb": round(peak_vram_mb, 1),
    }

    meta = {
        "policy_id": policy_id,
        "name": args.policy_name or spec.display_name,
        "model_id": spec.model_id,
        "source_repo": "local/rl_lab (MuJoCo MJX Cross-Embodiment PPO)",
        "license": "BSD-3-Clause",
        "obs_adapter": "unitree_rl_gym",
        "obs_dim": obs_dim,
        "single_obs_dim": single_obs_dim,
        "frame_stack": FRAME_STACK,
        "action_dim": action_dim,
        "control_hz": round(1.0 / control_dt, 2),
        "sim_dt": spec.sim_dt,
        "decimation": spec.decimation,
        "cycle_time": spec.cycle_time,
        "fall_min_z": spec.fall_min_z,
        "action_scale": list(spec.action_scale) if isinstance(spec.action_scale, (tuple, list)) else spec.action_scale,
        "ang_vel_scale": ANG_VEL_SCALE,
        "lin_vel_scale": 2.0,
        "dof_pos_scale": DOF_POS_SCALE,
        "dof_vel_scale": DOF_VEL_SCALE,
        "cmd_scale": list(CMD_SCALE),
        "clip_obs": CLIP_OBS,
        "clip_actions": CLIP_ACTIONS,
        "tau_limit": spec.tau_limit,
        "position_mode": spec.position_mode,
        "joint_names": list(spec.joint_names),
        "default_dof_pos": list(spec.default_dof_pos),
        "kps": list(spec.kps),
        "kds": list(spec.kds),
        "cmd_default": list(spec.cmd_default),
        "left_foot_body": spec.left_foot_body,
        "right_foot_body": spec.right_foot_body,
        "base_body": spec.base_body,
        "train_task": spec.gait_type,
        "train_iterations": iterations,
        "best_checkpoint_iter": int(best_iter),
        "train_num_envs": int(args.num_envs),
        "train_total_steps": int(total_env_steps),
        "train_elapsed_sec": round(total_time, 2),
        "onnx_verify_max_diff": float(f"{max_diff:.2e}"),
        "mjx_throughput": throughput,
        "reward_config": {k: v for k, v in asdict(spec).items() if k.startswith(("w_", "cmd_", "friction_", "payload_", "push_", "lin_vel_", "ang_vel_", "height_", "target_"))},
        "best_metrics": best_row,
        "final_metrics": history[-1] if history else {},
    }
    meta_path = out_dir / "policy_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_path = out_dir / "metrics_history.json"
    metrics_path.write_text(
        json.dumps(
            {
                "policy_id": policy_id,
                "embodiment": args.embodiment,
                "mjx_throughput": throughput,
                "best_checkpoint_iter": int(best_iter),
                "onnx_verify_max_diff": max_diff,
                "history": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 72, flush=True)
    print(f"[Done] {policy_id} trained in {total_time:.1f}s ({total_env_steps:,} steps, {mean_steady_fps:,.0f} steps/s)", flush=True)
    print(f"[ONNX] {onnx_path} | JAX-vs-ONNXRuntime max_diff = {max_diff:.2e} (< 1e-5 PASS)", flush=True)
    print(f"[Meta] {meta_path}", flush=True)
    print("=" * 72, flush=True)
    return {"onnx_path": str(onnx_path), "meta_path": str(meta_path), "max_diff": max_diff, "throughput": throughput, "best": best_row}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-Embodiment Pure-JAX MJX PPO Trainer")
    p.add_argument("--embodiment", type=str, choices=tuple(EMBODIMENT_SPECS.keys()), required=True)
    p.add_argument("--xml", type=str, default="", help="Optional pre-generated MJX XML path")
    p.add_argument("--dump-xml", type=str, default="", help="Build aligned mesh-free MJX XML to this path and exit")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--rollout-steps", type=int, default=24)
    p.add_argument("--episode-steps", type=int, default=500)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.0015)
    p.add_argument("--cmd-vx-max", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=40)
    p.add_argument("--solver", type=str, default="", choices=("", "newton", "cg", "pgs"))
    p.add_argument("--solver-iters", type=int, default=None)
    p.add_argument("--ls-iters", type=int, default=None)
    p.add_argument("--init-onnx", type=str, default="", help="Optional ONNX policy to warm-start actor + RMS")
    p.add_argument("--g1-polish", action="store_true", help="Apply tight velocity-tracking & anti-skate polish weights for G1")
    p.add_argument("--policy-id", type=str, default="")
    p.add_argument("--policy-name", type=str, default="")
    p.add_argument("--out-dir", type=str, default="rl_lab/outputs/xemb_run")
    return p.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.dump_xml:
        out_xml = build_aligned_mjx_xml(cli_args.embodiment, Path(cli_args.dump_xml))
        print(f"Built aligned MJX XML: {out_xml}")
    else:
        run_training(cli_args)
