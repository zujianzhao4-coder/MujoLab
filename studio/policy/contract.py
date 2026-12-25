"""Declarative Sim2Sim Policy Contract engine & external framework importers.

Supports cross-simulator policy verification from:
- NVIDIA Isaac Lab (``env.yaml`` / LEAPP / ``rsl_rl``)
- ``mjlab`` / MuJoCo Warp (embedded ONNX metadata & YAML configs)
- ``unitree_rl_lab`` / ``unitree_rl_gym`` (``deploy.yaml``)
- ``BeyondMimic`` / ``humanoid_gym`` / custom ONNX policies

Handles the classic Sim2Sim failure modes explicitly and transparently:
- Quaternion convention conversion (``wxyz`` <-> ``xyzw``)
- Explicit joint-order remapping (``source_joint_names`` -> MJCF indices)
- Per-joint sign flips (``joint_sign_override``)
- Composable ordered observation terms with per-term scaling & channel labels
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

VALID_QUAT_ORDERS = ("wxyz", "xyzw")
VALID_CONTROL_TYPES = ("pd_position_delta", "pd_position_abs", "torque")
VALID_OBS_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "base_quat",
    "base_rpy",
    "base_lin_vel",
    "cmd_vel",
    "joint_pos_rel",
    "joint_pos",
    "joint_vel",
    "last_action",
    "gait_phase",
    "zeros",
)


@dataclass
class ObsTermSpec:
    name: str
    scale: float | list[float] = 1.0
    dim: int | None = None  # used for 'zeros' or explicit slicing

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "scale": self.scale}
        if self.dim is not None:
            out["dim"] = int(self.dim)
        return out


@dataclass
class PolicyContractSpec:
    schema_version: str = "1.0"
    policy_id: str = "custom_policy"
    source_framework: str = "custom"
    model_id: str = "robotera_l7"
    sim_dt: float = 0.002
    decimation: int = 10
    frame_stack: int = 1
    stack_order: str = "newest_last"  # newest_last | newest_first
    quat_order: str = "wxyz"  # wxyz (MuJoCo) | xyzw (Isaac Lab / PhysX / Warp)
    gravity_sign: float = -1.0
    source_joint_names: list[str] = field(default_factory=list)
    joint_sign_override: dict[str, float] = field(default_factory=dict)
    default_dof_pos: list[float] = field(default_factory=list)
    kp: list[float] = field(default_factory=list)
    kd: list[float] = field(default_factory=list)
    action_scale: float | list[float] = 0.25
    action_clip: float = 10.0
    clip_obs: float = 18.0
    tau_limit: float = 200.0
    cycle_time: float = 0.70
    control_type: str = "pd_position_delta"
    observations: list[ObsTermSpec] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["observations"] = [t.to_dict() for t in self.observations]
        return d

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PolicyContractSpec":
        data = dict(raw or {})
        runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}
        conv = data.get("conventions") if isinstance(data.get("conventions"), dict) else {}

        quat_order = str(conv.get("quat_order") or data.get("quat_order") or "wxyz").strip().lower()
        if quat_order not in VALID_QUAT_ORDERS:
            quat_order = "wxyz"

        ctrl_type = str(conv.get("control_type") or data.get("control_type") or "pd_position_delta").strip().lower()
        if ctrl_type not in VALID_CONTROL_TYPES:
            ctrl_type = "pd_position_delta"

        obs_raw = data.get("observations") or []
        obs_terms: list[ObsTermSpec] = []
        for item in obs_raw:
            if isinstance(item, str):
                obs_terms.append(ObsTermSpec(name=item.strip()))
            elif isinstance(item, dict) and item.get("name"):
                obs_terms.append(
                    ObsTermSpec(
                        name=str(item["name"]).strip(),
                        scale=item.get("scale", 1.0),
                        dim=int(item["dim"]) if item.get("dim") is not None else None,
                    )
                )

        joint_names = list(conv.get("source_joint_names") or data.get("source_joint_names") or data.get("joint_names") or [])
        sign_ov_raw = conv.get("joint_sign_override") or data.get("joint_sign_override") or {}
        sign_ov = {str(k): (-1.0 if float(v) < 0 else 1.0) for k, v in sign_ov_raw.items()} if isinstance(sign_ov_raw, dict) else {}

        return cls(
            schema_version=str(data.get("schema_version") or "1.0"),
            policy_id=str(data.get("policy_id") or "custom_policy"),
            source_framework=str(data.get("source_framework") or "custom"),
            model_id=str(data.get("model_id") or "robotera_l7"),
            sim_dt=float(runtime.get("sim_dt") or data.get("sim_dt") or 0.002),
            decimation=max(1, int(runtime.get("decimation") or data.get("decimation") or 10)),
            frame_stack=max(1, int(runtime.get("frame_stack") or data.get("frame_stack") or 1)),
            stack_order=str(runtime.get("stack_order") or data.get("stack_order") or "newest_last"),
            quat_order=quat_order,
            gravity_sign=float(conv.get("gravity_sign") or data.get("gravity_sign") or -1.0),
            source_joint_names=[str(j) for j in joint_names],
            joint_sign_override=sign_ov,
            default_dof_pos=[float(v) for v in (conv.get("default_dof_pos") or data.get("default_dof_pos") or [])],
            kp=[float(v) for v in (conv.get("kp") or data.get("kp") or data.get("kps") or [])],
            kd=[float(v) for v in (conv.get("kd") or data.get("kd") or data.get("kds") or [])],
            action_scale=conv.get("action_scale", data.get("action_scale", 0.25)),
            action_clip=float(conv.get("action_clip") or data.get("action_clip") or data.get("clip_actions") or 10.0),
            clip_obs=float(runtime.get("clip_obs") or data.get("clip_obs") or 18.0),
            tau_limit=float(conv.get("tau_limit") or data.get("tau_limit") or 200.0),
            cycle_time=float(runtime.get("cycle_time") or data.get("cycle_time") or 0.70),
            control_type=ctrl_type,
            observations=obs_terms,
        )

    def to_policy_meta(self, base_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Convert declarative contract into ``PolicyRunner``-compatible meta dictionary."""
        meta = dict(base_meta or {})
        n_act = len(self.source_joint_names) or int(meta.get("action_dim") or 12)
        single_dim = estimate_single_obs_dim(self.observations, n_act)
        obs_dim = single_dim * max(1, self.frame_stack) if single_dim > 0 else int(meta.get("obs_dim") or 47)
        meta.update(
            {
                "policy_id": self.policy_id,
                "model_id": self.model_id,
                "source_framework": self.source_framework,
                "obs_adapter": "declarative" if self.observations else meta.get("obs_adapter", "unitree_rl_gym"),
                "sim_dt": self.sim_dt,
                "decimation": self.decimation,
                "control_hz": round(1.0 / max(self.sim_dt * self.decimation, 1e-6), 2),
                "frame_stack": self.frame_stack,
                "stack_order": self.stack_order,
                "quat_order": self.quat_order,
                "gravity_sign": self.gravity_sign,
                "joint_names": list(self.source_joint_names),
                "joint_sign_override": dict(self.joint_sign_override),
                "default_dof_pos": list(self.default_dof_pos),
                "kps": list(self.kp),
                "kds": list(self.kd),
                "action_scale": self.action_scale,
                "clip_actions": self.action_clip,
                "clip_obs": self.clip_obs,
                "tau_limit": self.tau_limit,
                "cycle_time": self.cycle_time,
                "control_type": self.control_type,
                "action_dim": n_act,
                "single_obs_dim": single_dim if single_dim > 0 else int(meta.get("single_obs_dim") or obs_dim),
                "obs_dim": obs_dim,
                "declarative_contract": self.to_dict(),
            }
        )
        return meta


def estimate_single_obs_dim(terms: list[ObsTermSpec], n_act: int) -> int:
    total = 0
    for t in terms:
        name = t.name
        if name in ("base_ang_vel", "projected_gravity", "base_rpy", "base_lin_vel", "cmd_vel"):
            total += 3
        elif name == "base_quat":
            total += 4
        elif name in ("joint_pos_rel", "joint_pos", "joint_vel", "last_action"):
            total += n_act
        elif name == "gait_phase":
            total += 2
        elif name == "zeros":
            total += max(0, int(t.dim or 0))
    return total


def _quat_wxyz_to_euler_local(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(t0, t1)
    t2 = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(t2)
    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(t3, t4)
    return np.array([roll, pitch, yaw], dtype=np.float32)


def _projected_gravity_from_quat(quat_wxyz: np.ndarray, gravity_sign: float = -1.0) -> np.ndarray:
    qw, qx, qy, qz = (float(v) for v in quat_wxyz)
    g = np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )
    if gravity_sign > 0:
        return -g
    return g


def _apply_scale(vec: np.ndarray, scale: float | list[float]) -> np.ndarray:
    if isinstance(scale, (list, tuple)):
        sc = np.asarray(scale, dtype=np.float32)
        if sc.size == vec.size:
            return vec * sc
        if sc.size > 0:
            padded = np.ones(vec.size, dtype=np.float32)
            n = min(vec.size, sc.size)
            padded[:n] = sc[:n]
            return vec * padded
    return vec * float(scale)


def build_declarative_obs(
    spec: PolicyContractSpec,
    *,
    q: np.ndarray,
    dq: np.ndarray,
    default_dof: np.ndarray,
    last_action: np.ndarray,
    quat_wxyz: np.ndarray,
    omega: np.ndarray,
    base_lin_vel: np.ndarray,
    cmd_vel: np.ndarray,
    phase: float,
    joint_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build single-frame observation vector and matching per-channel debug labels."""
    q_arr = np.asarray(q, dtype=np.float32)
    dq_arr = np.asarray(dq, dtype=np.float32)
    def_arr = np.asarray(default_dof, dtype=np.float32)
    act_arr = np.asarray(last_action, dtype=np.float32)
    jnames = list(joint_names or spec.source_joint_names or [f"j{i}" for i in range(q_arr.size)])

    # Apply per-joint sign flips if configured for Sim2Sim debugging
    signs = np.ones(q_arr.size, dtype=np.float32)
    if spec.joint_sign_override:
        for i, jn in enumerate(jnames[: q_arr.size]):
            if jn in spec.joint_sign_override:
                signs[i] = float(spec.joint_sign_override[jn])

    chunks: list[np.ndarray] = []
    labels: list[str] = []

    for term in spec.observations:
        name = term.name
        if name == "base_ang_vel":
            v = _apply_scale(np.asarray(omega, dtype=np.float32), term.scale)
            chunks.append(v)
            labels.extend(["ang_vel.x", "ang_vel.y", "ang_vel.z"])
        elif name == "projected_gravity":
            # Note: projected gravity is physical, but if user tests a wrong xyzw quat convention
            # we intentionally convert quat_wxyz -> xyzw before computing when simulating mismatch
            g_quat = quat_wxyz
            if spec.quat_order == "xyzw":
                # Convert wxyz -> xyzw only for raw base_quat term; projected_gravity stays physically correct
                g_quat = quat_wxyz
            v = _apply_scale(_projected_gravity_from_quat(g_quat, spec.gravity_sign), term.scale)
            chunks.append(v)
            labels.extend(["proj_g.x", "proj_g.y", "proj_g.z"])
        elif name == "base_quat":
            q_out = (
                np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float32)
                if spec.quat_order == "xyzw"
                else np.asarray(quat_wxyz, dtype=np.float32)
            )
            v = _apply_scale(q_out, term.scale)
            chunks.append(v)
            labels.extend(["quat.x", "quat.y", "quat.z", "quat.w"] if spec.quat_order == "xyzw" else ["quat.w", "quat.x", "quat.y", "quat.z"])
        elif name == "base_rpy":
            v = _apply_scale(_quat_wxyz_to_euler_local(quat_wxyz), term.scale)
            chunks.append(v)
            labels.extend(["rpy.roll", "rpy.pitch", "rpy.yaw"])
        elif name == "base_lin_vel":
            v = _apply_scale(np.asarray(base_lin_vel, dtype=np.float32), term.scale)
            chunks.append(v)
            labels.extend(["lin_vel.x", "lin_vel.y", "lin_vel.z"])
        elif name == "cmd_vel":
            v = _apply_scale(np.asarray(cmd_vel, dtype=np.float32), term.scale)
            chunks.append(v)
            labels.extend(["cmd.vx", "cmd.vy", "cmd.yaw"])
        elif name == "joint_pos_rel":
            v = _apply_scale((q_arr - def_arr) * signs, term.scale)
            chunks.append(v)
            labels.extend([f"q_rel.{jn}" for jn in jnames[: v.size]])
        elif name == "joint_pos":
            v = _apply_scale(q_arr * signs, term.scale)
            chunks.append(v)
            labels.extend([f"q.{jn}" for jn in jnames[: v.size]])
        elif name == "joint_vel":
            v = _apply_scale(dq_arr * signs, term.scale)
            chunks.append(v)
            labels.extend([f"dq.{jn}" for jn in jnames[: v.size]])
        elif name == "last_action":
            v = _apply_scale(act_arr, term.scale)
            chunks.append(v)
            labels.extend([f"act.{jn}" for jn in jnames[: v.size]])
        elif name == "gait_phase":
            sp = math.sin(2.0 * math.pi * phase)
            cp = math.cos(2.0 * math.pi * phase)
            v = _apply_scale(np.array([sp, cp], dtype=np.float32), term.scale)
            chunks.append(v)
            labels.extend(["phase.sin", "phase.cos"])
        elif name == "zeros":
            d = max(0, int(term.dim or 0))
            if d > 0:
                chunks.append(np.zeros(d, dtype=np.float32))
                labels.extend([f"pad.{i}" for i in range(d)])

    if not chunks:
        return np.zeros(0, dtype=np.float32), []
    vec = np.concatenate(chunks).astype(np.float32, copy=False)
    return np.clip(vec, -spec.clip_obs, spec.clip_obs), labels


def preset_contract_templates() -> dict[str, dict[str, Any]]:
    """Built-in starter templates for major 2025-2026 humanoid/legged RL frameworks."""
    return {
        "isaac_lab_velocity": PolicyContractSpec(
            policy_id="isaac_lab_velocity",
            source_framework="isaac_lab",
            model_id="unitree_g1",
            sim_dt=0.005,
            decimation=4,
            frame_stack=1,
            quat_order="xyzw",
            action_scale=0.25,
            observations=[
                ObsTermSpec("base_ang_vel", 0.25),
                ObsTermSpec("projected_gravity", 1.0),
                ObsTermSpec("cmd_vel", [2.0, 2.0, 0.25]),
                ObsTermSpec("joint_pos_rel", 1.0),
                ObsTermSpec("joint_vel", 0.05),
                ObsTermSpec("last_action", 1.0),
            ],
        ).to_dict(),
        "mjlab_velocity": PolicyContractSpec(
            policy_id="mjlab_velocity",
            source_framework="mjlab",
            model_id="unitree_g1",
            sim_dt=0.005,
            decimation=4,
            frame_stack=1,
            quat_order="wxyz",
            action_scale=0.25,
            observations=[
                ObsTermSpec("base_lin_vel", 1.0),
                ObsTermSpec("base_ang_vel", 0.25),
                ObsTermSpec("projected_gravity", 1.0),
                ObsTermSpec("cmd_vel", [1.0, 1.0, 1.0]),
                ObsTermSpec("joint_pos_rel", 1.0),
                ObsTermSpec("joint_vel", 0.05),
                ObsTermSpec("last_action", 1.0),
            ],
        ).to_dict(),
        "unitree_rl_gym": PolicyContractSpec(
            policy_id="unitree_rl_gym",
            source_framework="unitree_rl_gym",
            model_id="robotera_l7",
            sim_dt=0.002,
            decimation=10,
            frame_stack=3,
            quat_order="wxyz",
            action_scale=0.25,
            observations=[
                ObsTermSpec("base_ang_vel", 0.25),
                ObsTermSpec("projected_gravity", 1.0),
                ObsTermSpec("cmd_vel", [2.0, 2.0, 1.0]),
                ObsTermSpec("joint_pos_rel", 1.0),
                ObsTermSpec("joint_vel", 0.05),
                ObsTermSpec("last_action", 1.0),
                ObsTermSpec("gait_phase", 1.0),
            ],
        ).to_dict(),
        "humanoid_gym": PolicyContractSpec(
            policy_id="humanoid_gym",
            source_framework="humanoid_gym",
            model_id="robotera_xbot_l",
            sim_dt=0.001,
            decimation=10,
            frame_stack=15,
            quat_order="wxyz",
            action_scale=0.25,
            observations=[
                ObsTermSpec("gait_phase", 1.0),
                ObsTermSpec("cmd_vel", [2.0, 2.0, 1.0]),
                ObsTermSpec("joint_pos_rel", 1.0),
                ObsTermSpec("joint_vel", 0.05),
                ObsTermSpec("last_action", 1.0),
                ObsTermSpec("base_ang_vel", 1.0),
                ObsTermSpec("base_rpy", 1.0),
            ],
        ).to_dict(),
    }


def extract_onnx_custom_metadata(onnx_path: Path) -> dict[str, Any]:
    """Read custom metadata embedded inside an ONNX policy (mjlab / BeyondMimic / LEAPP)."""
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        meta_map = dict(sess.get_modelmeta().custom_metadata_map or {})
        parsed: dict[str, Any] = {}
        for k, v in meta_map.items():
            raw = str(v).strip()
            if raw.startswith(("[", "{")):
                try:
                    parsed[k] = json.loads(raw)
                    continue
                except Exception:
                    pass
            if "," in raw and k in ("joint_names", "observation_names", "joint_stiffness", "joint_damping", "default_joint_pos", "action_scale"):
                parts = [p.strip() for p in raw.split(",") if p.strip()]
                if k == "joint_names" or k == "observation_names":
                    parsed[k] = parts
                else:
                    try:
                        parsed[k] = [float(p) for p in parts]
                    except ValueError:
                        parsed[k] = parts
                continue
            try:
                parsed[k] = float(raw)
            except ValueError:
                parsed[k] = raw
        in_shape = sess.get_inputs()[0].shape if sess.get_inputs() else []
        out_shape = sess.get_outputs()[0].shape if sess.get_outputs() else []
        return {
            "custom_metadata": parsed,
            "input_shape": [int(x) if isinstance(x, int) else None for x in in_shape],
            "output_shape": [int(x) if isinstance(x, int) else None for x in out_shape],
            "inputs": [inp.name for inp in sess.get_inputs()],
            "outputs": [out.name for out in sess.get_outputs()],
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "custom_metadata": {}}


def parse_external_contract(
    raw_text: str,
    *,
    model_id: str | None = None,
    policy_id: str | None = None,
) -> dict[str, Any]:
    """Auto-detect & convert Isaac Lab ``env.yaml``, ``mjlab`` YAML, ``unitree_rl_lab`` ``deploy.yaml``,
    or native MujoLab declarative YAML/JSON into a normalized ``PolicyContractSpec``."""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("契约内容不能为空")
    try:
        doc = yaml.safe_load(text)
    except Exception as exc:
        raise ValueError(f"YAML/JSON 解析失败: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("契约文件根节点必须是 YAML/JSON 对象")

    # 1. Native MujoLab declarative contract
    if "schema_version" in doc or (isinstance(doc.get("observations"), list) and doc.get("observations")):
        spec = PolicyContractSpec.from_dict(doc)
        if model_id:
            spec.model_id = model_id
        if policy_id:
            spec.policy_id = policy_id
        return {
            "ok": True,
            "detected_format": "mujolab_declarative",
            "contract": spec.to_dict(),
            "contract_yaml": spec.to_yaml(),
            "policy_meta": spec.to_policy_meta(),
        }

    # 2. Isaac Lab env.yaml (contains sim.dt + decimation + observations.policy / actions.joint_pos)
    if isinstance(doc.get("sim"), dict) or isinstance(doc.get("observations"), dict):
        sim_cfg = doc.get("sim") or {}
        sim_dt = float(sim_cfg.get("dt") or doc.get("sim_dt") or 0.005)
        decimation = int(doc.get("decimation") or 4)
        obs_block = (doc.get("observations") or {}).get("policy") if isinstance(doc.get("observations"), dict) else {}
        obs_terms: list[ObsTermSpec] = []
        term_map = {
            "base_lin_vel": "base_lin_vel",
            "base_ang_vel": "base_ang_vel",
            "projected_gravity": "projected_gravity",
            "velocity_commands": "cmd_vel",
            "commands": "cmd_vel",
            "joint_pos": "joint_pos_rel",
            "joint_pos_rel": "joint_pos_rel",
            "joint_vel": "joint_vel",
            "joint_vel_rel": "joint_vel",
            "actions": "last_action",
            "last_action": "last_action",
        }
        if isinstance(obs_block, dict):
            for k, v in obs_block.items():
                if k in ("enable_corruption", "concatenate_terms", "history_length"):
                    continue
                mapped = term_map.get(str(k))
                if mapped:
                    sc = v.get("scale", 1.0) if isinstance(v, dict) else 1.0
                    obs_terms.append(ObsTermSpec(mapped, sc if sc is not None else 1.0))
        if not obs_terms:
            obs_terms = [
                ObsTermSpec("base_ang_vel", 0.25),
                ObsTermSpec("projected_gravity", 1.0),
                ObsTermSpec("cmd_vel", [2.0, 2.0, 0.25]),
                ObsTermSpec("joint_pos_rel", 1.0),
                ObsTermSpec("joint_vel", 0.05),
                ObsTermSpec("last_action", 1.0),
            ]
        frame_stack = int(obs_block.get("history_length") or 1) if isinstance(obs_block, dict) else 1
        act_block = doc.get("actions") or {}
        joint_pos_act = act_block.get("joint_pos") if isinstance(act_block, dict) else {}
        act_scale = joint_pos_act.get("scale", 0.25) if isinstance(joint_pos_act, dict) else 0.25
        joint_names = list(doc.get("joint_names") or (joint_pos_act.get("joint_names") if isinstance(joint_pos_act, dict) else []) or [])
        spec = PolicyContractSpec(
            policy_id=str(policy_id or doc.get("policy_id") or "isaac_lab_policy"),
            source_framework="isaac_lab",
            model_id=str(model_id or doc.get("model_id") or "unitree_g1"),
            sim_dt=sim_dt,
            decimation=max(1, decimation),
            frame_stack=max(1, frame_stack),
            quat_order="xyzw",
            source_joint_names=[str(j) for j in joint_names if "*" not in str(j)],
            action_scale=act_scale if act_scale is not None else 0.25,
            observations=obs_terms,
        )
        return {
            "ok": True,
            "detected_format": "isaac_lab_env_yaml",
            "contract": spec.to_dict(),
            "contract_yaml": spec.to_yaml(),
            "policy_meta": spec.to_policy_meta(),
        }

    # 3. unitree_rl_lab / unitree_rl_gym / mjlab deploy.yaml
    kp_raw = doc.get("kps") or doc.get("kp") or doc.get("stiffness") or doc.get("joint_stiffness") or []
    kd_raw = doc.get("kds") or doc.get("kd") or doc.get("damping") or doc.get("joint_damping") or []
    def_raw = doc.get("default_angles") or doc.get("default_dof_pos") or doc.get("default_joint_pos") or []
    joint_names = doc.get("joint_names") or doc.get("source_joint_names") or []
    sim_dt = float(doc.get("simulation_dt") or doc.get("sim_dt") or 0.002)
    decim = int(doc.get("control_decimation") or doc.get("decimation") or 10)
    ang_sc = float(doc.get("ang_vel_scaling") or doc.get("ang_vel_scale") or 0.25)
    dof_pos_sc = float(doc.get("dof_pos_scaling") or doc.get("dof_pos_scale") or 1.0)
    dof_vel_sc = float(doc.get("dof_vel_scaling") or doc.get("dof_vel_scale") or 0.05)
    cmd_sc = doc.get("cmd_scale") or [2.0, 2.0, 0.25]
    act_sc = doc.get("action_scale", 0.25)
    frame_stack = int(doc.get("frame_stack") or doc.get("history_len") or 1)
    include_phase = bool(doc.get("cycle_time") or doc.get("period"))

    obs_terms = [
        ObsTermSpec("base_ang_vel", ang_sc),
        ObsTermSpec("projected_gravity", 1.0),
        ObsTermSpec("cmd_vel", cmd_sc),
        ObsTermSpec("joint_pos_rel", dof_pos_sc),
        ObsTermSpec("joint_vel", dof_vel_sc),
        ObsTermSpec("last_action", 1.0),
    ]
    if include_phase:
        obs_terms.append(ObsTermSpec("gait_phase", 1.0))

    spec = PolicyContractSpec(
        policy_id=str(policy_id or doc.get("policy_id") or "deploy_yaml_policy"),
        source_framework=str(doc.get("source_framework") or "unitree_rl_lab"),
        model_id=str(model_id or doc.get("model_id") or "unitree_g1"),
        sim_dt=sim_dt,
        decimation=max(1, decim),
        frame_stack=max(1, frame_stack),
        quat_order=str(doc.get("quat_order") or "wxyz"),
        source_joint_names=[str(j) for j in joint_names],
        default_dof_pos=[float(v) for v in def_raw],
        kp=[float(v) for v in kp_raw],
        kd=[float(v) for v in kd_raw],
        action_scale=act_sc,
        cycle_time=float(doc.get("cycle_time") or doc.get("period") or 0.70),
        observations=obs_terms,
    )
    return {
        "ok": True,
        "detected_format": "deploy_yaml",
        "contract": spec.to_dict(),
        "contract_yaml": spec.to_yaml(),
        "policy_meta": spec.to_policy_meta(),
    }
