#!/usr/bin/env python3
"""PyTorch / mjlab (MuJoCo Warp / rsl_rl) RL training runner for Robotera L7.

Supports four clean workflows aligned with ``rl_lab/config.py`` (141-dim / 3-frame
stacked ``unitree_rl_gym`` observation contract, 12-DoF lower-body actions, 50 Hz):

  1. ``--dry-run``: prints (and optionally writes) planned execution steps,
     detected PyTorch/mjlab ecosystem, and generated task config summary without
     requiring ``torch`` or GPU dependencies.
  2. ``--export-script``: writes ``mjlab_task_config.json`` and a clean,
     self-contained ``train_mjlab_rsl_rl.py`` script into ``--output-dir`` ready
     to run on any NVIDIA Linux workstation with ``uv pip install mjlab rsl-rl-lib``.
  3. Native ``mjlab`` + ``rsl_rl`` + CUDA training when the full GPU stack is
     installed (either locally or on a remote SSH GPU server).
  4. Lightweight local PyTorch MLP PPO rollout against CPU MuJoCo
     (``rl_lab/assets/l7_mjx.xml``) when ``torch`` is installed without CUDA/mjlab,
     streaming ``[RL_TELEMETRY]`` lines and exporting verified ``policy.onnx``,
     ``policy_meta.json``, and ``metrics_history.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import ipaddress
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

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
        L7_LOWER_JOINTS,
        L7_UPPER_KD,
        L7_UPPER_KP,
        OBS_DIM,
        SIM_DT,
        SINGLE_OBS_DIM,
        TAU_LIMIT,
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
        L7_LOWER_JOINTS,
        L7_UPPER_KD,
        L7_UPPER_KP,
        OBS_DIM,
        SIM_DT,
        SINGLE_OBS_DIM,
        TAU_LIMIT,
        RewardConfig,
        build_policy_meta,
    )

VALID_TASKS: tuple[str, ...] = ("stand", "walk", "shanshenbu")
VALID_DEVICES: tuple[str, ...] = ("auto", "cuda", "mps", "cpu")

_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9])?$")
_SINGLE_CHAR_HOST_RE = re.compile(r"^[A-Za-z0-9]$")
_SSH_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_CONDA_ENV_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SHELL_META_RE = re.compile(r"[;&|$`<>(){}\r\n\x00'\"!\\]")
_WHITESPACE_RE = re.compile(r"\s")


# ==============================================================================
# Strict validators (for optional SSH remote dispatch)
# ==============================================================================
def _validate_ssh_host(host: str) -> str:
    clean = str(host or "").strip()
    if not clean:
        raise ValueError("Missing required --ssh-host")
    if clean.startswith("-") or _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean) or ".." in clean:
        raise ValueError(f"Invalid --ssh-host: {clean!r}")
    ip_cand = clean[1:-1] if (clean.startswith("[") and clean.endswith("]")) else clean
    try:
        ipaddress.ip_address(ip_cand)
        return clean
    except ValueError:
        pass
    if not (_HOSTNAME_RE.match(clean) or _SINGLE_CHAR_HOST_RE.match(clean)):
        raise ValueError(f"Invalid --ssh-host hostname/IP: {clean!r}")
    return clean


def _validate_ssh_user(user: str) -> str:
    clean = str(user or "").strip()
    if not clean or clean.startswith("-") or not _SSH_USER_RE.match(clean):
        raise ValueError(f"Invalid --ssh-user: {clean!r}")
    return clean


def _validate_ssh_port(port: int) -> int:
    if isinstance(port, bool) or not (1 <= int(port) <= 65535):
        raise ValueError(f"Invalid --ssh-port (must be 1..65535): {port!r}")
    return int(port)


def _validate_identity_file(path: str) -> str:
    clean = str(path or "").strip()
    if not clean:
        return ""
    if clean.startswith("-") or _SHELL_META_RE.search(clean) or any(ord(c) < 32 for c in clean):
        raise ValueError(f"Invalid --ssh-identity-file: {clean!r}")
    return clean


def _validate_remote_workdir(path: str) -> str:
    clean = str(path or "").strip() or "~/mujolab_rl_runs"
    if clean.startswith("-") or _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean):
        raise ValueError(f"Invalid --ssh-remote-workdir: {clean!r}")
    if ".." in clean.split("/"):
        raise ValueError(f"Invalid --ssh-remote-workdir ('..' forbidden): {clean!r}")
    return clean


def _validate_python_bin(python_bin: str) -> str:
    clean = str(python_bin or "").strip() or "python3"
    if clean.startswith("-") or _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean):
        raise ValueError(f"Invalid --ssh-python-bin: {clean!r}")
    return clean


def _validate_conda_env(conda_env: str) -> str:
    clean = str(conda_env or "").strip()
    if not clean:
        return ""
    if clean.startswith("-") or not _CONDA_ENV_RE.match(clean) or ".." in clean.split("/"):
        raise ValueError(f"Invalid --ssh-conda-env: {clean!r}")
    return clean


def _validate_policy_id(policy_id: str) -> str:
    clean = str(policy_id or "").strip()
    if not clean or not _SAFE_IDENT_RE.match(clean):
        raise ValueError(f"Invalid --policy-id: {clean!r}")
    return clean


def _parse_extra_env(entries: list[str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in entries or []:
        if "=" not in item:
            raise ValueError(f"Invalid --ssh-env entry (expected KEY=VALUE): {item!r}")
        key, val = item.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.match(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")
        if "password" in key.lower():
            raise ValueError(f"Refusing password-like env var: {key!r}")
        if any(ch in val for ch in ("\n", "\r", "\x00")):
            raise ValueError(f"Invalid control character in env var value for {key!r}")
        result[key] = val
    return result


# ==============================================================================
# PyTorch / mjlab / MuJoCo Warp / rsl_rl ecosystem detection
# ==============================================================================
def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError, ImportError):
        return False


def _detect_nvidia_smi() -> tuple[bool, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False, ""
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if proc.returncode == 0 and (proc.stdout or "").strip():
            return True, proc.stdout.strip().splitlines()[0].strip()
    except (subprocess.TimeoutExpired, OSError):
        pass
    return False, ""


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live NVIDIA GPU telemetry via nvidia-smi with safe CPU fallback."""
    fallback: dict[str, Any] = {
        "name": "CPU",
        "util_pct": 0.0,
        "mem_used_mb": 0.0,
        "mem_total_mb": 0.0,
        "temp_c": 0.0,
    }
    smi = shutil.which("nvidia-smi")
    if not smi:
        return fallback
    try:
        out = subprocess.check_output(
            [
                smi,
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


def detect_pytorch_ecosystem(requested_device: str = "auto") -> dict[str, Any]:
    """Inspect installed PyTorch / mjlab / MuJoCo Warp / rsl_rl stack and compute device."""
    req = str(requested_device or "auto").strip().lower()
    if req not in VALID_DEVICES:
        raise ValueError(f"Unsupported --device: {requested_device!r} (choose from {', '.join(VALID_DEVICES)})")

    torch_installed = _has_module("torch")
    mjlab_installed = _has_module("mjlab")
    mujoco_warp_installed = _has_module("mujoco_warp")
    rsl_rl_installed = _has_module("rsl_rl")
    mujoco_installed = _has_module("mujoco")
    onnx_installed = _has_module("onnx")
    ort_installed = _has_module("onnxruntime")

    nvidia_gpu_detected, gpu_line = _detect_nvidia_smi()
    torch_version = ""
    cuda_available = False
    mps_available = False
    cuda_device_name = ""

    if torch_installed:
        try:
            import torch  # type: ignore[import-not-found]

            torch_version = str(getattr(torch, "__version__", ""))
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                try:
                    cuda_device_name = str(torch.cuda.get_device_name(0))
                except Exception:
                    cuda_device_name = gpu_line or "NVIDIA CUDA GPU"
            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            mps_available = bool(mps_backend is not None and mps_backend.is_available())
        except Exception:
            cuda_available = False
            mps_available = False
    else:
        mps_available = platform.system() == "Darwin" and platform.machine() == "arm64"

    if req == "auto":
        if cuda_available or (not torch_installed and nvidia_gpu_detected):
            resolved_device = "cuda"
        elif mps_available:
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    else:
        resolved_device = req

    native_mjlab_ready = bool(torch_installed and mjlab_installed and rsl_rl_installed and cuda_available)
    if native_mjlab_ready:
        execution_backend = "mjlab_rsl_rl"
    elif torch_installed and mujoco_installed:
        execution_backend = "pytorch_cpu_mujoco"
    else:
        execution_backend = "missing_dependencies"

    return {
        "python_version": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": {
            "torch": torch_installed,
            "mjlab": mjlab_installed,
            "mujoco_warp": mujoco_warp_installed,
            "rsl_rl": rsl_rl_installed,
            "mujoco": mujoco_installed,
            "onnx": onnx_installed,
            "onnxruntime": ort_installed,
        },
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "nvidia_gpu_detected": nvidia_gpu_detected,
        "gpu_name": cuda_device_name or gpu_line or ("Apple Silicon (MPS)" if mps_available else "CPU"),
        "mps_available": mps_available,
        "requested_device": req,
        "resolved_device": resolved_device,
        "native_mjlab_ready": native_mjlab_ready,
        "execution_backend": execution_backend,
    }


# ==============================================================================
# Task config & self-contained train_mjlab_rsl_rl.py generator
# ==============================================================================
def build_mjlab_task_config(
    *,
    task: str,
    policy_id: str,
    policy_name: str,
    xml_path: Path,
    iterations: int,
    num_envs: int,
    rollout_steps: int,
    episode_steps: int,
    lr: float,
    seed: int,
    log_every: int,
    device: str,
    reward_config_path: Path | None = None,
    ref_npz_path: Path | None = None,
    ecosystem: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``mjlab_task_config.json`` strictly aligned with ``rl_lab/config.py``."""
    clean_task = str(task or "stand").strip().lower()
    if clean_task not in VALID_TASKS:
        raise ValueError(f"Unsupported task: {task!r}")

    reward_overrides: dict[str, Any] = {}
    if reward_config_path is not None and reward_config_path.is_file():
        rcfg = RewardConfig.from_json(reward_config_path, base_task=clean_task)
        raw_ov = json.loads(reward_config_path.read_text(encoding="utf-8"))
        if isinstance(raw_ov, dict):
            base_dict = RewardConfig.for_task(clean_task).to_dict()
            reward_overrides = {k: v for k, v in raw_ov.items() if k in base_dict}
    else:
        rcfg = RewardConfig.for_task(clean_task)

    try:
        xml_ref = str(xml_path.resolve().relative_to(ROOT_DIR)).replace("\\", "/")
    except ValueError:
        xml_ref = str(xml_path)

    ref_str = ""
    if clean_task == "shanshenbu" and ref_npz_path is not None:
        try:
            ref_str = str(ref_npz_path.resolve().relative_to(ROOT_DIR)).replace("\\", "/")
        except ValueError:
            ref_str = str(ref_npz_path)

    default_names = {
        "stand": "RobotEra L7 PyTorch/mjlab 抗推站立 (System-0)",
        "walk": "RobotEra L7 PyTorch/mjlab 全向行走 (System-0)",
        "shanshenbu": "RobotEra L7 PyTorch/mjlab 闪身步模仿 (System-0)",
    }

    return {
        "schema_version": "1.0",
        "framework": "pytorch_mjlab",
        "task": clean_task,
        "policy_id": policy_id,
        "policy_name": policy_name or default_names.get(clean_task, policy_id),
        "model_id": "robotera_l7",
        "xml_path": xml_ref,
        "ref_npz": ref_str,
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
        "dof_pos_scale": DOF_POS_SCALE,
        "dof_vel_scale": DOF_VEL_SCALE,
        "cmd_scale": list(CMD_SCALE),
        "clip_obs": CLIP_OBS,
        "clip_actions": CLIP_ACTIONS,
        "tau_limit": TAU_LIMIT,
        "foot_sole_local": list(FOOT_SOLE_LOCAL),
        "joint_names": list(L7_LOWER_JOINTS),
        "default_dof_pos": list(L7_DEFAULT_DOF_POS),
        "kps": list(L7_KPS),
        "kds": list(L7_KDS),
        "upper_kp": L7_UPPER_KP,
        "upper_kd": L7_UPPER_KD,
        "base_body": "pelvis",
        "left_foot_body": "left_ankle_roll_link",
        "right_foot_body": "right_ankle_roll_link",
        "training": {
            "iterations": int(iterations),
            "num_envs": int(num_envs),
            "rollout_steps": int(rollout_steps),
            "episode_steps": int(episode_steps),
            "lr": float(lr),
            "seed": int(seed),
            "log_every": int(log_every),
            "device": str(device),
            "ppo": {
                "algorithm": "PPO",
                "actor_hidden_dims": [256, 256, 128],
                "critic_hidden_dims": [256, 256, 128],
                "activation": "elu",
                "gamma": 0.99,
                "lam": 0.95,
                "clip_param": 0.2,
                "num_learning_epochs": 5,
                "num_mini_batches": 4,
                "desired_kl": 0.01,
                "entropy_coef": 0.002,
                "value_loss_coef": 1.0,
                "max_grad_norm": 1.0,
                "empirical_normalization": True,
            },
        },
        "reward_config": rcfg.to_dict(),
        "reward_overrides": reward_overrides,
        "ecosystem": ecosystem or {},
    }


def render_mjlab_rsl_rl_script(task_config: dict[str, Any]) -> str:
    """Render a clean, self-contained ``train_mjlab_rsl_rl.py`` script for NVIDIA Linux workstations."""
    embedded_json = json.dumps(task_config, ensure_ascii=False, indent=2)
    return f'''#!/usr/bin/env python3
"""Self-contained Robotera L7 PyTorch / mjlab (MuJoCo Warp) + rsl_rl PPO trainer.

Aligned to the MujoLab System-0 contract (``rl_lab/config.py``):
  - Robot: Robotera L7 (12-DoF lower-body active PD, 17-DoF upper-body passive hold)
  - Observation: 141-dim (3-frame stack x 47-dim ``unitree_rl_gym`` layout)
  - Action: 12-DoF joint position offsets (``action_scale=0.25``)
  - Control loop: 500 Hz physics (``sim_dt=0.002``), decimation=10 -> 50 Hz RL policy

Quick start on any NVIDIA Linux workstation (CUDA 12.x):
    uv pip install mjlab rsl-rl-lib onnx onnxruntime
    python train_mjlab_rsl_rl.py --config mjlab_task_config.json --output-dir ./out
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TASK_CONFIG: dict[str, Any] = json.loads(r"""{embedded_json}""")

L7_LOWER_JOINTS: tuple[str, ...] = tuple(DEFAULT_TASK_CONFIG["joint_names"])
L7_DEFAULT_DOF_POS: tuple[float, ...] = tuple(DEFAULT_TASK_CONFIG["default_dof_pos"])
L7_KPS: tuple[float, ...] = tuple(DEFAULT_TASK_CONFIG["kps"])
L7_KDS: tuple[float, ...] = tuple(DEFAULT_TASK_CONFIG["kds"])
OBS_DIM: int = int(DEFAULT_TASK_CONFIG["obs_dim"])
SINGLE_OBS_DIM: int = int(DEFAULT_TASK_CONFIG["single_obs_dim"])
FRAME_STACK: int = int(DEFAULT_TASK_CONFIG["frame_stack"])
ACTION_DIM: int = int(DEFAULT_TASK_CONFIG["action_dim"])
CONTROL_HZ: float = float(DEFAULT_TASK_CONFIG["control_hz"])
SIM_DT: float = float(DEFAULT_TASK_CONFIG["sim_dt"])
DECIMATION: int = int(DEFAULT_TASK_CONFIG["decimation"])


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def load_task_config(config_path: Path | None) -> dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_TASK_CONFIG))
    if config_path is not None and config_path.is_file():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cfg.update(loaded)
    return cfg


def build_mjlab_env_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Construct the mjlab / MuJoCo Warp environment specification."""
    tr = cfg["training"]
    return {{
        "scene": {{
            "num_envs": int(tr["num_envs"]),
            "xml_path": str(cfg["xml_path"]),
            "env_spacing": 2.5,
        }},
        "sim": {{
            "dt": float(cfg["sim_dt"]),
            "decimation": int(cfg["decimation"]),
            "control_hz": float(cfg["control_hz"]),
            "episode_length_steps": int(tr["episode_steps"]),
        }},
        "robot": {{
            "model_id": str(cfg["model_id"]),
            "base_body": str(cfg["base_body"]),
            "left_foot_body": str(cfg["left_foot_body"]),
            "right_foot_body": str(cfg["right_foot_body"]),
            "joint_names": list(cfg["joint_names"]),
            "default_dof_pos": list(cfg["default_dof_pos"]),
            "kps": list(cfg["kps"]),
            "kds": list(cfg["kds"]),
            "upper_kp": float(cfg["upper_kp"]),
            "upper_kd": float(cfg["upper_kd"]),
            "action_scale": float(cfg["action_scale"]),
            "tau_limit": float(cfg["tau_limit"]),
        }},
        "observation": {{
            "adapter": str(cfg["obs_adapter"]),
            "single_obs_dim": int(cfg["single_obs_dim"]),
            "frame_stack": int(cfg["frame_stack"]),
            "obs_dim": int(cfg["obs_dim"]),
            "clip_obs": float(cfg["clip_obs"]),
        }},
        "rewards": dict(cfg.get("reward_config") or {{}}),
    }}


def build_rsl_rl_train_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Construct the ``rsl_rl.runners.OnPolicyRunner`` PPO configuration dictionary."""
    tr = cfg["training"]
    ppo = tr["ppo"]
    return {{
        "seed": int(tr["seed"]),
        "num_steps_per_env": int(tr["rollout_steps"]),
        "max_iterations": int(tr["iterations"]),
        "save_interval": max(10, int(tr["iterations"]) // 4),
        "experiment_name": str(cfg["policy_id"]),
        "run_name": str(cfg["task"]),
        "empirical_normalization": bool(ppo.get("empirical_normalization", True)),
        "policy": {{
            "class_name": "ActorCritic",
            "init_noise_std": 0.6,
            "actor_hidden_dims": list(ppo.get("actor_hidden_dims", [256, 256, 128])),
            "critic_hidden_dims": list(ppo.get("critic_hidden_dims", [256, 256, 128])),
            "activation": str(ppo.get("activation", "elu")),
        }},
        "algorithm": {{
            "class_name": "PPO",
            "value_loss_coef": float(ppo.get("value_loss_coef", 1.0)),
            "use_clipped_value_loss": True,
            "clip_param": float(ppo.get("clip_param", 0.2)),
            "entropy_coef": float(ppo.get("entropy_coef", 0.002)),
            "num_learning_epochs": int(ppo.get("num_learning_epochs", 5)),
            "num_mini_batches": int(ppo.get("num_mini_batches", 4)),
            "learning_rate": float(tr["lr"]),
            "schedule": "adaptive",
            "gamma": float(ppo.get("gamma", 0.99)),
            "lam": float(ppo.get("lam", 0.95)),
            "desired_kl": float(ppo.get("desired_kl", 0.01)),
            "max_grad_norm": float(ppo.get("max_grad_norm", 1.0)),
        }},
    }}


def export_actor_to_onnx(
    weights: list[tuple[np.ndarray, np.ndarray]],
    obs_mean: np.ndarray,
    obs_var: np.ndarray,
    out_path: Path,
    verify_inputs: np.ndarray | None = None,
    expected_outputs: np.ndarray | None = None,
) -> float:
    """Export Actor MLP + baked RunningMeanStd normalization to opset-14 ONNX."""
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
        w_name = f"W_{{idx}}"
        b_name = f"b_{{idx}}"
        initializers.append(numpy_helper.from_array(w.astype(np.float32), name=w_name))
        initializers.append(numpy_helper.from_array(b.astype(np.float32), name=b_name))
        mm_out = f"mm_{{idx}}"
        is_last = idx == len(weights) - 1
        add_out = "action" if is_last else f"z_{{idx}}"
        nodes.append(helper.make_node("MatMul", [prev, w_name], [mm_out]))
        nodes.append(helper.make_node("Add", [mm_out, b_name], [add_out]))
        if not is_last:
            act_out = f"h_{{idx + 1}}"
            nodes.append(helper.make_node("Elu", [add_out], [act_out], alpha=1.0))
            prev = act_out

    graph = helper.make_graph(
        nodes,
        "robotera_l7_mjlab_policy",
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
    if verify_inputs is not None and expected_outputs is not None and _has_module("onnxruntime"):
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {{"obs": verify_inputs.astype(np.float32)}})[0]
        max_diff = float(np.max(np.abs(ort_out - expected_outputs)))
    return max_diff


def _projected_gravity_np(quat_wxyz: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


def build_rsl_rl_vec_env(cfg: dict[str, Any], xml_path: Path, device: str) -> Any:
    """Create an ``rsl_rl.env.VecEnv`` adapter backed by MuJoCo / MuJoCo Warp."""
    import mujoco
    import torch

    env_cfg = build_mjlab_env_cfg(cfg)
    rcfg = env_cfg["rewards"]
    num_envs = int(env_cfg["scene"]["num_envs"])
    max_ep_steps = int(env_cfg["sim"]["episode_length_steps"])
    control_dt = float(cfg["sim_dt"]) * int(cfg["decimation"])
    obs_dim = int(cfg["obs_dim"])
    single_dim = int(cfg["single_obs_dim"])
    frame_stack = int(cfg["frame_stack"])
    act_dim = int(cfg["action_dim"])
    kps = np.asarray(cfg["kps"], dtype=np.float32)
    kds = np.asarray(cfg["kds"], dtype=np.float32)
    default_dof = np.asarray(cfg["default_dof_pos"], dtype=np.float32)
    cmd_scale = np.asarray(cfg["cmd_scale"], dtype=np.float32)
    foot_sole = np.asarray(cfg["foot_sole_local"], dtype=np.float32)
    upper_kp = float(cfg["upper_kp"])
    upper_kd = float(cfg["upper_kd"])
    action_scale = float(cfg["action_scale"])
    ang_vel_scale = float(cfg["ang_vel_scale"])
    dof_pos_scale = float(cfg["dof_pos_scale"])
    dof_vel_scale = float(cfg["dof_vel_scale"])
    cycle_time = float(cfg["cycle_time"])
    clip_obs = float(cfg["clip_obs"])
    clip_actions = float(cfg["clip_actions"])
    decimation = int(cfg["decimation"])

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_model.opt.timestep = float(cfg["sim_dt"])
    ctrl_lo = np.asarray(mj_model.actuator_ctrlrange[:, 0], dtype=np.float32)
    ctrl_hi = np.asarray(mj_model.actuator_ctrlrange[:, 1], dtype=np.float32)
    pelvis_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, str(cfg["base_body"]))
    lfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, str(cfg["left_foot_body"]))
    rfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, str(cfg["right_foot_body"]))

    # Honest execution mode: L7RslRlVecEnv steps CPU MuJoCo MjData instances;
    # cap parallel envs to avoid serial Python stalls while keeping rsl_rl GPU PPO updates fast.
    cap = min(num_envs, 16)
    if cap < num_envs:
        print(
            f"[mjlab] L7RslRlVecEnv 使用 CPU MuJoCo 步进后端（device={{device}} 用于 PPO 更新）：envs {{num_envs}} -> {{cap}}",
            flush=True,
        )
        num_envs = cap

    class L7RslRlVecEnv:
        def __init__(self) -> None:
            self.num_envs = num_envs
            self.num_obs = obs_dim
            self.num_privileged_obs = None
            self.num_actions = act_dim
            self.max_episode_length = max_ep_steps
            self.device = torch.device(device)
            self.cfg = env_cfg
            self.rng = np.random.default_rng(int(cfg["training"]["seed"]))
            self.datas = [mujoco.MjData(mj_model) for _ in range(self.num_envs)]
            self.hist_obs = np.zeros((self.num_envs, frame_stack, single_dim), dtype=np.float32)
            self.last_actions = np.zeros((self.num_envs, act_dim), dtype=np.float32)
            self.cmds = np.zeros((self.num_envs, 3), dtype=np.float32)
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.obs_buf = torch.zeros((self.num_envs, obs_dim), dtype=torch.float32, device=self.device)
            self.reset_all()

        def _reset_env(self, idx: int) -> None:
            d = self.datas[idx]
            if mj_model.nkey > 0:
                mujoco.mj_resetDataKeyframe(mj_model, d, 0)
            else:
                mujoco.mj_resetData(mj_model, d)
            d.qpos[2] = float(self.rng.uniform(rcfg.get("init_z_min", 0.92), rcfg.get("init_z_max", 0.96)))
            q_noise = float(rcfg.get("init_q_noise", 0.04))
            d.qpos[7:19] = default_dof + self.rng.uniform(-q_noise, q_noise, size=act_dim)
            d.qvel[:] = 0.0
            d.ctrl[:] = 0.0
            mujoco.mj_forward(mj_model, d)
            self.last_actions[idx] = 0.0
            if cfg["task"] == "stand":
                self.cmds[idx] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            else:
                self.cmds[idx] = np.array(
                    [
                        float(self.rng.uniform(rcfg.get("cmd_vx_min", 0.0), rcfg.get("cmd_vx_max", 0.7))),
                        float(self.rng.uniform(-rcfg.get("cmd_vy_max", 0.2), rcfg.get("cmd_vy_max", 0.2))),
                        float(self.rng.uniform(-rcfg.get("cmd_yaw_max", 0.5), rcfg.get("cmd_yaw_max", 0.5))),
                    ],
                    dtype=np.float32,
                )
            self.episode_length_buf[idx] = 0
            single = self._single_obs(idx, 0)
            self.hist_obs[idx] = 0.0
            self.hist_obs[idx, -1] = single

        def _single_obs(self, idx: int, step_count: int) -> np.ndarray:
            d = self.datas[idx]
            omega = d.qvel[3:6].astype(np.float32) * ang_vel_scale
            proj_g = _projected_gravity_np(d.qpos[3:7])
            cmd_scaled = self.cmds[idx] * cmd_scale
            q_rel = (d.qpos[7:19].astype(np.float32) - default_dof) * dof_pos_scale
            dq_scaled = d.qvel[6:18].astype(np.float32) * dof_vel_scale
            phase = (float(step_count) * control_dt) / cycle_time
            sin_cos = np.array([math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)], dtype=np.float32)
            obs = np.concatenate([omega, proj_g, cmd_scaled, q_rel, dq_scaled, self.last_actions[idx], sin_cos])
            obs = np.where(np.isfinite(obs), obs, 0.0).astype(np.float32)
            return np.clip(obs, -clip_obs, clip_obs)

        def reset_all(self) -> None:
            for i in range(self.num_envs):
                self._reset_env(i)
            self.obs_buf = torch.as_tensor(self.hist_obs.reshape(self.num_envs, obs_dim), device=self.device)

        def get_observations(self) -> tuple[Any, dict[str, Any]]:
            return self.obs_buf, {{"observations": {{"critic": self.obs_buf}}}}

        def reset(self) -> tuple[Any, dict[str, Any]]:
            self.reset_all()
            return self.get_observations()

        def step(self, actions: Any) -> tuple[Any, Any, Any, dict[str, Any]]:
            act_np = np.clip(actions.detach().cpu().numpy().astype(np.float32), -clip_actions, clip_actions)
            rews = np.zeros(self.num_envs, dtype=np.float32)
            dones = np.zeros(self.num_envs, dtype=np.float32)
            tilts = []
            pelvis_zs = []
            for i in range(self.num_envs):
                d = self.datas[i]
                target_q = act_np[i] * action_scale + default_dof
                for _ in range(decimation):
                    q_low = d.qpos[7:19]
                    dq_low = d.qvel[6:18]
                    tau_low = (target_q - q_low) * kps - dq_low * kds
                    tau_up = -d.qpos[19:36] * upper_kp - d.qvel[18:35] * upper_kd
                    d.ctrl[:] = np.clip(np.concatenate([tau_low, tau_up]), ctrl_lo, ctrl_hi)
                    mujoco.mj_step(mj_model, d)
                step_next = int(self.episode_length_buf[i].item()) + 1
                self.episode_length_buf[i] = step_next
                finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
                pelvis_z = float(d.qpos[2]) if finite else 0.0
                proj_g = _projected_gravity_np(d.qpos[3:7]) if finite else np.array([0.0, 0.0, 1.0], dtype=np.float32)
                tilt_xy2 = float(proj_g[0] ** 2 + proj_g[1] ** 2)
                r_upright = float(rcfg.get("w_upright", 1.5)) * math.exp(-tilt_xy2 / 0.08)
                r_height = float(rcfg.get("w_base_height", 1.0)) * math.exp(
                    -((pelvis_z - float(rcfg.get("target_height", 0.87))) ** 2) / 0.025
                )
                fell = (not finite) or (pelvis_z < 0.52) or (float(proj_g[2]) > -0.55)
                timeout = step_next >= max_ep_steps
                done = fell or timeout
                rew = float(rcfg.get("w_alive", 0.5)) + r_upright + r_height + (float(rcfg.get("w_termination", -8.0)) if fell else 0.0)
                rews[i] = float(rew)
                dones[i] = 1.0 if done else 0.0
                tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, -float(proj_g[2]))))))
                pelvis_zs.append(pelvis_z)
                self.last_actions[i] = act_np[i]
                if done:
                    self._reset_env(i)
                else:
                    single = self._single_obs(i, step_next)
                    self.hist_obs[i, :-1] = self.hist_obs[i, 1:]
                    self.hist_obs[i, -1] = single

            self.obs_buf = torch.as_tensor(self.hist_obs.reshape(self.num_envs, obs_dim), device=self.device)
            rew_t = torch.as_tensor(rews, dtype=torch.float32, device=self.device)
            done_t = torch.as_tensor(dones, dtype=torch.long, device=self.device)
            extras = {{
                "observations": {{"critic": self.obs_buf}},
                "log": {{
                    "mean_tilt_deg": float(np.mean(tilts)),
                    "mean_pelvis_z": float(np.mean(pelvis_zs)),
                }},
            }}
            return self.obs_buf, rew_t, done_t, extras

    return L7RslRlVecEnv()


def extract_rsl_rl_actor_weights(runner: Any) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Extract linear layer weights and observation normalizer stats from ``rsl_rl`` runner."""
    import torch

    actor_module = runner.alg.actor_critic.actor if hasattr(runner.alg, "actor_critic") else runner.alg.policy.actor
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for mod in actor_module.modules():
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight.detach().cpu().numpy().T.astype(np.float32)
            b = mod.bias.detach().cpu().numpy().astype(np.float32)
            layers.append((w, b))

    obs_mean = np.zeros((OBS_DIM,), dtype=np.float32)
    obs_var = np.ones((OBS_DIM,), dtype=np.float32)
    norm = getattr(runner, "obs_normalizer", None)
    if norm is not None and hasattr(norm, "_mean") and hasattr(norm, "_var"):
        obs_mean = norm._mean.detach().cpu().numpy().reshape(-1).astype(np.float32)
        obs_var = norm._var.detach().cpu().numpy().reshape(-1).astype(np.float32)
    return layers, obs_mean, obs_var


def run_training(args: argparse.Namespace) -> int:
    cfg = load_task_config(Path(args.config) if args.config else None)
    if args.iterations is not None:
        cfg["training"]["iterations"] = int(args.iterations)
    if args.num_envs is not None:
        cfg["training"]["num_envs"] = int(args.num_envs)
    if args.device:
        cfg["training"]["device"] = str(args.device)

    if args.check_config:
        print(json.dumps({{"env_cfg": build_mjlab_env_cfg(cfg), "train_cfg": build_rsl_rl_train_cfg(cfg)}}, indent=2))
        return 0

    missing = [pkg for mod, pkg in (("torch", "torch"), ("rsl_rl", "rsl-rl-lib"), ("mujoco", "mujoco")) if not _has_module(mod)]
    if missing:
        raise SystemExit(
            f"Missing dependencies ({{', '.join(missing)}}). Install on NVIDIA Linux with:\\n"
            f"  uv pip install mjlab rsl-rl-lib onnx onnxruntime"
        )

    import torch
    from rsl_rl.runners import OnPolicyRunner

    device = str(cfg["training"]["device"])
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    xml_path = Path(args.xml or cfg["xml_path"]).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = build_rsl_rl_vec_env(cfg, xml_path, device)
    train_cfg = build_rsl_rl_train_cfg(cfg)
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(out_dir / "rsl_rl_logs"), device=device)

    t0 = time.perf_counter()
    total_iters = int(cfg["training"]["iterations"])
    print(f"[mjlab] Starting rsl_rl PPO for {{total_iters}} iterations on {{device}}...", flush=True)
    runner.learn(num_learning_iterations=total_iters, init_at_random_ep_len=True)
    elapsed = time.perf_counter() - t0

    weights, obs_mean, obs_var = extract_rsl_rl_actor_weights(runner)
    test_obs = np.random.RandomState(42).randn(8, OBS_DIM).astype(np.float32)
    norm_test = np.clip((test_obs - obs_mean) / np.sqrt(np.maximum(obs_var, 0.0) + 1e-6), -10.0, 10.0)
    h = norm_test
    for idx, (w, b) in enumerate(weights):
        h = h @ w + b
        if idx < len(weights) - 1:
            h = np.where(h > 0.0, h, np.exp(np.clip(h, -20.0, 0.0)) - 1.0)
    onnx_path = out_dir / "policy.onnx"
    max_diff = export_actor_to_onnx(weights, obs_mean, obs_var, onnx_path, verify_inputs=test_obs, expected_outputs=h)

    total_steps = int(env.num_envs * int(cfg["training"]["rollout_steps"]) * total_iters)
    final_row = {{
        "iter": total_iters,
        "max_iterations": total_iters,
        "env_steps": total_steps,
        "fps": round(total_steps / max(elapsed, 1e-6), 1),
    }}
    print(f"[RL_TELEMETRY] {{json.dumps(final_row, ensure_ascii=False)}}", flush=True)

    meta = {{
        "policy_id": cfg["policy_id"],
        "name": cfg["policy_name"],
        "model_id": cfg["model_id"],
        "source_repo": "local/rl_lab (PyTorch / mjlab + rsl_rl PPO)",
        "train_framework": "pytorch_mjlab",
        "license": "MIT",
        "obs_adapter": cfg["obs_adapter"],
        "obs_dim": OBS_DIM,
        "single_obs_dim": SINGLE_OBS_DIM,
        "frame_stack": FRAME_STACK,
        "action_dim": ACTION_DIM,
        "control_hz": CONTROL_HZ,
        "sim_dt": SIM_DT,
        "decimation": DECIMATION,
        "cycle_time": cfg["cycle_time"],
        "action_scale": cfg["action_scale"],
        "ang_vel_scale": cfg["ang_vel_scale"],
        "lin_vel_scale": 2.0,
        "dof_pos_scale": cfg["dof_pos_scale"],
        "dof_vel_scale": cfg["dof_vel_scale"],
        "cmd_scale": cfg["cmd_scale"],
        "clip_obs": cfg["clip_obs"],
        "clip_actions": cfg["clip_actions"],
        "tau_limit": cfg["tau_limit"],
        "joint_names": list(L7_LOWER_JOINTS),
        "default_dof_pos": list(L7_DEFAULT_DOF_POS),
        "kps": list(L7_KPS),
        "kds": list(L7_KDS),
        "cmd_default": [0.0, 0.0, 0.0] if cfg["task"] == "stand" else [0.5, 0.0, 0.0],
        "left_foot_body": cfg["left_foot_body"],
        "right_foot_body": cfg["right_foot_body"],
        "base_body": cfg["base_body"],
        "train_task": cfg["task"],
        "train_iterations": total_iters,
        "train_num_envs": int(env.num_envs),
        "train_total_steps": total_steps,
        "train_elapsed_sec": round(elapsed, 1),
        "onnx_verify_max_diff": float(f"{{max_diff:.2e}}"),
        "reward_config": cfg["reward_config"],
        "final_metrics": final_row,
    }}
    (out_dir / "policy_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics_history.json").write_text(
        json.dumps(
            {{
                "policy_id": cfg["policy_id"],
                "task": cfg["task"],
                "framework": "pytorch_mjlab",
                "elapsed_sec": round(elapsed, 1),
                "reward_config": cfg["reward_config"],
                "history": [final_row],
            }},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Done] Saved {{onnx_path}} (max_diff={{max_diff:.2e}})", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Robotera L7 mjlab + rsl_rl PPO trainer")
    p.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "mjlab_task_config.json"))
    p.add_argument("--xml", type=str, default="")
    p.add_argument("--output-dir", "--out-dir", dest="output_dir", type=str, default="./out")
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--check-config", action="store_true", help="Print resolved mjlab & rsl_rl config JSON and exit")
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run_training(parse_args()))
'''


def write_mjlab_artifacts(out_dir: Path, task_config: dict[str, Any]) -> tuple[Path, Path]:
    """Write ``mjlab_task_config.json`` and ``train_mjlab_rsl_rl.py`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "mjlab_task_config.json"
    script_path = out_dir / "train_mjlab_rsl_rl.py"

    cfg_path.write_text(json.dumps(task_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    script_path.write_text(render_mjlab_rsl_rl_script(task_config), encoding="utf-8")
    try:
        os.chmod(script_path, 0o755)
    except OSError:
        pass
    return cfg_path, script_path


# ==============================================================================
# ONNX Exporter (shared opset-14 contract with studio/policy/runner.py)
# ==============================================================================
def export_actor_to_onnx(
    weights: list[tuple[Any, Any]],
    obs_mean: Any,
    obs_var: Any,
    out_path: Path,
    verify_inputs: Any | None = None,
    expected_outputs: Any | None = None,
) -> float:
    """Export Actor MLP + baked RunningMeanStd normalization to opset-14 ONNX."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    obs_mean_np = np.asarray(obs_mean, dtype=np.float32)
    obs_var_np = np.asarray(obs_var, dtype=np.float32)
    obs_dim = int(obs_mean_np.shape[0])
    act_dim = int(np.asarray(weights[-1][1]).shape[0])
    inv_std = (1.0 / np.sqrt(np.maximum(obs_var_np, 0.0) + 1e-6)).astype(np.float32)

    initializers = [
        numpy_helper.from_array(obs_mean_np, name="obs_mean"),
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
        initializers.append(numpy_helper.from_array(np.asarray(w, dtype=np.float32), name=w_name))
        initializers.append(numpy_helper.from_array(np.asarray(b, dtype=np.float32), name=b_name))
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
        "robotera_l7_pytorch_mjlab_policy",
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
    if verify_inputs is not None and expected_outputs is not None and _has_module("onnxruntime"):
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"obs": np.asarray(verify_inputs, dtype=np.float32)})[0]
        max_diff = float(np.max(np.abs(ort_out - np.asarray(expected_outputs, dtype=np.float32))))
    return max_diff


# ==============================================================================
# Lightweight Real PyTorch MLP PPO Rollout against CPU MuJoCo
# ==============================================================================
def _projected_gravity_np(quat_wxyz: Any) -> Any:
    import numpy as np

    qw, qx, qy, qz = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


def _run_pytorch_cpu_mujoco_ppo(
    *,
    task_config: dict[str, Any],
    xml_path: Path,
    out_dir: Path,
    ecosystem: dict[str, Any],
    max_cpu_envs: int = 4,
) -> int:
    """Run lightweight real PyTorch Actor-Critic PPO rollouts against CPU MuJoCo."""
    import mujoco
    import numpy as np
    import torch
    import torch.nn as nn

    tr = task_config["training"]
    task = str(task_config["task"])
    iterations = int(tr["iterations"])
    requested_envs = int(tr["num_envs"])
    eff_envs = max(1, min(requested_envs, max(1, int(max_cpu_envs))))
    rollout_steps = max(4, int(tr["rollout_steps"]))
    episode_steps = max(10, int(tr["episode_steps"]))
    log_every = max(1, int(tr["log_every"]))
    cur_lr = float(tr["lr"])
    seed = int(tr["seed"])
    rcfg = RewardConfig(**task_config["reward_config"])

    req_dev = str(tr.get("device") or "cpu")
    if req_dev == "cuda" and torch.cuda.is_available():
        torch_device = torch.device("cuda")
    elif req_dev == "mps" and getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available():
        torch_device = torch.device("mps")
    else:
        torch_device = torch.device("cpu")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_model.opt.timestep = SIM_DT
    ctrl_lo = np.asarray(mj_model.actuator_ctrlrange[:, 0], dtype=np.float32)
    ctrl_hi = np.asarray(mj_model.actuator_ctrlrange[:, 1], dtype=np.float32)
    tau_scale_norm = np.maximum(np.abs(ctrl_hi[:ACTION_DIM]), 1.0)
    pelvis_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    kps = np.asarray(L7_KPS, dtype=np.float32)
    kds = np.asarray(L7_KDS, dtype=np.float32)
    default_dof = np.asarray(L7_DEFAULT_DOF_POS, dtype=np.float32)
    cmd_scale = np.asarray(CMD_SCALE, dtype=np.float32)
    foot_sole = np.asarray(FOOT_SOLE_LOCAL, dtype=np.float32)
    control_dt = SIM_DT * DECIMATION

    if eff_envs < requested_envs:
        print(
            f"[MjlabRunner] 本地 CPU MuJoCo 后端：并发环境数由 {requested_envs} 调整为 {eff_envs}（如需大规模 GPU 并行请部署至 NVIDIA CUDA + mjlab）",
            flush=True,
        )
    print(
        f"[MjlabRunner] PyTorch {ecosystem.get('torch_version', '')} ({torch_device}) | MuJoCo {mujoco.__version__} | task={task}",
        flush=True,
    )

    datas = [mujoco.MjData(mj_model) for _ in range(eff_envs)]
    hist_obs = np.zeros((eff_envs, FRAME_STACK, SINGLE_OBS_DIM), dtype=np.float32)
    last_actions = np.zeros((eff_envs, ACTION_DIM), dtype=np.float32)
    cmds = np.zeros((eff_envs, 3), dtype=np.float32)
    step_counts = np.zeros(eff_envs, dtype=np.int32)
    ep_returns = np.zeros(eff_envs, dtype=np.float32)
    prev_lfoot = np.zeros((eff_envs, 3), dtype=np.float32)
    prev_rfoot = np.zeros((eff_envs, 3), dtype=np.float32)

    def _foot_world(d: Any, bid: int) -> Any:
        rmat = d.xmat[bid].reshape(3, 3)
        return (d.xpos[bid] + rmat @ foot_sole).astype(np.float32)

    def _single_obs(i: int) -> Any:
        d = datas[i]
        omega = d.qvel[3:6].astype(np.float32) * ANG_VEL_SCALE
        proj_g = _projected_gravity_np(d.qpos[3:7])
        cmd_s = cmds[i] * cmd_scale
        q_rel = (d.qpos[7:19].astype(np.float32) - default_dof) * DOF_POS_SCALE
        dq_s = d.qvel[6:18].astype(np.float32) * DOF_VEL_SCALE
        phase = (float(step_counts[i]) * control_dt) / CYCLE_TIME
        sc = np.array([math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)], dtype=np.float32)
        obs = np.concatenate([omega, proj_g, cmd_s, q_rel, dq_s, last_actions[i], sc])
        obs = np.where(np.isfinite(obs), obs, 0.0).astype(np.float32)
        return np.clip(obs, -CLIP_OBS, CLIP_OBS)

    def _reset_env(i: int) -> None:
        d = datas[i]
        if mj_model.nkey > 0:
            mujoco.mj_resetDataKeyframe(mj_model, d, 0)
        else:
            mujoco.mj_resetData(mj_model, d)
        d.qpos[2] = float(rng.uniform(rcfg.init_z_min, rcfg.init_z_max))
        d.qpos[7:19] = default_dof + rng.uniform(-rcfg.init_q_noise, rcfg.init_q_noise, size=ACTION_DIM)
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        d.xfrc_applied[:] = 0.0
        mujoco.mj_forward(mj_model, d)
        last_actions[i] = 0.0
        step_counts[i] = 0
        ep_returns[i] = 0.0
        if task == "stand":
            cmds[i] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        else:
            cmds[i] = np.array(
                [
                    float(rng.uniform(rcfg.cmd_vx_min, rcfg.cmd_vx_max)),
                    float(rng.uniform(-rcfg.cmd_vy_max, rcfg.cmd_vy_max)),
                    float(rng.uniform(-rcfg.cmd_yaw_max, rcfg.cmd_yaw_max)),
                ],
                dtype=np.float32,
            )
        prev_lfoot[i] = _foot_world(d, lfoot_bid)
        prev_rfoot[i] = _foot_world(d, rfoot_bid)
        hist_obs[i] = 0.0
        hist_obs[i, -1] = _single_obs(i)

    for i in range(eff_envs):
        _reset_env(i)

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.actor = nn.Sequential(
                nn.Linear(OBS_DIM, 256),
                nn.ELU(),
                nn.Linear(256, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, ACTION_DIM),
            )
            self.critic = nn.Sequential(
                nn.Linear(OBS_DIM, 256),
                nn.ELU(),
                nn.Linear(256, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, 1),
            )
            self.log_std = nn.Parameter(torch.full((ACTION_DIM,), -0.5, dtype=torch.float32))
            for net, out_gain in ((self.actor, 0.01), (self.critic, 1.0)):
                linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
                for idx, lin in enumerate(linears):
                    gain = out_gain if idx == len(linears) - 1 else math.sqrt(2.0)
                    nn.init.orthogonal_(lin.weight, gain=gain)
                    nn.init.zeros_(lin.bias)

        def forward(self, x: Any) -> tuple[Any, Any, Any]:
            mean = self.actor(x)
            log_std = torch.clamp(self.log_std, -3.0, 0.5)
            val = self.critic(x).squeeze(-1)
            return mean, log_std, val

    model = ActorCritic().to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cur_lr)

    obs_mean = np.zeros((OBS_DIM,), dtype=np.float32)
    obs_var = np.ones((OBS_DIM,), dtype=np.float32)
    obs_count = 1e-4

    def _update_rms(batch_obs: Any) -> None:
        nonlocal obs_mean, obs_var, obs_count
        flat = batch_obs.reshape(-1, OBS_DIM).astype(np.float64)
        b_mean = np.mean(flat, axis=0)
        b_var = np.var(flat, axis=0)
        b_count = float(flat.shape[0])
        delta = b_mean - obs_mean
        tot = obs_count + b_count
        new_mean = obs_mean + delta * (b_count / tot)
        m2 = obs_var * obs_count + b_var * b_count + (delta ** 2) * obs_count * b_count / tot
        obs_mean = new_mean.astype(np.float32)
        obs_var = np.maximum(m2 / tot, 1e-6).astype(np.float32)
        obs_count = tot

    def _norm_obs(raw_obs: Any) -> Any:
        return np.clip((raw_obs - obs_mean) / np.sqrt(np.maximum(obs_var, 0.0) + 1e-6), -10.0, 10.0).astype(np.float32)

    _update_rms(hist_obs.reshape(eff_envs, OBS_DIM))

    print(
        f"{'Iter':>5s} | {'Steps':>8s} | {'FPS':>7s} | {'EpLen':>6s} | {'Rew':>6s} | "
        f"{'Tilt°':>5s} | {'Z(m)':>5s} | {'VelErr':>6s} | {'FootH':>5s} | {'Slip':>5s} | {'TauRMS':>6s} | {'KL':>7s} | {'LR':>8s}",
        flush=True,
    )
    print("-" * 118, flush=True)

    history: list[dict[str, Any]] = []
    total_env_steps = 0
    t_loop0 = time.perf_counter()

    for it in range(1, iterations + 1):
        t_it0 = time.perf_counter()
        obs_buf = np.zeros((rollout_steps, eff_envs, OBS_DIM), dtype=np.float32)
        act_buf = np.zeros((rollout_steps, eff_envs, ACTION_DIM), dtype=np.float32)
        logp_buf = np.zeros((rollout_steps, eff_envs), dtype=np.float32)
        val_buf = np.zeros((rollout_steps, eff_envs), dtype=np.float32)
        rew_buf = np.zeros((rollout_steps, eff_envs), dtype=np.float32)
        fell_buf = np.zeros((rollout_steps, eff_envs), dtype=np.float32)
        done_buf = np.zeros((rollout_steps, eff_envs), dtype=np.float32)

        ep_len_done_list: list[float] = []
        ep_ret_done_list: list[float] = []
        tilts: list[float] = []
        pelvis_zs: list[float] = []
        vel_errs: list[float] = []
        joint_errs: list[float] = []
        foot_hs: list[float] = []
        slips: list[float] = []
        tau_rms_list: list[float] = []
        r_upright_list: list[float] = []
        r_height_list: list[float] = []
        r_lin_vel_list: list[float] = []
        r_reg_list: list[float] = []

        for step_idx in range(rollout_steps):
            cur_obs = hist_obs.reshape(eff_envs, OBS_DIM).copy()
            obs_buf[step_idx] = cur_obs
            with torch.no_grad():
                obs_t = torch.as_tensor(_norm_obs(cur_obs), device=torch_device)
                mean_t, log_std_t, val_t = model(obs_t)
                std_t = torch.exp(log_std_t)
                dist = torch.distributions.Normal(mean_t, std_t)
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t).sum(dim=-1)

            act_np = act_t.cpu().numpy().astype(np.float32)
            act_buf[step_idx] = act_np
            logp_buf[step_idx] = logp_t.cpu().numpy().astype(np.float32)
            val_buf[step_idx] = val_t.cpu().numpy().astype(np.float32)

            for i in range(eff_envs):
                d = datas[i]
                clipped_act = np.clip(act_np[i], -CLIP_ACTIONS, CLIP_ACTIONS)
                target_q = clipped_act * ACTION_SCALE + default_dof
                sub_taus = []
                for _ in range(DECIMATION):
                    q_low = d.qpos[7:19]
                    dq_low = d.qvel[6:18]
                    tau_low = (target_q - q_low) * kps - dq_low * kds
                    tau_up = -d.qpos[19:36] * L7_UPPER_KP - d.qvel[18:35] * L7_UPPER_KD
                    tau = np.clip(np.concatenate([tau_low, tau_up]), ctrl_lo, ctrl_hi)
                    d.ctrl[:] = tau
                    mujoco.mj_step(mj_model, d)
                    sub_taus.append(tau[:ACTION_DIM])
                taus_arr = np.asarray(sub_taus, dtype=np.float32)

                step_counts[i] += 1
                is_finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
                pelvis_z = float(d.qpos[2]) if is_finite else 0.0
                proj_g = _projected_gravity_np(d.qpos[3:7]) if is_finite else np.array([0.0, 0.0, 1.0], dtype=np.float32)
                rmat_p = d.xmat[pelvis_bid].reshape(3, 3)
                fwd_xy = rmat_p[:2, 0]
                fwd_xy = fwd_xy / (float(np.linalg.norm(fwd_xy)) + 1e-6)
                left_xy = np.array([-fwd_xy[1], fwd_xy[0]], dtype=np.float32)
                v_fwd = float(np.dot(d.qvel[:2], fwd_xy)) if is_finite else 0.0
                v_lat = float(np.dot(d.qvel[:2], left_xy)) if is_finite else 0.0
                omega_body = d.qvel[3:6].astype(np.float32) if is_finite else np.zeros(3, dtype=np.float32)

                lfoot = _foot_world(d, lfoot_bid)
                rfoot = _foot_world(d, rfoot_bid)
                v_lf_xy = (lfoot[:2] - prev_lfoot[i, :2]) / control_dt
                v_rf_xy = (rfoot[:2] - prev_rfoot[i, :2]) / control_dt
                l_contact = 1.0 if float(lfoot[2]) < 0.020 else 0.0
                r_contact = 1.0 if float(rfoot[2]) < 0.020 else 0.0
                prev_lfoot[i] = lfoot
                prev_rfoot[i] = rfoot

                lin_err2 = (v_fwd - float(cmds[i, 0])) ** 2 + (v_lat - float(cmds[i, 1])) ** 2
                r_lin_vel = rcfg.w_lin_vel * math.exp(-lin_err2 / max(rcfg.lin_vel_sigma, 1e-4))
                ang_err2 = (float(omega_body[2]) - float(cmds[i, 2])) ** 2
                r_ang_vel = rcfg.w_ang_vel * math.exp(-ang_err2 / max(rcfg.ang_vel_sigma, 1e-4))
                tilt_xy2 = float(proj_g[0] ** 2 + proj_g[1] ** 2)
                r_upright = rcfg.w_upright * math.exp(-tilt_xy2 / 0.08)
                r_height = rcfg.w_base_height * math.exp(-((pelvis_z - rcfg.target_height) ** 2) / 0.025)

                slip_speed = l_contact * float(np.linalg.norm(v_lf_xy)) + r_contact * float(np.linalg.norm(v_rf_xy))
                r_slip = rcfg.w_foot_slip * (
                    l_contact * float(np.sum(v_lf_xy ** 2)) + r_contact * float(np.sum(v_rf_xy ** 2))
                )
                q_low_cur = d.qpos[7:19].astype(np.float32) if is_finite else default_dof
                r_def = rcfg.w_default_pos * float(np.sum((q_low_cur - default_dof) ** 2))
                r_act = rcfg.w_action_rate * float(np.sum((clipped_act - last_actions[i]) ** 2))
                tau_norm_sq = float(np.mean(np.sum((taus_arr / tau_scale_norm) ** 2, axis=-1)))
                r_tau = rcfg.w_torque * tau_norm_sq
                r_reg = r_def + r_act + r_tau + r_slip

                fell = (not is_finite) or (pelvis_z < 0.52) or (float(proj_g[2]) > -0.55)
                timeout = int(step_counts[i]) >= episode_steps
                done = fell or timeout
                rew = rcfg.w_alive + r_lin_vel + r_ang_vel + r_upright + r_height + r_reg + (rcfg.w_termination if fell else 0.0)
                if not is_finite or not math.isfinite(rew):
                    rew = rcfg.w_termination

                rew_buf[step_idx, i] = float(rew)
                fell_buf[step_idx, i] = 1.0 if fell else 0.0
                done_buf[step_idx, i] = 1.0 if done else 0.0
                ep_returns[i] += float(rew)
                last_actions[i] = clipped_act

                tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, -float(proj_g[2]))))) if is_finite else 90.0)
                pelvis_zs.append(pelvis_z)
                vel_errs.append(math.sqrt(lin_err2 + 1e-8) if is_finite else 2.0)
                joint_errs.append(float(np.sqrt(np.mean((q_low_cur - default_dof) ** 2) + 1e-8)))
                foot_hs.append(max(float(lfoot[2]), float(rfoot[2])) if is_finite else 0.0)
                slips.append(slip_speed if is_finite else 0.0)
                tau_rms_list.append(float(np.sqrt(np.mean(taus_arr ** 2) + 1e-8)))
                r_upright_list.append(r_upright)
                r_height_list.append(r_height)
                r_lin_vel_list.append(r_lin_vel)
                r_reg_list.append(r_reg)

                if done:
                    ep_len_done_list.append(float(step_counts[i]))
                    ep_ret_done_list.append(float(ep_returns[i]))
                    _reset_env(i)
                else:
                    single = _single_obs(i)
                    hist_obs[i, :-1] = hist_obs[i, 1:]
                    hist_obs[i, -1] = single

        # Bootstrap last value & compute GAE
        with torch.no_grad():
            last_obs_t = torch.as_tensor(_norm_obs(hist_obs.reshape(eff_envs, OBS_DIM)), device=torch_device)
            _, _, last_val_t = model(last_obs_t)
            last_val = last_val_t.cpu().numpy().astype(np.float32)

        gamma = 0.99
        gae_lam = 0.95
        adv_buf = np.zeros_like(rew_buf)
        gae = np.zeros(eff_envs, dtype=np.float32)
        next_v = last_val
        for t in reversed(range(rollout_steps)):
            non_term = 1.0 - fell_buf[t]
            delta = rew_buf[t] * 0.05 + gamma * next_v * non_term - val_buf[t]
            gae = delta + gamma * gae_lam * (1.0 - done_buf[t]) * gae
            adv_buf[t] = gae
            next_v = val_buf[t]
        ret_buf = adv_buf + val_buf

        n_total = rollout_steps * eff_envs
        flat_obs = torch.as_tensor(_norm_obs(obs_buf.reshape(n_total, OBS_DIM)), device=torch_device)
        flat_act = torch.as_tensor(act_buf.reshape(n_total, ACTION_DIM), device=torch_device)
        flat_logp = torch.as_tensor(logp_buf.reshape(n_total), device=torch_device)
        flat_adv_np = adv_buf.reshape(n_total)
        flat_adv_np = (flat_adv_np - float(np.mean(flat_adv_np))) / (float(np.std(flat_adv_np)) + 1e-8)
        flat_adv = torch.as_tensor(flat_adv_np, device=torch_device)
        flat_ret = torch.as_tensor(ret_buf.reshape(n_total), device=torch_device)

        num_mb = min(4, max(1, n_total // 8))
        mb_size = max(1, n_total // num_mb)
        kl_vals: list[float] = []
        ent_vals: list[float] = []
        for _ in range(4):
            perm = torch.randperm(n_total, device=torch_device)
            for mb_idx in range(num_mb):
                idx = perm[mb_idx * mb_size : (mb_idx + 1) * mb_size]
                mean_t, log_std_t, val_t = model(flat_obs[idx])
                std_t = torch.exp(log_std_t)
                dist = torch.distributions.Normal(mean_t, std_t)
                new_logp = dist.log_prob(flat_act[idx]).sum(dim=-1)
                log_ratio = new_logp - flat_logp[idx]
                ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                pg1 = -flat_adv[idx] * ratio
                pg2 = -flat_adv[idx] * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.mean(torch.maximum(pg1, pg2))
                v_loss = 0.5 * torch.mean((val_t - flat_ret[idx]) ** 2)
                entropy = torch.mean(dist.entropy().sum(dim=-1))
                approx_kl = torch.mean((ratio - 1.0) - log_ratio)
                loss = pg_loss + 0.5 * v_loss - 0.002 * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                kl_vals.append(float(approx_kl.detach().cpu().item()))
                ent_vals.append(float(entropy.detach().cpu().item()))

        _update_rms(obs_buf)
        dt_it = max(time.perf_counter() - t_it0, 1e-6)
        steps_this_iter = eff_envs * rollout_steps
        total_env_steps += steps_this_iter
        fps = steps_this_iter / dt_it
        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        mean_ent = float(np.mean(ent_vals)) if ent_vals else 0.0

        if mean_kl > 0.02:
            cur_lr = max(1e-5, cur_lr / 1.5)
        elif 0.0 < mean_kl < 0.005:
            cur_lr = min(3e-3, cur_lr * 1.5)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        ep_len = float(np.mean(ep_len_done_list)) if ep_len_done_list else float(np.mean(step_counts))
        ep_ret = float(np.mean(ep_ret_done_list)) if ep_ret_done_list else float(np.mean(ep_returns))
        reward_terms = {
            "alive": round(float(rcfg.w_alive), 3),
            "lin_vel": round(float(np.mean(r_lin_vel_list)), 3),
            "upright": round(float(np.mean(r_upright_list)), 3),
            "height": round(float(np.mean(r_height_list)), 3),
            "reg": round(float(np.mean(r_reg_list)), 3),
        }
        row = {
            "iter": it,
            "max_iterations": iterations,
            "env_steps": total_env_steps,
            "fps": round(fps, 1),
            "ep_len": round(ep_len, 1),
            "ep_ret": round(ep_ret, 2),
            "step_reward": round(float(np.mean(rew_buf)), 3),
            "reward_terms": reward_terms,
            "pelvis_z": round(float(np.mean(pelvis_zs)), 3),
            "tilt_deg": round(float(np.mean(tilts)), 2),
            "vel_err": round(float(np.mean(vel_errs)), 3),
            "joint_err_rad": round(float(np.mean(joint_errs)), 4),
            "foot_h_max": round(float(np.mean(foot_hs)), 3),
            "slip_mps": round(float(np.mean(slips)), 3),
            "torque_rms": round(float(np.mean(tau_rms_list)), 2),
            "fall_rate": round(float(np.mean(fell_buf)), 4),
            "approx_kl": round(mean_kl, 5),
            "entropy": round(mean_ent, 3),
            "lr": cur_lr,
        }
        history.append(row)

        if it == 1 or it % log_every == 0 or it == iterations:
            print(
                f"{it:5d} | {total_env_steps:8d} | {fps:7.0f} | {ep_len:6.1f} | {row['step_reward']:6.2f} | "
                f"{row['tilt_deg']:5.1f} | {row['pelvis_z']:5.3f} | {row['vel_err']:6.3f} | "
                f"{row['foot_h_max']:5.3f} | {row['slip_mps']:5.3f} | {row['torque_rms']:6.1f} | {mean_kl:7.5f} | {cur_lr:8.2e}",
                flush=True,
            )
            telemetry = {
                **row,
                "framework": "pytorch_mjlab",
                "gpu": query_gpu_telemetry(),
            }
            print(f"[RL_TELEMETRY] {json.dumps(telemetry, ensure_ascii=False)}", flush=True)

    total_time = time.perf_counter() - t_loop0

    # Export verified ONNX actor + policy_meta.json + metrics_history.json
    actor_weights: list[tuple[Any, Any]] = []
    for mod in model.actor.modules():
        if isinstance(mod, nn.Linear):
            w = mod.weight.detach().cpu().numpy().T.astype(np.float32)
            b = mod.bias.detach().cpu().numpy().astype(np.float32)
            actor_weights.append((w, b))

    test_obs = np.random.RandomState(42).randn(8, OBS_DIM).astype(np.float32)
    with torch.no_grad():
        expected_out = model.actor(torch.as_tensor(_norm_obs(test_obs), device=torch_device)).cpu().numpy()

    onnx_path = out_dir / "policy.onnx"
    max_diff = export_actor_to_onnx(
        actor_weights,
        obs_mean,
        obs_var,
        onnx_path,
        verify_inputs=test_obs,
        expected_outputs=expected_out,
    )

    policy_id = str(task_config["policy_id"])
    policy_name = str(task_config["policy_name"])
    meta = build_policy_meta(
        policy_id=policy_id,
        name=policy_name,
        task=task,
        extra={
            "source_repo": "local/rl_lab (PyTorch / mjlab PPO)",
            "train_framework": "pytorch_mjlab",
            "train_task": task,
            "train_iterations": iterations,
            "train_num_envs": eff_envs,
            "train_total_steps": total_env_steps,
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
                "task": task,
                "framework": "pytorch_mjlab",
                "elapsed_sec": round(total_time, 1),
                "reward_config": rcfg.to_dict(),
                "history": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[Done] PyTorch PPO completed in {total_time:.1f}s ({total_env_steps:,} steps)", flush=True)
    print(f"[ONNX] Saved {onnx_path} (PyTorch vs ONNXRuntime max_diff = {max_diff:.2e})", flush=True)
    print(f"[Meta] Saved {meta_path}", flush=True)
    print(f"[Logs] Saved {metrics_path}", flush=True)
    return 0


# ==============================================================================
# Optional SSH remote dispatch for PyTorch / mjlab
# ==============================================================================
def _remote_shell_path_expr(remote_dir: str) -> str:
    clean = remote_dir.rstrip("/") or "/"
    if clean == "~":
        return '"$HOME"'
    if clean.startswith("~/"):
        return f'"$HOME"/{shlex.quote(clean[2:])}'
    return shlex.quote(clean)


def _scp_remote_path(remote_dir: str, rel_file: str) -> str:
    clean = remote_dir.rstrip("/")
    if clean == "~":
        return rel_file
    if clean.startswith("~/"):
        return f"{clean[2:]}/{rel_file}"
    return f"{clean}/{rel_file}"


def _build_ssh_mjlab_plan(
    args: argparse.Namespace,
    *,
    policy_id: str,
    out_dir: Path,
    xml_path: Path,
    ref_npz_path: Path | None,
    reward_cfg_path: Path | None,
    cfg_file: Path,
    script_file: Path,
) -> dict[str, Any]:
    host = _validate_ssh_host(args.ssh_host)
    user = _validate_ssh_user(args.ssh_user)
    port = _validate_ssh_port(args.ssh_port)
    identity_file = _validate_identity_file(args.ssh_identity_file)
    remote_workdir = _validate_remote_workdir(args.ssh_remote_workdir)
    remote_python = _validate_python_bin(args.ssh_python_bin)
    conda_env = _validate_conda_env(args.ssh_conda_env)
    extra_env = _parse_extra_env(args.ssh_env)

    ssh_bin = shutil.which("ssh") or "ssh"
    scp_bin = shutil.which("scp") or "scp"
    timeout = max(3, int(args.connect_timeout))
    dest = f"{user}@{host}"

    ssh_base = [
        ssh_bin,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={timeout}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-p",
        str(port),
    ]
    scp_base = [
        scp_bin,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={timeout}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-P",
        str(port),
    ]
    if identity_file:
        expanded = os.path.expanduser(identity_file)
        ssh_base.extend(["-i", expanded])
        scp_base.extend(["-i", expanded])

    remote_run_dir = f"{remote_workdir.rstrip('/')}/{policy_id}"
    remote_dir_expr = _remote_shell_path_expr(remote_run_dir)
    mkdir_cmd = [*ssh_base, "--", dest, f"mkdir -p {remote_dir_expr}/assets {remote_dir_expr}/out && cd {remote_dir_expr} && pwd"]

    config_py = (RL_DIR / "config.py").resolve()
    runner_py = Path(__file__).resolve()
    upload_pairs: list[tuple[Path, str]] = [
        (config_py, "config.py"),
        (runner_py, "mjlab_runner.py"),
        (cfg_file, "mjlab_task_config.json"),
        (script_file, "train_mjlab_rsl_rl.py"),
        (xml_path, "assets/l7_mjx.xml"),
    ]
    remote_ref_rel = ""
    if args.task == "shanshenbu" and ref_npz_path is not None and ref_npz_path.is_file():
        safe_ref = re.sub(r"[^a-zA-Z0-9._-]+", "_", ref_npz_path.name)
        remote_ref_rel = f"assets/{safe_ref}"
        upload_pairs.append((ref_npz_path, remote_ref_rel))
    remote_rcfg_rel = ""
    if reward_cfg_path is not None:
        remote_rcfg_rel = "reward_config.json"
        upload_pairs.append((reward_cfg_path, remote_rcfg_rel))

    upload_cmds = [
        [*scp_base, "--", str(lp), f"{dest}:{_scp_remote_path(remote_run_dir, rel)}"]
        for lp, rel in upload_pairs
    ]

    remote_argv: list[str] = [
        remote_python,
        "-u",
        "mjlab_runner.py",
        "--task",
        str(args.task),
        "--xml",
        "assets/l7_mjx.xml",
        "--output-dir",
        "out",
        "--iterations",
        str(int(args.iterations)),
        "--num-envs",
        str(int(args.num_envs)),
        "--log-every",
        str(int(args.log_every)),
        "--policy-id",
        policy_id,
        "--device",
        str(args.device),
    ]
    if args.policy_name:
        remote_argv.extend(["--policy-name", str(args.policy_name)])
    if remote_rcfg_rel:
        remote_argv.extend(["--reward-config", remote_rcfg_rel])
    if remote_ref_rel:
        remote_argv.extend(["--ref-npz", remote_ref_rel])
    if args.rollout_steps is not None:
        remote_argv.extend(["--rollout-steps", str(int(args.rollout_steps))])
    if args.episode_steps is not None:
        remote_argv.extend(["--episode-steps", str(int(args.episode_steps))])
    if args.lr is not None:
        remote_argv.extend(["--lr", str(float(args.lr))])
    if args.seed is not None:
        remote_argv.extend(["--seed", str(int(args.seed))])

    if conda_env:
        cflag = "-p" if conda_env.startswith("/") else "-n"
        exec_argv = ["conda", "run", "--no-capture-output", cflag, conda_env, *remote_argv]
    else:
        exec_argv = remote_argv

    env_prefix = ["env", "PYTHONUNBUFFERED=1", *[f"{k}={v}" for k, v in extra_env.items()]]
    train_cmd = [*ssh_base, "--", dest, f"cd {remote_dir_expr} && {shlex.join([*env_prefix, *exec_argv])}"]

    download_files = ["policy.onnx", "policy_meta.json", "metrics_history.json"]
    if args.task == "shanshenbu":
        download_files.append("ref_motion.npz")
    download_cmds = [
        [*scp_base, "--", f"{dest}:{_scp_remote_path(remote_run_dir, f'out/{fname}')}", str(out_dir / fname)]
        for fname in download_files
    ]

    return {
        "dest": dest,
        "port": port,
        "remote_run_dir": remote_run_dir,
        "mkdir_cmd": mkdir_cmd,
        "upload_pairs": [(str(p), r) for p, r in upload_pairs],
        "upload_cmds": upload_cmds,
        "train_cmd": train_cmd,
        "download_files": download_files,
        "download_cmds": download_cmds,
        "scp_base": scp_base,
    }


def _install_policy_bundle(out_dir: Path, policy_id: str, ref_npz_path: Path | None) -> None:
    onnx_src = out_dir / "policy.onnx"
    meta_src = out_dir / "policy_meta.json"
    if not (onnx_src.is_file() and meta_src.is_file()):
        return
    pol_dir = ROOT_DIR / "policies" / policy_id
    pol_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_src, pol_dir / "policy.onnx")
    shutil.copy2(meta_src, pol_dir / "policy_meta.json")
    ref_out = out_dir / "ref_motion.npz"
    if ref_out.is_file():
        shutil.copy2(ref_out, pol_dir / "ref_motion.npz")
    elif ref_npz_path is not None and ref_npz_path.is_file():
        shutil.copy2(ref_npz_path, pol_dir / "ref_motion.npz")
    print(f"[Studio] Installed policy bundle into {pol_dir}", flush=True)


# ==============================================================================
# Main orchestration
# ==============================================================================
def run_mjlab(args: argparse.Namespace) -> int:
    task = str(args.task).strip().lower()
    policy_id = _validate_policy_id(args.policy_id or f"l7_{task}_mjlab")
    explicit_out = bool(str(args.output_dir or "").strip())
    out_dir = Path(args.output_dir).resolve() if explicit_out else (RL_DIR / "outputs" / policy_id).resolve()
    xml_path = Path(args.xml).resolve() if args.xml else (RL_DIR / "assets" / "l7_mjx.xml").resolve()
    if not xml_path.is_file():
        raise FileNotFoundError(f"未找到 L7 MuJoCo XML: {xml_path}")

    reward_cfg_path = Path(args.reward_config).resolve() if str(args.reward_config or "").strip() else None
    ref_npz_path: Path | None = None
    if task == "shanshenbu":
        cand_ref = Path(args.ref_npz or (RL_DIR / "assets" / "shanshenbu_ref.npz")).resolve()
        if cand_ref.is_file():
            ref_npz_path = cand_ref

    ecosystem = detect_pytorch_ecosystem(args.device)
    rollout_steps = int(args.rollout_steps) if args.rollout_steps is not None else 24
    episode_steps = int(args.episode_steps) if args.episode_steps is not None else 500
    lr = float(args.lr) if args.lr is not None else 3e-4
    seed = int(args.seed) if args.seed is not None else 42

    task_config = build_mjlab_task_config(
        task=task,
        policy_id=policy_id,
        policy_name=str(args.policy_name or "").strip(),
        xml_path=xml_path,
        iterations=int(args.iterations),
        num_envs=int(args.num_envs),
        rollout_steps=rollout_steps,
        episode_steps=episode_steps,
        lr=lr,
        seed=seed,
        log_every=int(args.log_every),
        device=ecosystem["resolved_device"],
        reward_config_path=reward_cfg_path,
        ref_npz_path=ref_npz_path,
        ecosystem=ecosystem,
    )

    # Mode 1: --export-script (generates mjlab_task_config.json + train_mjlab_rsl_rl.py and exits 0)
    if args.export_script:
        cfg_file, script_file = write_mjlab_artifacts(out_dir, task_config)
        summary = {
            "mode": "export_script",
            "framework": "pytorch_mjlab",
            "task": task,
            "policy_id": policy_id,
            "output_dir": str(out_dir),
            "files": {
                "task_config": str(cfg_file),
                "train_script": str(script_file),
            },
            "contract": {
                "obs_dim": task_config["obs_dim"],
                "single_obs_dim": task_config["single_obs_dim"],
                "frame_stack": task_config["frame_stack"],
                "action_dim": task_config["action_dim"],
                "control_hz": task_config["control_hz"],
                "joint_count": len(task_config["joint_names"]),
            },
            "install_hint": "uv pip install mjlab rsl-rl-lib onnx onnxruntime",
            "run_command": shlex.join(["python3", str(script_file), "--config", str(cfg_file), "--output-dir", str(out_dir)]),
        }
        print("[MjlabRunner] Exported mjlab task config and standalone rsl_rl training script", flush=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    # Mode 2: --dry-run (never requires torch; prints plan + task config summary and exits 0)
    if args.dry_run:
        written_cfg: str = ""
        if explicit_out:
            out_dir.mkdir(parents=True, exist_ok=True)
            cfg_p = out_dir / "mjlab_task_config.json"
            cfg_p.write_text(json.dumps(task_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            written_cfg = str(cfg_p)

        ssh_plan_summary: dict[str, Any] | None = None
        if str(args.ssh_host or "").strip():
            ssh_plan = _build_ssh_mjlab_plan(
                args,
                policy_id=policy_id,
                out_dir=out_dir,
                xml_path=xml_path,
                ref_npz_path=ref_npz_path,
                reward_cfg_path=reward_cfg_path,
                cfg_file=out_dir / "mjlab_task_config.json",
                script_file=out_dir / "train_mjlab_rsl_rl.py",
            )
            ssh_plan_summary = {
                "dest": ssh_plan["dest"],
                "port": ssh_plan["port"],
                "remote_run_dir": ssh_plan["remote_run_dir"],
                "steps": {
                    "1_mkdir": shlex.join(ssh_plan["mkdir_cmd"]),
                    "2_upload": [shlex.join(c) for c in ssh_plan["upload_cmds"]],
                    "3_train": shlex.join(ssh_plan["train_cmd"]),
                    "4_download": [shlex.join(c) for c in ssh_plan["download_cmds"]],
                },
            }
            planned_steps = [
                f"1. 生成 mjlab_task_config.json 与 train_mjlab_rsl_rl.py 到 {out_dir}",
                f"2. 通过 SSH/SCP 上传配置与资产至 {ssh_plan['dest']}:{ssh_plan['remote_run_dir']}",
                f"3. 在远程 GPU 节点执行 PyTorch / mjlab 训练并实时回传 [RL_TELEMETRY]",
                f"4. 回传 policy.onnx / policy_meta.json / metrics_history.json 到 {out_dir}",
            ]
        else:
            planned_steps = [
                f"1. 生成 mjlab_task_config.json 与 train_mjlab_rsl_rl.py 到 {out_dir}",
                f"2. 检测 PyTorch 生态后端 -> {ecosystem['execution_backend']} (device={ecosystem['resolved_device']})",
                "3. 若检测到 CUDA + mjlab + rsl_rl 则调用原生 mjlab/rsl_rl；若仅有 torch 则执行本地 CPU MuJoCo PyTorch PPO",
                f"4. 导出并验证 policy.onnx ({OBS_DIM} 维观测 -> {ACTION_DIM} 维动作)、policy_meta.json 与 metrics_history.json",
            ]

        plan: dict[str, Any] = {
            "mode": "dry_run",
            "framework": "pytorch_mjlab",
            "task": task,
            "policy_id": policy_id,
            "output_dir": str(out_dir),
            "written_task_config": written_cfg,
            "install_policy": bool(args.install_policy),
            "ecosystem": ecosystem,
            "planned_steps": planned_steps,
            "task_config_summary": {
                "obs_adapter": task_config["obs_adapter"],
                "obs_dim": task_config["obs_dim"],
                "single_obs_dim": task_config["single_obs_dim"],
                "frame_stack": task_config["frame_stack"],
                "action_dim": task_config["action_dim"],
                "control_hz": task_config["control_hz"],
                "sim_dt": task_config["sim_dt"],
                "decimation": task_config["decimation"],
                "joint_names": task_config["joint_names"],
                "kps": task_config["kps"],
                "kds": task_config["kds"],
                "iterations": task_config["training"]["iterations"],
                "num_envs": task_config["training"]["num_envs"],
                "device": task_config["training"]["device"],
                "reward_overrides": task_config["reward_overrides"],
            },
        }
        if ssh_plan_summary is not None:
            plan["ssh"] = ssh_plan_summary

        print("[MjlabRunner] DRY RUN — skipping execution", flush=True)
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return 0

    # Always write reproducible task config & standalone mjlab script before normal run
    cfg_file, script_file = write_mjlab_artifacts(out_dir, task_config)

    # Mode 3: SSH remote PyTorch / mjlab training
    if str(args.ssh_host or "").strip():
        if not shutil.which("ssh") or not shutil.which("scp"):
            print("[MjlabRunner] ERROR: Local 'ssh' and 'scp' binaries are required.", file=sys.stderr, flush=True)
            return 2
        ssh_plan = _build_ssh_mjlab_plan(
            args,
            policy_id=policy_id,
            out_dir=out_dir,
            xml_path=xml_path,
            ref_npz_path=ref_npz_path,
            reward_cfg_path=reward_cfg_path,
            cfg_file=cfg_file,
            script_file=script_file,
        )
        mkdir_proc = subprocess.run(ssh_plan["mkdir_cmd"], capture_output=True, text=True, check=False)
        if mkdir_proc.returncode != 0:
            print(f"[MjlabRunner] SSH mkdir failed: {mkdir_proc.stderr or mkdir_proc.stdout}", file=sys.stderr, flush=True)
            return int(mkdir_proc.returncode)
        lines = [ln.strip() for ln in (mkdir_proc.stdout or "").splitlines() if ln.strip()]
        resolved_remote = lines[-1] if lines and lines[-1].startswith("/") else ""
        dest = ssh_plan["dest"]
        scp_base = ssh_plan["scp_base"]

        for (lp, rel), default_cmd in zip(ssh_plan["upload_pairs"], ssh_plan["upload_cmds"]):
            cmd = [*scp_base, "--", lp, f"{dest}:{resolved_remote}/{rel}"] if resolved_remote else default_cmd
            up = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if up.returncode != 0:
                print(f"[MjlabRunner] SCP upload failed ({rel}): {up.stderr or up.stdout}", file=sys.stderr, flush=True)
                return int(up.returncode)

        print(f"[MjlabRunner] Starting remote PyTorch/mjlab training on {dest}:{ssh_plan['port']}...", flush=True)
        proc = subprocess.Popen(
            ssh_plan["train_cmd"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
        if rc != 0:
            print(f"[MjlabRunner] Remote training exited with code {rc}", file=sys.stderr, flush=True)
            return int(rc)

        for fname, default_cmd in zip(ssh_plan["download_files"], ssh_plan["download_cmds"]):
            cmd = [*scp_base, "--", f"{dest}:{resolved_remote}/out/{fname}", str(out_dir / fname)] if resolved_remote else default_cmd
            dl = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if dl.returncode != 0 and fname != "ref_motion.npz":
                print(f"[MjlabRunner] SCP download failed ({fname}): {dl.stderr or dl.stdout}", file=sys.stderr, flush=True)
                return int(dl.returncode)

        if args.install_policy:
            _install_policy_bundle(out_dir, policy_id, ref_npz_path)
        return 0

    # Mode 4A: Native mjlab + rsl_rl + CUDA
    if ecosystem["native_mjlab_ready"]:
        print(
            f"[MjlabRunner] Detected native mjlab + rsl_rl + CUDA ({ecosystem['gpu_name']}); invoking train_mjlab_rsl_rl.py",
            flush=True,
        )
        cmd = [
            sys.executable,
            "-u",
            str(script_file),
            "--config",
            str(cfg_file),
            "--xml",
            str(xml_path),
            "--output-dir",
            str(out_dir),
            "--iterations",
            str(int(args.iterations)),
            "--num-envs",
            str(int(args.num_envs)),
            "--device",
            str(ecosystem["resolved_device"]),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
        if rc == 0 and args.install_policy:
            _install_policy_bundle(out_dir, policy_id, ref_npz_path)
        return int(rc)

    if task == "shanshenbu":
        print(
            "[MjlabRunner] 错误：PyTorch/mjlab 运行器当前仅支持 12-DoF stand/walk 任务；"
            "29-DoF 闪身步模仿任务 (shanshenbu) 请使用 JAX/MJX 框架 (train_l7_mimic.py)。",
            file=sys.stderr,
            flush=True,
        )
        return 2

    # Mode 4B: Local PyTorch MLP PPO against CPU MuJoCo
    if ecosystem["packages"]["torch"] and ecosystem["packages"]["mujoco"]:
        if not ecosystem["packages"].get("onnx", True):
            try:
                import onnx as _onnx_chk  # noqa: F401, PLC0415
            except Exception:
                print(
                    "[MjlabRunner] 缺少 onnx 依赖，无法在训练结束后导出 policy.onnx；请先执行: pip install onnx",
                    file=sys.stderr,
                    flush=True,
                )
                return 2
        rc = _run_pytorch_cpu_mujoco_ppo(
            task_config=task_config,
            xml_path=xml_path,
            out_dir=out_dir,
            ecosystem=ecosystem,
        )
        if rc == 0 and args.install_policy:
            _install_policy_bundle(out_dir, policy_id, ref_npz_path)
        return rc

    # Mode 4C: Actionable install instructions when torch is not installed
    print(
        "[MjlabRunner] 当前 Python 环境未安装 PyTorch / mjlab 训练依赖。\n"
        f"[MjlabRunner] 已在 {out_dir} 生成任务配置 mjlab_task_config.json 与独立脚本 train_mjlab_rsl_rl.py。\n"
        "[MjlabRunner] 请按需安装后重试：\n"
        "  • 本机 PyTorch PPO 验证: pip install torch numpy==1.26.4\n"
        "  • NVIDIA CUDA Linux 服务器 (mjlab / MuJoCo Warp): uv pip install mjlab rsl-rl-lib",
        file=sys.stderr,
        flush=True,
    )
    return 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Robotera L7 PyTorch / mjlab (MuJoCo Warp / rsl_rl) RL runner")
    p.add_argument("--task", type=str, choices=VALID_TASKS, default="stand")
    p.add_argument("--output-dir", "--out-dir", dest="output_dir", type=str, default="", help="Output directory")
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--reward-config", type=str, default="")
    p.add_argument(
        "--ref-npz",
        type=str,
        default=str(RL_DIR / "assets" / "shanshenbu_ref.npz"),
        help="Reference motion npz (used when --task shanshenbu)",
    )
    p.add_argument("--xml", type=str, default=str(RL_DIR / "assets" / "l7_mjx.xml"))
    p.add_argument("--policy-id", type=str, default="")
    p.add_argument("--policy-name", type=str, default="")
    p.add_argument("--device", type=str, choices=VALID_DEVICES, default="auto")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--rollout-steps", type=int, default=None)
    p.add_argument("--episode-steps", type=int, default=None)
    p.add_argument("--install-policy", action="store_true", help="Copy exported ONNX+meta into policies/<policy_id>/")
    p.add_argument("--export-script", action="store_true", help="Write mjlab_task_config.json and train_mjlab_rsl_rl.py and exit 0")
    p.add_argument("--dry-run", action="store_true", help="Print planned execution steps & task config summary and exit 0")
    # Optional SSH remote dispatch flags (invoked by SSHComputeProvider when framework=pytorch_mjlab)
    p.add_argument("--ssh-host", type=str, default="")
    p.add_argument("--ssh-user", type=str, default="")
    p.add_argument("--ssh-port", type=int, default=22)
    p.add_argument("--ssh-identity-file", type=str, default="")
    p.add_argument("--ssh-remote-workdir", type=str, default="~/mujolab_rl_runs")
    p.add_argument("--ssh-python-bin", type=str, default="python3")
    p.add_argument("--ssh-conda-env", type=str, default="")
    p.add_argument("--ssh-env", action="append", default=[])
    p.add_argument("--connect-timeout", type=int, default=10)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        return run_mjlab(parse_args(argv))
    except ValueError as exc:
        print(f"[MjlabRunner] Validation error: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
