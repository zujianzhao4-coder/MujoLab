"""Pluggable Compute & BYOGPU registry for MujoLab RL training.

Supports:
  - Local GPU / Apple Silicon / CPU (`local` -> `rl_lab/local_runner.py`)
  - Remote SSH GPU servers (lab RTX 4090 / A100 / H100, AutoDL, RunPod, clusters -> `rl_lab/ssh_runner.py`)
  - Google Colab cloud GPU (`colab` -> `rl_lab/colab_launcher.py`)
  - Third-party `ComputeProvider` plugins registered via `ComputeRegistry.register_provider(...)`

Security invariants:
  - Never persist or accept plaintext SSH passwords (use SSH keys / identity_file / ssh-agent).
  - Never invoke `subprocess` with `shell=True`.
  - Strictly reject option-injection (`-...`) and shell metacharacters on host/user/paths/env.
  - Persist user targets to `compute_targets.json` with mode `0600`.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from studio.core.config import ROOT_DIR

BUILTIN_TARGET_IDS: tuple[str, ...] = ("local", "colab")
VALID_COMPUTE_KINDS: tuple[str, ...] = ("local", "ssh", "colab", "custom")
VALID_RL_FRAMEWORKS: tuple[str, ...] = ("mjx", "pytorch_mjlab")
DEFAULT_RL_FRAMEWORK: str = "mjx"
VALID_PROBE_STATUSES: tuple[str, ...] = ("ready", "degraded", "unavailable")
VALID_ACCELERATORS: tuple[str, ...] = ("cuda", "mps", "cpu", "colab", "unknown")

_TARGET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}$")
_PROVIDER_KIND_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9])?$")
_SINGLE_CHAR_HOST_RE = re.compile(r"^[A-Za-z0-9]$")
_SSH_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_CONDA_ENV_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SHELL_META_RE = re.compile(r"[;&|$`<>(){}\r\n\x00'\"!\\]")
_WHITESPACE_RE = re.compile(r"\s")
_FORBIDDEN_SECRET_KEYS = frozenset({"password", "ssh_password", "passphrase", "sudo_password"})

_REMOTE_PROBE_PY = (
    "import importlib.util, json, platform, shutil, subprocess\n"
    "def has(m):\n"
    "    try:\n"
    "        return importlib.util.find_spec(m) is not None\n"
    "    except Exception:\n"
    "        return False\n"
    "gpus = []\n"
    "if shutil.which('nvidia-smi'):\n"
    "    p = subprocess.run(\n"
    "        ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free,driver_version', '--format=csv,noheader,nounits'],\n"
    "        capture_output=True, text=True, timeout=4, check=False,\n"
    "    )\n"
    "    if p.returncode == 0:\n"
    "        for line in (p.stdout or '').splitlines():\n"
    "            parts = [x.strip() for x in line.split(',')]\n"
    "            if len(parts) >= 3:\n"
    "                try:\n"
    "                    idx = int(parts[0])\n"
    "                except ValueError:\n"
    "                    idx = len(gpus)\n"
    "                try:\n"
    "                    tot = float(parts[2])\n"
    "                except ValueError:\n"
    "                    tot = 0.0\n"
    "                try:\n"
    "                    free = float(parts[3]) if len(parts) > 3 else 0.0\n"
    "                except ValueError:\n"
    "                    free = 0.0\n"
    "                gpus.append({'index': idx, 'name': parts[1], 'memory_total_mb': tot, 'memory_free_mb': free, 'driver_version': parts[4] if len(parts) > 4 else '', 'backend': 'cuda'})\n"
    "print(json.dumps({'python_version': platform.python_version(), 'system': platform.system(), 'machine': platform.machine(), 'gpus': gpus, 'jax_mjx_ready': has('jax') and has('mujoco') and has('mujoco.mjx'), 'optax_ready': has('optax'), 'torch_ready': has('torch')}))\n"
)


class ComputeTargetNotFoundError(KeyError):
    """Raised when a requested compute target ID is not registered."""


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError, ImportError):
        return False


def validate_rl_framework(framework: Any) -> str:
    clean = str(framework if framework is not None else DEFAULT_RL_FRAMEWORK).strip().lower()
    if not clean:
        return DEFAULT_RL_FRAMEWORK
    if clean not in VALID_RL_FRAMEWORKS:
        raise ValueError(
            f"不支持的 RL 训练框架: {framework!r}，可选: {', '.join(VALID_RL_FRAMEWORKS)}"
        )
    return clean


def list_rl_frameworks() -> list[dict[str, Any]]:
    """Return available RL training frameworks with live local dependency checks."""
    jax_ready = _has_module("jax")
    mujoco_mjx_ready = _has_module("mujoco") and _has_module("mujoco.mjx")
    optax_ready = _has_module("optax")

    torch_ready = _has_module("torch")
    mjlab_ready = _has_module("mjlab")
    rsl_rl_ready = _has_module("rsl_rl")

    return [
        {
            "id": "mjx",
            "name": "MuJoCo MJX (JAX)",
            "description": "基于 JAX / MJX 的并行仿真训练（默认，兼容 Colab 与本机/SSH GPU）",
            "installed": bool(jax_ready and mujoco_mjx_ready and optax_ready),
            "packages": {
                "jax": bool(jax_ready),
                "mujoco_mjx": bool(mujoco_mjx_ready),
                "optax": bool(optax_ready),
            },
            "install_hint": "pip install jax mujoco-mjx optax onnx",
        },
        {
            "id": "pytorch_mjlab",
            "name": "PyTorch / mjlab",
            "description": "PyTorch 生态训练后端（支持本地 PyTorch PPO 与 NVIDIA CUDA 服务器的 mjlab / MuJoCo Warp）",
            "installed": bool(torch_ready or (mjlab_ready and rsl_rl_ready)),
            "packages": {
                "torch": bool(torch_ready),
                "mjlab": bool(mjlab_ready),
                "rsl_rl": bool(rsl_rl_ready),
            },
            "install_hint": "NVIDIA Linux: uv pip install mjlab rsl-rl-lib；本机验证: pip install torch numpy==1.26.4",
        },
    ]


def _find_colab_cli() -> str | None:
    exe = shutil.which("colab")
    if exe:
        return exe
    cand = Path.home() / ".local" / "bin" / "colab"
    if cand.is_file():
        return str(cand)
    return None


def default_compute_config_path() -> Path:
    base_override = (os.environ.get("MUJOLAB_CONFIG_DIR") or os.environ.get("ROBOTERA_CONFIG_DIR") or "").strip()
    base = Path(base_override).expanduser() if base_override else (Path.home() / ".config" / "mujolab")
    return base / "compute_targets.json"


# ---------------------------------------------------------------------------
# Strict security validators
# ---------------------------------------------------------------------------
def validate_target_id(target_id: Any) -> str:
    clean = str(target_id or "").strip()
    if not _TARGET_ID_RE.match(clean):
        raise ValueError(
            "非法 target_id（须为 2-48 位小写字母、数字、下划线或短横线，且以字母或数字开头）: "
            f"{target_id!r}"
        )
    return clean


def validate_ssh_host(host: Any) -> str:
    clean = str(host or "").strip()
    if not clean:
        raise ValueError("SSH 算力目标必须填写 host")
    if clean.startswith("-"):
        raise ValueError(f"非法 SSH host（禁止以 '-' 开头）: {clean!r}")
    if _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean):
        raise ValueError(f"非法 SSH host（包含空白或危险字符）: {clean!r}")
    if ".." in clean or clean.startswith(".") or clean.endswith("."):
        raise ValueError(f"非法 SSH host 格式: {clean!r}")

    # IPv4 / IPv6 literal (with or without surrounding brackets)
    ip_candidate = clean[1:-1] if (clean.startswith("[") and clean.endswith("]")) else clean
    try:
        ipaddress.ip_address(ip_candidate)
        return clean
    except ValueError:
        pass

    if not (_HOSTNAME_RE.match(clean) or _SINGLE_CHAR_HOST_RE.match(clean)):
        raise ValueError(f"非法 SSH host（仅允许合法主机名、IP 或 SSH 别名）: {clean!r}")
    return clean


def validate_ssh_user(user: Any, *, required: bool = True) -> str:
    clean = str(user or "").strip()
    if not clean:
        if required:
            raise ValueError("SSH 算力目标必须填写 user")
        return ""
    if clean.startswith("-"):
        raise ValueError(f"非法 SSH user（禁止以 '-' 开头）: {clean!r}")
    if not _SSH_USER_RE.match(clean):
        raise ValueError(f"非法 SSH user（包含非法字符）: {clean!r}")
    return clean


def validate_ssh_port(port: Any) -> int:
    if isinstance(port, bool):
        raise ValueError("SSH port 必须为 1..65535 的整数")
    try:
        value = int(port)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"SSH port 必须为整数: {port!r}") from exc
    if not (1 <= value <= 65535):
        raise ValueError(f"SSH port 必须在 1..65535 之间: {value}")
    return value


def validate_identity_file(path: Any) -> str:
    clean = str(path or "").strip()
    if not clean:
        return ""
    if clean.startswith("-"):
        raise ValueError(f"非法 identity_file（禁止以 '-' 开头）: {clean!r}")
    if _SHELL_META_RE.search(clean) or any(ord(ch) < 32 for ch in clean):
        raise ValueError(f"非法 identity_file（包含控制或 Shell 特殊字符）: {clean!r}")
    return clean


def validate_remote_workdir(path: Any) -> str:
    clean = str(path or "").strip() or "~/mujolab_rl_runs"
    if clean.startswith("-"):
        raise ValueError(f"非法 remote_workdir（禁止以 '-' 开头）: {clean!r}")
    if _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean) or any(ord(ch) < 32 for ch in clean):
        raise ValueError(f"非法 remote_workdir（包含空白或 Shell 元字符）: {clean!r}")
    if ".." in clean.split("/"):
        raise ValueError(f"非法 remote_workdir（禁止 '..' 路径穿越）: {clean!r}")
    return clean


def validate_python_bin(python_bin: Any) -> str:
    clean = str(python_bin or "").strip() or "python3"
    if clean.startswith("-"):
        raise ValueError(f"非法 python_bin（禁止以 '-' 开头）: {clean!r}")
    if _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean) or any(ord(ch) < 32 for ch in clean):
        raise ValueError(f"非法 python_bin（包含空白或 Shell 元字符）: {clean!r}")
    return clean


def validate_conda_env(conda_env: Any) -> str:
    clean = str(conda_env or "").strip()
    if not clean:
        return ""
    if clean.startswith("-"):
        raise ValueError(f"非法 conda_env（禁止以 '-' 开头）: {clean!r}")
    if not _CONDA_ENV_RE.match(clean):
        raise ValueError(f"非法 conda_env（包含非法字符）: {clean!r}")
    if ".." in clean.split("/"):
        raise ValueError(f"非法 conda_env（禁止 '..' 路径穿越）: {clean!r}")
    return clean


def validate_extra_env(extra_env: Any) -> dict[str, str]:
    if extra_env is None:
        return {}
    if not isinstance(extra_env, dict):
        raise ValueError("extra_env 必须是字符串键值对对象")
    cleaned: dict[str, str] = {}
    for raw_k, raw_v in extra_env.items():
        k = str(raw_k or "").strip()
        if not _ENV_KEY_RE.match(k):
            raise ValueError(f"非法环境变量名: {raw_k!r}")
        if k.lower() in _FORBIDDEN_SECRET_KEYS or "password" in k.lower():
            raise ValueError(f"禁止在 extra_env 中保存明文密码字段: {k!r}")
        v = str(raw_v if raw_v is not None else "")
        if any(ch in v for ch in ("\n", "\r", "\x00")):
            raise ValueError(f"环境变量值包含非法控制字符: {k!r}")
        cleaned[k] = v
    return cleaned


def parse_nvidia_smi_csv(stdout: str) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            idx = len(gpus)
        try:
            mem_total = float(parts[2])
        except ValueError:
            mem_total = 0.0
        try:
            mem_free = float(parts[3]) if len(parts) > 3 else 0.0
        except ValueError:
            mem_free = 0.0
        gpus.append(
            {
                "index": idx,
                "name": parts[1],
                "memory_total_mb": round(mem_total, 1),
                "memory_free_mb": round(mem_free, 1),
                "driver_version": parts[4] if len(parts) > 4 else "",
                "backend": "cuda",
            }
        )
    return gpus


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ComputeTargetConfig:
    """Configuration for a local, remote SSH, Colab, or custom compute target."""

    id: str
    name: str
    kind: str = "ssh"
    enabled: bool = True
    description: str = ""
    gpu_hint: str = ""
    host: str = ""
    port: int = 22
    user: str = ""
    identity_file: str = ""
    remote_workdir: str = "~/mujolab_rl_runs"
    python_bin: str = "python3"
    conda_env: str = ""
    extra_env: dict[str, str] = field(default_factory=dict)
    builtin: bool = False
    created_at: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "enabled": bool(self.enabled),
            "description": self.description,
            "gpu_hint": self.gpu_hint,
            "host": self.host,
            "port": int(self.port),
            "user": self.user,
            "identity_file": self.identity_file,
            "remote_workdir": self.remote_workdir,
            "python_bin": self.python_bin,
            "conda_env": self.conda_env,
            "extra_env": dict(self.extra_env),
            "builtin": bool(self.builtin),
            "created_at": float(self.created_at),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, builtin: bool | None = None) -> ComputeTargetConfig:
        raw_created = data.get("created_at")
        try:
            created_at = float(raw_created) if raw_created is not None else time.time()
        except (TypeError, ValueError):
            created_at = time.time()
        return cls(
            id=str(data.get("id") or "").strip(),
            name=str(data.get("name") or "").strip(),
            kind=str(data.get("kind") or "ssh").strip().lower(),
            enabled=bool(data.get("enabled", True)),
            description=str(data.get("description") or "").strip(),
            gpu_hint=str(data.get("gpu_hint") or "").strip(),
            host=str(data.get("host") or "").strip(),
            port=int(data.get("port", 22)) if data.get("port") is not None else 22,
            user=str(data.get("user") or "").strip(),
            identity_file=str(data.get("identity_file") or "").strip(),
            remote_workdir=str(data.get("remote_workdir") or "~/mujolab_rl_runs").strip(),
            python_bin=str(data.get("python_bin") or "python3").strip(),
            conda_env=str(data.get("conda_env") or "").strip(),
            extra_env=dict(data.get("extra_env") or {}),
            builtin=bool(data.get("builtin", False)) if builtin is None else builtin,
            created_at=created_at,
        )


@dataclass
class ComputeProbeResult:
    """Hardware & runtime readiness snapshot for a compute target."""

    target_id: str
    kind: str
    available: bool
    status: str = "unavailable"
    accelerator: str = "unknown"
    gpus: list[dict[str, Any]] = field(default_factory=list)
    python_version: str = ""
    jax_mjx_ready: bool = False
    torch_ready: bool = False
    detail: str = ""
    checked_at: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "kind": self.kind,
            "available": bool(self.available),
            "status": self.status,
            "accelerator": self.accelerator,
            "gpus": [dict(g) for g in self.gpus],
            "python_version": self.python_version,
            "jax_mjx_ready": bool(self.jax_mjx_ready),
            "torch_ready": bool(self.torch_ready),
            "detail": self.detail,
            "checked_at": float(self.checked_at),
        }


# ---------------------------------------------------------------------------
# Provider interface & built-in implementations
# ---------------------------------------------------------------------------
class ComputeProvider(ABC):
    """Extension point for compute backends (local, SSH, Colab, SLURM, RunPod, etc.)."""

    kind: str = ""
    display_name: str = ""
    description: str = ""

    @abstractmethod
    def probe(self, target: ComputeTargetConfig) -> ComputeProbeResult:
        """Probe hardware and RL runtime readiness for ``target``."""

    @abstractmethod
    def build_train_command(self, target: ComputeTargetConfig, job_spec: dict[str, Any]) -> list[str]:
        """Build a safe subprocess argv list (never shell=True) for training ``job_spec``."""

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "display_name": self.display_name or self.kind,
            "description": self.description,
            "builtin": self.kind in ("local", "ssh", "colab"),
        }


def _resolve_rl_dir(job_spec: dict[str, Any], default_rl_dir: Path | None) -> Path:
    raw = job_spec.get("rl_dir")
    if raw:
        return Path(str(raw))
    if default_rl_dir is not None:
        return default_rl_dir
    raw_root = job_spec.get("root_dir")
    if raw_root:
        return Path(str(raw_root)) / "rl_lab"
    return ROOT_DIR / "rl_lab"


def _resolve_output_dir(job_spec: dict[str, Any], rl_dir: Path) -> str:
    raw = job_spec.get("output_dir") or job_spec.get("out_dir")
    if raw:
        return str(raw)
    task = str(job_spec.get("task") or "stand").strip().lower()
    policy_id = str(job_spec.get("policy_id") or f"l7_{task}_v1").strip()
    return str(rl_dir / "outputs" / policy_id)


def _append_common_hyperparams(cmd: list[str], job_spec: dict[str, Any]) -> None:
    if job_spec.get("log_every") is not None:
        cmd.extend(["--log-every", str(int(job_spec["log_every"]))])
    policy_id = str(job_spec.get("policy_id") or "").strip()
    if policy_id:
        cmd.extend(["--policy-id", policy_id])
    policy_name = str(job_spec.get("policy_name") or "").strip()
    if policy_name:
        cmd.extend(["--policy-name", policy_name])
    reward_cfg = str(job_spec.get("reward_config") or "").strip()
    if reward_cfg:
        cmd.extend(["--reward-config", reward_cfg])
    ref_npz = str(job_spec.get("ref_npz") or "").strip()
    if ref_npz and str(job_spec.get("task") or "").strip().lower() == "shanshenbu":
        cmd.extend(["--ref-npz", ref_npz])
    if job_spec.get("lr") is not None:
        cmd.extend(["--lr", str(float(job_spec["lr"]))])
    if job_spec.get("seed") is not None:
        cmd.extend(["--seed", str(int(job_spec["seed"]))])
    if job_spec.get("rollout_steps") is not None:
        cmd.extend(["--rollout-steps", str(int(job_spec["rollout_steps"]))])
    if job_spec.get("episode_steps") is not None:
        cmd.extend(["--episode-steps", str(int(job_spec["episode_steps"]))])
    if bool(job_spec.get("install_policy", False)):
        cmd.append("--install-policy")


class LocalComputeProvider(ComputeProvider):
    """Run MJX RL training directly on the host machine (NVIDIA CUDA, Apple Silicon, or CPU)."""

    kind = "local"
    display_name = "Local GPU / CPU"
    description = "在本机直接运行 MJX RL 训练（支持 NVIDIA CUDA / Apple Silicon / CPU）"

    def __init__(self, *, rl_dir: Path | None = None) -> None:
        self._rl_dir = rl_dir

    def probe(self, target: ComputeTargetConfig) -> ComputeProbeResult:
        checked_at = time.time()
        py_ver = platform.python_version()
        gpus: list[dict[str, Any]] = []
        accelerator = "cpu"

        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            try:
                proc = subprocess.run(
                    [
                        nvidia_smi,
                        "--query-gpu=index,name,memory.total,memory.free,driver_version",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=4.0,
                    check=False,
                )
                if proc.returncode == 0:
                    gpus = parse_nvidia_smi_csv(proc.stdout)
                    if gpus:
                        accelerator = "cuda"
            except (subprocess.TimeoutExpired, OSError):
                pass

        if not gpus and platform.system() == "Darwin" and platform.machine() == "arm64":
            accelerator = "mps"
            chip_name = "Apple Silicon"
            sysctl_bin = shutil.which("sysctl")
            if sysctl_bin:
                try:
                    cp = subprocess.run(
                        [sysctl_bin, "-n", "machdep.cpu.brand_string"],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                        check=False,
                    )
                    if cp.returncode == 0 and (cp.stdout or "").strip():
                        chip_name = cp.stdout.strip()
                except (subprocess.TimeoutExpired, OSError):
                    pass
            gpus = [{"index": 0, "name": chip_name, "backend": "mps"}]

        jax_ready = _has_module("jax")
        mjx_ready = _has_module("mujoco") and _has_module("mujoco.mjx")
        optax_ready = _has_module("optax")
        jax_mjx_ready = jax_ready and mjx_ready
        torch_ready = _has_module("torch")

        if jax_mjx_ready and optax_ready and accelerator == "cuda":
            status = "ready"
            detail = f"已就绪：{len(gpus)}x {gpus[0]['name']} (CUDA + JAX/MJX)"
        elif jax_mjx_ready and accelerator == "cuda":
            status = "degraded"
            detail = "检测到 NVIDIA CUDA 与 JAX/MJX，但缺少 optax：pip install optax onnx"
        elif jax_mjx_ready:
            status = "degraded"
            hw = gpus[0]["name"] if gpus else "CPU"
            detail = f"本机 JAX/MJX 已安装（{hw}），无 NVIDIA CUDA GPU，仅建议小规模调试或切换远程 GPU"
        else:
            status = "degraded"
            missing = [
                pkg
                for ok, pkg in ((jax_ready, "jax"), (mjx_ready, "mujoco-mjx"), (optax_ready, "optax"))
                if not ok
            ]
            install_cmd = (
                "pip install jax[cuda12] mujoco-mjx optax onnx"
                if accelerator == "cuda"
                else "pip install jax mujoco-mjx optax onnx"
            )
            detail = f"本机可用但缺少 RL 训练依赖 ({', '.join(missing)})；安装命令: {install_cmd}"

        return ComputeProbeResult(
            target_id=target.id,
            kind=self.kind,
            available=True,
            status=status,
            accelerator=accelerator,
            gpus=gpus,
            python_version=py_ver,
            jax_mjx_ready=jax_mjx_ready,
            torch_ready=torch_ready,
            detail=detail,
            checked_at=checked_at,
        )

    def build_train_command(self, target: ComputeTargetConfig, job_spec: dict[str, Any]) -> list[str]:
        rl_dir = _resolve_rl_dir(job_spec, self._rl_dir)
        framework = validate_rl_framework(job_spec.get("framework", DEFAULT_RL_FRAMEWORK))
        if framework == "pytorch_mjlab":
            runner_path = rl_dir / "mjlab_runner.py"
            if not runner_path.is_file():
                raise FileNotFoundError(f"未找到 PyTorch / mjlab 训练脚本: {runner_path}")
        else:
            runner_path = rl_dir / "local_runner.py"
            if not runner_path.is_file():
                raise FileNotFoundError(f"未找到本地训练脚本: {runner_path}")

        python_exe = str(job_spec.get("python_executable") or "").strip()
        if not python_exe:
            python_exe = target.python_bin if target.python_bin and target.python_bin != "python3" else sys.executable
        if _SHELL_META_RE.search(python_exe) or any(ord(ch) < 32 for ch in python_exe) or python_exe.startswith("-"):
            raise ValueError(f"非法本地 python_executable: {python_exe!r}")

        task = str(job_spec.get("task") or "stand").strip().lower()
        iterations = int(job_spec.get("iterations") or (120 if task == "stand" else 300))
        num_envs = int(job_spec.get("num_envs") or 2048)
        out_dir = _resolve_output_dir(job_spec, rl_dir)

        cmd = [
            python_exe,
            "-u",
            str(runner_path),
            "--task",
            task,
            "--output-dir",
            out_dir,
            "--iterations",
            str(iterations),
            "--num-envs",
            str(num_envs),
        ]
        _append_common_hyperparams(cmd, job_spec)
        if framework == "pytorch_mjlab":
            device = str(job_spec.get("device") or "").strip().lower()
            if device in ("auto", "cuda", "mps", "cpu"):
                cmd.extend(["--device", device])
            if bool(job_spec.get("export_script", False)):
                cmd.append("--export-script")
        if bool(job_spec.get("dry_run", False)):
            cmd.append("--dry-run")
        return cmd


class SSHComputeProvider(ComputeProvider):
    """Run MJX RL training on a user-owned remote Linux GPU server via OpenSSH + SCP."""

    kind = "ssh"
    display_name = "Remote SSH GPU Server"
    description = "连接自有 RTX 4090 / A100 / H100 / AutoDL / RunPod / 集群 SSH 服务器执行远程训练"

    def __init__(self, *, rl_dir: Path | None = None, connect_timeout_sec: int = 6) -> None:
        self._rl_dir = rl_dir
        self._connect_timeout_sec = max(2, int(connect_timeout_sec))

    @staticmethod
    def _build_remote_probe_command(target: ComputeTargetConfig) -> str:
        py_bin = validate_python_bin(target.python_bin)
        conda_env = validate_conda_env(target.conda_env)
        quoted_script = shlex.quote(_REMOTE_PROBE_PY)
        if conda_env:
            flag = "-p" if conda_env.startswith("/") else "-n"
            return f"conda run {flag} {shlex.quote(conda_env)} {shlex.quote(py_bin)} -c {quoted_script}"
        return f"{shlex.quote(py_bin)} -c {quoted_script}"

    def probe(self, target: ComputeTargetConfig) -> ComputeProbeResult:
        checked_at = time.time()
        host = validate_ssh_host(target.host)
        user = validate_ssh_user(target.user, required=True)
        port = validate_ssh_port(target.port)
        identity_file = validate_identity_file(target.identity_file)
        validate_remote_workdir(target.remote_workdir)
        validate_python_bin(target.python_bin)
        validate_conda_env(target.conda_env)

        ssh_bin = shutil.which("ssh")
        if not ssh_bin:
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=False,
                status="unavailable",
                accelerator="unknown",
                detail="未找到本机 ssh 客户端",
                checked_at=checked_at,
            )

        remote_cmd = self._build_remote_probe_command(target)
        ssh_cmd = [
            ssh_bin,
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self._connect_timeout_sec}",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-p",
            str(port),
        ]
        if identity_file:
            ssh_cmd.extend(["-i", os.path.expanduser(identity_file)])
        ssh_cmd.extend(["--", f"{user}@{host}", remote_cmd])

        try:
            proc = subprocess.run(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=float(self._connect_timeout_sec + 6),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=False,
                status="unavailable",
                accelerator="unknown",
                detail=f"SSH 连接超时 ({user}@{host}:{port})",
                checked_at=checked_at,
            )
        except OSError as exc:
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=False,
                status="unavailable",
                accelerator="unknown",
                detail=f"SSH 执行失败: {exc}",
                checked_at=checked_at,
            )

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"exit={proc.returncode}"
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=False,
                status="unavailable",
                accelerator="unknown",
                detail=f"SSH 探测失败 ({user}@{host}:{port}): {tail}",
                checked_at=checked_at,
            )

        # Parse the last JSON line (skip MOTD / conda banner lines)
        info: dict[str, Any] | None = None
        for line in reversed((proc.stdout or "").splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, dict):
                        info = parsed
                        break
                except json.JSONDecodeError:
                    continue

        if info is None:
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=True,
                status="degraded",
                accelerator="unknown",
                detail=f"SSH 已连通 ({user}@{host}:{port})，但无法解析远程 Python 探测 JSON",
                checked_at=checked_at,
            )

        gpus = [g for g in (info.get("gpus") or []) if isinstance(g, dict)]
        py_ver = str(info.get("python_version") or "")
        jax_mjx_ready = bool(info.get("jax_mjx_ready", False))
        optax_ready = bool(info.get("optax_ready", True))
        torch_ready = bool(info.get("torch_ready", False))
        accelerator = "cuda" if gpus else "cpu"

        if gpus and jax_mjx_ready and optax_ready:
            status = "ready"
            detail = f"已就绪：{len(gpus)}x {gpus[0].get('name', 'CUDA GPU')} @ {host}"
        elif gpus and not jax_mjx_ready:
            status = "degraded"
            detail = (
                f"已连通 {len(gpus)}x {gpus[0].get('name', 'CUDA GPU')}，但远程缺少 jax/mujoco-mjx；"
                "请在远程安装: pip install jax[cuda12] mujoco-mjx optax onnx"
            )
        elif gpus:
            status = "degraded"
            detail = f"已连通 {gpus[0].get('name', 'CUDA GPU')}，远程缺少 optax：pip install optax onnx"
        elif jax_mjx_ready:
            status = "degraded"
            detail = f"已连通 {host}（未检测到 NVIDIA GPU，仅 CPU）"
        else:
            status = "degraded"
            detail = f"已连通 {host}，但未检测到 GPU 且缺少 jax/mujoco-mjx"

        return ComputeProbeResult(
            target_id=target.id,
            kind=self.kind,
            available=True,
            status=status,
            accelerator=accelerator,
            gpus=gpus,
            python_version=py_ver,
            jax_mjx_ready=jax_mjx_ready,
            torch_ready=torch_ready,
            detail=detail,
            checked_at=checked_at,
        )

    def build_train_command(self, target: ComputeTargetConfig, job_spec: dict[str, Any]) -> list[str]:
        rl_dir = _resolve_rl_dir(job_spec, self._rl_dir)
        framework = validate_rl_framework(job_spec.get("framework", DEFAULT_RL_FRAMEWORK))

        host = validate_ssh_host(target.host)
        user = validate_ssh_user(target.user, required=True)
        port = validate_ssh_port(target.port)
        identity_file = validate_identity_file(target.identity_file)
        remote_workdir = validate_remote_workdir(target.remote_workdir)
        remote_python = validate_python_bin(target.python_bin)
        conda_env = validate_conda_env(target.conda_env)
        extra_env = validate_extra_env(target.extra_env)

        local_python = str(job_spec.get("python_executable") or sys.executable)
        task = str(job_spec.get("task") or "stand").strip().lower()
        iterations = int(job_spec.get("iterations") or (120 if task == "stand" else 300))
        num_envs = int(job_spec.get("num_envs") or 2048)
        out_dir = _resolve_output_dir(job_spec, rl_dir)

        if framework == "pytorch_mjlab":
            runner_path = rl_dir / "mjlab_runner.py"
            if not runner_path.is_file():
                raise FileNotFoundError(f"未找到 PyTorch / mjlab 训练脚本: {runner_path}")
            cmd = [
                local_python,
                "-u",
                str(runner_path),
                "--ssh-host",
                host,
                "--ssh-user",
                user,
                "--ssh-port",
                str(port),
                "--ssh-remote-workdir",
                remote_workdir,
                "--ssh-python-bin",
                remote_python,
                "--task",
                task,
                "--output-dir",
                out_dir,
                "--iterations",
                str(iterations),
                "--num-envs",
                str(num_envs),
            ]
            if identity_file:
                cmd.extend(["--ssh-identity-file", identity_file])
            if conda_env:
                cmd.extend(["--ssh-conda-env", conda_env])
            for env_k, env_v in extra_env.items():
                cmd.extend(["--ssh-env", f"{env_k}={env_v}"])
            _append_common_hyperparams(cmd, job_spec)
            device = str(job_spec.get("device") or "").strip().lower()
            if device in ("auto", "cuda", "mps", "cpu"):
                cmd.extend(["--device", device])
            if bool(job_spec.get("export_script", False)):
                cmd.append("--export-script")
            if bool(job_spec.get("dry_run", False)):
                cmd.append("--dry-run")
            return cmd

        runner_path = rl_dir / "ssh_runner.py"
        if not runner_path.is_file():
            raise FileNotFoundError(f"未找到 SSH 训练脚本: {runner_path}")

        cmd = [
            local_python,
            "-u",
            str(runner_path),
            "--host",
            host,
            "--user",
            user,
            "--port",
            str(port),
            "--remote-workdir",
            remote_workdir,
            "--python-bin",
            remote_python,
            "--task",
            task,
            "--output-dir",
            out_dir,
            "--iterations",
            str(iterations),
            "--num-envs",
            str(num_envs),
        ]
        if identity_file:
            cmd.extend(["--identity-file", identity_file])
        if conda_env:
            cmd.extend(["--conda-env", conda_env])
        for env_k, env_v in extra_env.items():
            cmd.extend(["--env", f"{env_k}={env_v}"])
        _append_common_hyperparams(cmd, job_spec)
        if bool(job_spec.get("dry_run", False)):
            cmd.append("--dry-run")
        return cmd


class ColabComputeProvider(ComputeProvider):
    """Run MJX RL training on Google Colab cloud GPUs via `rl_lab/colab_launcher.py`."""

    kind = "colab"
    display_name = "Google Colab Cloud GPU"
    description = "通过 colab CLI 自动拉起 T4 / L4 / A100 / H100 云端训练会话"

    def __init__(
        self,
        *,
        rl_dir: Path | None = None,
        colab_prober: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._rl_dir = rl_dir
        self._colab_prober = colab_prober

    def probe(self, target: ComputeTargetConfig) -> ComputeProbeResult:
        checked_at = time.time()
        if self._colab_prober is not None:
            info = self._colab_prober() or {}
            installed = bool(info.get("installed", False))
            available = bool(info.get("available", False))
            sessions = info.get("sessions") if isinstance(info.get("sessions"), list) else []
            gpus = [
                {"name": f"Colab {s.get('gpu', 'GPU')} ({s.get('name', 'session')})", "backend": "colab"}
                for s in sessions
                if isinstance(s, dict)
            ]
            balance = info.get("balance")
            err = str(info.get("error") or "").strip()
            if available:
                status = "ready"
                bal_txt = f"，余额 {balance} CU" if balance is not None else ""
                detail = f"Colab CLI 已就绪（活跃会话 {len(sessions)}{bal_txt}）"
            elif installed:
                status = "degraded"
                detail = err or "已安装 colab CLI，但当前离线或未登录"
            else:
                status = "unavailable"
                detail = err or "未找到 colab CLI（可选：pip install colab-cli 或改用 Local / SSH GPU）"
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=available or installed,
                status=status,
                accelerator="colab" if (available or installed) else "unknown",
                gpus=gpus,
                jax_mjx_ready=available,
                torch_ready=available,
                detail=detail,
                checked_at=checked_at,
            )

        colab_bin = _find_colab_cli()
        if not colab_bin:
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=False,
                status="unavailable",
                accelerator="unknown",
                detail="未找到 colab CLI（请确认 ~/.local/bin/colab 已安装，或使用本机/SSH GPU）",
                checked_at=checked_at,
            )

        try:
            proc = subprocess.run(
                [colab_bin, "usage"],
                capture_output=True,
                text=True,
                timeout=6.0,
                check=False,
            )
            ok = proc.returncode == 0
            detail = (
                f"Colab CLI 已就绪 ({colab_bin})"
                if ok
                else f"已找到 colab CLI，但 colab usage 返回 {proc.returncode}"
            )
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=True,
                status="ready" if ok else "degraded",
                accelerator="colab",
                jax_mjx_ready=ok,
                torch_ready=ok,
                detail=detail,
                checked_at=checked_at,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return ComputeProbeResult(
                target_id=target.id,
                kind=self.kind,
                available=True,
                status="degraded",
                accelerator="colab",
                detail=f"Colab CLI 探测异常: {exc}",
                checked_at=checked_at,
            )

    def build_train_command(self, target: ComputeTargetConfig, job_spec: dict[str, Any]) -> list[str]:
        framework = validate_rl_framework(job_spec.get("framework", DEFAULT_RL_FRAMEWORK))
        if framework == "pytorch_mjlab":
            raise ValueError("Google Colab 算力目标当前仅支持 JAX/MJX (jax_mjx) 框架；请切换至本机或远程 NVIDIA SSH 服务器运行 PyTorch / mjlab。")
        if bool(job_spec.get("dry_run", False)):
            plan_json = json.dumps(
                {
                    "ok": True,
                    "mode": "dry_run",
                    "target": target.id,
                    "kind": "colab",
                    "framework": framework,
                    "task": str(job_spec.get("task") or "stand"),
                    "gpu": str(job_spec.get("gpu") or target.gpu_hint or "L4"),
                    "iterations": int(job_spec.get("iterations") or 120),
                    "num_envs": int(job_spec.get("num_envs") or 2048),
                    "policy_id": str(job_spec.get("policy_id") or ""),
                },
                ensure_ascii=False,
            )
            python_exe = str(job_spec.get("python_executable") or sys.executable)
            return [python_exe, "-c", f"print({plan_json!r})"]

        rl_dir = _resolve_rl_dir(job_spec, self._rl_dir)
        launcher_path = rl_dir / "colab_launcher.py"
        if not launcher_path.is_file():
            raise FileNotFoundError(f"未找到训练启动脚本: {launcher_path}")

        python_exe = str(job_spec.get("python_executable") or sys.executable)
        gpu = str(job_spec.get("gpu") or target.gpu_hint or "L4").strip().upper()
        session = str(job_spec.get("session") or "l7-rl-lab").strip()
        task = str(job_spec.get("task") or "stand").strip().lower()
        num_envs = int(job_spec.get("num_envs") or 2048)
        iterations = int(job_spec.get("iterations") or (120 if task == "stand" else 300))
        log_every = int(job_spec.get("log_every") or 5)
        policy_id = str(job_spec.get("policy_id") or f"l7_{task}_v1").strip()
        out_dir = _resolve_output_dir(job_spec, rl_dir)

        cmd = [
            python_exe,
            "-u",
            str(launcher_path),
            "--gpu",
            gpu,
            "--session",
            session,
            "--task",
            task,
            "--num-envs",
            str(num_envs),
            "--iterations",
            str(iterations),
            "--log-every",
            str(log_every),
            "--policy-id",
            policy_id,
            "--out-dir",
            out_dir,
        ]
        if bool(job_spec.get("keep_session", True)):
            cmd.append("--keep-session")
        policy_name = str(job_spec.get("policy_name") or "").strip()
        if policy_name:
            cmd.extend(["--policy-name", policy_name])
        reward_cfg = str(job_spec.get("reward_config") or "").strip()
        if reward_cfg:
            cmd.extend(["--reward-config", reward_cfg])
        if bool(job_spec.get("install_policy", True)):
            cmd.append("--install-policy")
        if job_spec.get("lr") is not None:
            cmd.extend(["--lr", str(float(job_spec["lr"]))])
        if job_spec.get("seed") is not None:
            cmd.extend(["--seed", str(int(job_spec["seed"]))])
        if job_spec.get("rollout_steps") is not None:
            cmd.extend(["--rollout-steps", str(int(job_spec["rollout_steps"]))])
        if job_spec.get("episode_steps") is not None:
            cmd.extend(["--episode-steps", str(int(job_spec["episode_steps"]))])
        ref_npz = str(job_spec.get("ref_npz") or "").strip()
        if ref_npz and task == "shanshenbu":
            cmd.extend(["--ref-npz", ref_npz])
        return cmd


# ---------------------------------------------------------------------------
# ComputeRegistry
# ---------------------------------------------------------------------------
class ComputeRegistry:
    """Thread-safe registry for built-in, SSH, and custom plugin compute targets."""

    def __init__(
        self,
        config_path: Path | None = None,
        *,
        root_dir: Path | None = None,
        rl_dir: Path | None = None,
        colab_prober: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.root_dir = Path(root_dir) if root_dir else ROOT_DIR
        self.rl_dir = Path(rl_dir) if rl_dir else (self.root_dir / "rl_lab")
        self.config_path = Path(config_path) if config_path is not None else default_compute_config_path()

        self._providers: dict[str, ComputeProvider] = {}
        self._builtins: dict[str, ComputeTargetConfig] = {}
        self._targets: dict[str, ComputeTargetConfig] = {}
        self._persisted_ids: set[str] = set()

        self.register_provider(LocalComputeProvider(rl_dir=self.rl_dir))
        self.register_provider(SSHComputeProvider(rl_dir=self.rl_dir))
        self.register_provider(ColabComputeProvider(rl_dir=self.rl_dir, colab_prober=colab_prober))

        self._builtins["local"] = ComputeTargetConfig(
            id="local",
            name="本机算力 (CUDA / Apple Silicon / CPU)",
            kind="local",
            enabled=True,
            description="使用本机 NVIDIA CUDA GPU、Apple Silicon 或 CPU 运行 MJX RL 训练",
            gpu_hint="auto",
            python_bin=sys.executable,
            builtin=True,
            created_at=0.0,
        )
        self._builtins["colab"] = ComputeTargetConfig(
            id="colab",
            name="Google Colab 云端 GPU",
            kind="colab",
            enabled=True,
            description="通过 Colab CLI 自动拉起 T4 / L4 / A100 / H100 云端训练会话",
            gpu_hint="L4",
            builtin=True,
            created_at=0.0,
        )

        self._load_persisted_targets()

    # ------------------------------------------------------------------
    # Extension hooks
    # ------------------------------------------------------------------
    def register_provider(self, provider: ComputeProvider, *, replace: bool = False) -> None:
        if not isinstance(provider, ComputeProvider):
            raise TypeError("provider 必须继承自 ComputeProvider")
        kind = str(getattr(provider, "kind", "") or "").strip().lower()
        if not _PROVIDER_KIND_RE.match(kind):
            raise ValueError(f"非法 provider kind: {kind!r}")
        with self._lock:
            if kind in self._providers and not replace:
                raise ValueError(f"ComputeProvider kind 已存在: {kind!r}（如需覆盖请传入 replace=True）")
            self._providers[kind] = provider

    def register_target(
        self,
        target: ComputeTargetConfig,
        *,
        persist: bool = False,
    ) -> ComputeTargetConfig:
        if not isinstance(target, ComputeTargetConfig):
            raise TypeError("target 必须是 ComputeTargetConfig 实例")
        with self._lock:
            validated = self._validate_target(target, allow_builtin_id=False)
            self._targets[validated.id] = validated
            if persist:
                self._persisted_ids.add(validated.id)
                self._save_persisted_targets_locked()
            return validated

    # ------------------------------------------------------------------
    # Validation & persistence
    # ------------------------------------------------------------------
    def _validate_target(
        self,
        target: ComputeTargetConfig,
        *,
        allow_builtin_id: bool = False,
    ) -> ComputeTargetConfig:
        tid = validate_target_id(target.id)
        if not allow_builtin_id and tid in BUILTIN_TARGET_IDS:
            raise ValueError(f"内置算力目标不可覆盖: {tid}")

        name = str(target.name or "").strip() or tid
        kind = str(target.kind or "").strip().lower()
        allowed_kinds = set(VALID_COMPUTE_KINDS) | set(self._providers.keys())
        if kind not in allowed_kinds:
            raise ValueError(f"不支持的 compute kind: {kind!r}，可选: {', '.join(sorted(allowed_kinds))}")

        if kind == "ssh":
            host = validate_ssh_host(target.host)
            user = validate_ssh_user(target.user, required=True)
            port = validate_ssh_port(target.port)
            identity_file = validate_identity_file(target.identity_file)
            remote_workdir = validate_remote_workdir(target.remote_workdir)
            python_bin = validate_python_bin(target.python_bin)
            conda_env = validate_conda_env(target.conda_env)
        else:
            host = validate_ssh_host(target.host) if str(target.host or "").strip() else ""
            user = validate_ssh_user(target.user, required=False)
            port = validate_ssh_port(target.port)
            identity_file = validate_identity_file(target.identity_file)
            remote_workdir = validate_remote_workdir(target.remote_workdir)
            python_bin = validate_python_bin(target.python_bin)
            conda_env = validate_conda_env(target.conda_env)

        extra_env = validate_extra_env(target.extra_env)
        return ComputeTargetConfig(
            id=tid,
            name=name,
            kind=kind,
            enabled=bool(target.enabled),
            description=str(target.description or "").strip(),
            gpu_hint=str(target.gpu_hint or "").strip(),
            host=host,
            port=port,
            user=user,
            identity_file=identity_file,
            remote_workdir=remote_workdir,
            python_bin=python_bin,
            conda_env=conda_env,
            extra_env=extra_env,
            builtin=bool(target.builtin) if allow_builtin_id else False,
            created_at=float(target.created_at or time.time()),
        )

    def _load_persisted_targets(self) -> None:
        if not self.config_path.is_file():
            return
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception:
            return
        items = raw.get("targets") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        if not isinstance(items, list):
            return
        with self._lock:
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    cfg = ComputeTargetConfig.from_dict(item, builtin=False)
                    validated = self._validate_target(cfg, allow_builtin_id=False)
                    self._targets[validated.id] = validated
                    self._persisted_ids.add(validated.id)
                except Exception:
                    continue

    def _save_persisted_targets_locked(self) -> None:
        parent = self.config_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(parent, 0o700)
        except OSError:
            pass

        payload = {
            "version": 1,
            "targets": [
                self._targets[tid].as_dict()
                for tid in sorted(self._persisted_ids)
                if tid in self._targets and not self._targets[tid].builtin
            ],
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

        fd, tmp_name = tempfile.mkstemp(prefix=".compute_targets.", suffix=".tmp", dir=str(parent))
        tmp_path = Path(tmp_name)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
            os.replace(tmp_path, self.config_path)
            os.chmod(self.config_path, 0o600)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------
    # Public CRUD, probing, and command resolution
    # ------------------------------------------------------------------
    def list_providers(self) -> list[dict[str, Any]]:
        with self._lock:
            order = {"local": 0, "ssh": 1, "colab": 2}
            providers = sorted(
                self._providers.values(),
                key=lambda p: (order.get(p.kind, 10), p.kind),
            )
            return [p.describe() for p in providers]

    def list_targets(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered: list[ComputeTargetConfig] = [
                self._builtins["local"],
                self._builtins["colab"],
            ]
            user_targets = sorted(
                self._targets.values(),
                key=lambda t: (float(t.created_at), t.id),
            )
            ordered.extend(user_targets)
            return [t.as_dict() for t in ordered]

    def get_target(self, target_id: str) -> ComputeTargetConfig:
        clean = str(target_id or "").strip()
        with self._lock:
            if clean in self._builtins:
                return self._builtins[clean]
            if clean in self._targets:
                return self._targets[clean]
        raise ComputeTargetNotFoundError(f"未找到算力目标: {target_id}")

    def upsert_target(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")

        for secret_key in _FORBIDDEN_SECRET_KEYS:
            val = payload.get(secret_key)
            if val is not None and str(val).strip() != "":
                raise ValueError("安全策略禁止保存明文 SSH 密码，请改用 identity_file 密钥或 ssh-agent")

        raw_id = payload.get("id") or payload.get("target_id")
        if not raw_id or not str(raw_id).strip():
            raise ValueError("请提供算力目标 id")
        tid = validate_target_id(raw_id)
        if tid in BUILTIN_TARGET_IDS:
            raise ValueError(f"内置算力目标不可修改或覆盖: {tid}")

        with self._lock:
            existing = self._targets.get(tid)
            created_at = existing.created_at if existing is not None else time.time()
            merged = dict(payload)
            merged["id"] = tid
            merged["builtin"] = False
            merged["created_at"] = created_at
            cfg = ComputeTargetConfig.from_dict(merged, builtin=False)
            validated = self._validate_target(cfg, allow_builtin_id=False)
            self._targets[validated.id] = validated
            self._persisted_ids.add(validated.id)
            self._save_persisted_targets_locked()
            return validated.as_dict()

    def delete_target(self, target_id: str) -> str:
        clean = str(target_id or "").strip()
        if clean in BUILTIN_TARGET_IDS:
            raise ValueError(f"内置算力目标不可删除: {clean}")
        tid = validate_target_id(clean)
        with self._lock:
            if tid not in self._targets:
                raise ComputeTargetNotFoundError(f"未找到算力目标: {target_id}")
            del self._targets[tid]
            self._persisted_ids.discard(tid)
            self._save_persisted_targets_locked()
            return tid

    def _get_provider_for_target(self, target: ComputeTargetConfig) -> ComputeProvider:
        with self._lock:
            provider = self._providers.get(target.kind)
        if provider is None:
            raise ValueError(f"未找到 kind={target.kind!r} 对应的 ComputeProvider 插件")
        return provider

    def probe_target(self, target_id: str) -> ComputeProbeResult:
        target = self.get_target(target_id)
        provider = self._get_provider_for_target(target)
        return provider.probe(target)

    def probe_all(self) -> list[ComputeProbeResult]:
        with self._lock:
            ids = ["local", "colab", *sorted(self._targets.keys())]
        results: list[ComputeProbeResult] = []
        for tid in ids:
            target = self.get_target(tid)
            if not target.enabled:
                results.append(
                    ComputeProbeResult(
                        target_id=target.id,
                        kind=target.kind,
                        available=False,
                        status="unavailable",
                        accelerator="unknown",
                        detail="该算力目标已被禁用",
                    )
                )
                continue
            try:
                results.append(self.probe_target(tid))
            except Exception as exc:
                results.append(
                    ComputeProbeResult(
                        target_id=target.id,
                        kind=target.kind,
                        available=False,
                        status="unavailable",
                        accelerator="unknown",
                        detail=f"探测失败: {exc}",
                    )
                )
        return results

    def resolve_train_command(self, target_id: str, job_spec: dict[str, Any]) -> list[str]:
        target = self.get_target(target_id)
        if not target.enabled:
            raise ValueError(f"算力目标已禁用: {target.id}")
        provider = self._get_provider_for_target(target)
        spec = dict(job_spec or {})
        spec.setdefault("root_dir", str(self.root_dir))
        spec.setdefault("rl_dir", str(self.rl_dir))
        return provider.build_train_command(target, spec)
