"""Extensible local environment inspection and in-app deployment manager.

Design goals:
- **Zero hardcoded user paths**: derives all locations from ``ROOT_DIR`` or an
  injected ``root_dir`` (great for isolated unit tests).
- **Extensible provider/component registry**: call ``EnvManager.register(spec)``
  to plug in future robot packs, simulators, model weights, or CLI tools without
  changing the API or UI.
- **Strict allowlist execution**: deployment endpoints only invoke registered
  component deployers (never raw shell commands from HTTP payloads), validate
  mirror URLs, stream real-time subprocess logs, support cancellation, and offer
  ``dry_run=True`` previews.
"""

from __future__ import annotations

import copy
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from studio.core.cloud_sync import find_rclone, get_cloud_config, list_rclone_remotes
from studio.core.config import (
    LOG,
    POLICIES_DIR,
    ROOT_DIR,
    VENV_MJPYTHON,
    VENV_PYTHON,
    venv_mjpython_path,
    venv_python_path,
)
from studio.core.registry import MODELS, model_asset_ready

VENV_DIR = ROOT_DIR / ".venv"

CATEGORY_META: dict[str, dict[str, Any]] = {
    "runtime": {"title": "核心运行时", "order": 1},
    "packages": {"title": "Python 依赖", "order": 2},
    "models": {"title": "机器人模型资产", "order": 3},
    "weights": {"title": "AI 姿态与策略权重", "order": 4},
    "tools": {"title": "外部 CLI 与云算力工具", "order": 5},
    "permissions": {"title": "系统设备权限", "order": 6},
}

DEFAULT_MIRRORS: dict[str, dict[str, str]] = {
    "tsinghua": {
        "key": "tsinghua",
        "label": "清华镜像 (国内推荐)",
        "index_url": "https://pypi.tuna.tsinghua.edu.cn/simple",
    },
    "aliyun": {
        "key": "aliyun",
        "label": "阿里云镜像",
        "index_url": "https://mirrors.aliyun.com/pypi/simple/",
    },
    "ustc": {
        "key": "ustc",
        "label": "中科大镜像",
        "index_url": "https://pypi.mirrors.ustc.edu.cn/simple/",
    },
    "pypi": {
        "key": "pypi",
        "label": "PyPI 官方源",
        "index_url": "https://pypi.org/simple",
    },
}

# Lightweight core simulation & studio packages (cross-platform, zero vision lock-in)
CORE_PACKAGE_PINS: tuple[tuple[str, str, bool], ...] = (
    ("mujoco", "4.0.1", False),
    ("numpy", "1.26.4", False),
    ("scipy", "1.17.1", False),
    ("fastapi", "0.167.0", False),
    ("uvicorn", "0.56.0", False),
    ("mink", "1.4.0", False),
    ("onnxruntime", "1.32.0", False),
    ("trimesh", "5.2.4", False),
    ("websockets", "17.4", False),
    ("glfw", "2.11.1", False),
    ("qpsolvers", "4.13.0", False),
)

# Optional [vision] extras (only required for video retargeting & webcam hand tracking)
VISION_EXTRA_PINS: tuple[tuple[str, str, bool], ...] = (
    ("mediapipe", "0.10.21", True),
    ("opencv-python", "4.11.0.86", False),
)

FORBIDDEN_PACKAGES: tuple[str, ...] = ("dex-retargeting",)

GENERATED_REQUIRED_FILES: tuple[str, ...] = (
    "generated/star1_clean.urdf",
    "generated/xbot_l_clean.xml",
    "generated/xhand1_pro_u_left_clean.xml",
    "generated/xhand1_pro_u_right_clean.xml",
)

_SAFE_COMPONENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,63}$")


class DeployConflictError(RuntimeError):
    """Raised when a mutating deployment job is already active."""


class DeployCancelledError(RuntimeError):
    """Raised internally when a deployment job is cancelled."""


@dataclass
class EnvContext:
    """Paths and runtime context passed to component check & deploy functions."""

    root_dir: Path
    venv_dir: Path
    venv_python: Path
    venv_mjpython: Path
    policies_dir: Path

    @property
    def active_python(self) -> Path:
        if self.venv_python.is_file():
            return self.venv_python
        return Path(sys.executable)


@dataclass
class EnvCheckOutcome:
    """Result returned by a component's ``check_fn``."""

    status: str  # "ok" | "missing" | "outdated" | "warning" | "error"
    installed_version: str = ""
    detail: str = ""
    hint: str = ""
    actions: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvComponentSpec:
    """Declarative specification for a local environment component."""

    id: str
    name: str
    category: str
    required: bool
    description: str
    check_fn: Callable[[EnvContext], EnvCheckOutcome]
    deploy_fn: Callable[[EnvContext, DeployContext], None] | None = None
    expected_version: str = ""
    estimated_size_mb: int = 0
    can_auto_deploy: bool = False
    deploy_action_label: str = "部署"
    docs_url: str = ""
    manual_command: str = ""
    tags: tuple[str, ...] = ()

    def catalog_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "category_title": CATEGORY_META.get(self.category, {}).get("title", self.category),
            "required": self.required,
            "description": self.description,
            "expected_version": self.expected_version,
            "estimated_size_mb": self.estimated_size_mb,
            "can_auto_deploy": bool(self.can_auto_deploy and self.deploy_fn is not None),
            "deploy_action_label": self.deploy_action_label,
            "docs_url": self.docs_url,
            "manual_command": self.manual_command,
            "tags": list(self.tags),
        }


@dataclass
class DeployJob:
    """Live state of an asynchronous in-app deployment task."""

    job_id: str
    component_ids: list[str]
    mirror_key: str
    mirror_url: str
    dry_run: bool = False
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    current_component: str = ""
    current_step: str = "排队中"
    error: str = ""
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=500))
    component_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    post_status: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    _cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _active_proc: subprocess.Popen[str] | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def append_log(self, line: str) -> None:
        text = line.rstrip("\r\n")
        if not text:
            return
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{stamp}] {text}")

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:  # pragma: no cover
                pass

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def as_dict(self, *, include_post_status: bool = True) -> dict[str, Any]:
        with self._lock:
            log_lines = list(self.logs)
            comp_results = {k: dict(v) for k, v in self.component_results.items()}
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "component_ids": list(self.component_ids),
            "mirror_key": self.mirror_key,
            "mirror_url": self.mirror_url,
            "dry_run": self.dry_run,
            "status": self.status,
            "progress": round(float(self.progress), 4),
            "current_component": self.current_component,
            "current_step": self.current_step,
            "error": self.error,
            "logs": log_lines,
            "log_count": len(log_lines),
            "component_results": comp_results,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }
        if include_post_status and self.post_status is not None:
            payload["post_status"] = self.post_status
        return payload


class DeployContext:
    """Helper passed to each component's ``deploy_fn`` for logging & subprocesses."""

    def __init__(
        self,
        job: DeployJob,
        mirror_key: str,
        mirror_url: str,
        dry_run: bool,
        *,
        step_base: float,
        step_span: float,
    ) -> None:
        self.job = job
        self.mirror_key = mirror_key
        self.mirror_url = mirror_url
        self.dry_run = dry_run
        self._step_base = step_base
        self._step_span = step_span

    def log(self, message: str) -> None:
        self.job.append_log(message)

    def set_step(self, label: str, fraction: float | None = None) -> None:
        self.job.current_step = label
        if fraction is not None:
            clamped = min(max(float(fraction), 0.0), 1.0)
            self.job.progress = min(0.98, self._step_base + self._step_span * clamped)

    def check_cancelled(self) -> None:
        if self.job.cancelled:
            raise DeployCancelledError("部署任务已被用户取消")

    def pip_index_args(self) -> list[str]:
        if not self.mirror_url:
            return []
        args = ["-i", self.mirror_url]
        parsed = urlparse(self.mirror_url)
        if parsed.hostname and parsed.hostname != "pypi.org":
            args.extend(["--trusted-host", parsed.hostname])
        return args

    def run_cmd(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        step_label: str = "",
        timeout_s: float = 900.0,
    ) -> int:
        self.check_cancelled()
        if step_label:
            self.set_step(step_label)
        cmd_str = " ".join(str(x) for x in argv)
        if self.dry_run:
            self.log(f"[dry-run] {cmd_str}")
            return 0

        self.log(f"$ {cmd_str}")
        run_env = os.environ.copy()
        run_env["PYTHONUNBUFFERED"] = "1"
        run_env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        if env:
            run_env.update(env)

        proc = subprocess.Popen(
            [str(x) for x in argv],
            cwd=str(cwd) if cwd else None,
            env=run_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self.job._lock:
            self.job._active_proc = proc

        deadline = time.monotonic() + timeout_s
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                self.job.append_log(raw_line)
                if self.job.cancelled:
                    proc.terminate()
                    raise DeployCancelledError("部署任务已被用户取消")
                if time.monotonic() > deadline:
                    proc.kill()
                    raise RuntimeError(f"命令执行超时（>{int(timeout_s)}s）: {cmd_str}")
            rc = proc.wait(timeout=15.0)
        finally:
            with self.job._lock:
                self.job._active_proc = None

        if self.job.cancelled:
            raise DeployCancelledError("部署任务已被用户取消")
        if rc != 0:
            raise RuntimeError(f"命令退出码 {rc}: {cmd_str}")
        return rc


def validate_mirror_url(url: str) -> str:
    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("镜像地址不能为空")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError("自定义镜像必须为合法的 http:// 或 https:// URL")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("自定义镜像 URL 不能包含空白字符")
    return cleaned


def _installed_dist_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _system_python_candidates() -> list[str]:
    candidates = [
        shutil.which("python3.12"),
        "/opt/homebrew/bin/python3.12",
        "/usr/local/bin/python3.12",
        str(Path.home() / "miniforge3" / "bin" / "python"),
        shutil.which("python3"),
        shutil.which("python"),
        sys.executable,
    ]
    seen: set[str] = set()
    out: list[str] = []
    for item in candidates:
        if not item:
            continue
        p = str(Path(item))
        if p not in seen and Path(p).is_file():
            seen.add(p)
            out.append(p)
    return out


def _detect_ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 1)
    except (ValueError, OSError):  # pragma: no cover
        pass
    return None


def _find_colab_cli() -> str | None:
    found = shutil.which("colab")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / "colab",
        Path("/opt/homebrew/bin/colab"),
        Path("/usr/local/bin/colab"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _find_brew() -> str | None:
    found = shutil.which("brew")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/brew", "/usr/local/bin/brew"):
        if Path(candidate).is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Built-in component check & deploy implementations
# ---------------------------------------------------------------------------

def _check_python_venv(ctx: EnvContext) -> EnvCheckOutcome:
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    venv_ok = ctx.venv_python.is_file()
    mj_ok = ctx.venv_mjpython.is_file()
    in_venv = Path(sys.prefix).resolve() == ctx.venv_dir.resolve()
    if venv_ok and sys.version_info >= (3, 12):
        detail = f"项目虚拟环境已就绪（Python {py_ver}）"
        if platform.system() == "Darwin" and not mj_ok:
            mj_rel = (
                ctx.venv_mjpython.relative_to(ctx.root_dir)
                if ctx.venv_mjpython.is_relative_to(ctx.root_dir)
                else ctx.venv_mjpython
            )
            return EnvCheckOutcome(
                status="warning",
                installed_version=py_ver,
                detail="已检测到 .venv，但缺少 mjpython 启动器（请重新安装 mujoco>=4.0.1）",
                hint=f"点击修复核心依赖以生成 {mj_rel}",
                actions=["repair"],
                meta={"in_venv": in_venv, "venv_exists": True, "mjpython_exists": False},
            )
        return EnvCheckOutcome(
            status="ok",
            installed_version=py_ver,
            detail=detail + (" · 当前运行于 .venv" if in_venv else " · .venv 已存在"),
            meta={"in_venv": in_venv, "venv_exists": True, "mjpython_exists": mj_ok},
        )
    if not venv_ok:
        py_rel = (
            ctx.venv_python.relative_to(ctx.root_dir)
            if ctx.venv_python.is_relative_to(ctx.root_dir)
            else ctx.venv_python
        )
        return EnvCheckOutcome(
            status="missing",
            installed_version=py_ver,
            detail=f"未检测到项目虚拟环境 {py_rel}",
            hint="点击创建隔离虚拟环境 .venv",
            actions=["install"],
            meta={"in_venv": False, "venv_exists": False, "mjpython_exists": False},
        )
    return EnvCheckOutcome(
        status="outdated",
        installed_version=py_ver,
        detail=f"当前 Python 版本 {py_ver} 低于推荐版本 3.12",
        hint="建议使用 Python 3.12 重建 .venv",
        actions=["repair"],
        meta={"in_venv": in_venv, "venv_exists": venv_ok, "mjpython_exists": mj_ok},
    )


def _deploy_python_venv(ctx: EnvContext, dctx: DeployContext) -> None:
    if ctx.venv_python.is_file():
        dctx.log(f".venv 已存在：{ctx.venv_python}")
        return
    base_py = _system_python_candidates()[0]
    dctx.run_cmd(
        [base_py, "-m", "venv", str(ctx.venv_dir)],
        cwd=ctx.root_dir,
        step_label="创建项目隔离虚拟环境 .venv",
    )
    dctx.run_cmd(
        [str(ctx.venv_python), "-m", "pip", "install", "--upgrade", "pip", *dctx.pip_index_args()],
        cwd=ctx.root_dir,
        step_label="升级 .venv 内置 pip",
    )


def _check_opengl_mujoco(_ctx: EnvContext) -> EnvCheckOutcome:
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>")
        ver = getattr(mujoco, "__version__", "?")
        return EnvCheckOutcome(
            status="ok",
            installed_version=ver,
            detail=f"MuJoCo {ver} 物理核心可正常加载编译（ngeom={model.ngeom}）",
        )
    except Exception as exc:
        return EnvCheckOutcome(
            status="missing",
            detail=f"MuJoCo 物理引擎不可用: {type(exc).__name__}: {exc}",
            hint="点击安装 mujoco==4.0.1 及核心依赖",
            actions=["install"],
        )


def _check_core_python_deps(_ctx: EnvContext) -> EnvCheckOutcome:
    missing: list[str] = []
    mismatched: list[str] = []
    installed_map: dict[str, str] = {}

    for pkg, expected, strict in CORE_PACKAGE_PINS:
        ver = _installed_dist_version(pkg)
        if ver is None:
            missing.append(f"{pkg}>={expected}")
            continue
        installed_map[pkg] = ver
        if strict and ver != expected:
            mismatched.append(f"{pkg} ({ver} != {expected})")

    # Check optional [vision] status for informational summary (never blocks core simulation)
    mp_ver = _installed_dist_version("mediapipe")
    cv_ver = _installed_dist_version("opencv-python")
    vision_ready = bool(mp_ver and cv_ver)

    summary_parts = [
        f"mujoco {installed_map.get('mujoco', '缺')}",
        f"np {installed_map.get('numpy', '缺')}",
        f"mink {installed_map.get('mink', '缺')}",
    ]
    if mp_ver:
        summary_parts.append(f"mp {mp_ver}")
    summary_ver = " · ".join(summary_parts)

    if missing:
        return EnvCheckOutcome(
            status="missing",
            installed_version=summary_ver,
            detail=f"缺少 {len(missing)} 个核心仿真包：{', '.join(missing[:5])}" + ("…" if len(missing) > 5 else ""),
            hint="可执行轻量核心安装 (pip install -e .) 或按 requirements.txt 部署完整栈",
            actions=["install"],
            meta={"missing": missing, "mismatched": mismatched, "installed": installed_map},
        )
    if mismatched:
        return EnvCheckOutcome(
            status="outdated",
            installed_version=summary_ver,
            detail=f"核心依赖版本偏移：{'; '.join(mismatched)}",
            hint="点击修复以对齐依赖版本",
            actions=["repair"],
            meta={"missing": [], "mismatched": mismatched, "installed": installed_map},
        )
    suffix = "（含可选 [vision] 扩展）" if vision_ready else "（轻量核心模式；视频重定向可按需安装 [vision] 扩展）"
    return EnvCheckOutcome(
        status="ok",
        installed_version=summary_ver,
        detail=f"{len(CORE_PACKAGE_PINS)} 项核心 Python 仿真依赖全部就绪{suffix}",
        meta={"installed": installed_map, "vision_installed": vision_ready},
    )


def _check_vision_extras(_ctx: EnvContext) -> EnvCheckOutcome:
    missing: list[str] = []
    mismatched: list[str] = []
    installed_map: dict[str, str] = {}

    for pkg, expected, strict in VISION_EXTRA_PINS:
        ver = _installed_dist_version(pkg)
        if ver is None:
            missing.append(f"{pkg}=={expected}" if strict else f"{pkg}>={expected}")
            continue
        installed_map[pkg] = ver
        if strict and ver != expected:
            mismatched.append(f"{pkg} ({ver} != {expected})")

    mp_solutions_ok = False
    if "mediapipe" in installed_map:
        try:
            import mediapipe as mp

            mp_solutions_ok = hasattr(mp, "solutions")
        except Exception:
            mp_solutions_ok = False
        if not mp_solutions_ok:
            mismatched.append("mediapipe 缺少 solutions API（需 0.10.21）")

    summary_ver = (
        f"mp {installed_map.get('mediapipe', '未装')} · cv2 {installed_map.get('opencv-python', '未装')}"
    )
    if missing:
        return EnvCheckOutcome(
            status="missing",
            installed_version=summary_ver,
            detail=(
                f"未安装可选 [vision] 视觉扩展：{', '.join(missing)}"
                "（核心 MuJoCo 仿真、IK、RL 策略回放与 MCP 服务不受影响）"
            ),
            hint='仅在需要视频动作迁移或摄像头手部追踪时安装：pip install -e ".[vision]"',
            actions=["install"],
            meta={"missing": missing, "mismatched": mismatched, "installed": installed_map, "optional_extra": "vision"},
        )
    if mismatched:
        return EnvCheckOutcome(
            status="outdated",
            installed_version=summary_ver,
            detail=f"可选 [vision] 扩展版本不兼容：{'; '.join(mismatched)}",
            hint='点击修复以安装 mediapipe==0.10.21 与 numpy==1.26.4（pip install -e ".[vision]"）',
            actions=["repair"],
            meta={"missing": [], "mismatched": mismatched, "installed": installed_map, "optional_extra": "vision"},
        )
    return EnvCheckOutcome(
        status="ok",
        installed_version=summary_ver,
        detail="可选 [vision] 视觉扩展已就绪（MediaPipe solutions API + OpenCV），支持视频动作迁移与摄像头手部追踪",
        meta={"installed": installed_map, "mediapipe_solutions": mp_solutions_ok, "optional_extra": "vision"},
    )


def _deploy_vision_extras(ctx: EnvContext, dctx: DeployContext) -> None:
    if not ctx.venv_python.is_file():
        _deploy_python_venv(ctx, dctx)
    dctx.set_step("安装可选 [vision] 扩展（MediaPipe / OpenCV / rtmlib）", 0.15)
    dctx.run_cmd(
        [
            str(ctx.active_python),
            "-m",
            "pip",
            "install",
            "-e",
            ".[vision]",
            *dctx.pip_index_args(),
        ],
        cwd=ctx.root_dir,
        step_label="正在安装可选 [vision] 视觉扩展",
    )
    fix_script = ctx.root_dir / "scripts" / "fix_wheel_tags.py"
    if platform.system() == "Darwin" and fix_script.is_file():
        dctx.set_step("校准 macOS Apple Silicon Wheel 标签", 0.78)
        dctx.run_cmd(
            [str(ctx.active_python), str(fix_script)],
            cwd=ctx.root_dir,
            step_label="运行 scripts/fix_wheel_tags.py",
        )
    dctx.set_step("验证 pip check 依赖无冲突", 0.92)
    dctx.run_cmd(
        [str(ctx.active_python), "-m", "pip", "check"],
        cwd=ctx.root_dir,
        step_label="执行 pip check 一致性校验",
    )


def _deploy_core_python_deps(ctx: EnvContext, dctx: DeployContext) -> None:
    if not ctx.venv_python.is_file():
        _deploy_python_venv(ctx, dctx)
    req_file = ctx.root_dir / "requirements.txt"
    if not req_file.is_file():
        raise FileNotFoundError(f"未找到依赖清单：{req_file}")

    dctx.set_step("安装 requirements.txt 锁定依赖", 0.15)
    dctx.run_cmd(
        [
            str(ctx.active_python),
            "-m",
            "pip",
            "install",
            "-r",
            str(req_file),
            *dctx.pip_index_args(),
        ],
        cwd=ctx.root_dir,
        step_label="正在安装核心 Python 依赖包（MuJoCo / MediaPipe / Mink / FastAPI）",
    )

    fix_script = ctx.root_dir / "scripts" / "fix_wheel_tags.py"
    if platform.system() == "Darwin" and fix_script.is_file():
        dctx.set_step("校准 macOS Apple Silicon Wheel 标签", 0.78)
        dctx.run_cmd(
            [str(ctx.active_python), str(fix_script)],
            cwd=ctx.root_dir,
            step_label="运行 scripts/fix_wheel_tags.py",
        )

    dctx.set_step("验证 pip check 依赖无冲突", 0.92)
    dctx.run_cmd(
        [str(ctx.active_python), "-m", "pip", "check"],
        cwd=ctx.root_dir,
        step_label="执行 pip check 一致性校验",
    )


def _check_pip_integrity(ctx: EnvContext) -> EnvCheckOutcome:
    forbidden_found = [p for p in FORBIDDEN_PACKAGES if _installed_dist_version(p) is not None]
    if forbidden_found:
        return EnvCheckOutcome(
            status="error",
            detail=f"检测到冲突包：{', '.join(forbidden_found)}（会破坏 numpy==1.26.4 与 mediapipe）",
            hint="点击修复将卸载冲突包并校准锁定版本",
            actions=["repair"],
            meta={"forbidden": forbidden_found},
        )

    bad_wheels: list[str] = []
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        sp_candidates = list(ctx.venv_dir.glob("lib/python*/site-packages"))
        for sp in sp_candidates:
            for pattern in ("mediapipe-*.dist-info/WHEEL", "sounddevice-*.dist-info/WHEEL"):
                for wheel_file in sp.glob(pattern):
                    try:
                        txt = wheel_file.read_text(encoding="utf-8", errors="ignore")
                        if "x86_64" in txt and "universal2" not in txt and "arm64" not in txt:
                            bad_wheels.append(str(wheel_file.parent.name))
                    except OSError:
                        pass

    if bad_wheels:
        return EnvCheckOutcome(
            status="warning",
            detail=f"macOS WHEEL 标签需修复：{', '.join(bad_wheels)}",
            hint="点击修复自动执行 scripts/fix_wheel_tags.py",
            actions=["repair"],
            meta={"bad_wheels": bad_wheels},
        )

    return EnvCheckOutcome(
        status="ok",
        installed_version="clean",
        detail="未发现已知依赖冲突或非法 WHEEL 标签",
    )


def _deploy_pip_integrity(ctx: EnvContext, dctx: DeployContext) -> None:
    for pkg in FORBIDDEN_PACKAGES:
        if _installed_dist_version(pkg) is not None:
            dctx.run_cmd(
                [str(ctx.active_python), "-m", "pip", "uninstall", "-y", pkg],
                cwd=ctx.root_dir,
                step_label=f"卸载冲突包 {pkg}",
            )
    fix_script = ctx.root_dir / "scripts" / "fix_wheel_tags.py"
    if fix_script.is_file():
        dctx.run_cmd(
            [str(ctx.active_python), str(fix_script)],
            cwd=ctx.root_dir,
            step_label="修复 mediapipe WHEEL 标签",
        )
    dctx.run_cmd(
        [str(ctx.active_python), "-m", "pip", "check"],
        cwd=ctx.root_dir,
        step_label="运行 pip check 验证依赖树",
    )


def _check_rtmw3d(_ctx: EnvContext) -> EnvCheckOutcome:
    ver = _installed_dist_version("rtmlib")
    if ver:
        return EnvCheckOutcome(
            status="ok",
            installed_version=ver,
            detail=f"可选 [vision]/[pose] 扩展 rtmlib {ver} 已就绪，可在「视频动作迁移」启用 133 点 3D RTMW3D 后端",
            meta={"optional_extra": "vision"},
        )
    return EnvCheckOutcome(
        status="missing",
        detail="未安装可选 [vision]/[pose] 扩展 rtmlib（仅用于视频 133 点 3D 姿态估计，核心 MuJoCo 仿真无需此包）",
        hint='需要高精度全身视频动作迁移时可安装：pip install -e ".[vision]" 或 pip install -e ".[pose]"',
        actions=["install"],
        meta={"optional_extra": "vision"},
    )


def _deploy_rtmw3d(ctx: EnvContext, dctx: DeployContext) -> None:
    dctx.run_cmd(
        [
            str(ctx.active_python),
            "-m",
            "pip",
            "install",
            "rtmlib==0.0.16",
            "numpy==1.26.4",
            *dctx.pip_index_args(),
        ],
        cwd=ctx.root_dir,
        step_label="安装 rtmlib==0.0.16（保持 numpy==1.26.4 锁定）",
    )
    dctx.run_cmd(
        [str(ctx.active_python), "-m", "pip", "check"],
        cwd=ctx.root_dir,
        step_label="校验 pip 依赖兼容性",
    )


def _check_rl_torch(_ctx: EnvContext) -> EnvCheckOutcome:
    ver = _installed_dist_version("torch")
    if ver:
        accel = "CPU"
        try:
            import torch

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                accel = "Apple MPS"
            elif torch.cuda.is_available():
                accel = f"CUDA ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass
        return EnvCheckOutcome(
            status="ok",
            installed_version=f"{ver} ({accel})",
            detail=f"本地 PyTorch {ver} 可用于 RL 训练台（后端：{accel}）",
        )
    return EnvCheckOutcome(
        status="missing",
        detail="未安装本地 PyTorch（RL 训练台仍可通过 Colab 云端 GPU 运行）",
        hint="如需在本地 CPU / Apple Silicon MPS 运行 PPO 训练，可点击安装 PyTorch",
        actions=["install"],
    )


def _deploy_rl_torch(ctx: EnvContext, dctx: DeployContext) -> None:
    dctx.run_cmd(
        [
            str(ctx.active_python),
            "-m",
            "pip",
            "install",
            "torch",
            "numpy==1.26.4",
            *dctx.pip_index_args(),
        ],
        cwd=ctx.root_dir,
        step_label="安装本地 PyTorch（锁定 numpy==1.26.4 以保持 MediaPipe 兼容）",
    )
    dctx.run_cmd(
        [str(ctx.active_python), "-m", "pip", "check"],
        cwd=ctx.root_dir,
        step_label="执行 pip check 依赖校验",
    )


def _check_dataset_pyarrow(_ctx: EnvContext) -> EnvCheckOutcome:
    ver = _installed_dist_version("pyarrow")
    if ver:
        return EnvCheckOutcome(
            status="ok",
            installed_version=ver,
            detail=f"pyarrow {ver} 已就绪，LeRobot 数据集可直接导出标准 Parquet 文件",
        )
    return EnvCheckOutcome(
        status="missing",
        detail="未安装 pyarrow（当前 LeRobot 数据导出自动回退为 JSONL + NPZ 格式）",
        hint="安装 pyarrow 后可直接导出标准 .parquet 格式的 LeRobot v2.1 / v3.0 数据集",
        actions=["install"],
    )


def _deploy_dataset_pyarrow(ctx: EnvContext, dctx: DeployContext) -> None:
    dctx.run_cmd(
        [
            str(ctx.active_python),
            "-m",
            "pip",
            "install",
            "pyarrow",
            "numpy==1.26.4",
            *dctx.pip_index_args(),
        ],
        cwd=ctx.root_dir,
        step_label="安装 pyarrow（锁定 numpy==1.26.4）",
    )
    dctx.run_cmd(
        [str(ctx.active_python), "-m", "pip", "check"],
        cwd=ctx.root_dir,
        step_label="执行 pip check 依赖校验",
    )


def _model_group_specs(group: str) -> list[Any]:
    if group == "robotera":
        return [m for m in MODELS if m.category == "robotera"]
    if group == "menagerie":
        return [m for m in MODELS if m.source_repo == "google-deepmind/mujoco_menagerie"]
    if group == "community":
        return [
            m
            for m in MODELS
            if m.category != "robotera" and m.source_repo != "google-deepmind/mujoco_menagerie"
        ]
    return list(MODELS)


def _check_model_group(ctx: EnvContext, group: str, label: str) -> EnvCheckOutcome:
    specs = _model_group_specs(group)
    present = [m.model_id for m in specs if model_asset_ready(m, ctx.root_dir)]
    missing = [m.model_id for m in specs if not model_asset_ready(m, ctx.root_dir)]
    if not missing:
        return EnvCheckOutcome(
            status="ok",
            installed_version=f"{len(present)}/{len(specs)}",
            detail=f"{label} 全部就绪（{len(present)} 款模型资产完整）",
            meta={"present": present, "missing": []},
        )
    return EnvCheckOutcome(
        status="missing",
        installed_version=f"{len(present)}/{len(specs)}",
        detail=f"缺失 {len(missing)}/{len(specs)} 款模型：{', '.join(missing[:4])}" + ("…" if len(missing) > 4 else ""),
        hint="点击下载将从 GitHub 官方开源仓库拉取缺失模型并预处理",
        actions=["download"],
        meta={"present": present, "missing": missing},
    )


def _deploy_model_group(ctx: EnvContext, dctx: DeployContext, group: str) -> None:
    fetch_script = ctx.root_dir / "scripts" / "fetch_assets.py"
    dctx.run_cmd(
        [
            str(ctx.active_python),
            str(fetch_script),
            "--download",
            "--group",
            group,
            "--prepare",
        ],
        cwd=ctx.root_dir,
        step_label=f"拉取 {group} 机器人模型资产并运行预处理",
    )


def _check_generated_mjcf(ctx: EnvContext) -> EnvCheckOutcome:
    missing = [rel for rel in GENERATED_REQUIRED_FILES if not (ctx.root_dir / rel).is_file()]
    present_n = len(GENERATED_REQUIRED_FILES) - len(missing)
    if not missing:
        return EnvCheckOutcome(
            status="ok",
            installed_version=f"{present_n}/{len(GENERATED_REQUIRED_FILES)}",
            detail="XHand1 Pro-U 洁净碰撞体 MJCF、STAR1 与 XBot-L 预处理模型全部就绪",
        )
    return EnvCheckOutcome(
        status="missing",
        installed_version=f"{present_n}/{len(GENERATED_REQUIRED_FILES)}",
        detail=f"缺少 {len(missing)} 个预处理模型文件（{', '.join(Path(p).name for p in missing)}）",
        hint="离线 2 秒内可通过 scripts/prepare_models.py 重新生成",
        actions=["repair"],
        meta={"missing": missing},
    )


def _deploy_generated_mjcf(ctx: EnvContext, dctx: DeployContext) -> None:
    prep_script = ctx.root_dir / "scripts" / "prepare_models.py"
    dctx.run_cmd(
        [str(ctx.active_python), str(prep_script)],
        cwd=ctx.root_dir,
        step_label="生成洁净 MJCF / URDF 预处理资产",
    )


def _check_mediapipe_weights(_ctx: EnvContext) -> EnvCheckOutcome:
    try:
        import mediapipe as mp

        mp_root = Path(mp.__file__).resolve().parent
        pose_heavy = mp_root / "modules" / "pose_landmark" / "pose_landmark_heavy.tflite"
        hand_model = mp_root / "modules" / "hand_landmark" / "hand_landmark_full.tflite"
        found = []
        if pose_heavy.is_file():
            found.append("Pose-Heavy")
        if hand_model.is_file():
            found.append("Hand-Full")
        if pose_heavy.is_file() and hand_model.is_file():
            size_mb = round((pose_heavy.stat().st_size + hand_model.stat().st_size) / (1024 * 1024), 1)
            return EnvCheckOutcome(
                status="ok",
                installed_version=f"{size_mb} MB",
                detail=f"已缓存 MediaPipe 权重：{', '.join(found)}（离线可用）",
            )
        return EnvCheckOutcome(
            status="missing",
            installed_version=", ".join(found) or "未缓存",
            detail="MediaPipe Heavy 全身姿态权重尚未缓存（首次视频提取时将自动下载）",
            hint="提前下载后可在离线环境下执行视频动作迁移",
            actions=["download"],
        )
    except Exception as exc:
        return EnvCheckOutcome(
            status="missing",
            detail=f"未安装可选 [vision] 扩展 mediapipe==0.10.21（核心 MuJoCo 仿真可正常运行；{exc}）",
            hint='如需离线视频动作迁移，请先安装可选 [vision] 扩展：pip install -e ".[vision]"',
            actions=[],
            meta={"optional_extra": "vision"},
        )


def _deploy_mediapipe_weights(ctx: EnvContext, dctx: DeployContext) -> None:
    code = (
        "import mediapipe as mp; "
        "p = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2); p.close(); "
        "h = mp.solutions.hands.Hands(static_image_mode=True, model_complexity=1); h.close(); "
        "print('MediaPipe Pose Heavy & Hand Full weights verified.')"
    )
    dctx.run_cmd(
        [str(ctx.active_python), "-c", code],
        cwd=ctx.root_dir,
        step_label="预下载并校验 MediaPipe Heavy / Hand 权重文件",
    )


def _check_rl_policies(ctx: EnvContext) -> EnvCheckOutcome:
    if not ctx.policies_dir.is_dir():
        return EnvCheckOutcome(
            status="missing",
            installed_version="0 个",
            detail="未找到 policies/ 策略目录（可在 RL 训练台训练或导入 ONNX 策略）",
            hint="训练完成或安装 ONNX 策略包后即可在仿真台 Sim2Sim 回放",
        )
    onnx_files = sorted(ctx.policies_dir.glob("*/*.onnx"))
    if onnx_files:
        names = [p.parent.name for p in onnx_files]
        return EnvCheckOutcome(
            status="ok",
            installed_version=f"{len(onnx_files)} 个策略",
            detail=f"已就绪 ONNX 策略：{', '.join(names[:5])}" + ("…" if len(names) > 5 else ""),
            meta={"policies": names},
        )
    return EnvCheckOutcome(
        status="warning",
        installed_version="0 个",
        detail="policies/ 目录暂无 .onnx 策略权重（可在「RL 训练台」训练并安装）",
    )


def _check_tool_git(_ctx: EnvContext) -> EnvCheckOutcome:
    git_bin = shutil.which("git")
    if not git_bin:
        return EnvCheckOutcome(
            status="missing",
            detail="未检测到 git，无法自动从 GitHub 拉取机器人模型仓库",
            hint="macOS 请在终端运行 xcode-select --install 或 brew install git",
        )
    ver = ""
    try:
        out = subprocess.run([git_bin, "--version"], capture_output=True, text=True, timeout=3, check=False)
        ver = (out.stdout or "").strip().replace("git version ", "")
    except Exception:
        ver = "installed"
    return EnvCheckOutcome(
        status="ok",
        installed_version=ver,
        detail=f"Git 可用（{git_bin}）",
    )


def _check_tool_rclone(_ctx: EnvContext) -> EnvCheckOutcome:
    exe = find_rclone()
    if not exe:
        can_brew = platform.system() == "Darwin" and _find_brew() is not None
        return EnvCheckOutcome(
            status="missing",
            detail="未安装 rclone（可选：用于 4K Blender 云渲染场景包与 Google Drive 同步）",
            hint="macOS 可点击通过 Homebrew 安装，或手动执行 brew install rclone",
            actions=["install"] if can_brew else [],
        )
    remote_name = get_cloud_config().get("remote_name") or "gdrive-main"
    ok, remotes, reason = list_rclone_remotes(exe, timeout_s=3.0)
    if ok and f"{remote_name}:" in remotes:
        return EnvCheckOutcome(
            status="ok",
            installed_version="已配置",
            detail=f"rclone 已就绪且已绑定云盘远程 {remote_name}:",
            meta={"path": exe, "remotes": remotes, "remote_name": remote_name},
        )
    return EnvCheckOutcome(
        status="warning",
        installed_version="未绑云盘",
        detail=reason or f"rclone 已安装（{exe}），尚未配置 {remote_name}:（仅云渲染同步需要，可通过 MUJOLAB_RCLONE_REMOTE 自定义）",
        hint=f"如需云同步，运行 rclone config 添加 {remote_name} 或设置环境变量 MUJOLAB_RCLONE_REMOTE",
        meta={"path": exe, "remotes": remotes, "remote_name": remote_name},
    )


def _deploy_tool_rclone(ctx: EnvContext, dctx: DeployContext) -> None:
    brew = _find_brew()
    if not brew:
        raise RuntimeError("未检测到 Homebrew，请先安装 Homebrew 或前往 https://rclone.org/install/ 手动安装 rclone。")
    dctx.run_cmd(
        [brew, "install", "rclone"],
        cwd=ctx.root_dir,
        step_label="通过 Homebrew 安装 rclone",
    )


def _check_tool_colab_cli(_ctx: EnvContext) -> EnvCheckOutcome:
    exe = _find_colab_cli()
    if exe:
        return EnvCheckOutcome(
            status="ok",
            installed_version="已安装",
            detail=f"Colab GPU CLI 可用（{exe}），支持在 RL 训练台调度云端 GPU",
            meta={"path": exe},
        )
    return EnvCheckOutcome(
        status="missing",
        detail="未检测到 colab CLI（可选：用于 RL 训练台连接 Google Colab GPU 算力）",
        hint="若需云端 T4/L4/A100 加速训练，请安装 colab CLI 并登录账号",
    )


def _check_macos_camera(_ctx: EnvContext) -> EnvCheckOutcome:
    if platform.system() != "Darwin":
        return EnvCheckOutcome(
            status="ok",
            installed_version="N/A",
            detail="非 macOS 平台无需 TCC 摄像头授权检查",
        )
    try:
        from studio.teleop.hand_tracker import get_camera_auth_status

        raw = get_camera_auth_status()
    except Exception as exc:
        return EnvCheckOutcome(
            status="warning",
            installed_version="未知",
            detail=f"无法查询 macOS 摄像头权限状态：{exc}",
        )
    if isinstance(raw, dict):
        auth_name = str(raw.get("name") or "unknown")
        label_zh = str(raw.get("label_zh") or auth_name)
        authorized = bool(raw.get("authorized"))
        meta = dict(raw)
    else:
        auth_name = str(raw)
        label_zh = auth_name
        authorized = auth_name == "authorized"
        meta = {"name": auth_name}

    if authorized or auth_name == "authorized":
        return EnvCheckOutcome(
            status="ok",
            installed_version="已授权",
            detail="已获得 macOS 摄像头授权，可实时运行摄像头灵巧手遥操作",
            meta=meta,
        )
    if auth_name in ("denied", "restricted"):
        return EnvCheckOutcome(
            status="warning",
            installed_version=label_zh,
            detail="macOS 摄像头权限被拒绝，手部遥操作将回退至模拟手势模式",
            hint="点击打开系统设置 -> 隐私与安全性 -> 摄像头，勾选允许当前应用",
            actions=["open_settings"],
            meta=meta,
        )
    return EnvCheckOutcome(
        status="warning",
        installed_version=label_zh,
        detail="尚未请求摄像头权限（首次开启手部追踪时系统将弹出授权提示）",
        hint="也可直接点击打开系统隐私设置提前授权",
        actions=["open_settings"],
        meta=meta,
    )


def _deploy_macos_camera(ctx: EnvContext, dctx: DeployContext) -> None:
    if platform.system() != "Darwin":
        dctx.log("当前系统非 macOS，跳过打开系统设置。")
        return
    dctx.run_cmd(
        ["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"],
        cwd=ctx.root_dir,
        step_label="打开 macOS 隐私与安全性 -> 摄像头设置",
    )


# ---------------------------------------------------------------------------
# EnvManager: Extensible Registry + Inspection + Async Deployment Runner
# ---------------------------------------------------------------------------

class EnvManager:
    """Extensible local environment inspector and async one-click deployer."""

    def __init__(
        self,
        *,
        root_dir: Path | None = None,
        venv_dir: Path | None = None,
        policies_dir: Path | None = None,
        register_defaults: bool = True,
    ) -> None:
        self.root_dir = (
            (root_dir.resolve() if isinstance(root_dir, Path) else Path(root_dir).resolve())
            if root_dir is not None
            else ROOT_DIR
        )
        if venv_dir is not None:
            self.venv_dir = venv_dir.resolve() if isinstance(venv_dir, Path) else Path(venv_dir).resolve()
            bin_sub = "Scripts" if os.name == "nt" else "bin"
            py_name = "python.exe" if os.name == "nt" else "python"
            mj_name = "mjpython.exe" if os.name == "nt" else "mjpython"
            self.venv_python = self.venv_dir / bin_sub / py_name
            self.venv_mjpython = self.venv_dir / bin_sub / mj_name
        elif root_dir is not None:
            self.venv_dir = self.root_dir / ".venv"
            self.venv_python = venv_python_path(self.root_dir)
            self.venv_mjpython = venv_mjpython_path(self.root_dir)
        else:
            self.venv_dir = VENV_DIR
            self.venv_python = VENV_PYTHON
            self.venv_mjpython = VENV_MJPYTHON
        self.policies_dir = (
            (policies_dir.resolve() if isinstance(policies_dir, Path) else Path(policies_dir).resolve())
            if policies_dir is not None
            else (self.root_dir / "policies" if root_dir is not None else POLICIES_DIR)
        )

        self._lock = threading.RLock()
        self._components: dict[str, EnvComponentSpec] = {}
        self._mirrors: dict[str, dict[str, str]] = {k: dict(v) for k, v in DEFAULT_MIRRORS.items()}
        self._active_mirror_key: str = "tsinghua"
        self._custom_mirror_url: str = ""
        self._jobs: dict[str, DeployJob] = {}
        self._active_job_id: str | None = None
        self._inspect_cache: dict[str, Any] | None = None
        self._inspect_cache_at: float = 0.0
        self._inspect_cache_ttl_s: float = 30.0
        self._quick_summary_cache: dict[str, Any] | None = None
        self._quick_summary_at: float = 0.0

        if register_defaults:
            self._register_builtin_components()

    def invalidate_cache(self) -> None:
        """Invalidate cached full environment inspection and health summary snapshots."""
        with self._lock:
            self._inspect_cache = None
            self._inspect_cache_at = 0.0
            self._quick_summary_cache = None
            self._quick_summary_at = 0.0

    def _make_context(self) -> EnvContext:
        return EnvContext(
            root_dir=self.root_dir,
            venv_dir=self.venv_dir,
            venv_python=self.venv_python,
            venv_mjpython=self.venv_mjpython,
            policies_dir=self.policies_dir,
        )

    # --- Public Extension Interface ---

    def register(self, spec: EnvComponentSpec, *, replace: bool = False) -> None:
        """Register a local environment component (plugin extension point)."""
        if not _SAFE_COMPONENT_ID_RE.match(spec.id):
            raise ValueError(f"非法组件 ID '{spec.id}'（需为 2-64 位小写字母/数字/下划线/短横线）")
        with self._lock:
            if spec.id in self._components and not replace:
                raise ValueError(f"组件 '{spec.id}' 已注册（如需覆盖请传 replace=True）")
            self._components[spec.id] = spec
            self.invalidate_cache()

    def unregister(self, component_id: str) -> bool:
        with self._lock:
            removed = self._components.pop(component_id, None) is not None
            if removed:
                self.invalidate_cache()
            return removed

    def register_mirror(self, key: str, label: str, index_url: str) -> dict[str, str]:
        cleaned_key = str(key or "").strip().lower()
        if not _SAFE_COMPONENT_ID_RE.match(cleaned_key):
            raise ValueError(f"非法镜像 key: {key}")
        valid_url = validate_mirror_url(index_url)
        entry = {"key": cleaned_key, "label": str(label or cleaned_key), "index_url": valid_url}
        with self._lock:
            self._mirrors[cleaned_key] = entry
            self.invalidate_cache()
        return dict(entry)

    def set_mirror(self, mirror: str, custom_url: str | None = None) -> dict[str, str]:
        key = str(mirror or "").strip().lower()
        with self._lock:
            if key == "custom":
                valid = validate_mirror_url(custom_url or "")
                self._active_mirror_key = "custom"
                self._custom_mirror_url = valid
                self.invalidate_cache()
                return {"key": "custom", "label": "自定义镜像源", "index_url": valid}
            if key not in self._mirrors:
                raise ValueError(f"未知镜像源 '{mirror}'（可选：{', '.join(self._mirrors)} 或 custom）")
            self._active_mirror_key = key
            self.invalidate_cache()
            return dict(self._mirrors[key])

    def current_mirror(self) -> dict[str, str]:
        with self._lock:
            if self._active_mirror_key == "custom" and self._custom_mirror_url:
                return {"key": "custom", "label": "自定义镜像源", "index_url": self._custom_mirror_url}
            return dict(self._mirrors[self._active_mirror_key])

    def _resolve_mirror(self, mirror: str | None, custom_url: str | None) -> tuple[str, str]:
        if mirror is None and not custom_url:
            cur = self.current_mirror()
            return cur["key"], cur["index_url"]
        key = str(mirror or "custom").strip().lower()
        if key == "custom" or (mirror is None and custom_url):
            return "custom", validate_mirror_url(custom_url or "")
        with self._lock:
            if key not in self._mirrors:
                raise ValueError(f"未知镜像源 '{mirror}'")
            return key, self._mirrors[key]["index_url"]

    def list_specs(self) -> list[dict[str, Any]]:
        with self._lock:
            specs = list(self._components.values())
            mirrors = list(self._mirrors.values())
        return [s.catalog_dict() for s in specs]

    def catalog(self) -> dict[str, Any]:
        with self._lock:
            specs = [s.catalog_dict() for s in self._components.values()]
            mirrors = [dict(v) for v in self._mirrors.values()]
        return {
            "ok": True,
            "count": len(specs),
            "mirror": self.current_mirror(),
            "mirrors": mirrors,
            "categories": [
                {"key": k, **v}
                for k, v in sorted(CATEGORY_META.items(), key=lambda kv: kv[1]["order"])
            ],
            "components": specs,
        }

    # --- Built-in Component Registration ---

    def _register_builtin_components(self) -> None:
        py_cmd = r".\.venv\Scripts\python.exe" if os.name == "nt" else "./.venv/bin/python"
        builtins: tuple[EnvComponentSpec, ...] = (
            EnvComponentSpec(
                id="python_venv",
                name="Python 3.12 与隔离虚拟环境 (.venv)",
                category="runtime",
                required=True,
                description="所有仿真物理与 AI 推理都在项目 .venv 内运行，不污染系统 Python。",
                expected_version="Python >= 3.12 (.venv)",
                estimated_size_mb=45,
                can_auto_deploy=True,
                deploy_action_label="创建 .venv",
                manual_command="python3.12 -m venv .venv",
                check_fn=_check_python_venv,
                deploy_fn=_deploy_python_venv,
                tags=("core", "bootstrap"),
            ),
            EnvComponentSpec(
                id="opengl_mujoco",
                name="MuJoCo 4.0 物理引擎核心",
                category="runtime",
                required=True,
                description="负责机器人刚体动力学、接触力学与离线/实时仿真步进。",
                expected_version="mujoco>=4.0.1",
                estimated_size_mb=120,
                can_auto_deploy=True,
                deploy_action_label="安装",
                manual_command=f"{py_cmd} -m pip install mujoco>=4.0.1",
                check_fn=_check_opengl_mujoco,
                deploy_fn=_deploy_core_python_deps,
                tags=("core", "physics"),
            ),
            EnvComponentSpec(
                id="core_python_deps",
                name="核心仿真依赖包 (pyproject.toml core)",
                category="packages",
                required=True,
                description="跨平台轻量核心依赖：mujoco / numpy / scipy / mink / onnxruntime / FastAPI（不含可选 MediaPipe/OpenCV 锁定）。",
                expected_version="11 core packages",
                estimated_size_mb=60,
                can_auto_deploy=True,
                deploy_action_label="安装/修复",
                manual_command=f"{py_cmd} -m pip install -e .",
                check_fn=_check_core_python_deps,
                deploy_fn=_deploy_core_python_deps,
                tags=("core", "pip"),
            ),
            EnvComponentSpec(
                id="vision_extras",
                name="视觉动作捕捉扩展 [vision] (MediaPipe / OpenCV)",
                category="packages",
                required=False,
                description="可选 [vision] 扩展：仅用于视频人体动作迁移与摄像头手部追踪；核心 MuJoCo 仿真可无此依赖独立运行。",
                expected_version="mediapipe==0.10.21 + opencv-python>=4.10",
                estimated_size_mb=220,
                can_auto_deploy=True,
                deploy_action_label="安装 [vision]",
                manual_command=f'{py_cmd} -m pip install -e ".[vision]"',
                check_fn=_check_vision_extras,
                deploy_fn=_deploy_vision_extras,
                tags=("optional", "vision", "retarget"),
            ),
            EnvComponentSpec(
                id="pip_integrity",
                name="依赖一致性与 Apple Silicon Wheel 校验",
                category="packages",
                required=True,
                description="检查 dex-retargeting 冲突与 macOS arm64 mediapipe WHEEL 标签异常。",
                expected_version="pip check = 0",
                estimated_size_mb=1,
                can_auto_deploy=True,
                deploy_action_label="修复",
                manual_command=f"{py_cmd} scripts/fix_wheel_tags.py && {py_cmd} -m pip check",
                check_fn=_check_pip_integrity,
                deploy_fn=_deploy_pip_integrity,
                tags=("core", "macos"),
            ),
            EnvComponentSpec(
                id="pose_rtmw3d",
                name="RTMW3D 133点 3D 姿态后端 [vision/pose] (rtmlib)",
                category="packages",
                required=False,
                description="可选 [vision]/[pose] 扩展：用于「视频动作迁移」提取全身+手部 133 关键点 3D 骨架；核心 MuJoCo 仿真无需此包。",
                expected_version="rtmlib>=0.0.16",
                estimated_size_mb=35,
                can_auto_deploy=True,
                deploy_action_label="安装",
                manual_command=f'{py_cmd} -m pip install -e ".[pose]" numpy==1.26.4',
                check_fn=_check_rtmw3d,
                deploy_fn=_deploy_rtmw3d,
                tags=("optional", "vision", "retarget"),
            ),
            EnvComponentSpec(
                id="rl_torch",
                name="本地 PyTorch (RL 训练台本地加速)",
                category="packages",
                required=False,
                description="用于本地 CPU / Apple MPS 强化学习 PPO 训练；不安装仍可使用云端 Colab GPU。",
                expected_version="torch (compatible w/ numpy 1.26.4)",
                estimated_size_mb=650,
                can_auto_deploy=True,
                deploy_action_label="安装",
                manual_command=f"{py_cmd} -m pip install torch numpy==1.26.4",
                check_fn=_check_rl_torch,
                deploy_fn=_deploy_rl_torch,
                tags=("optional", "rl"),
            ),
            EnvComponentSpec(
                id="dataset_pyarrow",
                name="PyArrow (LeRobot Parquet 数据导出)",
                category="packages",
                required=False,
                description="用于直接导出标准 Apache Parquet 格式的 LeRobot v2.1 / v3.0 数据集；未安装时自动回退为 JSONL + NPZ 格式。",
                expected_version="pyarrow (compatible w/ numpy 1.26.4)",
                estimated_size_mb=95,
                can_auto_deploy=True,
                deploy_action_label="安装",
                manual_command=f"{py_cmd} -m pip install pyarrow numpy==1.26.4",
                check_fn=_check_dataset_pyarrow,
                deploy_fn=_deploy_dataset_pyarrow,
                tags=("optional", "dataset", "lerobot"),
            ),
            EnvComponentSpec(
                id="models_robotera",
                name="星动纪元 Robotera 官方模型包 (5 款)",
                category="models",
                required=True,
                description="包含 L7 (29-DoF)、STAR1 (55-DoF)、XBot-L 与 XHAND1 Pro-U 左右灵巧手。",
                expected_version="5 models",
                estimated_size_mb=240,
                can_auto_deploy=True,
                deploy_action_label="下载",
                manual_command=f"{py_cmd} scripts/fetch_assets.py --download --group robotera --prepare",
                check_fn=lambda ctx: _check_model_group(ctx, "robotera", "星动纪元官方模型"),
                deploy_fn=lambda ctx, dctx: _deploy_model_group(ctx, dctx, "robotera"),
                tags=("core", "assets"),
            ),
            EnvComponentSpec(
                id="generated_mjcf",
                name="预处理洁净 MJCF / URDF 资产",
                category="models",
                required=True,
                description="生成零自碰胶囊碰撞体 XHand1 Pro-U MJCF、STAR1 URDF 与 MuJoCo 4 兼容 XBot-L。",
                expected_version="4 clean XML/URDF",
                estimated_size_mb=2,
                can_auto_deploy=True,
                deploy_action_label="生成",
                manual_command=f"{py_cmd} scripts/prepare_models.py",
                check_fn=_check_generated_mjcf,
                deploy_fn=_deploy_generated_mjcf,
                tags=("core", "assets", "offline"),
            ),
            EnvComponentSpec(
                id="models_menagerie",
                name="MuJoCo Menagerie 扩展模型库 (14 款)",
                category="models",
                required=False,
                description="包含 Unitree G1/H1/Go2、Booster T1、Shadow Hand、Franka Panda、ALOHA 等主流机器人。",
                expected_version="14 models",
                estimated_size_mb=420,
                can_auto_deploy=True,
                deploy_action_label="下载",
                manual_command=f"{py_cmd} scripts/fetch_assets.py --download --group menagerie --prepare",
                check_fn=lambda ctx: _check_model_group(ctx, "menagerie", "MuJoCo Menagerie 扩展库"),
                deploy_fn=lambda ctx, dctx: _deploy_model_group(ctx, dctx, "menagerie"),
                tags=("optional", "assets"),
            ),
            EnvComponentSpec(
                id="models_community",
                name="社区厂商人形模型 (傅利叶 GR2 / 智元 X2)",
                category="models",
                required=False,
                description="扩展国产主流人形对比模型，支持物理游乐场同台对比与关节调试。",
                expected_version="2 models",
                estimated_size_mb=180,
                can_auto_deploy=True,
                deploy_action_label="下载",
                manual_command=f"{py_cmd} scripts/fetch_assets.py --download --group community --prepare",
                check_fn=lambda ctx: _check_model_group(ctx, "community", "社区厂商人形模型"),
                deploy_fn=lambda ctx, dctx: _deploy_model_group(ctx, dctx, "community"),
                tags=("optional", "assets"),
            ),
            EnvComponentSpec(
                id="pose_weights_mediapipe",
                name="MediaPipe Heavy / Hand 离线权重 [vision]",
                category="weights",
                required=False,
                description="可选 [vision] 扩展：视频人体姿态识别与摄像头灵巧手追踪的本地 TFLite 模型权重。",
                expected_version="Pose Heavy + Hand Full",
                estimated_size_mb=32,
                can_auto_deploy=True,
                deploy_action_label="预下载",
                manual_command=f'{py_cmd} -c "import mediapipe as mp; mp.solutions.pose.Pose(model_complexity=2).close()"',
                check_fn=_check_mediapipe_weights,
                deploy_fn=_deploy_mediapipe_weights,
                tags=("optional", "vision", "weights"),
            ),
            EnvComponentSpec(
                id="rl_policies",
                name="ONNX Sim2Sim 策略权重包",
                category="weights",
                required=False,
                description="位于 policies/ 下的强化学习策略权重，支持仿真台实时 50Hz 策略回放。",
                expected_version=">= 1 .onnx policy",
                estimated_size_mb=5,
                can_auto_deploy=False,
                deploy_action_label="前往 RL 训练台",
                check_fn=_check_rl_policies,
                tags=("optional", "rl"),
            ),
            EnvComponentSpec(
                id="tool_git",
                name="Git 命令行工具",
                category="tools",
                required=True,
                description="用于从 GitHub 拉取官方机器人模型仓库与更新资产。",
                expected_version="git >= 2.20",
                estimated_size_mb=0,
                can_auto_deploy=False,
                deploy_action_label="手动安装",
                manual_command="xcode-select --install",
                check_fn=_check_tool_git,
                tags=("core", "cli"),
            ),
            EnvComponentSpec(
                id="tool_rclone",
                name="rclone 云盘同步工具",
                category="tools",
                required=False,
                description="将 6-DoF Blender 渲染场景包与录制视频同步至 Google Drive / Colab。",
                expected_version="rclone + gdrive-main:",
                estimated_size_mb=25,
                can_auto_deploy=platform.system() == "Darwin" and _find_brew() is not None,
                deploy_action_label="安装",
                manual_command="brew install rclone && rclone config",
                docs_url="https://rclone.org/install/",
                check_fn=_check_tool_rclone,
                deploy_fn=_deploy_tool_rclone,
                tags=("optional", "cloud"),
            ),
            EnvComponentSpec(
                id="tool_colab_cli",
                name="Colab GPU 调度 CLI",
                category="tools",
                required=False,
                description="用于在「RL 训练台」连接 Google Colab T4/L4/A100 云端 GPU 加速训练。",
                expected_version="colab CLI",
                estimated_size_mb=15,
                can_auto_deploy=False,
                deploy_action_label="手动安装",
                manual_command="pipx install colab-cli",
                check_fn=_check_tool_colab_cli,
                tags=("optional", "cloud", "rl"),
            ),
            EnvComponentSpec(
                id="macos_camera_tcc",
                name="macOS 摄像头访问权限 (TCC)",
                category="permissions",
                required=False,
                description="启用实时摄像头灵巧手遥操作所需；未授权时自动降级为模拟手势模式。",
                expected_version="authorized",
                estimated_size_mb=0,
                can_auto_deploy=platform.system() == "Darwin",
                deploy_action_label="打开系统设置",
                check_fn=_check_macos_camera,
                deploy_fn=_deploy_macos_camera,
                tags=("optional", "macos", "camera"),
            ),
        )
        for spec in builtins:
            self.register(spec, replace=True)

    # --- Inspection ---

    def _system_info(self, ctx: EnvContext) -> dict[str, Any]:
        disk_free_gb: float | None = None
        try:
            usage = shutil.disk_usage(ctx.root_dir)
            disk_free_gb = round(usage.free / (1024**3), 1)
        except OSError:  # pragma: no cover
            pass
        return {
            "os": platform.system(),
            "os_release": platform.release(),
            "arch": platform.machine(),
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "python_executable": sys.executable,
            "in_venv": Path(sys.prefix).resolve() == ctx.venv_dir.resolve(),
            "venv_exists": ctx.venv_python.is_file(),
            "mjpython_exists": ctx.venv_mjpython.is_file(),
            "cpu_count": os.cpu_count() or 1,
            "ram_gb": _detect_ram_gb(),
            "disk_free_gb": disk_free_gb,
            "root_dir": str(ctx.root_dir),
        }

    def inspect(
        self,
        categories: list[str] | None = None,
        component_ids: list[str] | None = None,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        is_full_unfiltered = categories is None and component_ids is None
        with self._lock:
            specs = list(self._components.values())
            mirrors = [dict(v) for v in self._mirrors.values()]
            active_job_id = self._active_job_id
            if (
                is_full_unfiltered
                and not force
                and self._inspect_cache is not None
                and (time.monotonic() - self._inspect_cache_at) < self._inspect_cache_ttl_s
                and self._inspect_cache.get("active_job_id") == active_job_id
            ):
                return copy.deepcopy(self._inspect_cache)
        ctx = self._make_context()

        cat_filter = {c.strip() for c in categories if c.strip()} if categories else None
        id_filter = {i.strip() for i in component_ids if i.strip()} if component_ids else None

        results: list[dict[str, Any]] = []
        for spec in specs:
            if cat_filter and spec.category not in cat_filter:
                continue
            if id_filter and spec.id not in id_filter:
                continue
            try:
                outcome = spec.check_fn(ctx)
            except Exception as exc:  # pragma: no cover - isolate failing plugin check
                LOG.warning("环境检测组件 %s 异常: %s", spec.id, exc)
                outcome = EnvCheckOutcome(
                    status="error",
                    detail=f"检测异常: {type(exc).__name__}: {exc}",
                )
            auto_deploy = bool(spec.can_auto_deploy and spec.deploy_fn is not None)
            actions = list(outcome.actions)
            if not actions and outcome.status in ("missing", "outdated", "error") and auto_deploy:
                actions = ["install" if outcome.status == "missing" else "repair"]
            results.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "category": spec.category,
                    "category_title": CATEGORY_META.get(spec.category, {}).get("title", spec.category),
                    "required": spec.required,
                    "description": spec.description,
                    "status": str(outcome.status),
                    "installed_version": str(outcome.installed_version or ""),
                    "expected_version": str(spec.expected_version or ""),
                    "detail": str(outcome.detail or ""),
                    "hint": str(outcome.hint or ""),
                    "can_auto_deploy": auto_deploy,
                    "deploy_action_label": spec.deploy_action_label,
                    "estimated_size_mb": spec.estimated_size_mb,
                    "docs_url": spec.docs_url,
                    "manual_command": spec.manual_command,
                    "actions": actions,
                    "tags": list(spec.tags),
                    "meta": outcome.meta,
                }
            )

        ok_count = sum(1 for r in results if r["status"] == "ok")
        missing_required = sum(1 for r in results if r["required"] and r["status"] in ("missing", "outdated", "error"))
        missing_optional = sum(1 for r in results if (not r["required"]) and r["status"] in ("missing", "outdated", "error"))
        warnings = sum(1 for r in results if r["status"] == "warning")
        auto_deployable_missing = [
            r["id"]
            for r in results
            if r["status"] in ("missing", "outdated", "error") and r["can_auto_deploy"]
        ]
        estimated_download_mb = sum(
            int(r["estimated_size_mb"])
            for r in results
            if r["status"] in ("missing", "outdated", "error") and r["can_auto_deploy"]
        )

        if missing_required > 0:
            readiness = "missing_required"
        elif missing_optional > 0 or warnings > 0:
            readiness = "degraded"
        else:
            readiness = "ready"

        cat_summary: dict[str, dict[str, Any]] = {}
        for r in results:
            c = r["category"]
            bucket = cat_summary.setdefault(
                c,
                {
                    "key": c,
                    "title": r["category_title"],
                    "order": CATEGORY_META.get(c, {}).get("order", 99),
                    "total": 0,
                    "ok": 0,
                    "missing_required": 0,
                    "missing_optional": 0,
                    "warnings": 0,
                },
            )
            bucket["total"] += 1
            if r["status"] == "ok":
                bucket["ok"] += 1
            elif r["status"] == "warning":
                bucket["warnings"] += 1
            elif r["required"]:
                bucket["missing_required"] += 1
            else:
                bucket["missing_optional"] += 1

        report = {
            "ok": True,
            "readiness": readiness,
            "checked_at": time.time(),
            "active_job_id": active_job_id,
            "summary": {
                "total": len(results),
                "ok": ok_count,
                "missing_required": missing_required,
                "missing_optional": missing_optional,
                "warnings": warnings,
                "auto_deployable_missing": len(auto_deployable_missing),
                "auto_deployable_ids": auto_deployable_missing,
                "estimated_download_mb": estimated_download_mb,
            },
            "system": self._system_info(ctx),
            "mirror": self.current_mirror(),
            "mirrors": mirrors,
            "categories": sorted(cat_summary.values(), key=lambda x: (x["order"], x["key"])),
            "components": results,
        }
        if is_full_unfiltered:
            with self._lock:
                self._inspect_cache = copy.deepcopy(report)
                self._inspect_cache_at = time.monotonic()
        return report

    def quick_summary(self, *, ttl_s: float = 10.0) -> dict[str, Any]:
        """Lightweight cached readiness summary suitable for ``GET /api/health``."""
        now = time.monotonic()
        cached_at = float(getattr(self, "_quick_summary_at", 0.0) or 0.0)
        cached_val = getattr(self, "_quick_summary_cache", None)
        active_id = getattr(self, "_active_job_id", None)
        if (
            isinstance(cached_val, dict)
            and (now - cached_at) < max(0.0, float(ttl_s))
            and cached_val.get("active_job_id") == active_id
        ):
            return dict(cached_val)
        report = self.inspect()
        summary = {
            "readiness": report["readiness"],
            "missing_required": report["summary"]["missing_required"],
            "missing_optional": report["summary"]["missing_optional"],
            "warnings": report["summary"]["warnings"],
            "total": report["summary"]["total"],
            "active_job_id": report["active_job_id"],
        }
        self._quick_summary_cache = dict(summary)
        self._quick_summary_at = now
        return summary

    # --- Asynchronous Deployment ---

    def start_deploy(
        self,
        component_ids: list[str],
        *,
        mirror: str | None = None,
        custom_mirror_url: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if not component_ids:
            raise ValueError("请至少指定一个待部署的组件 ID")
        deduped = list(dict.fromkeys(str(cid).strip() for cid in component_ids if str(cid).strip()))
        if not deduped:
            raise ValueError("请至少指定一个有效的组件 ID")

        mirror_key, mirror_url = self._resolve_mirror(mirror, custom_mirror_url)

        with self._lock:
            specs: list[EnvComponentSpec] = []
            for cid in deduped:
                if cid not in self._components:
                    raise KeyError(f"未注册的环境组件: {cid}")
                spec = self._components[cid]
                if not spec.can_auto_deploy or spec.deploy_fn is None:
                    raise ValueError(f"组件 '{spec.name}' ({cid}) 不支持自动部署，请按指引手动配置。")
                specs.append(spec)

            if not dry_run and self._active_job_id is not None:
                existing = self._jobs.get(self._active_job_id)
                if existing is not None and existing.status in ("queued", "running"):
                    raise DeployConflictError(f"已有部署任务正在运行中（{existing.job_id}），请等待完成或先取消。")

            job_id = f"env-{uuid.uuid4().hex[:10]}"
            job = DeployJob(
                job_id=job_id,
                component_ids=deduped,
                mirror_key=mirror_key,
                mirror_url=mirror_url,
                dry_run=bool(dry_run),
            )
            self._jobs[job_id] = job
            if not dry_run:
                self._active_job_id = job_id
                self.invalidate_cache()

        worker = threading.Thread(
            target=self._run_deploy_job,
            args=(job, specs),
            name=f"env-deploy-{job_id}",
            daemon=True,
        )
        worker.start()
        return {"ok": True, "job": job.as_dict(include_post_status=False)}

    def start_deploy_missing(
        self,
        *,
        include_optional: bool = False,
        mirror: str | None = None,
        custom_mirror_url: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        report = self.inspect(force=True)
        targets: list[str] = []
        for comp in report["components"]:
            if comp["status"] not in ("missing", "outdated", "error"):
                continue
            if not comp["can_auto_deploy"]:
                continue
            if not include_optional and not comp["required"]:
                continue
            targets.append(comp["id"])
        if not targets:
            return {
                "ok": True,
                "noop": True,
                "message": "当前范围内所有支持自动部署的环境组件均已就绪，无需重复部署。",
                "job": None,
                "status": report,
            }
        return self.start_deploy(
            targets,
            mirror=mirror,
            custom_mirror_url=custom_mirror_url,
            dry_run=dry_run,
        )

    def _run_deploy_job(self, job: DeployJob, specs: list[EnvComponentSpec]) -> None:
        ctx = self._make_context()
        job.status = "running"
        job.started_at = time.time()
        mode_tag = "预演模式 (Dry-Run)" if job.dry_run else "实时部署"
        job.append_log(f"开始执行环境部署 [{mode_tag}] · 共 {len(specs)} 项 · 镜像源: {job.mirror_key} ({job.mirror_url})")

        total = max(len(specs), 1)
        try:
            for idx, spec in enumerate(specs):
                if job.cancelled:
                    raise DeployCancelledError("部署任务已被用户取消")
                base = idx / total
                span = 1.0 / total
                job.current_component = spec.id
                job.current_step = f"[{idx + 1}/{total}] 正在部署 {spec.name}"
                job.progress = round(base, 4)
                job.append_log(f"--- [{idx + 1}/{total}] {spec.name} ({spec.id}) ---")

                dctx = DeployContext(
                    job=job,
                    mirror_key=job.mirror_key,
                    mirror_url=job.mirror_url,
                    dry_run=job.dry_run,
                    step_base=base,
                    step_span=span,
                )
                assert spec.deploy_fn is not None
                t0 = time.monotonic()
                spec.deploy_fn(ctx, dctx)
                elapsed = round(time.monotonic() - t0, 2)
                with job._lock:
                    job.component_results[spec.id] = {"status": "done", "elapsed_s": elapsed}
                job.append_log(f"完成 {spec.name}（耗时 {elapsed}s）")
                job.progress = round((idx + 1) / total, 4)

            job.current_step = "部署完成，正在重新检测本地环境…"
            self.invalidate_cache()
            job.post_status = self.inspect(force=True)
            job.status = "done"
            job.progress = 1.0
            job.current_step = "全部部署完成"
            job.append_log("所有部署步骤已完成并刷新环境状态。")
        except DeployCancelledError as exc:
            job.status = "cancelled"
            job.error = str(exc)
            job.current_step = "已取消"
            job.append_log(f"[cancelled] {exc}")
        except Exception as exc:
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            job.current_step = f"部署失败：{spec.name if 'spec' in locals() else ''}"
            if job.current_component:
                with job._lock:
                    job.component_results[job.current_component] = {
                        "status": "failed",
                        "error": job.error,
                    }
            job.append_log(f"[error] {job.error}")
            try:
                self.invalidate_cache()
                job.post_status = self.inspect(force=True)
            except Exception:  # pragma: no cover
                pass
        finally:
            job.finished_at = time.time()
            with self._lock:
                if self._active_job_id == job.job_id:
                    self._active_job_id = None
                self.invalidate_cache()

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]
        return [j.as_dict(include_post_status=False) for j in jobs]

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"未找到部署任务: {job_id}")
        return job.as_dict(include_post_status=True)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"未找到部署任务: {job_id}")
        if job.status in ("queued", "running"):
            job.cancel()
        return {"ok": True, "job": job.as_dict(include_post_status=False)}

    def close(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if job.status in ("queued", "running"):
                job.cancel()
