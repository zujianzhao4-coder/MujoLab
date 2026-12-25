#!/usr/bin/env python3
"""Zero-dependency first-run environment detector and interactive bootstrap wizard.

CRITICAL CONSTRAINT: This script MUST only import Python 3 standard-library
modules so it runs on any fresh machine *before* ``.venv`` or third-party
packages (FastAPI, MuJoCo, MediaPipe, etc.) are installed.

Usage:
    python3 scripts/bootstrap.py --check [--json]
    python3 scripts/bootstrap.py --install [--profile core|full] [--mirror tsinghua|aliyun|ustc|pypi] [--fetch-models] [--no-uv] [--dry-run]
    python3 scripts/bootstrap.py --serve-setup [--port 8766] [--open-browser]
"""

from __future__ import annotations

import argparse
import html
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
VENV_DIR = ROOT_DIR / ".venv"


def venv_bin_dir(root_dir: Path | None = None) -> Path:
    if root_dir is None:
        root = ROOT_DIR
    else:
        root = root_dir.resolve() if isinstance(root_dir, Path) else Path(root_dir).resolve()
    return root / ".venv" / ("Scripts" if os.name == "nt" else "bin")


def venv_python_path(root_dir: Path | None = None) -> Path:
    exe = "python.exe" if os.name == "nt" else "python"
    return venv_bin_dir(root_dir) / exe


VENV_PYTHON = venv_python_path(ROOT_DIR)
REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"

PROFILES: dict[str, dict[str, str]] = {
    "core": {
        "key": "core",
        "label": "轻量核心模式 (~60MB, 15s, Win/Mac/Linux 通用)",
        "description": "安装 pyproject.toml 轻量核心依赖（MuJoCo / Mink / FastAPI / ONNX / mujolab CLI），不含 MediaPipe/OpenCV 锁定。",
    },
    "full": {
        "key": "full",
        "label": "完整视觉+桌面模式 (requirements.txt, 含 MediaPipe 视频重定向)",
        "description": "安装完整锁定依赖栈（含 MediaPipe 0.10.21、OpenCV、RTMW3D 与原生桌面窗口）。",
    },
}

MIRRORS: dict[str, dict[str, str]] = {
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

LIGHTWEIGHT_CORE_MODULES = ("mujoco", "numpy", "scipy", "fastapi", "uvicorn", "mink", "onnxruntime")
VISION_EXTRA_MODULES = ("mediapipe", "cv2")
CORE_MODULES = ("mujoco", "numpy", "mediapipe", "fastapi", "uvicorn", "cv2", "mink", "onnxruntime")
MESH_SUFFIXES = frozenset({".stl", ".obj", ".dae", ".msh"})
KEY_MODELS: tuple[tuple[str, str], ...] = (
    ("models/robotera/l7/l7_29dof_neck_fixed.xml", "models/robotera/l7"),
    ("generated/xhand1_pro_u_right_clean.xml", "models/robotera/xhand1_pro_u/xhand_right"),
    ("generated/xhand1_pro_u_left_clean.xml", "models/robotera/xhand1_pro_u/xhand_left"),
    ("models/menagerie/unitree_g1/scene.xml", "models/menagerie/unitree_g1"),
)


def _dir_has_meshes(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in MESH_SUFFIXES:
            return True
    return False


def _python_version_of(exe: str) -> tuple[int, int, int] | None:
    try:
        out = subprocess.run(
            [exe, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode != 0:
            return None
        parts = out.stdout.strip().split(".")
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    except Exception:
        return None


def find_uv() -> str | None:
    """Locate the ``uv`` fast Python package manager if installed."""
    found = shutil.which("uv")
    if found:
        return found
    exe = "uv.exe" if os.name == "nt" else "uv"
    for candidate in (
        Path.home() / ".local" / "bin" / exe,
        Path.home() / ".cargo" / "bin" / exe,
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def find_best_python() -> tuple[str | None, str]:
    """Locate a Python 3.12+ interpreter without hardcoding user-specific paths."""
    raw_candidates = [
        shutil.which("python3.12"),
        "/opt/homebrew/bin/python3.12",
        "/usr/local/bin/python3.12",
        str(Path.home() / "miniforge3" / "bin" / "python"),
        shutil.which("python3"),
        shutil.which("python"),
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
        sys.executable,
    ]
    seen: set[str] = set()
    fallback: tuple[str | None, str] = (None, "")
    for cand in raw_candidates:
        if not cand:
            continue
        p = str(Path(cand))
        if p in seen or not Path(p).is_file():
            continue
        seen.add(p)
        ver = _python_version_of(p)
        if ver is None:
            continue
        ver_str = f"{ver[0]}.{ver[1]}.{ver[2]}"
        if ver >= (3, 12, 0):
            return p, ver_str
        if fallback[0] is None and ver >= (3, 10, 0):
            fallback = (p, ver_str)
    return fallback


def probe_venv_modules(venv_python: Path) -> dict[str, bool]:
    all_mods = list(dict.fromkeys((*CORE_MODULES, *LIGHTWEIGHT_CORE_MODULES)))
    if not venv_python.is_file():
        return {m: False for m in all_mods}
    code = (
        "import importlib.util, json; "
        f"mods = {all_mods!r}; "
        "print(json.dumps({m: (importlib.util.find_spec(m) is not None) for m in mods}))"
    )
    try:
        proc = subprocess.run(
            [str(venv_python), "-c", code],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return json.loads(proc.stdout.strip())
    except Exception:
        pass
    return {m: False for m in all_mods}


def inspect_bootstrap(root_dir: Path | None = None) -> dict[str, Any]:
    root = Path(root_dir).resolve() if root_dir else ROOT_DIR
    venv_py = venv_python_path(root)
    best_py, best_ver = find_best_python()
    uv_bin = find_uv()
    git_bin = shutil.which("git")
    full_mod_map = probe_venv_modules(venv_py)
    mod_map = {m: bool(full_mod_map.get(m, False)) for m in CORE_MODULES}
    missing_mods = [m for m, ok in mod_map.items() if not ok]
    missing_core_mods = [m for m in LIGHTWEIGHT_CORE_MODULES if not full_mod_map.get(m, False)]
    missing_vision_mods = [m for m in VISION_EXTRA_MODULES if not full_mod_map.get(m, False)]
    missing_models = [
        rel
        for rel, mesh_dir in KEY_MODELS
        if not ((root / rel).is_file() and _dir_has_meshes(root / mesh_dir))
    ]

    disk_free_gb: float | None = None
    try:
        disk_free_gb = round(shutil.disk_usage(root).free / (1024**3), 1)
    except OSError:
        pass

    venv_exists = venv_py.is_file()
    core_ready = venv_exists and not missing_core_mods
    ready = core_ready and not missing_models
    return {
        "ok": True,
        "ready": ready,
        "core_ready": core_ready,
        "root_dir": str(root),
        "system": {
            "os": platform.system(),
            "arch": platform.machine(),
            "best_python": best_py,
            "best_python_version": best_ver,
            "uv_available": bool(uv_bin),
            "uv_path": uv_bin,
            "git_available": bool(git_bin),
            "disk_free_gb": disk_free_gb,
        },
        "venv": {
            "exists": venv_exists,
            "python": str(venv_py),
        },
        "modules": mod_map,
        "missing_modules": missing_mods,
        "missing_core_modules": missing_core_mods,
        "missing_vision_modules": missing_vision_mods,
        "missing_models": missing_models,
        "mirrors": list(MIRRORS.values()),
        "profiles": list(PROFILES.values()),
    }


class BootstrapRunner:
    """Thread-safe sequential bootstrap installer with live log streaming."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir).resolve() if root_dir else ROOT_DIR
        self._lock = threading.Lock()
        self.status: str = "idle"  # idle | running | done | failed
        self.progress: float = 0.0
        self.step: str = "等待开始"
        self.error: str = ""
        self.logs: deque[str] = deque(maxlen=600)
        self._proc: subprocess.Popen[str] | None = None

    def _log(self, line: str) -> None:
        text = line.rstrip("\r\n")
        if not text:
            return
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{stamp}] {text}")

    def _run_step(self, cmd: list[str], *, label: str, progress: float, dry_run: bool = False) -> None:
        with self._lock:
            self.step = label
            self.progress = progress
        cmd_str = " ".join(cmd)
        if dry_run:
            self._log(f"[dry-run] {cmd_str}")
            return
        self._log(f"$ {cmd_str}")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.root_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self._proc = proc
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._log(line)
            rc = proc.wait()
        finally:
            with self._lock:
                self._proc = None
        if rc != 0:
            raise RuntimeError(f"步骤「{label}」失败（退出码 {rc}）")

    def execute_sync(
        self,
        *,
        mirror: str = "tsinghua",
        profile: str = "full",
        fetch_models: bool = False,
        dry_run: bool = False,
        use_uv: bool = True,
    ) -> dict[str, Any]:
        mirror_entry = MIRRORS.get(mirror)
        if mirror_entry is None:
            raise ValueError(f"未知镜像源: {mirror}")
        profile_entry = PROFILES.get(profile)
        if profile_entry is None:
            raise ValueError(f"未知安装模式: {profile}（可选 core 或 full）")

        index_url = mirror_entry["index_url"]
        parsed = urlparse(index_url)
        pip_mirror_args = ["-i", index_url]
        if parsed.hostname and parsed.hostname != "pypi.org":
            pip_mirror_args.extend(["--trusted-host", parsed.hostname])
        uv_index_args = ["--index-url", index_url]
        if parsed.scheme == "http" and parsed.hostname:
            uv_index_args.extend(["--allow-insecure-host", parsed.hostname])

        with self._lock:
            self.status = "running"
            self.progress = 0.05
            self.step = "检测本地 Python / uv 运行环境"
            self.error = ""
            self.logs.clear()

        venv_dir = self.root_dir / ".venv"
        venv_py = venv_python_path(self.root_dir)
        req_file = self.root_dir / "requirements.txt"
        pyproject_file = self.root_dir / "pyproject.toml"
        uv_bin = find_uv() if use_uv else None

        try:
            if uv_bin:
                self._log(
                    f"检测到 uv 极速安装器: {uv_bin}（优先替代 python -m venv / pip，可用 --no-uv 回退） | "
                    f"模式: {profile_entry['label']} | 镜像: {mirror_entry['label']}"
                )
                if not venv_py.is_file():
                    self._run_step(
                        [uv_bin, "venv", "--python", "3.12", "--seed", str(venv_dir)],
                        label="使用 uv 创建 Python 3.12 隔离虚拟环境 .venv",
                        progress=0.18,
                        dry_run=dry_run,
                    )
                else:
                    self._log(f"已检测到现有虚拟环境: {venv_py}")

                if profile == "core":
                    self._run_step(
                        [uv_bin, "pip", "install", "--python", str(venv_py), "-e", ".", *uv_index_args],
                        label="使用 uv 安装轻量核心依赖 (~60MB，MuJoCo / Mink / FastAPI / ONNX)",
                        progress=0.48,
                        dry_run=dry_run,
                    )
                else:
                    self._run_step(
                        [uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req_file), *uv_index_args],
                        label="使用 uv 安装完整锁定依赖包 (MuJoCo / MediaPipe / Mink / FastAPI)",
                        progress=0.45,
                        dry_run=dry_run,
                    )
                    if pyproject_file.is_file():
                        self._run_step(
                            [uv_bin, "pip", "install", "--python", str(venv_py), "--no-deps", "-e", ".", *uv_index_args],
                            label="注册 mujolab CLI 命令入口",
                            progress=0.62,
                            dry_run=dry_run,
                        )
            else:
                best_py, best_ver = find_best_python()
                if not best_py:
                    raise RuntimeError("未在系统中找到 Python 3.10+（推荐安装 uv 或 Python 3.12）。")
                self._log(
                    f"使用解释器: {best_py} (Python {best_ver}) | "
                    f"模式: {profile_entry['label']} | 镜像: {mirror_entry['label']}"
                )

                if not venv_py.is_file():
                    self._run_step(
                        [best_py, "-m", "venv", str(venv_dir)],
                        label="创建隔离虚拟环境 .venv",
                        progress=0.15,
                        dry_run=dry_run,
                    )
                else:
                    self._log(f"已检测到现有虚拟环境: {venv_py}")

                self._run_step(
                    [str(venv_py), "-m", "pip", "install", "--upgrade", "pip", *pip_mirror_args],
                    label="升级 .venv 内置 pip",
                    progress=0.25,
                    dry_run=dry_run,
                )

                if profile == "core":
                    self._run_step(
                        [str(venv_py), "-m", "pip", "install", "-e", ".", *pip_mirror_args],
                        label="安装轻量核心依赖 (~60MB，MuJoCo / Mink / FastAPI / ONNX)",
                        progress=0.48,
                        dry_run=dry_run,
                    )
                else:
                    self._run_step(
                        [str(venv_py), "-m", "pip", "install", "-r", str(req_file), *pip_mirror_args],
                        label="安装完整锁定依赖包 (MuJoCo / MediaPipe / Mink / FastAPI)",
                        progress=0.45,
                        dry_run=dry_run,
                    )
                    if pyproject_file.is_file():
                        self._run_step(
                            [str(venv_py), "-m", "pip", "install", "--no-deps", "-e", ".", *pip_mirror_args],
                            label="注册 mujolab CLI 命令入口",
                            progress=0.62,
                            dry_run=dry_run,
                        )

            fix_script = self.root_dir / "scripts" / "fix_wheel_tags.py"
            if profile == "full" and platform.system() == "Darwin" and fix_script.is_file():
                self._run_step(
                    [str(venv_py), str(fix_script)],
                    label="校准 macOS Apple Silicon Wheel 标签",
                    progress=0.72,
                    dry_run=dry_run,
                )

            if fetch_models:
                fetch_script = self.root_dir / "scripts" / "fetch_assets.py"
                if fetch_script.is_file():
                    self._run_step(
                        [str(venv_py), str(fetch_script), "--download", "--group", "robotera"],
                        label="下载星动纪元 Robotera 核心机器人模型",
                        progress=0.78,
                        dry_run=dry_run,
                    )
                    self._run_step(
                        [str(venv_py), str(fetch_script), "--download", "--group", "menagerie"],
                        label="下载 MuJoCo Menagerie 通用机器人模型",
                        progress=0.83,
                        dry_run=dry_run,
                    )

            prep_script = self.root_dir / "scripts" / "prepare_models.py"
            if prep_script.is_file() and (fetch_models or _dir_has_meshes(self.root_dir / "models" / "robotera")):
                self._run_step(
                    [str(venv_py), str(prep_script)],
                    label="预处理洁净 MJCF / URDF 模型资产",
                    progress=0.88,
                    dry_run=dry_run,
                )

            if uv_bin:
                self._run_step(
                    [uv_bin, "pip", "check", "--python", str(venv_py)],
                    label="执行 uv pip check 依赖无冲突验证",
                    progress=0.95,
                    dry_run=dry_run,
                )
            else:
                self._run_step(
                    [str(venv_py), "-m", "pip", "check"],
                    label="执行 pip check 依赖无冲突验证",
                    progress=0.95,
                    dry_run=dry_run,
                )

            with self._lock:
                self.status = "done"
                self.progress = 1.0
                self.step = "本地环境部署完成，可以启动 MujoLab"
            self._log("全部环境部署完成。")
        except Exception as exc:
            with self._lock:
                self.status = "failed"
                self.error = str(exc)
                self.step = f"部署失败：{exc}"
            self._log(f"[error] {exc}")
        return self.snapshot()

    def start_async(
        self,
        *,
        mirror: str = "tsinghua",
        profile: str = "full",
        fetch_models: bool = False,
        dry_run: bool = False,
        use_uv: bool = True,
    ) -> bool:
        with self._lock:
            if self.status == "running":
                return False
            self.status = "running"
        threading.Thread(
            target=self.execute_sync,
            kwargs={
                "mirror": mirror,
                "profile": profile,
                "fetch_models": fetch_models,
                "dry_run": dry_run,
                "use_uv": use_uv,
            },
            daemon=True,
        ).start()
        return True

    def launch_studio(self) -> dict[str, Any]:
        venv_py = venv_python_path(self.root_dir)
        if not venv_py.is_file():
            return {"ok": False, "error": "虚拟环境 .venv 尚未就绪"}
        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.root_dir),
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True
            popen_kwargs["close_fds"] = True
        subprocess.Popen(
            [str(venv_py), "-m", "studio.cli", "serve", "--open"],
            **popen_kwargs,
        )
        return {"ok": True, "message": "已启动 MujoLab"}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = {
                "status": self.status,
                "progress": round(self.progress, 4),
                "step": self.step,
                "error": self.error,
                "logs": list(self.logs),
            }
        snap["check"] = inspect_bootstrap(self.root_dir)
        return snap


def _find_free_port(preferred: int = 8766) -> int:
    for port in (preferred, preferred + 1, preferred + 2, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return preferred


def _render_wizard_html() -> str:
    root_escaped = html.escape(str(ROOT_DIR))
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>MujoLab · 本地环境首次部署向导</title>
<style>
  :root {{ --bg:#F6F8FB; --card:#FFFFFF; --ink:#0F172A; --muted:#64748B; --blue:#2563EB; --border:#E2E8F0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.6 -apple-system,BlinkMacSystemFont,"SF Pro Text","PingFang SC",sans-serif; padding:32px 16px; }}
  .wrap {{ max-width:780px; margin:0 auto; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:20px; padding:24px; box-shadow:0 10px 30px rgba(15,23,42,.05); }}
  .head {{ display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:18px; }}
  .brand {{ display:flex; align-items:center; gap:12px; }}
  .logo {{ width:40px; height:40px; border-radius:14px; background:var(--blue); display:grid; place-items:center; }}
  .logo span {{ width:14px; height:14px; border-radius:99px; background:#fff; display:block; }}
  h1 {{ margin:0; font-size:18px; }}
  .sub {{ color:var(--muted); font-size:12px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin:16px 0; }}
  .stat {{ background:#F8FAFC; border:1px solid var(--border); border-radius:14px; padding:12px; }}
  .stat .k {{ font-size:11px; color:var(--muted); }}
  .stat .v {{ font-size:13px; font-weight:600; margin-top:2px; }}
  .ok {{ color:#059669; }} .warn {{ color:#D97706; }} .bad {{ color:#DC2626; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:16px 0; }}
  select, button {{ font:inherit; border-radius:12px; padding:9px 14px; }}
  select {{ border:1px solid var(--border); background:#fff; }}
  button.primary {{ background:var(--blue); color:#fff; border:none; font-weight:600; cursor:pointer; }}
  button.primary:disabled {{ opacity:.5; cursor:not-allowed; }}
  button.secondary {{ background:#F1F5F9; color:var(--ink); border:1px solid var(--border); cursor:pointer; }}
  .bar {{ height:8px; background:#E2E8F0; border-radius:99px; overflow:hidden; margin:12px 0; }}
  .bar > div {{ height:100%; background:var(--blue); width:0%; transition:width .25s; }}
  pre {{ background:#0F172A; color:#E2E8F0; border-radius:14px; padding:14px; height:260px; overflow:auto; font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; margin:0; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="head">
      <div class="brand">
        <div class="logo"><span></span></div>
        <div>
          <h1>MujoLab · 首次环境引导</h1>
          <div class="sub">工作目录：{root_escaped}</div>
        </div>
      </div>
      <button class="secondary" onclick="refresh()">重新检测</button>
    </div>

    <div class="grid" id="stats"></div>

    <div class="controls">
      <label>安装模式：
        <select id="profile">
          <option value="core" selected>轻量核心 (~60MB, 15s, Win/Mac/Linux)</option>
          <option value="full">完整视觉+桌面 (含 MediaPipe 视频重定向)</option>
        </select>
      </label>
      <label>PyPI 镜像：
        <select id="mirror">
          <option value="tsinghua" selected>清华镜像 (国内推荐)</option>
          <option value="aliyun">阿里云镜像</option>
          <option value="ustc">中科大镜像</option>
          <option value="pypi">PyPI 官方源</option>
        </select>
      </label>
      <label style="display:flex;align-items:center;gap:6px;font-size:13px;">
        <input type="checkbox" id="fetchModels" checked /> 同时拉取缺失的核心机器人模型
      </label>
      <button id="installBtn" class="primary" onclick="startInstall()">一键创建 .venv 并部署环境</button>
      <button id="launchBtn" class="secondary" style="display:none" onclick="launchApp()">启动 MujoLab</button>
    </div>

    <div id="stepText" class="sub">正在检测本地环境…</div>
    <div class="bar"><div id="barFill"></div></div>
    <pre id="logs">等待部署任务启动…</pre>
  </div>
</div>
<script>
let pollTimer = null;
async function refresh() {{
  const res = await fetch('/api/bootstrap/state');
  const data = await res.json();
  render(data);
}}
function render(data) {{
  const c = data.check;
  const coreMissing = c.missing_core_modules || c.missing_modules;
  const stats = [
    {{ k: '系统 Python / uv', v: c.system.uv_available ? 'uv 极速加速已就绪' : (c.system.best_python_version ? 'Python ' + c.system.best_python_version : '未找到 3.12+'), cls: (c.system.uv_available || c.system.best_python_version) ? 'ok' : 'bad' }},
    {{ k: '项目 .venv', v: c.venv.exists ? '已创建' : '尚未创建', cls: c.venv.exists ? 'ok' : 'warn' }},
    {{ k: '核心仿真包', v: coreMissing.length ? ('缺 ' + coreMissing.length + ' 项') : '全部就绪', cls: coreMissing.length ? 'warn' : 'ok' }},
    {{ k: '核心机器人模型', v: c.missing_models.length ? ('缺 ' + c.missing_models.length + ' 项') : '全部就绪', cls: c.missing_models.length ? 'warn' : 'ok' }},
  ];
  document.getElementById('stats').innerHTML = stats.map(s => `<div class="stat"><div class="k">${{s.k}}</div><div class="v ${{s.cls}}">${{s.v}}</div></div>`).join('');
  document.getElementById('stepText').textContent = data.step || (c.ready ? '本地环境已就绪' : '请点击一键部署完成本地初始化');
  document.getElementById('barFill').style.width = Math.round((data.progress || 0) * 100) + '%';
  document.getElementById('installBtn').disabled = (data.status === 'running');
  document.getElementById('launchBtn').style.display = (c.ready || c.core_ready || data.status === 'done') ? 'inline-block' : 'none';
  if (data.logs && data.logs.length) {{
    const pre = document.getElementById('logs');
    pre.textContent = data.logs.join('\\n');
    pre.scrollTop = pre.scrollHeight;
  }}
  if (data.status === 'running' && !pollTimer) {{
    pollTimer = setInterval(refresh, 700);
  }} else if (data.status !== 'running' && pollTimer) {{
    clearInterval(pollTimer); pollTimer = null;
  }}
}}
async function startInstall() {{
  const profile = document.getElementById('profile').value;
  const mirror = document.getElementById('mirror').value;
  const fetch_models = document.getElementById('fetchModels').checked;
  await fetch('/api/bootstrap/install', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ profile, mirror, fetch_models }})
  }});
  refresh();
}}
async function launchApp() {{
  const res = await fetch('/api/bootstrap/launch', {{ method: 'POST' }});
  const data = await res.json();
  document.getElementById('stepText').textContent = data.ok ? '已唤起 MujoLab 窗口，本引导页可关闭。' : (data.error || '启动失败');
}}
refresh();
</script>
</body>
</html>"""


def serve_setup_wizard(*, port: int = 8766, open_browser: bool = True) -> int:
    runner = BootstrapRunner(ROOT_DIR)
    actual_port = _find_free_port(port)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                body = _render_wizard_html().encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/bootstrap/state":
                self._send_json(runner.snapshot())
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}
            if self.path == "/api/bootstrap/install":
                mirror = str(body.get("mirror") or "tsinghua")
                profile = str(body.get("profile") or "core")
                fetch_models = bool(body.get("fetch_models", False))
                dry_run = bool(body.get("dry_run", False))
                use_uv = bool(body.get("use_uv", True))
                started = runner.start_async(
                    mirror=mirror,
                    profile=profile,
                    fetch_models=fetch_models,
                    dry_run=dry_run,
                    use_uv=use_uv,
                )
                self._send_json({"ok": True, "started": started, "state": runner.snapshot()})
                return
            if self.path == "/api/bootstrap/launch":
                self._send_json(runner.launch_studio())
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer(("127.0.0.1", actual_port), Handler)
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"[bootstrap] MujoLab 首次部署引导页已启动: {url}", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MujoLab 零依赖本地环境检测与部署引导")
    parser.add_argument("--check", action="store_true", help="检测本地 Python/.venv/核心包/模型就绪状态")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出检测结果")
    parser.add_argument("--install", action="store_true", help="命令行一键创建 .venv 并部署依赖")
    parser.add_argument(
        "--profile",
        default="full",
        choices=tuple(PROFILES.keys()),
        help="安装模式: core (轻量核心 ~60MB) 或 full (完整视觉+桌面，默认)",
    )
    parser.add_argument("--mirror", default="tsinghua", choices=tuple(MIRRORS.keys()), help="PyPI 镜像源")
    parser.add_argument("--fetch-models", action="store_true", help="同步拉取缺失的 Robotera 核心模型")
    parser.add_argument("--no-uv", action="store_true", help="禁用 uv 极速安装，回退至标准 python -m venv + pip")
    parser.add_argument("--dry-run", action="store_true", help="仅预演命令，不执行安装")
    parser.add_argument("--serve-setup", action="store_true", help="启动浏览器可视化首次部署向导")
    parser.add_argument("--port", type=int, default=8766, help="首次部署向导端口")
    parser.add_argument("--open-browser", action="store_true", help="自动在默认浏览器中打开部署向导")
    args = parser.parse_args(argv)

    if args.serve_setup:
        return serve_setup_wizard(port=args.port, open_browser=args.open_browser)

    if args.install:
        runner = BootstrapRunner(ROOT_DIR)
        snap = runner.execute_sync(
            mirror=args.mirror,
            profile=args.profile,
            fetch_models=args.fetch_models,
            dry_run=args.dry_run,
            use_uv=not args.no_uv,
        )
        for line in snap["logs"]:
            print(line)
        return 0 if snap["status"] == "done" else 1

    report = inspect_bootstrap(ROOT_DIR)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ready"] else 1

    status_str = "READY" if report["ready"] else "NEEDS_SETUP"
    uv_label = report["system"]["uv_path"] or "未安装（将回退至 python -m venv）"
    print(f"MujoLab 本地环境检测 [{status_str}]")
    print(f"  系统 Python : {report['system']['best_python']} ({report['system']['best_python_version']})")
    print(f"  极速器 uv   : {uv_label}")
    print(f"  项目 .venv  : {'已存在' if report['venv']['exists'] else '缺失'} ({report['venv']['python']})")
    print(f"  缺失核心包  : {', '.join(report['missing_core_modules']) or '无'}")
    print(f"  缺失视觉扩展: {', '.join(report['missing_vision_modules']) or '无（可选 [vision]）'}")
    print(f"  缺失核心模型: {', '.join(report['missing_models']) or '无'}")
    if not report["ready"]:
        print("\n一键部署方式：")
        print("  可视化引导页: python3 scripts/bootstrap.py --serve-setup --open-browser")
        print("  轻量核心模式: python3 scripts/bootstrap.py --install --profile core --mirror tsinghua")
        print("  完整视觉模式: python3 scripts/bootstrap.py --install --profile full --mirror tsinghua --fetch-models")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
