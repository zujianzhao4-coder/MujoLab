"""Single-source-of-truth versioning and runtime installation introspection for MujoLab."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from studio.core.config import ROOT_DIR

APP_NAME = "MujoLab"
DEFAULT_UPDATE_REPO = "zujianzhao4-coder/robotera-mujoco-studio"
_FALLBACK_VERSION = "2.2.0"

_SEMVER_RE = re.compile(
    r"^\s*[vV]?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[-+][0-9A-Za-z._-]+)?\s*$"
)
_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def read_version(root_dir: Path = ROOT_DIR) -> str:
    """Read the canonical semantic version from ``VERSION`` at ``root_dir``."""
    version_file = Path(root_dir) / "VERSION"
    try:
        raw = version_file.read_text(encoding="utf-8").strip()
        if raw:
            return raw.splitlines()[0].strip()
    except OSError:
        pass
    return _FALLBACK_VERSION


APP_VERSION: str = read_version(ROOT_DIR)


def get_update_repo(repo: str | None = None) -> str:
    """Resolve the GitHub ``owner/repo`` slug used for update checks."""
    raw = str(repo if repo is not None else os.environ.get("MUJOLAB_UPDATE_REPO", "")).strip()
    if raw and _REPO_SLUG_RE.match(raw):
        return raw
    return DEFAULT_UPDATE_REPO


def parse_semver(v: str) -> tuple[int, int, int]:
    """Parse a semantic version string (e.g. ``'v2.1.0'``, ``'2.2.1-rc1'``) into ``(major, minor, patch)``."""
    if not isinstance(v, str):
        raise ValueError(f"Invalid version type: {type(v).__name__}")
    match = _SEMVER_RE.match(v)
    if not match:
        raise ValueError(f"Invalid semantic version: {v!r}")
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    patch = int(match.group(3) or 0)
    return (major, minor, patch)


def is_newer_version(latest: str, current: str) -> bool:
    """Return ``True`` iff ``latest`` is strictly newer than ``current``."""
    try:
        return parse_semver(latest) > parse_semver(current)
    except ValueError:
        return False


def _run_git_short(args: list[str], root_dir: Path, timeout: float = 2.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, (proc.stdout or "").strip()
    except (OSError, subprocess.SubprocessError):
        return -1, ""


def get_git_status_info(root_dir: Path = ROOT_DIR) -> dict[str, Any]:
    """Return lightweight git metadata (2s timeout; never raises outside git)."""
    root = Path(root_dir)
    if not (root / ".git").exists():
        return {
            "available": False,
            "branch": "",
            "short_commit": "",
            "dirty": False,
            "dirty_count": 0,
            "remote_url": "",
        }

    rc_branch, branch = _run_git_short(["rev-parse", "--abbrev-ref", "HEAD"], root)
    rc_sha, short_commit = _run_git_short(["rev-parse", "--short", "HEAD"], root)
    rc_status, status_out = _run_git_short(["status", "--porcelain"], root)
    _rc_remote, remote_url = _run_git_short(["config", "--get", "remote.origin.url"], root)

    dirty_lines = [line for line in status_out.splitlines() if line.strip()] if rc_status == 0 else []
    available = rc_branch == 0 or rc_sha == 0
    return {
        "available": available,
        "branch": branch if rc_branch == 0 else "",
        "commit": short_commit if rc_sha == 0 else "",
        "short_commit": short_commit if rc_sha == 0 else "",
        "dirty": bool(dirty_lines),
        "dirty_count": len(dirty_lines),
        "remote_url": remote_url,
    }


def detect_install_mode(root_dir: Path = ROOT_DIR) -> str:
    """Detect whether MujoLab runs inside ``docker``, a ``git`` checkout, or a ``package`` install."""
    docker_env = os.environ.get("MUJOLAB_DOCKER", "").strip().lower()
    if docker_env in ("1", "true", "yes") or Path("/.dockerenv").exists():
        return "docker"
    if (Path(root_dir) / ".git").exists():
        return "git"
    return "package"


def get_version_info(root_dir: Path = ROOT_DIR) -> dict[str, Any]:
    """Return structured application version, install mode, and git workspace metadata."""
    root = Path(root_dir).resolve()
    version = read_version(root)
    install_mode = detect_install_mode(root)
    git_info = get_git_status_info(root)
    return {
        "ok": True,
        "app_name": APP_NAME,
        "version": version,
        "install_mode": install_mode,
        "repo": get_update_repo(),
        "git": git_info,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": platform.system(),
        "arch": platform.machine(),
        "root_dir": str(root),
    }


__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "DEFAULT_UPDATE_REPO",
    "detect_install_mode",
    "get_git_status_info",
    "get_update_repo",
    "get_version_info",
    "is_newer_version",
    "parse_semver",
    "read_version",
]
