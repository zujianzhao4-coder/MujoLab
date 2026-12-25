"""Open-source in-app self-updater and safe workspace storage cleanup."""

from __future__ import annotations

import json
import os
import platform
import plistlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from studio.core.config import ROOT_DIR, venv_python_path
from studio.core.version import (
    APP_NAME,
    APP_VERSION,
    detect_install_mode,
    get_update_repo,
    is_newer_version,
    parse_semver,
    read_version,
)

_UPDATE_CACHE_TTL_S = 15 * 60.0  # 15 minutes
_UPDATE_CACHE_LOCK = threading.Lock()
_UPDATE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

PROTECTED_LOG_FILES: frozenset[str] = frozenset({"desktop_app.log", "desktop_app.pid"})
_PYCACHE_SCAN_DIRS: tuple[str, ...] = ("studio", "scripts", "tests", "app", "rl_lab")
_SEMVER_TAG_RE = re.compile(r"refs/tags/([vV]?\d+\.\d+(?:\.\d+)?)$")


def invalidate_update_cache() -> None:
    """Clear the 15-minute in-memory update check cache."""
    with _UPDATE_CACHE_LOCK:
        _UPDATE_CACHE.clear()


def _upgrade_hint_for_mode(install_mode: str, repo: str) -> tuple[bool, str]:
    if install_mode == "git":
        return True, "git pull --ff-only && uv pip install -e ."
    if install_mode == "docker":
        return False, "docker compose pull && docker compose up -d"
    return False, f"pip install -U mujolab  # 或前往 https://github.com/{repo}/releases"


def _fetch_github_json(url: str, *, timeout: float = 6.0) -> tuple[Any | None, int | None, str | None]:
    """Fetch JSON from GitHub API safely without raising on offline/rate-limit errors."""
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"{APP_NAME}/{APP_VERSION}",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body), status, None
    except urllib.error.HTTPError as exc:
        code = int(getattr(exc, "code", 0) or 0)
        if code == 403:
            return None, code, "GitHub API 访问受限（触发限流，稍后重试）"
        if code == 404:
            return None, code, "未找到 GitHub Release"
        return None, code, f"GitHub API HTTP {code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return None, None, f"无法连接 GitHub（离线或网络超时：{reason}）"
    except json.JSONDecodeError as exc:
        return None, None, f"GitHub 返回数据解析失败：{exc}"


def _pick_highest_semver_tag(tag_names: list[str]) -> str:
    best_raw = ""
    best_tuple: tuple[int, int, int] | None = None
    for tag in tag_names:
        raw = str(tag or "").strip()
        if not raw:
            continue
        try:
            parsed = parse_semver(raw)
        except ValueError:
            continue
        if best_tuple is None or parsed > best_tuple:
            best_tuple = parsed
            best_raw = raw.lstrip("vV")
    return best_raw


def _probe_git_ls_remote_tags(root_dir: Path, timeout: float = 4.0) -> tuple[bool, str]:
    """Fallback tag discovery via ``git ls-remote --tags --refs origin``."""
    if not (root_dir / ".git").exists():
        return False, ""
    try:
        proc = subprocess.run(
            ["git", "ls-remote", "--tags", "--refs", "origin"],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return False, ""
        tags: list[str] = []
        for line in (proc.stdout or "").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            m = _SEMVER_TAG_RE.match(parts[1])
            if m:
                tags.append(m.group(1))
        return True, _pick_highest_semver_tag(tags)
    except (OSError, subprocess.SubprocessError):
        return False, ""


def _git_fetch_origin(root_dir: Path, timeout: float = 5.0) -> bool:
    """Best-effort quiet fetch from ``origin`` so commit lag stays accurate."""
    if not (root_dir / ".git").exists():
        return False
    try:
        proc = subprocess.run(
            ["git", "fetch", "--quiet", "--tags", "origin"],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _git_commits_behind(root_dir: Path, timeout: float = 3.0) -> tuple[int | None, str]:
    """Return ``(commits_behind, compared_ref)`` checking ``@{u}`` then ``origin/main``."""
    if not (root_dir / ".git").exists():
        return None, ""
    for ref in ("@{u}", "origin/main", "origin/master"):
        try:
            proc = subprocess.run(
                ["git", "rev-list", "--count", f"HEAD..{ref}"],
                cwd=str(root_dir),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0:
                out = (proc.stdout or "").strip()
                if out.isdigit():
                    return int(out), ref
        except (OSError, subprocess.SubprocessError):
            break
    return None, ""


def _read_bundle_short_version(app_path: Path | None) -> str:
    if app_path is None:
        return ""
    info_plist = Path(app_path) / "Contents" / "Info.plist"
    if not info_plist.is_file():
        return ""
    try:
        plist_data = plistlib.loads(info_plist.read_bytes())
        return str(plist_data.get("CFBundleShortVersionString") or "").strip()
    except Exception:
        return ""


def check_for_updates(
    force: bool = False,
    repo: str | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Check GitHub Releases (with `/tags`, `git ls-remote`, commit-lag, and .app sync fallbacks)."""
    root = Path(root_dir).resolve() if root_dir is not None else ROOT_DIR
    effective_repo = get_update_repo(repo)
    cache_key = (effective_repo, str(root))
    now_mono = time.monotonic()

    if not force:
        with _UPDATE_CACHE_LOCK:
            cached = _UPDATE_CACHE.get(cache_key)
            if cached is not None and (now_mono - cached[0]) < _UPDATE_CACHE_TTL_S:
                return dict(cached[1])

    current_version = read_version(root)
    install_mode = detect_install_mode(root)
    can_auto_update, upgrade_hint = _upgrade_hint_for_mode(install_mode, effective_repo)

    if install_mode == "git":
        if force:
            _git_fetch_origin(root, timeout=5.0)
        commits_behind, behind_ref = _git_commits_behind(root)
    else:
        commits_behind, behind_ref = None, ""

    installed_app = resolve_installed_macos_app() if platform.system() == "Darwin" else None
    app_bundle_version = _read_bundle_short_version(installed_app)
    app_needs_refresh = False
    app_refresh_reason = ""
    if installed_app is not None:
        app_needs_refresh, app_refresh_reason = should_refresh_macos_app(
            set(),
            current_version,
            app_path=installed_app,
        )

    default_release_url = f"https://github.com/{effective_repo}/releases"
    latest_version = ""
    release_url = default_release_url
    release_notes = ""
    published_at = ""
    network_ok = False
    note = ""

    # 1. Primary: GitHub Releases latest API
    rel_url = f"https://api.github.com/repos/{effective_repo}/releases/latest"
    data, status_code, err_msg = _fetch_github_json(rel_url, timeout=6.0)
    if isinstance(data, dict) and data.get("tag_name"):
        latest_version = str(data["tag_name"]).strip().lstrip("vV")
        release_url = str(data.get("html_url") or default_release_url)
        release_notes = str(data.get("body") or "").strip()[:4000]
        published_at = str(data.get("published_at") or "")
        network_ok = True
    else:
        # 2. Fallback: GitHub Tags API when no formal Release exists (404)
        if status_code == 404:
            tags_url = f"https://api.github.com/repos/{effective_repo}/tags?per_page=10"
            tags_data, _t_code, tags_err = _fetch_github_json(tags_url, timeout=6.0)
            if isinstance(tags_data, list):
                network_ok = True
                tag_names = [str(item.get("name") or "") for item in tags_data if isinstance(item, dict)]
                picked = _pick_highest_semver_tag(tag_names)
                if picked:
                    latest_version = picked
                    release_url = f"https://github.com/{effective_repo}/releases/tag/v{picked}"
                    note = "未找到正式 Release，已回退检查仓库最新 Tag"
                else:
                    latest_version = current_version
                    note = "仓库尚未发布正式 Release 或语义化版本 Tag"
            else:
                err_msg = tags_err or err_msg

        # 3. Fallback: git ls-remote when GitHub API unavailable in git checkout
        if not network_ok and install_mode == "git":
            git_ok, git_tag = _probe_git_ls_remote_tags(root, timeout=4.0)
            if git_ok:
                network_ok = True
                latest_version = git_tag or current_version
                note = "GitHub API 不可用，已通过 git ls-remote 获取远端版本标签"

        if not network_ok:
            if commits_behind is not None and commits_behind > 0:
                network_ok = True
                latest_version = current_version
                note = f"当前分支落后 {behind_ref or 'origin'} {commits_behind} 次提交，可一键原地拉取更新"
            else:
                note = err_msg or "无法检查更新（当前处于离线或受限网络环境）"

    tag_newer = bool(latest_version and is_newer_version(latest_version, current_version))
    has_new_commits = bool(commits_behind is not None and commits_behind > 0)
    update_available = bool(tag_newer or has_new_commits)

    if tag_newer and not note:
        note = f"发现新版本 v{latest_version}"
    elif has_new_commits and not tag_newer:
        note = f"发现远端新提交（落后 {behind_ref or 'origin'} {commits_behind} 次提交），可一键原地更新"
    elif app_needs_refresh and not update_available:
        note = app_refresh_reason or "检测到本地 MujoLab.app 需要原地同步"
    elif network_ok and not note:
        note = f"当前已是最新版本 v{current_version}"

    result: dict[str, Any] = {
        "ok": True,
        "current_version": current_version,
        "latest_version": latest_version,
        "update_available": update_available,
        "repo": effective_repo,
        "release_url": release_url,
        "release_notes": release_notes,
        "published_at": published_at,
        "install_mode": install_mode,
        "commits_behind": commits_behind,
        "behind_ref": behind_ref,
        "app_bundle_path": str(installed_app) if installed_app is not None else None,
        "app_bundle_version": app_bundle_version,
        "app_needs_refresh": app_needs_refresh,
        "app_refresh_reason": app_refresh_reason,
        "can_auto_update": can_auto_update,
        "upgrade_hint": upgrade_hint,
        "network_ok": network_ok,
        "note": note,
        "checked_at": time.time(),
    }

    with _UPDATE_CACHE_LOCK:
        _UPDATE_CACHE[cache_key] = (now_mono, dict(result))
    return result


# ---------------------------------------------------------------------------
# Asynchronous Self-Update Manager
# ---------------------------------------------------------------------------


@dataclass
class UpdateJob:
    job_id: str
    status: str = "queued"  # queued | running | done | failed
    progress: float = 0.0
    step: str = "排队中"
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=400))
    error: str = ""
    new_version: str = ""
    restart_required: bool = False
    dry_run: bool = False
    install_mode: str = ""
    upgrade_hint: str = ""
    release_url: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def append_log(self, line: str) -> None:
        text = str(line).rstrip("\r\n")
        if not text:
            return
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{stamp}] {text}")

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            log_lines = list(self.logs)
        return {
            "job_id": self.job_id,
            "status": self.status,
            "progress": round(float(self.progress), 4),
            "step": self.step,
            "logs": log_lines,
            "error": self.error,
            "new_version": self.new_version,
            "restart_required": self.restart_required,
            "dry_run": self.dry_run,
            "install_mode": self.install_mode,
            "upgrade_hint": self.upgrade_hint,
            "release_url": self.release_url,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


_APP_REFRESH_TRIGGER_FILES: frozenset[str] = frozenset(
    {"app/app_launcher.c", "app/make_app_icon.py", "scripts/build_app.py", "VERSION"}
)
_DEFAULT_MACOS_APP_PATH = Path("/Applications/MujoLab.app")
_USER_MACOS_APP_PATH = Path.home() / "Applications" / "MujoLab.app"


def resolve_installed_macos_app(app_path: Path | None = None) -> Path | None:
    """Return the first existing MujoLab.app bundle (``/Applications`` then ``~/Applications``)."""
    if app_path is not None:
        explicit = Path(app_path)
        return explicit if explicit.exists() else None
    for candidate in (_DEFAULT_MACOS_APP_PATH, _USER_MACOS_APP_PATH):
        if candidate.exists():
            return candidate
    return None


def should_refresh_macos_app(
    changed_files: set[str],
    target_version: str,
    app_path: Path | None = None,
) -> tuple[bool, str]:
    """Return ``(needs_refresh, reason)`` for skipping redundant ``build_app.py`` runs."""
    target_app = Path(app_path) if app_path is not None else (resolve_installed_macos_app() or _DEFAULT_MACOS_APP_PATH)
    touched = sorted(changed_files & _APP_REFRESH_TRIGGER_FILES)
    if touched:
        return True, f"检测到启动器/打包/版本变更（{', '.join(touched)}），正在原地刷新应用包"

    info_plist = target_app / "Contents" / "Info.plist"
    if not info_plist.is_file():
        return True, "未检测到 Info.plist，需要刷新应用包"
    try:
        plist_data = plistlib.loads(info_plist.read_bytes())
    except Exception:
        return True, "Info.plist 读取失败，需要刷新应用包"
    bundle_short_ver = str(plist_data.get("CFBundleShortVersionString") or "").strip()
    if bundle_short_ver != (target_version or "").strip():
        return True, f"应用包版本（{bundle_short_ver or '未知'}）与当前 VERSION（{target_version}）不一致，正在原地刷新应用包"

    try:
        proc = subprocess.run(
            ["codesign", "-dv", "-r-", str(target_app)],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return True, "无法校验应用包签名状态，尝试原地刷新"
    info_text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    if (
        proc.returncode != 0
        or "Signature=adhoc" in info_text
        or "TeamIdentifier=not set" in info_text
        or "TeamIdentifier=" not in info_text
    ):
        return True, "检测到应用包仍为 ad-hoc 签名（缺少 TeamIdentifier），正在原地重签"
    if 'cdhash H"' in info_text:
        return True, "检测到应用包 Designated Requirement 仍绑定裸 CDHash，正在原地重签以持久化 TCC 权限"

    return False, "启动器与签名已处于最新状态，无需重写应用包"


def trigger_relaunch(
    *,
    delay_s: float = 0.35,
    root_dir: Path | None = None,
    app_path: Path | None = None,
) -> dict[str, Any]:
    """Spawn a detached helper that waits for this process to exit, then relaunches MujoLab."""
    root = Path(root_dir).resolve() if root_dir is not None else ROOT_DIR
    bundle = resolve_installed_macos_app(app_path) if platform.system() == "Darwin" else None
    current_pid = os.getpid()

    from app.desktop_app import default_log_dir

    logs_dir = default_log_dir(root_dir=root)
    logs_dir.mkdir(parents=True, exist_ok=True)
    relaunch_log = logs_dir / "relaunch.log"

    desktop_mode = bundle is not None
    if desktop_mode:
        helper_cmd = [
            "/bin/sh",
            "-c",
            (
                'PID="$1"; APP="$2"; i=0; '
                'echo "[relaunch $(date \'+%H:%M:%S\')] waiting for PID $PID"; '
                'while [ "$i" -lt 60 ] && kill -0 "$PID" 2>/dev/null; do '
                "sleep 0.2; i=$((i + 1)); "
                "done; "
                'echo "[relaunch $(date \'+%H:%M:%S\')] open -a $APP"; '
                'exec /usr/bin/open -a "$APP"'
            ),
            "mujolab-relaunch",
            str(current_pid),
            str(bundle),
        ]
        mode = "desktop_app"
        message = "正在重启 MujoLab…"
    else:
        script_target = sys.argv[0] if sys.argv else ""
        if script_target and Path(script_target).is_file():
            relaunch_argv = [sys.executable, *sys.argv]
        elif (root / "run_sim.py").is_file():
            relaunch_argv = [sys.executable, str(root / "run_sim.py")]
        else:
            relaunch_argv = [sys.executable, *sys.argv]
        helper_cmd = [
            "/bin/sh",
            "-c",
            (
                'PID="$1"; shift; i=0; '
                'echo "[relaunch $(date \'+%H:%M:%S\')] waiting for PID $PID"; '
                'while [ "$i" -lt 60 ] && kill -0 "$PID" 2>/dev/null; do '
                "sleep 0.2; i=$((i + 1)); "
                "done; "
                'echo "[relaunch $(date \'+%H:%M:%S\')] exec $*"; '
                'exec "$@"'
            ),
            "mujolab-relaunch",
            str(current_pid),
            *relaunch_argv,
        ]
        mode = "web_process"
        message = "正在重启 MujoLab 服务，页面就绪后将自动刷新…"

    with relaunch_log.open("ab") as log_fh:
        subprocess.Popen(
            helper_cmd,
            cwd=str(root),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    def _terminate_self() -> None:
        try:
            os.kill(current_pid, signal.SIGTERM)
        except OSError:
            pass

    timer = threading.Timer(max(0.05, float(delay_s)), _terminate_self)
    timer.daemon = True
    timer.start()

    return {
        "ok": True,
        "mode": mode,
        "message": message,
        "pid": current_pid,
    }


def _active_python_for_root(root_dir: Path) -> str:
    venv_py = venv_python_path(root_dir)
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


class UpdateManager:
    """Manages safe, non-destructive in-app self-update jobs."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir).resolve() if root_dir is not None else ROOT_DIR
        self._lock = threading.RLock()
        self._jobs: dict[str, UpdateJob] = {}
        self._active_job_id: str | None = None

    def _run_cmd(
        self,
        job: UpdateJob,
        argv: list[str],
        *,
        cwd: Path,
        timeout_s: float = 300.0,
    ) -> tuple[int, str]:
        cmd_str = " ".join(str(x) for x in argv)
        job.append_log(f"$ {cmd_str}")
        try:
            proc = subprocess.run(
                [str(x) for x in argv],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"命令执行超时（>{int(timeout_s)}s）：{cmd_str}") from exc
        except OSError as exc:
            raise RuntimeError(f"命令启动失败：{cmd_str} ({exc})") from exc

        combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
        for line in combined.splitlines()[-40:]:
            job.append_log(line)
        return proc.returncode, combined

    def start_update(
        self,
        *,
        rebuild_frontend: bool = False,
        rebuild_app: bool = True,
        dry_run: bool = False,
        root_dir: Path | None = None,
    ) -> dict[str, Any]:
        target_root = Path(root_dir).resolve() if root_dir is not None else self.root_dir
        repo = get_update_repo()
        release_url = f"https://github.com/{repo}/releases"
        install_mode = detect_install_mode(target_root)
        _can_auto, upgrade_hint = _upgrade_hint_for_mode(install_mode, repo)

        job_id = f"upd-{uuid.uuid4().hex[:10]}"
        job = UpdateJob(
            job_id=job_id,
            dry_run=bool(dry_run),
            install_mode=install_mode,
            upgrade_hint=upgrade_hint,
            release_url=release_url,
            new_version=read_version(target_root),
        )

        # Safety Guard 1: Refuse shell pull outside git installs (Docker / wheel / package)
        if install_mode != "git":
            now = time.time()
            job.status = "failed"
            job.started_at = now
            job.finished_at = now
            job.step = "已拒绝自动更新（非 Git 安装模式）"
            job.error = (
                f"当前安装模式为 '{install_mode}'，不支持 git pull 自动更新。"
                f"请使用升级命令：{upgrade_hint}（或查看 {release_url}）"
            )
            job.append_log(f"[guard] {job.error}")
            with self._lock:
                self._jobs[job_id] = job
            snap = job.as_dict()
            return {"ok": False, **snap, "job": snap}

        # Safety Guard 2: Refuse mutating overwrite when git working tree is dirty
        if not dry_run:
            try:
                proc = subprocess.run(
                    ["git", "status", "--porcelain"],
                    cwd=str(target_root),
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                dirty_out = (proc.stdout or "").strip()
            except (OSError, subprocess.SubprocessError) as exc:
                dirty_out = ""
                now = time.time()
                job.status = "failed"
                job.started_at = now
                job.finished_at = now
                job.step = "Git 状态检查失败"
                job.error = f"无法检查 Git 工作区状态：{exc}"
                job.append_log(f"[guard] {job.error}")
                with self._lock:
                    self._jobs[job_id] = job
                snap = job.as_dict()
                return {"ok": False, **snap, "job": snap}

            if dirty_out:
                now = time.time()
                job.status = "failed"
                job.started_at = now
                job.finished_at = now
                job.step = "工作区有未提交改动，已中止更新"
                job.error = "当前工作区有未提交改动，为保护你的修改已中止自动更新，请先 git commit 或 git stash"
                job.append_log(f"[guard] {job.error}")
                with self._lock:
                    self._jobs[job_id] = job
                snap = job.as_dict()
                return {"ok": False, **snap, "job": snap}

        with self._lock:
            if not dry_run and self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.status in ("queued", "running"):
                    now = time.time()
                    job.status = "failed"
                    job.started_at = now
                    job.finished_at = now
                    job.step = "已有更新任务正在运行"
                    job.error = f"已有更新任务正在运行中（{active.job_id}），请等待完成后重试"
                    self._jobs[job_id] = job
                    snap = job.as_dict()
                    return {"ok": False, **snap, "job": snap}

            self._jobs[job_id] = job
            if not dry_run:
                self._active_job_id = job_id

        worker = threading.Thread(
            target=self._run_update_job,
            args=(job, target_root, bool(rebuild_frontend), bool(rebuild_app)),
            name=f"mujolab-update-{job_id}",
            daemon=True,
        )
        worker.start()
        snap = job.as_dict()
        return {"ok": True, **snap, "job": snap}

    def _run_update_job(
        self,
        job: UpdateJob,
        target_root: Path,
        rebuild_frontend: bool,
        rebuild_app: bool,
    ) -> None:
        job.status = "running"
        job.started_at = time.time()
        active_py = _active_python_for_root(target_root)
        uv_bin = shutil.which("uv")
        npm_bin = shutil.which("npm")
        dep_cmd = (
            [uv_bin, "pip", "install", "--python", active_py, "-e", "."]
            if uv_bin
            else [active_py, "-m", "pip", "install", "-e", "."]
        )
        installed_app = resolve_installed_macos_app() if platform.system() == "Darwin" else None
        build_app_script = target_root / "scripts" / "build_app.py"

        try:
            if job.dry_run:
                job.step = "预演更新计划 (Dry-Run)"
                job.progress = 0.25
                job.append_log(f"[dry-run] 工作区目录: {target_root}")
                job.append_log("[dry-run] Step 1: git pull --ff-only")
                job.append_log(
                    f"[dry-run] Step 2: 若 pyproject.toml 或 requirements.txt 有变更，执行 {' '.join(dep_cmd)}"
                )
                if rebuild_frontend:
                    if npm_bin and (target_root / "frontend" / "package.json").is_file():
                        job.append_log(f"[dry-run] Step 3: {npm_bin} --prefix frontend run build")
                    else:
                        job.append_log("[dry-run] Step 3: 跳过前端构建（未检测到 npm 或 frontend/package.json）")
                if rebuild_app and installed_app is not None and build_app_script.is_file():
                    job.append_log(
                        f"[dry-run] Step 4: {active_py} {build_app_script} --install (原地更新 {installed_app})"
                    )
                job.new_version = read_version(target_root)
                job.restart_required = False
                job.progress = 1.0
                job.step = "预演完成（未修改任何文件）"
                job.status = "done"
                return

            # 1. Capture current commit before pulling
            job.step = "记录当前版本提交"
            job.progress = 0.1
            _rc0, before_head = self._run_cmd(job, ["git", "rev-parse", "HEAD"], cwd=target_root, timeout_s=10.0)
            before_head = before_head.splitlines()[-1].strip() if before_head else ""

            # 2. Fast-forward pull
            job.step = "正在拉取最新代码 (git pull --ff-only)"
            job.progress = 0.25
            rc_pull, _ = self._run_cmd(job, ["git", "pull", "--ff-only"], cwd=target_root, timeout_s=180.0)
            if rc_pull != 0:
                raise RuntimeError("git pull --ff-only 失败（可能存在分叉提交或网络中断）")

            _rc1, after_head = self._run_cmd(job, ["git", "rev-parse", "HEAD"], cwd=target_root, timeout_s=10.0)
            after_head = after_head.splitlines()[-1].strip() if after_head else ""
            changed_files: set[str] = set()
            if before_head and after_head and before_head != after_head:
                rc_diff, diff_out = self._run_cmd(
                    job,
                    ["git", "diff", "--name-only", before_head, after_head],
                    cwd=target_root,
                    timeout_s=15.0,
                )
                if rc_diff == 0:
                    changed_files = {line.strip() for line in diff_out.splitlines() if line.strip()}

            # 3. Incremental dependency sync when manifests changed
            job.progress = 0.55
            if changed_files & {"pyproject.toml", "requirements.txt"}:
                job.step = "检测到依赖清单更新，正在增量同步 Python 依赖"
                rc_dep, _ = self._run_cmd(job, dep_cmd, cwd=target_root, timeout_s=600.0)
                if rc_dep != 0:
                    raise RuntimeError("Python 依赖同步失败，请检查网络连接或手动执行 pip install -e .")
            else:
                job.append_log("pyproject.toml / requirements.txt 无变更，跳过依赖重装。")

            # 4. Frontend rebuild when explicitly requested OR frontend/ changed without web/
            job.progress = 0.75
            frontend_needs_build = (
                (any(f.startswith("frontend/") for f in changed_files) and not any(f.startswith("web/") for f in changed_files))
                or not (target_root / "web" / "index.html").is_file()
            )
            if (rebuild_frontend or frontend_needs_build) and npm_bin and (target_root / "frontend" / "package.json").is_file():
                job.step = "正在重新构建前端资源 (npm run build)"
                rc_fe, _ = self._run_cmd(
                    job,
                    [npm_bin, "--prefix", "frontend", "run", "build"],
                    cwd=target_root,
                    timeout_s=300.0,
                )
                if rc_fe != 0:
                    raise RuntimeError("前端构建失败 (npm --prefix frontend run build)")

            # 5. In-place macOS .app refresh only when launcher/packaging/version/signature requires it
            job.progress = 0.9
            target_version = read_version(target_root)
            app_refreshed = False
            if rebuild_app and installed_app is not None and build_app_script.is_file():
                needs_refresh, refresh_reason = should_refresh_macos_app(
                    changed_files,
                    target_version,
                    app_path=installed_app,
                )
                if needs_refresh:
                    job.step = f"正在原地更新 {installed_app}"
                    job.append_log(refresh_reason)
                    rc_app, _ = self._run_cmd(
                        job,
                        [active_py, str(build_app_script), "--install"],
                        cwd=target_root,
                        timeout_s=180.0,
                    )
                    if rc_app != 0:
                        raise RuntimeError("macOS 应用原地更新失败 (scripts/build_app.py --install)")
                    app_refreshed = True
                else:
                    job.append_log(refresh_reason)

            invalidate_update_cache()
            job.new_version = target_version
            job.restart_required = bool((before_head and after_head and before_head != after_head) or app_refreshed)
            job.progress = 1.0
            job.step = f"更新完成（当前版本 v{job.new_version}）"
            job.status = "done"
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.step = "更新失败"
            job.append_log(f"[error] {job.error}")
        finally:
            job.finished_at = time.time()
            with self._lock:
                if self._active_job_id == job.job_id:
                    self._active_job_id = None

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"未找到更新任务: {job_id}")
        return job.as_dict()

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]
        return [j.as_dict() for j in jobs]


UPDATE_MANAGER = UpdateManager()


# ---------------------------------------------------------------------------
# Workspace Storage Inspection & Safe Cleanup
# ---------------------------------------------------------------------------


def _dir_usage(path: Path) -> tuple[int, int, int]:
    """Return ``(size_bytes, file_count, dir_count)`` without following symlinks."""
    if not path.is_dir():
        return 0, 0, 0
    total_bytes = 0
    file_count = 0
    dir_count = 0
    stack: list[Path] = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_file(follow_symlinks=False):
                            file_count += 1
                            total_bytes += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            dir_count += 1
                            stack.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return total_bytes, file_count, dir_count


def _cleanable_logs_usage(logs_dir: Path) -> tuple[int, int]:
    """Measure removable entries inside ``logs/`` (excluding active desktop_app log/pid)."""
    if not logs_dir.is_dir():
        return 0, 0
    removable_bytes = 0
    removable_items = 0
    try:
        with os.scandir(logs_dir) as it:
            for entry in it:
                if entry.name in PROTECTED_LOG_FILES:
                    continue
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_file(follow_symlinks=False):
                        removable_bytes += entry.stat(follow_symlinks=False).st_size
                        removable_items += 1
                    elif entry.is_dir(follow_symlinks=False):
                        sub_b, sub_f, _ = _dir_usage(Path(entry.path))
                        removable_bytes += sub_b
                        removable_items += max(sub_f, 1)
                except OSError:
                    continue
    except OSError:
        pass
    return removable_bytes, removable_items


def inspect_workspace_storage(root_dir: Path | None = None) -> dict[str, Any]:
    """Inspect size & item counts of workspace directories (read-only on exports/models/policies)."""
    root = Path(root_dir).resolve() if root_dir is not None else ROOT_DIR
    specs = (
        ("logs", "运行日志 (logs/)", True),
        ("work", "临时工作区 (work/)", True),
        ("exports", "导出视频与数据包 (exports/)", False),
        ("models", "机器人模型资产 (models/)", False),
        ("policies", "RL 策略权重 (policies/)", False),
    )

    buckets: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    cleanable_bytes = 0

    for key, label, cleanable in specs:
        target = root / key
        exists = target.is_dir()
        size_bytes, file_count, dir_count = _dir_usage(target) if exists else (0, 0, 0)
        total_bytes += size_bytes

        if key == "logs":
            rem_bytes, rem_items = _cleanable_logs_usage(target)
        elif key == "work":
            rem_bytes, rem_items = size_bytes, file_count + dir_count
        else:
            rem_bytes, rem_items = 0, 0

        if cleanable:
            cleanable_bytes += rem_bytes

        buckets[key] = {
            "key": key,
            "label": label,
            "path": str(target),
            "exists": exists,
            "cleanable": cleanable,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "file_count": file_count,
            "dir_count": dir_count,
            "cleanable_bytes": rem_bytes,
            "cleanable_mb": round(rem_bytes / (1024 * 1024), 2),
            "cleanable_items": rem_items,
        }

    return {
        "ok": True,
        "root_dir": str(root),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "cleanable_bytes": cleanable_bytes,
        "cleanable_mb": round(cleanable_bytes / (1024 * 1024), 2),
        "logs_mb": buckets["logs"]["size_mb"],
        "logs_files": buckets["logs"]["file_count"],
        "work_mb": buckets["work"]["size_mb"],
        "work_dirs": buckets["work"]["dir_count"],
        "exports_mb": buckets["exports"]["size_mb"],
        "exports_files": buckets["exports"]["file_count"],
        "models_mb": buckets["models"]["size_mb"],
        "policies_mb": buckets["policies"]["size_mb"],
        "directories": buckets,
    }


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def cleanup_workspace_storage(
    *,
    logs: bool = True,
    work: bool = True,
    pycache: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Safely clean ephemeral ``work/`` items and rotated ``logs/`` (never touches exports/models/policies)."""
    root = Path(root_dir).resolve() if root_dir is not None else ROOT_DIR
    freed_bytes = 0
    removed_files = 0
    removed_dirs = 0
    removed_paths: list[str] = []
    protected_kept: list[str] = []

    if logs:
        logs_dir = root / "logs"
        if logs_dir.is_dir():
            for entry in sorted(logs_dir.iterdir(), key=lambda p: p.name):
                if entry.name in PROTECTED_LOG_FILES:
                    protected_kept.append(f"logs/{entry.name}")
                    continue
                if entry.is_symlink() or not _is_within(entry, logs_dir):
                    continue
                try:
                    if entry.is_file():
                        sz = entry.stat().st_size
                        entry.unlink()
                        freed_bytes += sz
                        removed_files += 1
                        removed_paths.append(f"logs/{entry.name}")
                    elif entry.is_dir():
                        sz, f_cnt, d_cnt = _dir_usage(entry)
                        shutil.rmtree(entry)
                        freed_bytes += sz
                        removed_files += f_cnt
                        removed_dirs += d_cnt + 1
                        removed_paths.append(f"logs/{entry.name}/")
                except OSError:
                    continue

    if work:
        work_dir = root / "work"
        if work_dir.is_dir():
            for entry in sorted(work_dir.iterdir(), key=lambda p: p.name):
                if entry.is_symlink() or not _is_within(entry, work_dir):
                    continue
                try:
                    if entry.is_file():
                        sz = entry.stat().st_size
                        entry.unlink()
                        freed_bytes += sz
                        removed_files += 1
                        removed_paths.append(f"work/{entry.name}")
                    elif entry.is_dir():
                        sz, f_cnt, d_cnt = _dir_usage(entry)
                        shutil.rmtree(entry)
                        freed_bytes += sz
                        removed_files += f_cnt
                        removed_dirs += d_cnt + 1
                        removed_paths.append(f"work/{entry.name}/")
                except OSError:
                    continue

    if pycache:
        for top_name in _PYCACHE_SCAN_DIRS:
            top_dir = root / top_name
            if not top_dir.is_dir():
                continue
            for pc_dir in list(top_dir.rglob("__pycache__")):
                if pc_dir.is_symlink() or not pc_dir.is_dir() or not _is_within(pc_dir, top_dir):
                    continue
                try:
                    sz, f_cnt, d_cnt = _dir_usage(pc_dir)
                    shutil.rmtree(pc_dir)
                    freed_bytes += sz
                    removed_files += f_cnt
                    removed_dirs += d_cnt + 1
                    removed_paths.append(str(pc_dir.relative_to(root)))
                except OSError:
                    continue

    return {
        "ok": True,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "removed_paths": removed_paths[:200],
        "protected_kept": protected_kept,
        "storage": inspect_workspace_storage(root),
    }


__all__ = [
    "PROTECTED_LOG_FILES",
    "UPDATE_MANAGER",
    "UpdateJob",
    "UpdateManager",
    "check_for_updates",
    "cleanup_workspace_storage",
    "inspect_workspace_storage",
    "invalidate_update_cache",
    "resolve_installed_macos_app",
    "should_refresh_macos_app",
    "trigger_relaunch",
]
