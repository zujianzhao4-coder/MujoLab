"""Native desktop entry point: ``MujoLab``.

Starts the FastAPI console on a free localhost port in a daemon thread, waits
for ``/api/health`` to answer, then opens a ``pywebview`` window. Closing the
window stops the hand tracker, the offscreen renderer and every 3D viewer
child process, so no MuJoCo process is left behind.

Run it with the project interpreter (never ``mjpython``: the window itself is
Cocoa through pywebview, while the 3D viewers are spawned as separate
``.venv/bin/mjpython`` processes by the API):

    ./.venv/bin/python -m app.desktop_app

The ``.app`` bundle's executable calls exactly that. All paths come from this
file's location, so the project can live anywhere (including a Chinese path
with spaces) and the bundle can be dragged into /Applications.
"""

from __future__ import annotations

import html
import json
import logging
import logging.handlers
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio.core.config import VENV_PYTHON, ensure_dir  # noqa: E402

WINDOW_TITLE = "MujoLab — MuJoCo Robotics Studio"
WINDOW_SIZE = (1440, 900)
WINDOW_MIN_SIZE = (1024, 700)
WINDOW_BACKGROUND = "#F6F8FB"
PREFERRED_PORT = 8765
HEALTH_TIMEOUT = 45.0
def default_log_dir(root_dir: Path | None = None) -> Path:
    """Resolve runtime log/PID directory without writing inside ``~/Desktop``.

    Priority: ``MUJOLAB_LOG_DIR`` env override -> ``~/Library/Logs/MujoLab`` on
    macOS -> ``<project>/logs`` elsewhere.
    """
    override = (os.environ.get("MUJOLAB_LOG_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "MujoLab"
    return (Path(root_dir).resolve() if root_dir is not None else ROOT_DIR) / "logs"


LOG_DIR = default_log_dir()
LOG_FILE = LOG_DIR / "desktop_app.log"
#: Written by every start so the next launch (or ``app_launcher.c``) can find
#: and stop the previous copy instead of silently reusing its old frontend.
PID_FILE = LOG_DIR / "desktop_app.pid"
LEGACY_PID_FILE = ROOT_DIR / "logs" / "desktop_app.pid"
#: How long a stale copy gets to honour SIGTERM before SIGKILL.
STALE_TERM_TIMEOUT = 3.0

#: argv[0] of a real interpreter (``python``, ``python3.12``, ``mjpython``).
_PYTHON_ARGV0_RE = re.compile(r"^(?:\S*/)?(?:python[\d.]*|mjpython)$")


def _looks_like_desktop_app(command: str) -> bool:
    """True only when ``command`` *is* an interpreter running the module.

    The executable must be the interpreter (argv[0]) and ``-m app.desktop_app``
    must follow it, so ``bash -c '... app.desktop_app ...'``, an editor session
    or a ``grep app.desktop_app`` is never mistaken for a stale app.
    """
    tokens = command.split()
    if not tokens or not _PYTHON_ARGV0_RE.match(tokens[0]):
        return False
    rest = tokens[1:]
    for index, token in enumerate(rest):
        if token == "-m" and index + 1 < len(rest):
            if rest[index + 1].strip("'\"") in ("app.desktop_app", "src.desktop_app"):
                return True
    return False

LOG = logging.getLogger("mujolab.desktop")


def _configure_logging() -> None:
    """Append to ``desktop_app.log`` under :data:`LOG_DIR` with size rotation.

    A bundled app has no attached terminal, so the file is the only place a
    user can see why a start-up failed.
    """
    ensure_dir(LOG_DIR)
    handlers: list[logging.Handler] = [
        logging.handlers.RotatingFileHandler(
            LOG_FILE,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
    ]
    if sys.stderr is not None and sys.stderr.isatty():  # pragma: no cover - terminal only
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    LOG.info("=" * 68)
    LOG.info("MujoLab 启动 | 项目目录 %s", ROOT_DIR)
    LOG.info("解释器 %s | 版本 %s", sys.executable, sys.version.split()[0])


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def find_free_port(preferred: int = PREFERRED_PORT, host: str = "127.0.0.1") -> int:
    """Prefer ``preferred`` (8765) and fall back to an OS-assigned free port."""
    if port_is_free(preferred, host):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


def wait_for_health(port: int, timeout: float = HEALTH_TIMEOUT,
                    host: str = "127.0.0.1") -> dict | None:
    """Poll ``GET /api/health`` until the backend answers JSON or times out."""
    url = f"http://{host}:{port}/api/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(0.25)
    LOG.error("后端健康检查超时（%.0f s）：%s", timeout, url)
    return None


# --------------------------------------------------------------------------
# stale instance takeover
# --------------------------------------------------------------------------
def _pid_alive(pid: int) -> bool:
    """True when ``pid`` exists and we may signal it (EPERM still counts)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def read_pid_file(path: Path | None = None) -> int | None:
    """PID recorded by the previous start, or ``None`` when absent/garbage."""
    target = Path(path) if path is not None else PID_FILE
    try:
        raw = target.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        LOG.warning("读取 %s 失败：%s: %s", target, type(exc).__name__, exc)
        return None
    try:
        pid = int(raw.strip().splitlines()[0].strip())
    except (IndexError, ValueError):
        LOG.warning("%s 内容不是 PID：%r", target, raw[:64])
        return None
    return pid if pid > 0 else None


def write_pid_file(path: Path | None = None, pid: int | None = None) -> int:
    """Record ``pid`` (default: this process) and return it."""
    target = Path(path) if path is not None else PID_FILE
    ensure_dir(target.parent)
    value = int(pid if pid is not None else os.getpid())
    target.write_text(f"{value}\n", encoding="utf-8")
    return value


def remove_pid_file(path: Path | None = None) -> None:
    """Drop the PID file; a missing file is not an error."""
    target = Path(path) if path is not None else PID_FILE
    try:
        target.unlink()
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError as exc:  # pragma: no cover - unusual permissions
        LOG.warning("删除 %s 失败：%s: %s", target, type(exc).__name__, exc)


def _find_lsof() -> str | None:
    for candidate in ("/usr/sbin/lsof", "/usr/bin/lsof"):
        if os.path.exists(candidate):
            return candidate
    return None


def pids_listening_on(port: int) -> list[int]:
    """PIDs holding a TCP LISTEN socket on ``port`` (empty if lsof is absent)."""
    lsof = _find_lsof()
    if lsof is None:  # pragma: no cover - macOS always has it
        return []
    try:
        result = subprocess.run([lsof, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                                capture_output=True, text=True, timeout=8.0)
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
        LOG.warning("lsof 端口探测失败：%s: %s", type(exc).__name__, exc)
        return []
    pids: list[int] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.isdigit() and int(line) not in pids:
            pids.append(int(line))
    return pids


def _process_cwd(pid: int) -> str | None:
    """Working directory of ``pid`` via ``lsof``; ``None`` when unreadable."""
    lsof = _find_lsof()
    if lsof is None:  # pragma: no cover - macOS always has it
        return None
    try:
        result = subprocess.run([lsof, "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
                                capture_output=True, text=True, timeout=8.0)
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None
    for line in result.stdout.splitlines():
        if line.startswith("n") and len(line) > 1:
            return line[1:].strip() or None
    return None


def _ancestor_pids() -> set[int]:
    """PIDs of this process's parents, never eligible for takeover."""
    ancestors: set[int] = set()
    pid = os.getpid()
    for _ in range(64):
        try:
            result = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)],
                                    capture_output=True, text=True, timeout=5.0)
        except (OSError, subprocess.SubprocessError):  # pragma: no cover
            break
        text = result.stdout.strip()
        if not text.isdigit():
            break
        parent = int(text)
        if parent <= 1 or parent in ancestors:
            break
        ancestors.add(parent)
        pid = parent
    return ancestors


def project_desktop_pids() -> list[int]:
    """Other ``python -m app.desktop_app`` processes of **this** project only.

    The match is deliberately strict: a shell whose command line merely mentions
    the module (``bash -c '... app.desktop_app ...'``) is *not* a candidate, so
    a launch from a terminal never kills the terminal it was typed into.
    """
    try:
        result = subprocess.run(["ps", "-axo", "pid=,command="],
                                capture_output=True, text=True, timeout=8.0)
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
        LOG.warning("ps 进程扫描失败：%s: %s", type(exc).__name__, exc)
        return []
    if result.returncode != 0:  # pragma: no cover - ps unavailable
        return []
    root = str(ROOT_DIR)
    self_pid = os.getpid()
    protected = _ancestor_pids()
    pids: list[int] = []
    for line in result.stdout.splitlines():
        head = line.strip().split(None, 1)
        if len(head) != 2:
            continue
        pid_text, command = head
        if not _looks_like_desktop_app(command):
            continue
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid == self_pid or pid in protected or pid in pids:
            continue
        # Same project only: either the root path is on the command line or the
        # process runs from the project directory (the normal launch case).
        if root in command or _process_cwd(pid) == root:
            pids.append(pid)
    return pids


def _wait_for_exit(pids: list[int], timeout: float, interval: float = 0.05) -> None:
    """Block until every pid is gone or ``timeout`` expires."""
    deadline = time.monotonic() + max(0.0, timeout)
    remaining = list(pids)
    while remaining and time.monotonic() < deadline:
        remaining = [pid for pid in remaining if _pid_alive(pid)]
        if not remaining:
            return
        time.sleep(interval)


def _send_signal(pid: int, sig: int) -> bool:
    try:
        os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return True
    except OSError as exc:  # pragma: no cover - permissions
        LOG.warning("向 PID %d 发送信号 %d 失败：%s: %s", pid, sig, type(exc).__name__, exc)
        return False


def _is_under_desktop(path: Path) -> bool:
    """True when ``path`` resolves inside ``~/Desktop`` (avoid touching TCC-protected dirs)."""
    try:
        desktop = (Path.home() / "Desktop").resolve()
        path.resolve().relative_to(desktop)
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def terminate_stale_instances(port: int = PREFERRED_PORT, pid_file: Path | None = None,
                              timeout: float = STALE_TERM_TIMEOUT) -> list[int]:
    """Stop any previous copy that still owns the PID file, the port or the cwd.

    A stale ``app.desktop_app`` keeps both ``127.0.0.1:8765`` and its WKWebView
    window, so double-clicking a rebuilt ``.app`` used to attach to the *old*
    frontend (that is why 15:53 still showed the pre-``互动仿真台`` UI). Every
    start now takes the port over before doing anything else, then records its
    own PID for the next launch (and for ``app/app_launcher.c``).

    Returns the PIDs that were signalled, so a caller/test can log or assert.
    """
    target = Path(pid_file) if pid_file is not None else PID_FILE
    self_pid = os.getpid()
    protected = _ancestor_pids() | {self_pid}
    candidates: list[int] = []

    def _consider(pid: int) -> None:
        if pid > 0 and pid not in protected and pid not in candidates and _pid_alive(pid):
            candidates.append(pid)

    recorded = read_pid_file(target)
    if recorded is not None:
        _consider(recorded)
    if pid_file is None and LEGACY_PID_FILE != target and not _is_under_desktop(ROOT_DIR):
        legacy_recorded = read_pid_file(LEGACY_PID_FILE)
        if legacy_recorded is not None:
            _consider(legacy_recorded)
    for pid in pids_listening_on(port):
        _consider(pid)
    for pid in project_desktop_pids():
        _consider(pid)

    if candidates:
        LOG.warning("发现旧版 desktop_app 残留进程 %s，开始接管端口 %d", candidates, port)
        for pid in candidates:
            _send_signal(pid, signal.SIGTERM)
        _wait_for_exit(candidates, timeout)
        stubborn = [pid for pid in candidates if _pid_alive(pid)]
        for pid in stubborn:
            LOG.warning("PID %d 未在 %.1fs 内响应 SIGTERM，发送 SIGKILL", pid, timeout)
            _send_signal(pid, signal.SIGKILL)
        if stubborn:
            _wait_for_exit(stubborn, 1.0)
        left = [pid for pid in candidates if _pid_alive(pid)]
        if left:  # pragma: no cover - only a wedged kernel state
            LOG.error("以下旧进程仍存活，端口可能被占用：%s", left)
    else:
        LOG.info("未发现旧版 desktop_app 残留进程（端口 %d 可用）", port)

    write_pid_file(target, self_pid)
    LOG.info("已记录当前进程 PID %d 到 %s", self_pid, target)
    return candidates


def clear_webkit_cache() -> bool:
    """Best-effort purge of WKWebView's caches before the window opens.

    The server already answers ``no-store`` and stamps ``?v=`` on every asset,
    so this is belt-and-braces for the in-memory/disk copies WKWebView keeps
    across launches. Every step is guarded: on a headless box, a missing pyobjc
    or a test run this simply returns ``False`` and nothing else changes.
    """
    cleared = False
    try:
        from Foundation import NSURLCache, NSDate, NSDefaultRunLoopMode, NSRunLoop
    except Exception as exc:
        LOG.info("跳过 WKWebView 缓存清理（pyobjc Foundation 不可用：%s）", exc)
        return False
    try:
        NSURLCache.sharedURLCache().removeAllCachedResponses()
        cleared = True
    except Exception as exc:  # pragma: no cover - defensive
        LOG.info("NSURLCache 清理失败：%s: %s", type(exc).__name__, exc)
    try:
        import WebKit

        store = WebKit.WKWebsiteDataStore.defaultDataStore()
        types = [WebKit.WKWebsiteDataTypeDiskCache, WebKit.WKWebsiteDataTypeMemoryCache,
                 WebKit.WKWebsiteDataTypeFetchCache, WebKit.WKWebsiteDataTypeServiceWorkerRegistrations]
        done: list[bool] = []

        def _finished() -> None:  # called on the main run loop
            done.append(True)

        # pyobjc exposes the ObjC selector
        # removeDataOfTypes:modifiedSince:completionHandler: under this name;
        # an older pyobjc spells it removeDataOfTypes_forDataRecords... .
        if hasattr(store, "removeDataOfTypes_modifiedSince_completionHandler_"):
            store.removeDataOfTypes_modifiedSince_completionHandler_(types, NSDate.distantPast(), _finished)
        elif hasattr(store, "removeDataOfTypes_forDataRecords_completionHandler_"):
            store.removeDataOfTypes_forDataRecords_completionHandler_(types, [], _finished)
        else:  # pragma: no cover - very old pyobjc
            LOG.info("WKWebsiteDataStore 无可用清理方法（pyobjc 版本过旧）")
            return cleared
        # WKWebsiteDataStore is async; spin the main run loop briefly so the
        # deletion really happens before the first request is made.
        deadline = time.monotonic() + 2.0
        while not done and time.monotonic() < deadline:
            NSRunLoop.currentRunLoop().runMode_beforeDate_(
                NSDefaultRunLoopMode, NSDate.dateWithTimeIntervalSinceNow_(0.05))
        cleared = cleared or bool(done)
        LOG.info("WKWebsiteDataStore 缓存清理%s", "完成" if done else "超时（继续启动）")
    except Exception as exc:
        LOG.info("WKWebsiteDataStore 清理跳过：%s: %s", type(exc).__name__, exc)
    return cleared


class DesktopServer:
    """Uvicorn in a daemon thread, with a deterministic shutdown path."""

    def __init__(self, port: int, host: str = "127.0.0.1") -> None:
        self.port = port
        self.host = host
        self._server: object | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import uvicorn

        from studio.api.server import app

        config = uvicorn.Config(app, host=self.host, port=self.port, log_level="info",
                                access_log=False, log_config=None)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="uvicorn", daemon=True)
        self._thread.start()
        LOG.info("后端启动于 http://%s:%d", self.host, self.port)

    def stop(self, join_timeout: float = 8.0) -> None:
        server = self._server
        if server is not None:
            setattr(server, "should_exit", True)
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
            if self._thread.is_alive():  # pragma: no cover - stuck in a request
                LOG.warning("后端线程未在 %.0fs 内退出，交由进程退出回收", join_timeout)
            self._thread = None
        self._server = None


def prepare_camera_permission() -> dict:
    """Request the macOS camera TCC permission **on the main thread**.

    ``AVCaptureDevice.requestAccessForMediaType:completionHandler:`` must run on
    the main thread with a spun run loop; from a worker thread macOS never
    answers and OpenCV prints ``can not spin main run loop from other thread``
    (the error that used to fill ``logs/desktop_app.log``). Once the status is
    decided, ``OPENCV_AVFOUNDATION_SKIP_AUTH=1`` stops the capture thread from
    asking again.
    """
    try:
        from studio.teleop.hand_tracker import (
            ensure_skip_auth_env,
            get_camera_auth_status,
            list_cameras,
            request_camera_access,
        )
    except Exception as exc:  # pragma: no cover - import guard
        LOG.warning("摄像头模块不可用：%s: %s", type(exc).__name__, exc)
        return {"available": False, "reason": str(exc)}

    auth = get_camera_auth_status()
    LOG.info("摄像头权限状态：%s（%s）", auth.get("name"), auth.get("label_zh"))
    if auth.get("not_determined"):
        LOG.info("摄像头权限尚未决定，正在主线程请求系统授权…")
        auth = request_camera_access(timeout=8.0)
        LOG.info("摄像头授权结果：status=%s granted=%s reason=%s",
                 auth.get("status"), auth.get("granted"), auth.get("reason"))
    else:
        ensure_skip_auth_env(auth)
    devices = list_cameras()
    for device in devices:
        LOG.info("摄像头 #%d %s | %s | %s", device.index, device.name, device.kind,
                 device.device_type)
    auto = [d.index for d in devices if d.kind in ("builtin", "external")]
    LOG.info("默认可自动使用的摄像头索引：%s（iPhone 连续互通相机不会自动打开）", auto)
    return {"available": bool(devices), "auth": auth,
            "devices": [d.as_dict() for d in devices], "auto_candidates": auto}


def _shutdown_everything(server: DesktopServer) -> None:
    """Window closed: stop tracker / renderer, viewers, then the API thread."""
    LOG.info("窗口关闭，开始清理后台资源")
    try:
        from studio.api.state import STATE

        STATE.close()
        LOG.info("手部追踪与渲染线程已停止")
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("停止后台状态失败: %s: %s", type(exc).__name__, exc)
    server.stop()
    try:
        from studio.agent.mcp_server import unregister_live_server

        unregister_live_server()
    except Exception:
        pass
    remove_pid_file()
    LOG.info("后台服务已停止，进程退出")


def _report_fatal(message: str) -> None:  # pragma: no cover - needs a display
    """Show a blocking dialog so a Finder launch is never a silent failure."""
    LOG.error("%s", message)
    try:
        import webview

        safe_msg = html.escape(str(message))
        safe_log = html.escape(str(LOG_FILE))
        webview.create_window("MujoLab · 启动失败",
                              html=f"<body style='background:{WINDOW_BACKGROUND};color:#0F172A;"
                                   f"font:14px -apple-system;padding:28px;line-height:1.7'>"
                                   f"<h2 style='color:#2563EB'>启动失败</h2><pre style='white-space:"
                                   f"pre-wrap'>{safe_msg}</pre>"
                                   f"<p style='color:#475569'>完整日志：{safe_log}</p></body>",
                              width=720, height=420)
        webview.start()
    except Exception:  # pragma: no cover - last resort
        pass


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    if not VENV_PYTHON.exists():
        bootstrap = ROOT_DIR / "scripts" / "bootstrap.py"
        if bootstrap.is_file():
            LOG.warning("未找到 %s，正在启动首次本地环境引导页 %s", VENV_PYTHON, bootstrap)
            subprocess.Popen(
                [sys.executable, str(bootstrap), "--serve-setup", "--open-browser"],
                cwd=str(ROOT_DIR),
                start_new_session=True,
                close_fds=True,
            )
            return 0
        _report_fatal(f"未找到项目虚拟环境解释器：{VENV_PYTHON}\n"
                      f"请先在项目目录执行 python3 scripts/bootstrap.py --serve-setup --open-browser 完成部署。")
        return 1

    # A bundled app inherits a minimal PATH and a dict-less locale; give child
    # viewers a usable environment regardless of how the app was launched.
    if sys.platform == "darwin":
        default_mpl_dir = Path.home() / "Library" / "Caches" / "MujoLab" / "matplotlib"
    else:
        default_mpl_dir = Path("/tmp") / "mujolab-matplotlib"
    os.environ.setdefault("MPLCONFIGDIR", str(default_mpl_dir))
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    path_entries = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    current = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    os.environ["PATH"] = os.pathsep.join(dict.fromkeys([*current, *path_entries]))

    # Take the port over before anything else: a stale copy keeps both 8765 and
    # its WKWebView window, so the new build would otherwise never be shown.
    try:
        terminate_stale_instances()
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("清理旧进程失败（继续启动）：%s: %s", type(exc).__name__, exc)

    port = find_free_port()
    server = DesktopServer(port)
    try:
        server.start()
    except Exception as exc:  # pragma: no cover - port race
        remove_pid_file()
        _report_fatal(f"后端服务启动失败：{type(exc).__name__}: {exc}")
        return 1

    try:
        from studio.agent.mcp_server import register_live_server

        register_live_server("127.0.0.1", port)
    except Exception:
        pass

    import atexit

    shutdown_done = threading.Event()

    def _safe_shutdown() -> None:
        if not shutdown_done.is_set():
            shutdown_done.set()
            _shutdown_everything(server)

    atexit.register(_safe_shutdown)

    def _on_signal(_signum: int, _frame: Any) -> None:
        _safe_shutdown()
        raise SystemExit(0)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _on_signal)
        except Exception:
            pass

    health = wait_for_health(port)
    if health is None:
        _safe_shutdown()
        _report_fatal(f"后端在 {HEALTH_TIMEOUT:.0f} 秒内未就绪（端口 {port}）。\n"
                      f"请查看日志：{LOG_FILE}")
        return 1
    LOG.info("后端就绪：模型 %s 个 | Mujoco %s | MediaPipe %s | solutions=%s",
             health.get("model_count"), health.get("details", {}).get("mujoco"),
             health.get("details", {}).get("mediapipe"),
             health.get("details", {}).get("mediapipe_solutions"))

    # macOS TCC: the camera prompt has to be answered on this (main) thread
    # before pywebview spins its own Cocoa loop, otherwise the capture thread
    # can never get a usable frame.
    camera = prepare_camera_permission()
    if not camera.get("available"):
        LOG.warning("未发现可用摄像头，手部追踪将使用模拟手势模式")

    # WKWebView keeps its own disk/memory cache across launches; purge it so a
    # rebuilt frontend can never be shadowed by the previous copy.
    try:
        clear_webkit_cache()
    except Exception as exc:  # pragma: no cover - defensive
        LOG.info("WKWebView 缓存清理异常（忽略）：%s: %s", type(exc).__name__, exc)

    # A per-launch query string defeats any cache layer that ignores headers.
    url = f"http://127.0.0.1:{port}/?v={int(time.time())}"
    try:
        import webview

        window = webview.create_window(
            WINDOW_TITLE,
            url,
            width=WINDOW_SIZE[0],
            height=WINDOW_SIZE[1],
            min_size=WINDOW_MIN_SIZE,
            background_color=WINDOW_BACKGROUND,
            text_select=True,
        )
        window.events.closed += _safe_shutdown
        LOG.info("打开原生窗口 %s", WINDOW_TITLE)
        webview.start(debug=False)
    except Exception as exc:  # pragma: no cover - needs a display
        LOG.exception("pywebview 启动失败，回退到浏览器")
        try:
            import webbrowser

            webbrowser.open(url)
        except Exception:
            pass
        _report_fatal(f"原生窗口不可用：{type(exc).__name__}: {exc}\n"
                      f"已尝试用浏览器打开 {url}")
        _safe_shutdown()
        return 1

    _safe_shutdown()
    LOG.info("窗口已关闭")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
