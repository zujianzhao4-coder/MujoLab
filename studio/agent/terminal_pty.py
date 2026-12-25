"""IDE-grade multi-tab PTY terminal backend for MujoLab.

Provides cross-platform PTY session management:
  - POSIX (macOS / Linux): stdlib ``pty.openpty()`` + ``fcntl.ioctl(TIOCSWINSZ)`` +
    ``subprocess.Popen(..., start_new_session=True, close_fds=True)`` with process-group
    cleanup (``SIGHUP`` / ``SIGTERM`` -> ``SIGKILL``).
  - Windows: optional ``pywinpty`` (``winpty.PtyProcess``), returning a clear
    ``pip install mujolab[terminal]`` hint when unavailable.

Supports thread-safe 64 KB scrollback ring buffer replay, multi-subscriber streaming
queues, resize, session cap (``max_sessions = 8``), and 4 built-in IDE presets:
  1. ``shell``: Interactive user shell with ``.venv/bin`` on ``PATH``, ``VIRTUAL_ENV``,
     ``TERM=xterm-256color``, ``COLORTERM=truecolor``, and ``MUJOLAB_STUDIO_URL``.
  2. ``agent_tui``: Auto-detected interactive CLI agents (``claude``, ``agy``, ``codex``,
     ``gemini``, ``opencode``).
  3. ``ssh_compute``: Saved SSH targets from ``ComputeRegistry`` (strictly validated
     ``ssh`` argv, never ``shell=True``).
  4. ``custom``: Validated custom argv list (or ``shell`` with an optional initial command).
"""

from __future__ import annotations

import errno
import importlib.util
import os
import queue
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from pathlib import Path
from typing import Any

from studio.agent.cli_bridge import _EXTRA_BIN_DIRS
from studio.agent.mcp_server import discover_live_studio_url
from studio.core.config import ROOT_DIR, venv_bin_dir
from studio.rl.compute import (
    ComputeRegistry,
    ComputeTargetConfig,
    ComputeTargetNotFoundError,
    validate_extra_env,
    validate_identity_file,
    validate_ssh_host,
    validate_ssh_port,
    validate_ssh_user,
    validate_target_id,
)

if os.name != "nt":  # pragma: no branch - platform conditional
    import fcntl
    import pty
    import select
    import struct
    import termios

DEFAULT_COLS = 120
DEFAULT_ROWS = 28
MIN_COLS = 20
MAX_COLS = 500
MIN_ROWS = 5
MAX_ROWS = 200
DEFAULT_SCROLLBACK_BYTES = 64 * 1024
DEFAULT_MAX_SESSIONS = 8
SUBSCRIBER_QUEUE_MAXSIZE = 256
WINPTY_INSTALL_HINT = "Windows PTY 终端需要 pywinpty，请先安装: pip install mujolab[terminal]"

AGENT_TUI_SPECS: tuple[tuple[str, str, str], ...] = (
    ("claude", "Claude Code", "在内置终端启动交互式 Claude Code TUI"),
    ("agy", "Antigravity (agy)", "在内置终端启动交互式 Antigravity CLI TUI"),
    ("codex", "Codex CLI", "在内置终端启动交互式 OpenAI Codex CLI TUI"),
    ("gemini", "Gemini CLI", "在内置终端启动交互式 Google Gemini CLI TUI"),
    ("opencode", "OpenCode", "在内置终端启动交互式 OpenCode TUI"),
)


class TerminalError(RuntimeError):
    """Base error for PTY terminal operations."""


class TerminalUnsupportedError(TerminalError):
    """Raised when the current OS lacks a usable PTY backend."""


class TerminalLimitError(TerminalError):
    """Raised when the maximum number of concurrent PTY sessions is reached."""


def is_pty_supported() -> bool:
    """Return True if a PTY backend is available on the current platform."""
    if os.name != "nt":
        return True
    try:
        return importlib.util.find_spec("winpty") is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def clamp_terminal_size(cols: Any, rows: Any) -> tuple[int, int]:
    """Validate and clamp terminal dimensions to safe bounds."""
    if isinstance(cols, bool) or isinstance(rows, bool):
        raise ValueError("cols 和 rows 必须为整数")
    try:
        c = int(cols)
        r = int(rows)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"非法的终端尺寸: cols={cols!r}, rows={rows!r}") from exc
    return max(MIN_COLS, min(c, MAX_COLS)), max(MIN_ROWS, min(r, MAX_ROWS))


def _validate_loopback_url(url: str | None) -> str:
    if not url:
        return ""
    parsed = urllib.parse.urlsplit(str(url).strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in ("127.0.0.1", "localhost", "::1"):
        return ""
    netloc = f"[{host}]" if ":" in host else host
    return f"http://{netloc}:{parsed.port}" if parsed.port else f"http://{netloc}"


def _augmented_path_with_venv(root_dir: Path = ROOT_DIR) -> str:
    entries: list[str] = []
    vbin = venv_bin_dir(root_dir)
    if vbin.is_dir():
        entries.append(str(vbin))
    entries.extend(p for p in os.environ.get("PATH", "").split(os.pathsep) if p)
    for d in _EXTRA_BIN_DIRS:
        if d.is_dir():
            entries.append(str(d))
    return os.pathsep.join(dict.fromkeys(entries))


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def find_terminal_binary(binary_name: str, *, root_dir: Path = ROOT_DIR) -> str | None:
    """Locate an executable on PATH, ``.venv/bin``, and common CLI install dirs."""
    clean = str(binary_name or "").strip()
    if not clean or "\x00" in clean:
        return None
    found = shutil.which(clean, path=_augmented_path_with_venv(root_dir))
    if not found:
        return None
    resolved = Path(found)
    if _is_executable_file(resolved):
        return str(resolved)
    return None


def _resolve_default_shell() -> list[str]:
    if os.name == "nt":
        for cand in ("pwsh.exe", "powershell.exe", "cmd.exe"):
            exe = shutil.which(cand)
            if exe:
                return [exe]
        return ["cmd.exe"]

    env_shell = str(os.environ.get("SHELL") or "").strip()
    if env_shell and "\x00" not in env_shell and _is_executable_file(Path(env_shell)):
        return [env_shell]
    for cand in ("/bin/zsh", "/bin/bash", "/bin/sh"):
        if _is_executable_file(Path(cand)):
            return [cand]
    found = shutil.which("sh")
    if found:
        return [found]
    raise TerminalError("未找到可用的交互式 Shell")


def build_terminal_env(
    *,
    root_dir: Path = ROOT_DIR,
    studio_url: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct the child environment for a MujoLab IDE terminal session."""
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env["PATH"] = _augmented_path_with_venv(root_dir)
    venv_dir = root_dir / ".venv"
    if venv_dir.is_dir():
        env["VIRTUAL_ENV"] = str(venv_dir)
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    env.setdefault("LANG", "en_US.UTF-8")

    live_url = _validate_loopback_url(studio_url) or _validate_loopback_url(discover_live_studio_url())
    if live_url:
        env["MUJOLAB_STUDIO_URL"] = live_url

    if extra_env:
        env.update(validate_extra_env(extra_env))
    return env


def validate_cwd(cwd: str | Path | None, *, default_dir: Path = ROOT_DIR) -> Path:
    """Validate that the requested working directory exists and is a directory."""
    if cwd is None or str(cwd).strip() == "":
        return default_dir.resolve()
    raw = str(cwd).strip()
    if "\x00" in raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError("cwd 包含非法控制字符")
    resolved = Path(raw).expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"工作目录不存在或不是目录: {raw}")
    return resolved


def validate_custom_command(command: Any, *, root_dir: Path = ROOT_DIR) -> list[str]:
    """Strictly validate a custom argv list (never accepting a raw shell string)."""
    if not isinstance(command, (list, tuple)) or not command:
        raise ValueError("custom 预设必须提供非空的 command 字符串参数数组（禁止 shell 字符串）")
    argv: list[str] = []
    for item in command:
        if not isinstance(item, str):
            raise ValueError("command 数组元素必须全部为字符串")
        if "\x00" in item:
            raise ValueError("command 参数禁止包含 NUL 字节")
        argv.append(item)

    exe_raw = argv[0].strip()
    if not exe_raw or exe_raw.startswith("-"):
        raise ValueError(f"非法的可执行程序名: {argv[0]!r}")

    exe_path = Path(exe_raw).expanduser()
    if os.sep in exe_raw or (os.altsep and os.altsep in exe_raw):
        if not _is_executable_file(exe_path):
            raise ValueError(f"可执行文件不存在或无执行权限: {exe_raw}")
        resolved_exe = str(exe_path.resolve())
    else:
        found = find_terminal_binary(exe_raw, root_dir=root_dir)
        if not found:
            raise ValueError(f"未在 PATH 中找到可执行命令: {exe_raw}")
        resolved_exe = found
    return [resolved_exe, *argv[1:]]


def validate_initial_command(initial_command: Any) -> str:
    """Validate an optional initial line written into a newly spawned shell."""
    if initial_command is None:
        return ""
    if not isinstance(initial_command, str):
        raise ValueError("initial_command 必须为字符串")
    if "\x00" in initial_command:
        raise ValueError("initial_command 禁止包含 NUL 字节")
    if len(initial_command) > 4096:
        raise ValueError("initial_command 长度超过 4096 字符限制")
    return initial_command


def _resolve_compute_registry(compute_registry: Any | None = None) -> Any:
    if compute_registry is not None:
        return compute_registry
    from studio.rl import compute as compute_mod  # noqa: PLC0415

    singleton = getattr(compute_mod, "COMPUTE_REGISTRY", None)
    if singleton is not None:
        return singleton
    return ComputeRegistry()


def build_ssh_argv(target: ComputeTargetConfig, *, root_dir: Path = ROOT_DIR) -> list[str]:
    """Build a strictly validated interactive ``ssh`` argv list for an SSH compute target."""
    if str(target.kind or "").strip().lower() != "ssh":
        raise ValueError(f"算力目标 {target.id!r} 不是 SSH 类型 (kind={target.kind!r})")
    if not target.enabled:
        raise ValueError(f"SSH 算力目标已禁用: {target.id}")

    validate_target_id(target.id)
    host = validate_ssh_host(target.host)
    user = validate_ssh_user(target.user, required=True)
    port = validate_ssh_port(target.port)
    identity_file = validate_identity_file(target.identity_file)

    ssh_bin = find_terminal_binary("ssh", root_dir=root_dir)
    if not ssh_bin:
        raise TerminalError("未找到本机 ssh 客户端")

    argv = [ssh_bin, "-p", str(port)]
    if identity_file:
        argv.extend(["-i", os.path.expanduser(identity_file)])
    argv.extend(["--", f"{user}@{host}"])
    return argv


class TerminalSession:
    """A live interactive PTY session with thread-safe scrollback & subscriber fan-out."""

    def __init__(
        self,
        *,
        session_id: str,
        preset: str,
        title: str,
        argv: list[str],
        cwd: Path,
        env: dict[str, str],
        cols: int = DEFAULT_COLS,
        rows: int = DEFAULT_ROWS,
        scrollback_bytes: int = DEFAULT_SCROLLBACK_BYTES,
    ) -> None:
        self.session_id = session_id
        self.preset = preset
        self.title = title
        self.argv = list(argv)
        self.cwd = Path(cwd)
        self._env = dict(env)
        self.cols, self.rows = clamp_terminal_size(cols, rows)
        self._scrollback_max = max(4096, int(scrollback_bytes))

        self.created_at = time.time()
        self.last_activity_at = self.created_at
        self.pid: int | None = None
        self.exit_code: int | None = None

        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._exited = False
        self._closed = False

        self._scrollback: deque[bytes] = deque()
        self._scrollback_size = 0
        self._subscribers: set[queue.Queue[bytes | None]] = set()

        # POSIX backend state
        self._master_fd: int | None = None
        self._proc: subprocess.Popen[Any] | None = None
        # Windows pywinpty backend state
        self._win_proc: Any = None
        self._reader_thread: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        with self._lock:
            if self._exited or self._closed:
                return False
            if self._proc is not None:
                return self._proc.poll() is None
            if self._win_proc is not None:
                try:
                    return bool(self._win_proc.isalive())
                except Exception:
                    return False
            return False

    def start(self) -> None:
        """Spawn the child process attached to a real PTY and begin streaming output."""
        if os.name == "nt":
            self._start_windows()
        else:
            self._start_posix()

    def _start_posix(self) -> None:
        master_fd, slave_fd = pty.openpty()
        try:
            self._apply_posix_winsize(master_fd, self.cols, self.rows)

            def _attach_ctty() -> None:
                try:
                    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
                except OSError:
                    pass

            proc = subprocess.Popen(
                self.argv,
                cwd=str(self.cwd),
                env=self._env,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                start_new_session=True,
                close_fds=True,
                preexec_fn=_attach_ctty,
            )
        except Exception:
            try:
                os.close(slave_fd)
            except OSError:
                pass
            try:
                os.close(master_fd)
            except OSError:
                pass
            raise

        # Critical: parent must close slave_fd so master_fd observes EOF/EIO on child exit.
        try:
            os.close(slave_fd)
        except OSError:
            pass

        with self._lock:
            self._master_fd = master_fd
            self._proc = proc
            self.pid = proc.pid

        self._reader_thread = threading.Thread(
            target=self._posix_reader_loop,
            name=f"pty-reader-{self.session_id}",
            daemon=True,
        )
        self._reader_thread.start()

    def _start_windows(self) -> None:
        try:
            from winpty import PtyProcess  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TerminalUnsupportedError(WINPTY_INSTALL_HINT) from exc

        win_proc = PtyProcess.spawn(
            self.argv,
            cwd=str(self.cwd),
            env=self._env,
            dimensions=(self.rows, self.cols),
        )
        with self._lock:
            self._win_proc = win_proc
            self.pid = getattr(win_proc, "pid", None)

        self._reader_thread = threading.Thread(
            target=self._windows_reader_loop,
            name=f"winpty-reader-{self.session_id}",
            daemon=True,
        )
        self._reader_thread.start()

    @staticmethod
    def _apply_posix_winsize(fd: int, cols: int, rows: int) -> None:
        winsize = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(fd, termios.TIOCSWINSZ, winsize)

    def _append_and_broadcast(self, chunk: bytes) -> None:
        if not chunk:
            return
        now = time.time()
        with self._lock:
            self.last_activity_at = now
            if len(chunk) >= self._scrollback_max:
                self._scrollback.clear()
                trimmed = chunk[-self._scrollback_max :]
                self._scrollback.append(trimmed)
                self._scrollback_size = len(trimmed)
            else:
                self._scrollback.append(chunk)
                self._scrollback_size += len(chunk)
                while self._scrollback_size > self._scrollback_max and self._scrollback:
                    overflow = self._scrollback_size - self._scrollback_max
                    oldest = self._scrollback[0]
                    if len(oldest) <= overflow:
                        self._scrollback.popleft()
                        self._scrollback_size -= len(oldest)
                    else:
                        self._scrollback[0] = oldest[overflow:]
                        self._scrollback_size -= overflow
            subscribers = list(self._subscribers)

        for sub_q in subscribers:
            self._enqueue_subscriber(sub_q, chunk)

    @staticmethod
    def _enqueue_subscriber(sub_q: queue.Queue[bytes | None], item: bytes | None) -> None:
        try:
            sub_q.put_nowait(item)
            return
        except queue.Full:
            pass
        # Drop oldest chunk if a slow consumer fell behind, preserving EOF sentinel.
        try:
            sub_q.get_nowait()
        except queue.Empty:
            pass
        try:
            sub_q.put_nowait(item)
        except queue.Full:
            pass

    def _mark_exited(self, exit_code: int | None) -> None:
        with self._lock:
            if self._exited:
                if self.exit_code is None and exit_code is not None:
                    self.exit_code = exit_code
                return
            self._exited = True
            self.exit_code = exit_code
            self.last_activity_at = time.time()
            subscribers = list(self._subscribers)

        for sub_q in subscribers:
            self._enqueue_subscriber(sub_q, None)

    def _posix_reader_loop(self) -> None:
        exit_code: int | None = None
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    fd = self._master_fd
                    proc = self._proc
                if fd is None:
                    break
                try:
                    readable, _, _ = select.select([fd], [], [], 0.15)
                except (OSError, ValueError):
                    break
                if readable:
                    try:
                        chunk = os.read(fd, 4096)
                    except OSError as exc:
                        if exc.errno in (errno.EIO, errno.EBADF):
                            break
                        if exc.errno in (errno.EINTR, errno.EAGAIN):
                            continue
                        break
                    if not chunk:
                        break
                    self._append_and_broadcast(chunk)
                    continue

                if proc is not None and proc.poll() is not None:
                    # Drain any last bytes flushed right before child exit.
                    try:
                        tail_ready, _, _ = select.select([fd], [], [], 0.02)
                        if tail_ready:
                            tail = os.read(fd, 4096)
                            if tail:
                                self._append_and_broadcast(tail)
                                continue
                    except (OSError, ValueError):
                        pass
                    break
        finally:
            with self._lock:
                proc = self._proc
            if proc is not None:
                exit_code = proc.poll()
                if exit_code is None and not self._stop_event.is_set():
                    try:
                        exit_code = proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        exit_code = proc.poll()
            self._close_master_fd()
            self._mark_exited(exit_code)

    def _windows_reader_loop(self) -> None:
        exit_code: int | None = None
        try:
            while not self._stop_event.is_set():
                win_proc = self._win_proc
                if win_proc is None:
                    break
                try:
                    data = win_proc.read(4096)
                except EOFError:
                    break
                except Exception:
                    if not win_proc.isalive():
                        break
                    time.sleep(0.05)
                    continue
                if not data:
                    if not win_proc.isalive():
                        break
                    continue
                chunk = data.encode("utf-8", errors="replace") if isinstance(data, str) else bytes(data)
                self._append_and_broadcast(chunk)
        finally:
            win_proc = self._win_proc
            if win_proc is not None:
                exit_code = getattr(win_proc, "exitstatus", None)
            self._mark_exited(exit_code)

    def _close_master_fd(self) -> None:
        with self._lock:
            fd = self._master_fd
            self._master_fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def get_scrollback(self) -> bytes:
        """Return a snapshot of the recent scrollback ring buffer (up to 64 KB)."""
        with self._lock:
            return b"".join(self._scrollback)

    def subscribe(self) -> queue.Queue[bytes | None]:
        """Register and return a live output queue (receives ``None`` on EOF)."""
        sub_q: queue.Queue[bytes | None] = queue.Queue(maxsize=SUBSCRIBER_QUEUE_MAXSIZE)
        with self._lock:
            self._subscribers.add(sub_q)
            exited = self._exited
        if exited:
            self._enqueue_subscriber(sub_q, None)
        return sub_q

    def subscribe_with_replay(self) -> tuple[bytes, queue.Queue[bytes | None]]:
        """Atomically snapshot scrollback and subscribe so zero bytes are lost or duplicated."""
        sub_q: queue.Queue[bytes | None] = queue.Queue(maxsize=SUBSCRIBER_QUEUE_MAXSIZE)
        with self._lock:
            snapshot = b"".join(self._scrollback)
            self._subscribers.add(sub_q)
            exited = self._exited
        if exited:
            self._enqueue_subscriber(sub_q, None)
        return snapshot, sub_q

    def unsubscribe(self, sub_q: queue.Queue[bytes | None]) -> None:
        """Unregister a subscriber queue (idempotent)."""
        with self._lock:
            self._subscribers.discard(sub_q)

    def write(self, data: bytes | str) -> int:
        """Write raw bytes (or UTF-8 string) into the PTY master."""
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        if not raw:
            return 0
        if not self.alive:
            raise TerminalError(f"终端会话已结束: {self.session_id}")

        with self._write_lock:
            if os.name == "nt":
                win_proc = self._win_proc
                if win_proc is None:
                    raise TerminalError(f"终端会话未启动: {self.session_id}")
                win_proc.write(raw.decode("utf-8", errors="replace"))
                with self._lock:
                    self.last_activity_at = time.time()
                return len(raw)

            with self._lock:
                fd = self._master_fd
            if fd is None:
                raise TerminalError(f"终端 PTY 已关闭: {self.session_id}")
            view = memoryview(raw)
            total = 0
            while total < len(raw):
                try:
                    written = os.write(fd, view[total:])
                except InterruptedError:
                    continue
                except BlockingIOError:
                    time.sleep(0.005)
                    continue
                except OSError as exc:
                    raise TerminalError(f"写入终端失败: {exc}") from exc
                if written <= 0:
                    break
                total += written
            with self._lock:
                self.last_activity_at = time.time()
            return total

    def resize(self, cols: int, rows: int) -> tuple[int, int]:
        """Resize the PTY window and notify the foreground process group."""
        c, r = clamp_terminal_size(cols, rows)
        with self._lock:
            self.cols = c
            self.rows = r
            if self._exited or self._closed:
                return c, r
            fd = self._master_fd
            proc = self._proc
            win_proc = self._win_proc

        if os.name == "nt":
            if win_proc is not None:
                try:
                    win_proc.setwinsize(r, c)
                except Exception:
                    pass
            return c, r

        if fd is not None:
            try:
                self._apply_posix_winsize(fd, c, r)
            except OSError:
                pass
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGWINCH)
                except OSError:
                    pass
        return c, r

    def terminate(self, *, grace_timeout: float = 1.0) -> int | None:
        """Cleanly terminate the PTY child process group (SIGHUP/SIGTERM -> SIGKILL)."""
        self._stop_event.set()
        with self._lock:
            self._closed = True
            proc = self._proc
            win_proc = self._win_proc

        exit_code: int | None = None
        if os.name == "nt":
            if win_proc is not None:
                try:
                    if win_proc.isalive():
                        win_proc.terminate(force=True)
                except Exception:
                    pass
                exit_code = getattr(win_proc, "exitstatus", None)
        elif proc is not None:
            if proc.poll() is None:
                # Interactive shells ignore SIGTERM and exit immediately on SIGHUP;
                # non-shell commands handle SIGTERM. Send both to the process group.
                for sig in (signal.SIGHUP, signal.SIGTERM):
                    try:
                        os.killpg(proc.pid, sig)
                    except ProcessLookupError:
                        break
                    except PermissionError:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=max(0.1, float(grace_timeout)))
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except OSError:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
            exit_code = proc.poll()

        reader = self._reader_thread
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=1.0)

        self._close_master_fd()
        self._mark_exited(exit_code)
        return self.exit_code

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "preset": self.preset,
                "title": self.title,
                "argv": list(self.argv),
                "cwd": str(self.cwd),
                "cols": int(self.cols),
                "rows": int(self.rows),
                "pid": self.pid,
                "alive": self.alive,
                "exit_code": self.exit_code,
                "created_at": float(self.created_at),
                "last_activity_at": float(self.last_activity_at),
            }


class TerminalManager:
    """Thread-safe manager for multi-tab PTY sessions with preset resolution."""

    def __init__(
        self,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        scrollback_bytes: int = DEFAULT_SCROLLBACK_BYTES,
        root_dir: Path | None = None,
    ) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.scrollback_bytes = max(4096, int(scrollback_bytes))
        self.root_dir = Path(root_dir).resolve() if root_dir is not None else ROOT_DIR
        self._lock = threading.RLock()
        self._sessions: dict[str, TerminalSession] = {}

    @staticmethod
    def pty_supported() -> bool:
        return is_pty_supported()

    def list_presets(
        self,
        studio_url: str | None = None,
        *,
        compute_registry: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Return all available built-in IDE terminal presets."""
        live_url = _validate_loopback_url(studio_url) or _validate_loopback_url(discover_live_studio_url())
        presets: list[dict[str, Any]] = []

        # 1. Interactive local shell
        shell_argv = _resolve_default_shell()
        presets.append(
            {
                "id": "shell",
                "category": "shell",
                "title": "本地终端 (Shell)",
                "description": "交互式 Shell（已激活 .venv 并导出 MUJOLAB_STUDIO_URL）",
                "available": True,
                "command": shell_argv,
                "cwd": str(self.root_dir),
                "studio_url": live_url or None,
            }
        )

        # 2. Auto-detected interactive CLI Agent TUIs
        for agent_id, label, desc in AGENT_TUI_SPECS:
            binary = find_terminal_binary(agent_id, root_dir=self.root_dir)
            if not binary:
                continue
            presets.append(
                {
                    "id": f"agent_tui:{agent_id}",
                    "category": "agent_tui",
                    "agent_id": agent_id,
                    "title": label,
                    "description": desc,
                    "available": True,
                    "binary": binary,
                    "command": [binary],
                    "cwd": str(self.root_dir),
                    "studio_url": live_url or None,
                }
            )

        # 3. Saved SSH GPU compute targets (kind == "ssh")
        try:
            reg = _resolve_compute_registry(compute_registry)
            targets = reg.list_targets()
        except Exception:
            targets = []

        for raw_target in targets:
            if not isinstance(raw_target, dict):
                continue
            if str(raw_target.get("kind") or "").strip().lower() != "ssh":
                continue
            if not bool(raw_target.get("enabled", True)):
                continue
            try:
                cfg = ComputeTargetConfig.from_dict(raw_target, builtin=False)
                ssh_argv = build_ssh_argv(cfg, root_dir=self.root_dir)
            except Exception:
                continue
            gpu_suffix = f" ({cfg.gpu_hint})" if cfg.gpu_hint else ""
            presets.append(
                {
                    "id": f"ssh:{cfg.id}",
                    "category": "ssh_compute",
                    "target_id": cfg.id,
                    "title": f"SSH · {cfg.name or cfg.id}{gpu_suffix}",
                    "description": f"一键连接 {cfg.user}@{cfg.host}:{cfg.port}",
                    "available": True,
                    "host": cfg.host,
                    "port": int(cfg.port),
                    "user": cfg.user,
                    "gpu_hint": cfg.gpu_hint,
                    "command": ssh_argv,
                    "cwd": str(self.root_dir),
                }
            )

        # 4. Validated custom argv preset
        presets.append(
            {
                "id": "custom",
                "category": "custom",
                "title": "自定义命令",
                "description": "运行经过校验的命令参数数组（禁用 shell=True）",
                "available": True,
                "requires_command": True,
                "command": [],
                "cwd": str(self.root_dir),
            }
        )
        return presets

    def _resolve_launch_spec(
        self,
        preset: str,
        *,
        title: str | None = None,
        cwd: str | Path | None = None,
        command: list[str] | None = None,
        initial_command: str | None = None,
        studio_url: str | None = None,
        compute_registry: Any | None = None,
    ) -> tuple[str, str, list[str], Path, dict[str, str], str]:
        clean_preset = str(preset or "shell").strip()
        if not clean_preset:
            clean_preset = "shell"

        init_cmd = validate_initial_command(initial_command)
        resolved_cwd = validate_cwd(cwd, default_dir=self.root_dir)
        env = build_terminal_env(root_dir=self.root_dir, studio_url=studio_url)
        custom_title = str(title or "").strip()[:80]

        if clean_preset == "shell":
            argv = _resolve_default_shell()
            return clean_preset, custom_title or "本地终端", argv, resolved_cwd, env, init_cmd

        if clean_preset.startswith("agent_tui:"):
            agent_id = clean_preset.split(":", 1)[1].strip().lower()
            spec_map = {aid: label for aid, label, _ in AGENT_TUI_SPECS}
            if agent_id not in spec_map:
                raise ValueError(
                    f"不支持的 agent_tui 预设: {agent_id!r}，可选: {', '.join(spec_map)}"
                )
            binary = find_terminal_binary(agent_id, root_dir=self.root_dir)
            if not binary:
                raise ValueError(f"未检测到已安装的 CLI Agent: {agent_id}")
            return (
                f"agent_tui:{agent_id}",
                custom_title or spec_map[agent_id],
                [binary],
                resolved_cwd,
                env,
                "",
            )

        if clean_preset.startswith("ssh:") or clean_preset.startswith("ssh_compute:"):
            target_id = validate_target_id(clean_preset.split(":", 1)[1].strip())
            reg = _resolve_compute_registry(compute_registry)
            target = reg.get_target(target_id)
            ssh_argv = build_ssh_argv(target, root_dir=self.root_dir)
            ssh_env = build_terminal_env(
                root_dir=self.root_dir,
                studio_url=studio_url,
                extra_env=target.extra_env,
            )
            default_title = f"SSH · {target.name or target.id}"
            return (
                f"ssh:{target.id}",
                custom_title or default_title,
                ssh_argv,
                resolved_cwd,
                ssh_env,
                "",
            )

        if clean_preset == "custom":
            if command is not None:
                argv = validate_custom_command(command, root_dir=self.root_dir)
                default_title = Path(argv[0]).name
                return "custom", custom_title or default_title, argv, resolved_cwd, env, ""
            if init_cmd:
                argv = _resolve_default_shell()
                return "custom", custom_title or "自定义终端", argv, resolved_cwd, env, init_cmd
            raise ValueError("custom 预设必须提供 command 参数数组或 initial_command")

        raise ValueError(
            f"未知终端预设: {clean_preset!r}（支持 shell / agent_tui:<id> / ssh:<target_id> / custom）"
        )

    def create_session(
        self,
        preset: str = "shell",
        *,
        cols: int = DEFAULT_COLS,
        rows: int = DEFAULT_ROWS,
        title: str | None = None,
        cwd: str | Path | None = None,
        command: list[str] | None = None,
        initial_command: str | None = None,
        studio_url: str | None = None,
        compute_registry: Any | None = None,
    ) -> TerminalSession:
        """Create and start a new PTY terminal session."""
        if not self.pty_supported():
            raise TerminalUnsupportedError(WINPTY_INSTALL_HINT)

        c, r = clamp_terminal_size(cols, rows)
        norm_preset, final_title, argv, resolved_cwd, env, init_cmd = self._resolve_launch_spec(
            preset,
            title=title,
            cwd=cwd,
            command=command,
            initial_command=initial_command,
            studio_url=studio_url,
            compute_registry=compute_registry,
        )

        with self._lock:
            # Reclaim oldest already-exited session slots only if at capacity.
            if len(self._sessions) >= self.max_sessions:
                dead_ids = [
                    sid
                    for sid, sess in sorted(self._sessions.items(), key=lambda kv: kv[1].created_at)
                    if not sess.alive
                ]
                for sid in dead_ids:
                    self._sessions.pop(sid, None)
                    if len(self._sessions) < self.max_sessions:
                        break
            if len(self._sessions) >= self.max_sessions:
                raise TerminalLimitError(
                    f"已达到最大并发终端数量上限 ({self.max_sessions})，请先关闭旧标签页"
                )
            session_id = f"term_{secrets.token_hex(6)}"
            session = TerminalSession(
                session_id=session_id,
                preset=norm_preset,
                title=final_title,
                argv=argv,
                cwd=resolved_cwd,
                env=env,
                cols=c,
                rows=r,
                scrollback_bytes=self.scrollback_bytes,
            )
            self._sessions[session_id] = session

        try:
            session.start()
            if init_cmd:
                session.write((init_cmd.rstrip("\r\n") + "\n").encode("utf-8"))
        except Exception:
            with self._lock:
                self._sessions.pop(session_id, None)
            session.terminate(grace_timeout=0.3)
            raise
        return session

    def get_session(self, session_id: str) -> TerminalSession | None:
        with self._lock:
            return self._sessions.get(str(session_id or "").strip())

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._sessions.values(), key=lambda s: s.created_at)
            return [s.as_dict() for s in ordered]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for s in self._sessions.values() if s.alive)

    def resize_session(self, session_id: str, cols: int, rows: int) -> dict[str, Any]:
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"未找到终端会话: {session_id}")
        c, r = session.resize(cols, rows)
        return {
            "session_id": session.session_id,
            "cols": c,
            "rows": r,
            "session": session.as_dict(),
        }

    def close_session(self, session_id: str) -> bool:
        clean_id = str(session_id or "").strip()
        with self._lock:
            session = self._sessions.pop(clean_id, None)
        if session is None:
            return False
        session.terminate()
        return True

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            try:
                session.terminate(grace_timeout=0.5)
            except Exception:
                pass


TERMINAL_MANAGER = TerminalManager()

__all__ = [
    "AGENT_TUI_SPECS",
    "ComputeTargetNotFoundError",
    "DEFAULT_COLS",
    "DEFAULT_MAX_SESSIONS",
    "DEFAULT_ROWS",
    "DEFAULT_SCROLLBACK_BYTES",
    "TERMINAL_MANAGER",
    "TerminalError",
    "TerminalLimitError",
    "TerminalManager",
    "TerminalSession",
    "TerminalUnsupportedError",
    "WINPTY_INSTALL_HINT",
    "build_ssh_argv",
    "build_terminal_env",
    "clamp_terminal_size",
    "find_terminal_binary",
    "is_pty_supported",
    "validate_custom_command",
    "validate_cwd",
    "validate_initial_command",
]
