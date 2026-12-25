"""Standard Agent Client Protocol (ACP) Runtime & Persistent Multi-Turn Session Manager.

Implements the open ACP JSON-RPC 2.0 over stdio transport (NDJSON + defensive
``Content-Length:`` framing) so MujoLab can drive any ACP-capable coding/research
agent (``agy acp``, ``gemini --acp``, ``claude-code-acp``, ``codex-acp``,
``opencode acp``, or user-registered custom ACP agents) with:

- Persistent multi-turn process & conversation state
- Automatic MujoLab MCP server attachment (31 live Sim/RL/Sim2Real tools)
- Interactive server-to-client ``session/request_permission`` approval flow
- Live ``session/set_config_option`` / ``session/set_mode`` updates (model,
  thinking level, execution mode) and ``session/cancel`` turn cancellation
- Unified SSE event stream compatible with ``DeepSeekCopilot`` & ``cli_bridge``
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import re
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from studio.agent.cli_bridge import (
    _augmented_path,
    _derive_tool_result_events,
    _parse_json_maybe,
    _probe_version,
    _strip_mcp_prefix,
    _validate_loopback_url,
    find_cli_binary,
    format_workspace_context,
    studio_python_executable,
)
from studio.core.config import ROOT_DIR
from studio.core.version import APP_VERSION

LOG = logging.getLogger(__name__)

ACP_PROTOCOL_VERSION = 1
ACP_CLIENT_INFO: dict[str, str] = {
    "name": "mujolab",
    "version": APP_VERSION,
}

_MAX_SESSIONS = 16
_PERMISSION_TIMEOUT_S = 180.0
_MAX_CONTENT_LENGTH = 32 * 1024 * 1024
_SSE_HEARTBEAT_INTERVAL_S = 15.0

#: Pure read-only / inspection MujoLab MCP tools that never mutate simulation
#: state, write files, or spawn jobs. Auto-allowed in ACP sessions so harmless
#: queries never stall waiting for interactive approval.
READ_ONLY_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "get_sim_telemetry",
        "inspect_local_environment",
        "list_compute_targets",
        "probe_compute_target",
        "get_rl_training_status",
        "get_joint_diagnostics",
        "audit_mjcf_asset",
        "audit_sim2sim_contract",
        "compare_rl_runs",
        "check_sim2real_readiness",
        "check_trajectory_quality",
        "get_workspace_settings",
        "diagnose_motion_feasibility",
    }
)

_CUSTOM_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_SAFE_BIN_NAME_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
_SHELL_METACHARS = frozenset({";", "|", "&", "$", "`", ">", "<", "\n", "\r", "\x00"})
_FORBIDDEN_SHELL_EXES = frozenset(
    {"sh", "bash", "zsh", "dash", "ksh", "csh", "tcsh", "fish", "cmd", "cmd.exe", "powershell", "pwsh"}
)


@dataclass(frozen=True)
class BuiltinACPSpec:
    id: str
    name: str
    binary: str
    args: tuple[str, ...]
    description: str
    install_hint: str
    version_args: tuple[str, ...] = ("--version",)


BUILTIN_ACP_SPECS: tuple[BuiltinACPSpec, ...] = (
    BuiltinACPSpec(
        id="agy",
        name="Antigravity CLI (AGY)",
        binary="agy",
        args=("acp",),
        description="原生 ACP 持久化多轮 Agent（agy acp），支持实时切换模型、思考深度与权限模式，并自动挂载 31 个 MCP 仿真工具。",
        install_hint="安装 Antigravity CLI (agy)",
    ),
    BuiltinACPSpec(
        id="gemini",
        name="Gemini CLI",
        binary="gemini",
        args=("--acp",),
        description="Google Gemini CLI 原生 ACP 模式（gemini --acp），支持持久化多轮对话与 MCP 仿真工具挂载。",
        install_hint="npm install -g @google/gemini-cli && gemini",
    ),
    BuiltinACPSpec(
        id="claude",
        name="Claude Code (ACP)",
        binary="claude-code-acp",
        args=(),
        description="Claude Code ACP 适配器（claude-code-acp）；未安装时可继续通过 stream-json CLI 桥接使用 Claude Code。",
        install_hint="npm install -g @zed-industries/claude-code-acp",
    ),
    BuiltinACPSpec(
        id="codex",
        name="OpenAI Codex (ACP)",
        binary="codex-acp",
        args=(),
        description="OpenAI Codex ACP 适配器（codex-acp）；未安装时可继续通过 codex exec --json 桥接使用 Codex。",
        install_hint="npm install -g @zed-industries/codex-acp",
    ),
    BuiltinACPSpec(
        id="opencode",
        name="OpenCode CLI",
        binary="opencode",
        args=("acp",),
        description="OpenCode 原生 ACP 模式（opencode acp），支持持久化多轮仿真工具调用。",
        install_hint="brew install sst/tap/opencode",
    ),
)

_BUILTIN_ACP_MAP: dict[str, BuiltinACPSpec] = {spec.id: spec for spec in BUILTIN_ACP_SPECS}


def _acp_config_file() -> Path:
    cfg_dir = Path(
        os.environ.get("MUJOLAB_CONFIG_DIR", "")
        or os.environ.get("ROBOTERA_CONFIG_DIR", "")
        or (Path.home() / ".config" / "mujolab")
    )
    return cfg_dir / "acp_agents.json"


def detect_builtin_acp_command(agent_id: str) -> list[str]:
    """Return resolved ACP argv for a built-in agent ID if its ACP binary is installed."""
    spec = _BUILTIN_ACP_MAP.get(str(agent_id or "").strip().lower())
    if spec is None:
        return []
    bin_path = find_cli_binary(spec.binary)
    if not bin_path:
        return []
    return [bin_path, *spec.args]


def validate_custom_agent_spec(
    agent_id: str,
    name: str,
    command: Any,
    description: str = "",
) -> dict[str, Any]:
    """Validate and normalize a custom ACP agent registration payload."""
    raw_id = str(agent_id or "").strip().lower()
    if raw_id.startswith("custom:"):
        slug = raw_id[len("custom:") :]
    else:
        slug = raw_id
    if not _CUSTOM_SLUG_RE.match(slug):
        raise ValueError("agent id 必须为 1~48 位小写字母、数字、下划线或连字符，且以字母或数字开头")

    clean_name = str(name or "").strip()
    if not clean_name or len(clean_name) > 80:
        raise ValueError("name 不能为空且长度不能超过 80 字符")

    clean_desc = str(description or "").strip()[:300]

    if not isinstance(command, list) or not command or len(command) > 32:
        raise ValueError("command 必须为非空字符串参数数组（最多 32 项，禁止 shell 字符串）")

    clean_cmd: list[str] = []
    for idx, item in enumerate(command):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"command[{idx}] 必须为非空字符串")
        if len(item) > 512:
            raise ValueError(f"command[{idx}] 长度超过 512 字符限制")
        if any(ch in _SHELL_METACHARS for ch in item):
            raise ValueError(f"command[{idx}] 包含非法 shell 元字符或控制字符")
        clean_cmd.append(item)

    exe = clean_cmd[0].strip()
    exe_base = Path(exe).name.lower()
    if exe_base in _FORBIDDEN_SHELL_EXES:
        raise ValueError(f"禁止直接将 shell 解释器 ({exe_base}) 注册为 ACP 命令")

    if os.sep in exe or (os.altsep and os.altsep in exe):
        if ".." in Path(exe).parts:
            raise ValueError("可执行文件路径不允许包含 '..' 路径穿越")
        exe_path = Path(exe)
        if not exe_path.is_file():
            raise ValueError(f"指定的可执行文件不存在: {exe}")
        if not os.access(exe_path, os.X_OK):
            raise ValueError(f"指定的文件缺少可执行权限: {exe}")
    else:
        if not _SAFE_BIN_NAME_RE.match(exe):
            raise ValueError(f"命令名包含非法字符: {exe}")

    return {
        "id": f"custom:{slug}",
        "slug": slug,
        "name": clean_name,
        "command": clean_cmd,
        "description": clean_desc or f"自定义 ACP Agent ({exe})",
    }


def _resolve_command_argv(command: list[str]) -> list[str]:
    """Resolve ``command[0]`` via augmented PATH (or verify absolute path)."""
    if not command:
        raise ValueError("ACP 命令为空")
    exe = command[0]
    if os.sep in exe or (os.altsep and os.altsep in exe):
        exe_path = Path(exe)
        if not exe_path.is_file():
            raise FileNotFoundError(f"ACP 可执行文件不存在: {exe}")
        return [str(exe_path), *command[1:]]
    resolved = find_cli_binary(exe)
    if not resolved:
        raise FileNotFoundError(f"未在 PATH 中找到 ACP 可执行文件: {exe}")
    return [resolved, *command[1:]]


def _extract_content_text(content: Any) -> str:
    """Extract plain text from ACP content blocks (str, dict, or list of blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if "content" in content:
            return _extract_content_text(content["content"])
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            txt = _extract_content_text(item)
            if txt:
                parts.append(txt)
        return "\n".join(parts)
    return ""


def _normalize_acp_tool_name(raw_name: str) -> str:
    name = str(raw_name or "").strip()
    if not name:
        return "tool"
    name = _strip_mcp_prefix(name)
    for prefix in ("mujolab:", "mujolab/", "mujolab."):
        if name.startswith(prefix):
            name = name[len(prefix) :].strip()
    return name or "tool"


def _unwrap_mcp_call(
    raw_name: str,
    raw_args: Any,
    title: str = "",
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Extract ``(server_name, tool_name, arguments)`` from ACP MCP tool calls.

    Handles both Antigravity's generic ``call_mcp_tool`` wrapper
    (``{"ServerName": "mujolab", "ToolName": "...", "Arguments": {...}}``)
    and direct prefixed names such as ``mcp__mujolab__get_sim_telemetry``.
    """
    parsed = _parse_json_maybe(raw_args) if raw_args is not None else {}
    args_dict = parsed if isinstance(parsed, dict) else {}

    clean = str(raw_name or "").strip()
    if clean == "call_mcp_tool":
        srv = str(args_dict.get("ServerName") or args_dict.get("serverName") or args_dict.get("server") or "").strip().lower()
        tname = str(args_dict.get("ToolName") or args_dict.get("toolName") or args_dict.get("tool") or "").strip()
        inner = args_dict.get("Arguments")
        if inner is None:
            inner = args_dict.get("arguments")
        if isinstance(inner, str):
            inner = _parse_json_maybe(inner)
        inner_dict = inner if isinstance(inner, dict) else {}
        if tname:
            return srv or None, _normalize_acp_tool_name(tname), inner_dict
        if title.startswith("MCP Tool "):
            fallback_name = title[len("MCP Tool ") :].strip()
            if fallback_name:
                return srv or None, _normalize_acp_tool_name(fallback_name), inner_dict

    for prefix in ("mcp__mujolab__", "mujolab__", "mujolab_studio__", "mujolab:", "mujolab/", "mujolab."):
        if clean.startswith(prefix):
            return "mujolab", clean[len(prefix) :].strip() or None, args_dict
        if title.startswith(prefix):
            return "mujolab", title[len(prefix) :].strip() or None, args_dict

    return None, None, None


def _is_safe_readonly_permission(tool_call: dict[str, Any]) -> tuple[bool, str | None]:
    """Return ``(True, display_name)`` when a permission request is strictly read-only."""
    if not isinstance(tool_call, dict):
        return False, None
    meta = tool_call.get("_meta") if isinstance(tool_call.get("_meta"), dict) else {}
    raw_name = str(
        tool_call.get("name")
        or meta.get("toolName")
        or meta.get("mcpToolName")
        or meta.get("name")
        or ""
    ).strip()
    title = str(tool_call.get("title") or "").strip()
    raw_args = (
        tool_call.get("rawInput")
        if tool_call.get("rawInput") is not None
        else tool_call.get("args")
        if tool_call.get("args") is not None
        else tool_call.get("arguments")
    )
    server_name, mcp_tool, _inner_args = _unwrap_mcp_call(raw_name, raw_args, title=title)
    if server_name == "mujolab" and mcp_tool and mcp_tool in READ_ONLY_MCP_TOOLS:
        return True, mcp_tool

    # Allow reading MujoLab's generated MCP schema JSON files without blocking
    if raw_name in ("read_file", "view_file"):
        parsed_args = _parse_json_maybe(raw_args) if raw_args is not None else {}
        if isinstance(parsed_args, dict):
            target_path = str(parsed_args.get("Path") or parsed_args.get("path") or "").replace("\\", "/")
            if "/mcp/mujolab/" in target_path and target_path.endswith(".json"):
                return True, f"read_mcp_schema({Path(target_path).name})"

    return False, None


def _normalize_permission_tool_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``tool_call`` with ``rawInput`` and readable ``title`` populated."""
    normalized = dict(tool_call) if isinstance(tool_call, dict) else {}
    meta = normalized.get("_meta") if isinstance(normalized.get("_meta"), dict) else {}
    raw_name = str(
        normalized.get("name")
        or meta.get("toolName")
        or meta.get("mcpToolName")
        or meta.get("name")
        or ""
    ).strip()
    title = str(normalized.get("title") or "").strip()
    raw_args = (
        normalized.get("rawInput")
        if normalized.get("rawInput") is not None
        else normalized.get("args")
        if normalized.get("args") is not None
        else normalized.get("arguments")
    )
    server_name, mcp_tool, inner_args = _unwrap_mcp_call(raw_name, raw_args, title=title)
    if server_name == "mujolab" and mcp_tool:
        normalized["title"] = f"mujolab · {mcp_tool}"
        normalized["name"] = mcp_tool
        normalized["rawInput"] = inner_args if inner_args is not None else {}
    elif normalized.get("rawInput") is None and raw_args is not None:
        parsed = _parse_json_maybe(raw_args)
        if isinstance(parsed, dict):
            normalized["rawInput"] = parsed
    return normalized


def _extract_tool_output(update: dict[str, Any]) -> Any:
    """Extract structured tool output from ACP ``tool_call`` / ``tool_call_update``."""
    raw_out = update.get("rawOutput")
    if raw_out is not None:
        if isinstance(raw_out, dict) and isinstance(raw_out.get("content"), list):
            joined = _extract_content_text(raw_out["content"])
            if joined:
                return _parse_json_maybe(joined)
        return _parse_json_maybe(raw_out)

    content = update.get("content")
    if content is not None:
        text = _extract_content_text(content)
        if text:
            return _parse_json_maybe(text)
        return content

    if "result" in update and update["result"] is not None:
        return _parse_json_maybe(update["result"])
    return {}


def _read_exact(pipe: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = pipe.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _terminate_proc_group(proc: subprocess.Popen[bytes]) -> None:
    """Close stdin gracefully, then terminate process group with SIGTERM -> SIGKILL."""
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except Exception:
            pass
    if proc.poll() is not None:
        return
    try:
        proc.wait(timeout=0.4)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


@dataclass
class _PendingPermission:
    token: str
    req_id: int | str
    tool_call: dict[str, Any]
    options: list[dict[str, Any]]
    event: threading.Event = field(default_factory=threading.Event)
    outcome: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)


class ACPSession:
    """One persistent stdio ACP subprocess & multi-turn JSON-RPC 2.0 session."""

    def __init__(
        self,
        *,
        local_id: str,
        agent_id: str,
        agent_name: str,
        command: list[str],
        cwd: str | None = None,
        studio_url: str | None = None,
        auto_approve: bool = False,
        attach_mcp: bool = True,
    ) -> None:
        self.local_id = local_id
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.command = list(command)
        self.cwd = str(cwd or ROOT_DIR)
        self.studio_url = _validate_loopback_url(studio_url)
        self.auto_approve = bool(auto_approve)
        self.attach_mcp = bool(attach_mcp)

        self.created_at = time.time()
        self.last_activity_at = self.created_at
        self.turn_count = 0
        self.closed = False

        self.remote_session_id: str = ""
        self.agent_info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}
        self.models: dict[str, Any] = {}
        self.modes: dict[str, Any] = {}
        self.config_options: list[dict[str, Any]] = []

        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_lines: list[str] = []

        self._write_lock = threading.Lock()
        self._req_lock = threading.Lock()
        self._next_id = 1
        self._pending_responses: dict[int | str, queue.Queue[dict[str, Any]]] = {}

        self._turn_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._active_event_queue: queue.Queue[tuple[str, dict[str, Any]] | None] | None = None
        self._turn_tool_state: dict[str, Any] = {}

        self._perm_lock = threading.Lock()
        self._pending_permissions: dict[str, _PendingPermission] = {}

    def start(self, *, init_timeout_s: float = 25.0, session_timeout_s: float = 35.0) -> dict[str, Any]:
        """Spawn the ACP process and execute ``initialize`` + ``session/new``."""
        resolved_argv = _resolve_command_argv(self.command)
        env = os.environ.copy()
        env["PATH"] = _augmented_path()
        env["PYTHONUNBUFFERED"] = "1"
        if self.studio_url:
            env["MUJOLAB_STUDIO_URL"] = self.studio_url

        try:
            self._proc = subprocess.Popen(
                resolved_argv,
                cwd=self.cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                start_new_session=True,
            )
            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                name=f"acp-reader-{self.local_id}",
                daemon=True,
            )
            self._stderr_thread = threading.Thread(
                target=self._stderr_loop,
                name=f"acp-stderr-{self.local_id}",
                daemon=True,
            )
            self._reader_thread.start()
            self._stderr_thread.start()

            init_res = self._call_rpc(
                "initialize",
                {
                    "protocolVersion": ACP_PROTOCOL_VERSION,
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                    "clientInfo": dict(ACP_CLIENT_INFO),
                },
                timeout_s=init_timeout_s,
            )
            if isinstance(init_res.get("agentInfo"), dict):
                self.agent_info = dict(init_res["agentInfo"])
            if isinstance(init_res.get("agentCapabilities"), dict):
                self.capabilities = dict(init_res["agentCapabilities"])

            mcp_servers: list[dict[str, Any]] = []
            if self.attach_mcp:
                mcp_env: list[dict[str, str]] = [{"name": "PYTHONUNBUFFERED", "value": "1"}]
                if self.studio_url:
                    mcp_env.append({"name": "MUJOLAB_STUDIO_URL", "value": self.studio_url})
                mcp_servers.append(
                    {
                        "name": "mujolab",
                        "command": studio_python_executable(),
                        "args": ["-m", "studio.agent.mcp_server"],
                        "env": mcp_env,
                    }
                )

            sess_res = self._call_rpc(
                "session/new",
                {
                    "cwd": self.cwd,
                    "mcpServers": mcp_servers,
                },
                timeout_s=session_timeout_s,
            )
            self.remote_session_id = str(sess_res.get("sessionId") or "")
            if not self.remote_session_id:
                raise RuntimeError("ACP session/new 响应缺少 sessionId")

            if isinstance(sess_res.get("models"), dict):
                self.models = dict(sess_res["models"])
            if isinstance(sess_res.get("modes"), dict):
                self.modes = dict(sess_res["modes"])
            if isinstance(sess_res.get("configOptions"), list):
                self.config_options = list(sess_res["configOptions"])

            self.last_activity_at = time.time()
            return self.snapshot()
        except Exception:
            self.close()
            raise

    def is_alive(self) -> bool:
        return not self.closed and self._proc is not None and self._proc.poll() is None

    def snapshot(self) -> dict[str, Any]:
        with self._perm_lock:
            pending_perms = [
                {
                    "request_id": p.token,
                    "tool_call": p.tool_call,
                    "options": p.options,
                    "created_at": p.created_at,
                }
                for p in self._pending_permissions.values()
            ]
        return {
            "session_id": self.local_id,
            "remote_session_id": self.remote_session_id,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_info": self.agent_info,
            "capabilities": self.capabilities,
            "models": self.models,
            "modes": self.modes,
            "config_options": self.config_options,
            "auto_approve": self.auto_approve,
            "alive": self.is_alive(),
            "turn_count": self.turn_count,
            "created_at": self.created_at,
            "last_activity_at": self.last_activity_at,
            "pending_permissions": pending_perms,
            "live_studio_url": self.studio_url or "in_process",
        }

    # ------------------------------------------------------------------
    # Low-level JSON-RPC 2.0 I/O
    # ------------------------------------------------------------------

    def _write_json(self, obj: dict[str, Any]) -> None:
        if self.closed or self._proc is None or self._proc.stdin is None:
            raise RuntimeError("ACP 会话已关闭")
        payload = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            if self.closed or self._proc is None or self._proc.stdin is None:
                raise RuntimeError("ACP 会话已关闭")
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()

    def _send_request_async(
        self,
        method: str,
        params: dict[str, Any],
    ) -> tuple[int, queue.Queue[dict[str, Any]]]:
        resp_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._req_lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending_responses[req_id] = resp_q
        try:
            self._write_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        except Exception:
            with self._req_lock:
                self._pending_responses.pop(req_id, None)
            raise
        return req_id, resp_q

    def _call_rpc(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        req_id, resp_q = self._send_request_async(method, params)
        try:
            msg = resp_q.get(timeout=timeout_s)
        except queue.Empty as exc:
            with self._req_lock:
                self._pending_responses.pop(req_id, None)
            err_tail = " | ".join(self._stderr_lines[-4:])
            detail = f" ({err_tail})" if err_tail else ""
            raise TimeoutError(f"ACP RPC '{method}' 超时（>{timeout_s:g}s）{detail}") from exc

        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            if isinstance(err, dict):
                code = err.get("code")
                em = str(err.get("message") or "ACP RPC error")
                raise _ACPRPCError(em, code=code, data=err.get("data"))
            raise _ACPRPCError(str(err))
        res = msg.get("result")
        return res if isinstance(res, dict) else {"value": res}

    def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        self._write_json({"jsonrpc": "2.0", "method": method, "params": params})

    def _send_response(self, req_id: int | str, *, result: Any = None, error: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id}
        if error is not None:
            msg["error"] = error
        else:
            msg["result"] = result
        try:
            self._write_json(msg)
        except Exception as exc:
            LOG.debug("ACP send_response failed (id=%s): %s", req_id, exc)

    def _push_sse(self, event_name: str, payload: dict[str, Any]) -> None:
        with self._stream_lock:
            ev_q = self._active_event_queue
        if ev_q is not None:
            ev_q.put((event_name, payload))

    # ------------------------------------------------------------------
    # Background Reader & Dispatch
    # ------------------------------------------------------------------

    def _stderr_loop(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        try:
            for raw in self._proc.stderr:
                txt = raw.decode("utf-8", errors="replace").strip()
                if txt:
                    if len(self._stderr_lines) >= 60:
                        self._stderr_lines.pop(0)
                    self._stderr_lines.append(txt[:300])
        except Exception:
            pass

    def _reader_loop(self) -> None:
        if self._proc is None or self._proc.stdout is None:
            return
        pipe = self._proc.stdout
        try:
            while True:
                line = pipe.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue

                if stripped.lower().startswith(b"content-length:"):
                    try:
                        content_len = int(stripped.split(b":", 1)[1].strip())
                    except ValueError:
                        continue
                    while True:
                        hdr = pipe.readline()
                        if not hdr or hdr in (b"\r\n", b"\n"):
                            break
                    if content_len <= 0 or content_len > _MAX_CONTENT_LENGTH:
                        continue
                    body = _read_exact(pipe, content_len)
                    if not body:
                        break
                    raw_text = body.decode("utf-8", errors="replace")
                else:
                    raw_text = stripped.decode("utf-8", errors="replace")

                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                self.last_activity_at = time.time()
                self._dispatch_message(msg)
        except Exception as exc:
            LOG.debug("ACP reader loop error (%s): %s", self.local_id, exc)
        finally:
            self._on_process_eof()

    def _dispatch_message(self, msg: dict[str, Any]) -> None:
        has_id = "id" in msg and msg["id"] is not None
        has_method = isinstance(msg.get("method"), str) and bool(msg["method"])

        if has_id and not has_method:
            req_id = msg["id"]
            with self._req_lock:
                waiter = self._pending_responses.pop(req_id, None)
            if waiter is not None:
                waiter.put(msg)
            return

        if has_id and has_method:
            req_id = msg["id"]
            method = str(msg["method"])
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            if method == "session/request_permission":
                threading.Thread(
                    target=self._handle_permission_request,
                    args=(req_id, params),
                    name=f"acp-perm-{self.local_id}",
                    daemon=True,
                ).start()
            else:
                self._send_response(
                    req_id,
                    error={"code": -32601, "message": f"Method not supported by client: {method}"},
                )
            return

        if has_method:
            method = str(msg["method"])
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            if method == "session/update":
                update = params.get("update")
                if isinstance(update, dict):
                    for ev_name, ev_data in self._translate_session_update(update):
                        self._push_sse(ev_name, ev_data)

    def _on_process_eof(self) -> None:
        self.closed = True
        err_tail = " | ".join(self._stderr_lines[-4:])
        err_msg = f"ACP 进程已退出（{err_tail}）" if err_tail else "ACP 进程已退出"
        with self._req_lock:
            waiters = list(self._pending_responses.values())
            self._pending_responses.clear()
        for q in waiters:
            try:
                q.put_nowait({"error": {"code": -32000, "message": err_msg}})
            except queue.Full:
                pass
        with self._perm_lock:
            perms = list(self._pending_permissions.values())
            self._pending_permissions.clear()
        for perm in perms:
            perm.outcome = {"outcome": "cancelled"}
            perm.event.set()
        with self._stream_lock:
            ev_q = self._active_event_queue
        if ev_q is not None:
            ev_q.put(None)

    def _select_auto_approve_option(self, options: list[dict[str, Any]]) -> str | None:
        preferred_kinds = ("allow_once", "allow_always")
        for kind in preferred_kinds:
            for opt in options:
                if isinstance(opt, dict) and str(opt.get("kind") or "").lower() == kind:
                    oid = str(opt.get("optionId") or "").strip()
                    if oid:
                        return oid
        for opt in options:
            if not isinstance(opt, dict):
                continue
            oid = str(opt.get("optionId") or "").strip()
            name = str(opt.get("name") or "").lower()
            if oid and ("allow" in oid.lower() or "allow" in name or "approve" in name):
                return oid
        for opt in options:
            if isinstance(opt, dict):
                oid = str(opt.get("optionId") or "").strip()
                if oid:
                    return oid
        return None

    def _handle_permission_request(self, req_id: int | str, params: dict[str, Any]) -> None:
        tool_call = params.get("toolCall") if isinstance(params.get("toolCall"), dict) else {}
        raw_options = params.get("options") if isinstance(params.get("options"), list) else []
        options = [o for o in raw_options if isinstance(o, dict)]

        if self.auto_approve:
            chosen = self._select_auto_approve_option(options)
            if chosen:
                self._send_response(
                    req_id,
                    result={"outcome": {"outcome": "selected", "optionId": chosen}},
                )
            else:
                self._send_response(req_id, result={"outcome": {"outcome": "cancelled"}})
            return

        is_safe, safe_label = _is_safe_readonly_permission(tool_call)
        if is_safe:
            chosen = self._select_auto_approve_option(options)
            if chosen:
                self._push_sse(
                    "thinking",
                    {"text": f"已自动放行只读工具 {safe_label or ''}…".strip()},
                )
                self._send_response(
                    req_id,
                    result={"outcome": {"outcome": "selected", "optionId": chosen}},
                )
                return

        display_tool_call = _normalize_permission_tool_call(tool_call)
        token = f"perm_{uuid.uuid4().hex[:12]}"
        pending = _PendingPermission(
            token=token,
            req_id=req_id,
            tool_call=display_tool_call,
            options=options,
        )
        with self._perm_lock:
            self._pending_permissions[token] = pending

        self._push_sse(
            "permission_request",
            {
                "request_id": token,
                "session_id": self.local_id,
                "tool_call": display_tool_call,
                "options": options,
            },
        )

        signalled = pending.event.wait(timeout=_PERMISSION_TIMEOUT_S)
        with self._perm_lock:
            self._pending_permissions.pop(token, None)

        if signalled and pending.outcome is not None:
            outcome = pending.outcome
        else:
            outcome = {"outcome": "cancelled"}
        self._send_response(req_id, result={"outcome": outcome})

    def _translate_session_update(self, update: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        kind = str(update.get("sessionUpdate") or update.get("type") or "").strip()
        events: list[tuple[str, dict[str, Any]]] = []

        if kind == "agent_thought_chunk":
            txt = _extract_content_text(update.get("content") if "content" in update else update.get("text"))
            if txt:
                events.append(("thinking", {"text": txt}))
            return events

        if kind == "agent_message_chunk":
            txt = _extract_content_text(update.get("content") if "content" in update else update.get("text"))
            if txt:
                events.append(("delta", {"text": txt}))
            return events

        if kind == "plan":
            entries = update.get("entries") if isinstance(update.get("entries"), list) else []
            events.append(("plan", {"entries": entries}))
            return events

        if kind == "current_mode_update":
            mode_id = str(update.get("currentModeId") or update.get("modeId") or "").strip()
            if mode_id:
                self.modes["currentModeId"] = mode_id
                self._sync_config_option_value("mode", mode_id)
            events.append(
                (
                    "config_update",
                    {
                        "kind": "mode",
                        "current_mode_id": mode_id,
                        "modes": self.modes,
                        "config_options": self.config_options,
                    },
                )
            )
            return events

        if kind == "config_option_update":
            opts = update.get("configOptions")
            if isinstance(opts, list):
                self.config_options = list(opts)
                self._sync_models_and_modes_from_config_options()
            events.append(
                (
                    "config_update",
                    {
                        "kind": "config_options",
                        "config_options": self.config_options,
                        "models": self.models,
                        "modes": self.modes,
                    },
                )
            )
            return events

        if kind in ("tool_call", "tool_call_update"):
            with self._stream_lock:
                tool_names: dict[str, str] = self._turn_tool_state.setdefault("tool_names", {})
                started_ids: set[str] = self._turn_tool_state.setdefault("started_ids", set())
                finished_ids: set[str] = self._turn_tool_state.setdefault("finished_ids", set())

                tool_id = str(update.get("toolCallId") or update.get("id") or "")
                meta = update.get("_meta") if isinstance(update.get("_meta"), dict) else {}
                raw_name = str(
                    update.get("name")
                    or meta.get("toolName")
                    or meta.get("mcpToolName")
                    or meta.get("name")
                    or update.get("title")
                    or tool_names.get(tool_id)
                    or "tool"
                )
                clean_name = _normalize_acp_tool_name(raw_name)
                if tool_id:
                    if tool_id not in tool_names or clean_name != "tool":
                        tool_names[tool_id] = clean_name
                    else:
                        clean_name = tool_names[tool_id]

                raw_args = update.get("rawInput")
                if raw_args is None:
                    raw_args = update.get("args")
                if raw_args is None:
                    raw_args = update.get("arguments")
                if raw_args is None:
                    raw_args = update.get("input")
                parsed_args = _parse_json_maybe(raw_args) if raw_args is not None else {}
                args = parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args}

                status = str(update.get("status") or ("pending" if kind == "tool_call" else "")).lower()
                title = str(update.get("title") or clean_name)
                tool_kind = str(update.get("kind") or "")

                srv_name, mcp_tool, inner_args = _unwrap_mcp_call(raw_name, raw_args, title=title)
                if srv_name == "mujolab" and mcp_tool:
                    clean_name = mcp_tool
                    if inner_args is not None:
                        args = inner_args
                    if tool_id:
                        tool_names[tool_id] = clean_name
                    if title.startswith("MCP Tool "):
                        title = f"mujolab · {clean_name}"

                if kind == "tool_call" or (tool_id and tool_id not in started_ids and status in ("", "pending", "in_progress")):
                    if tool_id:
                        started_ids.add(tool_id)
                    events.append(
                        (
                            "tool_call",
                            {
                                "id": tool_id,
                                "name": clean_name,
                                "title": title,
                                "kind": tool_kind,
                                "status": status or "pending",
                                "arguments": args,
                            },
                        )
                    )

                is_terminal = status in ("completed", "failed", "error", "cancelled")
                has_output = ("rawOutput" in update and update["rawOutput"] is not None) or (
                    kind == "tool_call_update" and "content" in update and update["content"] is not None
                )
                if (is_terminal or (kind == "tool_call_update" and has_output and status != "in_progress")) and (
                    not tool_id or tool_id not in finished_ids
                ):
                    if tool_id:
                        finished_ids.add(tool_id)
                    parsed = _extract_tool_output(update)
                    if not isinstance(parsed, dict):
                        parsed = {"ok": status not in ("failed", "error", "cancelled"), "result": parsed}
                    tool_ok = status not in ("failed", "error", "cancelled") and bool(parsed.get("ok", True))
                    events.append(
                        (
                            "tool_result",
                            {
                                "id": tool_id,
                                "name": clean_name,
                                "status": status or ("completed" if tool_ok else "failed"),
                                "ok": tool_ok,
                                "result": parsed,
                            },
                        )
                    )
                    events.extend(_derive_tool_result_events(clean_name, tool_ok, parsed))
            return events

        return events

    def _sync_config_option_value(self, config_id: str, value: Any) -> None:
        for opt in self.config_options:
            if not isinstance(opt, dict):
                continue
            if opt.get("id") == config_id or opt.get("category") == config_id:
                opt["currentValue"] = value

    def _sync_models_and_modes_from_config_options(self) -> None:
        for opt in self.config_options:
            if not isinstance(opt, dict):
                continue
            cid = str(opt.get("id") or "")
            cat = str(opt.get("category") or "")
            val = opt.get("currentValue")
            if (cid == "mode" or cat == "mode") and isinstance(val, str):
                self.modes["currentModeId"] = val
            elif (cid == "model" or cat == "model") and isinstance(val, str):
                self.models["currentModelId"] = val

    # ------------------------------------------------------------------
    # Multi-Turn Prompt Streaming, Permission, Config & Cancel
    # ------------------------------------------------------------------

    def stream_prompt(
        self,
        text: str,
        *,
        workspace_context: dict[str, Any] | None = None,
        timeout_s: float = 300.0,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Execute one turn on this persistent ACP session, yielding SSE tuples."""
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("请输入自然语言指令")
        if not self.is_alive():
            raise RuntimeError("ACP 会话已关闭或进程已退出，请重新创建会话")

        if not self._turn_lock.acquire(blocking=False):
            raise RuntimeError("当前 ACP 会话正在执行上一轮任务，请等待完成或先取消")

        ev_q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
        req_id: int | None = None
        try:
            ctx_header = format_workspace_context(workspace_context)
            prompt_text = f"{ctx_header}\n\n{clean_text}" if ctx_header else clean_text

            yield (
                "meta",
                {
                    "mode": "acp_agent",
                    "session_id": self.local_id,
                    "remote_session_id": self.remote_session_id,
                    "agent_id": self.agent_id,
                    "agent_name": self.agent_name,
                    "turn": self.turn_count + 1,
                    "models": self.models,
                    "modes": self.modes,
                    "config_options": self.config_options,
                    "live_studio_url": self.studio_url or "in_process",
                },
            )

            with self._stream_lock:
                self._active_event_queue = ev_q
                self._turn_tool_state = {}

            req_id, resp_q = self._send_request_async(
                "session/prompt",
                {
                    "sessionId": self.remote_session_id,
                    "prompt": [{"type": "text", "text": prompt_text}],
                },
            )

            effective_timeout = max(5.0, float(timeout_s))
            deadline = time.monotonic() + effective_timeout
            last_emit_at = time.monotonic()
            final_msg: dict[str, Any] | None = None
            timed_out = False

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    timed_out = True
                    self.cancel_turn()
                    yield ("error", {"error": f"{self.agent_name} ACP 回合超时（>{effective_timeout:g}s）"})
                    break

                # Drain any already-arrived stream notifications promptly
                try:
                    item = ev_q.get(timeout=min(0.08, remaining))
                    if item is None:
                        # Process EOF; check if response queue already has the error
                        try:
                            final_msg = resp_q.get_nowait()
                        except queue.Empty:
                            final_msg = {"error": {"code": -32000, "message": "ACP 进程意外退出"}}
                        break
                    last_emit_at = time.monotonic()
                    yield item
                    continue
                except queue.Empty:
                    pass

                try:
                    final_msg = resp_q.get_nowait()
                    break
                except queue.Empty:
                    pass

                if (time.monotonic() - last_emit_at) >= _SSE_HEARTBEAT_INTERVAL_S:
                    last_emit_at = time.monotonic()
                    yield ("ping", {"session_id": self.local_id, "ts": time.time()})

            # Drain notifications that arrived before the JSON-RPC response (strict FIFO)
            while True:
                try:
                    item = ev_q.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    break
                yield item

            if timed_out:
                yield (
                    "done",
                    {
                        "mode": "acp_agent",
                        "session_id": self.local_id,
                        "agent_id": self.agent_id,
                        "timed_out": True,
                        "turn": self.turn_count,
                    },
                )
            elif isinstance(final_msg, dict) and final_msg.get("error") is not None:
                err = final_msg["error"]
                err_msg = str(err.get("message") if isinstance(err, dict) else err)
                err_code = err.get("code") if isinstance(err, dict) else None
                yield ("error", {"error": err_msg or "ACP 回合执行失败", "code": err_code})
                yield (
                    "done",
                    {
                        "mode": "acp_agent",
                        "session_id": self.local_id,
                        "agent_id": self.agent_id,
                        "error": True,
                        "turn": self.turn_count,
                    },
                )
            else:
                res = final_msg.get("result") if isinstance(final_msg, dict) and isinstance(final_msg.get("result"), dict) else {}
                self.turn_count += 1
                self.last_activity_at = time.time()
                done_payload: dict[str, Any] = {
                    "mode": "acp_agent",
                    "session_id": self.local_id,
                    "agent_id": self.agent_id,
                    "stop_reason": res.get("stopReason") or "end_turn",
                    "turn": self.turn_count,
                }
                if isinstance(res.get("usage"), dict):
                    done_payload["usage"] = res["usage"]
                yield ("done", done_payload)
        except GeneratorExit:
            if not self.closed:
                self.cancel_turn()
            raise
        finally:
            if req_id is not None:
                with self._req_lock:
                    self._pending_responses.pop(req_id, None)
            with self._stream_lock:
                if self._active_event_queue is ev_q:
                    self._active_event_queue = None
                self._turn_tool_state = {}
            self._turn_lock.release()

    def respond_permission(
        self,
        request_id: str,
        *,
        option_id: str | None = None,
        cancelled: bool = False,
        auto_approve_session: bool = False,
    ) -> dict[str, Any]:
        if auto_approve_session:
            self.auto_approve = True
        token = str(request_id or "").strip()
        if not token:
            raise ValueError("请提供 request_id")
        with self._perm_lock:
            pending = self._pending_permissions.get(token)
        if pending is None:
            raise KeyError(f"权限请求不存在或已处理: {token}")

        clean_opt = str(option_id or "").strip()
        if cancelled or not clean_opt:
            pending.outcome = {"outcome": "cancelled"}
        else:
            pending.outcome = {"outcome": "selected", "optionId": clean_opt}
        pending.event.set()
        return {
            "ok": True,
            "session_id": self.local_id,
            "request_id": token,
            "outcome": pending.outcome,
            "auto_approve": self.auto_approve,
        }

    def set_config(self, config_id: str, value: Any) -> dict[str, Any]:
        cid = str(config_id or "").strip()
        if not cid:
            raise ValueError("请提供 config_id")
        if cid == "auto_approve":
            self.auto_approve = bool(value)
            return {
                "ok": True,
                "session_id": self.local_id,
                "config_id": "auto_approve",
                "value": self.auto_approve,
                "auto_approve": self.auto_approve,
                "models": self.models,
                "modes": self.modes,
                "config_options": self.config_options,
            }
        if not self.is_alive():
            raise RuntimeError("ACP 会话已关闭")

        str_val = str(value)
        try:
            res = self._call_rpc(
                "session/set_config_option",
                {
                    "sessionId": self.remote_session_id,
                    "configId": cid,
                    "value": str_val,
                },
                timeout_s=15.0,
            )
            if isinstance(res.get("configOptions"), list):
                self.config_options = list(res["configOptions"])
                self._sync_models_and_modes_from_config_options()
            else:
                self._sync_config_option_value(cid, str_val)
                if cid == "mode":
                    self.modes["currentModeId"] = str_val
                elif cid == "model":
                    self.models["currentModelId"] = str_val
        except _ACPRPCError as exc:
            if cid == "mode":
                self._call_rpc(
                    "session/set_mode",
                    {
                        "sessionId": self.remote_session_id,
                        "modeId": str_val,
                    },
                    timeout_s=15.0,
                )
                self.modes["currentModeId"] = str_val
                self._sync_config_option_value("mode", str_val)
            elif cid == "model":
                try:
                    self._call_rpc(
                        "session/set_model",
                        {
                            "sessionId": self.remote_session_id,
                            "modelId": str_val,
                        },
                        timeout_s=15.0,
                    )
                    self.models["currentModelId"] = str_val
                    self._sync_config_option_value("model", str_val)
                except Exception:
                    raise RuntimeError(f"更新 ACP 配置 {cid} 失败: {exc}") from exc
            else:
                raise RuntimeError(f"更新 ACP 配置 {cid} 失败: {exc}") from exc

        self.last_activity_at = time.time()
        return {
            "ok": True,
            "session_id": self.local_id,
            "config_id": cid,
            "value": str_val,
            "models": self.models,
            "modes": self.modes,
            "config_options": self.config_options,
            "auto_approve": self.auto_approve,
        }

    def cancel_turn(self) -> None:
        if not self.closed and self.remote_session_id:
            try:
                self._send_notification("session/cancel", {"sessionId": self.remote_session_id})
            except Exception as exc:
                LOG.debug("ACP session/cancel failed (%s): %s", self.local_id, exc)
        # Release any waiting permission prompts so the turn can abort cleanly
        with self._perm_lock:
            perms = list(self._pending_permissions.values())
        for perm in perms:
            if perm.outcome is None:
                perm.outcome = {"outcome": "cancelled"}
            perm.event.set()

    def close(self) -> None:
        if self.closed and self._proc is None:
            return
        self.closed = True
        with self._perm_lock:
            perms = list(self._pending_permissions.values())
            self._pending_permissions.clear()
        for perm in perms:
            perm.outcome = {"outcome": "cancelled"}
            perm.event.set()

        proc = self._proc
        self._proc = None
        if proc is not None:
            _terminate_proc_group(proc)
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

        with self._req_lock:
            waiters = list(self._pending_responses.values())
            self._pending_responses.clear()
        for q in waiters:
            try:
                q.put_nowait({"error": {"code": -32000, "message": "ACP 会话已关闭"}})
            except queue.Full:
                pass
        with self._stream_lock:
            ev_q = self._active_event_queue
        if ev_q is not None:
            ev_q.put(None)

    def __del__(self) -> None:  # pragma: no cover - GC safety net
        try:
            self.close()
        except Exception:
            pass


class _ACPRPCError(RuntimeError):
    def __init__(self, message: str, *, code: Any = None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class ACPSessionManager:
    """Thread-safe manager for persistent ACP sessions and custom ACP agents."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, ACPSession] = {}

    # ------------------------------------------------------------------
    # Custom ACP Agent Persistence (~/.config/mujolab/acp_agents.json, 0600)
    # ------------------------------------------------------------------

    def _load_custom_agents(self) -> dict[str, dict[str, Any]]:
        path = _acp_config_file()
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        items = raw.get("agents") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                spec = validate_custom_agent_spec(
                    str(item.get("id") or ""),
                    str(item.get("name") or ""),
                    item.get("command"),
                    str(item.get("description") or ""),
                )
            except ValueError:
                continue
            out[spec["id"]] = spec
        return out

    def _save_custom_agents(self, agents: dict[str, dict[str, Any]]) -> None:
        path = _acp_config_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "agents": list(agents.values())}
        tmp = path.with_suffix(".json.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def register_custom_agent(
        self,
        *,
        agent_id: str,
        name: str,
        command: list[str],
        description: str = "",
    ) -> dict[str, Any]:
        spec = validate_custom_agent_spec(agent_id, name, command, description)
        with self._lock:
            customs = self._load_custom_agents()
            customs[spec["id"]] = spec
            self._save_custom_agents(customs)
        return self._describe_custom_agent(spec)

    def delete_custom_agent(self, agent_id: str) -> bool:
        raw = str(agent_id or "").strip().lower()
        if not raw:
            raise ValueError("请提供要删除的 agent id")
        canonical = raw if raw.startswith("custom:") else f"custom:{raw}"
        with self._lock:
            customs = self._load_custom_agents()
            if canonical not in customs:
                return False
            del customs[canonical]
            self._save_custom_agents(customs)
            return True

    def _describe_custom_agent(self, spec: dict[str, Any]) -> dict[str, Any]:
        cmd = list(spec["command"])
        exe = cmd[0]
        installed = False
        resolved_cmd: list[str] = []
        try:
            resolved_cmd = _resolve_command_argv(cmd)
            installed = True
        except (FileNotFoundError, ValueError):
            installed = False
        return {
            "id": spec["id"],
            "name": spec["name"],
            "binary": exe,
            "description": spec["description"],
            "installed": installed,
            "acp_supported": installed,
            "acp_command": resolved_cmd if installed else cmd,
            "command": cmd,
            "version": "",
            "install_hint": f"确保可执行文件 '{exe}' 可访问",
            "custom": True,
            "protocol": "acp",
        }

    # ------------------------------------------------------------------
    # Discovery & Resolution
    # ------------------------------------------------------------------

    def list_agents(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        from studio.agent.cli_bridge import CLI_AGENT_REGISTRY

        cli_by_id = {p["id"]: p for p in CLI_AGENT_REGISTRY.detect_all()}
        for spec in BUILTIN_ACP_SPECS:
            bin_path = find_cli_binary(spec.binary)
            ver = _probe_version(bin_path, spec.version_args) if bin_path else ""
            acp_cmd = [bin_path, *spec.args] if bin_path else []
            cli_meta = cli_by_id.get(spec.id, {})
            deprecated = bool(cli_meta.get("deprecated", False))
            status_reason = str(cli_meta.get("status_reason") or "")
            usable = bool(bin_path) and not deprecated
            out.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "binary": spec.binary,
                    "description": status_reason if deprecated and status_reason else spec.description,
                    "installed": bool(bin_path),
                    "usable": usable,
                    "deprecated": deprecated,
                    "status_reason": status_reason,
                    "acp_supported": bool(bin_path) and not deprecated,
                    "acp_command": acp_cmd,
                    "version": ver,
                    "install_hint": spec.install_hint,
                    "custom": False,
                    "protocol": "acp",
                }
            )
        with self._lock:
            customs = self._load_custom_agents()
        for cspec in customs.values():
            out.append(self._describe_custom_agent(cspec))
        return out

    def default_installed_agent_id(self) -> str | None:
        agents = self.list_agents()
        for agent in agents:
            if agent.get("installed") and agent.get("usable", True) and not agent.get("deprecated", False):
                return str(agent["id"])
        for agent in agents:
            if agent.get("installed"):
                return str(agent["id"])
        return None

    def resolve_agent_command(self, agent_id: str) -> tuple[str, str, list[str]]:
        key = str(agent_id or "").strip().lower()
        if not key:
            raise ValueError("请提供 agent_id")

        if key in _BUILTIN_ACP_MAP:
            spec = _BUILTIN_ACP_MAP[key]
            cmd = detect_builtin_acp_command(key)
            if not cmd:
                raise FileNotFoundError(
                    f"本机未检测到 {spec.name} ACP 可执行文件（{spec.binary}）。安装提示：{spec.install_hint}"
                )
            return spec.id, spec.name, cmd

        with self._lock:
            customs = self._load_custom_agents()
        custom_key = key if key.startswith("custom:") else f"custom:{key}"
        if custom_key in customs:
            cspec = customs[custom_key]
            return cspec["id"], cspec["name"], _resolve_command_argv(list(cspec["command"]))

        raise KeyError(f"未知 ACP Agent: {agent_id}")

    # ------------------------------------------------------------------
    # Session Management
    # ------------------------------------------------------------------

    def _prune_dead_sessions_locked(self) -> None:
        dead = [sid for sid, sess in self._sessions.items() if not sess.is_alive()]
        for sid in dead:
            sess = self._sessions.pop(sid, None)
            if sess is not None:
                sess.close()

    def create_session(
        self,
        agent_id: str,
        *,
        auto_approve: bool = False,
        studio_url: str | None = None,
        cwd: str | None = None,
        attach_mcp: bool = True,
        init_timeout_s: float = 25.0,
        session_timeout_s: float = 35.0,
    ) -> dict[str, Any]:
        canonical_id, display_name, argv = self.resolve_agent_command(agent_id)
        with self._lock:
            self._prune_dead_sessions_locked()
            if len(self._sessions) >= _MAX_SESSIONS:
                raise RuntimeError(f"活跃 ACP 会话数量已达上限（{_MAX_SESSIONS}），请先关闭旧会话")

        local_id = f"acp_{uuid.uuid4().hex[:12]}"
        sess = ACPSession(
            local_id=local_id,
            agent_id=canonical_id,
            agent_name=display_name,
            command=argv,
            cwd=cwd,
            studio_url=studio_url,
            auto_approve=auto_approve,
            attach_mcp=attach_mcp,
        )
        snapshot = sess.start(init_timeout_s=init_timeout_s, session_timeout_s=session_timeout_s)
        with self._lock:
            self._sessions[local_id] = sess
        return snapshot

    def get_session(self, session_id: str) -> ACPSession:
        sid = str(session_id or "").strip()
        with self._lock:
            sess = self._sessions.get(sid)
        if sess is None:
            raise KeyError(f"ACP 会话不存在: {session_id}")
        return sess

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            self._prune_dead_sessions_locked()
            sessions = list(self._sessions.values())
        return [s.snapshot() for s in sessions]

    def stream_prompt(
        self,
        session_id: str,
        text: str,
        *,
        workspace_context: dict[str, Any] | None = None,
        timeout_s: float = 300.0,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        sess = self.get_session(session_id)
        return sess.stream_prompt(text, workspace_context=workspace_context, timeout_s=timeout_s)

    def respond_permission(
        self,
        session_id: str,
        request_id: str,
        *,
        option_id: str | None = None,
        cancelled: bool = False,
        auto_approve_session: bool = False,
    ) -> dict[str, Any]:
        sess = self.get_session(session_id)
        return sess.respond_permission(
            request_id,
            option_id=option_id,
            cancelled=cancelled,
            auto_approve_session=auto_approve_session,
        )

    def set_config(self, session_id: str, config_id: str, value: Any) -> dict[str, Any]:
        sess = self.get_session(session_id)
        return sess.set_config(config_id, value)

    def cancel_turn(self, session_id: str) -> None:
        sess = self.get_session(session_id)
        sess.cancel_turn()

    def close_session(self, session_id: str) -> bool:
        sid = str(session_id or "").strip()
        with self._lock:
            sess = self._sessions.pop(sid, None)
        if sess is None:
            return False
        sess.close()
        return True

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            try:
                sess.close()
            except Exception:
                pass


ACP_MANAGER = ACPSessionManager()
atexit.register(ACP_MANAGER.close_all)
