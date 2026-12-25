"""Pluggable Local CLI Agent Bridge (Claude Code / Gemini CLI / Codex / OpenCode / External Software Agents).

Enables **zero-API-key** embodied AI research inside MujoLab by
bridging locally installed & authenticated CLI agents directly to Studio's
31 Sim-to-RL-to-Real & LeRobot dataset tools via MCP + live loopback proxy, while also
generating 1-click integration snippets for external software agents (Claude
Code, Cursor, Claude Desktop, Gemini CLI, Codex CLI, Orca, Sharkode, Magpie).
"""

from __future__ import annotations

import json
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from studio.core.config import ROOT_DIR, VENV_PYTHON

_EXTRA_BIN_DIRS: tuple[Path, ...] = (
    Path.home() / ".npm-global" / "bin",
    Path.home() / ".local" / "bin",
    Path.home() / ".cargo" / "bin",
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
    Path("/Applications/Orca.app/Contents/Resources/bin"),
)

_RESEARCH_SYSTEM_PROMPT = (
    "你是 MujoLab 的 AI 仿真助手，已通过 MCP 接入 31 个工具，覆盖实时物理仿真、"
    "多视角截图、逐关节力矩/限位诊断、域随机化鲁棒性扫描、MJCF/Sim2Sim 契约检查、"
    "轨迹质量检查、LeRobot v2.1/v3.0 数据集导出、本机/远程 GPU 算力、RL 训练与对比、"
    "策略压力测试、Sim2Real 部署检查与部署包导出（前缀 mcp__mujolab__*）。\n"
    "行为准则：\n"
    "1. 涉及查询遥测、切换机器人/重力/摩擦、推力扰动、运行 A/B 对照、多视角截图、关节诊断、DR 鲁棒性扫描、"
    "MJCF/契约检查、轨迹质量检查、LeRobot 数据集导出、检测环境/GPU 算力、规划/对比/评估 RL 策略、"
    "压力测试、Sim2Real 部署检查与真机导出时，必须直接调用对应的 MCP 工具获取真实数据，不编造指标。\n"
    "2. 工具返回结果后，用简洁、严谨的中文机器人工程语言总结实测数据与下一步建议；所有改动已实时同步至用户 3D 视口。"
)

RICH_CARD_TOOL_MAP: dict[str, str] = {
    "check_sim2real_readiness": "sim2real_readiness",
    "run_dr_robustness_sweep": "dr_robustness_sweep",
    "capture_sim_filmstrip": "sim_filmstrip",
    "compare_rl_runs": "rl_run_comparison",
    "run_ab_comparison": "ab_comparison",
    "diagnose_motion_feasibility": "motion_feasibility",
    "propose_rl_experiment": "rl_experiment_plan",
    "audit_mjcf_asset": "mjcf_audit",
    "audit_sim2sim_contract": "sim2sim_contract_audit",
}

MUTATING_SIM_TOOLS: frozenset[str] = frozenset(
    {
        "load_robot_model",
        "set_pd_gains",
        "set_physics_environment",
        "set_control_mode",
        "set_overlays",
        "focus_camera_on_joint",
        "play_action_or_motion",
        "apply_push_perturbation",
        "throw_physics_ball",
        "start_rl_training",
        "install_rl_policy",
    }
)


def _augmented_path() -> str:
    cur = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    extra = [str(d) for d in _EXTRA_BIN_DIRS if d.is_dir()]
    return os.pathsep.join(dict.fromkeys([*cur, *extra]))


def find_cli_binary(binary_name: str) -> str | None:
    """Locate a CLI executable across PATH and common user/Homebrew install dirs."""
    found = shutil.which(binary_name, path=_augmented_path())
    if found and Path(found).is_file():
        return str(Path(found))
    return None


def _probe_version(binary_path: str, version_args: tuple[str, ...] = ("--version",)) -> str:
    try:
        env = os.environ.copy()
        env["PATH"] = _augmented_path()
        proc = subprocess.run(
            [binary_path, *version_args],
            capture_output=True,
            text=True,
            timeout=4.0,
            env=env,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        if not out:
            return ""
        return out.splitlines()[0].strip()[:90]
    except Exception:
        return ""


def _validate_loopback_url(url: str | None) -> str:
    if not url:
        return ""
    parsed = urllib.parse.urlsplit(str(url).strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in ("127.0.0.1", "localhost"):
        return ""
    return f"http://{host}:{parsed.port}" if parsed.port else f"http://{host}"


def studio_python_executable() -> str:
    if VENV_PYTHON.is_file():
        return str(VENV_PYTHON)
    return sys.executable


def build_mcp_server_config(*, studio_url: str | None = None) -> dict[str, Any]:
    """Return a standard MCP ``mcpServers`` JSON object pointing to this workspace."""
    env: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    safe_url = _validate_loopback_url(studio_url)
    if safe_url:
        env["MUJOLAB_STUDIO_URL"] = safe_url
    return {
        "mcpServers": {
            "mujolab": {
                "command": studio_python_executable(),
                "args": ["-m", "studio.agent.mcp_server"],
                "cwd": str(ROOT_DIR),
                "env": env,
            }
        }
    }


def format_workspace_context(workspace_context: dict[str, Any] | None) -> str:
    """Format cross-tab workspace context as a compact header for agent prompts."""
    if not isinstance(workspace_context, dict) or not workspace_context:
        return ""

    def _pick(*keys: str) -> str:
        for k in keys:
            val = workspace_context.get(k)
            if val is not None:
                s = str(val).strip()
                if s:
                    return s[:120]
        return ""

    page = _pick("active_tab", "tab", "page", "view", "current_tab", "module_id")
    model = _pick("model_id", "current_model", "model")
    policy = _pick("policy_id", "selected_policy_id", "selected_policy")
    recent_exp = _pick("run_id", "selected_run_id", "latest_run_id", "recent_experiment", "experiment_id")
    exp_res = workspace_context.get("experiment_result") or workspace_context.get("latest_ab_result")
    if not any((page, model, policy, recent_exp)) and not isinstance(exp_res, dict):
        return ""
    lines = [
        f"当前页面: {page or '未指定'}, 当前模型: {model or '未指定'}",
        f"选中策略: {policy or '未指定'}, 最近实验: {recent_exp or '未指定'}",
    ]
    if isinstance(exp_res, dict):
        title = str(exp_res.get("title") or exp_res.get("experiment_id") or "").strip()
        winner = str(exp_res.get("winner_label") or exp_res.get("winner") or "").strip()
        if title or winner:
            lines.append(f"最近对照结果: {title or 'A/B 实验'}（胜出: {winner or '待分析'}）")
    return "\n".join(lines)


def _format_prompt_with_history(
    message: str,
    history: list[dict[str, Any]] | None,
    workspace_context: dict[str, Any] | None = None,
) -> str:
    clean_msg = str(message or "").strip()
    ctx_header = format_workspace_context(workspace_context)
    sections: list[str] = []
    if ctx_header:
        sections.append(ctx_header)

    if history:
        hist_lines: list[str] = ["以下是最近几轮对话上下文（供参考）："]
        for item in history[-6:]:
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if role not in ("user", "assistant") or not content:
                continue
            tag = "用户" if role == "user" else "助手"
            hist_lines.append(f"{tag}: {content[:600]}")
        if len(hist_lines) > 1:
            sections.append("\n".join(hist_lines))

    if not sections:
        return clean_msg
    sections.append(f"当前用户请求：{clean_msg}")
    return "\n\n".join(sections)


def _derive_tool_result_events(
    clean_name: str,
    tool_ok: bool,
    parsed: Any,
) -> list[tuple[str, dict[str, Any]]]:
    """Emit rich_card & state_sync SSE events for structured/mutating MCP tool results."""
    extra: list[tuple[str, dict[str, Any]]] = []
    if tool_ok and isinstance(parsed, dict):
        card_type = RICH_CARD_TOOL_MAP.get(clean_name)
        if card_type:
            if card_type in ("ab_comparison", "motion_feasibility") and isinstance(
                parsed.get("comparison_card"), dict
            ):
                card_data = dict(parsed["comparison_card"])
            else:
                card_data = {k: v for k, v in parsed.items() if k != "image_b64"}
            extra.append(
                (
                    "rich_card",
                    {
                        "card_type": card_type,
                        "tool": clean_name,
                        "data": card_data,
                    },
                )
            )
        if clean_name in MUTATING_SIM_TOOLS:
            extra.append(("state_sync", {"tool": clean_name}))
    return extra


def _extract_agent_cli_invocation(cmd_str: str) -> tuple[str, dict[str, Any]] | None:
    """Detect ``agent_cli.py call <tool_name> [json_args]`` inside shell commands."""
    if not cmd_str or "agent_cli.py" not in cmd_str:
        return None
    try:
        tokens = shlex.split(cmd_str)
    except ValueError:
        m = re.search(r"agent_cli\.py\s+call\s+([A-Za-z0-9_]+)", cmd_str)
        return (m.group(1), {}) if m else None
    for idx, tok in enumerate(tokens):
        if tok.endswith("agent_cli.py") and idx + 2 < len(tokens) and tokens[idx + 1] == "call":
            tool_name = tokens[idx + 2]
            raw_args = tokens[idx + 3] if idx + 3 < len(tokens) else "{}"
            parsed_args = _parse_json_maybe(raw_args)
            return tool_name, parsed_args if isinstance(parsed_args, dict) else {}
    return None


def _strip_mcp_prefix(name: str) -> str:
    for prefix in ("mcp__mujolab__", "mujolab__", "mujolab_studio__"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _parse_json_maybe(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}


@dataclass(frozen=True)
class CLIAgentInfo:
    id: str
    name: str
    binary: str
    description: str
    installed: bool
    binary_path: str
    version: str
    supports_mcp: bool
    supports_stream_json: bool
    install_hint: str
    mcp_setup_cmd: str
    acp_supported: bool = False
    acp_command: tuple[str, ...] = ()
    protocol: str = "cli"
    usable: bool = True
    deprecated: bool = False
    status_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "binary": self.binary,
            "description": self.description,
            "installed": self.installed,
            "binary_path": self.binary_path,
            "version": self.version,
            "supports_mcp": self.supports_mcp,
            "supports_stream_json": self.supports_stream_json,
            "install_hint": self.install_hint,
            "mcp_setup_cmd": self.mcp_setup_cmd,
            "acp_supported": self.acp_supported,
            "acp_command": list(self.acp_command),
            "protocol": self.protocol,
            "usable": self.usable,
            "deprecated": self.deprecated,
            "status_reason": self.status_reason,
        }


class CLIAgentProvider(ABC):
    """Pluggable provider contract for local CLI coding/research agents."""

    id: str
    name: str
    binary: str
    description: str
    supports_mcp: bool = True
    supports_stream_json: bool = True
    install_hint: str = ""

    def mcp_setup_command(self) -> str:
        py = studio_python_executable()
        return f"{py} -m studio.agent.mcp_server"

    def _probe_availability(self, binary_path: str) -> tuple[bool, bool, str]:
        """Return ``(usable, deprecated, status_reason)`` for an installed binary."""
        _ = binary_path
        return True, False, ""

    def detect(self) -> CLIAgentInfo:
        path = find_cli_binary(self.binary)
        ver = _probe_version(path) if path else ""
        usable, deprecated, status_reason = (
            self._probe_availability(path) if path else (False, False, "")
        )
        acp_cmd: list[str] = []
        try:
            from studio.agent.acp_client import detect_builtin_acp_command

            acp_cmd = detect_builtin_acp_command(self.id)
        except Exception:
            acp_cmd = []
        acp_supported = bool(acp_cmd) and not deprecated
        if acp_supported:
            protocol = "acp"
        elif self.supports_stream_json:
            protocol = "stream-json"
        else:
            protocol = "cli"
        return CLIAgentInfo(
            id=self.id,
            name=self.name,
            binary=self.binary,
            description=status_reason if deprecated and status_reason else self.description,
            installed=bool(path),
            binary_path=path or "",
            version=ver,
            supports_mcp=self.supports_mcp,
            supports_stream_json=self.supports_stream_json,
            install_hint=self.install_hint,
            mcp_setup_cmd=self.mcp_setup_command(),
            acp_supported=acp_supported,
            acp_command=tuple(acp_cmd),
            protocol=protocol,
            usable=usable,
            deprecated=deprecated,
            status_reason=status_reason,
        )

    @abstractmethod
    def build_command(
        self,
        binary_path: str,
        prompt: str,
        *,
        mcp_config_path: Path,
        model: str | None = None,
    ) -> list[str]:
        """Return safe argv list (never shell=True) to execute one prompt."""

    def build_env(self, *, studio_url: str | None = None) -> dict[str, str]:
        env = os.environ.copy()
        env["PATH"] = _augmented_path()
        env["PYTHONUNBUFFERED"] = "1"
        safe_url = _validate_loopback_url(studio_url)
        if safe_url:
            env["MUJOLAB_STUDIO_URL"] = safe_url
        return env

    def parse_output_line(self, line: str, state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """Parse one stdout line into zero or more ``(sse_event, payload)`` pairs."""
        stripped = line.strip()
        if not stripped:
            return []
        return [("delta", {"text": line})]


class AgyCLIProvider(CLIAgentProvider):
    """Local Antigravity CLI (``agy acp`` native ACP + ``agy -p --output-format stream-json``)."""

    id = "agy"
    name = "Antigravity CLI (AGY)"
    binary = "agy"
    description = "复用本机已登录的 Antigravity CLI（免 API Key），原生支持 ACP 持久化多轮会话与 31 个 MCP 仿真工具。"
    supports_mcp = True
    supports_stream_json = True
    install_hint = "安装 Antigravity CLI (agy)"

    def mcp_setup_command(self) -> str:
        py = studio_python_executable()
        return f'agy mcp add mujolab -- "{py}" -m studio.agent.mcp_server'

    def build_command(
        self,
        binary_path: str,
        prompt: str,
        *,
        mcp_config_path: Path,
        model: str | None = None,
    ) -> list[str]:
        _ = mcp_config_path
        py = studio_python_executable()
        cli_script = str(ROOT_DIR / "scripts" / "agent_cli.py")
        full_prompt = (
            f"{_RESEARCH_SYSTEM_PROMPT}\n"
            f"如未预先注册 MCP，可直接通过命令行调用工具：`{py} {cli_script} call <tool_name> '<json>'`。\n\n"
            f"{prompt}"
        )
        cmd = [
            binary_path,
            "-p",
            full_prompt,
            "--output-format",
            "stream-json",
            "--mode",
            "auto",
        ]
        if model and model.strip():
            cmd.extend(["--model", model.strip()])
        return cmd

    def parse_output_line(self, line: str, state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        stripped = line.strip()
        if not stripped:
            return []
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            state["emitted_text"] = True
            return [("delta", {"text": line})]
        if not isinstance(obj, dict):
            return []

        ev_event = str(obj.get("event") or "")
        # AGY CLI 1.6+ NDJSON protocol: {"event": "init" | "step_update" | "result", ...}
        if ev_event:
            if ev_event == "init":
                init_info = obj.get("init") if isinstance(obj.get("init"), dict) else {}
                perm_mode = str(init_info.get("permission_mode") or "").strip()
                msg = f"Antigravity CLI 已连接（{perm_mode or 'ready'}）…"
                return [("thinking", {"text": msg})]
            if ev_event == "step_update":
                su = obj.get("step_update") if isinstance(obj.get("step_update"), dict) else {}
                step_type = str(su.get("step_type") or "")
                step_state = str(su.get("state") or "").upper()
                step_idx = str(su.get("step_index") if su.get("step_index") is not None else "")
                events: list[tuple[str, dict[str, Any]]] = []
                if step_type == "thinking":
                    txt = str(su.get("thinking_delta") or su.get("text_delta") or su.get("text") or "").strip()
                    if txt:
                        events.append(("thinking", {"text": txt[:240]}))
                elif step_type == "tool":
                    raw_tname = str(su.get("tool_name") or "")
                    tinfo = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                    tname = _strip_mcp_prefix(raw_tname or str(tinfo.get("name") or "tool"))
                    tparams = tinfo.get("parameters") if isinstance(tinfo.get("parameters"), dict) else {}
                    if tname == "call_mcp_tool":
                        srv = str(tparams.get("ServerName") or "").lower()
                        inner_name = str(tparams.get("ToolName") or "").strip()
                        if srv == "mujolab" and inner_name:
                            tname = inner_name
                            inner_args = tparams.get("Arguments")
                            tparams = inner_args if isinstance(inner_args, dict) else {}
                    elif tname == "run_command" and isinstance(tparams.get("CommandLine"), str):
                        cli_hit = _extract_agent_cli_invocation(tparams["CommandLine"])
                        if cli_hit is not None:
                            tname, tparams = cli_hit
                    tid = f"agy_step_{step_idx}" if step_idx else f"agy_{len(state.get('tool_names', {}))}"
                    if step_state == "ACTIVE":
                        state.setdefault("tool_names", {})[tid] = tname
                        events.append(("tool_call", {"id": tid, "name": tname, "arguments": tparams}))
                    elif step_state in ("DONE", "FAILED", "ERROR"):
                        tname = state.get("tool_names", {}).get(tid, tname)
                        raw_out = tinfo.get("output")
                        parsed = _parse_json_maybe(raw_out) if raw_out is not None else {}
                        if not isinstance(parsed, dict):
                            parsed = {"ok": step_state == "DONE", "result": parsed}
                        tool_ok = step_state == "DONE" and bool(parsed.get("ok", True))
                        if tid not in state.get("tool_names", {}):
                            state.setdefault("tool_names", {})[tid] = tname
                            events.append(("tool_call", {"id": tid, "name": tname, "arguments": tparams}))
                        events.append(("tool_result", {"id": tid, "name": tname, "ok": tool_ok, "result": parsed}))
                        events.extend(_derive_tool_result_events(tname, tool_ok, parsed))
                elif step_type == "agent_response":
                    delta = su.get("text_delta")
                    if isinstance(delta, str) and delta:
                        state["emitted_text"] = True
                        events.append(("delta", {"text": delta}))
                elif step_type == "error":
                    err_txt = str(su.get("error") or su.get("message") or "Antigravity CLI 执行出错")
                    state["emitted_error"] = True
                    events.append(("error", {"error": err_txt}))
                return events
            if ev_event == "result":
                res = obj.get("result") if isinstance(obj.get("result"), dict) else {}
                status = str(res.get("status") or "").upper()
                resp_text = str(res.get("response") or "")
                err_text = str(res.get("error") or res.get("message") or "")
                if status in ("ERROR", "FAILED"):
                    state["emitted_error"] = True
                    return [("error", {"error": err_text or resp_text or "Antigravity CLI 执行返回错误"})]
                if resp_text and not state.get("emitted_text"):
                    state["emitted_text"] = True
                    return [("delta", {"text": resp_text})]
                return []
            if ev_event == "error":
                state["emitted_error"] = True
                return [("error", {"error": str(obj.get("message") or obj.get("error") or "Antigravity CLI 执行出错")})]
            return []

        ev_type = str(obj.get("type") or "")
        if ev_type == "system":
            model_name = obj.get("model") or ""
            return [("thinking", {"text": f"Antigravity CLI 已连接（{model_name or 'default'}）…"})]
        if ev_type == "thinking":
            txt = str(obj.get("text") or obj.get("thinking") or "").strip()
            return [("thinking", {"text": txt[:240]})] if txt else []
        if ev_type == "assistant":
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            content = msg.get("content") if isinstance(msg.get("content"), list) else []
            events: list[tuple[str, dict[str, Any]]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = str(block.get("type") or "")
                if btype == "thinking":
                    txt = str(block.get("thinking") or block.get("text") or "").strip()
                    if txt:
                        events.append(("thinking", {"text": txt[:240]}))
                elif btype == "tool_use":
                    raw_name = str(block.get("name") or "")
                    clean_name = _strip_mcp_prefix(raw_name)
                    tool_id = str(block.get("id") or "")
                    args = block.get("input") if isinstance(block.get("input"), dict) else {}
                    state.setdefault("tool_names", {})[tool_id] = clean_name
                    events.append(("tool_call", {"id": tool_id, "name": clean_name, "arguments": args}))
                elif btype == "text":
                    txt = str(block.get("text") or "")
                    if txt:
                        prefix = "\n\n" if state.get("emitted_text") and not txt.startswith("\n") else ""
                        state["emitted_text"] = True
                        events.append(("delta", {"text": prefix + txt}))
            return events
        if ev_type == "user":
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            content = msg.get("content") if isinstance(msg.get("content"), list) else []
            events = []
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                tool_id = str(block.get("tool_use_id") or "")
                clean_name = state.get("tool_names", {}).get(tool_id, "mcp_tool")
                raw_content = block.get("content")
                if isinstance(raw_content, list):
                    joined = "\n".join(
                        str(item.get("text") or "")
                        for item in raw_content
                        if isinstance(item, dict) and item.get("type") == "text"
                    )
                    parsed: Any = _parse_json_maybe(joined)
                else:
                    parsed = _parse_json_maybe(raw_content)
                if not isinstance(parsed, dict):
                    parsed = {"ok": not bool(block.get("is_error")), "result": parsed}
                tool_ok = not bool(block.get("is_error")) and bool(parsed.get("ok", True))
                events.append(("tool_result", {"id": tool_id, "name": clean_name, "ok": tool_ok, "result": parsed}))
                events.extend(_derive_tool_result_events(clean_name, tool_ok, parsed))
            return events
        if ev_type == "message" and obj.get("role") == "assistant":
            txt = str(obj.get("content") or obj.get("text") or "")
            if txt:
                state["emitted_text"] = True
                return [("delta", {"text": txt})]
        if ev_type == "delta":
            txt = str(obj.get("text") or "")
            if txt:
                state["emitted_text"] = True
                return [("delta", {"text": txt})]
        if ev_type == "result":
            is_err = bool(obj.get("is_error"))
            result_text = str(obj.get("result") or "")
            if is_err:
                state["emitted_error"] = True
                return [("error", {"error": result_text or "Antigravity CLI 执行返回错误"})]
            if result_text and not state.get("emitted_text"):
                state["emitted_text"] = True
                return [("delta", {"text": result_text})]
            return []
        if ev_type == "error":
            state["emitted_error"] = True
            return [("error", {"error": str(obj.get("message") or obj.get("error") or "Antigravity CLI 执行出错")})]
        return []


class ClaudeCodeCLIProvider(CLIAgentProvider):
    """Local Claude Code CLI (``claude -p --output-format stream-json --mcp-config``)."""

    id = "claude"
    name = "Claude Code CLI"
    binary = "claude"
    description = "复用本机已登录的 Claude Code（免 API Key），自动挂载 31 个 MCP 仿真、RL 训练、LeRobot 数据集与真机部署工具。"
    supports_mcp = True
    supports_stream_json = True
    install_hint = "npm install -g @anthropic-ai/claude-code && claude login"

    def mcp_setup_command(self) -> str:
        py = studio_python_executable()
        return f'claude mcp add mujolab -- "{py}" -m studio.agent.mcp_server'

    def build_command(
        self,
        binary_path: str,
        prompt: str,
        *,
        mcp_config_path: Path,
        model: str | None = None,
    ) -> list[str]:
        cmd = [
            binary_path,
            "-p",
            prompt,
            "--output-format",
            "stream-json",
            "--verbose",
            "--mcp-config",
            str(mcp_config_path),
            "--strict-mcp-config",
            "--allowedTools",
            "mcp__mujolab__*",
            "--append-system-prompt",
            _RESEARCH_SYSTEM_PROMPT,
        ]
        if model and model.strip():
            cmd.extend(["--model", model.strip()])
        return cmd

    def parse_output_line(self, line: str, state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        stripped = line.strip()
        if not stripped:
            return []
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            return []
        if not isinstance(obj, dict):
            return []

        events: list[tuple[str, dict[str, Any]]] = []
        ev_type = str(obj.get("type") or "")

        if ev_type == "system":
            subtype = str(obj.get("subtype") or "")
            if subtype == "init":
                mcp_servers = obj.get("mcp_servers") or []
                model_name = obj.get("model") or ""
                events.append(
                    (
                        "thinking",
                        {
                            "text": f"Claude Code 已连接（{model_name or 'default'}），已挂载 MCP 工具服务…",
                            "mcp_servers": mcp_servers,
                        },
                    )
                )
            return events

        if ev_type == "assistant":
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            content = msg.get("content") if isinstance(msg.get("content"), list) else []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = str(block.get("type") or "")
                if btype == "thinking":
                    txt = str(block.get("thinking") or "").strip()
                    if txt:
                        events.append(("thinking", {"text": txt[:240]}))
                elif btype == "tool_use":
                    raw_name = str(block.get("name") or "")
                    clean_name = _strip_mcp_prefix(raw_name)
                    tool_id = str(block.get("id") or "")
                    args = block.get("input") if isinstance(block.get("input"), dict) else {}
                    if clean_name == "ToolSearch":
                        state.setdefault("ignored_tool_ids", set()).add(tool_id)
                        events.append(("thinking", {"text": "正在检索 MCP 仿真/RL/Sim2Real 工具…"}))
                        continue
                    state.setdefault("tool_names", {})[tool_id] = clean_name
                    events.append(
                        (
                            "tool_call",
                            {
                                "id": tool_id,
                                "name": clean_name,
                                "arguments": args,
                            },
                        )
                    )
                elif btype == "text":
                    txt = str(block.get("text") or "")
                    if txt:
                        prefix = "\n\n" if state.get("emitted_text") and not txt.startswith("\n") else ""
                        state["emitted_text"] = True
                        events.append(("delta", {"text": prefix + txt}))
            return events

        if ev_type == "user":
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            content = msg.get("content") if isinstance(msg.get("content"), list) else []
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                tool_id = str(block.get("tool_use_id") or "")
                if tool_id in state.get("ignored_tool_ids", set()):
                    continue
                clean_name = state.get("tool_names", {}).get(tool_id, "mcp_tool")
                raw_content = block.get("content")
                parsed: Any = {}
                if isinstance(raw_content, list):
                    joined = "\n".join(
                        str(item.get("text") or "")
                        for item in raw_content
                        if isinstance(item, dict) and item.get("type") == "text"
                    )
                    parsed = _parse_json_maybe(joined)
                else:
                    parsed = _parse_json_maybe(raw_content)
                if not isinstance(parsed, dict):
                    parsed = {"ok": not bool(block.get("is_error")), "result": parsed}
                tool_ok = not bool(block.get("is_error")) and bool(parsed.get("ok", True))
                events.append(
                    (
                        "tool_result",
                        {
                            "id": tool_id,
                            "name": clean_name,
                            "ok": tool_ok,
                            "result": parsed,
                        },
                    )
                )
                events.extend(_derive_tool_result_events(clean_name, tool_ok, parsed))
            return events

        if ev_type == "result":
            is_err = bool(obj.get("is_error"))
            result_text = str(obj.get("result") or "")
            if is_err:
                state["emitted_error"] = True
                events.append(("error", {"error": result_text or "Claude Code 执行返回错误"}))
            elif result_text and not state.get("emitted_text"):
                state["emitted_text"] = True
                events.append(("delta", {"text": result_text}))
            return events

        return events


_GEMINI_DEPRECATION_MARKERS = (
    "no longer supported for gemini code assist for individuals",
    "unsupported_client",
    "migrate to the antigravity suite",
)


def _format_gemini_error(raw_text: str) -> str:
    lower = (raw_text or "").lower()
    if any(marker in lower for marker in _GEMINI_DEPRECATION_MARKERS):
        return (
            "Google 已停止支持个人版 Gemini CLI（UNSUPPORTED_CLIENT），"
            "官方建议迁移至 Antigravity。请直接在顶部下拉框切换到本机「Antigravity CLI (AGY)」。"
        )
    return raw_text or "Gemini CLI 执行出错"


_GEMINI_PROBE_CACHE: dict[str, tuple[float, tuple[bool, bool, str]]] = {}
_GEMINI_PROBE_INFLIGHT: set[str] = set()
_GEMINI_PROBE_CACHE_TTL_S = 600.0
_GEMINI_PROBE_LOCK = threading.Lock()


class GeminiCLIProvider(CLIAgentProvider):
    """Local Gemini CLI (``gemini -p <prompt> -o stream-json``)."""

    id = "gemini"
    name = "Gemini CLI"
    binary = "gemini"
    description = "复用本机已登录的 Google Gemini CLI（免 API Key），支持流式输出与 MCP/CLI 工具调用。"
    supports_mcp = True
    supports_stream_json = True
    install_hint = "npm install -g @google/gemini-cli && gemini"

    def _run_availability_probe(self, binary_path: str) -> tuple[bool, bool, str]:
        result: tuple[bool, bool, str] = (True, False, "")
        try:
            env = os.environ.copy()
            env["PATH"] = _augmented_path()
            proc = subprocess.run(
                [binary_path, "-p", "ping", "-o", "json"],
                capture_output=True,
                text=True,
                timeout=15.0,
                env=env,
                check=False,
            )
            combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".lower()
            if any(marker in combined for marker in _GEMINI_DEPRECATION_MARKERS):
                result = (
                    False,
                    True,
                    "Google 已停用个人版 Gemini CLI（提示迁移至 Antigravity），请改用「Antigravity CLI (AGY)」。",
                )
        except Exception:
            result = (True, False, "")
        with _GEMINI_PROBE_LOCK:
            _GEMINI_PROBE_CACHE[binary_path] = (time.monotonic(), result)
            _GEMINI_PROBE_INFLIGHT.discard(binary_path)
        try:
            CLI_AGENT_REGISTRY.invalidate_cache()
        except Exception:
            pass
        return result

    def _probe_availability(self, binary_path: str) -> tuple[bool, bool, str]:
        """Return cached Gemini CLI status immediately; warm the probe asynchronously."""
        now = time.monotonic()
        with _GEMINI_PROBE_LOCK:
            cached = _GEMINI_PROBE_CACHE.get(binary_path)
            if cached is not None and (now - cached[0]) < _GEMINI_PROBE_CACHE_TTL_S:
                return cached[1]
            if binary_path not in _GEMINI_PROBE_INFLIGHT:
                _GEMINI_PROBE_INFLIGHT.add(binary_path)
                threading.Thread(
                    target=self._run_availability_probe,
                    args=(binary_path,),
                    name="gemini-deprecation-probe",
                    daemon=True,
                ).start()
        return (True, False, "")

    def mcp_setup_command(self) -> str:
        py = studio_python_executable()
        return f'gemini mcp add mujolab "{py}" -m studio.agent.mcp_server'

    def build_command(
        self,
        binary_path: str,
        prompt: str,
        *,
        mcp_config_path: Path,
        model: str | None = None,
    ) -> list[str]:
        _ = mcp_config_path
        py = studio_python_executable()
        cli_script = str(ROOT_DIR / "scripts" / "agent_cli.py")
        augmented_prompt = (
            f"{_RESEARCH_SYSTEM_PROMPT}\n"
            f"如未预先配置 MCP，可直接通过命令行调用工具：`{py} {cli_script} call <tool_name> '<json>'`。\n\n"
            f"{prompt}"
        )
        cmd = [
            binary_path,
            "--yolo",
            "--skip-trust",
            "-p",
            augmented_prompt,
            "-o",
            "stream-json",
        ]
        if model and model.strip():
            cmd.extend(["-m", model.strip()])
        return cmd

    def parse_output_line(self, line: str, state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        stripped = line.strip()
        if not stripped:
            return []
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            return []
        if not isinstance(obj, dict):
            return []

        ev_type = str(obj.get("type") or "")
        if ev_type == "init":
            return [("thinking", {"text": f"Gemini CLI 已连接（{obj.get('model') or 'default'}）…"})]
        if ev_type == "message" and obj.get("role") == "assistant":
            txt = str(obj.get("content") or "")
            if txt:
                state["emitted_text"] = True
                return [("delta", {"text": txt})]
        if ev_type == "tool_use":
            raw_name = str(obj.get("tool_name") or obj.get("name") or "tool")
            name = _strip_mcp_prefix(raw_name)
            tid = str(obj.get("tool_id") or obj.get("id") or "")
            args = obj.get("parameters") if isinstance(obj.get("parameters"), dict) else {}
            if name in ("run_shell_command", "shell", "bash") and isinstance(args.get("command"), str):
                cli_hit = _extract_agent_cli_invocation(args["command"])
                if cli_hit is not None:
                    name, args = cli_hit
            state.setdefault("tool_names", {})[tid] = name
            return [("tool_call", {"id": tid, "name": name, "arguments": args})]
        if ev_type == "tool_result":
            tid = str(obj.get("tool_id") or obj.get("id") or "")
            name = state.get("tool_names", {}).get(tid, "tool")
            parsed = _parse_json_maybe(obj.get("output"))
            if not isinstance(parsed, dict):
                parsed = {"ok": obj.get("status") != "error", "result": parsed}
            tool_ok = obj.get("status") != "error" and bool(parsed.get("ok", True))
            events: list[tuple[str, dict[str, Any]]] = [
                (
                    "tool_result",
                    {
                        "id": tid,
                        "name": name,
                        "ok": tool_ok,
                        "result": parsed,
                    },
                )
            ]
            events.extend(_derive_tool_result_events(name, tool_ok, parsed))
            return events
        if ev_type == "error":
            state["emitted_error"] = True
            return [("error", {"error": _format_gemini_error(str(obj.get("message") or obj.get("error") or ""))})]
        return []


class CodexCLIProvider(CLIAgentProvider):
    """Local OpenAI Codex CLI (``codex exec --json``)."""

    id = "codex"
    name = "OpenAI Codex CLI"
    binary = "codex"
    description = "复用本机已登录的 Codex CLI（免单独填 API Key），支持非交互 exec 模式驱动仿真工具。"
    supports_mcp = True
    supports_stream_json = True
    install_hint = "npm install -g @openai/codex && codex login"

    def mcp_setup_command(self) -> str:
        py = studio_python_executable()
        return f'codex mcp add mujolab -- "{py}" -m studio.agent.mcp_server'

    def build_command(
        self,
        binary_path: str,
        prompt: str,
        *,
        mcp_config_path: Path,
        model: str | None = None,
    ) -> list[str]:
        py = studio_python_executable()
        cli_script = str(ROOT_DIR / "scripts" / "agent_cli.py")
        studio_url = ""
        try:
            cfg = json.loads(mcp_config_path.read_text(encoding="utf-8"))
            mcp_env = (((cfg.get("mcpServers") or {}).get("mujolab") or {}).get("env") or {})
            studio_url = str(
                mcp_env.get("MUJOLAB_STUDIO_URL")
                or mcp_env.get("ROBOTERA_STUDIO_URL")
                or ""
            )
        except Exception:
            studio_url = ""

        full_prompt = (
            f"{_RESEARCH_SYSTEM_PROMPT}\n"
            f"已挂载 MCP 服务 mujolab；如需要也可通过命令行调用：`{py} {cli_script} call <tool_name> '<json>'`。\n\n"
            f"{prompt}"
        )
        cmd = [
            binary_path,
            "exec",
            "--json",
            "-c",
            f"mcp_servers.mujolab.command={json.dumps(py)}",
            "-c",
            'mcp_servers.mujolab.args=["-m","studio.agent.mcp_server"]',
        ]
        if studio_url:
            cmd.extend(["-c", f"mcp_servers.mujolab.env.MUJOLAB_STUDIO_URL={json.dumps(studio_url)}"])
        if model and model.strip():
            cmd.extend(["-m", model.strip()])
        cmd.append(full_prompt)
        return cmd

    def parse_output_line(self, line: str, state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        stripped = line.strip()
        if not stripped:
            return []
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            state["emitted_text"] = True
            return [("delta", {"text": line})]
        if not isinstance(obj, dict):
            return []
        ev_type = str(obj.get("type") or "")
        item = obj.get("item") if isinstance(obj.get("item"), dict) else {}
        item_type = str(item.get("type") or "")

        if ev_type == "item.started" and item_type == "mcp_tool_call":
            tid = str(item.get("id") or "")
            name = _strip_mcp_prefix(str(item.get("tool") or item.get("name") or "mcp_tool"))
            args = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
            state.setdefault("tool_names", {})[tid] = name
            return [("tool_call", {"id": tid, "name": name, "arguments": args})]

        if ev_type == "item.completed" and item_type == "mcp_tool_call":
            tid = str(item.get("id") or "")
            name = _strip_mcp_prefix(
                str(item.get("tool") or item.get("name") or state.get("tool_names", {}).get(tid, "mcp_tool"))
            )
            events: list[tuple[str, dict[str, Any]]] = []
            if tid and tid not in state.get("tool_names", {}):
                args = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
                state.setdefault("tool_names", {})[tid] = name
                events.append(("tool_call", {"id": tid, "name": name, "arguments": args}))
            err = item.get("error")
            raw_res = item.get("result")
            if isinstance(raw_res, dict) and isinstance(raw_res.get("content"), list):
                joined = "\n".join(
                    str(c.get("text") or "")
                    for c in raw_res["content"]
                    if isinstance(c, dict) and c.get("type") == "text"
                )
                parsed = _parse_json_maybe(joined)
            else:
                parsed = _parse_json_maybe(raw_res if raw_res is not None else err)
            if not isinstance(parsed, dict):
                parsed = {"ok": err is None, "result": parsed}
            tool_ok = err is None and str(item.get("status") or "") != "failed" and bool(parsed.get("ok", True))
            events.append(("tool_result", {"id": tid, "name": name, "ok": tool_ok, "result": parsed}))
            events.extend(_derive_tool_result_events(name, tool_ok, parsed))
            return events

        if ev_type == "item.completed" and item_type == "command_execution":
            cmd_text = str(item.get("command") or "")
            cli_hit = _extract_agent_cli_invocation(cmd_text)
            if cli_hit is not None:
                name, args = cli_hit
                tid = str(item.get("id") or f"cmd_{len(state.get('tool_names', {}))}")
                parsed = _parse_json_maybe(item.get("aggregated_output") or item.get("output"))
                if not isinstance(parsed, dict):
                    parsed = {"ok": int(item.get("exit_code") or 0) == 0, "result": parsed}
                tool_ok = int(item.get("exit_code") or 0) == 0 and bool(parsed.get("ok", True))
                events = [
                    ("tool_call", {"id": tid, "name": name, "arguments": args}),
                    ("tool_result", {"id": tid, "name": name, "ok": tool_ok, "result": parsed}),
                ]
                events.extend(_derive_tool_result_events(name, tool_ok, parsed))
                return events
            return []

        if ev_type == "item.completed" and item_type == "agent_message":
            txt = str(item.get("text") or "")
            if txt:
                state["emitted_text"] = True
                return [("delta", {"text": txt})]

        if ev_type in ("error", "turn.failed"):
            state["emitted_error"] = True
            err_msg = (
                str((obj.get("error") or {}).get("message") or "")
                if isinstance(obj.get("error"), dict)
                else str(obj.get("message") or obj.get("error") or "Codex CLI 执行出错")
            )
            return [("error", {"error": err_msg or "Codex CLI 执行出错"})]
        return []


class OpenCodeCLIProvider(CLIAgentProvider):
    """Local OpenCode CLI (``opencode run``)."""

    id = "opencode"
    name = "OpenCode CLI"
    binary = "opencode"
    description = "开源终端 Coding Agent（OpenCode），通过 MCP 或 agent_cli.py 驱动本地仿真台。"
    supports_mcp = True
    supports_stream_json = False
    install_hint = "brew install sst/tap/opencode"

    def build_command(
        self,
        binary_path: str,
        prompt: str,
        *,
        mcp_config_path: Path,
        model: str | None = None,
    ) -> list[str]:
        _ = mcp_config_path
        py = studio_python_executable()
        cli_script = str(ROOT_DIR / "scripts" / "agent_cli.py")
        full_prompt = (
            f"{_RESEARCH_SYSTEM_PROMPT}\n"
            f"可通过命令行调用仿真工具：`{py} {cli_script} call <tool_name> '<json>'`。\n\n"
            f"{prompt}"
        )
        cmd = [binary_path, "run"]
        if model and model.strip():
            cmd.extend(["-m", model.strip()])
        cmd.append(full_prompt)
        return cmd


class CLIAgentRegistry:
    """Extensible registry of local CLI agent runners and external software bridges."""

    _DETECT_CACHE_TTL_S: float = 60.0

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._providers: dict[str, CLIAgentProvider] = {}
        self._detect_cache_key: tuple[str, tuple[str, ...], int] | None = None
        self._detect_cache_at: float = 0.0
        self._detect_cache_val: list[dict[str, Any]] | None = None
        for provider in (
            AgyCLIProvider(),
            ClaudeCodeCLIProvider(),
            GeminiCLIProvider(),
            CodexCLIProvider(),
            OpenCodeCLIProvider(),
        ):
            self.register(provider)

    def invalidate_cache(self) -> None:
        """Clear cached provider detection results."""
        with self._lock:
            self._detect_cache_key = None
            self._detect_cache_at = 0.0
            self._detect_cache_val = None

    def register(self, provider: CLIAgentProvider, *, replace: bool = True) -> None:
        with self._lock:
            if provider.id in self._providers and not replace:
                raise ValueError(f"CLI Agent provider '{provider.id}' 已存在")
            self._providers[provider.id] = provider
            self._detect_cache_key = None
            self._detect_cache_at = 0.0
            self._detect_cache_val = None

    def get(self, agent_id: str) -> CLIAgentProvider:
        key = str(agent_id or "").strip().lower()
        with self._lock:
            prov = self._providers.get(key)
        if prov is None:
            raise KeyError(f"未知本机 CLI Agent: {agent_id}（可选：{', '.join(self._providers)}）")
        return prov

    def detect_all(self, force: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            provs = list(self._providers.values())
            cache_key = (
                os.environ.get("PATH", ""),
                tuple(p.id for p in provs),
                id(find_cli_binary),
            )
            now = time.monotonic()
            if (
                not force
                and self._detect_cache_val is not None
                and self._detect_cache_key == cache_key
                and (now - self._detect_cache_at) < self._DETECT_CACHE_TTL_S
            ):
                return [
                    {**item, "acp_command": list(item.get("acp_command") or [])}
                    for item in self._detect_cache_val
                ]

        if len(provs) <= 1:
            detected = [p.detect().as_dict() for p in provs]
        else:
            with ThreadPoolExecutor(max_workers=min(6, len(provs))) as pool:
                detected = [info.as_dict() for info in pool.map(lambda p: p.detect(), provs)]

        with self._lock:
            self._detect_cache_key = cache_key
            self._detect_cache_at = time.monotonic()
            self._detect_cache_val = [
                {**item, "acp_command": list(item.get("acp_command") or [])}
                for item in detected
            ]
        return detected

    def default_installed_id(self) -> str | None:
        providers = self.detect_all()
        for info in providers:
            if info["installed"] and info.get("usable", True) and not info.get("deprecated", False):
                return str(info["id"])
        for info in providers:
            if info["installed"]:
                return str(info["id"])
        return None

    def get_external_integrations(self, *, studio_url: str | None = None) -> dict[str, Any]:
        """Generate copy-pasteable configs for Orca, Sharkode, Magpie, Cursor, Claude/Gemini/Codex."""
        py = studio_python_executable()
        mcp_cfg = build_mcp_server_config(studio_url=studio_url)
        cli_script = str(ROOT_DIR / "scripts" / "agent_cli.py")
        orca_bin = find_cli_binary("orca")
        return {
            "mcp_config_json": json.dumps(mcp_cfg, ensure_ascii=False, indent=2),
            "mcp_server_command": f'"{py}" -m studio.agent.mcp_server',
            "shell_cli_examples": {
                "list_tools": f'"{py}" "{cli_script}" tools',
                "telemetry": f'"{py}" "{cli_script}" call get_sim_telemetry',
                "moon_gravity": f'''"{py}" "{cli_script}" call set_physics_environment '{{"gravity_preset":"moon"}}' ''',
                "sim2real_check": f'''"{py}" "{cli_script}" call check_sim2real_readiness '{{"run_id":"l7_walk_v1"}}' ''',
            },
            "external_apps": [
                {
                    "id": "agy_cli",
                    "name": "Antigravity CLI (AGY · 原生 ACP)",
                    "detected": bool(find_cli_binary("agy")),
                    "detail": "原生支持标准 ACP 协议（agy acp）持久化多轮会话，可在 Studio 内零 Key 直接交互、实时切换模型/思考深度/权限模式并自动挂载 MCP 仿真工具。",
                    "command": f'agy mcp add mujolab -- "{py}" -m studio.agent.mcp_server',
                },
                {
                    "id": "claude_code",
                    "name": "Claude Code CLI",
                    "detected": bool(find_cli_binary("claude")),
                    "detail": "一行命令注册到 Claude Code 全局 MCP；支持在 Studio 内免 Key 直接对话，也可在终端通过多模态 MCP 实时操控 3D 视口。",
                    "command": f'claude mcp add mujolab -- "{py}" -m studio.agent.mcp_server',
                },
                {
                    "id": "cursor_claude_desktop",
                    "name": "Cursor / Claude Desktop (通用 MCP JSON)",
                    "detected": bool(
                        Path("/Applications/Cursor.app").exists()
                        or Path("/Applications/Claude.app").exists()
                        or find_cli_binary("cursor")
                    ),
                    "detail": "将下方标准 mcpServers JSON 贴入 Cursor (.cursor/mcp.json) 或 Claude Desktop (claude_desktop_config.json)，即可接入全部 33 个仿真/RL/配置工具。",
                    "command": f'"{py}" -m studio.agent.mcp_server --list-tools',
                },
                {
                    "id": "gemini_cli",
                    "name": "Gemini CLI",
                    "detected": bool(find_cli_binary("gemini")),
                    "detail": "一行命令注册到 Gemini CLI MCP，自动发现当前运行中的 Studio 仿真实例。",
                    "command": f'gemini mcp add mujolab "{py}" -m studio.agent.mcp_server',
                },
                {
                    "id": "codex_cli",
                    "name": "OpenAI Codex CLI",
                    "detected": bool(find_cli_binary("codex")),
                    "detail": "注册到 Codex CLI MCP 服务列表，支持在代码与仿真之间直接迭代 RL 奖励函数、导出 LeRobot 数据集与执行 Sim2Real 部署检查。",
                    "command": f'codex mcp add mujolab -- "{py}" -m studio.agent.mcp_server',
                },
                {
                    "id": "orca_sharkode_magpie",
                    "name": "Orca / Sharkode / Magpie / 通用 Shell CLI",
                    "detected": bool(orca_bin),
                    "detail": (
                        f"已检测到本机 Orca ({orca_bin})；将下方 MCP JSON 加入客户端配置，或直接让任意 Shell Agent 调用 agent_cli.py 实时操控当前 3D 视口。"
                        if orca_bin
                        else "通用 MCP / Shell CLI 协议：适用于 Orca、Sharkode、Magpie 或任意自建自动化脚本直接调用 agent_cli.py。"
                    ),
                    "command": f'"{py}" "{cli_script}" call get_sim_telemetry',
                },
            ],
        }

    def stream_chat(
        self,
        agent_id: str,
        message: str,
        *,
        history: list[dict[str, Any]] | None = None,
        workspace_context: dict[str, Any] | None = None,
        studio_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 180.0,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Spawn a local CLI agent with live Studio MCP config and yield SSE events."""
        provider = self.get(agent_id)
        info = provider.detect()
        if not info.installed or not info.binary_path:
            yield (
                "error",
                {
                    "error": f"本机未检测到 {provider.name}（{provider.binary}）。安装提示：{provider.install_hint}",
                },
            )
            yield ("done", {"mode": "cli_error", "agent_id": provider.id})
            return

        prompt = _format_prompt_with_history(message, history, workspace_context=workspace_context)
        safe_url = _validate_loopback_url(studio_url)
        mcp_cfg = build_mcp_server_config(studio_url=safe_url)

        yield (
            "meta",
            {
                "mode": "cli_agent",
                "agent_id": provider.id,
                "agent_name": provider.name,
                "version": info.version,
                "live_studio_url": safe_url or "in_process",
            },
        )
        yield ("thinking", {"text": f"正在通过本机 {provider.name}（免 API Key）建立 MCP 工具会话…"})

        tmp_file = tempfile.NamedTemporaryFile(
            mode="w",
            prefix="mujolab_mcp_",
            suffix=".json",
            encoding="utf-8",
            delete=False,
        )
        mcp_path = Path(tmp_file.name)
        proc: subprocess.Popen[str] | None = None
        state: dict[str, Any] = {"emitted_text": False, "tool_names": {}}
        stderr_lines: list[str] = []

        def _terminate_proc_group(p: subprocess.Popen[str]) -> None:
            if p.poll() is not None:
                return
            try:
                if hasattr(os, "killpg"):
                    os.killpg(p.pid, signal.SIGTERM)
                else:
                    p.terminate()
            except OSError:
                try:
                    p.terminate()
                except OSError:
                    pass
            try:
                p.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    if hasattr(os, "killpg"):
                        os.killpg(p.pid, signal.SIGKILL)
                    else:
                        p.kill()
                except OSError:
                    try:
                        p.kill()
                    except OSError:
                        pass

        try:
            json.dump(mcp_cfg, tmp_file, ensure_ascii=False, indent=2)
            tmp_file.close()

            cmd = provider.build_command(
                info.binary_path,
                prompt,
                mcp_config_path=mcp_path,
                model=model,
            )
            env = provider.build_env(studio_url=safe_url)

            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )

            line_q: queue.Queue[str | None] = queue.Queue()

            def _drain_stdout(pipe: Any) -> None:
                try:
                    for out_line in pipe:
                        line_q.put(out_line)
                except Exception:
                    pass
                finally:
                    line_q.put(None)

            def _drain_stderr(pipe: Any) -> None:
                try:
                    for err_line in pipe:
                        txt = err_line.strip()
                        if txt and len(stderr_lines) < 40:
                            stderr_lines.append(txt)
                except Exception:
                    pass

            stdout_thread = threading.Thread(target=_drain_stdout, args=(proc.stdout,), daemon=True)
            stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr,), daemon=True)
            stdout_thread.start()
            stderr_thread.start()

            effective_timeout = max(0.5, float(timeout_s))
            deadline = time.monotonic() + effective_timeout
            timed_out = False
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    timed_out = True
                    _terminate_proc_group(proc)
                    state["emitted_error"] = True
                    yield ("error", {"error": f"{provider.name} 执行超时（>{effective_timeout:g}s）"})
                    break
                try:
                    raw_line = line_q.get(timeout=min(0.25, remaining))
                except queue.Empty:
                    if proc.poll() is not None and not stdout_thread.is_alive():
                        break
                    continue
                if raw_line is None:
                    break
                for ev_name, ev_data in provider.parse_output_line(raw_line, state):
                    yield (ev_name, ev_data)

            try:
                rc = proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                _terminate_proc_group(proc)
                rc = proc.poll() if proc.poll() is not None else -9
            stdout_thread.join(timeout=1.5)
            stderr_thread.join(timeout=1.5)

            if not timed_out and rc != 0 and not state.get("emitted_text") and not state.get("emitted_error"):
                err_tail = " | ".join(stderr_lines[-4:]) if stderr_lines else f"进程退出码 {rc}"
                if provider.id == "gemini":
                    err_tail = _format_gemini_error(err_tail)
                yield ("error", {"error": f"{provider.name} 执行失败：{err_tail}"})
            yield (
                "done",
                {
                    "mode": "cli_agent",
                    "agent_id": provider.id,
                    "exit_code": rc,
                    "timed_out": timed_out,
                },
            )
        except GeneratorExit:
            if proc is not None:
                _terminate_proc_group(proc)
            raise
        except Exception as exc:
            yield ("error", {"error": f"调用 {provider.name} 失败：{type(exc).__name__}: {exc}"})
            yield ("done", {"mode": "cli_error", "agent_id": provider.id})
        finally:
            if proc is not None:
                _terminate_proc_group(proc)
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
            try:
                mcp_path.unlink(missing_ok=True)
            except OSError:
                pass


CLI_AGENT_REGISTRY = CLIAgentRegistry()
