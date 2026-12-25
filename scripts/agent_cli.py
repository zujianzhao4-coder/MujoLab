#!/usr/bin/env python3
"""Universal shell CLI bridge for MujoLab (Orca / Sharkode / Magpie / scripts).

Automatically discovers a running local MujoLab instance (``MUJOLAB_STUDIO_URL``
or ``~/.config/mujolab/live_server.json``) so every tool call
drives the user's open 3D viewport in real time, and seamlessly falls back to
in-process headless execution when no Studio GUI is running.

Examples:
    ./.venv/bin/python scripts/agent_cli.py status
    ./.venv/bin/python scripts/agent_cli.py tools
    ./.venv/bin/python scripts/agent_cli.py call get_sim_telemetry
    ./.venv/bin/python scripts/agent_cli.py call set_physics_environment '{"gravity_preset":"moon"}'
    ./.venv/bin/python scripts/agent_cli.py call check_sim2real_readiness '{"run_id":"l7_walk_v1"}'
    ./.venv/bin/python scripts/agent_cli.py mcp-config
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio.agent.cli_bridge import CLI_AGENT_REGISTRY, build_mcp_server_config  # noqa: E402
from studio.agent.mcp_server import (  # noqa: E402
    LiveProxyExecutor,
    _validate_loopback_studio_url,
    discover_live_studio_url,
)
from studio.agent.research_tools import get_mcp_tools  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MujoLab 通用 Agent CLI（支持实时联动运行中 3D 仿真台）"
    )
    parser.add_argument(
        "--studio-url",
        default=None,
        help="可选指定运行中的本地 Studio URL（如 http://127.0.0.1:8765）；默认自动发现",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="查看当前运行的 Studio 实例与本机可用 CLI Agent")
    sub.add_parser("tools", help="列出全部 31 个 Agent-to-Sim-to-Real 工具名称与简介")
    sub.add_parser("mcp-config", help="输出可直接粘贴到 Orca / Sharkode / Magpie / Cursor 的 MCP JSON")

    p_call = sub.add_parser("call", help="直接执行一个工具并输出 JSON 结果")
    p_call.add_argument("tool_name", help="工具名（如 get_sim_telemetry / set_physics_environment）")
    p_call.add_argument("args_json", nargs="?", default="{}", help="JSON 参数对象字符串（默认 {}）")

    args = parser.parse_args(argv)

    explicit_url: str | None = None
    if args.studio_url:
        explicit_url = _validate_loopback_studio_url(args.studio_url)
        if not explicit_url:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"非法 --studio-url（仅允许 http://127.0.0.1:<port> 或 http://localhost:<port>）: {args.studio_url}",
                    },
                    ensure_ascii=False,
                )
            )
            return 2

    if args.cmd == "status":
        live_url = explicit_url or discover_live_studio_url()
        out = {
            "ok": True,
            "live_studio_url": live_url,
            "mode": "live_proxy" if live_url else "headless_in_process",
            "cli_agents": CLI_AGENT_REGISTRY.detect_all(),
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "tools":
        tools = [
            {"name": t["name"], "description": t.get("description", "")}
            for t in get_mcp_tools()
        ]
        print(json.dumps({"ok": True, "count": len(tools), "tools": tools}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "mcp-config":
        live_url = explicit_url or discover_live_studio_url()
        print(json.dumps(build_mcp_server_config(studio_url=live_url), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "call":
        try:
            tool_args = json.loads(args.args_json)
            if not isinstance(tool_args, dict):
                raise ValueError("参数必须是 JSON 对象")
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"非法 JSON 参数: {exc}"}, ensure_ascii=False))
            return 2

        executor = LiveProxyExecutor(studio_url=explicit_url)
        try:
            result = executor.execute(args.tool_name, tool_args)
        finally:
            executor.close()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("ok", True) else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
