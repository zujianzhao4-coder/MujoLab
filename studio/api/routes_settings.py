"""FastAPI routes for persistent workspace settings, JSON schema, and external integrations."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request

from studio.agent.cli_bridge import CLI_AGENT_REGISTRY
from studio.agent.mcp_server import discover_live_studio_url, live_server_file
from studio.agent.research_tools import get_all_tools
from studio.api import routes_terminal
from studio.core.cloud_sync import get_cloud_status
from studio.core.config import EXPORTS_DIR, MODELS_DIR, MOTIONS_DIR, POLICIES_DIR
from studio.core.settings import (
    export_json_schema,
    get_effective_settings,
    get_settings_snapshot,
    patch_settings,
    replace_settings_raw,
    reset_settings,
    settings_config_dir,
    validate_webhook_url,
)
from studio.core.version import APP_VERSION

from .state import AppState


def apply_simulation_defaults_to_studio(st: AppState, effective: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Push persisted ``simulation.*`` defaults into the live MuJoCo Studio engine."""
    eff = effective or get_effective_settings()
    sim_cfg = eff.get("simulation") or {}
    studio = st.ensure_studio()
    applied: dict[str, Any] = {}

    model_id = str(sim_cfg.get("default_model_id") or "").strip()
    if model_id and model_id != getattr(studio, "model_id", None):
        try:
            with studio.lock:
                studio.load_model(model_id)
            applied["model_id"] = model_id
        except Exception as exc:
            applied["model_id_error"] = str(exc)

    mode = str(sim_cfg.get("default_control_mode") or "").strip()
    if mode and hasattr(studio, "set_mode"):
        try:
            with studio.lock:
                studio.set_mode(mode)
            applied["control_mode"] = mode
        except Exception as exc:
            applied["control_mode_error"] = str(exc)

    kp = sim_cfg.get("default_kp")
    kd = sim_cfg.get("default_kd")
    speed = sim_cfg.get("sim_speed")
    param_kwargs: dict[str, Any] = {}
    if kp is not None:
        param_kwargs["kp"] = float(kp)
    if kd is not None:
        param_kwargs["kd"] = float(kd)
    if speed is not None:
        param_kwargs["speed"] = float(speed)
    if param_kwargs and hasattr(studio, "set_params"):
        try:
            with studio.lock:
                studio.set_params(**param_kwargs)
            applied.update(param_kwargs)
        except Exception as exc:
            applied["params_error"] = str(exc)

    grav = str(sim_cfg.get("default_gravity_preset") or "").strip()
    surf = str(sim_cfg.get("default_surface_preset") or "").strip()
    if (grav or surf) and hasattr(studio, "set_environment"):
        try:
            env_kwargs: dict[str, Any] = {}
            if grav:
                env_kwargs["gravity_preset"] = grav
            if surf:
                env_kwargs["surface_preset"] = surf
            studio.set_environment(**env_kwargs)
            applied.update(env_kwargs)
        except Exception as exc:
            applied["environment_error"] = str(exc)

    return applied


def _inspect_path(raw: str, fallback: Path) -> dict[str, Any]:
    target = Path(raw).expanduser() if raw else fallback
    exists = target.exists()
    return {
        "configured": raw,
        "resolved": str(target),
        "using_custom": bool(raw),
        "exists": exists,
        "is_dir": target.is_dir() if exists else False,
    }


def _resolve_base_url(request: Request) -> str:
    base = str(request.base_url).rstrip("/")
    if base.startswith("http://127.0.0.1:") or base.startswith("http://localhost:"):
        return base
    return discover_live_studio_url() or base or "http://127.0.0.1:8765"


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return get_settings_snapshot()

    @router.get("/api/settings/schema")
    def api_get_settings_schema() -> dict[str, Any]:
        return export_json_schema()

    @router.patch("/api/settings")
    def api_patch_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="请求体必须为 JSON 对象")
        body = dict(payload)
        apply_to_sim = bool(body.pop("apply_to_sim", False))
        patch_data = body.get("patch") if isinstance(body.get("patch"), dict) and len(body) == 1 else body
        try:
            snap = patch_settings(patch_data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"写入 settings.json 失败: {exc}") from exc

        applied_sim: dict[str, Any] = {}
        if apply_to_sim:
            applied_sim = apply_simulation_defaults_to_studio(st, snap["effective"])
        return {**snap, "applied_sim": applied_sim}

    @router.put("/api/settings/raw")
    def api_put_settings_raw(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="请求体必须为 JSON 对象")
        raw_obj: Any = payload.get("settings")
        if raw_obj is None and isinstance(payload.get("raw_json"), str):
            try:
                raw_obj = json.loads(payload["raw_json"])
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"JSON 语法错误 (行 {exc.lineno}, 列 {exc.colno}): {exc.msg}") from exc
        if raw_obj is None:
            raw_obj = payload
        if not isinstance(raw_obj, dict):
            raise HTTPException(status_code=400, detail="settings.json 根节点必须为 JSON 对象")
        try:
            return replace_settings_raw(raw_obj)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"保存 settings.json 失败: {exc}") from exc

    @router.post("/api/settings/reset")
    def api_reset_settings(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        section = data.get("section")
        keys = data.get("keys")
        if section is not None:
            section = str(section).strip() or None
        if keys is not None and not isinstance(keys, list):
            raise HTTPException(status_code=400, detail="keys 必须为字符串数组")
        try:
            return reset_settings(
                section=section,
                keys=[str(k) for k in keys] if isinstance(keys, list) else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/settings/apply_sim_defaults")
    def api_apply_sim_defaults() -> dict[str, Any]:
        eff = get_effective_settings()
        applied = apply_simulation_defaults_to_studio(st, eff)
        return {
            "ok": True,
            "applied": applied,
            "state": st.ensure_studio().state(light=True),
        }

    @router.get("/api/settings/integrations")
    def api_get_integrations(request: Request) -> dict[str, Any]:
        base_url = _resolve_base_url(request)
        ws_base = base_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        eff = get_effective_settings()
        integ_cfg = eff.get("integrations") or {}
        all_tools = get_all_tools()
        mcp_integ = CLI_AGENT_REGISTRY.get_external_integrations(studio_url=base_url)

        rest_catalog = [
            {
                "group": "Settings & Schema",
                "method": "GET / PATCH / PUT",
                "path": "/api/settings",
                "description": "读写持久化工作台配置（支持点分键与 settings.json 源码替换）",
            },
            {
                "group": "Settings & Schema",
                "method": "GET",
                "path": "/api/settings/schema",
                "description": "标准 JSON Schema (draft-2020-12) 供外部编辑器与 CI 校验",
            },
            {
                "group": "Unified Agent Tools",
                "method": "GET",
                "path": "/api/agent/tools",
                "description": f"获取全部 {len(all_tools)} 个 OpenAI / MCP 统一工具定义",
            },
            {
                "group": "Unified Agent Tools",
                "method": "POST",
                "path": "/api/agent/execute",
                "description": "通过 HTTP 直接调用任意 MuJoCo / RL / Sim2Real / Settings 工具",
            },
            {
                "group": "Simulation & Telemetry",
                "method": "GET / POST",
                "path": "/api/sim/state · /api/sim/telemetry · /api/sim/environment",
                "description": "读取实时物理遥测、切换模型、设置重力/地面摩擦与外力扰动",
            },
            {
                "group": "Simulation & Telemetry",
                "method": "WS",
                "path": "/ws/sim",
                "description": "低延迟双向 WebSocket 3D 帧流（支持实时操控关节与推力）",
            },
            {
                "group": "RL & Sim2Real",
                "method": "GET / POST",
                "path": "/api/sim2real/check/{run_id} · /api/sim2real/export/{run_id}",
                "description": "运行 7 项部署门禁校验并导出 4 种硬件 SDK 真机部署 Zip 包",
            },
            {
                "group": "Compute & Datasets",
                "method": "GET / POST",
                "path": "/api/rl/compute/targets · /api/datasets/lerobot",
                "description": "管理远程 SSH/Colab 算力节点与 LeRobot v2.1/v3.0 数据集导出",
            },
        ]

        curl_snippets = {
            "get_settings": f'curl -s "{base_url}/api/settings" | python3 -m json.tool',
            "patch_setting": (
                f'curl -s -X PATCH "{base_url}/api/settings" '
                f'-H "Content-Type: application/json" '
                f"""-d '{{"simulation.default_kp": 140, "apply_to_sim": true}}'"""
            ),
            "execute_tool": (
                f'curl -s -X POST "{base_url}/api/agent/execute" '
                f'-H "Content-Type: application/json" '
                f"""-d '{{"tool": "get_sim_telemetry", "arguments": {{}}}}'"""
            ),
            "sim2real_check": f'curl -s "{base_url}/api/sim2real/check/l7_shanshenbu_v3"',
        }

        python_snippet = (
            "import urllib.request, json\n\n"
            f'BASE = "{base_url}"\n'
            "def call_tool(tool: str, arguments: dict | None = None) -> dict:\n"
            '    req = urllib.request.Request(\n'
            '        f"{BASE}/api/agent/execute",\n'
            '        data=json.dumps({"tool": tool, "arguments": arguments or {}}).encode(),\n'
            '        headers={"Content-Type": "application/json"},\n'
            '        method="POST",\n'
            "    )\n"
            "    with urllib.request.urlopen(req, timeout=30) as resp:\n"
            "        return json.loads(resp.read().decode())\n\n"
            'print(call_tool("get_sim_telemetry"))\n'
            'print(call_tool("set_physics_environment", {"gravity_preset": "moon"}))\n'
        )

        return {
            "ok": True,
            "version": APP_VERSION,
            "endpoints": {
                "base_url": base_url,
                "ws_sim_url": f"{ws_base}/ws/sim",
                "openapi_url": f"{base_url}/openapi.json",
                "docs_url": f"{base_url}/docs",
                "health_url": f"{base_url}/api/health",
                "settings_url": f"{base_url}/api/settings",
                "settings_schema_url": f"{base_url}/api/settings/schema",
                "agent_tools_url": f"{base_url}/api/agent/tools",
                "agent_execute_url": f"{base_url}/api/agent/execute",
            },
            "rest_catalog": rest_catalog,
            "mcp": {
                "live_server_file": str(live_server_file()),
                "live_studio_url": base_url,
                "tool_count": len(all_tools),
                **mcp_integ,
            },
            "snippets": {
                "curl": curl_snippets,
                "python": python_snippet,
            },
            "paths": {
                "config_dir": str(settings_config_dir()),
                "models_dir": _inspect_path(str(integ_cfg.get("custom_models_dir") or ""), MODELS_DIR),
                "exports_dir": _inspect_path(str(integ_cfg.get("custom_exports_dir") or ""), EXPORTS_DIR),
                "motions_dir": str(MOTIONS_DIR),
                "policies_dir": str(POLICIES_DIR),
            },
            "cloud": get_cloud_status(exports_dir=st.exports_dir),
            "security": {
                "remote_terminal_enabled": os.environ.get(routes_terminal.REMOTE_TERMINAL_ENV) == "1",
                "webhook_configured": bool(str(integ_cfg.get("webhook_url") or "").strip()),
                "mcp_auto_discover": bool(integ_cfg.get("mcp_auto_discover_live_studio", True)),
            },
        }

    @router.post("/api/settings/webhook/test")
    def api_test_webhook(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        eff = get_effective_settings()
        raw_url = str(data.get("webhook_url") or (eff.get("integrations") or {}).get("webhook_url") or "").strip()
        if not raw_url:
            raise HTTPException(status_code=400, detail="请先配置 webhook_url")
        try:
            url = validate_webhook_url(raw_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        event_body = json.dumps(
            {
                "event": "mujolab.webhook.test",
                "version": APP_VERSION,
                "timestamp": time.time(),
                "message": "MujoLab webhook connectivity test",
            },
            ensure_ascii=False,
        ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=event_body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": f"MujoLab/{APP_VERSION}",
                "X-MujoLab-Event": "mujolab.webhook.test",
            },
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                status = int(getattr(resp, "status", 200))
                latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
                return {"ok": 200 <= status < 300, "status_code": status, "latency_ms": latency_ms, "url": url}
        except urllib.error.HTTPError as exc:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            return {
                "ok": False,
                "status_code": int(exc.code),
                "latency_ms": latency_ms,
                "error": f"HTTP {exc.code}: {exc.reason}",
                "url": url,
            }
        except Exception as exc:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            return {
                "ok": False,
                "status_code": None,
                "latency_ms": latency_ms,
                "error": f"{type(exc).__name__}: {exc}",
                "url": url,
            }

    return router
