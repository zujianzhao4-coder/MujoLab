"""FastAPI routes for Sim2Real Readiness Gate, Hardware Bundle Export, and Research Agent Tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import StreamingResponse

from studio.agent.acp_client import ACP_MANAGER
from studio.agent.cli_bridge import CLI_AGENT_REGISTRY
from studio.agent.mcp_server import discover_live_studio_url
from studio.nl.controller import redact_secrets
from studio.agent.research_tools import (
    RESEARCH_TOOLS,
    ResearchAgentExecutor,
    get_all_tools,
    get_mcp_tools,
    get_research_pipeline_state,
)
from studio.rl.sim2real import (
    DEFAULT_RL_OUTPUTS_DIR,
    SIM2REAL_TARGETS,
    evaluate_sim2real_readiness,
    export_sim2real_bundle,
)

from .state import AppState


def _resolve_rl_outputs_dir(st: AppState) -> Path:
    rl_mgr = getattr(st, "rl_manager", None)
    out_dir = getattr(rl_mgr, "outputs_dir", None)
    return Path(out_dir) if out_dir else DEFAULT_RL_OUTPUTS_DIR


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    # ------------------------------------------------------------------
    # Sim2Real Readiness Gate & Hardware Deployment Exporter
    # ------------------------------------------------------------------
    @router.get("/api/sim2real/targets")
    def sim2real_targets() -> dict[str, Any]:
        return {
            "ok": True,
            "count": len(SIM2REAL_TARGETS),
            "target_ids": list(SIM2REAL_TARGETS.keys()),
            "targets": [dict(v) for v in SIM2REAL_TARGETS.values()],
        }

    def _run_readiness_check(run_id: str) -> dict[str, Any]:
        try:
            return evaluate_sim2real_readiness(
                run_id,
                rl_outputs_dir=_resolve_rl_outputs_dir(st),
                policies_dir=st.policies_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/sim2real/check/{run_id:path}")
    def sim2real_check_get(run_id: str) -> dict[str, Any]:
        return _run_readiness_check(run_id)

    @router.post("/api/sim2real/check/{run_id:path}")
    def sim2real_check_post(run_id: str) -> dict[str, Any]:
        return _run_readiness_check(run_id)

    @router.post("/api/sim2real/export/{run_id:path}")
    def sim2real_export(
        run_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        data = payload or {}
        target_sdk = str(data.get("target_sdk") or "generic_onnx").strip()
        try:
            return export_sim2real_bundle(
                run_id,
                target_sdk=target_sdk,
                exports_dir=st.exports_dir,
                rl_outputs_dir=_resolve_rl_outputs_dir(st),
                policies_dir=st.policies_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Unified Research Agent Tools & Pipeline Status
    # ------------------------------------------------------------------
    @router.get("/api/agent/tools")
    def agent_tools() -> dict[str, Any]:
        all_tools = get_all_tools()
        mcp_tools = get_mcp_tools()
        return {
            "ok": True,
            "count": len(all_tools),
            "research_tools_count": len(RESEARCH_TOOLS),
            "sim_tools_count": len(all_tools) - len(RESEARCH_TOOLS),
            "tools": all_tools,
            "mcp_tools": mcp_tools,
        }

    @router.post("/api/agent/execute")
    def agent_execute(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        tool_name = str(payload.get("tool") or "").strip()
        if not tool_name:
            raise HTTPException(status_code=400, detail="请提供 tool 名称")
        arguments = payload.get("arguments")
        if arguments is not None and not isinstance(arguments, dict):
            raise HTTPException(status_code=400, detail="arguments 必须是 JSON 对象")

        executor = ResearchAgentExecutor(st)
        result = executor.execute(tool_name, arguments or {})
        return {"tool": tool_name, **result}

    @router.get("/api/agent/pipeline")
    def agent_pipeline() -> dict[str, Any]:
        return get_research_pipeline_state(st)

    # ------------------------------------------------------------------
    # Local CLI Agent Bridge (Zero-API-Key: Claude Code / Gemini / Codex / OpenCode)
    # + External Software Agent Integration (Orca / Sharkode / Magpie / Cursor)
    # ------------------------------------------------------------------
    def _resolve_studio_url(request: Request) -> str | None:
        base = str(request.base_url).rstrip("/")
        if base.startswith("http://127.0.0.1:") or base.startswith("http://localhost:"):
            return base
        return discover_live_studio_url()

    @router.get("/api/agent/cli/providers")
    def agent_cli_providers(request: Request) -> dict[str, Any]:
        live_url = _resolve_studio_url(request)
        providers = CLI_AGENT_REGISTRY.detect_all()
        default_id = next(
            (p["id"] for p in providers if p["installed"] and p.get("usable", True) and not p.get("deprecated", False)),
            next((p["id"] for p in providers if p["installed"]), None),
        )
        return {
            "ok": True,
            "providers": providers,
            "default_agent_id": default_id,
            "installed_count": sum(1 for p in providers if p["installed"]),
            "live_studio_url": live_url,
            "integrations": CLI_AGENT_REGISTRY.get_external_integrations(studio_url=live_url),
        }

    @router.post("/api/agent/cli/probe")
    def agent_cli_probe(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        agent_id = str(payload.get("agent_id") or "").strip().lower()
        if not agent_id:
            raise HTTPException(status_code=400, detail="请提供 agent_id")
        try:
            info = CLI_AGENT_REGISTRY.get(agent_id).detect().as_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "provider": info}

    @router.post("/api/agent/cli/chat/stream")
    def agent_cli_chat_stream(
        request: Request,
        payload: dict[str, Any] = Body(...),
    ) -> StreamingResponse:
        agent_id = str(payload.get("agent_id") or "").strip().lower()
        message = str(payload.get("message") or "").strip()
        if not message:
            raise HTTPException(status_code=400, detail="请输入自然语言指令")
        if not agent_id:
            agent_id = CLI_AGENT_REGISTRY.default_installed_id() or "claude"
        try:
            CLI_AGENT_REGISTRY.get(agent_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        history = payload.get("history") if isinstance(payload.get("history"), list) else None
        workspace_context = (
            payload.get("workspace_context")
            if isinstance(payload.get("workspace_context"), dict)
            else None
        )
        model = str(payload.get("model") or "").strip() or None
        raw_timeout = payload.get("timeout_s", 180.0)
        try:
            timeout_s = max(15.0, min(float(raw_timeout), 600.0))
        except (TypeError, ValueError):
            timeout_s = 180.0
        live_url = _resolve_studio_url(request)

        def _sse_gen():
            try:
                for ev_name, ev_data in CLI_AGENT_REGISTRY.stream_chat(
                    agent_id,
                    message,
                    history=history,
                    workspace_context=workspace_context,
                    studio_url=live_url,
                    model=model,
                    timeout_s=timeout_s,
                ):
                    envelope = {"type": ev_name, **(ev_data if isinstance(ev_data, dict) else {"value": ev_data})}
                    yield f"event: {ev_name}\ndata: {json.dumps(envelope, ensure_ascii=False, allow_nan=False)}\n\n"
            except Exception as exc:  # pragma: no cover - defensive stream guard
                safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                err_payload = {"type": "error", "error": safe_msg, "message": safe_msg}
                yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False, allow_nan=False)}\n\n"
                yield f"event: done\ndata: {json.dumps({'type': 'done', 'mode': 'cli_error', 'agent_id': agent_id}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # Standard ACP Persistent Multi-Turn Sessions & Interactive Permissions
    # ------------------------------------------------------------------
    @router.get("/api/agent/acp/agents")
    def agent_acp_list_agents(request: Request) -> dict[str, Any]:
        live_url = _resolve_studio_url(request)
        agents = ACP_MANAGER.list_agents()
        default_id = next(
            (a["id"] for a in agents if a["installed"] and a.get("usable", True) and not a.get("deprecated", False)),
            next((a["id"] for a in agents if a["installed"]), None),
        )
        return {
            "ok": True,
            "agents": agents,
            "default_agent_id": default_id,
            "installed_count": sum(1 for a in agents if a["installed"]),
            "live_studio_url": live_url,
        }

    @router.post("/api/agent/acp/agents/custom")
    def agent_acp_custom_agent(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        action = str(payload.get("action") or "").strip().lower()
        is_delete = action == "delete" or bool(payload.get("delete", False))
        agent_id = str(payload.get("id") or "").strip()
        if is_delete:
            try:
                deleted = ACP_MANAGER.delete_custom_agent(agent_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not deleted:
                raise HTTPException(status_code=404, detail=f"自定义 ACP Agent 不存在: {agent_id}")
            return {"ok": True, "deleted": True, "id": agent_id}

        name = str(payload.get("name") or "").strip()
        command = payload.get("command")
        description = str(payload.get("description") or "").strip()
        try:
            agent = ACP_MANAGER.register_custom_agent(
                agent_id=agent_id,
                name=name,
                command=command,  # type: ignore[arg-type]
                description=description,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "agent": agent}

    @router.delete("/api/agent/acp/agents/custom/{agent_id:path}")
    def agent_acp_delete_custom_agent(agent_id: str) -> dict[str, Any]:
        try:
            deleted = ACP_MANAGER.delete_custom_agent(agent_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"自定义 ACP Agent 不存在: {agent_id}")
        return {"ok": True, "deleted": True, "id": agent_id}

    @router.get("/api/agent/acp/sessions")
    def agent_acp_list_sessions() -> dict[str, Any]:
        sessions = ACP_MANAGER.list_sessions()
        return {"ok": True, "count": len(sessions), "sessions": sessions}

    @router.post("/api/agent/acp/sessions")
    def agent_acp_create_session(
        request: Request,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        data = payload or {}
        agent_id = str(data.get("agent_id") or "").strip().lower()
        if not agent_id:
            agent_id = ACP_MANAGER.default_installed_agent_id() or ""
            if not agent_id:
                raise HTTPException(status_code=400, detail="请提供 agent_id（且本机未检测到已安装的 ACP Agent）")
        auto_approve = bool(data.get("auto_approve", False))
        attach_mcp = bool(data.get("attach_mcp", True))
        live_url = _resolve_studio_url(request)
        try:
            snap = ACP_MANAGER.create_session(
                agent_id,
                auto_approve=auto_approve,
                studio_url=live_url,
                attach_mcp=attach_mcp,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"ok": True, **snap}

    @router.post("/api/agent/acp/sessions/{session_id}/prompt")
    def agent_acp_session_prompt(
        session_id: str,
        payload: dict[str, Any] = Body(...),
    ) -> StreamingResponse:
        message = str(payload.get("message") or payload.get("prompt") or payload.get("text") or "").strip()
        if not message:
            raise HTTPException(status_code=400, detail="请输入自然语言指令")
        try:
            sess = ACP_MANAGER.get_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not sess.is_alive():
            raise HTTPException(status_code=410, detail="ACP 会话已关闭或进程已退出")

        workspace_context = (
            payload.get("workspace_context")
            if isinstance(payload.get("workspace_context"), dict)
            else None
        )
        raw_timeout = payload.get("timeout_s", 300.0)
        try:
            timeout_s = max(15.0, min(float(raw_timeout), 600.0))
        except (TypeError, ValueError):
            timeout_s = 300.0

        def _sse_gen():
            try:
                for ev_name, ev_data in sess.stream_prompt(
                    message,
                    workspace_context=workspace_context,
                    timeout_s=timeout_s,
                ):
                    if ev_name == "ping":
                        yield ": keepalive\n\n"
                        continue
                    envelope = {"type": ev_name, **(ev_data if isinstance(ev_data, dict) else {"value": ev_data})}
                    yield f"event: {ev_name}\ndata: {json.dumps(envelope, ensure_ascii=False, allow_nan=False)}\n\n"
            except Exception as exc:  # pragma: no cover - defensive stream guard
                safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                err_payload = {"type": "error", "error": safe_msg, "message": safe_msg}
                yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False, allow_nan=False)}\n\n"
                yield (
                    "event: done\n"
                    f"data: {json.dumps({'type': 'done', 'mode': 'acp_error', 'session_id': session_id}, ensure_ascii=False)}\n\n"
                )

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @router.post("/api/agent/acp/sessions/{session_id}/permission")
    def agent_acp_session_permission(
        session_id: str,
        payload: dict[str, Any] = Body(...),
    ) -> dict[str, Any]:
        request_id = str(payload.get("request_id") or "").strip()
        if not request_id:
            raise HTTPException(status_code=400, detail="请提供 request_id")
        option_id_raw = payload.get("option_id")
        option_id = str(option_id_raw).strip() if option_id_raw is not None and str(option_id_raw).strip() else None
        cancelled = bool(payload.get("cancelled", False) or payload.get("deny", False))
        allow_session = bool(payload.get("allow_session", False) or payload.get("auto_approve_session", False))
        try:
            return ACP_MANAGER.respond_permission(
                session_id,
                request_id,
                option_id=option_id,
                cancelled=cancelled,
                auto_approve_session=allow_session,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/agent/acp/sessions/{session_id}/config")
    def agent_acp_session_config(
        session_id: str,
        payload: dict[str, Any] = Body(...),
    ) -> dict[str, Any]:
        config_id = str(payload.get("config_id") or "").strip()
        value = payload.get("value")
        if not config_id:
            for shorthand in ("model", "mode", "thought_level", "auto_approve"):
                if shorthand in payload and payload[shorthand] is not None:
                    config_id = shorthand
                    value = payload[shorthand]
                    break
        if not config_id or value is None:
            raise HTTPException(status_code=400, detail="请提供 config_id 与 value（或 model / mode / thought_level）")
        try:
            return ACP_MANAGER.set_config(session_id, config_id, value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @router.post("/api/agent/acp/sessions/{session_id}/cancel")
    def agent_acp_session_cancel(session_id: str) -> dict[str, Any]:
        try:
            ACP_MANAGER.cancel_turn(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "session_id": session_id, "cancelled": True}

    @router.delete("/api/agent/acp/sessions/{session_id}")
    def agent_acp_close_session(session_id: str) -> dict[str, Any]:
        closed = ACP_MANAGER.close_session(session_id)
        if not closed:
            raise HTTPException(status_code=404, detail=f"ACP 会话不存在: {session_id}")
        return {"ok": True, "session_id": session_id, "closed": True}

    return router
