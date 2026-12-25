"""Natural-language console & DeepSeek V3 tool-calling SSE routes."""

from __future__ import annotations

import json
from typing import Any, Iterator

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse

from studio.nl.controller import probe_local_gateway, redact_secrets
from studio.nl.tools import SIM_TOOLS

from .state import AppState

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _normalize_chat_messages(payload: dict[str, Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    raw_msgs = payload.get("messages") or payload.get("history")
    if isinstance(raw_msgs, list):
        for item in raw_msgs:
            if isinstance(item, dict) and item.get("role") in ("user", "assistant") and item.get("content") is not None:
                text = str(item["content"]).strip()
                if text:
                    messages.append({"role": str(item["role"]), "content": text})
    single = str(payload.get("message") or payload.get("text") or "").strip()
    if single:
        if not messages or messages[-1].get("role") != "user" or messages[-1].get("content") != single:
            messages.append({"role": "user", "content": single})
    return messages


def _format_sse(event: dict[str, Any]) -> str:
    etype = str(event.get("type") or "message")
    return f"event: {etype}\ndata: {json.dumps(event, ensure_ascii=False, allow_nan=False)}\n\n"


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/nl/config")
    def nl_config() -> dict[str, Any]:
        return {"ok": True, **st.ensure_nl().public_config()}

    @router.post("/api/nl/config")
    def nl_config_save(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            config = st.ensure_nl().save_config(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"写入配置失败: {exc}") from exc
        return {"ok": True, **config}

    @router.get("/api/nl/gateway_probe")
    def nl_gateway_probe() -> dict[str, Any]:
        probe = probe_local_gateway()
        return {
            "ok": True,
            "local_gateway_available": bool(probe["available"]),
            "local_gateway_models": list(probe["models"]),
            **probe,
        }

    @router.get("/api/nl/tools")
    def nl_tools() -> dict[str, Any]:
        return {"ok": True, "count": len(SIM_TOOLS), "tools": SIM_TOOLS}

    @router.post("/api/nl/test")
    def nl_test(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        try:
            return st.ensure_nl().test_connection(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/nl/command")
    def nl_command(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        text = str(payload.get("text") or payload.get("command") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="请提供 text 字段（中文指令）")
        use_llm = payload.get("use_llm")
        result = st.ensure_nl().handle(text, use_llm=None if use_llm is None else bool(use_llm))
        return {"ok": True, "text": text, **result, "state": st.ensure_studio().state(light=True)}

    @router.post("/api/nl/chat")
    def nl_chat(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        messages = _normalize_chat_messages(payload)
        if not messages:
            raise HTTPException(status_code=400, detail="请提供 message / text 或非空 messages 列表")
        use_llm = payload.get("use_llm")
        module_id = payload.get("module_id")
        try:
            max_rounds = int(payload.get("max_rounds") or 10)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="max_rounds 必须为整数") from exc
        workspace_ctx = payload.get("workspace_context") if isinstance(payload.get("workspace_context"), dict) else None
        exp_result = payload.get("experiment_result") if isinstance(payload.get("experiment_result"), dict) else None
        if exp_result is None and isinstance(workspace_ctx, dict):
            cand = workspace_ctx.get("experiment_result") or workspace_ctx.get("latest_ab_result")
            if isinstance(cand, dict):
                exp_result = cand
        return st.ensure_nl().chat_with_tools(
            messages=messages,
            state=st,
            module_id=str(module_id) if module_id else None,
            use_llm=True if use_llm is None else bool(use_llm),
            max_rounds=max(1, min(max_rounds, 16)),
            experiment_result=exp_result,
            workspace_context=workspace_ctx,
        )

    @router.post("/api/nl/chat/stream")
    def nl_chat_stream(payload: dict[str, Any] = Body(...)) -> StreamingResponse:
        messages = _normalize_chat_messages(payload)
        if not messages:
            raise HTTPException(status_code=400, detail="请提供 message / text 或非空 messages 列表")
        use_llm = payload.get("use_llm")
        module_id = payload.get("module_id")
        try:
            max_rounds = int(payload.get("max_rounds") or 10)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="max_rounds 必须为整数") from exc
        workspace_ctx = payload.get("workspace_context") if isinstance(payload.get("workspace_context"), dict) else None
        exp_result = payload.get("experiment_result") if isinstance(payload.get("experiment_result"), dict) else None
        if exp_result is None and isinstance(workspace_ctx, dict):
            cand = workspace_ctx.get("experiment_result") or workspace_ctx.get("latest_ab_result")
            if isinstance(cand, dict):
                exp_result = cand
        nl = st.ensure_nl()

        def _event_gen() -> Iterator[str]:
            try:
                for ev in nl.stream_chat_with_tools(
                    messages=messages,
                    state=st,
                    module_id=str(module_id) if module_id else None,
                    use_llm=True if use_llm is None else bool(use_llm),
                    max_rounds=max(1, min(max_rounds, 16)),
                    experiment_result=exp_result,
                    workspace_context=workspace_ctx,
                ):
                    yield _format_sse(ev)
            except Exception as exc:  # pragma: no cover - defensive stream guard
                safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                yield _format_sse({"type": "error", "message": safe_msg, "recoverable": False})

        return StreamingResponse(_event_gen(), media_type="text/event-stream", headers=SSE_HEADERS)

    @router.get("/api/nl/suggestions")
    def nl_suggestions(limit: int = 10) -> dict[str, Any]:
        return {"ok": True, "suggestions": st.ensure_nl().suggestions(max(1, min(int(limit), 50)))}

    return router
