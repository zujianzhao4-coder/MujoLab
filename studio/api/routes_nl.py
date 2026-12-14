"""Natural-language console routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException

from .state import AppState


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

    @router.post("/api/nl/command")
    def nl_command(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        text = str(payload.get("text") or payload.get("command") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="请提供 text 字段（中文指令）")
        use_llm = payload.get("use_llm")
        result = st.ensure_nl().handle(text, use_llm=None if use_llm is None else bool(use_llm))
        return {"ok": True, "text": text, **result, "state": st.ensure_studio().state(light=True)}

    @router.get("/api/nl/suggestions")
    def nl_suggestions(limit: int = 10) -> dict[str, Any]:
        return {"ok": True, "suggestions": st.ensure_nl().suggestions(limit)}

    return router
