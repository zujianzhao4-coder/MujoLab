"""Multi-robot side-by-side comparison Arena routes (backed by studio.sim.arena)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Body, HTTPException, WebSocket, WebSocketDisconnect

from studio.core.config import finite_float

from .state import AppState


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/arena/state")
    def arena_state() -> dict[str, Any]:
        return st.ensure_arena().state()

    @router.post("/api/arena/start")
    def arena_start(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        model_ids = payload.get("model_ids") or []
        if not isinstance(model_ids, list):
            raise HTTPException(status_code=400, detail="model_ids 必须是列表")
        try:
            return st.ensure_arena().start(
                [str(m) for m in model_ids],
                motion_id=payload.get("motion_id"),
                action_id=payload.get("action_id", "wave"),
                loop=bool(payload.get("loop", True)),
                speed=payload.get("speed"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/api/arena/stop")
    def arena_stop() -> dict[str, Any]:
        return st.ensure_arena().stop()

    @router.post("/api/arena/action")
    def arena_action(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return st.ensure_arena().set_action(
                motion_id=payload.get("motion_id"),
                action_id=payload.get("action_id"),
                speed=payload.get("speed"),
                loop=payload.get("loop"),
            )
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/arena/export_mp4")
    def arena_export_mp4(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        try:
            return st.ensure_arena().export_mp4(
                duration_sec=finite_float(payload.get("duration_sec", 4.0), "duration_sec", lo=0.5, hi=60.0),
                fps=finite_float(payload.get("fps", 24.0), "fps", lo=5.0, hi=60.0),
                exports_dir=st.exports_dir,
                reveal_finder=bool(payload.get("reveal_finder", False)),
                aspect_ratio=payload.get("aspect_ratio"),
                camera_mode=payload.get("camera_mode"),
                visual_preset=payload.get("visual_preset"),
                color_scheme=payload.get("color_scheme"),
                material_override=payload.get("material_override"),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Arena MP4 导出失败: {exc}") from exc

    @router.websocket("/ws/arena")
    async def ws_arena(websocket: WebSocket) -> None:
        await websocket.accept()
        arena = st.ensure_arena()
        loop = asyncio.get_running_loop()
        try:
            while True:
                frame = await loop.run_in_executor(None, arena.render_frame)
                await websocket.send_text(json.dumps(frame, ensure_ascii=False, allow_nan=False))
                await asyncio.sleep(1.0 / 12.0)
        except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
            return
        except Exception:
            return

    return router
