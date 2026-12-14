"""Sim2Sim ONNX policy routes (backed by studio.policy.runner)."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect

from studio.core.config import ensure_dir

from .state import AppState


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/policy/list")
    def policy_list() -> dict[str, Any]:
        items = st.ensure_policy().list_policies()
        return {"ok": True, "count": len(items), "policies": items}

    @router.get("/api/policy/state")
    def policy_state() -> dict[str, Any]:
        return st.ensure_policy().state()

    @router.post("/api/policy/load")
    def policy_load(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        policy_id = str(payload.get("policy_id") or "").strip()
        if not policy_id:
            raise HTTPException(status_code=400, detail="请提供 policy_id")
        try:
            return st.ensure_policy().load(policy_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc).strip("'\"")) from exc

    @router.post("/api/policy/upload")
    async def policy_upload(
        onnx_file: UploadFile = File(...),
        meta_file: UploadFile | None = File(default=None),
    ) -> dict[str, Any]:
        if not onnx_file.filename or Path(onnx_file.filename).suffix.lower() != ".onnx":
            raise HTTPException(status_code=400, detail="请上传 .onnx 策略文件")
        upload_dir = ensure_dir(st.policies_dir / "_uploads")
        onnx_tmp = upload_dir / f"{uuid.uuid4().hex}.onnx"
        meta_tmp: Path | None = None
        try:
            with onnx_tmp.open("wb") as fh:
                shutil.copyfileobj(onnx_file.file, fh)
            if meta_file is not None and meta_file.filename:
                meta_tmp = upload_dir / f"{uuid.uuid4().hex}.json"
                with meta_tmp.open("wb") as fh:
                    shutil.copyfileobj(meta_file.file, fh)
            return st.ensure_policy().load_uploaded(onnx_tmp, meta_tmp)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"加载策略失败: {exc}") from exc

    @router.post("/api/policy/start")
    def policy_start() -> dict[str, Any]:
        try:
            return st.ensure_policy().start()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/policy/pause")
    def policy_pause() -> dict[str, Any]:
        return st.ensure_policy().pause()

    @router.post("/api/policy/reset")
    def policy_reset() -> dict[str, Any]:
        return st.ensure_policy().reset()

    @router.post("/api/policy/stop")
    def policy_stop() -> dict[str, Any]:
        return st.ensure_policy().stop()

    @router.post("/api/policy/command")
    def policy_command(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return st.ensure_policy().set_command(
            vx=float(payload.get("vx", 0.0)),
            vy=float(payload.get("vy", 0.0)),
            yaw_rate=float(payload.get("yaw_rate", 0.0)),
        )

    @router.post("/api/policy/push")
    def policy_push(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        return st.ensure_policy().apply_push(
            force_n=float(payload.get("force_n", 80.0)),
            direction_deg=float(payload.get("direction_deg", 0.0)),
            duration_s=float(payload.get("duration_s", 0.15)),
        )

    @router.post("/api/policy/export_mp4")
    def policy_export_mp4(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        try:
            return st.ensure_policy().export_mp4(
                duration_sec=float(payload.get("duration_sec", 5.0)),
                fps=float(payload.get("fps", 24.0)),
                exports_dir=st.exports_dir,
                reveal_finder=bool(payload.get("reveal_finder", False)),
                aspect_ratio=str(payload.get("aspect_ratio") or "16:9"),
                camera_mode=str(payload.get("camera_mode") or "tracking"),
                visual_preset=payload.get("visual_preset"),
                color_scheme=payload.get("color_scheme"),
                material_override=payload.get("material_override"),
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.websocket("/ws/policy")
    async def ws_policy(websocket: WebSocket) -> None:
        await websocket.accept()
        runner = st.ensure_policy()
        loop = asyncio.get_running_loop()
        try:
            while True:
                frame = await loop.run_in_executor(None, runner.render_frame)
                await websocket.send_text(json.dumps(frame, ensure_ascii=False))
                await asyncio.sleep(1.0 / 15.0)
        except WebSocketDisconnect:
            return

    return router
