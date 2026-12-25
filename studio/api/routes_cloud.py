"""Cloud sync and 6-DoF Blender scene bundle export routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException

from studio.core.cloud_sync import export_scene_bundle, get_cloud_status, sync_ready_clips
from studio.core.config import finite_float

from .state import AppState


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/cloud/status")
    def cloud_status() -> dict[str, Any]:
        return get_cloud_status(exports_dir=st.exports_dir)

    @router.post("/api/export/scene_bundle")
    def api_export_scene_bundle(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        studio = st.ensure_studio()
        try:
            return export_scene_bundle(
                studio,
                name=payload.get("name"),
                duration_sec=finite_float(payload.get("duration_sec", 3.0), "duration_sec", lo=0.2, hi=60.0),
                fps=finite_float(payload.get("fps", 30.0), "fps", lo=5.0, hi=120.0),
                aspect_ratio=str(payload.get("aspect_ratio") or "16:9"),
                camera_mode=payload.get("camera_mode"),
                visual_preset=payload.get("visual_preset"),
                color_scheme=payload.get("color_scheme"),
                motion_id=payload.get("motion_id"),
                action_id=payload.get("action_id"),
                upload_to_cloud=bool(payload.get("upload_to_cloud", False)),
                exports_dir=st.exports_dir,
            )
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=f"场景包导出失败: {exc}") from exc

    @router.post("/api/cloud/sync_clip")
    def api_cloud_sync_clip(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        filenames = payload.get("filenames")
        if filenames is None and payload.get("filename"):
            filenames = [str(payload["filename"])]
        elif isinstance(filenames, str):
            filenames = [filenames]
        try:
            return sync_ready_clips(filenames=filenames, exports_dir=st.exports_dir)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router
