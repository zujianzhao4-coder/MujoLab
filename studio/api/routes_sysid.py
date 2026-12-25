"""Real2Sim hardware log replay & MuJoCo SysID dynamics calibration routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile

from .state import AppState


def build_router(state: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/sysid/status")
    def api_sysid_status() -> dict[str, Any]:
        return state.ensure_sysid().status()

    @router.post("/api/sysid/upload_log")
    async def api_sysid_upload_log(
        file: UploadFile = File(...),
        model_id: str = Form(default="robotera_l7"),
    ) -> dict[str, Any]:
        try:
            raw = await file.read()
            return state.ensure_sysid().load_uploaded_log(
                filename=file.filename or "real_log.csv",
                file_bytes=raw,
                model_id=model_id,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @router.post("/api/sysid/demo_log")
    def api_sysid_demo_log(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        model_id = str(data.get("model_id") or state.ensure_studio().model_id or "mujolab_sandbox_biped")
        try:
            return state.ensure_sysid().create_demo_log(
                model_id=model_id,
                damping_scale=float(data.get("damping_scale", 1.65)),
                armature_scale=float(data.get("armature_scale", 1.80)),
                frictionloss=float(data.get("frictionloss", 0.60)),
                delay_steps=int(data.get("delay_steps", 1)),
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/sysid/calibrate")
    def api_sysid_calibrate(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        try:
            return state.ensure_sysid().calibrate(payload or {})
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    return router
