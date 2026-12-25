"""System version, in-app self-update, and workspace storage cleanup API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query

from studio.core.updater import (
    UPDATE_MANAGER,
    check_for_updates,
    cleanup_workspace_storage,
    inspect_workspace_storage,
    trigger_relaunch,
)
from studio.core.version import get_version_info

from .state import AppState


def build_router(_st: AppState | None = None) -> APIRouter:
    router = APIRouter()

    @router.get("/api/system/version")
    def system_version() -> dict[str, Any]:
        info = get_version_info()
        info["storage"] = inspect_workspace_storage()
        return info

    @router.get("/api/system/update/check")
    def system_update_check(force: bool = Query(default=False)) -> dict[str, Any]:
        return check_for_updates(force=force)

    @router.post("/api/system/update/apply")
    def system_update_apply(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        rebuild_frontend = bool(data.get("rebuild_frontend", False))
        rebuild_app = bool(data.get("rebuild_app", True))
        dry_run = bool(data.get("dry_run", False))
        return UPDATE_MANAGER.start_update(
            rebuild_frontend=rebuild_frontend,
            rebuild_app=rebuild_app,
            dry_run=dry_run,
        )

    @router.get("/api/system/update/job/{job_id}")
    def system_update_job(job_id: str) -> dict[str, Any]:
        try:
            job = UPDATE_MANAGER.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, **job, "job": job}

    @router.post("/api/system/update/relaunch")
    def system_update_relaunch() -> dict[str, Any]:
        return trigger_relaunch()

    @router.post("/api/system/cleanup")
    def system_cleanup(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        logs = bool(data.get("logs", True))
        work = bool(data.get("work", True))
        pycache = bool(data.get("pycache", False))
        return cleanup_workspace_storage(logs=logs, work=work, pycache=pycache)

    return router
