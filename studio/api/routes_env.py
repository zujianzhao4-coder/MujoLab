"""Local environment inspection, mirror config, and async in-app deployment routes."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query, WebSocket, WebSocketDisconnect

from studio.core.env_manager import DeployConflictError

from .state import AppState


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/env/status")
    def env_status(
        categories: str | None = Query(default=None),
        component_ids: str | None = Query(default=None),
        force: bool = Query(default=False),
    ) -> dict[str, Any]:
        cat_list = [c.strip() for c in categories.split(",") if c.strip()] if categories else None
        id_list = [c.strip() for c in component_ids.split(",") if c.strip()] if component_ids else None
        return st.ensure_env().inspect(categories=cat_list, component_ids=id_list, force=force)

    @router.get("/api/env/components")
    def env_components() -> dict[str, Any]:
        return st.ensure_env().catalog()

    @router.post("/api/env/mirror")
    def env_set_mirror(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        mirror = str(payload.get("mirror") or "").strip()
        custom_url = payload.get("custom_url")
        try:
            active = st.ensure_env().set_mirror(
                mirror,
                custom_url=str(custom_url) if custom_url is not None else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "mirror": active}

    @router.post("/api/env/deploy")
    def env_deploy(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        raw_ids = data.get("component_ids")
        if raw_ids is None and data.get("component_id"):
            raw_ids = [str(data["component_id"])]
        elif isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        if not isinstance(raw_ids, list) or not raw_ids:
            raise HTTPException(status_code=400, detail="请提供 component_id 或 component_ids 列表")

        mirror = data.get("mirror")
        custom_mirror_url = data.get("custom_mirror_url") or data.get("custom_url")
        dry_run = bool(data.get("dry_run", False))
        try:
            return st.ensure_env().start_deploy(
                [str(x) for x in raw_ids],
                mirror=str(mirror) if mirror is not None else None,
                custom_mirror_url=str(custom_mirror_url) if custom_mirror_url is not None else None,
                dry_run=dry_run,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DeployConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/env/deploy_all")
    def env_deploy_all(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        include_optional = bool(data.get("include_optional", False))
        mirror = data.get("mirror")
        custom_mirror_url = data.get("custom_mirror_url") or data.get("custom_url")
        dry_run = bool(data.get("dry_run", False))
        try:
            return st.ensure_env().start_deploy_missing(
                include_optional=include_optional,
                mirror=str(mirror) if mirror is not None else None,
                custom_mirror_url=str(custom_mirror_url) if custom_mirror_url is not None else None,
                dry_run=dry_run,
            )
        except DeployConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/env/jobs")
    def env_jobs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        return {"ok": True, "jobs": st.ensure_env().list_jobs(limit=limit)}

    @router.get("/api/env/jobs/{job_id}")
    def env_job_detail(job_id: str) -> dict[str, Any]:
        try:
            job = st.ensure_env().get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "job": job}

    @router.post("/api/env/jobs/{job_id}/cancel")
    def env_job_cancel(job_id: str) -> dict[str, Any]:
        try:
            return st.ensure_env().cancel_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.websocket("/ws/env")
    async def env_ws(ws: WebSocket) -> None:
        await ws.accept()
        mgr = st.ensure_env()
        watch_job_id: str | None = ws.query_params.get("job_id")
        try:
            while True:
                try:
                    raw = await asyncio.wait_for(ws.receive_text(), timeout=0.25)
                    try:
                        cmd = json.loads(raw)
                    except json.JSONDecodeError:
                        cmd = {}
                    kind = str(cmd.get("kind") or "").lower()
                    if kind == "watch" and cmd.get("job_id"):
                        watch_job_id = str(cmd["job_id"])
                    elif kind == "status":
                        await ws.send_json({"type": "env_status", "status": mgr.inspect()})
                except asyncio.TimeoutError:
                    pass

                target_id = watch_job_id
                if not target_id:
                    jobs = mgr.list_jobs(limit=1)
                    if jobs:
                        target_id = jobs[0]["job_id"]
                if target_id:
                    try:
                        job_snap = mgr.get_job(target_id)
                        await ws.send_json({"type": "env_job", "job": job_snap})
                        if job_snap["status"] in ("done", "failed", "cancelled") and watch_job_id:
                            watch_job_id = None
                    except KeyError:
                        await ws.send_json({"type": "env_error", "error": f"未找到任务 {target_id}"})
                        watch_job_id = None
        except WebSocketDisconnect:
            return

    return router
