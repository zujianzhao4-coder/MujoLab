"""Health, model catalog, interactive simulation studio, and /ws/sim routes."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, Body, HTTPException, WebSocket, WebSocketDisconnect

from studio.core.config import LOG, load_mediapipe
from studio.core.registry import CATEGORY_LABELS, MODEL_BY_ID, MODELS
from studio.core.studio_look import studio_look_metadata

from .state import AppState, describe_model, short_category


def _apply_ws_command(st: AppState, studio: Any, command: dict[str, Any]) -> dict[str, Any]:
    kind = str(command.get("type") or command.get("action") or "").lower()
    try:
        with studio.lock:
            if kind == "camera":
                return {
                    "ok": True,
                    "camera": studio.set_camera(
                        azimuth=command.get("azimuth"),
                        elevation=command.get("elevation"),
                        distance_scale=command.get("distance_scale"),
                        pan=command.get("pan"),
                        delta_azimuth=command.get("delta_azimuth"),
                        delta_elevation=command.get("delta_elevation"),
                        delta_zoom=command.get("delta_zoom"),
                        reset=bool(command.get("reset", False)),
                    ),
                }
            if kind == "action":
                if command.get("motion_id"):
                    return {"ok": True, **studio.play_motion(str(command["motion_id"]))}
                return {"ok": True, **studio.play_action(str(command.get("action_id")))}
            if kind == "params":
                return {
                    "ok": True,
                    "params": studio.set_params(
                        gravity_preset=command.get("gravity_preset"),
                        gravity_z=command.get("gravity_z"),
                        speed=command.get("speed"),
                        kp=command.get("kp"),
                        kd=command.get("kd"),
                    ),
                }
            if kind == "mode":
                return {"ok": True, **studio.set_mode(str(command.get("control_mode")))}
            if kind == "joints":
                values = command.get("joints") or {}
                return {"ok": True, **studio.set_joints(values)}
            if kind == "load":
                return {"ok": True, **studio.load_model(str(command.get("model_id")))}
            if kind == "visual":
                return {
                    "ok": True,
                    "visual": studio.set_visual(
                        visual_preset=command.get("visual_preset"),
                        material_override=command.get("material_override"),
                        color_scheme=command.get("color_scheme"),
                        camera_mode=command.get("camera_mode"),
                    ),
                }
            if kind == "nl":
                return {"ok": True, "nl": st.ensure_nl().handle(str(command.get("text") or ""))}
    except (KeyError, ValueError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": False, "error": f"未知指令类型: {kind}"}


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/health")
    def health() -> dict[str, Any]:
        details: dict[str, Any] = {}
        try:
            import cv2

            details["cv2"] = cv2.__version__
        except Exception as exc:  # pragma: no cover
            details["cv2_error"] = str(exc)
        try:
            import mujoco

            details["mujoco"] = mujoco.__version__
        except Exception as exc:  # pragma: no cover
            details["mujoco_error"] = str(exc)
        try:
            mp = load_mediapipe()
            details["mediapipe"] = getattr(mp, "__version__", "?")
            details["mediapipe_solutions"] = hasattr(mp, "solutions")
        except Exception as exc:
            details["mediapipe_error"] = str(exc)
            details["mediapipe_solutions"] = False
        return {
            "status": "ok",
            "service": "robotera-mujoco-console",
            "model_count": len(MODELS),
            "hand": st.tracker.status.as_dict() if st.tracker is not None else {"running": False},
            "sim": {
                "model_id": st.studio.model_id if st.studio is not None else None,
                "control_mode": st.studio.control_mode if st.studio is not None else None,
            },
            "jobs": len(st.jobs),
            "children": st.running_children(),
            "gl": {
                "thread_alive": bool(st._gl_thread and st._gl_thread.is_alive()),
                "error": st.gl_error,
            },
            "details": details,
            "time": time.time(),
        }

    @router.get("/api/models")
    def list_models() -> dict[str, Any]:
        items = [describe_model(spec) for spec in MODELS]
        groups: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            groups.setdefault(item["category"], []).append(item)
        return {
            "count": len(items),
            "categories": [
                {
                    "key": key,
                    "title": short_category(key),
                    "count": len(groups.get(key, [])),
                    "models": groups.get(key, []),
                }
                for key in CATEGORY_LABELS
            ],
            "models": items,
        }

    @router.post("/api/models/{model_id}/launch")
    def launch_model(model_id: str) -> dict[str, Any]:
        if model_id not in MODEL_BY_ID:
            raise HTTPException(status_code=404, detail=f"未知模型: {model_id}")
        spec = MODEL_BY_ID[model_id]
        if not spec.path.exists():
            raise HTTPException(status_code=409, detail=f"模型文件缺失: {spec.rel_path}")
        try:
            info = st.launch_child(["run_sim.py", "--model", model_id], log_name=f"model-{model_id}")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "model_id": model_id, **info}

    @router.get("/api/sim/state")
    def sim_state() -> dict[str, Any]:
        studio = st.ensure_studio()
        return {"ok": True, **studio.state()}

    @router.post("/api/sim/load")
    def sim_load(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        model_id = str(payload.get("model_id") or "").strip()
        if model_id not in MODEL_BY_ID:
            raise HTTPException(status_code=404, detail=f"未知模型: {model_id}")
        if not MODEL_BY_ID[model_id].path.exists():
            raise HTTPException(status_code=409, detail=f"模型文件缺失: {MODEL_BY_ID[model_id].rel_path}")
        control_mode = payload.get("control_mode") or "standing_hold"
        if control_mode not in ("standing_hold", "pd_servo", "free_physics", "paused"):
            raise HTTPException(status_code=400, detail=f"未知控制模式: {control_mode}")
        studio = st.ensure_studio()
        with studio.lock:
            studio.load_model(model_id, control_mode=control_mode)
        return {"ok": True, **studio.state()}

    @router.post("/api/sim/mode")
    def sim_mode(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        studio = st.ensure_studio()
        mode = str(payload.get("control_mode") or "")
        try:
            with studio.lock:
                result = studio.set_mode(mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **result, "metrics": studio.metrics()}

    @router.post("/api/sim/params")
    def sim_params(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        studio = st.ensure_studio()
        allowed = {
            k: payload[k]
            for k in ("gravity_preset", "gravity_z", "speed", "kp", "kd")
            if payload.get(k) is not None
        }
        if not allowed:
            raise HTTPException(status_code=400, detail="至少需要 gravity_preset / gravity_z / speed / kp / kd 之一")
        try:
            with studio.lock:
                params = studio.set_params(**allowed)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "params": params}

    @router.post("/api/sim/action")
    def sim_action(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        studio = st.ensure_studio()
        action_id = payload.get("action_id")
        motion_id = payload.get("motion_id")
        loop = payload.get("loop")
        duration = payload.get("duration")
        speed = payload.get("speed")
        if motion_id:
            try:
                with studio.lock:
                    result = studio.play_motion(
                        str(motion_id),
                        speed=float(speed) if speed is not None else None,
                        loop=True if loop is None else bool(loop),
                    )
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return {"ok": True, **result, "model_id": studio.model_id, "metrics": studio.metrics()}
        if not action_id:
            raise HTTPException(status_code=400, detail="需要 action_id 或 motion_id")
        try:
            with studio.lock:
                result = studio.play_action(
                    str(action_id),
                    loop=None if loop is None else bool(loop),
                    duration=float(duration) if duration is not None else None,
                    speed=float(speed) if speed is not None else None,
                )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc).strip("'\"")) from exc
        return {"ok": True, **result, "model_id": studio.model_id, "presets": studio.get_presets()}

    @router.post("/api/sim/joints")
    def sim_joints(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        studio = st.ensure_studio()
        values = payload.get("joints")
        group = payload.get("group")
        role = payload.get("role")
        delta = payload.get("delta")
        with studio.lock:
            if isinstance(values, dict) and values:
                result = studio.set_joints(
                    {str(k): float(v) for k, v in values.items() if isinstance(v, (int, float))}
                )
            elif delta is not None and (group or role):
                if group:
                    result = studio.nudge_group(str(group), float(delta))
                else:
                    result = studio.nudge_roles(str(role), float(delta), side=payload.get("side"))
            else:
                raise HTTPException(status_code=400, detail="需要 joints:{name:value} 或 group/role + delta")
        return {"ok": True, **result, "joint_values": studio.joint_values()}

    @router.post("/api/sim/camera")
    def sim_camera(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        payload = payload or {}
        allowed = (
            "azimuth",
            "elevation",
            "distance_scale",
            "pan",
            "delta_azimuth",
            "delta_elevation",
            "delta_zoom",
            "reset",
        )
        kwargs = {k: payload[k] for k in allowed if k in payload and payload[k] is not None}
        with studio.lock:
            camera = studio.set_camera(**kwargs)
        return {"ok": True, "camera": camera}

    @router.get("/api/sim/visual")
    def sim_visual_get() -> dict[str, Any]:
        studio = st.ensure_studio()
        return {"ok": True, **studio.visual_dict(), **studio_look_metadata()}

    @router.post("/api/sim/visual")
    def sim_visual_set(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        payload = payload or {}
        try:
            visual = studio.set_visual(
                visual_preset=payload.get("visual_preset"),
                material_override=payload.get("material_override"),
                color_scheme=payload.get("color_scheme"),
                camera_mode=payload.get("camera_mode"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **visual}

    @router.post("/api/sim/export_mp4")
    def sim_export_mp4(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        payload = payload or {}
        try:
            return studio.export_mp4(
                aspect_ratio=str(payload.get("aspect_ratio") or "16:9"),
                duration_sec=float(payload.get("duration_sec", 4.0)),
                fps=float(payload.get("fps", 24.0)),
                camera_mode=payload.get("camera_mode"),
                visual_preset=payload.get("visual_preset"),
                color_scheme=payload.get("color_scheme"),
                material_override=payload.get("material_override"),
                motion_id=payload.get("motion_id"),
                action_id=payload.get("action_id"),
                exports_dir=st.exports_dir,
                reveal_finder=bool(payload.get("reveal_finder", False)),
            )
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=f"仿真视频导出失败: {exc}") from exc

    @router.post("/api/sim/launch_3d")
    def sim_launch_3d(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        studio = st.ensure_studio()
        model_id = str(payload.get("model_id") or studio.model_id)
        if model_id not in MODEL_BY_ID:
            raise HTTPException(status_code=404, detail=f"未知模型: {model_id}")
        try:
            info = st.launch_child(["run_sim.py", "--model", model_id], log_name=f"sim-{model_id}")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "model_id": model_id, **info}

    @router.websocket("/ws/sim")
    async def ws_sim(websocket: WebSocket) -> None:
        await websocket.accept()
        studio = st.ensure_studio()
        loop = asyncio.get_running_loop()
        interval = 1.0 / 16.0
        commands: asyncio.Queue = asyncio.Queue(maxsize=32)

        async def reader() -> None:
            try:
                while True:
                    raw = await websocket.receive_text()
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(data, dict):
                        await commands.put(data)
            except Exception:
                return

        reader_task = asyncio.create_task(reader())
        try:
            while True:
                while True:
                    try:
                        command = commands.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    _apply_ws_command(st, studio, command)
                frame_b64 = await loop.run_in_executor(None, st.render_sim_jpeg)
                payload = studio.as_frame(frame_b64)
                await websocket.send_text(json.dumps(payload, ensure_ascii=False))
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            return
        except Exception as exc:  # pragma: no cover
            LOG.warning("ws/sim 结束: %s: %s", type(exc).__name__, exc)
            return
        finally:
            reader_task.cancel()

    return router
