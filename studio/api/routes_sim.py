"""Health, model catalog, interactive simulation studio, and /ws/sim routes."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Response, WebSocket, WebSocketDisconnect

from studio.core.config import LOG, ROOT_DIR, finite_float, load_mediapipe
from studio.core.registry import (
    BUILTIN_SANDBOX_MODEL_ID,
    BUILTIN_SANDBOX_SPEC,
    CATEGORY_LABELS,
    MODEL_BY_ID,
    MODELS,
    describe_model,
    get_model_spec,
    invalidate_model_desc_cache,
    list_all_models,
    model_asset_ready,
    model_fetch_source_name,
)
from studio.core.scene_export import export_scene_manifest, export_scene_meshes_bin
from studio.core.studio_look import studio_look_metadata
from studio.sim.playground import run_showdown

from .state import AppState, short_category

_MODEL_FETCH_LOCK = threading.Lock()


def _apply_ws_command(st: AppState, studio: Any, command: dict[str, Any]) -> dict[str, Any]:
    kind = str(command.get("kind") or command.get("type") or command.get("action") or "").lower()
    if kind == "nl":
        # CRITICAL: never hold studio.lock across NL / LLM network I/O
        try:
            return {"ok": True, "nl": st.ensure_nl().handle(str(command.get("text") or ""))}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
    if kind == "render_mode":
        rm = str(command.get("render_mode") or "mujoco").strip().lower()
        if rm not in ("webgl", "mujoco"):
            return {"ok": False, "error": f"未知渲染模式: {rm}"}
        return {"ok": True, "render_mode": rm}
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
                        delta_pan=command.get("delta_pan"),
                        reset=bool(command.get("reset", False)),
                    ),
                }
            if kind == "camera_preset":
                return {"ok": True, "camera": studio.set_camera_preset(str(command.get("preset") or "hero"))}
            if kind == "overlays":
                return {"ok": True, "overlays": studio.set_overlays(**command)}
            if kind == "pick":
                return {
                    "ok": True,
                    "selected_body": studio.pick_body(
                        float(command.get("relx", 0.5)), float(command.get("rely", 0.5))
                    ),
                }
            if kind == "perturb":
                return studio.drag_perturb(
                    body_id=command.get("body_id"),
                    body_name=command.get("body_name"),
                    dx=float(command.get("dx", 0.0)),
                    dy=float(command.get("dy", 0.0)),
                    strength=float(command.get("strength", 220.0)),
                    clear=bool(command.get("clear", False)),
                )
            if kind == "ik_drag":
                return studio.drag_ik_target(
                    body_name=command.get("body_name"),
                    dx=float(command.get("dx", 0.0)),
                    dy=float(command.get("dy", 0.0)),
                    target_pos=command.get("target_pos"),
                    reset=bool(command.get("reset", False)),
                )
            if kind == "push":
                return studio.apply_push_impulse(
                    force_n=float(command.get("force_n", 80.0)),
                    direction_deg=float(command.get("direction_deg", 0.0)),
                    duration_s=float(command.get("duration_s", 0.25)),
                )
            if kind == "throw_ball":
                return studio.throw_ball(
                    mass_kg=float(command.get("mass_kg", 3.0)),
                    speed_mps=float(command.get("speed_mps", 9.0)),
                    azimuth_deg=float(command.get("azimuth_deg", 0.0)),
                    elevation_deg=float(command.get("elevation_deg", 12.0)),
                    target_height_m=float(command.get("target_height_m", 1.0)),
                    radius_m=float(command.get("radius_m", 0.12)),
                )
            if kind == "clear_balls":
                return studio.clear_balls()
            if kind == "environment":
                return {
                    "ok": True,
                    "environment": studio.set_environment(
                        gravity_preset=command.get("gravity_preset"),
                        gravity_z=command.get("gravity_z"),
                        surface_preset=command.get("surface_preset"),
                        friction_mu=command.get("friction_mu"),
                        slope_deg=command.get("slope_deg"),
                        wind_n=command.get("wind_n"),
                    ),
                }
            if kind == "step":
                raw_steps = command.get("steps", 1)
                if isinstance(raw_steps, bool):
                    raise ValueError("steps 必须为整数")
                steps_n = max(1, min(int(raw_steps), 20))
                return studio.step_once(steps=steps_n)
            if kind == "focus_body":
                return studio.focus_camera_on_body(str(command.get("body_name") or ""))
            if kind == "gauntlet":
                g_act = str(command.get("gauntlet_action") or command.get("subaction") or command.get("action_mode") or "status").lower()
                if g_act == "start":
                    return studio.start_gauntlet(difficulty=str(command.get("difficulty") or "normal"))
                if g_act == "stop":
                    return studio.stop_gauntlet()
                return studio.gauntlet_status()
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
                        kp_scale=command.get("kp_scale"),
                        kd_scale=command.get("kd_scale"),
                    ),
                }
            if kind == "mode":
                return {"ok": True, **studio.set_mode(str(command.get("control_mode")))}
            if kind == "joints":
                values = command.get("joints") or {}
                if not isinstance(values, dict):
                    raise ValueError("joints 必须是字典")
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
    except (KeyError, ValueError, TypeError, FileNotFoundError, RuntimeError) as exc:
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
            "service": "mujolab",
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
            "env": st.ensure_env().quick_summary(),
            "details": details,
            "time": time.time(),
        }

    @router.get("/api/models")
    def list_models() -> dict[str, Any]:
        all_specs = list_all_models()
        items = [describe_model(spec, category_title=short_category(spec.category)) for spec in all_specs]
        groups: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            groups.setdefault(item["category"], []).append(item)
        return {
            "count": len(items),
            "builtin_count": len(MODELS),
            "custom_count": len(all_specs) - len(MODELS),
            "ready_count": sum(1 for item in items if item.get("asset_ready")),
            "builtin_fallback": describe_model(
                BUILTIN_SANDBOX_SPEC,
                category_title=short_category(BUILTIN_SANDBOX_SPEC.category),
            ),
            "categories": [
                {
                    "key": key,
                    "title": short_category(key),
                    "count": len(groups.get(key, [])),
                    "models": groups.get(key, []),
                }
                for key in CATEGORY_LABELS
                if key != "custom" or len(groups.get("custom", [])) > 0
            ],
            "models": items,
        }

    @router.post("/api/models/{model_id}/fetch")
    def fetch_model_assets(
        model_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        if model_id not in MODEL_BY_ID:
            raise HTTPException(status_code=404, detail=f"未知模型: {model_id}")
        spec = MODEL_BY_ID[model_id]
        source_name = model_fetch_source_name(spec)
        if not source_name:
            raise HTTPException(status_code=400, detail=f"模型 {model_id} 无需远程下载")
        body = payload or {}
        git_mirror = str(body.get("git_mirror") or "").strip()
        dry_run = bool(body.get("dry_run", False))
        force = bool(body.get("force", False))

        if str(ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(ROOT_DIR))
        from scripts import fetch_assets as fetch_mod

        logs: list[str] = []
        prepared = False
        with _MODEL_FETCH_LOCK:
            try:
                result = fetch_mod.download_sources(
                    names=[source_name],
                    root_dir=ROOT_DIR,
                    git_mirror=git_mirror,
                    dry_run=dry_run,
                    force=force,
                    log_cb=logs.append,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"拉取模型资产失败: {exc}") from exc

            if spec.rel_path.startswith("generated/") and not dry_run:
                prep_script = ROOT_DIR / "scripts" / "prepare_models.py"
                proc = subprocess.run(
                    [sys.executable, str(prep_script)],
                    cwd=str(ROOT_DIR),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.stdout:
                    logs.extend(line for line in proc.stdout.splitlines() if line.strip())
                if proc.returncode != 0:
                    err_msg = (proc.stderr or proc.stdout or f"退出码 {proc.returncode}").strip()
                    raise HTTPException(status_code=500, detail=f"预处理模型资产失败: {err_msg}")
                prepared = True

            invalidate_model_desc_cache(model_id)
            ready = model_asset_ready(spec)

        return {
            "ok": True,
            "model_id": model_id,
            "source": source_name,
            "dry_run": dry_run,
            "downloaded": result.get("downloaded", []),
            "skipped": result.get("skipped", []),
            "prepared": prepared,
            "asset_ready": ready,
            "logs": logs,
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
        spec = get_model_spec(model_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"未知模型: {model_id}")
        if not model_asset_ready(spec):
            raise HTTPException(
                status_code=409,
                detail={
                    "message": f"模型网格尚未下载，请先一键拉取该模型资产: {spec.name}",
                    "model_id": model_id,
                    "model_name": spec.name,
                    "rel_path": spec.rel_path,
                    "fetch_source": model_fetch_source_name(spec),
                    "asset_ready": False,
                },
            )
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
            for k in ("gravity_preset", "gravity_z", "speed", "kp", "kd", "kp_scale", "kd_scale")
            if payload.get(k) is not None
        }
        if not allowed:
            raise HTTPException(
                status_code=400,
                detail="至少需要 gravity_preset / gravity_z / speed / kp / kd / kp_scale / kd_scale 之一",
            )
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
        try:
            spd_val = finite_float(speed, "speed") if speed is not None else None
            dur_val = finite_float(duration, "duration") if duration is not None else None
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if motion_id:
            try:
                with studio.lock:
                    result = studio.play_motion(
                        str(motion_id),
                        speed=spd_val,
                        loop=True if loop is None else bool(loop),
                    )
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                code = 409 if "nq=" in str(exc) else 400
                raise HTTPException(status_code=code, detail=str(exc)) from exc
            return {"ok": True, **result, "model_id": studio.model_id, "metrics": studio.metrics()}
        if not action_id:
            raise HTTPException(status_code=400, detail="需要 action_id 或 motion_id")
        try:
            with studio.lock:
                result = studio.play_action(
                    str(action_id),
                    loop=None if loop is None else bool(loop),
                    duration=dur_val,
                    speed=spd_val,
                )
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc).strip("'\"")) from exc
        return {"ok": True, **result, "model_id": studio.model_id, "presets": studio.get_presets()}

    @router.post("/api/sim/joints")
    def sim_joints(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        studio = st.ensure_studio()
        values = payload.get("joints")
        group = payload.get("group")
        role = payload.get("role")
        delta = payload.get("delta")
        try:
            with studio.lock:
                if isinstance(values, dict) and values:
                    clean_vals = {str(k): finite_float(v, str(k)) for k, v in values.items()}
                    result = studio.set_joints(clean_vals)
                elif delta is not None and (group or role):
                    delta_val = finite_float(delta, "delta")
                    if group:
                        result = studio.nudge_group(str(group), delta_val)
                    else:
                        result = studio.nudge_roles(str(role), delta_val, side=payload.get("side"))
                else:
                    raise HTTPException(status_code=400, detail="需要 joints:{name:value} 或 group/role + delta")
        except HTTPException:
            raise
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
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
            "delta_pan",
            "reset",
        )
        kwargs = {k: payload[k] for k in allowed if k in payload and payload[k] is not None}
        try:
            with studio.lock:
                camera = studio.set_camera(**kwargs)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "camera": camera}

    @router.post("/api/sim/camera_preset")
    def sim_camera_preset(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        preset = str((payload or {}).get("preset") or "hero")
        with studio.lock:
            camera = studio.set_camera_preset(preset)
        return {"ok": True, "preset": preset, "camera": camera}

    @router.post("/api/sim/overlays")
    def sim_overlays(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        with studio.lock:
            overlays = studio.set_overlays(**(payload or {}))
        return {"ok": True, "overlays": overlays}

    @router.post("/api/sim/pick")
    def sim_pick(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        studio = st.ensure_studio()
        try:
            relx = finite_float(payload.get("relx", 0.5), "relx", lo=0.0, hi=1.0)
            rely = finite_float(payload.get("rely", 0.5), "rely", lo=0.0, hi=1.0)
            return {"ok": True, **studio.pick_body(relx, rely)}
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/sim/perturb")
    def sim_perturb(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        p = payload or {}
        try:
            return studio.drag_perturb(
                body_id=p.get("body_id"),
                body_name=p.get("body_name"),
                dx=finite_float(p.get("dx", 0.0), "dx"),
                dy=finite_float(p.get("dy", 0.0), "dy"),
                strength=finite_float(p.get("strength", 220.0), "strength"),
                clear=bool(p.get("clear", False)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/sim/ik_drag")
    def sim_ik_drag(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        p = payload or {}
        try:
            return studio.drag_ik_target(
                body_name=p.get("body_name"),
                dx=finite_float(p.get("dx", 0.0), "dx"),
                dy=finite_float(p.get("dy", 0.0), "dy"),
                target_pos=p.get("target_pos"),
                reset=bool(p.get("reset", False)),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/sim/export_episode")
    def sim_export_episode(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        p = payload or {}
        try:
            return studio.export_episode(
                fmt=str(p.get("format") or "npz"),
                duration_sec=finite_float(p.get("duration_sec", 2.5), "duration_sec"),
                fps=finite_float(p.get("fps", 30.0), "fps"),
                exports_dir=st.exports_dir,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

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
                duration_sec=finite_float(payload.get("duration_sec", 4.0), "duration_sec"),
                fps=finite_float(payload.get("fps", 24.0), "fps"),
                camera_mode=payload.get("camera_mode"),
                visual_preset=payload.get("visual_preset"),
                color_scheme=payload.get("color_scheme"),
                material_override=payload.get("material_override"),
                motion_id=payload.get("motion_id"),
                action_id=payload.get("action_id"),
                exports_dir=st.exports_dir,
                reveal_finder=bool(payload.get("reveal_finder", False)),
            )
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=f"仿真视频导出失败: {exc}") from exc

    @router.get("/api/sim/scene")
    def sim_scene() -> dict[str, Any]:
        studio = st.ensure_studio()
        with studio.lock:
            manifest = export_scene_manifest(
                studio.model,
                studio.model_id,
                look_cfg=studio.look,
                data=studio.data,
                scene_epoch=int(getattr(studio, "_scene_epoch", 0)),
            )
        return {"ok": True, **manifest}

    @router.get("/api/sim/meshes/{model_id}.bin")
    def sim_meshes_bin(model_id: str) -> Response:
        spec = get_model_spec(model_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"未知模型: {model_id}")
        if not model_asset_ready(spec):
            raise HTTPException(status_code=409, detail=f"模型文件缺失: {spec.rel_path}")
        if st.studio is not None and st.studio.model_id == model_id:
            with st.studio.lock:
                gz = export_scene_meshes_bin(st.studio.model, model_id)
        else:
            import mujoco

            model = mujoco.MjModel.from_xml_path(str(spec.path))
            gz = export_scene_meshes_bin(model, model_id)
        return Response(
            content=gz,
            media_type="application/octet-stream",
            headers={
                "Content-Encoding": "gzip",
                "Cache-Control": "public, max-age=3600",
            },
        )

    @router.get("/api/sim/telemetry")
    def sim_telemetry() -> dict[str, Any]:
        studio = st.ensure_studio()
        return {"ok": True, **studio.telemetry()}

    @router.post("/api/sim/step")
    def sim_step(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        p = payload or {}
        raw_steps = p.get("steps", 1)
        if isinstance(raw_steps, bool):
            raise HTTPException(status_code=400, detail="steps 必须为整数")
        try:
            steps = int(raw_steps)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="steps 必须为整数") from exc
        if steps < 1 or steps > 20:
            raise HTTPException(status_code=400, detail="steps 必须在 1..20 之间")
        res = studio.step_once(steps=steps)
        return {**res, "state": studio.state(light=True)}

    @router.post("/api/sim/push")
    def sim_push(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        p = payload or {}
        try:
            res = studio.apply_push_impulse(
                force_n=finite_float(p.get("force_n", 80.0), "force_n"),
                direction_deg=finite_float(p.get("direction_deg", 0.0), "direction_deg"),
                duration_s=finite_float(p.get("duration_s", 0.25), "duration_s"),
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**res, "control_mode": studio.control_mode, "telemetry": studio.telemetry()}

    @router.post("/api/sim/throw_ball")
    def sim_throw_ball(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        p = payload or {}
        try:
            res = studio.throw_ball(
                mass_kg=finite_float(p.get("mass_kg", 3.0), "mass_kg"),
                speed_mps=finite_float(p.get("speed_mps", 9.0), "speed_mps"),
                azimuth_deg=finite_float(p.get("azimuth_deg", 0.0), "azimuth_deg"),
                elevation_deg=finite_float(p.get("elevation_deg", 12.0), "elevation_deg"),
                target_height_m=finite_float(p.get("target_height_m", 1.0), "target_height_m"),
                radius_m=finite_float(p.get("radius_m", 0.12), "radius_m"),
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return res

    @router.post("/api/sim/clear_balls")
    def sim_clear_balls() -> dict[str, Any]:
        studio = st.ensure_studio()
        return studio.clear_balls()

    @router.post("/api/sim/environment")
    def sim_environment(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        p = payload or {}
        allowed = {
            k: p[k]
            for k in ("gravity_preset", "gravity_z", "surface_preset", "friction_mu", "slope_deg", "wind_n")
            if p.get(k) is not None
        }
        if not allowed:
            return {"ok": True, "environment": studio.get_environment(), "params": studio.params()}
        try:
            env = studio.set_environment(**allowed)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "environment": env, "params": studio.params()}

    @router.post("/api/sim/focus_body")
    def sim_focus_body(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        studio = st.ensure_studio()
        body_name = str(payload.get("body_name") or "").strip()
        if not body_name:
            raise HTTPException(status_code=400, detail="需要 body_name")
        try:
            return studio.focus_camera_on_body(body_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc

    @router.post("/api/sim/gauntlet")
    def sim_gauntlet(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        studio = st.ensure_studio()
        p = payload or {}
        action = str(p.get("action") or "status").strip().lower()
        if action == "start":
            return studio.start_gauntlet(difficulty=str(p.get("difficulty") or "normal"))
        if action == "stop":
            return studio.stop_gauntlet()
        if action == "status":
            return studio.gauntlet_status()
        raise HTTPException(status_code=400, detail=f"未知 gauntlet action: {action}")

    @router.post("/api/sim/showdown/run")
    def sim_showdown_run(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        motion_id = str(payload.get("motion_id") or "").strip()
        if not motion_id:
            raise HTTPException(status_code=400, detail="需要 motion_id（如 preset:squat 或动作库 ID）")
        try:
            return run_showdown(
                motion_id,
                motions_dir=st.motions_dir,
                controller=str(payload.get("controller") or "pd_wbc"),
                kp=finite_float(payload.get("kp", 120.0), "kp", lo=0.0, hi=2000.0),
                kd=finite_float(payload.get("kd", 8.0), "kd", lo=0.0, hi=500.0),
                gravity_preset=str(payload.get("gravity_preset") or "earth"),
                surface_preset=str(payload.get("surface_preset") or "asphalt"),
                max_duration_s=finite_float(payload.get("max_duration_s", 6.0), "max_duration_s", lo=0.2, hi=60.0),
                model_id=payload.get("model_id"),
                policy_id=payload.get("policy_id"),
                policies_dir=st.policies_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/sim/launch_3d")
    def sim_launch_3d(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        studio = st.ensure_studio()
        model_id = str(payload.get("model_id") or studio.model_id)
        if get_model_spec(model_id) is None:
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
        render_mode = "mujoco"  # default stays mujoco so existing JPEG WS clients/tests stay compatible
        last_webgl_t = time.perf_counter()
        commands: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=48)
        bg_tasks: set[asyncio.Task[Any]] = set()
        send_lock = asyncio.Lock()
        disconnect_evt = asyncio.Event()

        async def _safe_send(payload: dict[str, Any]) -> bool:
            if disconnect_evt.is_set():
                return False
            try:
                text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
                async with send_lock:
                    if disconnect_evt.is_set():
                        return False
                    await websocket.send_text(text)
                return True
            except (WebSocketDisconnect, RuntimeError):
                disconnect_evt.set()
                return False
            except Exception as exc:
                LOG.warning("ws/sim 发送失败: %s: %s", type(exc).__name__, exc)
                disconnect_evt.set()
                return False

        async def reader() -> None:
            try:
                while not disconnect_evt.is_set():
                    raw = await websocket.receive_text()
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(data, dict):
                        if commands.full():
                            try:
                                commands.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        try:
                            commands.put_nowait(data)
                        except asyncio.QueueFull:
                            pass
            except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
                return
            except Exception:
                return
            finally:
                disconnect_evt.set()

        def _spawn_nl(cmd: dict[str, Any]) -> None:
            if len(bg_tasks) >= 4 or disconnect_evt.is_set():
                return

            async def _run_nl() -> None:
                try:
                    res = await loop.run_in_executor(None, _apply_ws_command, st, studio, cmd)
                    await _safe_send({"type": "nl_result", **res})
                except asyncio.CancelledError:
                    return
                except Exception:
                    return

            task = asyncio.create_task(_run_nl())
            bg_tasks.add(task)
            task.add_done_callback(bg_tasks.discard)

        reader_task = asyncio.create_task(reader())
        try:
            while not disconnect_evt.is_set():
                while True:
                    try:
                        command = commands.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    cmd_kind = str(
                        command.get("kind") or command.get("type") or command.get("action") or ""
                    ).lower()
                    if cmd_kind == "render_mode":
                        rm = str(command.get("render_mode") or "").strip().lower()
                        if rm in ("webgl", "mujoco"):
                            render_mode = rm
                            last_webgl_t = time.perf_counter()
                        continue
                    if cmd_kind == "nl":
                        _spawn_nl(command)
                        continue
                    cmd_res = await loop.run_in_executor(None, _apply_ws_command, st, studio, command)
                    if isinstance(cmd_res, dict) and cmd_res.get("ok") is False:
                        await _safe_send({"type": "cmd_error", **cmd_res})

                if disconnect_evt.is_set():
                    break

                if render_mode == "webgl":
                    now = time.perf_counter()
                    dt = min(max(now - last_webgl_t, 1.0 / 120.0), 0.1)
                    last_webgl_t = now
                    payload = await loop.run_in_executor(None, st.step_sim_webgl, dt)
                    if not await _safe_send(payload):
                        break
                    await asyncio.sleep(0.018)
                else:
                    frame_b64 = await loop.run_in_executor(None, st.render_sim_jpeg)
                    payload = await loop.run_in_executor(None, studio.as_frame, frame_b64)
                    if not await _safe_send(payload):
                        break
                    await asyncio.sleep(1.0 / 24.0)
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        except Exception as exc:  # pragma: no cover
            LOG.warning("ws/sim 结束: %s: %s", type(exc).__name__, exc)
            return
        finally:
            disconnect_evt.set()
            pending = [reader_task, *list(bg_tasks)]
            for task in pending:
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    return router
