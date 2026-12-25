"""Sim2Sim ONNX policy routes (backed by studio.policy.runner)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, Form, HTTPException, Response, UploadFile, WebSocket, WebSocketDisconnect

from studio.core.config import ensure_dir, finite_float
from studio.policy.contract import parse_external_contract, preset_contract_templates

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

    @router.get("/api/policy/scene")
    def policy_scene() -> dict[str, Any]:
        try:
            return st.ensure_policy().get_scene_manifest()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/policy/meshes.bin")
    def policy_meshes_bin(e: int | None = None) -> Response:
        try:
            data, is_gzip = st.ensure_policy().get_scene_meshes_bin()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        headers = {
            "Cache-Control": "public, max-age=3600" if e is not None else "no-cache",
        }
        if is_gzip:
            headers["Content-Encoding"] = "gzip"
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers=headers,
        )

    @router.post("/api/policy/load")
    def policy_load(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        policy_id = str(payload.get("policy_id") or "").strip()
        if not policy_id:
            raise HTTPException(status_code=400, detail="请提供 policy_id")
        if any(tok in policy_id for tok in ("/", "\\", "..", "\x00")):
            raise HTTPException(status_code=400, detail="非法 policy_id")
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
        persist: bool | None = Form(default=None),
    ) -> dict[str, Any]:
        if not onnx_file.filename or Path(onnx_file.filename).suffix.lower() != ".onnx":
            raise HTTPException(status_code=400, detail="请上传 .onnx 策略文件")
        upload_dir = ensure_dir(st.policies_dir / "_uploads")
        onnx_tmp = upload_dir / f"{uuid.uuid4().hex}.onnx"
        meta_tmp: Path | None = None
        has_meta = bool(meta_file is not None and meta_file.filename)
        try:
            with onnx_tmp.open("wb") as fh:
                shutil.copyfileobj(onnx_file.file, fh)
            if has_meta and meta_file is not None:
                meta_tmp = upload_dir / f"{uuid.uuid4().hex}.json"
                with meta_tmp.open("wb") as fh:
                    shutil.copyfileobj(meta_file.file, fh)
            runner = st.ensure_policy()
            state = runner.load_uploaded(onnx_tmp, meta_tmp)

            should_persist = bool(persist) if persist is not None else has_meta
            if should_persist:
                raw_meta: dict[str, Any] = {}
                if meta_tmp is not None and meta_tmp.is_file():
                    loaded_meta = json.loads(meta_tmp.read_text(encoding="utf-8"))
                    if isinstance(loaded_meta, dict):
                        raw_meta = dict(loaded_meta)
                if not raw_meta:
                    raw_meta = dict(getattr(runner, "_meta", {}) or {})

                raw_pid = str(raw_meta.get("policy_id") or Path(onnx_file.filename).stem).strip()
                safe_pid = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_pid).strip("_.-")[:80]
                if not safe_pid:
                    safe_pid = f"custom_{uuid.uuid4().hex[:8]}"

                base_dir = ensure_dir(st.policies_dir).resolve()
                target_dir = (st.policies_dir / safe_pid).resolve()
                if target_dir.parent != base_dir:
                    raise ValueError(f"非法 policy_id: {safe_pid}")

                ensure_dir(target_dir)
                shutil.copy2(onnx_tmp, target_dir / "policy.onnx")
                raw_meta["policy_id"] = safe_pid
                raw_meta.setdefault("name", safe_pid)
                raw_meta.setdefault("model_id", state.get("model_id") or "robotera_xbot_l")
                (target_dir / "policy_meta.json").write_text(
                    json.dumps(raw_meta, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                # Reload from persisted directory and remove temporary upload files
                state = runner.load(safe_pid)
                onnx_tmp.unlink(missing_ok=True)
                if meta_tmp is not None:
                    meta_tmp.unlink(missing_ok=True)
            return state
        except Exception as exc:
            onnx_tmp.unlink(missing_ok=True)
            if meta_tmp is not None:
                meta_tmp.unlink(missing_ok=True)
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
        try:
            vx = finite_float(payload.get("vx", 0.0), "vx", lo=-1.5, hi=1.5)
            vy = finite_float(payload.get("vy", 0.0), "vy", lo=-1.0, hi=1.0)
            yaw_rate = finite_float(payload.get("yaw_rate", 0.0), "yaw_rate", lo=-1.5, hi=1.5)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return st.ensure_policy().set_command(vx=vx, vy=vy, yaw_rate=yaw_rate)

    @router.post("/api/policy/push")
    def policy_push(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        try:
            force_n = finite_float(payload.get("force_n", 80.0), "force_n", lo=-400.0, hi=400.0)
            direction_deg = finite_float(payload.get("direction_deg", 0.0), "direction_deg") % 360.0
            duration_s = finite_float(payload.get("duration_s", 0.15), "duration_s", lo=0.01, hi=2.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return st.ensure_policy().apply_push(force_n=force_n, direction_deg=direction_deg, duration_s=duration_s)

    @router.post("/api/policy/environment")
    def policy_environment(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        try:
            return st.ensure_policy().set_environment(
                gravity_preset=data.get("gravity_preset"),
                gravity_z=finite_float(data["gravity_z"], "gravity_z", lo=-30.0, hi=0.0) if data.get("gravity_z") is not None else None,
                surface_preset=data.get("surface_preset"),
                friction_mu=finite_float(data["friction_mu"], "friction_mu", lo=0.03, hi=2.0) if data.get("friction_mu") is not None else None,
                payload_kg=finite_float(data["payload_kg"], "payload_kg", lo=0.0, hi=25.0) if data.get("payload_kg") is not None else None,
                wind_n=finite_float(data["wind_n"], "wind_n", lo=0.0, hi=100.0) if data.get("wind_n") is not None else None,
                wind_dir_deg=finite_float(data["wind_dir_deg"], "wind_dir_deg") if data.get("wind_dir_deg") is not None else None,
                kp_scale=finite_float(data["kp_scale"], "kp_scale", lo=0.4, hi=1.8) if data.get("kp_scale") is not None else None,
                action_delay_steps=int(data["action_delay_steps"]) if data.get("action_delay_steps") is not None else None,
                obs_noise_scale=finite_float(data["obs_noise_scale"], "obs_noise_scale", lo=0.0, hi=2.5) if data.get("obs_noise_scale") is not None else None,
                reset_defaults=bool(data.get("reset_defaults", False)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/policy/camera")
    def policy_camera(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        try:
            pan_raw = data.get("pan")
            pan = [finite_float(pan_raw[0], "pan_x"), finite_float(pan_raw[1], "pan_y")] if isinstance(pan_raw, list) and len(pan_raw) >= 2 else None
            return st.ensure_policy().set_camera(
                preset=data.get("preset"),
                azimuth=finite_float(data["azimuth"], "azimuth") if data.get("azimuth") is not None else None,
                elevation=finite_float(data["elevation"], "elevation", lo=-85.0, hi=25.0) if data.get("elevation") is not None else None,
                distance_scale=finite_float(data["distance_scale"], "distance_scale", lo=0.7, hi=5.0) if data.get("distance_scale") is not None else None,
                d_azimuth=finite_float(data["d_azimuth"], "d_azimuth", lo=-180.0, hi=180.0) if data.get("d_azimuth") is not None else None,
                d_elevation=finite_float(data["d_elevation"], "d_elevation", lo=-90.0, hi=90.0) if data.get("d_elevation") is not None else None,
                d_zoom=finite_float(data["d_zoom"], "d_zoom", lo=0.5, hi=2.0) if data.get("d_zoom") is not None else None,
                pan=pan,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/policy/stress_test")
    def policy_stress_test(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        pid_raw = data.get("policy_id")
        pid = str(pid_raw).strip() if pid_raw is not None and str(pid_raw).strip() else None
        if pid and any(tok in pid for tok in ("/", "\\", "..", "\x00")):
            raise HTTPException(status_code=400, detail="非法 policy_id")
        try:
            return st.ensure_policy().run_stress_suite(policy_id=pid)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/policy/export_mp4")
    def policy_export_mp4(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        try:
            return st.ensure_policy().export_mp4(
                duration_sec=finite_float(payload.get("duration_sec", 5.0), "duration_sec", lo=0.5, hi=60.0),
                fps=finite_float(payload.get("fps", 24.0), "fps", lo=5.0, hi=60.0),
                exports_dir=st.exports_dir,
                reveal_finder=bool(payload.get("reveal_finder", False)),
                aspect_ratio=str(payload.get("aspect_ratio") or "16:9"),
                camera_mode=str(payload.get("camera_mode") or "tracking"),
                visual_preset=payload.get("visual_preset"),
                color_scheme=payload.get("color_scheme"),
                material_override=payload.get("material_override"),
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/policy/contract")
    def policy_contract_get() -> dict[str, Any]:
        return st.ensure_policy().get_active_contract()

    @router.get("/api/policy/contract/templates")
    def policy_contract_templates() -> dict[str, Any]:
        return {"ok": True, "templates": preset_contract_templates()}

    @router.post("/api/policy/contract")
    def policy_contract_apply(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            if isinstance(payload.get("yaml_text"), str) and payload["yaml_text"].strip():
                parsed = parse_external_contract(
                    payload["yaml_text"],
                    model_id=payload.get("model_id"),
                    policy_id=payload.get("policy_id"),
                )
                contract_dict = parsed["contract"]
            else:
                contract_dict = payload.get("contract") if isinstance(payload.get("contract"), dict) else payload
            return st.ensure_policy().apply_contract_override(contract_dict)
        except (ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/policy/import_contract")
    def policy_import_contract(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            raw_text = str(payload.get("yaml_text") or payload.get("content") or "")
            parsed = parse_external_contract(
                raw_text,
                model_id=payload.get("model_id"),
                policy_id=payload.get("policy_id"),
            )
            if bool(payload.get("apply", False)):
                applied = st.ensure_policy().apply_contract_override(parsed["contract"])
                return {**parsed, "applied": True, "state": applied["state"]}
            return parsed
        except (ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/policy/rewind/status")
    def policy_rewind_status() -> dict[str, Any]:
        return st.ensure_policy().rewind_status()

    @router.post("/api/policy/rewind/scrub")
    def policy_rewind_scrub(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            idx = int(payload.get("index", payload.get("buffer_index", 0)))
            return st.ensure_policy().rewind_scrub(idx)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/policy/rewind/step")
    def policy_rewind_step(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        try:
            delta = int(data.get("delta", 1))
            return st.ensure_policy().rewind_step(delta)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/policy/rewind/breakpoints")
    def policy_rewind_breakpoints(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return st.ensure_policy().set_breakpoints(payload)

    @router.get("/api/policy/debug/channels")
    def policy_debug_channels(index: int | None = None) -> dict[str, Any]:
        return st.ensure_policy().debug_channels(index)

    @router.post("/api/policy/prune")
    def policy_prune(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        dry_run = bool(data.get("dry_run", False))
        include_training_output = bool(data.get("include_training_output", True))
        try:
            keep_per_family = max(1, min(5, int(data.get("keep_per_family", 1))))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="keep_per_family 必须是 1..5 的整数") from exc
        protected_raw = data.get("protected_ids")
        protected = {str(x) for x in protected_raw} if isinstance(protected_raw, list) else None
        return st.ensure_policy().prune_legacy_policies(
            dry_run=dry_run,
            include_training_output=include_training_output,
            keep_per_family=keep_per_family,
            protected_ids=protected,
        )

    @router.delete("/api/policy/{policy_id}")
    def policy_delete(policy_id: str, include_training_output: bool = True) -> dict[str, Any]:
        try:
            return st.ensure_policy().delete_policy(
                policy_id,
                include_training_output=bool(include_training_output),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.websocket("/ws/policy")
    async def ws_policy(websocket: WebSocket, mode: str = "mjpeg") -> None:
        await websocket.accept()
        runner = st.ensure_policy()
        loop = asyncio.get_running_loop()
        render_mode = "webgl" if str(mode or "mjpeg").strip().lower() == "webgl" else "mjpeg"
        commands: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        disconnect_evt = asyncio.Event()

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

        reader_task = asyncio.create_task(reader())
        try:
            while not disconnect_evt.is_set():
                while True:
                    try:
                        cmd = commands.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    kind = str(cmd.get("kind") or cmd.get("type") or cmd.get("action") or "").strip().lower()
                    if kind in ("mode", "render_mode"):
                        rm = str(cmd.get("render_mode") or cmd.get("mode") or "").strip().lower()
                        if rm == "webgl":
                            render_mode = "webgl"
                        elif rm in ("mjpeg", "mujoco"):
                            render_mode = "mjpeg"
                    elif kind == "command":
                        try:
                            runner.set_command(
                                vx=float(cmd.get("vx", 0.0)),
                                vy=float(cmd.get("vy", 0.0)),
                                yaw_rate=float(cmd.get("yaw_rate", 0.0)),
                            )
                        except Exception:
                            pass
                    elif kind == "push":
                        try:
                            runner.apply_push(
                                force_n=float(cmd.get("force_n", 80.0)),
                                direction_deg=float(cmd.get("direction_deg", 0.0)),
                                duration_s=float(cmd.get("duration_s", 0.15)),
                            )
                        except Exception:
                            pass

                if disconnect_evt.is_set():
                    break

                if render_mode == "webgl":
                    frame = await loop.run_in_executor(None, runner.render_webgl_frame)
                    if disconnect_evt.is_set():
                        break
                    await websocket.send_text(json.dumps(frame, ensure_ascii=False, allow_nan=False))
                    await asyncio.sleep(1.0 / 45.0)
                else:
                    frame = await loop.run_in_executor(None, runner.render_frame)
                    if disconnect_evt.is_set():
                        break
                    await websocket.send_text(json.dumps(frame, ensure_ascii=False, allow_nan=False))
                    await asyncio.sleep(1.0 / 20.0)
        except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
            return
        except Exception:
            return
        finally:
            disconnect_evt.set()
            if not reader_task.done():
                reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    return router
