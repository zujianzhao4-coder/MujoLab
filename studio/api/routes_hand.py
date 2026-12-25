"""Dexterous hand teleoperation, camera, grasp scene, and /ws/hand routes."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, Body, HTTPException, WebSocket, WebSocketDisconnect

from studio.core.config import LOG, finite_float
from studio.core.filters import HAND_FILTER_PRESETS

from .state import HAND_MODELS, AppState


def _hand_frame(state: AppState) -> dict[str, Any]:
    import cv2

    from studio.core.render import encode_jpeg_b64
    from studio.teleop.hand_tracker import draw_landmarks_2d, put_text

    tracker = state.tracker
    status = tracker.status.as_dict() if tracker is not None else {"running": False, "mode": "idle"}
    payload, annotated = tracker.latest() if tracker is not None else (None, None)
    source = str((payload or {}).get("source") or "")
    state_out: dict[str, Any] = {}
    gesture_b64 = ""
    if payload and payload.get("world_landmarks"):
        world = np.asarray(payload["world_landmarks"], dtype=float)
        ret = state.ensure_retargeter()
        with state.hand_lock:
            ret.update(
                payload.get("landmarks"),
                world,
                side=(payload.get("handedness") or "").lower() or None,
                timestamp=payload.get("timestamp"),
            )
            if len(state.calib_buffer) < state.calib_target:
                state.calib_buffer.append(world)
            state_out = ret.state()
            state.last_hand_state = state_out
        if source in ("camera", "browser") and annotated is not None:
            frame = annotated
            put_text(frame, "CAMERA" if source == "camera" else "BROWSER", (10, 24), 0.6, (0, 240, 200))
            gesture_b64 = encode_jpeg_b64(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), quality=72)
        else:
            frame = np.full((360, 360, 3), 24, dtype=np.uint8)
            if payload.get("landmarks"):
                draw_landmarks_2d(frame, payload["landmarks"], zoom=1.6)
            put_text(frame, "SIMULATED", (10, 24), 0.6)
            gesture_b64 = encode_jpeg_b64(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), quality=70)
    else:
        state_out = state.ensure_retargeter().state()
        mode = str(status.get("mode") or "")
        frame = annotated if annotated is not None else np.full((360, 360, 3), 24, dtype=np.uint8)
        label = {
            "camera": "CAMERA - waiting hand",
            "browser": "BROWSER - waiting hand",
        }.get(mode, "SIMULATED - waiting hand")
        put_text(frame, label, (10, 24), 0.6, (0, 200, 255))
        gesture_b64 = encode_jpeg_b64(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), quality=70)
    grasp = state.ensure_grasp()
    try:
        ret = state.ensure_retargeter()
        if grasp.config.enabled:
            if grasp.recording and state._hand_jpeg:
                hand_b64 = state._hand_jpeg
            else:
                with state.hand_lock:
                    grasp.step_with_retargeter(ret, substeps=6)
                hand_b64 = encode_jpeg_b64(grasp.render_rgb(), quality=72)
                state._hand_jpeg = hand_b64
        else:
            hand_b64 = state.render_hand_jpeg()
    except Exception as exc:  # pragma: no cover
        hand_b64 = ""
        status["render_error"] = str(exc)
    return {
        "type": "hand_frame",
        "t": time.time(),
        "status": status,
        "gesture_jpeg": gesture_b64,
        "hand_jpeg": hand_b64,
        "state": state_out,
        "calibration_samples": len(state.calib_buffer),
        "grasp_scene": bool(grasp.config.enabled),
        "grasp_contacts": int(grasp.contacts),
        "finger_forces": dict(getattr(grasp, "finger_forces", {})),
        "wrist_target": [round(float(v), 4) for v in getattr(grasp, "_wrist_target", [0.0, 0.0, 0.0])],
    }


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/hand/status")
    def hand_status() -> dict[str, Any]:
        status = (
            st.tracker.status.as_dict()
            if st.tracker is not None
            else {"running": False, "mode": "idle", "requested_mode": "auto", "reason": ""}
        )
        ret = st.retargeter
        grasp = st.ensure_grasp()
        return {
            **status,
            "model_id": st.hand_model_id,
            "config": {
                "smoothing": st.hand_config.smoothing,
                "filter_preset": st.hand_config.filter_preset,
                "mirror": st.hand_config.mirror,
                "max_flex_mcp1_deg": st.hand_config.max_flex_mcp1_deg,
                "max_flex_pip_deg": st.hand_config.max_flex_pip_deg,
                "spread_max_deg": st.hand_config.spread_max_deg,
                "spread_sign": st.hand_config.spread_sign,
            },
            "filter_presets": list(HAND_FILTER_PRESETS),
            "hand_models": list(HAND_MODELS),
            "calibration": ret.calibration_report() if ret is not None else {"captured": False},
            "state": st.last_hand_state,
            "grasp_scene": bool(grasp.config.enabled),
            "grasp_contacts": int(grasp.contacts),
            "finger_forces": dict(getattr(grasp, "finger_forces", {})),
            "wrist_target": [round(float(v), 4) for v in getattr(grasp, "_wrist_target", [0.0, 0.0, 0.0])],
        }

    @router.get("/api/hand/cameras")
    def hand_cameras() -> dict[str, Any]:
        from studio.teleop.hand_tracker import CAMERA_PRIVACY_URL, get_camera_auth_status, list_cameras

        devices = [d.as_dict() for d in list_cameras()]
        auth = get_camera_auth_status()
        tracker = st.tracker
        return {
            "ok": True,
            "cameras": devices,
            "auth": auth,
            "selected_index": tracker.config.camera_index if tracker is not None else None,
            "selected_unique_id": (tracker.config.camera_unique_id or "") if tracker is not None else "",
            "status": tracker.status.as_dict() if tracker is not None else {"running": False},
            "auto_candidates": [d["index"] for d in devices if d["auto_selectable"]],
            "privacy_url": CAMERA_PRIVACY_URL,
            "note": "默认自动选型只会打开内置摄像头（其次外接 UVC）；"
                    "在下拉列表选择手机摄像头即可一键切换，切换前会自动释放旧设备句柄。",
        }

    def _start_or_switch_hand(payload: dict[str, Any], default_mode: str = "auto") -> dict[str, Any]:
        mode = str(payload.get("mode") or default_mode)
        model_id = payload.get("model_id")
        if model_id:
            if model_id not in HAND_MODELS:
                raise HTTPException(status_code=400, detail=f"不支持的手部模型: {model_id}")
            with st.hand_lock:
                st.ensure_retargeter(model_id)
        filter_preset = payload.get("filter_preset")
        if filter_preset is not None:
            preset_key = str(filter_preset).strip()
            if preset_key not in HAND_FILTER_PRESETS:
                raise HTTPException(status_code=400, detail=f"不支持的滤波档位: {preset_key}")
            st.hand_config.filter_preset = preset_key
            if payload.get("smoothing") is None:
                st.hand_config.smoothing = 0.45
        if "mirror" in payload and payload["mirror"] is not None:
            st.hand_config.mirror = bool(payload["mirror"])
        smoothing = payload.get("smoothing")
        if smoothing is not None:
            try:
                st.hand_config.smoothing = finite_float(smoothing, "smoothing", lo=0.0, hi=1.0)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        st.hand_config.post_init_guard()
        camera_index = payload.get("camera_index")
        if camera_index is not None and not isinstance(camera_index, (int, float)):
            raise HTTPException(status_code=400, detail="camera_index 必须是整数或 null")
        camera_unique_id = payload.get("camera_unique_id")
        if camera_unique_id is not None and not isinstance(camera_unique_id, str):
            raise HTTPException(status_code=400, detail="camera_unique_id 必须是字符串或 null")
        cam_idx = int(camera_index) if camera_index is not None else None
        cam_uid = str(camera_unique_id).strip() if camera_unique_id else None
        with st.hand_lock:
            st.calib_buffer = []
            st.ensure_retargeter()
            tracker = st.ensure_tracker(mode)
            tracker.config.mirror = bool(st.hand_config.mirror)
            status = tracker.switch_camera(mode, camera_index=cam_idx, camera_unique_id=cam_uid)
        body = {
            "ok": status.running,
            "status": status.as_dict(),
            "selected_index": status.camera_index,
            "selected_unique_id": status.camera_unique_id,
            "model_id": st.hand_model_id,
            "config": {
                "smoothing": st.hand_config.smoothing,
                "filter_preset": st.hand_config.filter_preset,
                "mirror": st.hand_config.mirror,
            },
        }
        if status.mode == "error":
            body["ok"] = False
            body["detail"] = status.reason
        return body

    @router.post("/api/hand/start")
    def hand_start(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        return _start_or_switch_hand(payload or {}, default_mode="auto")

    @router.post("/api/hand/switch")
    def hand_switch(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = dict(payload or {})
        default_mode = "camera" if (data.get("camera_index") is not None or data.get("camera_unique_id")) else "auto"
        return _start_or_switch_hand(data, default_mode=default_mode)

    @router.post("/api/hand/stop")
    def hand_stop() -> dict[str, Any]:
        with st.hand_lock:
            if st.tracker is not None:
                status = st.tracker.stop()
                return {"ok": True, "status": status.as_dict()}
        return {"ok": True, "status": {"running": False, "mode": "idle"}}

    @router.post("/api/hand/push_frame")
    async def hand_push_frame(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        import cv2

        raw = payload.get("image") or payload.get("frame") or ""
        if isinstance(raw, str) and raw.startswith("data:"):
            raw = raw.split(",", 1)[-1]
        try:
            buf = base64.b64decode(raw, validate=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"图像 base64 解析失败: {exc}") from exc
        arr = np.frombuffer(buf, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
        if bgr is None:
            raise HTTPException(status_code=400, detail="无法解码图像（需 JPEG/PNG base64）")
        with st.hand_lock:
            tracker = st.ensure_tracker("auto")
            result = tracker.push_frame(bgr)
            status_dict = tracker.status.as_dict()
        return {
            "ok": True,
            "source": result.get("source"),
            "payload": result,
            "status": status_dict,
        }

    @router.post("/api/hand/calibrate")
    def hand_calibrate(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        frames = payload.get("frames") or st.calib_buffer
        if payload.get("reset"):
            st.ensure_retargeter().reset_calibration()
            st.calib_buffer = []
            return {"ok": True, "calibration": st.retargeter.calibration_report()}
        if not frames:
            st.calib_buffer = []
            return {
                "ok": False,
                "message": "尚未采集到开手帧，请在摄像头前张开手掌后重试",
                "calibration": st.ensure_retargeter().calibration_report(),
            }
        arr = np.asarray(frames, dtype=float)
        report = st.ensure_retargeter().calibrate(arr)
        st.calib_buffer = []
        return {
            "ok": True,
            "calibration": report,
            "frames_used": int(arr.shape[0]) if arr.ndim == 3 else 1,
        }

    @router.post("/api/hand/config")
    def hand_config(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        cfg = st.hand_config
        allowed = {
            "smoothing": float,
            "max_flex_mcp1_deg": float,
            "max_flex_pip_deg": float,
            "spread_max_deg": float,
            "spread_sign": float,
            "thumb_mcp1_max_deg": float,
            "thumb_pip_max_deg": float,
            "thumb_opposition_norm": float,
            "palm_gain": float,
        }
        changed: dict[str, Any] = {}
        if "filter_preset" in payload and payload["filter_preset"] is not None:
            preset_key = str(payload["filter_preset"]).strip()
            if preset_key not in HAND_FILTER_PRESETS:
                raise HTTPException(status_code=400, detail=f"不支持的滤波档位: {preset_key}")
            cfg.filter_preset = preset_key
            changed["filter_preset"] = preset_key
            if payload.get("smoothing") is None:
                cfg.smoothing = 0.45
        if "mirror" in payload and payload["mirror"] is not None:
            cfg.mirror = bool(payload["mirror"])
            changed["mirror"] = cfg.mirror
        for key, caster in allowed.items():
            if key in payload and payload[key] is not None:
                try:
                    val = finite_float(payload[key], key)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                setattr(cfg, key, caster(val))
                changed[key] = getattr(cfg, key)
        if "finger_scale" in payload and payload["finger_scale"] is not None:
            raw_scale = payload["finger_scale"]
            if not isinstance(raw_scale, (list, tuple)):
                raise HTTPException(status_code=400, detail="finger_scale 必须是数值列表")
            if raw_scale:
                try:
                    seq = [finite_float(v, "finger_scale", lo=0.1, hi=3.0) for v in raw_scale][:4]
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                while len(seq) < 4:
                    seq.append(1.0)
                cfg.finger_scale = tuple(seq)
                changed["finger_scale"] = list(cfg.finger_scale)
        if "model_id" in payload and payload["model_id"]:
            if payload["model_id"] not in HAND_MODELS:
                raise HTTPException(status_code=400, detail=f"不支持的手部模型: {payload['model_id']}")
            with st.hand_lock:
                st.ensure_retargeter(payload["model_id"])
        cfg.post_init_guard()
        with st.hand_lock:
            if st.retargeter is not None:
                st.retargeter.config = cfg
            if st.tracker is not None:
                st.tracker.config.mirror = bool(cfg.mirror)
                st.tracker.status.mirror = bool(cfg.mirror)
        out_cfg = {k: getattr(cfg, k) for k in allowed}
        out_cfg["filter_preset"] = cfg.filter_preset
        out_cfg["mirror"] = cfg.mirror
        return {"ok": True, "changed": changed, "config": out_cfg}

    @router.post("/api/hand/launch_3d")
    def hand_launch_3d(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        model_id = payload.get("model_id", st.hand_model_id)
        if model_id not in HAND_MODELS:
            raise HTTPException(status_code=400, detail=f"不支持的手部模型: {model_id}")
        try:
            smooth_val = finite_float(payload.get("smoothing", st.hand_config.smoothing), "smoothing", lo=0.0, hi=1.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        argv = [
            "-m",
            "studio.teleop.hand_live_viewer",
            "--model",
            model_id,
            "--mode",
            str(payload.get("mode", "auto")),
            "--smoothing",
            str(smooth_val),
        ]
        try:
            info = st.launch_child(argv, log_name=f"hand-{model_id}")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "model_id": model_id, **info}

    @router.post("/api/hand/grasp_scene")
    def hand_grasp_scene(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        enabled = bool(payload.get("enabled", False))
        model_id = payload.get("model_id") or st.hand_model_id
        if model_id not in HAND_MODELS:
            raise HTTPException(status_code=400, detail=f"不支持的手部模型: {model_id}")
        return st.ensure_grasp().set_enabled(enabled=enabled, model_id=model_id)

    @router.post("/api/hand/grasp_reset")
    def hand_grasp_reset() -> dict[str, Any]:
        return st.ensure_grasp().reset()

    @router.post("/api/hand/grasp_wrist")
    def hand_grasp_wrist(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        grasp = st.ensure_grasp()
        try:
            x = finite_float(payload.get("x", grasp._wrist_target[0]), "x", lo=-1.0, hi=1.0)
            y = finite_float(payload.get("y", grasp._wrist_target[1]), "y", lo=-1.0, hi=1.0)
            z = finite_float(payload.get("z", grasp._wrist_target[2]), "z", lo=-1.0, hi=1.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        grasp.set_wrist_target(x, y, z)
        return grasp.status()

    @router.post("/api/hand/camera")
    def hand_camera(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        p = payload or {}
        if p.get("reset"):
            st.hand_camera = {"azimuth": 156.0, "elevation": -16.0, "distance_scale": 2.55}
        else:
            try:
                if p.get("delta_azimuth") is not None:
                    st.hand_camera["azimuth"] = (st.hand_camera["azimuth"] + finite_float(p["delta_azimuth"], "delta_azimuth")) % 360.0
                if p.get("delta_elevation") is not None:
                    st.hand_camera["elevation"] = max(-85.0, min(85.0, st.hand_camera["elevation"] + finite_float(p["delta_elevation"], "delta_elevation")))
                if p.get("delta_zoom") is not None:
                    st.hand_camera["distance_scale"] = max(1.1, min(5.0, st.hand_camera["distance_scale"] * finite_float(p["delta_zoom"], "delta_zoom", lo=0.1, hi=10.0)))
                if p.get("azimuth") is not None:
                    st.hand_camera["azimuth"] = finite_float(p["azimuth"], "azimuth") % 360.0
                if p.get("elevation") is not None:
                    st.hand_camera["elevation"] = max(-85.0, min(85.0, finite_float(p["elevation"], "elevation")))
                if p.get("distance_scale") is not None:
                    st.hand_camera["distance_scale"] = max(1.1, min(5.0, finite_float(p["distance_scale"], "distance_scale")))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "camera": dict(st.hand_camera)}

    @router.post("/api/hand/export_mp4")
    def hand_export_mp4(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        try:
            ret = st.ensure_retargeter()
            return st.ensure_grasp().export_mp4(
                ret,
                duration_sec=finite_float(payload.get("duration_sec", 5.0), "duration_sec", lo=0.5, hi=60.0),
                fps=finite_float(payload.get("fps", 24.0), "fps", lo=5.0, hi=60.0),
                exports_dir=st.exports_dir,
                reveal_finder=bool(payload.get("reveal_finder", False)),
                aspect_ratio=str(payload.get("aspect_ratio") or "16:9"),
                camera_mode=payload.get("camera_mode"),
                visual_preset=payload.get("visual_preset"),
                color_scheme=payload.get("color_scheme"),
                material_override=payload.get("material_override"),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"灵巧手 MP4 导出失败: {exc}") from exc

    @router.post("/api/system/open_camera_privacy")
    def open_camera_privacy() -> dict[str, Any]:
        from studio.teleop.hand_tracker import open_camera_privacy_settings

        result = open_camera_privacy_settings()
        return {"ok": bool(result.get("ok")), **result}

    @router.post("/api/system/request_camera")
    def request_camera() -> dict[str, Any]:
        from studio.teleop.hand_tracker import request_camera_access

        result = request_camera_access(timeout=6.0)
        return {"ok": bool(result.get("authorized") or result.get("granted")), **result}

    @router.websocket("/ws/hand")
    async def ws_hand(websocket: WebSocket) -> None:
        await websocket.accept()
        interval = 1.0 / 15.0
        loop = asyncio.get_running_loop()
        try:
            while True:
                payload = await loop.run_in_executor(None, _hand_frame, st)
                await websocket.send_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            return
        except Exception as exc:  # pragma: no cover
            import traceback

            if os.environ.get("MUJOLAB_WS_DEBUG") or os.environ.get("ROBOTERA_WS_DEBUG"):
                traceback.print_exc()
            LOG.warning("ws/hand 结束: %s: %s", type(exc).__name__, exc)
            return

    return router
