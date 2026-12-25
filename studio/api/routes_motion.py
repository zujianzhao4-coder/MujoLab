"""Example videos, motion extraction/import/replay/preview, and exports routes."""

from __future__ import annotations

import base64
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from studio.core.config import (
    EXAMPLES_DIR,
    MOTIONS_DIR,
    VideoRetargetSettings,
    ensure_dir,
    finite_float,
    safe_float,
)
from studio.core.registry import MODEL_BY_ID
from studio.core.video_export import list_exports, resolve_export_path, reveal_in_finder

from .state import VIDEO_SUFFIXES, AppState, MotionJob

_BAD_TOKEN_CHARS = frozenset("/\\\x00;|&$`<>()*?'\"\n\r\t")


def _validate_filename_token(raw: str, label: str = "filename") -> str:
    text = str(raw or "").strip()
    if (
        not text
        or len(text) > 200
        or text in (".", "..")
        or text.startswith(".")
        or ".." in text
        or any(ch in _BAD_TOKEN_CHARS or ord(ch) < 32 or ord(ch) == 127 for ch in text)
    ):
        raise HTTPException(status_code=400, detail=f"非法 {label}")
    return text


def _sanitize_motion_name(raw: str, fallback: str = "motion") -> str:
    cleaned = "".join(
        ch for ch in str(raw or "") if ord(ch) >= 32 and ord(ch) != 127 and ch not in "\x00/\\"
    ).strip()
    cleaned = cleaned.replace("..", "_")[:120].strip()
    return cleaned or fallback


def _safe_motion_dir(motion_id: str, motions_root: Path) -> Path:
    from studio.sim.motion_library import motion_dir

    try:
        return motion_dir(motion_id, motions_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


EXAMPLE_CATALOG: dict[str, dict[str, str]] = {
    "shanshenbu_original.mp4": {
        "title": "闪身步原版（北舞花鼓灯）",
        "description": "7.20s @ 60fps · 单人正面全身横向滑步急停（[00:02.45, 00:09.65]）",
        "source_url": "https://www.youtube.com/watch?v=nW9MFuXlhmc",
        "default_motion_name": "闪身步（原版视频）",
    },
    "sidestep_demo.mp4": {
        "title": "闪身步合成演示",
        "description": "6.00s @ 30fps · 内置全身演示视频",
        "source_url": "",
        "default_motion_name": "闪身步演示",
    },
}


def build_router(
    st: AppState,
    motions_dir: Path | None = None,
    examples_dir: Path | None = None,
) -> APIRouter:
    router = APIRouter()
    motions_root = Path(motions_dir) if motions_dir else MOTIONS_DIR
    examples_root = Path(examples_dir) if examples_dir else EXAMPLES_DIR

    def _jobs() -> list[dict[str, Any]]:
        with st.jobs_lock:
            return [job.as_dict() for job in sorted(st.jobs.values(), key=lambda j: j.created_at)]

    @router.get("/api/examples")
    def list_examples() -> dict[str, Any]:
        items = []
        if examples_root.exists():
            for path in sorted(examples_root.iterdir()):
                if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                    meta = EXAMPLE_CATALOG.get(path.name, {})
                    items.append(
                        {
                            "name": path.name,
                            "stem": path.stem,
                            "title": meta.get("title", path.stem),
                            "description": meta.get("description", ""),
                            "source_url": meta.get("source_url", ""),
                            "default_motion_name": meta.get("default_motion_name", path.stem),
                            "size_bytes": path.stat().st_size,
                            "url": f"/api/examples/{path.name}",
                        }
                    )
        return {"count": len(items), "examples": items}

    @router.get("/api/examples/{name}")
    def get_example(name: str) -> Any:
        safe_name = _validate_filename_token(name, "示例视频名")
        root_res = examples_root.resolve()
        path = (root_res / safe_name).resolve()
        if path.parent != root_res or not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            raise HTTPException(status_code=404, detail="示例视频不存在")
        return FileResponse(str(path), media_type="video/mp4", filename=path.name)

    @router.get("/api/motions/backends")
    def list_pose_backends() -> dict[str, Any]:
        from studio.retarget.pose_backends import available_pose_backends

        backends = available_pose_backends()
        return {"ok": True, "default": "mediapipe_heavy", "backends": backends}

    @router.post("/api/motions/extract")
    async def extract_motion(
        file: UploadFile | None = File(default=None),
        example_name: str = Form(default=""),
        model_id: str = Form(default="robotera_l7"),
        motion_name: str = Form(default=""),
        target_fps: float = Form(default=30.0),
        smooth_window: int = Form(default=11),
        pose_backend: str = Form(default="mediapipe_heavy"),
        foot_lock: bool = Form(default=True),
    ) -> dict[str, Any]:
        if model_id not in MODEL_BY_ID:
            raise HTTPException(status_code=400, detail=f"未知模型: {model_id}")
        try:
            safe_fps = finite_float(target_fps, "target_fps", lo=5.0, hi=120.0)
            safe_smooth = int(finite_float(smooth_window, "smooth_window", lo=0.0, hi=51.0))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        source: Path | None = None
        video_name = ""
        if file is not None and file.filename:
            raw_fname = str(file.filename)
            if (
                "\x00" in raw_fname
                or "%00" in raw_fname.lower()
                or ".." in raw_fname
                or raw_fname.startswith(("/", "\\"))
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_fname)
            ):
                raise HTTPException(status_code=400, detail="上传文件名包含非法路径字符")
            base_fname = Path(raw_fname.replace("\\", "/")).name
            suffix = Path(base_fname).suffix.lower()
            if suffix not in VIDEO_SUFFIXES:
                raise HTTPException(status_code=400, detail=f"不支持的上传格式: {suffix}（需 mp4/mov）")
            upload_dir = ensure_dir(motions_root / "_uploads")
            source = upload_dir / f"{uuid.uuid4().hex}{suffix}"
            with source.open("wb") as fh:
                shutil.copyfileobj(file.file, fh)
            video_name = base_fname
        elif example_name:
            safe_ex = _validate_filename_token(example_name, "example_name")
            root_ex = examples_root.resolve()
            candidate = (root_ex / safe_ex).resolve()
            if candidate.parent != root_ex or not candidate.is_file() or candidate.suffix.lower() not in VIDEO_SUFFIXES:
                raise HTTPException(status_code=404, detail=f"示例视频不存在: {safe_ex}")
            source = candidate
            video_name = candidate.name
        else:
            raise HTTPException(status_code=400, detail="请上传视频文件或指定 example_name")
        if "\x00" in motion_name or ".." in motion_name or "/" in motion_name or "\\" in motion_name:
            raise HTTPException(status_code=400, detail="motion_name 包含非法路径字符")
        ex_info = EXAMPLE_CATALOG.get(video_name, {}) if example_name else {}
        raw_name = motion_name.strip() or ex_info.get("default_motion_name") or Path(video_name).stem
        name = _sanitize_motion_name(raw_name, fallback="motion")
        job = MotionJob(
            job_id=uuid.uuid4().hex[:12],
            model_id=model_id,
            motion_name=name,
            example_name=video_name,
        )
        with st.jobs_lock:
            st.jobs[job.job_id] = job
        settings = VideoRetargetSettings(
            target_fps=safe_fps,
            smooth_window=safe_smooth,
            pose_backend=str(pose_backend or "mediapipe_heavy"),
            foot_lock=bool(foot_lock),
        )

        def runner() -> None:
            from studio.retarget.video_retarget import (
                HumanoidRetargeter,
                build_pose_track,
                build_trajectory,
                extract_pose_from_video,
                load_humanoid_layout,
            )
            from studio.sim.motion_library import save_motion

            def progress(frac: float, stage: str) -> None:
                job.progress = max(job.progress, min(0.999, float(frac)))
                job.stage = stage

            try:
                job.status = "running"
                progress(0.02, f"读取视频并启动 {settings.pose_backend}")
                ex = extract_pose_from_video(
                    source,
                    pose_backend=settings.pose_backend,
                    progress=lambda f, msg: progress(0.05 + 0.55 * f, msg),
                )
                progress(0.62, "关键点清洗 / 重采样 / 平滑")
                track = build_pose_track(ex, settings)
                progress(0.72, f"GMR 解剖骨长重定向到 {model_id}")
                layout = load_humanoid_layout(model_id)
                retargeter = HumanoidRetargeter(model_id, layout=layout, settings=settings)
                result = retargeter.retarget(track)
                progress(0.84, "采样物理轨迹")
                trajectory = build_trajectory(model_id, result, layout=layout, fps=track.fps)
                progress(0.92, "烧录 trajectory.npz / metadata.json / keyframe.xml / skeleton_strip.png")
                ex_meta = EXAMPLE_CATALOG.get(video_name, {}) if example_name else {}
                extra_meta: dict[str, Any] = {
                    "display_name": name,
                    "ik_backend": getattr(result, "ik_backend", "") or "analytical",
                    "pose_backend": getattr(ex, "pose_backend", settings.pose_backend),
                    "backend_note": getattr(ex, "backend_note", ""),
                    "mean_joint_err": round(float(getattr(result, "mean_joint_err", 0.0)), 5),
                    "foot_skating_mm_s": round(float(getattr(result, "foot_skating_mm_s", 0.0)), 2),
                    "limit_hit_rate": round(float(getattr(result, "limit_hit_rate", 0.0)), 4),
                    "self_collision_rate": round(float(getattr(result, "self_collision_rate", 0.0)), 4),
                }
                src_rel = f"examples/{Path(example_name).name}" if example_name else None
                if src_rel:
                    extra_meta["source_video"] = src_rel
                if ex_meta.get("source_url"):
                    extra_meta["source_url"] = ex_meta["source_url"]
                meta = save_motion(
                    result,
                    trajectory,
                    ex,
                    track,
                    name,
                    model_id,
                    MODEL_BY_ID[model_id].path,
                    motions_dir=motions_root,
                    extra=extra_meta,
                    source_video_path=source,
                    source_video_rel=src_rel,
                )
                job.motion_id = meta.motion_id
                job.stats = meta.as_dict().get("summary", {})
                job.progress = 1.0
                job.stage = "完成"
                job.status = "done"
            except Exception as exc:  # pragma: no cover
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.stage = "失败"
            finally:
                job.finished_at = time.time()
                if source is not None and "_uploads" in source.parts:
                    source.unlink(missing_ok=True)

        threading.Thread(target=runner, name=f"motion-job-{job.job_id}", daemon=True).start()
        return {"ok": True, "job": job.as_dict()}

    @router.post("/api/motions/import_npz")
    async def import_motion_npz(
        file: UploadFile = File(...),
        model_id: str = Form(default="robotera_l7"),
        motion_name: str = Form(default=""),
    ) -> dict[str, Any]:
        if model_id not in MODEL_BY_ID:
            raise HTTPException(status_code=400, detail=f"未知模型: {model_id}")
        if (
            not file.filename
            or "\x00" in file.filename
            or "%00" in file.filename.lower()
            or ".." in file.filename
            or file.filename.startswith(("/", "\\"))
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in file.filename)
        ):
            raise HTTPException(status_code=400, detail="请上传合法的 .npz 文件")
        if "\x00" in motion_name or ".." in motion_name or "/" in motion_name or "\\" in motion_name:
            raise HTTPException(status_code=400, detail="motion_name 包含非法路径字符")
        base_fname = Path(file.filename.replace("\\", "/")).name
        if Path(base_fname).suffix.lower() != ".npz":
            raise HTTPException(status_code=400, detail="请上传 .npz 文件")
        safe_mname = _sanitize_motion_name(motion_name or Path(base_fname).stem, fallback="imported_motion")
        upload_dir = ensure_dir(motions_root / "_uploads")
        tmp_npz = upload_dir / f"{uuid.uuid4().hex}.npz"
        try:
            with tmp_npz.open("wb") as fh:
                shutil.copyfileobj(file.file, fh)
            from studio.retarget.smplx_importer import import_npz_motion

            res = import_npz_motion(
                tmp_npz,
                model_id=model_id,
                motion_name=safe_mname,
                motions_dir=motions_root,
            )
            return res.as_dict()
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_npz.unlink(missing_ok=True)

    @router.get("/api/motions/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        with st.jobs_lock:
            job = st.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"未知任务: {job_id}")
        return job.as_dict()

    @router.get("/api/motions")
    def list_motions_api() -> dict[str, Any]:
        from studio.sim.motion_library import list_motions

        items = list_motions(motions_root)
        return {"count": len(items), "motions": items, "jobs": _jobs()}

    @router.post("/api/motions/{motion_id}/play")
    def play_motion(motion_id: str, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        mode = str(payload.get("mode", "kinematic"))
        if mode not in ("kinematic", "pd_control"):
            raise HTTPException(status_code=400, detail="mode 必须是 kinematic 或 pd_control")
        try:
            speed_val = finite_float(payload.get("speed", 1.0), "speed", lo=0.25, hi=2.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = _safe_motion_dir(motion_id, motions_root)
        if not (target / "metadata.json").exists():
            raise HTTPException(status_code=404, detail=f"未找到动作: {motion_id}")
        argv = [
            "-m",
            "studio.sim.motion_player",
            "--motion",
            str(target),
            "--mode",
            mode,
            "--speed",
            str(speed_val),
        ]
        if payload.get("loop"):
            argv.append("--loop")
        try:
            info = st.launch_child(argv, log_name=f"motion-{target.name}")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "motion_id": target.name, "mode": mode, **info}

    @router.get("/api/motions/{motion_id}/skeleton")
    def skeleton_strip_image(motion_id: str) -> Any:
        from studio.sim.motion_library import SKELETON_PNG

        target = _safe_motion_dir(motion_id, motions_root)
        strip = target / SKELETON_PNG
        if not strip.exists():
            raise HTTPException(status_code=404, detail="该动作暂无骨架叠加诊断图（请用 v2 重定向重新提取）")
        return FileResponse(str(strip), media_type="image/png")

    @router.get("/api/motions/{motion_id}/diagnostics")
    def motion_diagnostics(motion_id: str) -> dict[str, Any]:
        from studio.sim.motion_library import (
            DEFAULT_CALIBRATION,
            POSE_TRACK_FILE,
            PREVIEW_PNG,
            SKELETON_PNG,
            load_metadata,
            resolve_motion_video,
        )

        target = _safe_motion_dir(motion_id, motions_root)
        if not (target / "metadata.json").exists():
            raise HTTPException(status_code=404, detail=f"未找到动作: {motion_id}")
        meta = load_metadata(target)
        has_skel = (target / SKELETON_PNG).exists()
        has_prev = (target / PREVIEW_PNG).exists()
        has_pt = (target / POSE_TRACK_FILE).exists()
        has_vid = resolve_motion_video(motion_id, motions_root, examples_root) is not None
        err_m = float(meta.get("mean_joint_err", 0.0))
        return {
            "ok": True,
            "motion_id": meta["motion_id"],
            "model_id": meta["model_id"],
            "pose_backend": meta.get("pose_backend") or "mediapipe_heavy",
            "backend_note": meta.get("backend_note", ""),
            "ik_backend": meta.get("ik_backend") or "mink",
            "detection_rate": float(meta.get("detection_rate", 0.0)),
            "mean_tracking_err_cm": round(err_m * 100.0, 2),
            "foot_skating_mm_s": float(meta.get("foot_skating_mm_s", 0.0)),
            "limit_hit_rate": float(meta.get("limit_hit_rate", 0.0)),
            "self_collision_rate": float(meta.get("self_collision_rate", 0.0)),
            "frame_count": int(meta.get("frame_count", 0)),
            "duration": float(meta.get("duration", 0.0)),
            "has_skeleton": has_skel,
            "has_preview": has_prev,
            "has_pose_track": has_pt,
            "has_video": has_vid,
            "skeleton_url": f"/api/motions/{motion_id}/skeleton" if has_skel else None,
            "preview_url": f"/api/motions/{motion_id}/preview?image=true",
            "video_url": f"/api/motions/{motion_id}/video" if has_vid else None,
            "pose_track_url": f"/api/motions/{motion_id}/pose_track",
            "calibration": meta.get("calibration") or dict(DEFAULT_CALIBRATION),
            "warnings": meta.get("warnings", []),
        }

    @router.get("/api/motions/{motion_id}/video")
    def motion_source_video(motion_id: str) -> Any:
        from studio.sim.motion_library import resolve_motion_video

        _safe_motion_dir(motion_id, motions_root)
        path = resolve_motion_video(motion_id, motions_root, examples_root)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail=f"该动作没有关联源视频: {motion_id}")
        media_type = "video/quicktime" if path.suffix.lower() == ".mov" else "video/mp4"
        return FileResponse(str(path), media_type=media_type, filename=path.name)

    @router.get("/api/motions/{motion_id}/pose_track")
    def motion_pose_track(motion_id: str) -> dict[str, Any]:
        from studio.retarget.pose_backends import LANDMARK_NAMES, POSE_EDGES_2D
        from studio.sim.motion_library import (
            DEFAULT_CALIBRATION,
            ensure_pose_track_for_motion,
            load_metadata,
            resolve_motion_video,
        )

        target = _safe_motion_dir(motion_id, motions_root)
        if not (target / "metadata.json").exists():
            raise HTTPException(status_code=404, detail=f"未找到动作: {motion_id}")
        meta = load_metadata(target)
        try:
            pt = ensure_pose_track_for_motion(motion_id, motions_root, examples_root)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"生成姿态轨迹失败: {exc}") from exc

        timestamps = np.nan_to_num(np.asarray(pt["timestamps"], dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        image_xy = np.nan_to_num(np.asarray(pt["image_xy"], dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        world_xyz = np.nan_to_num(
            np.asarray(pt.get("world_xyz", np.zeros((*image_xy.shape[:2], 3))), dtype=float),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        visibility = np.clip(
            np.nan_to_num(np.asarray(pt["visibility"], dtype=float), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        foot_contact = np.asarray(pt["foot_contact"], dtype=np.int32)
        frame_err_m = np.nan_to_num(np.asarray(pt["frame_err_m"], dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        self_collisions = np.asarray(pt["self_collisions"], dtype=np.int32)
        video_wh = np.asarray(pt.get("video_wh", [0, 0]), dtype=np.int32).reshape(-1)
        vw = int(video_wh[0]) if video_wh.size >= 1 else 0
        vh = int(video_wh[1]) if video_wh.size >= 2 else 0
        dur = float(timestamps[-1] - timestamps[0]) if timestamps.size >= 2 else float(meta.get("duration", 0.0))
        fps = (
            float(len(timestamps) - 1) / max(dur, 1e-6)
            if timestamps.size >= 2 and dur > 1e-6
            else float(meta.get("target_fps", 30.0))
        )
        has_vid = resolve_motion_video(motion_id, motions_root, examples_root) is not None
        return {
            "ok": True,
            "motion_id": meta["motion_id"],
            "fps": round(fps, 3),
            "duration": round(dur, 4),
            "video_width": vw,
            "video_height": vh,
            "edges": [list(e) for e in POSE_EDGES_2D],
            "landmark_names": list(LANDMARK_NAMES),
            "timestamps": np.round(timestamps, 4).tolist(),
            "image_xy": np.round(image_xy, 4).tolist(),
            "world_xyz": np.round(world_xyz, 4).tolist(),
            "visibility": np.round(visibility, 3).tolist(),
            "foot_contact": foot_contact.tolist(),
            "frame_err_m": np.round(frame_err_m, 4).tolist(),
            "self_collisions": self_collisions.tolist(),
            "has_video": has_vid,
            "video_url": f"/api/motions/{motion_id}/video" if has_vid else None,
            "calibration": meta.get("calibration") or dict(DEFAULT_CALIBRATION),
        }

    @router.post("/api/motions/{motion_id}/seek")
    def seek_motion(motion_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        from studio.sim.motion_library import (
            POSE_TRACK_FILE,
            TRAJECTORY_FILE,
            load_metadata,
            load_pose_track,
        )

        target = _safe_motion_dir(motion_id, motions_root)
        if not (target / "metadata.json").exists():
            raise HTTPException(status_code=404, detail=f"未找到动作: {motion_id}")
        try:
            req_t = finite_float(payload.get("t", 0.0), "t")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        meta = load_metadata(target)
        resolved_id = str(meta.get("motion_id", motion_id))
        traj_path = target / TRAJECTORY_FILE
        traj_mtime = traj_path.stat().st_mtime if traj_path.is_file() else 0.0

        req_model = str(payload.get("model_id") or meta.get("model_id") or "").strip()

        studio = st.ensure_studio()
        # Ensure matching model & motion are loaded atomically under studio.lock
        with studio.lock:
            if req_model and req_model in MODEL_BY_ID and studio.model_id != req_model:
                studio.load_model(req_model, control_mode="standing_hold")

            needs_load = (
                studio.motion is None
                or studio.motion.get("motion_id") != resolved_id
                or float(studio.motion.get("_mtime", -1.0)) != traj_mtime
            )
            if needs_load:
                try:
                    studio.play_motion(motion_id, loop=True, auto_load_model=True)
                    if studio.motion is not None:
                        studio.motion["_mtime"] = traj_mtime
                except (FileNotFoundError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

            timestamps = studio.motion["timestamps"]
            t0 = float(timestamps[0]) if len(timestamps) else 0.0
            duration = float(timestamps[-1] - t0) if len(timestamps) >= 2 else 0.0
            t_clamped = float(np.clip(req_t, 0.0, max(duration, 0.0)))
            studio.control_mode = "paused"
            studio.fell = False
            if studio.action is not None:
                studio.action.t = t_clamped
                studio.action.duration = max(duration, 1e-3)
            studio._write_motion_frame(t_clamped)
            frame_idx = int(np.searchsorted(timestamps, t0 + t_clamped, side="right") - 1)
            frame_idx = int(np.clip(frame_idx, 0, studio.motion["qpos"].shape[0] - 1))
            qpos_preview = [safe_float(x, 0.0, 5) for x in studio.data.qpos]
            geom_xpos_b64 = base64.b64encode(
                np.nan_to_num(np.asarray(studio.data.geom_xpos, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).tobytes()
            ).decode("ascii")
            geom_xmat_b64 = base64.b64encode(
                np.nan_to_num(np.asarray(studio.data.geom_xmat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).tobytes()
            ).decode("ascii")
            com_bid = 1 if (studio.model is not None and studio.model.nbody > 1) else 0
            com_xyz = [safe_float(v, 0.0, 4) for v in studio.data.subtree_com[com_bid]]
            active_model_id = str(studio.model_id)
            active_scene_epoch = int(getattr(studio, "_scene_epoch", 0))

        # Fast lookup of per-frame tracking error & foot contact if pose_track.npz is cached
        frame_err_cm = round(float(meta.get("mean_joint_err", 0.0)) * 100.0, 2)
        foot_contact = [0, 0]
        if (target / POSE_TRACK_FILE).is_file():
            try:
                pt = load_pose_track(target)
                pt_t = np.asarray(pt["timestamps"], dtype=float)
                if pt_t.size > 0:
                    pi = int(np.clip(np.searchsorted(pt_t, t_clamped, side="right") - 1, 0, pt_t.size - 1))
                    if "frame_err_m" in pt and len(pt["frame_err_m"]) > pi:
                        frame_err_cm = round(float(pt["frame_err_m"][pi]) * 100.0, 2)
                    if "foot_contact" in pt and len(pt["foot_contact"]) > pi:
                        fc_row = pt["foot_contact"][pi]
                        foot_contact = [int(fc_row[0]), int(fc_row[1])]
            except Exception:
                pass

        return {
            "ok": True,
            "model_id": active_model_id,
            "scene_epoch": active_scene_epoch,
            "t": round(t_clamped, 4),
            "duration": round(duration, 4),
            "frame_idx": frame_idx,
            "qpos_preview": qpos_preview,
            "geom_xpos_b64": geom_xpos_b64,
            "geom_xmat_b64": geom_xmat_b64,
            "com_xyz": com_xyz,
            "frame_err_cm": frame_err_cm,
            "foot_contact": foot_contact,
        }

    @router.post("/api/motions/{motion_id}/recalibrate")
    def recalibrate_motion_api(
        motion_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        from studio.sim.motion_library import recalibrate_motion

        _safe_motion_dir(motion_id, motions_root)
        body = payload or {}
        try:
            reset_flag = bool(body.get("reset", False))
            h_off = 0.0 if reset_flag else finite_float(body.get("height_offset_m", 0.0), "height_offset_m", lo=-0.30, hi=0.30)
            pitch_deg = 0.0 if reset_flag else finite_float(body.get("trunk_pitch_deg", 0.0), "trunk_pitch_deg", lo=-30.0, hi=30.0)
            smooth_s = 0.5 if reset_flag else finite_float(body.get("smooth_strength", 0.5), "smooth_strength", lo=0.0, hi=1.0)
            t_start = (
                finite_float(body["trim_start_s"], "trim_start_s", lo=0.0, hi=3600.0)
                if (not reset_flag and body.get("trim_start_s") is not None)
                else None
            )
            t_end = (
                finite_float(body["trim_end_s"], "trim_end_s", lo=0.0, hi=3600.0)
                if (not reset_flag and body.get("trim_end_s") is not None)
                else None
            )
            res = recalibrate_motion(
                motion_id,
                motions_dir=motions_root,
                height_offset_m=h_off,
                mirror=bool(body.get("mirror", False)),
                trunk_pitch_deg=pitch_deg,
                smooth_strength=smooth_s,
                trim_start_s=t_start,
                trim_end_s=t_end,
                reset=reset_flag,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Keep live SimStudio synchronized if it is currently playing this motion
        if st.studio is not None and st.studio.motion is not None:
            if st.studio.motion.get("motion_id") == res["motion_id"]:
                try:
                    prev_mode = st.studio.control_mode
                    prev_t = float(st.studio.action.t) if st.studio.action is not None else 0.0
                    st.studio.play_motion(motion_id, loop=True, auto_load_model=False)
                    with st.studio.lock:
                        dur = float(res["metadata"].get("duration", 0.0))
                        clamped_t = float(np.clip(prev_t, 0.0, max(dur, 0.0)))
                        if st.studio.action is not None:
                            st.studio.action.t = clamped_t
                        st.studio._write_motion_frame(clamped_t)
                        st.studio.control_mode = prev_mode
                except Exception:
                    pass
        return res

    @router.get("/api/motions/{motion_id}/preview")
    def preview_motion(
        motion_id: str,
        frames: int = 6,
        height: int = 360,
        width: int = 480,
        azimuth: float | None = None,
        elevation: float = -10.0,
        image: bool = False,
    ) -> Any:
        from studio.sim.motion_library import load_metadata, load_trajectory

        target = _safe_motion_dir(motion_id, motions_root)
        try:
            frames = int(finite_float(frames, "frames", lo=1.0, hi=12.0))
            height = int(finite_float(height, "height", lo=64.0, hi=1080.0))
            width = int(finite_float(width, "width", lo=64.0, hi=1920.0))
            if azimuth is not None:
                azimuth = finite_float(azimuth, "azimuth")
            elevation = finite_float(elevation, "elevation", lo=-89.0, hi=89.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not (target / "metadata.json").exists():
            raise HTTPException(status_code=404, detail=f"未找到动作: {motion_id}")
        meta = load_metadata(target)
        data = load_trajectory(target)
        qpos = np.asarray(data["qpos"])
        timestamps = np.asarray(data["timestamps"])
        summary = {
            "motion_id": meta["motion_id"],
            "model_id": meta["model_id"],
            "frame_count": int(qpos.shape[0]),
            "duration": float(timestamps[-1] - timestamps[0]) if len(timestamps) else 0.0,
            "nq": int(qpos.shape[1]),
            "finite": bool(np.all(np.isfinite(qpos))),
            "joint_names": meta.get("joint_names", []),
            "root_start": qpos[0, :3].round(4).tolist(),
            "root_end": qpos[-1, :3].round(4).tolist(),
            "root_path": qpos[:: max(1, qpos.shape[0] // 24), :3].round(3).tolist(),
            "keyframes": meta.get("keyframes", []),
            "available_files": sorted(p.name for p in target.iterdir() if p.is_file()),
        }
        if image:
            cached = target / "preview.png"
            if cached.exists():
                return FileResponse(str(cached), media_type="image/png")
        try:
            from studio.core.render import encode_jpeg
            from studio.sim.motion_player import render_preview_frames

            frames_rgb = render_preview_frames(
                target,
                count=max(1, min(frames, 12)),
                height=height,
                width=width,
                azimuth=azimuth,
                elevation=elevation,
            )
            import cv2

            strip = np.hstack([np.asarray(f) for f in frames_rgb])
            if image:
                ok, buf = cv2.imencode(".png", cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
                return Response(content=buf.tobytes(), media_type="image/png") if ok else Response(status_code=500)
            return JSONResponse(
                {
                    "summary": summary,
                    "preview_jpeg_b64": base64.b64encode(encode_jpeg(strip, quality=70)).decode("ascii"),
                    "frames_rendered": len(frames_rgb),
                }
            )
        except Exception as exc:  # pragma: no cover
            return JSONResponse({"summary": summary, "preview_error": f"{type(exc).__name__}: {exc}"})

    @router.delete("/api/motions/{motion_id}")
    def delete_motion_api(motion_id: str) -> dict[str, Any]:
        from studio.sim.motion_library import delete_motion

        _safe_motion_dir(motion_id, motions_root)
        try:
            ok = delete_motion(motion_id, motions_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail=f"未找到动作: {motion_id}")
        return {"ok": True, "deleted": motion_id}

    @router.get("/api/jobs")
    def all_jobs() -> dict[str, Any]:
        return {"jobs": _jobs()}

    @router.get("/api/exports")
    def exports_list() -> dict[str, Any]:
        items = list_exports(st.exports_dir)
        return {"ok": True, "count": len(items), "exports": items}

    @router.get("/api/exports/{filename}")
    def exports_download(filename: str) -> Any:
        try:
            target = resolve_export_path(filename, st.exports_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"导出文件不存在: {filename}")
        media = "video/mp4" if target.suffix.lower() == ".mp4" else "application/octet-stream"
        return FileResponse(str(target), media_type=media, filename=target.name)

    @router.post("/api/exports/reveal")
    def exports_reveal(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        filename = str(payload.get("filename") or "").strip()
        if not filename:
            raise HTTPException(status_code=400, detail="请提供 filename")
        try:
            target = resolve_export_path(filename, st.exports_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"导出文件不存在: {filename}")
        revealed = reveal_in_finder(target)
        return {"ok": True, "filename": target.name, "path": str(target), "revealed": revealed}

    return router
