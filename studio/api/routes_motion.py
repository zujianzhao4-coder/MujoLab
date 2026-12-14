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

from studio.core.config import EXAMPLES_DIR, MOTIONS_DIR, VideoRetargetSettings, ensure_dir
from studio.core.registry import MODEL_BY_ID
from studio.core.video_export import list_exports, resolve_export_path, reveal_in_finder

from .state import VIDEO_SUFFIXES, AppState, MotionJob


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
        path = examples_root / Path(name).name
        if not path.exists() or path.suffix.lower() not in VIDEO_SUFFIXES:
            raise HTTPException(status_code=404, detail="示例视频不存在")
        return FileResponse(str(path), media_type="video/mp4", filename=path.name)

    @router.post("/api/motions/extract")
    async def extract_motion(
        file: UploadFile | None = File(default=None),
        example_name: str = Form(default=""),
        model_id: str = Form(default="robotera_l7"),
        motion_name: str = Form(default=""),
        target_fps: float = Form(default=30.0),
        smooth_window: int = Form(default=11),
    ) -> dict[str, Any]:
        if model_id not in MODEL_BY_ID:
            raise HTTPException(status_code=400, detail=f"未知模型: {model_id}")
        source: Path | None = None
        video_name = ""
        if file is not None and file.filename:
            suffix = Path(file.filename).suffix.lower()
            if suffix not in VIDEO_SUFFIXES:
                raise HTTPException(status_code=400, detail=f"不支持的上传格式: {suffix}（需 mp4/mov）")
            upload_dir = ensure_dir(motions_root / "_uploads")
            source = upload_dir / f"{uuid.uuid4().hex}{suffix}"
            with source.open("wb") as fh:
                shutil.copyfileobj(file.file, fh)
            video_name = file.filename
        elif example_name:
            candidate = examples_root / Path(example_name).name
            if not candidate.exists():
                raise HTTPException(status_code=404, detail=f"示例视频不存在: {example_name}")
            source = candidate
            video_name = candidate.name
        else:
            raise HTTPException(status_code=400, detail="请上传视频文件或指定 example_name")
        ex_info = EXAMPLE_CATALOG.get(video_name, {}) if example_name else {}
        name = motion_name.strip() or ex_info.get("default_motion_name") or Path(video_name).stem
        job = MotionJob(
            job_id=uuid.uuid4().hex[:12],
            model_id=model_id,
            motion_name=name,
            example_name=example_name or video_name,
        )
        with st.jobs_lock:
            st.jobs[job.job_id] = job
        settings = VideoRetargetSettings(target_fps=float(target_fps), smooth_window=int(smooth_window))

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
                progress(0.02, "读取视频并运行 MediaPipe Pose")
                ex = extract_pose_from_video(source, progress=lambda f, msg: progress(0.05 + 0.55 * f, msg))
                progress(0.62, "关键点清洗 / 重采样 / 平滑")
                track = build_pose_track(ex, settings)
                progress(0.72, f"重定向到 {model_id}")
                layout = load_humanoid_layout(model_id)
                retargeter = HumanoidRetargeter(model_id, layout=layout, settings=settings)
                result = retargeter.retarget(track)
                progress(0.84, "采样物理轨迹")
                trajectory = build_trajectory(model_id, result, layout=layout, fps=track.fps)
                progress(0.92, "烧录 trajectory.npz / metadata.json / keyframe.xml")
                ex_meta = EXAMPLE_CATALOG.get(video_name, {}) if example_name else {}
                extra_meta: dict[str, Any] = {
                    "display_name": name,
                    "ik_backend": getattr(result, "ik_backend", "") or "analytical",
                    "mean_joint_err": round(float(getattr(result, "mean_joint_err", 0.0)), 5),
                }
                if example_name:
                    extra_meta["source_video"] = f"examples/{Path(example_name).name}"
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
        if not file.filename or Path(file.filename).suffix.lower() != ".npz":
            raise HTTPException(status_code=400, detail="请上传 .npz 文件")
        upload_dir = ensure_dir(motions_root / "_uploads")
        tmp_npz = upload_dir / f"{uuid.uuid4().hex}.npz"
        try:
            with tmp_npz.open("wb") as fh:
                shutil.copyfileobj(file.file, fh)
            from studio.retarget.smplx_importer import import_npz_motion

            res = import_npz_motion(
                tmp_npz,
                model_id=model_id,
                motion_name=motion_name or Path(file.filename).stem,
                motions_dir=motions_root,
            )
            return res.as_dict()
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except (ValueError, KeyError, FileNotFoundError) as exc:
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
        from studio.sim.motion_library import motion_dir

        payload = payload or {}
        mode = str(payload.get("mode", "kinematic"))
        if mode not in ("kinematic", "pd_control"):
            raise HTTPException(status_code=400, detail="mode 必须是 kinematic 或 pd_control")
        target = motion_dir(motion_id, motions_root)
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
            str(float(payload.get("speed", 1.0))),
        ]
        if payload.get("loop"):
            argv.append("--loop")
        try:
            info = st.launch_child(argv, log_name=f"motion-{motion_id}")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "motion_id": motion_id, "mode": mode, **info}

    @router.get("/api/motions/{motion_id}/preview")
    def preview_motion(
        motion_id: str,
        frames: int = 6,
        height: int = 360,
        width: int = 480,
        azimuth: float = 90.0,
        elevation: float = -8.0,
        image: bool = False,
    ) -> Any:
        from studio.sim.motion_library import load_metadata, load_trajectory, motion_dir

        target = motion_dir(motion_id, motions_root)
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

        ok = delete_motion(motion_id, motions_root)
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
