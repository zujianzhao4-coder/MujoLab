"""Episode trajectory export (`.npz`/`.csv`) and studio MP4 video recording."""

from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import EXPORTS_DIR, ensure_dir, finite_float
from studio.core.render import OffscreenRenderer, resolve_aspect_size
from studio.core.studio_look import apply_model_look
from studio.core.video_export import VideoExporter, reveal_in_finder


def export_episode(
    studio: Any,
    *,
    fmt: str = "npz",
    duration_sec: float = 2.5,
    fps: float = 30.0,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Record a short research trajectory episode to ``.npz`` (LeRobot-ready) or ``.csv``."""
    fmt_clean = str(fmt or "npz").strip().lower()
    if fmt_clean not in ("npz", "csv"):
        raise ValueError(f"不支持的导出格式: {fmt}（可选 npz / csv）")
    out_root = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
    dur = finite_float(duration_sec, "duration_sec", lo=0.2, hi=15.0)
    rate = finite_float(fps, "fps", lo=5.0, hi=100.0)
    n_frames = max(2, int(round(dur * rate)))
    step_dt = 1.0 / rate

    qpos_list: list[np.ndarray] = []
    qvel_list: list[np.ndarray] = []
    ctrl_list: list[np.ndarray] = []
    xpos_list: list[np.ndarray] = []
    ts_list: list[float] = []

    with studio.lock:
        joint_names = list(studio._qposadr.keys())
        qpos_indices = [studio._qposadr[n] for n in joint_names]
        model_id = studio.model_id
        mode = studio.control_mode
        for i in range(n_frames):
            if i > 0:
                studio.advance(step_dt)
            qpos_list.append(np.asarray(studio.data.qpos, dtype=np.float64).copy())
            qvel_list.append(np.asarray(studio.data.qvel, dtype=np.float64).copy())
            ctrl_list.append(np.asarray(studio.data.ctrl, dtype=np.float64).copy() if studio.model.nu else np.zeros(0))
            xpos_list.append(np.asarray(studio.data.xpos, dtype=np.float64).copy())
            ts_list.append(round(i * step_dt, 6))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    fname = f"episode_{model_id}_{stamp}.{fmt_clean}"
    out_path = out_root / fname
    qpos_arr = np.stack(qpos_list, axis=0)
    qvel_arr = np.stack(qvel_list, axis=0)
    ctrl_arr = np.stack(ctrl_list, axis=0)
    xpos_arr = np.stack(xpos_list, axis=0)
    ts_arr = np.asarray(ts_list, dtype=np.float64)

    if fmt_clean == "npz":
        meta_json = json.dumps(
            {
                "schema": "mujolab-episode-v2",
                "model_id": model_id,
                "control_mode": mode,
                "fps": rate,
                "frames": n_frames,
                "joint_names": joint_names,
            },
            ensure_ascii=False,
        )
        np.savez_compressed(
            out_path,
            qpos=qpos_arr,
            qvel=qvel_arr,
            ctrl=ctrl_arr,
            xpos=xpos_arr,
            timestamps=ts_arr,
            fps=np.array([rate], dtype=np.float64),
            joint_names=np.array(joint_names, dtype=object),
            metadata_json=np.array([meta_json], dtype=object),
        )
    else:
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["t", "base_z", *joint_names])
            for i in range(n_frames):
                bz = float(qpos_arr[i, 2]) if qpos_arr.shape[1] >= 3 else 0.0
                writer.writerow([f"{ts_arr[i]:.4f}", f"{bz:.5f}", *[f"{qpos_arr[i, idx]:.5f}" for idx in qpos_indices]])

    return {
        "ok": True,
        "format": fmt_clean,
        "filename": fname,
        "path": str(out_path),
        "download_url": f"/api/exports/{fname}",
        "frames": n_frames,
        "fps": rate,
        "nq": int(qpos_arr.shape[1]),
        "nu": int(ctrl_arr.shape[1]) if ctrl_arr.ndim == 2 else 0,
        "size_bytes": int(out_path.stat().st_size),
    }


def export_mp4(
    studio: Any,
    *,
    aspect_ratio: str = "16:9",
    duration_sec: float = 4.0,
    fps: float = 24.0,
    camera_mode: str | None = None,
    visual_preset: str | None = None,
    color_scheme: str | None = None,
    material_override: bool | None = None,
    motion_id: str | None = None,
    action_id: str | None = None,
    exports_dir: Path | None = None,
    reveal_finder: bool = False,
) -> dict[str, Any]:
    """Export a studio-lit MP4 clip (supports ``9:16`` 1080x1920 and ``16:9`` 1920x1080)."""
    w, h = resolve_aspect_size(aspect_ratio)
    fps_val = finite_float(fps, "fps", lo=5.0, hi=60.0)
    dur = finite_float(duration_sec, "duration_sec", lo=0.5, hi=30.0)
    n_frames = max(2, int(round(dur * fps_val)))
    dt = 1.0 / fps_val

    with studio._export_lock:
        prev_mode = studio.control_mode
        exp_renderer: OffscreenRenderer | None = None
        exporter: VideoExporter | None = None
        pool: ThreadPoolExecutor | None = None
        try:
            with studio.lock:
                studio.recording = True
                exp_look = studio.look.copy().update(
                    visual_preset=visual_preset,
                    color_scheme=color_scheme,
                    material_override=material_override,
                    camera_mode=camera_mode,
                )
                if motion_id:
                    studio.play_motion(str(motion_id), loop=True)
                elif action_id:
                    studio.play_action(str(action_id), loop=True)
                prev_mode = studio.control_mode
                if prev_mode == "paused":
                    studio.control_mode = "standing_hold"
                model_ref = studio.model
                studio._tracking_lookat = None

            pool = studio._ensure_gl_pool()
            exp_renderer = pool.submit(
                OffscreenRenderer, model_ref, height=h, width=w, look=exp_look
            ).result(timeout=15.0)
            exporter = VideoExporter(
                prefix=f"sim_{studio.model_id}",
                fps=fps_val,
                exports_dir=exports_dir or EXPORTS_DIR,
            )

            def _render_step(frame_idx: int) -> np.ndarray | None:
                with studio.lock:
                    if studio.model is not model_ref:
                        return None
                    studio.advance(dt)
                    return studio.render_rgb(
                        renderer=exp_renderer,
                        aspect_ratio=aspect_ratio,
                        elapsed_sec=frame_idx * dt,
                        look_override=exp_look,
                    )

            for idx in range(n_frames):
                rgb = pool.submit(_render_step, idx).result(timeout=10.0)
                if rgb is None:
                    break
                exporter.write_frame(rgb)
            res = exporter.close()
            exporter = None
            if reveal_finder:
                reveal_in_finder(res.path)
            out = res.as_dict()
            out.update({
                "aspect_ratio": aspect_ratio,
                **exp_look.as_dict(),
                "model_id": studio.model_id,
            })
            return out
        finally:
            if exporter is not None:
                try:
                    exporter.close()
                except Exception:
                    pass
            if exp_renderer is not None and pool is not None:
                try:
                    pool.submit(exp_renderer.close).result(timeout=5.0)
                except Exception:  # pragma: no cover
                    pass
            with studio.lock:
                studio.recording = False
                if prev_mode == "paused":
                    studio.control_mode = "paused"
                if studio.model is not None:
                    apply_model_look(studio.model, studio.look, renderer=None)
                    if studio._renderer is not None:
                        studio._renderer._applied_look_key = None
                studio._look_epoch += 1
