"""Level 2 cloud synchronization (rclone -> Google Drive) and 6-DoF scene bundle exporter."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import EXPORTS_DIR, ROOT_DIR, ensure_dir
from .registry import MODEL_BY_ID
from .video_export import list_exports, resolve_export_path

REMOTE_NAME = "gdrive-main"
REMOTE_BUNDLES_SUBDIR = "CreatorHub/02_Scene_Bundles"
REMOTE_CLIPS_SUBDIR = "CreatorHub/03_Ready_Clips"
REMOTE_BUNDLES_DIR = f"{REMOTE_NAME}:{REMOTE_BUNDLES_SUBDIR}/"
REMOTE_CLIPS_DIR = f"{REMOTE_NAME}:{REMOTE_CLIPS_SUBDIR}/"


def find_rclone() -> str | None:
    """Locate the ``rclone`` binary without hardcoding user-specific paths."""
    found = shutil.which("rclone")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/rclone", "/usr/local/bin/rclone", "/usr/bin/rclone"):
        if Path(candidate).is_file():
            return candidate
    return None


def list_rclone_remotes(rclone_bin: str | None = None, timeout_s: float = 5.0) -> tuple[bool, list[str], str]:
    """Query configured remotes via ``rclone listremotes``."""
    exe = rclone_bin or find_rclone()
    if not exe:
        return False, [], "未检测到 rclone 可执行文件"
    try:
        proc = subprocess.run(
            [exe, "listremotes"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return False, [], f"执行 rclone 失败: {exc}"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return False, [], err or f"rclone 返回退出码 {proc.returncode}"
    remotes = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    return True, remotes, ""


def get_cloud_status(exports_dir: Path | None = None) -> dict[str, Any]:
    """Return local ``rclone`` / ``gdrive-main:`` readiness and recent local exports."""
    exe = find_rclone()
    remotes: list[str] = []
    reason = ""
    ready = False
    if exe:
        ok, remotes, reason = list_rclone_remotes(exe)
        if ok:
            ready = f"{REMOTE_NAME}:" in remotes
            if not ready:
                reason = f"rclone 已安装但未配置 {REMOTE_NAME}:"
    else:
        reason = "未找到 rclone（可通过 brew install rclone 安装）"
    return {
        "ok": True,
        "rclone_available": bool(exe),
        "rclone_path": exe,
        "gdrive_main_ready": bool(ready),
        "remotes": remotes,
        "remote_clips_dir": REMOTE_CLIPS_DIR,
        "remote_bundles_dir": REMOTE_BUNDLES_DIR,
        "reason": reason,
        "recent_exports": list_exports(exports_dir or EXPORTS_DIR)[:20],
    }


def sync_file_to_gdrive(
    local_path: Path,
    remote_subdir: str,
    *,
    remote_name: str = REMOTE_NAME,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Upload one local file to Google Drive via ``rclone copy`` (non-destructive)."""
    src = Path(local_path)
    if not src.is_file():
        raise FileNotFoundError(f"待同步文件不存在: {src}")
    exe = find_rclone()
    if not exe:
        return {
            "ok": False,
            "local_path": str(src),
            "remote_path": None,
            "message": "未找到 rclone 可执行文件",
        }
    ok, remotes, reason = list_rclone_remotes(exe)
    if not ok or f"{remote_name}:" not in remotes:
        return {
            "ok": False,
            "local_path": str(src),
            "remote_path": None,
            "message": reason or f"未配置远端 {remote_name}:",
        }
    clean_subdir = remote_subdir.strip("/")
    remote_dir = f"{remote_name}:{clean_subdir}"
    remote_file = f"{remote_dir}/{src.name}"
    proc = subprocess.run(
        [exe, "copy", str(src), remote_dir],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return {
            "ok": False,
            "local_path": str(src),
            "remote_path": remote_file,
            "message": f"rclone copy 失败: {err or proc.returncode}",
        }
    return {
        "ok": True,
        "local_path": str(src),
        "remote_path": remote_file,
        "message": f"已同步到 {remote_file}",
    }


def sync_ready_clips(
    filenames: list[str] | None = None,
    *,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Sync specified MP4 clip(s) — or the latest MP4 — to ``gdrive-main:CreatorHub/03_Ready_Clips/``."""
    root = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
    targets: list[Path] = []
    if filenames:
        for fn in filenames:
            p = resolve_export_path(str(fn), root)
            if not p.is_file():
                raise FileNotFoundError(f"导出文件不存在: {fn}")
            targets.append(p)
    else:
        mp4s = [
            p
            for p in sorted(root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            if p.is_file() and p.suffix.lower() == ".mp4"
        ]
        if not mp4s:
            raise FileNotFoundError("exports/ 目录中还没有可同步的 MP4 文件")
        targets.append(mp4s[0])

    synced: list[dict[str, Any]] = []
    all_ok = True
    messages: list[str] = []
    for p in targets:
        res = sync_file_to_gdrive(p, REMOTE_CLIPS_SUBDIR)
        synced.append({"filename": p.name, "ok": bool(res["ok"]), "remote_path": res["remote_path"], "message": res["message"]})
        if not res["ok"]:
            all_ok = False
        messages.append(str(res["message"]))

    return {
        "ok": all_ok,
        "synced_files": synced,
        "remote_dir": REMOTE_CLIPS_DIR,
        "message": "; ".join(messages),
    }


def export_scene_bundle(
    studio: Any,
    *,
    name: str | None = None,
    duration_sec: float = 3.0,
    fps: float = 30.0,
    aspect_ratio: str = "16:9",
    camera_mode: str | None = None,
    visual_preset: str | None = None,
    color_scheme: str | None = None,
    motion_id: str | None = None,
    action_id: str | None = None,
    upload_to_cloud: bool = False,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Sample a 6-DoF ``body_xpos``/``body_xquat``/``qpos`` scene bundle ``.npz`` for Colab Blender."""
    import mujoco

    exp_root = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
    bundles_dir = ensure_dir(exp_root / "bundles")

    fps_val = max(5.0, min(float(fps), 60.0))
    dur = max(0.5, min(float(duration_sec), 30.0))
    n_frames = max(2, int(round(dur * fps_val)))
    dt = 1.0 / fps_val

    xpos_list: list[np.ndarray] = []
    xquat_list: list[np.ndarray] = []
    qpos_list: list[np.ndarray] = []

    with studio.lock:
        if motion_id:
            studio.play_motion(str(motion_id), loop=True)
        elif action_id:
            studio.play_action(str(action_id), loop=True)
        prev_mode = studio.control_mode
        if prev_mode == "paused":
            studio.control_mode = "standing_hold"

        m = studio.model
        d = studio.data
        nbody = int(m.nbody)
        body_names = np.array(
            [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}" for b in range(nbody)],
            dtype=str,
        )
        center, radius = studio._movable_bounds()
        cam_dict = studio.camera_dict()
        look_dict = studio.look.copy().update(
            visual_preset=visual_preset,
            color_scheme=color_scheme,
            camera_mode=camera_mode,
        ).as_dict()
        model_id = str(studio.model_id)
        spec = MODEL_BY_ID.get(model_id)

        try:
            for _ in range(n_frames):
                studio.advance(dt)
                mujoco.mj_forward(m, d)
                xpos_list.append(np.asarray(d.xpos, dtype=np.float32).copy())
                xquat_list.append(np.asarray(d.xquat, dtype=np.float32).copy())
                qpos_list.append(np.asarray(d.qpos, dtype=np.float32).copy())
        finally:
            if prev_mode == "paused":
                studio.control_mode = "paused"

    body_xpos = np.stack(xpos_list, axis=0).astype(np.float32)
    body_xquat = np.stack(xquat_list, axis=0).astype(np.float32)
    qpos_arr = np.stack(qpos_list, axis=0).astype(np.float32)

    meta = {
        "model_id": model_id,
        "model_name": getattr(spec, "name", model_id),
        "mjcf_relpath": getattr(spec, "rel_path", ""),
        "source_repo": getattr(spec, "source_repo", ""),
        "visual_preset": look_dict["visual_preset"],
        "color_scheme": look_dict["color_scheme"],
        "camera_mode": look_dict["camera_mode"],
        "aspect_ratio": aspect_ratio,
        "fps": float(fps_val),
        "frames": int(n_frames),
        "nbody": int(nbody),
        "camera_params": {
            **cam_dict,
            "center": [round(float(v), 4) for v in center],
            "radius": round(float(radius), 4),
        },
    }

    stem_raw = name or f"{model_id}_{studio.action.action_id if studio.action else 'pose'}"
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem_raw).strip("_") or "bundle"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_stem}_{stamp}.npz"
    out_path = bundles_dir / filename

    np.savez_compressed(
        out_path,
        body_xpos=body_xpos,
        body_xquat=body_xquat,
        body_names=body_names,
        qpos=qpos_arr,
        fps=np.array(fps_val, dtype=np.float32),
        metadata_json=np.array(json.dumps(meta, ensure_ascii=False)),
    )

    try:
        rel_path = str(out_path.resolve().relative_to(ROOT_DIR.resolve()))
    except ValueError:
        rel_path = str(out_path)

    cloud_synced = False
    remote_path: str | None = None
    msg = f"已导出 6-DoF 场景轨迹包 {filename}"
    if upload_to_cloud:
        sync_res = sync_file_to_gdrive(out_path, REMOTE_BUNDLES_SUBDIR)
        cloud_synced = bool(sync_res.get("ok"))
        remote_path = sync_res.get("remote_path")
        msg = f"{msg}；{sync_res.get('message', '')}"

    return {
        "ok": True,
        "path": rel_path,
        "filename": filename,
        "frames": int(n_frames),
        "fps": round(float(fps_val), 2),
        "nbody": int(nbody),
        "cloud_synced": cloud_synced,
        "remote_path": remote_path,
        "message": msg,
    }


__all__ = [
    "REMOTE_BUNDLES_DIR",
    "REMOTE_CLIPS_DIR",
    "REMOTE_NAME",
    "export_scene_bundle",
    "find_rclone",
    "get_cloud_status",
    "list_rclone_remotes",
    "sync_file_to_gdrive",
    "sync_ready_clips",
]
