"""Motion library: burn a retargeted trajectory to disk and read it back.

On-disk layout (one directory per motion)::

    motions/<motion_id>/
        trajectory.npz     qpos, qvel, ctrl, timestamps, fps, joint_names,
                           joint_positions
        metadata.json      name, model_id, source, fps, frames, joint map, ...
        keyframe.xml       <keyframe> XML fragment loadable by MuJoCo
        preview.png        keyframe preview strip (rendered offscreen)
        preview.gif        short animated preview (optional)

``motion_id`` is ``<action name>_<model id>`` with unsafe characters removed, so
the same action retargeted to another robot lands in its own folder.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from studio.core.config import EXAMPLES_DIR, MOTIONS_DIR, ROOT_DIR, clamp, finite_float, safe_float

MOTION_ID_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff_.-]+")
_UNSAFE_ID_CHARS = frozenset("/\\\x00;|&$`<>()*?'\"\n\r\t")
TRAJECTORY_FILE = "trajectory.npz"
TRAJECTORY_ORIG_FILE = "trajectory_orig.npz"
METADATA_FILE = "metadata.json"
KEYFRAME_FILE = "keyframe.xml"
PREVIEW_PNG = "preview.png"
PREVIEW_GIF = "preview.gif"
SKELETON_PNG = "skeleton_strip.png"
POSE_TRACK_FILE = "pose_track.npz"
SOURCE_VIDEO_FILE = "source.mp4"

DEFAULT_CALIBRATION: dict[str, Any] = {
    "height_offset_m": 0.0,
    "mirror": False,
    "trunk_pitch_deg": 0.0,
    "smooth_strength": 0.5,
    "trim_start_s": None,
    "trim_end_s": None,
}


def _rel_model_path(model_path: str | Path) -> str:
    """Store model paths relative to the project root when possible."""
    path = Path(model_path)
    try:
        return str(path.resolve().relative_to(ROOT_DIR.resolve()))
    except ValueError:
        return str(path)


def slugify(name: str, fallback: str = "motion") -> str:
    raw = str(name or "").replace("\x00", "")
    cleaned = MOTION_ID_RE.sub("_", raw.strip()).strip("._-")
    if len(cleaned) > 120:
        cleaned = cleaned[:120].strip("._-")
    return cleaned or fallback


def validate_motion_id(motion_id: str) -> str:
    """Strictly validate an existing ``motion_id`` token against path traversal & injection."""
    raw = str(motion_id or "").strip()
    if not raw or len(raw) > 180:
        raise ValueError("非法动作 ID：不能为空或超长")
    if raw in (".", "..") or raw.startswith(".") or ".." in raw:
        raise ValueError(f"非法动作 ID（禁止路径穿越）: {motion_id!r}")
    if any(ch in _UNSAFE_ID_CHARS or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError(f"非法动作 ID（包含受限字符）: {motion_id!r}")
    cleaned = slugify(raw, fallback="")
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"非法动作 ID: {motion_id!r}")
    return cleaned


def make_motion_id(name: str, model_id: str) -> str:
    return f"{slugify(name, 'motion')}_{slugify(model_id, 'model')}"


@dataclass
class MotionMetadata:
    motion_id: str
    name: str
    model_id: str
    model_path: str
    source_video: str
    source_fps: float
    target_fps: float
    frame_count: int
    duration: float
    nq: int
    nu: int
    joint_names: list[str]
    joint_mapping: dict[str, str]
    playback_mode: str = "kinematic"
    created_at: str = ""
    keyframes: list[int] = field(default_factory=list)
    detection_rate: float = 0.0
    warnings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "motion_id": self.motion_id,
            "name": self.name,
            "model_id": self.model_id,
            "model_path": self.model_path,
            "source_video": self.source_video,
            "source_fps": round(self.source_fps, 4),
            "target_fps": round(self.target_fps, 4),
            "frame_count": self.frame_count,
            "duration": round(self.duration, 4),
            "nq": self.nq,
            "nu": self.nu,
            "joint_names": self.joint_names,
            "joint_mapping": self.joint_mapping,
            "playback_mode": self.playback_mode,
            "created_at": self.created_at,
            "keyframes": self.keyframes,
            "detection_rate": round(self.detection_rate, 4),
            "warnings": self.warnings,
            **self.extra,
        }


def summarize_trajectory(qpos: np.ndarray, timestamps: np.ndarray, joint_names: list[str],
                         joint_positions: dict[str, np.ndarray] | None = None,
                         root_positions: np.ndarray | None = None,
                         clearance: np.ndarray | None = None) -> dict[str, Any]:
    finite = bool(np.all(np.isfinite(qpos)))
    summary: dict[str, Any] = {
        "frames": int(qpos.shape[0]),
        "nq": int(qpos.shape[1]),
        "duration": float(timestamps[-1] - timestamps[0]) if len(timestamps) else 0.0,
        "finite": finite,
        "qpos_min": float(np.min(qpos)),
        "qpos_max": float(np.max(qpos)),
        "root_start": (root_positions[0].round(4).tolist() if root_positions is not None and len(root_positions) else None),
        "root_end": (root_positions[-1].round(4).tolist() if root_positions is not None and len(root_positions) else None),
        "ground_clearance_min": (float(np.min(clearance)) if clearance is not None and len(clearance) else None),
    }
    if joint_positions:
        peaks = {name: float(np.max(np.abs(vals))) for name, vals in list(joint_positions.items())[:12]}
        summary["joint_peak_abs"] = {k: round(v, 4) for k, v in peaks.items()}
    return summary


def _pick_keyframes(qpos: np.ndarray, count: int = 6) -> list[int]:
    """Evenly spaced frames plus the start, for the <keyframe> XML."""
    n = qpos.shape[0]
    if n <= 1:
        return [0]
    count = max(2, min(count, n))
    idx = np.linspace(0, n - 1, count).round().astype(int).tolist()
    return sorted(set([0, *idx]))


def build_keyframe_xml(qpos_frames: np.ndarray, frames: Iterable[int], model_name: str = "motion") -> str:
    """Build a loadable ``<keyframe>`` fragment (one <key> per frame)."""
    safe_comment = "".join(ch for ch in str(model_name or "motion") if ord(ch) >= 32 and ord(ch) != 127).replace("--", "_")
    lines = [
        f"<!-- {safe_comment}: retargeted keyframes, paste inside <mujoco><keyframe> -->",
        "<keyframe>",
    ]
    for i in frames:
        q = qpos_frames[i]
        vals = " ".join(f"{float(v):.6f}" for v in q)
        lines.append(f'  <key name="frame_{i:04d}" qpos="{vals}"/>')
    lines.append("</keyframe>")
    return "\n".join(lines) + "\n"


def save_motion(
    result: Any,
    trajectory: Any,
    extraction: Any,
    track: Any,
    name: str,
    model_id: str,
    model_path: str | Path,
    motions_dir: Path | None = None,
    playback_mode: str = "kinematic",
    extra: dict[str, Any] | None = None,
    source_video_path: Path | str | None = None,
    source_video_rel: str | None = None,
) -> MotionMetadata:
    """Write trajectory.npz + pose_track.npz + source.mp4 + metadata.json + keyframe.xml into motions/<id>/."""
    root = Path(motions_dir) if motions_dir else MOTIONS_DIR
    motion_id = make_motion_id(name, model_id)
    target = root / motion_id
    target.mkdir(parents=True, exist_ok=True)
    frames = _pick_keyframes(trajectory.qpos)
    np.savez_compressed(
        target / TRAJECTORY_FILE,
        qpos=trajectory.qpos.astype(np.float64),
        qvel=trajectory.qvel.astype(np.float64),
        ctrl=trajectory.ctrl.astype(np.float64),
        timestamps=trajectory.timestamps.astype(np.float64),
        fps=np.array([trajectory.fps], dtype=np.float64),
        joint_names=np.array(trajectory.joint_names, dtype=object),
        joint_positions=np.array([trajectory.joint_positions[k] for k in trajectory.joint_names
                                  if k in trajectory.joint_positions], dtype=np.float64),
        root_positions=trajectory.root_positions.astype(np.float64),
        ground_clearance=trajectory.ground_clearance.astype(np.float64),
        keyframe_indices=np.array(frames, dtype=np.int64),
    )
    # Remove any stale recalibration backup when overwriting the motion cleanly
    (target / TRAJECTORY_ORIG_FILE).unlink(missing_ok=True)

    # Persist source video (copy uploaded clips to source.mp4, or link examples/*.mp4)
    source_video_meta = getattr(extraction, "video_name", "unknown")
    has_video = False
    if source_video_rel:
        source_video_meta = str(source_video_rel)
        cand_rel = ROOT_DIR / source_video_meta
        has_video = cand_rel.is_file()
    elif source_video_path is not None:
        src_p = Path(source_video_path)
        if src_p.is_file():
            try:
                src_resolved = src_p.resolve()
                if EXAMPLES_DIR.resolve() in src_resolved.parents:
                    source_video_meta = f"examples/{src_resolved.name}"
                    has_video = True
                else:
                    dst_vid = target / SOURCE_VIDEO_FILE
                    if src_resolved != dst_vid.resolve():
                        shutil.copy2(src_resolved, dst_vid)
                    source_video_meta = SOURCE_VIDEO_FILE
                    has_video = True
            except Exception:
                has_video = False
    elif isinstance(source_video_meta, str) and source_video_meta:
        cand = EXAMPLES_DIR / Path(source_video_meta).name
        if cand.is_file():
            has_video = True

    # Persist pose_track.npz for Sync Scrubber overlays & per-frame diagnostics
    has_pose_track = False
    track_t = getattr(track, "t", None)
    if track_t is not None and len(track_t) > 0:
        t_arr = np.asarray(track_t, dtype=np.float64).reshape(-1)
        n_t = int(t_arr.shape[0])
        img_raw = getattr(track, "image", None)
        wld_raw = getattr(track, "world", None)
        if img_raw is not None and np.asarray(img_raw).ndim == 3 and np.asarray(img_raw).shape[0] == n_t:
            image_xy = np.asarray(img_raw, dtype=np.float32)[:, :33, :2]
        else:
            image_xy = np.zeros((n_t, 33, 2), dtype=np.float32)
        if wld_raw is not None and np.asarray(wld_raw).ndim == 3 and np.asarray(wld_raw).shape[0] == n_t:
            world_xyz = np.asarray(wld_raw, dtype=np.float32)[:, :33, :3]
        else:
            world_xyz = np.zeros((n_t, 33, 3), dtype=np.float32)
        vis_raw = getattr(track, "visibility", None)
        if vis_raw is not None and np.asarray(vis_raw).shape == (n_t, 33):
            visibility = np.clip(np.asarray(vis_raw, dtype=np.float32), 0.0, 1.0)
        else:
            visibility = np.ones((n_t, 33), dtype=np.float32)
        fc_raw = getattr(result, "foot_contact", None)
        if fc_raw is not None and np.asarray(fc_raw).shape == (n_t, 2):
            foot_contact = np.asarray(fc_raw, dtype=np.uint8)
        else:
            foot_contact = np.zeros((n_t, 2), dtype=np.uint8)
        ferr_raw = getattr(result, "frame_err_m", None)
        if ferr_raw is not None and np.asarray(ferr_raw).shape == (n_t,):
            frame_err_m = np.asarray(ferr_raw, dtype=np.float32)
        else:
            frame_err_m = np.full((n_t,), float(getattr(result, "mean_joint_err", 0.0)), dtype=np.float32)
        sc_raw = getattr(result, "self_collisions", None)
        if sc_raw is not None and np.asarray(sc_raw).shape == (n_t,):
            self_collisions = np.asarray(sc_raw, dtype=np.int32)
        else:
            self_collisions = np.zeros((n_t,), dtype=np.int32)
        video_wh = np.array(
            [int(getattr(extraction, "width", 0)), int(getattr(extraction, "height", 0))],
            dtype=np.int32,
        )
        source_fps_arr = np.array([float(getattr(extraction, "source_fps", 30.0))], dtype=np.float64)
        np.savez_compressed(
            target / POSE_TRACK_FILE,
            timestamps=t_arr,
            image_xy=image_xy,
            world_xyz=world_xyz,
            visibility=visibility,
            foot_contact=foot_contact,
            frame_err_m=frame_err_m,
            self_collisions=self_collisions,
            video_wh=video_wh,
            source_fps=source_fps_arr,
        )
        has_pose_track = True

    summary = summarize_trajectory(
        trajectory.qpos, trajectory.timestamps, trajectory.joint_names,
        trajectory.joint_positions, trajectory.root_positions, trajectory.ground_clearance,
    )
    (target / PREVIEW_PNG).unlink(missing_ok=True)
    skeleton_strip = getattr(extraction, "skeleton_strip", None)
    has_skeleton = False
    if skeleton_strip is not None:
        from studio.retarget.pose_backends import save_skeleton_strip

        has_skeleton = save_skeleton_strip(skeleton_strip, target / SKELETON_PNG)
    diagnostics = {
        "pose_backend": getattr(extraction, "pose_backend", "") or getattr(result, "pose_backend", ""),
        "backend_note": getattr(extraction, "backend_note", ""),
        "ik_backend": getattr(result, "ik_backend", "") or "analytical",
        "mean_joint_err": round(float(getattr(result, "mean_joint_err", 0.0)), 5),
        "foot_skating_mm_s": round(float(getattr(result, "foot_skating_mm_s", 0.0)), 2),
        "limit_hit_rate": round(float(getattr(result, "limit_hit_rate", 0.0)), 4),
        "self_collision_rate": round(float(getattr(result, "self_collision_rate", 0.0)), 4),
        "has_skeleton": has_skeleton,
        "has_pose_track": has_pose_track,
        "has_video": has_video,
        "calibration": dict(DEFAULT_CALIBRATION),
    }
    extra_clean = dict(extra or {})
    if "source_video" in extra_clean and source_video_meta == SOURCE_VIDEO_FILE:
        extra_clean["source_video"] = SOURCE_VIDEO_FILE
    meta = MotionMetadata(
        motion_id=motion_id,
        name=name,
        model_id=model_id,
        model_path=_rel_model_path(model_path),
        source_video=source_video_meta,
        source_fps=float(getattr(extraction, "source_fps", 30.0)),
        target_fps=float(getattr(track, "fps", 30.0)),
        frame_count=int(trajectory.qpos.shape[0]),
        duration=float(trajectory.timestamps[-1] if len(trajectory.timestamps) else 0.0),
        nq=int(trajectory.qpos.shape[1]),
        nu=int(trajectory.ctrl.shape[1]),
        joint_names=list(result.joint_names),
        joint_mapping=dict(result.used),
        playback_mode=playback_mode,
        created_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        keyframes=frames,
        detection_rate=float(getattr(extraction, "detection_rate", 0.0)),
        warnings=list(getattr(result, "warnings", [])),
        extra={"summary": summary, **diagnostics, **extra_clean},
    )
    (target / METADATA_FILE).write_text(json.dumps(meta.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    (target / KEYFRAME_FILE).write_text(
        build_keyframe_xml(trajectory.qpos, frames, model_name=f"{name}@{model_id}"), encoding="utf-8"
    )
    return meta


def load_trajectory(motion_dir: Path | str) -> dict[str, Any]:
    path = Path(motion_dir) / TRAJECTORY_FILE
    if not path.exists():
        raise FileNotFoundError(f"缺少 {TRAJECTORY_FILE}: {path}")
    data = np.load(path, allow_pickle=True)
    out = {k: data[k] for k in data.files}
    out["fps"] = float(out["fps"][0]) if np.ndim(out["fps"]) else float(out["fps"])
    out["joint_names"] = [str(n) for n in out["joint_names"].tolist()] if "joint_names" in out else []
    return out


def load_metadata(motion_dir: Path | str) -> dict[str, Any]:
    path = Path(motion_dir) / METADATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"缺少 {METADATA_FILE}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_motions(motions_dir: Path | None = None) -> list[dict[str, Any]]:
    root = Path(motions_dir) if motions_dir else MOTIONS_DIR
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        try:
            meta = load_metadata(entry)
        except Exception:
            continue
        files = {p.name for p in entry.iterdir() if p.is_file()}
        items.append({
            **meta,
            "dir": entry.name,
            "available_files": sorted(files),
            "has_preview": PREVIEW_PNG in files or PREVIEW_GIF in files,
            "has_skeleton": SKELETON_PNG in files,
            "has_pose_track": POSE_TRACK_FILE in files,
            "has_video": SOURCE_VIDEO_FILE in files or bool(resolve_motion_video(entry.name, root)),
            "size_bytes": sum((entry / f).stat().st_size for f in files),
        })
    return items


def delete_motion(motion_id: str, motions_dir: Path | None = None) -> bool:
    target = motion_dir(motion_id, motions_dir)
    root = (Path(motions_dir) if motions_dir else MOTIONS_DIR).resolve()
    if not target.is_dir() or target.resolve().parent != root:
        return False
    shutil.rmtree(target)
    return True


def motion_dir(motion_id: str, motions_dir: Path | None = None) -> Path:
    root = (Path(motions_dir) if motions_dir else MOTIONS_DIR).resolve()
    safe_id = validate_motion_id(motion_id)
    target = (root / safe_id).resolve()
    if target.parent != root:
        raise ValueError(f"非法动作路径: {motion_id!r}")
    return target


def resolve_motion_video(
    motion_id: str,
    motions_dir: Path | None = None,
    examples_dir: Path | None = None,
) -> Path | None:
    """Locate the persisted ``source.mp4`` or linked ``examples/*.mp4`` for a motion."""
    target = motion_dir(motion_id, motions_dir)
    if not target.is_dir():
        return None
    for fname in (SOURCE_VIDEO_FILE, "source.mov", "source.m4v"):
        cand = target / fname
        if cand.is_file():
            return cand
    meta_path = target / METADATA_FILE
    if not meta_path.is_file():
        return None
    try:
        meta = load_metadata(target)
    except Exception:
        return None
    ex_root = Path(examples_dir) if examples_dir else EXAMPLES_DIR
    candidates: list[str] = []
    for key in ("source_video_rel", "source_video"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())
    video_exts = {".mp4", ".mov", ".m4v", ".avi"}
    for raw in candidates:
        p = Path(raw)
        if p.suffix.lower() not in video_exts:
            continue
        # Local inside motion folder
        local_p = target / p.name
        if local_p.is_file():
            return local_p
        # Relative to project root (e.g. examples/shanshenbu_original.mp4)
        rel_p = (ROOT_DIR / p).resolve()
        try:
            if rel_p.is_file() and (
                ex_root.resolve() in rel_p.parents or EXAMPLES_DIR.resolve() in rel_p.parents
            ):
                return rel_p
        except Exception:
            pass
        # Direct filename match inside examples_dir
        ex_p = ex_root / p.name
        if ex_p.is_file():
            return ex_p
    return None


def load_pose_track(motion_path: Path | str) -> dict[str, Any]:
    """Load ``pose_track.npz`` arrays from a motion directory."""
    path = Path(motion_path) / POSE_TRACK_FILE
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {POSE_TRACK_FILE}: {path}")
    with np.load(path, allow_pickle=False) as raw:
        return {k: np.asarray(raw[k]) for k in raw.files}


def _measure_trajectory_contacts_and_collisions(
    model: Any,
    qpos: np.ndarray,
    timestamps: np.ndarray,
    sample_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample foot contacts ``(M, 2)``, self-collisions ``(M,)``, and skating ``mm/s`` along ``qpos``."""
    import mujoco

    from studio.retarget.ik_solver import count_self_collisions, resolve_body_targets

    m_cnt = int(sample_times.shape[0])
    if m_cnt == 0 or qpos.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.uint8), np.zeros((0,), dtype=np.int32), 0.0

    idx = np.clip(np.searchsorted(timestamps, sample_times, side="right") - 1, 0, qpos.shape[0] - 1)
    body_map = resolve_body_targets(model)
    lbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_map["left_foot"]) if "left_foot" in body_map else -1
    rbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_map["right_foot"]) if "right_foot" in body_map else -1

    d = mujoco.MjData(model)
    lp = np.zeros((m_cnt, 3), dtype=float)
    rp = np.zeros((m_cnt, 3), dtype=float)
    self_cols = np.zeros(m_cnt, dtype=np.int32)
    for k, qi in enumerate(idx):
        d.qpos[:] = qpos[int(qi)]
        mujoco.mj_forward(model, d)
        if lbid >= 0:
            lp[k] = d.xpos[lbid]
        if rbid >= 0:
            rp[k] = d.xpos[rbid]
        self_cols[k] = int(count_self_collisions(model, d))

    foot_contact = np.zeros((m_cnt, 2), dtype=np.uint8)
    speeds: list[float] = []
    dts = np.diff(sample_times)
    dt_med = float(np.median(dts[dts > 1e-6])) if np.any(dts > 1e-6) else (1.0 / 30.0)
    z_fl = float(np.percentile(lp[:, 2], 15)) + 0.03 if lbid >= 0 else -1.0
    z_fr = float(np.percentile(rp[:, 2], 15)) + 0.03 if rbid >= 0 else -1.0
    for k in range(m_cnt):
        if lbid >= 0 and lp[k, 2] <= z_fl:
            foot_contact[k, 0] = 1
        if rbid >= 0 and rp[k, 2] <= z_fr:
            foot_contact[k, 1] = 1
        if k > 0:
            dt_k = max(float(sample_times[k] - sample_times[k - 1]), 1e-4)
            if lbid >= 0 and lp[k, 2] <= z_fl and lp[k - 1, 2] <= z_fl:
                speeds.append(float(np.linalg.norm(lp[k, :2] - lp[k - 1, :2])) / dt_k * 1000.0)
            if rbid >= 0 and rp[k, 2] <= z_fr and rp[k - 1, 2] <= z_fr:
                speeds.append(float(np.linalg.norm(rp[k, :2] - rp[k - 1, :2])) / dt_k * 1000.0)
    _ = dt_med
    skating = float(np.median(speeds)) if speeds else 0.0
    return foot_contact, self_cols, skating


def ensure_pose_track_for_motion(
    motion_id: str,
    motions_dir: Path | None = None,
    examples_dir: Path | None = None,
) -> dict[str, Any]:
    """Load ``pose_track.npz`` or regenerate it on demand for pre-existing motions."""
    import mujoco

    target = motion_dir(motion_id, motions_dir)
    if not (target / METADATA_FILE).is_file():
        raise FileNotFoundError(f"未找到动作: {motion_id}")
    if (target / POSE_TRACK_FILE).is_file():
        return load_pose_track(target)

    meta = load_metadata(target)
    traj = load_trajectory(target)
    qpos = np.asarray(traj["qpos"], dtype=float)
    traj_t = np.asarray(traj["timestamps"], dtype=float)
    target_fps = float(meta.get("target_fps") or 30.0)
    mean_err = float(meta.get("mean_joint_err", 0.0))

    model_path = Path(meta["model_path"])
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    model = mujoco.MjModel.from_xml_path(str(model_path)) if model_path.is_file() else None

    video_path = resolve_motion_video(motion_id, motions_dir=motions_dir, examples_dir=examples_dir)
    if video_path is not None and video_path.is_file():
        from studio.core.config import VideoRetargetSettings
        from studio.retarget.video_retarget import build_pose_track, extract_pose_from_video

        ex = extract_pose_from_video(video_path, pose_backend="mediapipe_fast", capture_strip=False)
        track = build_pose_track(ex, VideoRetargetSettings(target_fps=target_fps))
        t_arr = np.asarray(track.t, dtype=np.float64)
        n_t = int(t_arr.shape[0])
        image_xy = np.asarray(track.image[:, :33, :2], dtype=np.float32)
        world_xyz = np.asarray(track.world[:, :33, :3], dtype=np.float32)
        visibility = (
            np.clip(np.asarray(track.visibility, dtype=np.float32), 0.0, 1.0)
            if track.visibility is not None
            else np.ones((n_t, 33), dtype=np.float32)
        )
        video_wh = np.array([int(ex.width), int(ex.height)], dtype=np.int32)
        source_fps_arr = np.array([float(ex.source_fps)], dtype=np.float64)
    else:
        dur = float(traj_t[-1] - traj_t[0]) if traj_t.size >= 2 else 0.0
        n_t = max(2, int(round(dur * target_fps)) + 1) if dur > 0 else max(1, qpos.shape[0])
        t_arr = np.linspace(0.0, dur, n_t, dtype=np.float64) if n_t > 1 else np.zeros(1, dtype=np.float64)
        image_xy = np.zeros((n_t, 33, 2), dtype=np.float32)
        world_xyz = np.zeros((n_t, 33, 3), dtype=np.float32)
        visibility = np.zeros((n_t, 33), dtype=np.float32)
        video_wh = np.array([0, 0], dtype=np.int32)
        source_fps_arr = np.array([target_fps], dtype=np.float64)

    if model is not None:
        foot_contact, self_collisions, _ = _measure_trajectory_contacts_and_collisions(model, qpos, traj_t, t_arr)
    else:
        foot_contact = np.zeros((n_t, 2), dtype=np.uint8)
        self_collisions = np.zeros((n_t,), dtype=np.int32)
    frame_err_m = np.full((n_t,), mean_err, dtype=np.float32)

    np.savez_compressed(
        target / POSE_TRACK_FILE,
        timestamps=t_arr,
        image_xy=image_xy,
        world_xyz=world_xyz,
        visibility=visibility,
        foot_contact=foot_contact,
        frame_err_m=frame_err_m,
        self_collisions=self_collisions,
        video_wh=video_wh,
        source_fps=source_fps_arr,
    )
    return {
        "timestamps": t_arr,
        "image_xy": image_xy,
        "world_xyz": world_xyz,
        "visibility": visibility,
        "foot_contact": foot_contact,
        "frame_err_m": frame_err_m,
        "self_collisions": self_collisions,
        "video_wh": video_wh,
        "source_fps": source_fps_arr,
    }


def _axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    nrm = float(np.linalg.norm(ax))
    if nrm < 1e-9 or abs(angle) < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z = ax / nrm
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=float,
    )


def recalibrate_motion(
    motion_id: str,
    motions_dir: Path | None = None,
    height_offset_m: float = 0.0,
    mirror: bool = False,
    trunk_pitch_deg: float = 0.0,
    smooth_strength: float = 0.5,
    trim_start_s: float | None = None,
    trim_end_s: float | None = None,
    *,
    reset: bool = False,
) -> dict[str, Any]:
    """Instant non-destructive trajectory recalibration backed by ``trajectory_orig.npz``."""
    import mujoco

    from studio.retarget.ik_solver import (
        DifferentialIKSolver,
        IKConfig,
        clip_qpos_to_limits,
        lowest_vertex_z,
    )
    from studio.retarget.smplx_importer import _robot_heading_matrix
    from studio.retarget.video_retarget import (
        _butter_zero_phase,
        compute_qvel,
        load_humanoid_layout,
    )

    target = motion_dir(motion_id, motions_dir)
    if not (target / METADATA_FILE).is_file() or not (target / TRAJECTORY_FILE).is_file():
        raise FileNotFoundError(f"未找到动作: {motion_id}")

    traj_path = target / TRAJECTORY_FILE
    orig_path = target / TRAJECTORY_ORIG_FILE
    if not orig_path.is_file():
        shutil.copy2(traj_path, orig_path)

    meta = load_metadata(target)
    if reset:
        height_offset_m = 0.0
        mirror = False
        trunk_pitch_deg = 0.0
        smooth_strength = 0.5
        trim_start_s = None
        trim_end_s = None
    else:
        height_offset_m = finite_float(height_offset_m, "height_offset_m", lo=-0.30, hi=0.30)
        trunk_pitch_deg = finite_float(trunk_pitch_deg, "trunk_pitch_deg", lo=-30.0, hi=30.0)
        smooth_strength = finite_float(smooth_strength, "smooth_strength", lo=0.0, hi=1.0)
        if trim_start_s is not None:
            trim_start_s = finite_float(trim_start_s, "trim_start_s", lo=0.0, hi=3600.0)
        if trim_end_s is not None:
            trim_end_s = finite_float(trim_end_s, "trim_end_s", lo=0.0, hi=3600.0)

    with np.load(orig_path, allow_pickle=True) as raw:
        orig_data = {k: np.asarray(raw[k]) for k in raw.files}

    qpos = np.asarray(orig_data["qpos"], dtype=np.float64).copy()
    timestamps = np.asarray(orig_data["timestamps"], dtype=np.float64).copy()
    fps = float(orig_data["fps"][0]) if np.ndim(orig_data["fps"]) else float(orig_data["fps"])
    joint_names = [str(n) for n in orig_data["joint_names"].tolist()] if "joint_names" in orig_data else list(meta.get("joint_names", []))

    model_id = str(meta.get("model_id", ""))
    model_path = Path(meta["model_path"])
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    model = mujoco.MjModel.from_xml_path(str(model_path))
    try:
        layout = load_humanoid_layout(model_id)
    except Exception:
        layout = None
    free_adr: int | None = None
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            free_adr = int(model.jnt_qposadr[j])
            break

    # 1. Time-range trim
    orig_t0 = float(timestamps[0]) if timestamps.size else 0.0
    orig_t1 = float(timestamps[-1]) if timestamps.size else 0.0
    t_start = clamp(float(trim_start_s), orig_t0, orig_t1) if trim_start_s is not None else orig_t0
    t_end = clamp(float(trim_end_s), orig_t0, orig_t1) if trim_end_s is not None else orig_t1
    if t_end <= t_start:
        t_start, t_end = orig_t0, orig_t1
    if trim_start_s is not None or trim_end_s is not None:
        mask = (timestamps >= t_start - 1e-6) & (timestamps <= t_end + 1e-6)
        if int(np.sum(mask)) >= 2:
            qpos = qpos[mask]
            timestamps = timestamps[mask] - float(timestamps[mask][0])

    n_steps = int(qpos.shape[0])
    dt = float(model.opt.timestep) if model.opt.timestep > 0 else (1.0 / max(fps, 1.0))

    # Measure neutral heading & joint axes at qpos0 for mirror + trunk pitch
    solver_tmp = DifferentialIKSolver(model, IKConfig(backend="dls_ik", max_iters=1, ground_align=False))
    R_head, _ = _robot_heading_matrix(model, solver_tmp)
    left_ax = R_head[:, 1]
    left_ax = left_ax / max(float(np.linalg.norm(left_ax)), 1e-9)

    d0 = mujoco.MjData(model)
    d0.qpos[:] = model.qpos0
    mujoco.mj_forward(model, d0)

    # 2. Left/right mirror across robot sagittal plane
    if mirror:
        S = np.eye(3, dtype=float) - 2.0 * np.outer(left_ax, left_ax)
        jname_to_id: dict[str, int] = {}
        for j in range(model.njnt):
            jt = int(model.jnt_type[j])
            if jt in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                if jname:
                    jname_to_id[jname] = j
        q_mir = qpos.copy()
        visited: set[int] = set()
        for jname, jid in jname_to_id.items():
            if jid in visited:
                continue
            low = jname.lower()
            partner_id: int | None = None
            if "left" in low:
                cand = jname.replace("left", "right").replace("Left", "Right").replace("LEFT", "RIGHT")
                partner_id = jname_to_id.get(cand)
            elif "right" in low:
                cand = jname.replace("right", "left").replace("Right", "Left").replace("RIGHT", "LEFT")
                partner_id = jname_to_id.get(cand)
            if partner_id is not None and partner_id != jid:
                ax_a = np.asarray(d0.xaxis[jid], dtype=float)
                ax_b = np.asarray(d0.xaxis[partner_id], dtype=float)
                # Reflection reverses rotation pseudovector sign: a_ref = -(S @ a)
                sign = 1.0 if float(np.dot(-(S @ ax_a), ax_b)) >= 0.0 else -1.0
                qa_adr = int(model.jnt_qposadr[jid])
                qb_adr = int(model.jnt_qposadr[partner_id])
                q_mir[:, qa_adr] = sign * qpos[:, qb_adr]
                q_mir[:, qb_adr] = sign * qpos[:, qa_adr]
                visited.add(jid)
                visited.add(partner_id)
            else:
                ax_c = np.asarray(d0.xaxis[jid], dtype=float)
                sign = 1.0 if float(np.dot(-(S @ ax_c), ax_c)) >= 0.0 else -1.0
                qc_adr = int(model.jnt_qposadr[jid])
                q_mir[:, qc_adr] = sign * qpos[:, qc_adr]
                visited.add(jid)

        if free_adr is not None:
            xyz0 = np.asarray(model.qpos0[free_adr : free_adr + 3], dtype=float)
            q_mir[:, free_adr : free_adr + 3] = xyz0[None, :] + (qpos[:, free_adr : free_adr + 3] - xyz0[None, :]) @ S.T
            mat0 = np.zeros(9, dtype=float)
            mujoco.mju_quat2Mat(mat0, model.qpos0[free_adr + 3 : free_adr + 7])
            R0 = mat0.reshape(3, 3)
            # Sagittal reflection in body local frame preserves neutral heading R0 (e.g. L7 facing +y)
            S_body = R0.T @ S @ R0
            mat9 = np.zeros(9, dtype=float)
            q_out4 = np.zeros(4, dtype=float)
            for k in range(n_steps):
                mujoco.mju_quat2Mat(mat9, qpos[k, free_adr + 3 : free_adr + 7])
                R_mir = S @ mat9.reshape(3, 3) @ S_body
                mujoco.mju_mat2Quat(q_out4, R_mir.reshape(9))
                if k > 0 and float(np.dot(q_out4, q_mir[k - 1, free_adr + 3 : free_adr + 7])) < 0.0:
                    q_out4 *= -1.0
                q_mir[k, free_adr + 3 : free_adr + 7] = q_out4
        qpos = q_mir

    # 3. Trunk pitch bias
    pitch_deg = clamp(float(trunk_pitch_deg), -30.0, 30.0)
    if abs(pitch_deg) > 1e-4:
        pitch_rad = math.radians(pitch_deg)
        waist_j = layout.joint_of("waist_pitch_joint", "waist_pitch") if layout is not None else None
        if waist_j is not None:
            w_adr = int(model.jnt_qposadr[waist_j])
            ax_w = np.asarray(d0.xaxis[waist_j], dtype=float)
            w_sign = 1.0 if float(np.dot(ax_w, left_ax)) >= 0.0 else -1.0
            qpos[:, w_adr] += w_sign * 0.70 * pitch_rad
            pelvis_pitch = 0.30 * pitch_rad
        else:
            pelvis_pitch = pitch_rad
        if free_adr is not None and abs(pelvis_pitch) > 1e-6:
            R_bias = _axis_angle_to_mat(left_ax, pelvis_pitch)
            mat9 = np.zeros(9, dtype=float)
            q_out4 = np.zeros(4, dtype=float)
            for k in range(n_steps):
                mujoco.mju_quat2Mat(mat9, qpos[k, free_adr + 3 : free_adr + 7])
                R_new = R_bias @ mat9.reshape(3, 3)
                mujoco.mju_mat2Quat(q_out4, R_new.reshape(9))
                if k > 0 and float(np.dot(q_out4, qpos[k - 1, free_adr + 3 : free_adr + 7])) < 0.0:
                    q_out4 *= -1.0
                qpos[k, free_adr + 3 : free_adr + 7] = q_out4

    # 4. Zero-phase Butterworth smoothing adjustment (0.5 = neutral, >0.5 = smoother)
    smooth_s = clamp(float(smooth_strength), 0.0, 1.0)
    if smooth_s > 0.505 and n_steps >= 16:
        cutoff_hz = clamp(12.0 - (smooth_s - 0.5) * 19.0, 2.5, 12.0)
        eff_fps = 1.0 / max(dt, 1e-5)
        if free_adr is not None:
            qpos[:, free_adr : free_adr + 3] = _butter_zero_phase(
                qpos[:, free_adr : free_adr + 3], eff_fps, cutoff_hz=cutoff_hz, order=4
            )
        hinge_cols = [
            int(model.jnt_qposadr[j])
            for j in range(model.njnt)
            if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        ]
        if hinge_cols:
            qpos[:, hinge_cols] = _butter_zero_phase(
                qpos[:, hinge_cols], eff_fps, cutoff_hz=cutoff_hz, order=4
            )

    # 5. Vertical ground offset
    dz = clamp(float(height_offset_m), -0.30, 0.30)
    if free_adr is not None and abs(dz) > 1e-6:
        qpos[:, free_adr + 2] += dz

    # Clip joints, normalize quaternions, recompute exact (n_steps, nv) qvel & ctrl
    for k in range(n_steps):
        qpos[k] = clip_qpos_to_limits(model, qpos[k])
    if free_adr is not None:
        for k in range(1, n_steps):
            if float(np.dot(qpos[k, free_adr + 3 : free_adr + 7], qpos[k - 1, free_adr + 3 : free_adr + 7])) < 0.0:
                qpos[k, free_adr + 3 : free_adr + 7] *= -1.0

    qvel = compute_qvel(model, qpos, dt)
    ctrl = np.zeros((n_steps, model.nu), dtype=np.float64)
    for a in range(model.nu):
        if int(model.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[a, 0])
        if 0 <= jid < model.njnt:
            qadr = int(model.jnt_qposadr[jid])
            lo_c, hi_c = float(model.actuator_ctrlrange[a, 0]), float(model.actuator_ctrlrange[a, 1])
            ctrl[:, a] = np.clip(qpos[:, qadr], lo_c, hi_c) if bool(model.actuator_ctrllimited[a]) else qpos[:, qadr]

    # Recompute foot-only clearance, foot skating & self-collision rate
    foot_geoms = layout.ground_geoms() if layout is not None else []
    probe_idx = np.unique(np.linspace(0, max(n_steps - 1, 0), min(n_steps, 120)).round().astype(int))
    probe_clr = np.empty(len(probe_idx), dtype=float)
    for pi, k in enumerate(probe_idx):
        d0.qpos[:] = qpos[int(k)]
        mujoco.mj_forward(model, d0)
        probe_clr[pi] = lowest_vertex_z(model, d0, geom_ids=foot_geoms or None)
    clearance = np.interp(np.arange(n_steps), probe_idx, probe_clr) if n_steps > 1 else probe_clr

    sample_times = timestamps[probe_idx]
    _, self_cols_probe, foot_skating_mm_s = _measure_trajectory_contacts_and_collisions(
        model, qpos, timestamps, sample_times
    )
    self_collision_rate = float(np.mean(self_cols_probe > 0)) if self_cols_probe.size else 0.0

    # Rebuild joint_positions & root_positions & keyframes
    joint_positions_dict: dict[str, np.ndarray] = {}
    for jname in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            joint_positions_dict[jname] = qpos[:, int(model.jnt_qposadr[jid])].copy()
    root_positions = qpos[:, free_adr : free_adr + 3].copy() if free_adr is not None else np.zeros((n_steps, 3))
    keyframes = _pick_keyframes(qpos)
    duration = float(timestamps[-1] - timestamps[0]) if n_steps >= 2 else 0.0

    np.savez_compressed(
        traj_path,
        qpos=qpos.astype(np.float64),
        qvel=qvel.astype(np.float64),
        ctrl=ctrl.astype(np.float64),
        timestamps=timestamps.astype(np.float64),
        fps=np.array([1.0 / max(dt, 1e-6)], dtype=np.float64),
        joint_names=np.array(joint_names, dtype=object),
        joint_positions=np.array(
            [joint_positions_dict[k] for k in joint_names if k in joint_positions_dict],
            dtype=np.float64,
        ),
        root_positions=root_positions.astype(np.float64),
        ground_clearance=clearance.astype(np.float64),
        keyframe_indices=np.array(keyframes, dtype=np.int64),
    )
    (target / KEYFRAME_FILE).write_text(
        build_keyframe_xml(qpos, keyframes, model_name=f"{meta.get('name', motion_id)}@{model_id}"),
        encoding="utf-8",
    )
    (target / PREVIEW_PNG).unlink(missing_ok=True)

    calibration = {
        "height_offset_m": round(dz, 4),
        "mirror": bool(mirror),
        "trunk_pitch_deg": round(pitch_deg, 2),
        "smooth_strength": round(smooth_s, 3),
        "trim_start_s": round(float(trim_start_s), 4) if trim_start_s is not None and not reset else None,
        "trim_end_s": round(float(trim_end_s), 4) if trim_end_s is not None and not reset else None,
    }
    summary = summarize_trajectory(
        qpos, timestamps, joint_names, joint_positions_dict, root_positions, clearance
    )
    meta["frame_count"] = n_steps
    meta["duration"] = round(duration, 4)
    meta["keyframes"] = keyframes
    meta["foot_skating_mm_s"] = round(foot_skating_mm_s, 2)
    meta["self_collision_rate"] = round(self_collision_rate, 4)
    meta["calibration"] = calibration
    meta["summary"] = summary
    (target / METADATA_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "motion_id": meta["motion_id"],
        "calibration": calibration,
        "metadata": meta,
        "diagnostics": {
            "motion_id": meta["motion_id"],
            "model_id": model_id,
            "frame_count": n_steps,
            "duration": round(duration, 4),
            "mean_tracking_err_cm": round(float(meta.get("mean_joint_err", 0.0)) * 100.0, 2),
            "foot_skating_mm_s": round(foot_skating_mm_s, 2),
            "self_collision_rate": round(self_collision_rate, 4),
            "limit_hit_rate": float(meta.get("limit_hit_rate", 0.0)),
            "calibration": calibration,
        },
    }
