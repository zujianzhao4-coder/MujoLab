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
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from studio.core.config import MOTIONS_DIR, ROOT_DIR

MOTION_ID_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff_.-]+")
TRAJECTORY_FILE = "trajectory.npz"
METADATA_FILE = "metadata.json"
KEYFRAME_FILE = "keyframe.xml"
PREVIEW_PNG = "preview.png"
PREVIEW_GIF = "preview.gif"


def _rel_model_path(model_path: str | Path) -> str:
    """Store model paths relative to the project root when possible."""
    path = Path(model_path)
    try:
        return str(path.resolve().relative_to(ROOT_DIR.resolve()))
    except ValueError:
        return str(path)


def slugify(name: str, fallback: str = "motion") -> str:
    cleaned = MOTION_ID_RE.sub("_", (name or "").strip()).strip("._-")
    return cleaned or fallback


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
    lines = [
        f"<!-- {model_name}: retargeted keyframes, paste inside <mujoco><keyframe> -->",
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
) -> MotionMetadata:
    """Write trajectory.npz + metadata.json + keyframe.xml into motions/<id>/."""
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
    summary = summarize_trajectory(
        trajectory.qpos, trajectory.timestamps, trajectory.joint_names,
        trajectory.joint_positions, trajectory.root_positions, trajectory.ground_clearance,
    )
    meta = MotionMetadata(
        motion_id=motion_id,
        name=name,
        model_id=model_id,
        model_path=_rel_model_path(model_path),
        source_video=getattr(extraction, "video_name", "unknown"),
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
        extra={"summary": summary, **(extra or {})},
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
            "size_bytes": sum((entry / f).stat().st_size for f in files),
        })
    return items


def delete_motion(motion_id: str, motions_dir: Path | None = None) -> bool:
    root = Path(motions_dir) if motions_dir else MOTIONS_DIR
    target = root / slugify(motion_id)
    if not target.is_dir() or root.resolve() not in target.resolve().parents:
        return False
    shutil.rmtree(target)
    return True


def motion_dir(motion_id: str, motions_dir: Path | None = None) -> Path:
    root = Path(motions_dir) if motions_dir else MOTIONS_DIR
    return root / slugify(motion_id)
