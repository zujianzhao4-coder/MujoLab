"""Unified MP4 offscreen video exporter and ``exports/`` directory manager."""

from __future__ import annotations

import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import EXPORTS_DIR, ROOT_DIR, ensure_dir


@dataclass
class ExportResult:
    ok: bool
    path: str
    filename: str
    frames: int
    fps: float
    duration_sec: float
    size_bytes: int
    width: int = 0
    height: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "path": self.path,
            "filename": self.filename,
            "frames": int(self.frames),
            "fps": round(float(self.fps), 2),
            "duration_sec": round(float(self.duration_sec), 3),
            "size_bytes": int(self.size_bytes),
            "width": int(self.width),
            "height": int(self.height),
        }


def make_export_filename(prefix: str, suffix: str = ".mp4") -> str:
    safe_prefix = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in prefix).strip("_") or "export"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{safe_prefix}_{stamp}{suffix}"


def resolve_export_path(filename: str, exports_dir: Path | None = None) -> Path:
    root = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR).resolve()
    raw = str(filename or "")
    if (
        not raw
        or raw.startswith(".")
        or "\x00" in raw
        or "/" in raw
        or "\\" in raw
        or ".." in raw
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
        or any(ch in raw for ch in ";|&$`()<>\"'*?")
    ):
        raise ValueError("无效的导出文件名")
    clean = Path(raw).name
    if not clean or clean in (".", "..") or clean.startswith(".") or clean != raw.strip():
        raise ValueError("无效的导出文件名")
    target = (root / clean).resolve()
    if target.parent != root:
        raise ValueError("非法导出路径")
    return target


def validate_mp4(path: Path) -> tuple[bool, int, int, int]:
    """Verify an MP4 file can be opened and read back via OpenCV."""
    import cv2

    if not path.is_file() or path.stat().st_size <= 0:
        return False, 0, 0, 0
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False, 0, 0, 0
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return False, 0, 0, 0
        h, w = frame.shape[:2]
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        return True, max(count, 1), int(w), int(h)
    finally:
        cap.release()


class VideoExporter:
    """Stream RGB frames into an MP4 file under ``exports/`` with validation."""

    def __init__(
        self,
        prefix: str = "demo",
        fps: float = 24.0,
        exports_dir: Path | None = None,
        filename: str | None = None,
    ) -> None:
        self.exports_dir = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
        self.filename = Path(filename).name if filename else make_export_filename(prefix)
        self.path = self.exports_dir / self.filename
        self.fps = max(float(fps), 1.0)
        self._writer: Any = None
        self.frames = 0
        self.width = 0
        self.height = 0

    def write_frame(self, rgb: np.ndarray) -> None:
        import cv2

        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"期望 RGB 帧 (H, W, 3)，收到 {arr.shape}")
        h, w = arr.shape[:2]
        if self._writer is None:
            self.width, self.height = int(w), int(h)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (self.width, self.height))
            if not self._writer.isOpened():
                self._writer = None
                raise RuntimeError(f"无法创建 MP4 写入器: {self.path}")
        if (w, h) != (self.width, self.height):
            arr = cv2.resize(arr, (self.width, self.height))
        self._writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        self.frames += 1

    def write_frames(self, frames: Iterable[np.ndarray]) -> ExportResult:
        for frame in frames:
            self.write_frame(frame)
        return self.close()

    def close(self) -> ExportResult:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.frames == 0 or not self.path.exists():
            raise RuntimeError("没有写入任何视频帧")
        ok, _read_frames, w, h = validate_mp4(self.path)
        if not ok:
            raise RuntimeError(f"导出的 MP4 校验失败: {self.path}")
        try:
            rel = str(self.path.resolve().relative_to(ROOT_DIR.resolve()))
        except ValueError:
            rel = str(self.path)
        size_bytes = int(self.path.stat().st_size)
        return ExportResult(
            ok=True,
            path=rel,
            filename=self.filename,
            frames=self.frames,
            fps=self.fps,
            duration_sec=self.frames / self.fps,
            size_bytes=size_bytes,
            width=w or self.width,
            height=h or self.height,
        )


def list_exports(exports_dir: Path | None = None) -> list[dict[str, Any]]:
    root = Path(exports_dir) if exports_dir else EXPORTS_DIR
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_file() or p.name.startswith("."):
            continue
        try:
            rel = str(p.resolve().relative_to(ROOT_DIR.resolve()))
        except ValueError:
            rel = str(p)
        st = p.stat()
        items.append(
            {
                "filename": p.name,
                "path": rel,
                "size_bytes": int(st.st_size),
                "created_at": float(st.st_mtime),
                "url": f"/api/exports/{p.name}",
            }
        )
    return items


def reveal_in_finder(path: Path) -> bool:
    """Reveal an exported file in macOS Finder (best-effort)."""
    if platform.system() != "Darwin" or not path.exists():
        return False
    try:
        subprocess.run(["open", "-R", str(path)], check=False, timeout=5.0)
        return True
    except Exception:  # pragma: no cover
        return False
