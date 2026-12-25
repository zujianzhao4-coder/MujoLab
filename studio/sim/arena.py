"""Multi-robot side-by-side comparison PK engine with composite grid rendering and MP4 export."""

from __future__ import annotations

import functools
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HUD_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
)

_ASCII_SLUG_MAP: tuple[tuple[str, str], ...] = (
    ("闪身步", "shanshenbu"),
    ("原版视频", "original"),
    ("演示", "demo"),
    ("挥手", "wave"),
    ("深蹲", "squat"),
    ("踏步", "march"),
    ("扭腰", "twist"),
    ("立正", "stand"),
)


@functools.lru_cache(maxsize=8)
def _load_hud_font(size: int) -> Any | None:
    try:
        from PIL import ImageFont
    except Exception:
        return None
    for path in _HUD_FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, int(size))
            except Exception:
                continue
    return None


def _ascii_safe_hud_text(text: str) -> str:
    """Normalize non-ASCII HUD labels so ``cv2.putText`` never emits ``???``."""
    out = str(text or "")
    for src, dst in _ASCII_SLUG_MAP:
        out = out.replace(src, dst)
    out = out.replace("（", "_").replace("）", "").replace("(", "_").replace(")", "")
    out = re.sub(r"[^\x20-\x7e]+", "_", out)
    out = re.sub(r"_+", "_", out).strip(" _")
    return out or "motion"


def _draw_hud_text(
    bgr: np.ndarray,
    text: str,
    *,
    x: int,
    pad_h: int,
    font_size: int,
    color_rgb: tuple[int, int, int],
    cv_scale: float,
) -> np.ndarray:
    font = _load_hud_font(font_size)
    if font is not None:
        from PIL import Image, ImageDraw

        rgb = bgr[:, :, ::-1].copy()
        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)
        y_center = max(font_size // 2 + 1, (pad_h - 10) // 2)
        draw.text((x, y_center), text, font=font, fill=color_rgb, anchor="lm")
        return np.asarray(img)[:, :, ::-1].copy()

    import cv2

    safe = _ascii_safe_hud_text(text)
    color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
    cv2.putText(bgr, safe, (x, max(16, pad_h - 16)), cv2.FONT_HERSHEY_SIMPLEX, cv_scale, color_bgr, 1, cv2.LINE_AA)
    return bgr

from studio.core.config import EXPORTS_DIR, MOTIONS_DIR, finite_float
from studio.core.registry import MODEL_BY_ID
from studio.core.render import OffscreenRenderer, encode_jpeg_b64, resolve_aspect_size
from studio.core.studio_look import StudioLookConfig, apply_model_look, compute_studio_camera
from studio.core.video_export import VideoExporter, reveal_in_finder
from studio.sim.engine import SimStudio
from studio.sim.joint_semantics import parse_joint
from studio.sim.motion_library import load_metadata, load_trajectory, make_motion_id, motion_dir

HUMANOID_MODELS: tuple[str, ...] = (
    "robotera_l7",
    "robotera_star1",
    "robotera_xbot_l",
    "unitree_g1",
    "unitree_h1",
    "booster_t1",
    "fourier_n1",
    "fourier_gr2",
    "agibot_x2",
    "agility_cassie",
)


@dataclass
class ArenaMetric:
    model_id: str
    name: str
    dof: int = 0
    limit_hit_rate: float = 0.0
    dof_utilization: float = 0.0
    tracking_error_rad: float = 0.0
    base_z: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "dof": int(self.dof),
            "limit_hit_rate": round(float(self.limit_hit_rate), 4),
            "dof_utilization": round(float(self.dof_utilization), 4),
            "tracking_error_rad": round(float(self.tracking_error_rad), 4),
            "base_z": round(float(self.base_z), 4),
        }


class MultiRobotArena:
    """Side-by-side multi-humanoid PK engine (2..4 robots)."""

    TILE_H = 360
    TILE_W = 480

    def __init__(self, motions_dir: Any = None, look: StudioLookConfig | None = None) -> None:
        self.lock = threading.RLock()
        self._export_lock = threading.Lock()
        self.motions_dir = Path(motions_dir) if motions_dir else MOTIONS_DIR
        self.look = look if look is not None else StudioLookConfig()
        self.running = False
        self.models: list[str] = ["robotera_l7", "unitree_g1", "agibot_x2", "fourier_gr2"]
        self.active_motion_id: str | None = None
        self.active_action_id: str | None = "stand"
        self.speed: float = 1.0
        self.loop: bool = True
        self.progress: float = 0.0
        self.recording: bool = False
        self.metrics: list[ArenaMetric] = []
        self._studios: dict[str, SimStudio] = {}
        self._last_step_t: float = 0.0
        self._last_frame_b64: str = ""
        self._gl_pool: ThreadPoolExecutor | None = None
        self._renderers: dict[str, OffscreenRenderer] = {}
        self._dof_cache: dict[str, int] = {}

    def available_humanoids(self) -> list[dict[str, Any]]:
        import mujoco

        out: list[dict[str, Any]] = []
        for mid in HUMANOID_MODELS:
            spec = MODEL_BY_ID.get(mid)
            if spec is not None and spec.path.exists():
                dof = self._dof_cache.get(mid)
                if dof is None:
                    try:
                        m = mujoco.MjModel.from_xml_path(str(spec.path))
                        dof = int(m.nv)
                        self._dof_cache[mid] = dof
                    except Exception:
                        dof = 0
                out.append({"id": mid, "name": spec.name, "vendor": spec.vendor, "dof": dof})
        return out

    def _ensure_studios(self, model_ids: list[str]) -> None:
        # Close studios not in model_ids
        stale = [mid for mid in self._studios if mid not in model_ids]
        for mid in stale:
            st = self._studios.pop(mid)
            try:
                st.close()
            except Exception:
                pass
            self._close_renderer(mid)
        for mid in model_ids:
            if mid not in self._studios:
                self._studios[mid] = SimStudio(
                    mid,
                    control_mode="standing_hold",
                    motions_dir=self.motions_dir,
                    height=self.TILE_H,
                    width=self.TILE_W,
                    look=self.look,
                )

    def _apply_action_to_all(self) -> None:
        motion_id = self.active_motion_id
        action_id = self.active_action_id or "stand"
        if motion_id:
            self._apply_motion_to_all(motion_id)
            return
        for mid in self.models:
            st = self._studios.get(mid)
            if st is None:
                continue
            try:
                st.play_action(action_id, loop=self.loop, speed=self.speed)
            except KeyError:
                st.play_action("stand", loop=self.loop, speed=self.speed)

    def _apply_motion_to_all(self, motion_id: str) -> None:
        src_dir = motion_dir(motion_id, self.motions_dir)
        if not (src_dir / "metadata.json").is_file():
            raise FileNotFoundError(f"未找到动作: {motion_id}")
        meta = load_metadata(src_dir)
        traj = load_trajectory(src_dir)
        qpos = np.asarray(traj["qpos"], dtype=float)
        src_model_id = str(meta.get("model_id") or "")
        src_name = str(meta.get("name") or motion_id)
        src_joints: list[str] = list(meta.get("joint_names") or [])
        duration = float(meta.get("duration") or 3.0)

        import mujoco

        src_spec = MODEL_BY_ID.get(src_model_id)
        src_model = mujoco.MjModel.from_xml_path(str(src_spec.path)) if src_spec and src_spec.path.exists() else None
        src_qadr: dict[str, int] = {}
        if src_model is not None:
            for j in range(src_model.njnt):
                jname = mujoco.mj_id2name(src_model, mujoco.mjtObj.mjOBJ_JOINT, j)
                if jname:
                    src_qadr[jname] = int(src_model.jnt_qposadr[j])

        # Build semantic role curves once: (side, role) -> array(T)
        role_curves: dict[tuple[str, str], np.ndarray] = {}
        if src_qadr and src_joints:
            src_q0 = src_model.qpos0
            for jname in src_joints:
                adr = src_qadr.get(jname)
                if adr is None or adr >= qpos.shape[1]:
                    continue
                sem = parse_joint(jname)
                if sem.role:
                    role_curves.setdefault(sem.key(), qpos[:, adr] - float(src_q0[adr]))

        sample_idx = np.unique(np.linspace(0, max(0, qpos.shape[0] - 1), min(qpos.shape[0], 24)).round().astype(int))

        for mid in self.models:
            st = self._studios.get(mid)
            if st is None:
                continue
            if mid == src_model_id:
                st.play_motion(motion_id, speed=self.speed, loop=self.loop)
                continue
            sibling_id = make_motion_id(src_name, mid)
            sibling_dir = motion_dir(sibling_id, self.motions_dir)
            if (sibling_dir / "metadata.json").is_file():
                st.play_motion(sibling_id, speed=self.speed, loop=self.loop)
                continue
            # Cross-model semantic keyframe mapping with true per-segment durations
            keyframes: list[dict[str, Any]] = []
            prev_t = 0.0
            for idx in sample_idx:
                t_val = float(idx) / max(float(qpos.shape[0] - 1), 1.0) * max(duration, 0.5)
                seg_dur = max(0.04, t_val - prev_t) if keyframes else max(0.04, max(duration, 0.5) / max(len(sample_idx), 1))
                prev_t = t_val
                joints_map: dict[str, float] = {}
                for (side, role), curve in role_curves.items():
                    key = f"{side}_{role}" if side else role
                    joints_map[key] = float(curve[idx])
                keyframes.append({"t": round(t_val, 4), "duration": round(seg_dur, 4), "joints": joints_map})
            st.play_keyframes(keyframes, label=src_name, loop=self.loop, speed=self.speed)

    def start(
        self,
        model_ids: list[str],
        motion_id: str | None = None,
        action_id: str | None = "wave",
        loop: bool = True,
        speed: float | None = None,
    ) -> dict[str, Any]:
        if len(model_ids) < 2 or len(model_ids) > 4:
            raise ValueError("对比模型数量必须为 2 到 4 个")
        for mid in model_ids:
            if mid not in MODEL_BY_ID:
                raise KeyError(f"未知模型: {mid}")
            if not MODEL_BY_ID[mid].path.exists():
                raise FileNotFoundError(f"模型文件缺失: {MODEL_BY_ID[mid].rel_path}")
        with self.lock:
            self.models = list(model_ids)
            self.active_motion_id = motion_id
            self.active_action_id = action_id if not motion_id else None
            self.loop = bool(loop)
            if speed is not None:
                self.speed = max(0.25, min(float(speed), 2.0))
            self._ensure_studios(self.models)
            self._apply_action_to_all()
            self.running = True
            self.progress = 0.0
            self._last_step_t = time.perf_counter()
            self._refresh_metrics()
            return self.state()

    def stop(self) -> dict[str, Any]:
        with self.lock:
            self.running = False
            for st in self._studios.values():
                try:
                    st.close()
                except Exception:
                    pass
            self._studios.clear()
            self._close_all_renderers()
            return {"ok": True, "running": False}

    def set_action(
        self,
        motion_id: str | None = None,
        action_id: str | None = None,
        speed: float | None = None,
        loop: bool | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if motion_id is not None:
                self.active_motion_id = motion_id
                self.active_action_id = None
            if action_id is not None:
                self.active_action_id = action_id
                self.active_motion_id = None
            if speed is not None:
                self.speed = max(0.25, min(float(speed), 2.0))
            if loop is not None:
                self.loop = bool(loop)
            if self._studios:
                self._apply_action_to_all()
            self._refresh_metrics()
            return self.state()

    def step_all(self, dt: float = 1.0 / 24.0) -> None:
        with self.lock:
            if not self._studios:
                self._ensure_studios(self.models)
                self._apply_action_to_all()
            progresses: list[float] = []
            for mid in self.models:
                st = self._studios.get(mid)
                if st is None:
                    continue
                with st.lock:
                    st.advance(dt)
                    if st.action is not None:
                        progresses.append(float(st.action.progress))
            if progresses:
                self.progress = float(np.mean(progresses))
            self._refresh_metrics()

    def _refresh_metrics(self) -> None:
        metrics: list[ArenaMetric] = []
        for mid in self.models:
            st = self._studios.get(mid)
            if st is None or st.model is None:
                metrics.append(ArenaMetric(model_id=mid, name=MODEL_BY_ID[mid].name))
                continue
            with st.lock:
                qadr = st._qposadr
                ranges = st._range
                default = st._default
                target = st._target
                d = st.data
                n_j = max(len(qadr), 1)
                hits = 0
                utils: list[float] = []
                errs: list[float] = []
                for jname, adr in qadr.items():
                    lo, hi = ranges.get(jname, (-math.pi, math.pi))
                    span = max(hi - lo, 1e-4)
                    val = float(d.qpos[adr])
                    if val <= lo + 0.02 * span or val >= hi - 0.02 * span:
                        hits += 1
                    q0 = float(default.get(jname, 0.0))
                    utils.append(min(1.0, abs(val - q0) / (0.5 * span)))
                    tgt = float(target.get(jname, q0))
                    errs.append((val - tgt) ** 2)
                bz = st.current_base_z()
                if not math.isfinite(bz):
                    bz = 0.0
                metrics.append(
                    ArenaMetric(
                        model_id=mid,
                        name=MODEL_BY_ID[mid].name,
                        dof=len(qadr),
                        limit_hit_rate=hits / n_j,
                        dof_utilization=float(np.mean(utils)) if utils else 0.0,
                        tracking_error_rad=math.sqrt(float(np.mean(errs))) if errs else 0.0,
                        base_z=bz,
                    )
                )
        self.metrics = metrics

    # ------------------------------------------------------------------
    # offscreen grid rendering (single-thread GL owner)
    # ------------------------------------------------------------------
    def _ensure_gl_pool(self) -> ThreadPoolExecutor:
        if self._gl_pool is None:
            self._gl_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arena-gl")
        return self._gl_pool

    def _close_renderer(self, mid: str) -> None:
        r = self._renderers.pop(mid, None)
        if r is not None and self._gl_pool is not None:
            try:
                self._gl_pool.submit(r.close).result(timeout=2.0)
            except Exception:
                pass

    def _close_all_renderers(self) -> None:
        keys = list(self._renderers.keys())
        for k in keys:
            self._close_renderer(k)

    def _render_tile_on_gl(
        self,
        mid: str,
        model: Any,
        qpos: np.ndarray,
        camera: dict[str, Any],
        tile_w: int | None = None,
        tile_h: int | None = None,
        look_override: StudioLookConfig | None = None,
        elapsed_sec: float = 0.0,
    ) -> np.ndarray:
        import mujoco

        w = int(tile_w or self.TILE_W)
        h = int(tile_h or self.TILE_H)
        active_look = look_override if look_override is not None else self.look
        renderer = self._renderers.get(mid)
        if renderer is None or renderer.model is not model or renderer.width != w or renderer.height != h:
            if renderer is not None:
                renderer.close()
            renderer = OffscreenRenderer(model, height=h, width=w, look=active_look)
            self._renderers[mid] = renderer
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        tile_aspect = "9:16" if h > w else "16:9" if w > h * 1.4 else None
        from studio.core.render import scene_bounds

        center, radius = scene_bounds(data, model)
        lookat, az, el, dist_scale, _ = compute_studio_camera(
            active_look.camera_mode,
            camera,
            center,
            radius,
            elapsed_sec,
            model=model,
            data=data,
            aspect_ratio=tile_aspect,
        )
        return renderer.render(
            data,
            center=lookat,
            radius=radius,
            azimuth=az,
            elevation=el,
            distance_scale=dist_scale,
            look=active_look,
        )

    def _tile_layout(self, n_models: int, aspect_ratio: str | None) -> tuple[int, int, int, int, int]:
        """Return ``(out_w, out_h, cols, tile_w, tile_h)`` for live preview or 9:16/16:9 export."""
        if aspect_ratio is None:
            cols = 2
            rows = 1 if n_models <= 2 else 2
            return self.TILE_W * cols, self.TILE_H * rows + 26, cols, self.TILE_W, self.TILE_H
        out_w, out_h = resolve_aspect_size(aspect_ratio)
        hud_h = 44
        body_h = out_h - hud_h
        if aspect_ratio == "9:16":
            if n_models <= 2:
                cols, rows = 1, 2
            else:
                cols, rows = 2, 2
        else:
            cols = 2
            rows = 1 if n_models <= 2 else 2
        return out_w, out_h, cols, out_w // cols, body_h // rows

    def _compose_grid(
        self,
        tiles: list[tuple[str, np.ndarray, ArenaMetric]],
        label: str,
        progress: float,
        *,
        aspect_ratio: str | None = None,
    ) -> np.ndarray:
        import cv2

        out_w, out_h, cols, tile_w, tile_h = self._tile_layout(len(tiles), aspect_ratio)
        hud_h = 44 if aspect_ratio is not None else 26
        rows = 1 if (cols == 2 and len(tiles) <= 2) else 2

        annotated: list[np.ndarray] = []
        for mid, rgb, m in tiles:
            if rgb.shape[1] != tile_w or rgb.shape[0] != tile_h:
                rgb = cv2.resize(rgb, (tile_w, tile_h))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            bar_h = 38 if aspect_ratio is not None else 34
            cv2.rectangle(bgr, (0, 0), (tile_w, bar_h), (14, 18, 26), -1)
            font_scale = 0.52 if tile_w >= 700 else 0.44
            hdr = f"{mid} | {m.dof}DoF | z={m.base_z:.2f}m | util={m.dof_utilization*100:.0f}% | lim={m.limit_hit_rate*100:.0f}%"
            cv2.putText(bgr, hdr, (12, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (235, 242, 255), 1, cv2.LINE_AA)
            annotated.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        needed = cols * rows
        while len(annotated) < needed:
            annotated.append(np.full((tile_h, tile_w, 3), (18, 22, 30), dtype=np.uint8))

        if cols == 1:
            grid = np.vstack(annotated[:rows])
        elif rows == 1:
            grid = np.hstack(annotated[:2])
        else:
            top = np.hstack(annotated[:2])
            bot = np.hstack(annotated[2:4])
            grid = np.vstack([top, bot])

        # Bottom HUD progress bar
        bgr_full = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
        pad_h = max(hud_h, out_h - bgr_full.shape[0]) if aspect_ratio is not None else hud_h
        hud_strip = np.full((pad_h, bgr_full.shape[1], 3), (12, 16, 24), dtype=np.uint8)
        bar_w = int((hud_strip.shape[1] - 24) * max(0.0, min(1.0, progress)))
        cv2.rectangle(hud_strip, (12, pad_h - 10), (12 + max(2, bar_w), pad_h - 5), (56, 189, 248), -1)
        hud = f"ARENA PK | {label} | progress {progress * 100:.0f}%"
        hud_strip = _draw_hud_text(
            hud_strip,
            hud,
            x=12,
            pad_h=pad_h,
            font_size=15 if aspect_ratio else 12,
            color_rgb=(248, 228, 215),
            cv_scale=0.50 if aspect_ratio else 0.44,
        )
        bgr_out = np.vstack([bgr_full, hud_strip])
        if aspect_ratio is not None and (bgr_out.shape[1], bgr_out.shape[0]) != (out_w, out_h):
            bgr_out = cv2.resize(bgr_out, (out_w, out_h))
        return cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB)

    def render_grid_rgb(
        self,
        *,
        aspect_ratio: str | None = None,
        look_override: StudioLookConfig | None = None,
        elapsed_sec: float = 0.0,
    ) -> np.ndarray:
        with self.lock:
            if not self._studios:
                self._ensure_studios(self.models)
                self._apply_action_to_all()
            snapshots: list[tuple[str, Any, np.ndarray, dict[str, Any], ArenaMetric]] = []
            metrics_by_id = {m.model_id: m for m in self.metrics}
            for mid in self.models:
                st = self._studios.get(mid)
                if st is None or st.model is None:
                    continue
                with st.lock:
                    snapshots.append(
                        (
                            mid,
                            st.model,
                            st.data.qpos.copy(),
                            dict(st.camera),
                            metrics_by_id.get(mid, ArenaMetric(model_id=mid, name=MODEL_BY_ID[mid].name)),
                        )
                    )
            label = self.active_motion_id or self.active_action_id or "stand"
            progress = self.progress

        if not snapshots:
            out_w, out_h, _, _, _ = self._tile_layout(2, aspect_ratio)
            return np.full((out_h, out_w, 3), 24, dtype=np.uint8)

        _, _, _, tile_w, tile_h = self._tile_layout(len(snapshots), aspect_ratio)
        pool = self._ensure_gl_pool()
        tiles: list[tuple[str, np.ndarray, ArenaMetric]] = []
        for mid, model, qpos, cam, metric in snapshots:
            rgb = pool.submit(
                self._render_tile_on_gl,
                mid,
                model,
                qpos,
                cam,
                tile_w,
                tile_h,
                look_override,
                elapsed_sec,
            ).result(timeout=8.0)
            tiles.append((mid, rgb, metric))
        return self._compose_grid(tiles, label=label, progress=progress, aspect_ratio=aspect_ratio)

    def state(self) -> dict[str, Any]:
        with self.lock:
            if not self.metrics:
                self._refresh_metrics()
            return {
                "ok": True,
                "running": self.running,
                "models": list(self.models),
                "available_humanoids": self.available_humanoids(),
                "active_motion_id": self.active_motion_id,
                "active_action_id": self.active_action_id,
                "speed": round(float(self.speed), 3),
                "progress": round(float(self.progress), 4),
                "metrics": [m.as_dict() for m in self.metrics],
                "recording": self.recording,
            }

    def render_frame(self) -> dict[str, Any]:
        """Step if running and return composite RGB JPEG + live metrics."""
        with self.lock:
            if self.recording and self._last_frame_b64:
                return {
                    "type": "arena_frame",
                    "t": time.time(),
                    "frame_jpeg": self._last_frame_b64,
                    "models": list(self.models),
                    "active_label": self.active_motion_id or self.active_action_id or "stand",
                    "progress": round(float(self.progress), 4),
                    "metrics": [m.as_dict() for m in self.metrics],
                }
            now = time.perf_counter()
            dt = min(max(now - self._last_step_t, 1.0 / 30.0), 0.15) if self._last_step_t else 1.0 / 24.0
            self._last_step_t = now
            should_step = self.running
        if should_step:
            self.step_all(dt)
        rgb = self.render_grid_rgb()
        frame_b64 = encode_jpeg_b64(rgb, quality=76)
        with self.lock:
            self._last_frame_b64 = frame_b64
            return {
                "type": "arena_frame",
                "t": time.time(),
                "frame_jpeg": frame_b64,
                "models": list(self.models),
                "active_label": self.active_motion_id or self.active_action_id or "stand",
                "progress": round(float(self.progress), 4),
                "metrics": [m.as_dict() for m in self.metrics],
            }

    def export_mp4(
        self,
        duration_sec: float = 4.0,
        fps: float = 24.0,
        exports_dir: Path | None = None,
        reveal_finder: bool = False,
        aspect_ratio: str | None = None,
        camera_mode: str | None = None,
        visual_preset: str | None = None,
        color_scheme: str | None = None,
        material_override: bool | None = None,
    ) -> dict[str, Any]:
        with self._export_lock:
            exporter: VideoExporter | None = None
            try:
                with self.lock:
                    self.recording = True
                    if not self._studios:
                        self._ensure_studios(self.models)
                        self._apply_action_to_all()
                    exp_look = self.look.copy().update(
                        visual_preset=visual_preset,
                        color_scheme=color_scheme,
                        material_override=material_override,
                        camera_mode=camera_mode,
                    )
                fps_val = finite_float(fps, "fps", lo=5.0, hi=60.0)
                dur = finite_float(duration_sec, "duration_sec", lo=0.5, hi=30.0)
                n_frames = max(2, int(round(dur * fps_val)))
                dt = 1.0 / fps_val
                exporter = VideoExporter(
                    prefix="arena",
                    fps=fps_val,
                    exports_dir=exports_dir or EXPORTS_DIR,
                )
                for idx in range(n_frames):
                    self.step_all(dt)
                    rgb = self.render_grid_rgb(
                        aspect_ratio=aspect_ratio,
                        look_override=exp_look,
                        elapsed_sec=idx * dt,
                    )
                    exporter.write_frame(rgb)
                res = exporter.close()
                exporter = None
                if reveal_finder:
                    reveal_in_finder(res.path)
                out = res.as_dict()
                out.update({"aspect_ratio": aspect_ratio or "grid", **exp_look.as_dict()})
                return out
            finally:
                if exporter is not None:
                    try:
                        exporter.close()
                    except Exception:
                        pass
                with self.lock:
                    self.recording = False
                    for st in self._studios.values():
                        if st.model is not None:
                            apply_model_look(st.model, self.look, renderer=None)

    def close(self) -> None:
        self.stop()
        if self._gl_pool is not None:
            pool, self._gl_pool = self._gl_pool, None
            pool.shutdown(wait=False)
