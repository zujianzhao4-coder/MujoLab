"""Head-less MuJoCo rendering helpers (lights, camera framing, frame encode)."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np

from .studio_look import StudioLookConfig, apply_model_look, apply_scene_look, ensure_model_backup

ASPECT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "4:3": (640, 480),
    "preview": (960, 720),
}


def resolve_aspect_size(
    aspect_ratio: str | None = None,
    width: int | None = None,
    height: int | None = None,
    default: tuple[int, int] = (640, 480),
) -> tuple[int, int]:
    """Resolve ``(width, height)`` from ``aspect_ratio`` or explicit overrides."""
    if aspect_ratio is not None:
        key = str(aspect_ratio).strip()
        if key not in ASPECT_RESOLUTIONS:
            raise ValueError(f"不支持的画幅比例: {aspect_ratio}（可选 9:16 / 16:9 / 4:3 / preview）")
        w, h = ASPECT_RESOLUTIONS[key]
        return int(width or w), int(height or h)
    return int(width or default[0]), int(height or default[1])


def ensure_offscreen_buffer(model: Any, width: int, height: int) -> None:
    """Ensure ``model.vis.global_.offwidth/offheight`` can accommodate ``(width, height)``."""
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))


def brighten(model: Any, ambient: float = 0.55, diffuse: float = 0.85, specular: float = 0.35) -> None:
    """Raise the headlight so unlit offscreen renders do not come out black."""
    model.vis.headlight.ambient[:] = [ambient] * 3
    model.vis.headlight.diffuse[:] = [diffuse] * 3
    model.vis.headlight.specular[:] = [specular] * 3
    if float(model.vis.map.znear) > 0.01:
        model.vis.map.znear = 0.01


def raise_dark_geoms(model: Any, floor: float = 0.55) -> int:
    """Lift near-black geom colours for rendering."""
    try:
        rgba = np.asarray(model.geom_rgba, dtype=float)
    except Exception:  # pragma: no cover
        return 0
    if rgba.size == 0:
        return 0
    luma = 0.2126 * rgba[:, 0] + 0.7152 * rgba[:, 1] + 0.0722 * rgba[:, 2]
    dark = luma < 0.12
    if dark.mean() < 0.5:
        return 0
    n = 0
    for g in range(model.ngeom):
        if luma[g] < 0.12:
            base = np.clip(np.asarray(model.geom_rgba[g][:3], dtype=float), 0.0, 1.0)
            model.geom_rgba[g, :3] = np.clip(base * 6.0 + floor * 0.55, 0.0, 1.0)
            n += 1
    return n


def scene_bounds(data: Any, model: Any) -> tuple[np.ndarray, float]:
    """Centroid and radius of the *posed* robot, ignoring the floor plane."""
    if model.ngeom == 0:
        return np.zeros(3), 1.0
    import mujoco

    pts = []
    for g in range(model.ngeom):
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gname.startswith(("obstacle_ramp_", "ball_proj_")):
            continue
        bid = int(model.geom_bodyid[g])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith(("obstacle_ramp_", "ball_proj_")):
            continue
        xpos = np.asarray(data.geom_xpos[g], dtype=float)
        xmat = np.asarray(data.geom_xmat[g], dtype=float).reshape(3, 3)
        size = np.asarray(model.geom_size[g], dtype=float)
        local_off = xmat @ np.array([float(size[0]), float(size[1]), 0.0]) * 0.5
        pts.append(xpos)
        pts.append(xpos + local_off)
        pts.append(xpos - local_off)
    if not pts:
        return np.zeros(3), 1.0
    arr = np.asarray(pts, dtype=float)
    center = arr.mean(axis=0)
    center[2] = float(arr[:, 2].max() * 0.5 + arr[:, 2].min() * 0.5)
    radius = float(np.max(np.linalg.norm(arr - center, axis=1)) + 1e-3)
    return center, radius


def set_freetrack_camera(
    cam: Any,
    center: np.ndarray,
    radius: float,
    azimuth: float = 140.0,
    elevation: float = -12.0,
    scale: float = 1.35,
) -> None:
    """Frame ``center`` with a free camera; ``radius`` sets the distance."""
    cam.type = 0  # mjCAMERA_FREE
    cam.lookat[:] = center
    cam.distance = max(radius * scale, 0.05)
    cam.azimuth = azimuth
    cam.elevation = elevation


def encode_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:  # pragma: no cover
        return b""
    return bytes(buf)


def encode_jpeg_b64(rgb: np.ndarray, quality: int = 80) -> str:
    return base64.b64encode(encode_jpeg(rgb, quality)).decode("ascii")


DEFAULT_OVERLAYS: dict[str, bool] = {
    "contact_points": False,
    "contact_forces": False,
    "com": False,
    "joint_axes": False,
    "collision_hulls": False,
}


def build_scene_option(overlays: dict[str, bool] | None) -> Any | None:
    """Build a ``mujoco.MjvOption`` when any physics overlay flag is enabled."""
    if not overlays or not any(bool(v) for v in overlays.values()):
        return None
    import mujoco

    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    if overlays.get("contact_points"):
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    if overlays.get("contact_forces"):
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    if overlays.get("com"):
        opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
    if overlays.get("joint_axes"):
        opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
    if overlays.get("collision_hulls"):
        opt.geomgroup[:] = 1
        opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
    if overlays.get("pert_force"):
        opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True
    return opt


class OffscreenRenderer:
    """Small wrapper so callers never forget ``close()``."""

    def __init__(
        self,
        model: Any,
        height: int = 480,
        width: int = 640,
        brighten_model: bool = True,
        lift_dark_materials: bool = True,
        look: StudioLookConfig | None = None,
        inject_floor_if_missing: bool = True,
    ) -> None:
        self.look = look.copy() if look is not None else StudioLookConfig()
        self.inject_floor_if_missing = bool(inject_floor_if_missing)
        self._brighten_model = bool(brighten_model)
        self._lift_dark_materials = bool(lift_dark_materials)
        ensure_model_backup(model)
        ensure_offscreen_buffer(model, int(width), int(height))
        self.model = model
        self.height = int(height)
        self.width = int(width)
        self.renderer: Any = None
        self._applied_look_key: tuple[str, bool, str, str] | None = None
        self._sync_model_look(self.look)

    def _sync_model_look(self, look: StudioLookConfig) -> None:
        import mujoco

        key = look.key()
        if self._applied_look_key == key and self.renderer is not None:
            return
        preset_changed = (
            self.renderer is None
            or self._applied_look_key is None
            or self._applied_look_key[0] != look.visual_preset
        )
        if look.visual_preset == "classic_raw":
            from .studio_look import restore_model_backup

            restore_model_backup(self.model, renderer=None)
            if self._brighten_model:
                brighten(self.model)
            if self._lift_dark_materials:
                raise_dark_geoms(self.model)
        else:
            apply_model_look(self.model, look, renderer=None)
        if preset_changed:
            if self.renderer is not None:
                try:
                    self.renderer.close()
                except Exception:  # pragma: no cover
                    pass
            ensure_offscreen_buffer(self.model, self.width, self.height)
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self._applied_look_key = key

    def render(
        self,
        data: Any,
        center: np.ndarray | None = None,
        radius: float | None = None,
        azimuth: float = 140.0,
        elevation: float = -12.0,
        distance_scale: float = 1.35,
        pan: Any = None,
        look: StudioLookConfig | None = None,
        inject_floor_if_missing: bool | None = None,
        overlays: dict[str, bool] | None = None,
    ) -> np.ndarray:
        import mujoco

        active_look = look if look is not None else self.look
        self._sync_model_look(active_look)
        mujoco.mj_forward(self.model, data)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, cam)
        if center is None or radius is None:
            center, radius = scene_bounds(data, self.model)
        if pan is not None:
            center = np.asarray(center, dtype=float) + np.array(
                [float(pan[0]), float(pan[1]), 0.0], dtype=float
            )
        set_freetrack_camera(
            cam, center, radius, azimuth=azimuth, elevation=elevation, scale=distance_scale
        )
        scene_opt = build_scene_option(overlays)
        if scene_opt is not None:
            self.renderer.update_scene(data, camera=cam, scene_option=scene_opt)
        else:
            self.renderer.update_scene(data, camera=cam)
        inject_floor = self.inject_floor_if_missing if inject_floor_if_missing is None else bool(inject_floor_if_missing)
        apply_scene_look(
            self.model,
            data,
            self.renderer.scene,
            active_look,
            inject_floor_if_missing=inject_floor,
        )
        return self.renderer.render()

    def close(self) -> None:
        try:
            self.renderer.close()
        except Exception:  # pragma: no cover
            pass
