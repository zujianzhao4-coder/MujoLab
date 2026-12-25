"""Studio-grade PBR lighting, cyclorama stage, material styling, and camera engine.

All visual enhancements run non-destructively in memory on ``MjModel`` and
``MjvScene`` without touching any asset file under ``models/``.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_VISUAL_PRESET = "gallery_light"
DEFAULT_COLOR_SCHEME = "star_titanium"
DEFAULT_CAMERA_MODE = "static"

VISUAL_PRESETS: dict[str, dict[str, Any]] = {
    "studio_dark": {
        "id": "studio_dark",
        "label": "暗黑科技展台",
        "description": "深炭黑微反光极简地台 + 深灰蓝暗景 + 暖白主光与青蓝轮廓光",
        "floor_rgba": (0.062, 0.074, 0.096, 1.0),
        "floor_tex_rgb": (244, 246, 250),
        "floor_reflectance": 0.24,
        "floor_specular": 0.52,
        "floor_shininess": 0.70,
        "sky_top": (16, 22, 36),
        "sky_horizon": (36, 48, 72),
        "sky_bottom": (10, 14, 22),
        "fog_rgba": (0.10, 0.135, 0.20, 1.0),
        "fog_start": 5.5,
        "fog_end": 16.0,
        "headlight_ambient": (0.20, 0.21, 0.24),
        "headlight_diffuse": (0.34, 0.35, 0.38),
        "headlight_specular": (0.18, 0.18, 0.20),
        "lights": (
            {
                "name": "key_warm",
                "dir": (-0.45, 0.36, -0.82),
                "diffuse": (1.0, 0.96, 0.90),
                "specular": (0.80, 0.76, 0.70),
                "ambient": (0.05, 0.05, 0.06),
                "castshadow": 1,
            },
            {
                "name": "rim_cyan",
                "dir": (0.55, -0.66, -0.42),
                "diffuse": (0.26, 0.82, 1.0),
                "specular": (0.48, 0.90, 1.0),
                "ambient": (0.0, 0.02, 0.03),
                "castshadow": 0,
            },
            {
                "name": "fill_soft",
                "dir": (0.65, 0.56, -0.46),
                "diffuse": (0.36, 0.41, 0.50),
                "specular": (0.16, 0.20, 0.26),
                "ambient": (0.03, 0.03, 0.04),
                "castshadow": 0,
            },
        ),
    },
    "gallery_light": {
        "id": "gallery_light",
        "label": "日光白棚工作室",
        "description": "纯净瓷白棚拍无缝影棚 + 冷白柔和日光背景 + 摄影棚三点柔光箱",
        "floor_rgba": (0.945, 0.950, 0.962, 1.0),
        "floor_tex_rgb": (246, 248, 252),
        "floor_reflectance": 0.09,
        "floor_specular": 0.28,
        "floor_shininess": 0.48,
        "sky_top": (247, 249, 252),
        "sky_horizon": (236, 240, 247),
        "sky_bottom": (228, 233, 242),
        "fog_rgba": (0.925, 0.938, 0.958, 1.0),
        "fog_start": 7.0,
        "fog_end": 20.0,
        "headlight_ambient": (0.30, 0.305, 0.315),
        "headlight_diffuse": (0.38, 0.385, 0.395),
        "headlight_specular": (0.14, 0.145, 0.155),
        "lights": (
            {
                "name": "key_softbox",
                "dir": (-0.42, 0.40, -0.81),
                "diffuse": (0.98, 0.985, 0.995),
                "specular": (0.58, 0.59, 0.61),
                "ambient": (0.07, 0.07, 0.075),
                "castshadow": 1,
            },
            {
                "name": "rim_cool",
                "dir": (0.56, -0.60, -0.45),
                "diffuse": (0.78, 0.85, 0.96),
                "specular": (0.44, 0.50, 0.60),
                "ambient": (0.025, 0.028, 0.032),
                "castshadow": 0,
            },
            {
                "name": "fill_softbox",
                "dir": (0.64, 0.52, -0.48),
                "diffuse": (0.58, 0.59, 0.62),
                "specular": (0.20, 0.20, 0.22),
                "ambient": (0.045, 0.046, 0.050),
                "castshadow": 0,
            },
        ),
    },
    "cyber_neon": {
        "id": "cyber_neon",
        "label": "赛博科技光效",
        "description": "高反光暗黑金属地台 + 极深黑蓝背景 + 青色与电光紫双色强轮廓光",
        "floor_rgba": (0.028, 0.036, 0.056, 1.0),
        "floor_tex_rgb": (244, 248, 255),
        "floor_reflectance": 0.35,
        "floor_specular": 0.76,
        "floor_shininess": 0.82,
        "sky_top": (8, 10, 24),
        "sky_horizon": (16, 22, 48),
        "sky_bottom": (4, 6, 14),
        "fog_rgba": (0.045, 0.062, 0.135, 1.0),
        "fog_start": 5.5,
        "fog_end": 16.0,
        "headlight_ambient": (0.14, 0.15, 0.20),
        "headlight_diffuse": (0.24, 0.26, 0.32),
        "headlight_specular": (0.16, 0.18, 0.24),
        "lights": (
            {
                "name": "key_cool",
                "dir": (-0.36, 0.38, -0.85),
                "diffuse": (0.86, 0.91, 1.0),
                "specular": (0.78, 0.85, 0.98),
                "ambient": (0.02, 0.02, 0.04),
                "castshadow": 1,
            },
            {
                "name": "rim_cyan_neon",
                "dir": (0.64, -0.58, -0.38),
                "diffuse": (0.0, 0.83, 0.78),  # #00D4C8
                "specular": (0.18, 0.98, 0.92),
                "ambient": (0.0, 0.02, 0.03),
                "castshadow": 0,
            },
            {
                "name": "rim_purple_neon",
                "dir": (-0.66, -0.56, -0.36),
                "diffuse": (0.545, 0.36, 0.965),  # #8B5CF6
                "specular": (0.68, 0.45, 1.0),
                "ambient": (0.02, 0.01, 0.03),
                "castshadow": 0,
            },
            {
                "name": "fill_deep",
                "dir": (0.45, 0.68, -0.42),
                "diffuse": (0.20, 0.26, 0.40),
                "specular": (0.12, 0.16, 0.24),
                "ambient": (0.02, 0.02, 0.03),
                "castshadow": 0,
            },
        ),
    },
    "classic_raw": {
        "id": "classic_raw",
        "label": "原始工程视图",
        "description": "保留或还原模型原始蓝白棋盘格、原始材质与工程灯光，供排障对比",
    },
}

COLOR_SCHEMES: dict[str, dict[str, Any]] = {
    "star_titanium": {
        "id": "star_titanium",
        "label": "星动极简白钛",
        "description": "哑光陶瓷白壳体 + 钛金属灰关节 + 品牌青细节点缀",
        "shell": {"rgba": (0.89, 0.90, 0.92, 1.0), "specular": 0.52, "shininess": 0.64, "reflectance": 0.04},
        "joint": {"rgba": (0.24, 0.27, 0.32, 1.0), "specular": 0.78, "shininess": 0.82, "reflectance": 0.10},
        "accent": {"rgba": (0.08, 0.78, 0.76, 1.0), "specular": 0.68, "shininess": 0.74, "reflectance": 0.06},
    },
    "night_carbon": {
        "id": "night_carbon",
        "label": "暗夜碳纤黑",
        "description": "深邃碳纤黑壳体 + 枪灰金属关节 + 科技青细节点缀",
        "shell": {"rgba": (0.14, 0.15, 0.175, 1.0), "specular": 0.48, "shininess": 0.60, "reflectance": 0.05},
        "joint": {"rgba": (0.35, 0.38, 0.44, 1.0), "specular": 0.84, "shininess": 0.86, "reflectance": 0.12},
        "accent": {"rgba": (0.10, 0.82, 0.80, 1.0), "specular": 0.72, "shininess": 0.76, "reflectance": 0.06},
    },
    "space_silver": {
        "id": "space_silver",
        "label": "太空银灰",
        "description": "拉丝太空银壳体 + 深钛灰关节 + 钴蓝细节点缀",
        "shell": {"rgba": (0.68, 0.71, 0.75, 1.0), "specular": 0.74, "shininess": 0.76, "reflectance": 0.09},
        "joint": {"rgba": (0.18, 0.20, 0.24, 1.0), "specular": 0.78, "shininess": 0.82, "reflectance": 0.08},
        "accent": {"rgba": (0.22, 0.56, 0.96, 1.0), "specular": 0.72, "shininess": 0.76, "reflectance": 0.06},
    },
}

CAMERA_MODES: dict[str, dict[str, str]] = {
    "static": {"id": "static", "label": "静止手动", "description": "保留鼠标拖拽/滚轮/双击重置视角"},
    "orbit": {"id": "orbit", "label": "缓慢环绕 (Orbit)", "description": "围绕目标平稳水平匀速环绕展示"},
    "hero": {"id": "hero", "label": "英雄低机位仰拍 (Hero)", "description": "低机位微仰角近景推进与缓慢摆动"},
    "tracking": {"id": "tracking", "label": "自动跟踪 (Tracking)", "description": "平滑跟随机器人躯干质心居中构图"},
}

_EXCLUDED_ENV_TOKENS = (
    "floor",
    "ground",
    "plane",
    "table",
    "desk",
    "cube_",
    "ball_",
    "obstacle",
    "target",
    "wall",
    "pedestal",
    "matplane",
    "groundplane",
)

_JOINT_TOKENS = (
    "joint",
    "motor",
    "actuator",
    "cylinder",
    "shaft",
    "servo",
    "bearing",
    "bracket",
    "clamp",
    "hub",
    "hip",
    "knee",
    "ankle",
    "wrist",
    "black",
    "dark",
    "metal",
    "steel",
    "titanium",
    "carbon",
    "gray",
    "grey",
)

_SHELL_BODY_TOKENS = (
    "torso",
    "chest",
    "pelvis",
    "head",
    "neck",
    "thigh",
    "shin",
    "shank",
    "calf",
    "arm",
    "forearm",
    "palm",
    "finger",
    "hand",
    "shell",
    "cover",
    "white",
    "off_white",
)


@dataclass
class StudioLookConfig:
    """Active visual style, material override, color scheme, and camera mode."""

    visual_preset: str = DEFAULT_VISUAL_PRESET
    material_override: bool = True
    color_scheme: str = DEFAULT_COLOR_SCHEME
    camera_mode: str = DEFAULT_CAMERA_MODE

    def validate(self) -> "StudioLookConfig":
        if self.visual_preset not in VISUAL_PRESETS:
            raise ValueError(f"未知视觉预设: {self.visual_preset}")
        if self.color_scheme not in COLOR_SCHEMES:
            raise ValueError(f"未知机身配色: {self.color_scheme}")
        if self.camera_mode not in CAMERA_MODES:
            raise ValueError(f"未知运镜模式: {self.camera_mode}")
        self.material_override = bool(self.material_override)
        return self

    def update(
        self,
        *,
        visual_preset: str | None = None,
        material_override: bool | None = None,
        color_scheme: str | None = None,
        camera_mode: str | None = None,
    ) -> "StudioLookConfig":
        if visual_preset is not None:
            key = str(visual_preset).strip()
            if key not in VISUAL_PRESETS:
                raise ValueError(f"未知视觉预设: {key}")
            self.visual_preset = key
        if material_override is not None:
            self.material_override = bool(material_override)
        if color_scheme is not None:
            key = str(color_scheme).strip()
            if key not in COLOR_SCHEMES:
                raise ValueError(f"未知机身配色: {key}")
            self.color_scheme = key
        if camera_mode is not None:
            key = str(camera_mode).strip()
            if key not in CAMERA_MODES:
                raise ValueError(f"未知运镜模式: {key}")
            self.camera_mode = key
        return self

    def copy(self) -> "StudioLookConfig":
        return StudioLookConfig(
            visual_preset=self.visual_preset,
            material_override=self.material_override,
            color_scheme=self.color_scheme,
            camera_mode=self.camera_mode,
        )

    def key(self) -> tuple[str, bool, str, str]:
        return (self.visual_preset, bool(self.material_override), self.color_scheme, self.camera_mode)

    def as_dict(self) -> dict[str, Any]:
        preset = VISUAL_PRESETS[self.visual_preset]
        scheme = COLOR_SCHEMES[self.color_scheme]
        cam = CAMERA_MODES[self.camera_mode]
        return {
            "visual_preset": self.visual_preset,
            "visual_preset_label": preset["label"],
            "material_override": bool(self.material_override),
            "color_scheme": self.color_scheme,
            "color_scheme_label": scheme["label"],
            "camera_mode": self.camera_mode,
            "camera_mode_label": cam["label"],
        }


def studio_look_metadata() -> dict[str, Any]:
    """Option lists for ``GET /api/sim/visual``."""
    return {
        "visual_presets": [
            {"id": k, "label": v["label"], "description": v["description"]}
            for k, v in VISUAL_PRESETS.items()
        ],
        "color_schemes": [
            {"id": k, "label": v["label"], "description": v["description"]}
            for k, v in COLOR_SCHEMES.items()
        ],
        "camera_modes": [
            {"id": k, "label": v["label"], "description": v["description"]}
            for k, v in CAMERA_MODES.items()
        ],
    }


@dataclass
class _ModelBackup:
    tex_data: np.ndarray
    mat_rgba: np.ndarray
    mat_specular: np.ndarray
    mat_shininess: np.ndarray
    mat_reflectance: np.ndarray
    mat_emission: np.ndarray
    mat_texid: np.ndarray
    geom_rgba: np.ndarray
    geom_matid: np.ndarray
    light_pos: np.ndarray
    light_dir: np.ndarray
    light_diffuse: np.ndarray
    light_specular: np.ndarray
    light_ambient: np.ndarray
    light_castshadow: np.ndarray
    light_type: np.ndarray
    headlight_ambient: np.ndarray
    headlight_diffuse: np.ndarray
    headlight_specular: np.ndarray
    fog_rgba: np.ndarray
    haze_rgba: np.ndarray
    fog_start: float
    fog_end: float
    znear: float


_MODEL_BACKUPS: weakref.WeakKeyDictionary[Any, _ModelBackup] = weakref.WeakKeyDictionary()


def ensure_model_backup(model: Any) -> _ModelBackup:
    """Snapshot original ``MjModel`` visual arrays once so changes are 100% reversible."""
    cached = _MODEL_BACKUPS.get(model)
    if cached is not None:
        return cached
    backup = _ModelBackup(
        tex_data=np.asarray(model.tex_data).copy(),
        mat_rgba=np.asarray(model.mat_rgba).copy(),
        mat_specular=np.asarray(model.mat_specular).copy(),
        mat_shininess=np.asarray(model.mat_shininess).copy(),
        mat_reflectance=np.asarray(model.mat_reflectance).copy(),
        mat_emission=np.asarray(model.mat_emission).copy(),
        mat_texid=np.asarray(model.mat_texid).copy(),
        geom_rgba=np.asarray(model.geom_rgba).copy(),
        geom_matid=np.asarray(model.geom_matid).copy(),
        light_pos=np.asarray(model.light_pos).copy(),
        light_dir=np.asarray(model.light_dir).copy(),
        light_diffuse=np.asarray(model.light_diffuse).copy(),
        light_specular=np.asarray(model.light_specular).copy(),
        light_ambient=np.asarray(model.light_ambient).copy(),
        light_castshadow=np.asarray(model.light_castshadow).copy(),
        light_type=np.asarray(model.light_type).copy(),
        headlight_ambient=np.asarray(model.vis.headlight.ambient).copy(),
        headlight_diffuse=np.asarray(model.vis.headlight.diffuse).copy(),
        headlight_specular=np.asarray(model.vis.headlight.specular).copy(),
        fog_rgba=np.asarray(model.vis.rgba.fog).copy(),
        haze_rgba=np.asarray(model.vis.rgba.haze).copy(),
        fog_start=float(model.vis.map.fogstart),
        fog_end=float(model.vis.map.fogend),
        znear=float(model.vis.map.znear),
    )
    _MODEL_BACKUPS[model] = backup
    return backup


def restore_model_backup(model: Any, renderer: Any = None) -> None:
    """Restore the model's exact original textures, materials, lights, and fog."""
    backup = _MODEL_BACKUPS.get(model)
    if backup is None:
        return
    if model.ntex > 0 and backup.tex_data.size == model.tex_data.size:
        model.tex_data[:] = backup.tex_data
    if model.nmat > 0:
        model.mat_rgba[:] = backup.mat_rgba
        model.mat_specular[:] = backup.mat_specular
        model.mat_shininess[:] = backup.mat_shininess
        model.mat_reflectance[:] = backup.mat_reflectance
        model.mat_emission[:] = backup.mat_emission
        model.mat_texid[:] = backup.mat_texid
    if model.ngeom > 0:
        model.geom_rgba[:] = backup.geom_rgba
        model.geom_matid[:] = backup.geom_matid
    if model.nlight > 0:
        model.light_pos[:] = backup.light_pos
        model.light_dir[:] = backup.light_dir
        model.light_diffuse[:] = backup.light_diffuse
        model.light_specular[:] = backup.light_specular
        model.light_ambient[:] = backup.light_ambient
        model.light_castshadow[:] = backup.light_castshadow
        model.light_type[:] = backup.light_type
    model.vis.headlight.ambient[:] = backup.headlight_ambient
    model.vis.headlight.diffuse[:] = backup.headlight_diffuse
    model.vis.headlight.specular[:] = backup.headlight_specular
    model.vis.rgba.fog[:] = backup.fog_rgba
    model.vis.rgba.haze[:] = backup.haze_rgba
    model.vis.map.fogstart = backup.fog_start
    model.vis.map.fogend = backup.fog_end
    model.vis.map.znear = backup.znear
    _upload_all_textures(model, renderer)


def _upload_all_textures(model: Any, renderer: Any) -> None:
    if renderer is None or model.ntex <= 0:
        return
    ctx = getattr(renderer, "_mjr_context", None)
    if ctx is None:
        return
    import mujoco

    for tex_id in range(int(model.ntex)):
        try:
            mujoco.mjr_uploadTexture(model, ctx, tex_id)
        except Exception:  # pragma: no cover - defensive on headless GL teardown
            pass


def _paint_skybox_gradient(
    model: Any,
    tex_id: int,
    top_rgb: tuple[int, int, int],
    horizon_rgb: tuple[int, int, int],
    bottom_rgb: tuple[int, int, int],
) -> None:
    adr = int(model.tex_adr[tex_id])
    h = int(model.tex_height[tex_id])
    w = int(model.tex_width[tex_id])
    c = int(model.tex_nchannel[tex_id])
    if h <= 0 or w <= 0 or c < 3:
        return
    top = np.array(top_rgb[:3], dtype=np.float32)
    hor = np.array(horizon_rgb[:3], dtype=np.float32)
    bot = np.array(bottom_rgb[:3], dtype=np.float32)
    arr = np.zeros((h, w, c), dtype=np.uint8)
    if c == 4:
        arr[:, :, 3] = 255

    # Cube map layout in MuJoCo: 6 faces of (w x w) stacked along height (h == 6*w)
    if h == 6 * w:
        # Side faces 0..3: top=sky_top -> mid=sky_horizon -> bottom=sky_bottom
        t_vals = np.linspace(0.0, 1.0, w, dtype=np.float32)
        side_col = np.zeros((w, 3), dtype=np.float32)
        for row_idx, t in enumerate(t_vals):
            if t < 0.52:
                u = t / 0.52
                side_col[row_idx] = top * (1.0 - u) + hor * u
            else:
                u = (t - 0.52) / 0.48
                side_col[row_idx] = hor * (1.0 - u) + bot * u
        side_u8 = np.clip(np.round(side_col), 0, 255).astype(np.uint8)[:, None, :]
        for face in range(4):
            arr[face * w : (face + 1) * w, :, :3] = side_u8
        # Face 4 (+Z top), Face 5 (-Z bottom)
        arr[4 * w : 5 * w, :, :3] = np.clip(top, 0, 255).astype(np.uint8)
        arr[5 * w : 6 * w, :, :3] = np.clip(bot, 0, 255).astype(np.uint8)
    else:
        t_vals = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        grad = top * (1.0 - t_vals) + hor * t_vals
        arr[:, :, :3] = np.clip(np.round(grad), 0, 255).astype(np.uint8)[:, None, :]
    model.tex_data[adr : adr + h * w * c] = arr.ravel()


def _paint_studio_floor_texture(model: Any, tex_id: int, rgb: tuple[int, int, int]) -> None:
    adr = int(model.tex_adr[tex_id])
    h = int(model.tex_height[tex_id])
    w = int(model.tex_width[tex_id])
    c = int(model.tex_nchannel[tex_id])
    if h <= 0 or w <= 0 or c < 3:
        return
    # Deterministic micro-grain so tiled repeats remain completely seamless (no checkerboard).
    yy, xx = np.mgrid[0:h, 0:w]
    grain = (np.sin(xx * 0.47 + yy * 0.31) * 1.5 + np.cos(xx * 0.23 - yy * 0.61) * 1.5).astype(np.float32)
    arr = np.zeros((h, w, c), dtype=np.uint8)
    for ch in range(3):
        arr[:, :, ch] = np.clip(float(rgb[ch]) + grain, 0, 255).astype(np.uint8)
    if c == 4:
        arr[:, :, 3] = 255
    model.tex_data[adr : adr + h * w * c] = arr.ravel()


def _is_floor_geom(model: Any, geom_id: int) -> bool:
    import mujoco

    if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
        return True
    name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").lower()
    return name in ("floor", "ground", "groundplane")


def _is_excluded_env_geom(model: Any, geom_id: int) -> bool:
    import mujoco

    if _is_floor_geom(model, geom_id):
        return True
    gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").lower()
    bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])) or "").lower()
    mat_id = int(model.geom_matid[geom_id])
    mname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id) or "").lower() if mat_id >= 0 else ""
    joined = f"{gname} {bname} {mname}"
    return any(tok in joined for tok in _EXCLUDED_ENV_TOKENS)


def classify_robot_geom(model: Any, geom_id: int, orig_rgba: np.ndarray | None = None) -> str:
    """Classify a non-environment robot geom into ``shell``, ``joint``, or ``accent``."""
    import mujoco

    gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").lower()
    bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])) or "").lower()
    mat_id = int(model.geom_matid[geom_id])
    mname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id) or "").lower() if mat_id >= 0 else ""

    if mname in ("xhand_pad", "xhand_joint", "black", "dark", "metal", "gray", "grey", "gunmetal", "carbon"):
        return "joint"
    if mname in ("xhand_shell", "white", "off_white", "light_gray", "shell", "ceramic"):
        return "shell"

    if orig_rgba is not None:
        rgb = np.asarray(orig_rgba[:3], dtype=float)
        if float(rgb.max() - rgb.min()) > 0.30:
            return "accent"

    joined = f"{gname} {bname} {mname}"
    if any(tok in joined for tok in ("joint", "motor", "actuator", "cylinder", "servo", "shaft", "bearing")):
        return "joint"
    gtype = int(model.geom_type[geom_id])
    if gtype in (
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
    ):
        return "joint"
    if any(tok in joined for tok in _JOINT_TOKENS) and not any(tok in bname for tok in _SHELL_BODY_TOKENS):
        return "joint"
    return "shell"


def apply_model_look(model: Any, look: StudioLookConfig, renderer: Any = None) -> None:
    """Apply preset textures, floor reflection, fog, and headlight settings to ``MjModel``."""
    import mujoco

    ensure_model_backup(model)
    if look.visual_preset == "classic_raw":
        restore_model_backup(model, renderer=renderer)
        from studio.core.render import brighten, raise_dark_geoms

        brighten(model)
        raise_dark_geoms(model)
        return

    restore_model_backup(model, renderer=None)
    preset = VISUAL_PRESETS[look.visual_preset]

    # 1) Skybox & 2D ground textures
    rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    floor_tex_ids: set[int] = set()
    for g in range(int(model.ngeom)):
        if _is_floor_geom(model, g):
            mid = int(model.geom_matid[g])
            if mid >= 0:
                tid = int(model.mat_texid[mid, rgb_role]) if model.mat_texid.ndim == 2 else int(model.mat_texid[mid])
                if tid >= 0:
                    floor_tex_ids.add(tid)
                model.mat_rgba[mid] = preset["floor_rgba"]
                model.mat_reflectance[mid] = float(preset["floor_reflectance"])
                model.mat_specular[mid] = float(preset["floor_specular"])
                model.mat_shininess[mid] = float(preset["floor_shininess"])
            else:
                model.geom_rgba[g] = preset["floor_rgba"]

    for tex_id in range(int(model.ntex)):
        ttype = int(model.tex_type[tex_id])
        tname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_id) or "").lower()
        if ttype == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX):
            _paint_skybox_gradient(
                model,
                tex_id,
                preset["sky_top"],
                preset["sky_horizon"],
                preset["sky_bottom"],
            )
        elif tex_id in floor_tex_ids or any(tok in tname for tok in ("ground", "plane", "floor", "grid")):
            _paint_studio_floor_texture(model, tex_id, preset["floor_tex_rgb"])

    # 2) Fog & headlight
    model.vis.headlight.ambient[:] = preset["headlight_ambient"]
    model.vis.headlight.diffuse[:] = preset["headlight_diffuse"]
    model.vis.headlight.specular[:] = preset["headlight_specular"]
    model.vis.rgba.fog[:] = preset["fog_rgba"]
    model.vis.map.fogstart = float(preset["fog_start"])
    model.vis.map.fogend = float(preset["fog_end"])
    if float(model.vis.map.znear) > 0.01:
        model.vis.map.znear = 0.01

    # 3) Soften/re-align built-in model lights (3-point rig is also enforced in MjvScene)
    if int(model.nlight) > 0:
        rig = preset["lights"]
        for li in range(int(model.nlight)):
            spec_l = rig[min(li, len(rig) - 1)]
            dvec = np.asarray(spec_l["dir"], dtype=float)
            dvec = dvec / max(float(np.linalg.norm(dvec)), 1e-6)
            model.light_type[li] = int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
            model.light_dir[li] = dvec
            model.light_diffuse[li] = spec_l["diffuse"]
            model.light_specular[li] = spec_l["specular"]
            model.light_ambient[li] = spec_l["ambient"]
            model.light_castshadow[li] = int(spec_l["castshadow"])

    _upload_all_textures(model, renderer)


def _model_has_plane(model: Any) -> bool:
    import mujoco

    for g in range(int(model.ngeom)):
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            return True
    return False


def _model_has_skybox(model: Any) -> bool:
    import mujoco

    for t in range(int(model.ntex)):
        if int(model.tex_type[t]) == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX):
            return True
    return False


def load_model_with_studio_skybox(xml_path: str | Any) -> Any:
    """Load an MJCF/URDF model and inject a studio skybox texture if the asset lacks one."""
    import mujoco

    path_str = str(xml_path)
    model = mujoco.MjModel.from_xml_path(path_str)
    if _model_has_skybox(model):
        return model
    try:
        spec = mujoco.MjSpec.from_file(path_str)
        tex = spec.add_texture()
        tex.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        tex.rgb1 = [0.95, 0.96, 0.98]
        tex.rgb2 = [0.90, 0.92, 0.95]
        tex.width = 128
        tex.height = 768
        compiled = spec.compile()
        if _model_has_skybox(compiled):
            return compiled
    except Exception:
        pass
    return model


def _model_has_table(model: Any) -> bool:
    import mujoco

    for g in range(int(model.ngeom)):
        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
        if "table" in gname:
            return True
    return False


def _lowest_scene_z(scene: Any) -> float:
    lowest = math.inf
    for i in range(int(scene.ngeom)):
        g = scene.geoms[i]
        if int(g.type) == 0 or float(g.pos[2]) < -2.0:
            continue
        rbound = float(getattr(g, "modelrbound", 0.0) or 0.0)
        z = float(g.pos[2]) - max(rbound, float(np.max(g.size)) * 0.5)
        if z < lowest:
            lowest = z
    return lowest if math.isfinite(lowest) else 0.0


def apply_scene_look(
    model: Any,
    data: Any,
    scene: Any,
    look: StudioLookConfig,
    *,
    inject_floor_if_missing: bool = True,
) -> None:
    """Inject 3-point studio lights, floor stage, and per-geom PBR materials into ``MjvScene``."""
    import mujoco

    if look.visual_preset == "classic_raw":
        scene.flags[int(mujoco.mjtRndFlag.mjRND_FOG)] = 0
        scene.flags[int(mujoco.mjtRndFlag.mjRND_HAZE)] = 1
        scene.flags[int(mujoco.mjtRndFlag.mjRND_SKYBOX)] = 1 if _model_has_skybox(model) else 0
        scene.flags[int(mujoco.mjtRndFlag.mjRND_SHADOW)] = 1
        scene.flags[int(mujoco.mjtRndFlag.mjRND_REFLECTION)] = 1
        return

    preset = VISUAL_PRESETS[look.visual_preset]
    scheme = COLOR_SCHEMES[look.color_scheme]
    has_sky = _model_has_skybox(model)

    scene.flags[int(mujoco.mjtRndFlag.mjRND_SHADOW)] = 1
    scene.flags[int(mujoco.mjtRndFlag.mjRND_REFLECTION)] = 1
    scene.flags[int(mujoco.mjtRndFlag.mjRND_SKYBOX)] = 1 if has_sky else 0
    scene.flags[int(mujoco.mjtRndFlag.mjRND_FOG)] = 1
    scene.flags[int(mujoco.mjtRndFlag.mjRND_HAZE)] = 0

    # 1) Non-destructive per-geom PBR styling & floor reflection guarantee
    obj_geom = int(mujoco.mjtObj.mjOBJ_GEOM)
    for i in range(int(scene.ngeom)):
        sg = scene.geoms[i]
        if int(sg.objtype) != obj_geom:
            continue
        gid = int(sg.objid)
        if gid < 0 or gid >= int(model.ngeom):
            continue
        if _is_floor_geom(model, gid):
            sg.rgba[:] = preset["floor_rgba"]
            sg.reflectance = float(preset["floor_reflectance"])
            sg.specular = float(preset["floor_specular"])
            sg.shininess = float(preset["floor_shininess"])
            continue
        if _is_excluded_env_geom(model, gid):
            # Preserve tabletop / graspable cube_red / ball_cyan colors; upgrade studio sheen subtly
            sg.specular = max(float(sg.specular), 0.45)
            sg.shininess = max(float(sg.shininess), 0.55)
            continue
        if not look.material_override:
            continue
        part = classify_robot_geom(model, gid, orig_rgba=sg.rgba)
        mat_cfg = scheme[part]
        sg.rgba[:] = mat_cfg["rgba"]
        sg.specular = float(mat_cfg["specular"])
        sg.shininess = float(mat_cfg["shininess"])
        sg.reflectance = float(mat_cfg["reflectance"])

    # 2) Inject studio cyclorama floor if URDF/MJCF lacks one (e.g., STAR1 / Fourier GR2)
    if inject_floor_if_missing and not _model_has_plane(model) and not _model_has_table(model):
        idx = int(scene.ngeom)
        if idx < int(scene.maxgeom):
            floor_z = min(0.0, _lowest_scene_z(scene))
            if abs(floor_z) > 0.02:
                floor_z -= 0.002
            else:
                floor_z = -0.001
            fg = scene.geoms[idx]
            mujoco.mjv_initGeom(
                fg,
                int(mujoco.mjtGeom.mjGEOM_PLANE),
                np.array([25.0, 25.0, 0.01], dtype=np.float64),
                np.array([0.0, 0.0, floor_z], dtype=np.float64),
                np.eye(3, dtype=np.float64).ravel(),
                np.array(preset["floor_rgba"], dtype=np.float32),
            )
            fg.reflectance = float(preset["floor_reflectance"])
            fg.specular = float(preset["floor_specular"])
            fg.shininess = float(preset["floor_shininess"])
            fg.emission = 0.0
            fg.castshadow = 0
            fg.category = int(mujoco.mjtCatBit.mjCAT_STATIC)
            scene.ngeom = idx + 1

    # 3) Inject 3-point (or 4-point cyber) directional studio lights into MjvScene
    rig = preset["lights"]
    max_lights = len(scene.lights)
    n_rig = min(len(rig), max_lights)
    for li in range(n_rig):
        spec_l = rig[li]
        light = scene.lights[li]
        dvec = np.asarray(spec_l["dir"], dtype=np.float32)
        dvec = dvec / max(float(np.linalg.norm(dvec)), 1e-6)
        light.type = int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        light.headlight = 0
        light.dir[:] = dvec
        light.pos[:] = (-dvec * 4.5).astype(np.float32)
        light.diffuse[:] = spec_l["diffuse"]
        light.specular[:] = spec_l["specular"]
        light.ambient[:] = spec_l["ambient"]
        light.castshadow = int(spec_l["castshadow"])
    scene.nlight = n_rig


def resolve_tracking_target(model: Any, data: Any, fallback_center: np.ndarray) -> np.ndarray:
    """Locate the robot pelvis/base position in world space for ``tracking`` camera mode."""
    import mujoco

    for j in range(int(model.njnt)):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            bid = int(model.jnt_bodyid[j])
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
            if bname.startswith("ball_proj_") or bname.startswith("obstacle_ramp_"):
                continue
            pos = np.asarray(data.xpos[bid], dtype=float)
            if np.all(np.isfinite(pos)):
                return pos.copy()
    for name in ("pelvis", "base_link", "torso_link", "base"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            pos = np.asarray(data.xpos[bid], dtype=float)
            if np.all(np.isfinite(pos)):
                return pos.copy()
    return np.asarray(fallback_center, dtype=float).copy()


def compute_studio_camera(
    camera_mode: str,
    base_camera: dict[str, Any],
    center: np.ndarray,
    radius: float,
    elapsed_sec: float = 0.0,
    *,
    model: Any = None,
    data: Any = None,
    aspect_ratio: str | None = None,
    prev_lookat: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float, np.ndarray]:
    """Compute final ``(lookat, azimuth, elevation, distance_scale, smooth_lookat)``."""
    az = float(base_camera.get("azimuth", 210.0))
    el = float(base_camera.get("elevation", -8.0))
    dist_scale = float(base_camera.get("distance_scale", 2.9))
    pan = base_camera.get("pan") or (0.0, 0.0)
    lookat = np.asarray(center, dtype=float).copy()
    lookat[0] += float(pan[0])
    lookat[1] += float(pan[1])

    t = max(0.0, float(elapsed_sec))
    mode = camera_mode if camera_mode in CAMERA_MODES else "static"
    smooth_out = lookat.copy()

    if mode == "orbit":
        az = (az + t * 20.0) % 360.0
    elif mode == "hero":
        # Low-angle hero shot (-8 deg ~ -12 deg), closer framing with subtle push-in & gentle sway
        el = -9.5 + 2.0 * math.sin(t * 0.7)
        az = (az + 14.0 * math.sin(t * 0.45)) % 360.0
        dist_scale = max(0.85, dist_scale * (0.76 - 0.05 * math.sin(t * 0.6)))
        lookat[2] = float(lookat[2]) + min(float(radius) * 0.08, 0.08)
        smooth_out = lookat.copy()
    elif mode == "tracking" and model is not None and data is not None:
        target = resolve_tracking_target(model, data, lookat)
        # Keep vertical framing centered on robot torso height
        target[2] = max(float(target[2]), float(center[2]) * 0.85)
        if prev_lookat is not None and prev_lookat.shape == (3,) and np.all(np.isfinite(prev_lookat)):
            lookat = prev_lookat * 0.72 + target * 0.28
        else:
            lookat = target
        smooth_out = lookat.copy()

    # Aspect-ratio framing adjustment so 9:16 portrait fits outstretched arms & legs cleanly
    if aspect_ratio == "9:16":
        dist_scale *= 1.24
    elif aspect_ratio == "16:9":
        dist_scale *= 0.96

    return lookat, float(az), float(el), float(dist_scale), smooth_out


__all__ = [
    "CAMERA_MODES",
    "COLOR_SCHEMES",
    "DEFAULT_CAMERA_MODE",
    "DEFAULT_COLOR_SCHEME",
    "DEFAULT_VISUAL_PRESET",
    "StudioLookConfig",
    "VISUAL_PRESETS",
    "apply_model_look",
    "apply_scene_look",
    "classify_robot_geom",
    "compute_studio_camera",
    "ensure_model_backup",
    "load_model_with_studio_skybox",
    "resolve_tracking_target",
    "restore_model_backup",
    "studio_look_metadata",
]
