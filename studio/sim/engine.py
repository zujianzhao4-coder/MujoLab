"""Interactive simulation studio: standing hold, presets, physics parameters.

``SimStudio`` owns exactly one MuJoCo model + ``MjData`` pair and is the single
source of truth for the interactive console (``/api/sim/*`` and ``/ws/sim``).

Why a "standing hold" mode is the default
-----------------------------------------
Every 星动 / Unitree / Menagerie humanoid is loaded with a ``freejoint``: with
plain ``mj_step`` gravity pulls the floating base over and the robot face-plants
within half a second, which is what made the old demo look broken. The default
``standing_hold`` mode therefore drives the *kinematic* joint targets and keeps
the free base upright at its ground-aligned standing height (feet are re-seated
on the floor whenever a preset bends the knees, so nothing sinks through it),
and only ``pd_servo`` / ``free_physics`` hand control to the real physics.

Threading
---------
The studio is not thread safe by itself: ``lock`` (an ``RLock``) must be held by
whoever steps or mutates it. The FastAPI layer owns a single GL thread which
calls :meth:`sim_studio.SimStudio.advance` + renders, while REST handlers take
the same lock for short mutations. Offscreen rendering itself must happen on
that one GL thread (macOS CGL contexts cannot be shared across threads); the
optional :meth:`render_jpeg_b64` convenience path is for CLIs and tests only.
"""

from __future__ import annotations

import base64
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from studio.core.config import EXPORTS_DIR, LOG, MOTIONS_DIR, finite_float, safe_float
from studio.core.registry import (
    BUILTIN_SANDBOX_MODEL_ID,
    BUILTIN_SANDBOX_SPEC,
    MODEL_BY_ID,
    MODELS,
    get_model_spec,
    model_asset_ready,
)
from studio.core.render import (
    OffscreenRenderer,
    brighten,
    raise_dark_geoms,
    resolve_aspect_size,
    scene_bounds,
)
from studio.core.studio_look import (
    StudioLookConfig,
    apply_model_look,
    compute_studio_camera,
    load_model_with_studio_skybox,
    studio_look_metadata,
)
from studio.core.video_export import VideoExporter, reveal_in_finder
from .joint_semantics import GROUP_LABEL, GROUP_ORDER, group_for, label_zh, parse_joint
from .playground import PlaygroundArenaSession

DEFAULT_MODEL_ID = "robotera_l7"
CONTROL_MODES = ("standing_hold", "pd_servo", "free_physics", "paused")
CONTROL_MODE_LABELS = {
    "standing_hold": "站立保持",
    "pd_servo": "真物理闭环 (WBC)",
    "free_physics": "自由无控",
    "paused": "暂停",
}
GRAVITY_PRESETS = {"earth": -9.81, "moon": -1.62, "mars": -3.72, "zero_g": 0.0}
ENV_GRAVITY_PRESETS = {"earth": -9.81, "moon": -1.62, "mars": -3.72, "jupiter": -24.79, "zero_g": 0.0}
GRAVITY_LABELS = {
    "earth": "地球重力", "moon": "月球重力", "mars": "火星重力",
    "jupiter": "木星重力", "zero_g": "失重", "custom": "自定义重力",
}
SURFACE_PRESETS: dict[str, dict[str, Any]] = {
    "asphalt": {"id": "asphalt", "label": "标准柏油", "mu": 0.90},
    "rubber": {"id": "rubber", "label": "高摩擦橡胶", "mu": 1.40},
    "wet_tile": {"id": "wet_tile", "label": "湿滑瓷砖", "mu": 0.30},
    "ice": {"id": "ice", "label": "极滑冰面", "mu": 0.05},
}
_BALL_COLORS: tuple[tuple[float, float, float, float], ...] = (
    (0.93, 0.27, 0.24, 1.0),  # coral red
    (0.96, 0.52, 0.14, 1.0),  # vivid orange
    (0.94, 0.72, 0.12, 1.0),  # amber gold
    (0.18, 0.45, 0.94, 1.0),  # cobalt blue
)
_BALL_POOL_SIZE = 4
_BALL_PARK_Z = -8.0
_RAMP_PARK_Z = -5.0
SPEED_RANGE = (0.25, 2.0)
KP_RANGE = (10.0, 400.0)
KD_RANGE = (0.5, 40.0)

ROBOT_TYPE_BY_MODEL: dict[str, str] = {
    # 人形 / 双足
    "robotera_l7": "humanoid", "robotera_star1": "humanoid", "robotera_xbot_l": "humanoid",
    "unitree_g1": "humanoid", "unitree_h1": "humanoid", "booster_t1": "humanoid",
    "fourier_n1": "humanoid", "fourier_gr2": "humanoid",
    "agibot_x2": "humanoid", "agility_cassie": "humanoid",
    BUILTIN_SANDBOX_MODEL_ID: "humanoid",
    # 灵巧手
    "robotera_xhand_right": "hand", "robotera_xhand_left": "hand",
    "shadow_hand": "hand", "allegro_hand": "hand", "leap_hand": "hand",
    # 四足
    "unitree_go2": "quadruped", "spot": "quadruped", "anymal_c": "quadruped",
    # 机械臂 / 飞行器
    "franka_panda": "arm_drone", "aloha": "arm_drone", "crazyflie_2": "arm_drone",
}
#: default orbit distance per robot size class (humanoids are ~1.8 m tall,
#: a dexterous hand is ~0.2 m, a quadruped ~0.6 m)
DEFAULT_DISTANCE_BY_TYPE = {"humanoid": 2.9, "hand": 2.55, "quadruped": 2.7, "arm_drone": 2.4}
DEFAULT_AZIMUTH_BY_TYPE = {"humanoid": 210.0, "hand": 152.0, "quadruped": 205.0, "arm_drone": 200.0}
DEFAULT_ELEVATION_BY_TYPE = {"humanoid": -8.0, "hand": -18.0, "quadruped": -14.0, "arm_drone": -12.0}

ROBOT_TYPE_LABELS = {
    "humanoid": "人形 / 双足机器人",
    "hand": "灵巧手",
    "quadruped": "四足机器人",
    "arm_drone": "机械臂与飞行器",
}

#: ``(action_id, 中文名, 时长 s, 是否循环)``; duration 0 == static pose.
PRESET_SPECS: dict[str, tuple[tuple[str, str, float, bool], ...]] = {
    "humanoid": (
        ("stand", "立正站稳", 0.0, False),
        ("wave", "挥手打招呼", 2.0, True),
        ("hands_up", "双手举高", 1.6, False),
        ("march", "原地踏步", 2.0, True),
        ("squat", "深蹲", 2.4, True),
        ("twist", "扭腰热身", 2.0, True),
        ("reset", "复位", 0.6, False),
    ),
    "hand": (
        ("open_hand", "张开五指", 0.8, False),
        ("fist", "握拳", 0.8, False),
        ("peace", "比耶", 0.8, False),
        ("ok_sign", "OK 手势", 0.8, False),
        ("pinch", "精密捏取", 0.8, False),
        ("power_grasp", "圆柱抓握", 0.8, False),
        ("wave_fingers", "波浪弹指", 1.8, True),
        ("reset", "复位", 0.6, False),
    ),
    "quadruped": (
        ("stand", "标准站立", 0.0, False),
        ("crouch", "趴下", 1.2, False),
        ("sway", "左右摇摆", 2.0, True),
        ("trot", "小跑踏步", 2.0, True),
        ("reset", "复位", 0.6, False),
    ),
    "arm_drone": (
        ("reset", "归位", 0.6, False),
        ("arm_wave", "挥臂演示", 2.0, True),
        ("hover", "悬停演示", 2.0, True),
    ),
}


def robot_type_of(model_id: str) -> str:
    return ROBOT_TYPE_BY_MODEL.get(model_id, "humanoid")


@dataclass
class ActiveAction:
    """What is currently playing inside the studio."""

    kind: str                     # preset | motion | keyframes
    action_id: str
    label: str
    duration: float = 0.0
    loop: bool = True
    t: float = 0.0
    speed: float = 1.0
    #: normalised keyframe list (only for ``kind == "keyframes"``)
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    #: stable id used as the ground-profile cache key
    signature: str = ""

    @property
    def progress(self) -> float:
        if self.duration <= 1e-6:
            return 1.0 if not self.loop else 0.0
        return float(min(max(self.t / self.duration, 0.0), 1.0))

    def as_dict(self) -> dict[str, Any]:
        out = {
            "kind": self.kind, "action_id": self.action_id, "label": self.label,
            "duration": round(self.duration, 3), "loop": self.loop,
            "t": round(self.t, 3), "progress": round(self.progress, 3),
            "speed": self.speed,
        }
        if self.kind == "keyframes":
            out["keyframe_count"] = len(self.keyframes)
            out["hud"] = f"动作 · {self.label}"
        return out


def _clamp(value: float, lo: float, hi: float) -> float:
    v = float(value)
    if math.isnan(v):
        return float(lo) if 0.0 < lo else float(hi) if 0.0 > hi else 0.0
    return float(lo) if v < lo else float(hi) if v > hi else v


def _load_augmented_model(xml_path: str | Path, robot_type: str, *, inject_balls: bool = False) -> Any:
    """Compile model with studio skybox, guaranteed collision floor, ramp, and optional ball pool.

    ``hand`` models stay untouched so dexterous hand rest self-contact tests
    (``ncon == 0``, ``nu == 20``) remain strictly clean.
    """
    import mujoco

    path_str = str(xml_path)
    if robot_type == "hand":
        return load_model_with_studio_skybox(path_str)

    try:
        spec = mujoco.MjSpec.from_file(path_str)
        # 1) Studio daylight skybox if missing
        has_sky = any(
            int(getattr(t, "type", -1)) == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX)
            for t in spec.textures
        )
        if not has_sky:
            tex = spec.add_texture()
            tex.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
            tex.rgb1 = [0.95, 0.96, 0.98]
            tex.rgb2 = [0.90, 0.92, 0.95]
            tex.width = 128
            tex.height = 768

        # 2) Guaranteed physical collision floor (e.g. star1, fourier_gr2)
        has_plane = any(
            int(getattr(g, "type", -1)) == int(mujoco.mjtGeom.mjGEOM_PLANE)
            for g in spec.geoms
        )
        if not has_plane:
            fg = spec.worldbody.add_geom()
            fg.name = "studio_floor"
            fg.type = mujoco.mjtGeom.mjGEOM_PLANE
            fg.size = [0.0, 0.0, 0.05]
            fg.rgba = [0.945, 0.950, 0.962, 1.0]
            fg.friction = [0.90, 0.005, 0.0001]
            fg.priority = 1

        # 3) Hideable static ramp body (0 joints -> never changes model.njnt)
        rb = spec.worldbody.add_body()
        rb.name = "obstacle_ramp_0"
        rb.pos = [0.0, 0.0, _RAMP_PARK_Z]
        rg = rb.add_geom()
        rg.name = "obstacle_ramp_0_geom"
        rg.type = mujoco.mjtGeom.mjGEOM_BOX
        rg.size = [1.8, 1.8, 0.04]
        rg.rgba = [0.78, 0.82, 0.88, 1.0]
        rg.contype = 1
        rg.conaffinity = 1
        rg.priority = 1

        # 4) Parked pool of 4 freejoint softballs when enabled
        if inject_balls:
            ball_r = 0.12
            ball_m = 3.0
            ball_i = 0.4 * ball_m * (ball_r ** 2)
            park_qpos_ext: list[float] = []
            for idx in range(_BALL_POOL_SIZE):
                px = -1.5 + idx * 1.0
                bb = spec.worldbody.add_body()
                bb.name = f"ball_proj_{idx}"
                bb.pos = [px, 0.0, _BALL_PARK_Z]
                bb.mass = ball_m
                bb.inertia = [ball_i, ball_i, ball_i]
                bj = bb.add_freejoint()
                bj.name = f"ball_proj_{idx}_free"
                bg = bb.add_geom()
                bg.name = f"ball_proj_{idx}_geom"
                bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
                bg.size = [ball_r, 0.0, 0.0]
                bg.mass = ball_m
                bg.contype = 1
                bg.conaffinity = 1
                bg.friction = [0.60, 0.01, 0.001]
                bg.rgba = list(_BALL_COLORS[idx % len(_BALL_COLORS)])
                park_qpos_ext.extend([px, 0.0, _BALL_PARK_Z, 1.0, 0.0, 0.0, 0.0])

            for key in spec.keys:
                if len(key.qpos) > 0:
                    key.qpos = list(key.qpos) + park_qpos_ext
                if len(key.qvel) > 0:
                    key.qvel = list(key.qvel) + [0.0] * (_BALL_POOL_SIZE * 6)

        model = spec.compile()
    except Exception as exc:
        LOG.warning("场景增强编译回退 (%s): %s", xml_path, exc)
        model = load_model_with_studio_skybox(path_str)

    # Guarantee floor geoms take friction precedence (MuJoCo defaults to max() on equal priority)
    plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
    for g in range(int(model.ngeom)):
        if int(model.geom_type[g]) == plane_t:
            model.geom_priority[g] = 1
    return model


class SimStudio:
    """One interactive robot: standing hold + presets + live physics parameters."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, control_mode: str = "standing_hold",
                 width: int = 896, height: int = 560, motions_dir: Path | None = None,
                 look: StudioLookConfig | None = None, enable_props: bool = False) -> None:
        import mujoco  # noqa: F401 - imported here so importing the module stays cheap

        self.lock = threading.RLock()
        self.width = int(width)
        self.height = int(height)
        self.motions_dir = Path(motions_dir) if motions_dir else MOTIONS_DIR
        self.enable_props = bool(enable_props)
        self._balls_injected = False
        self._scene_epoch = 0
        self.model_id: str = ""
        self.using_builtin_fallback: bool = False
        self.requested_model_id: str = ""
        self.fallback_reason: str = ""
        self.model: Any = None
        self.data: Any = None
        self.control_mode = control_mode if control_mode in CONTROL_MODES else "standing_hold"
        self._last_active_mode = self.control_mode if self.control_mode != "paused" else "pd_servo"
        self.gravity_preset = "earth"
        self._env_gravity_preset = "earth"
        self.gravity_z = GRAVITY_PRESETS["earth"]
        self.surface_preset = "asphalt"
        self.friction_mu = float(SURFACE_PRESETS["asphalt"]["mu"])
        self.slope_deg = 0.0
        self.wind_n = 0.0
        self.speed = 1.0
        self.kp = 120.0
        self.kd = 8.0
        self.camera: dict[str, Any] = {"azimuth": 210.0, "elevation": -8.0,
                                       "distance_scale": 2.9, "pan": [0.0, 0.0]}
        self.action: ActiveAction | None = None
        self.motion: dict[str, Any] | None = None
        self.steps = 0
        self.fell = False
        self.base_z_history: list[float] = []
        self._last_safe_qpos: np.ndarray | None = None
        self.last_error = ""
        self._sub_dt = 1.0 / 60.0
        self._renderer: OffscreenRenderer | None = None
        self._sem: dict[str, Any] = {}
        self._semantic: dict[str, list[str]] = {}
        self._qposadr: dict[str, int] = {}
        self._dofadr: dict[str, int] = {}
        self._default: dict[str, float] = {}
        self._range: dict[str, tuple[float, float]] = {}
        self._target: dict[str, float] = {}
        self._target_qvel: dict[str, float] = {}
        self._actuators: dict[str, dict[str, Any]] = {}
        self._orig_gainprm: np.ndarray | None = None
        self._orig_biasprm: np.ndarray | None = None
        self._orig_geom_friction: np.ndarray | None = None
        self._free_joint: int | None = None
        self._prop_body_ids: set[int] = set()
        self._robot_body_ids: set[int] = set()
        self._ball_joints: list[dict[str, Any]] = []
        self._active_balls: dict[int, float] = {}
        self._next_ball_slot: int = 0
        self._ramp_body_id: int = -1
        self._ramp_geom_id: int = -1
        self._robot_nq: int = 0
        self._robot_nv: int = 0
        self._ground_profile: list[tuple[float, float]] = []
        self._profile_cache: dict[str, list[tuple[float, float]]] = {}
        self._extra_offset = 0.0
        self._base_ref = np.zeros(3)
        self._base_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.standing_base_z = 0.0
        self._pitch_fwd_sign: dict[str, float] = {}
        self._roll_left_sign: dict[str, float] = {}
        self._yaw_left_sign: dict[str, float] = {}
        self._wbc_ready: bool = False
        self._wbc_root_bid: int = 1
        self._wbc_lfoot_bid: int = -1
        self._wbc_rfoot_bid: int = -1
        self._wbc_R_head: np.ndarray = np.eye(3)
        self._wbc_rot0: np.ndarray = np.eye(3)
        self._wbc_local_fwd: np.ndarray = np.array([1.0, 0.0, 0.0])
        self._wbc_com_off0: np.ndarray = np.zeros(3)
        self._wbc_com_off0_head: np.ndarray = np.zeros(3)
        self._wbc_prev_com: np.ndarray | None = None
        self._wbc_has_ankle_roll: bool = False
        self._push_state: dict[str, Any] | None = None
        self.last_push: dict[str, Any] | None = None
        self._perturb_state: dict[str, Any] | None = None
        self.arena_session = PlaygroundArenaSession()
        self.overlays: dict[str, bool] = {
            "contact_points": False,
            "contact_forces": False,
            "com": False,
            "joint_axes": False,
            "collision_hulls": False,
        }
        self.selected_body: dict[str, Any] | None = None
        self._ik_solver: Any = None
        self._last_cam_tuple: tuple[np.ndarray, float, float, float] | None = None
        self.look = look if look is not None else StudioLookConfig()
        self._camera_elapsed: float = 0.0
        self._tracking_lookat: np.ndarray | None = None
        self.recording: bool = False
        self._look_epoch: int = 0
        self._export_lock = threading.Lock()
        self._gl_pool: ThreadPoolExecutor | None = None
        self.load_model(model_id, control_mode=self.control_mode, allow_fallback=True)

    # ------------------------------------------------------------------
    # loading / standing reference
    # ------------------------------------------------------------------
    def load_model(
        self,
        model_id: str,
        control_mode: str | None = None,
        *,
        allow_fallback: bool = False,
    ) -> dict[str, Any]:
        """Load ``model_id`` (the 21 registered models plus the built-in sandbox model)."""
        import mujoco

        spec = get_model_spec(model_id)
        if spec is None:
            raise KeyError(f"未知模型: {model_id}")

        active_model_id = model_id
        active_spec = spec
        using_fallback = False
        requested_id = ""
        fallback_reason = ""
        fallback_msg = (
            f"未检测到 {spec.name} 的本地 3D 网格资产，已自动启用内置零依赖演示模型（可一键按需下载高精模型）"
        )

        if model_id == BUILTIN_SANDBOX_MODEL_ID:
            if not Path(spec.path).exists():
                raise FileNotFoundError(f"模型文件缺失: {spec.rel_path}")
        elif not Path(spec.path).exists() or not model_asset_ready(spec):
            if allow_fallback and Path(BUILTIN_SANDBOX_SPEC.path).exists():
                active_model_id = BUILTIN_SANDBOX_MODEL_ID
                active_spec = BUILTIN_SANDBOX_SPEC
                using_fallback = True
                requested_id = model_id
                fallback_reason = fallback_msg
                LOG.warning("冷启动模型回退 (%s -> %s): %s", model_id, active_model_id, fallback_reason)
            else:
                raise FileNotFoundError(f"模型文件缺失: {spec.rel_path}")

        with self.lock:
            robot_type = robot_type_of(active_model_id)
            want_balls = bool(self.enable_props) and robot_type != "hand"
            try:
                model = _load_augmented_model(active_spec.path, robot_type, inject_balls=want_balls)
            except Exception as exc:
                if (
                    allow_fallback
                    and active_model_id != BUILTIN_SANDBOX_MODEL_ID
                    and Path(BUILTIN_SANDBOX_SPEC.path).exists()
                ):
                    LOG.warning(
                        "模型编译失败，自动回退至内置演示模型 (%s -> %s): %s",
                        model_id,
                        BUILTIN_SANDBOX_MODEL_ID,
                        exc,
                    )
                    active_model_id = BUILTIN_SANDBOX_MODEL_ID
                    active_spec = BUILTIN_SANDBOX_SPEC
                    using_fallback = True
                    requested_id = model_id
                    fallback_reason = fallback_msg
                    robot_type = robot_type_of(active_model_id)
                    want_balls = bool(self.enable_props) and robot_type != "hand"
                    model = _load_augmented_model(active_spec.path, robot_type, inject_balls=want_balls)
                else:
                    raise
            data = mujoco.MjData(model)
            apply_model_look(model, self.look, renderer=None)
            self.model = model
            self.data = data
            self.model_id = active_model_id
            self.using_builtin_fallback = using_fallback
            self.requested_model_id = requested_id
            self.fallback_reason = fallback_reason
            self._balls_injected = want_balls
            self._sub_dt = float(model.opt.timestep) if model.opt.timestep > 0 else 1.0 / 60.0
            if control_mode in CONTROL_MODES:
                self.control_mode = control_mode
                if control_mode != "paused":
                    self._last_active_mode = control_mode
            self.action = None
            self.motion = None
            self._target_qvel = {}
            self.steps = 0
            self.fell = False
            self.base_z_history = []
            self._last_safe_qpos = None
            self.last_error = ""
            self._ground_profile = []
            self._profile_cache = {}
            self._extra_offset = 0.0
            self._push_state = None
            self.last_push = None
            self._perturb_state = None
            self._active_balls = {}
            self._next_ball_slot = 0
            self.arena_session.reset_stats()
            self.selected_body = None
            self._ik_solver = None
            self._last_cam_tuple = None
            self._camera_elapsed = 0.0
            self._tracking_lookat = None
            self._look_epoch += 1
            self._scene_epoch += 1
            self._orig_geom_friction = np.asarray(model.geom_friction, dtype=float).copy()
            self._build_joint_index()
            self._build_actuators()
            self._view_bounds = None
            self.camera["distance_scale"] = DEFAULT_DISTANCE_BY_TYPE.get(robot_type, 2.9)
            self.camera["azimuth"] = DEFAULT_AZIMUTH_BY_TYPE.get(robot_type, 210.0)
            self.camera["elevation"] = DEFAULT_ELEVATION_BY_TYPE.get(robot_type, -8.0)
            self._init_standing()
            self._calibrate_kinematic_signs()
            self._apply_gravity()
            self._apply_surface_friction()
            self.reset_camera()
        return self.state(light=True)

    def _calibrate_kinematic_signs(self) -> None:
        """Probe exact world-axis joint signs and WBC balance frame directly from ``mj_forward``."""
        import mujoco

        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        self._pitch_fwd_sign = {}
        self._roll_left_sign = {}
        self._yaw_left_sign = {}
        self._wbc_ready = False
        self._wbc_prev_com = None

        root_bid = int(m.jnt_bodyid[self._free_joint]) if self._free_joint is not None else (1 if m.nbody > 1 else 0)
        lhip = rhip = None
        lfoot_bid = rfoot_bid = -1
        for b in range(m.nbody):
            bn = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
            if "left" in bn and "hip" in bn and lhip is None:
                lhip = d.xpos[b].copy()
            if "right" in bn and "hip" in bn and rhip is None:
                rhip = d.xpos[b].copy()
            if "left" in bn and ("ankle_roll" in bn or "foot" in bn or "ankle" in bn):
                lfoot_bid = b
            if "right" in bn and ("ankle_roll" in bn or "foot" in bn or "ankle" in bn):
                rfoot_bid = b

        left_ax = (lhip - rhip) if (lhip is not None and rhip is not None) else np.array([0.0, 1.0, 0.0])
        left_ax[2] = 0.0
        ln = float(np.linalg.norm(left_ax))
        left_ax = left_ax / ln if ln > 1e-5 else np.array([0.0, 1.0, 0.0])
        up_ax = np.array([0.0, 0.0, 1.0])
        fwd_ax = np.cross(left_ax, up_ax)
        fn = float(np.linalg.norm(fwd_ax))
        fwd_ax = fwd_ax / fn if fn > 1e-5 else np.array([1.0, 0.0, 0.0])
        R_head = np.column_stack([fwd_ax, left_ax, up_ax])

        has_ankle_roll = False
        for j in range(m.njnt):
            if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                continue
            jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            ax_w = np.asarray(d.xaxis[j], dtype=float)
            self._pitch_fwd_sign[jn] = -1.0 if float(np.dot(ax_w, left_ax)) >= 0.0 else 1.0
            self._roll_left_sign[jn] = 1.0 if float(np.dot(ax_w, fwd_ax)) >= 0.0 else -1.0
            self._yaw_left_sign[jn] = 1.0 if float(np.dot(ax_w, up_ax)) >= 0.0 else -1.0
            sem = self._sem.get(jn)
            if sem is not None and sem.role == "ankle_roll":
                has_ankle_roll = True

        self._wbc_root_bid = root_bid
        self._wbc_lfoot_bid = lfoot_bid
        self._wbc_rfoot_bid = rfoot_bid
        self._wbc_R_head = R_head
        self._wbc_rot0 = d.xmat[root_bid].reshape(3, 3).copy()
        self._wbc_local_fwd = self._wbc_rot0.T @ R_head[:, 0]
        self._wbc_has_ankle_roll = has_ankle_roll
        if (
            robot_type_of(self.model_id) == "humanoid"
            and self._free_joint is not None
            and m.nu > 0
            and lfoot_bid >= 0
            and rfoot_bid >= 0
        ):
            sup0 = 0.5 * (d.xpos[lfoot_bid] + d.xpos[rfoot_bid])
            self._wbc_com_off0 = d.subtree_com[root_bid].copy() - sup0
            self._wbc_com_off0_head = R_head.T @ self._wbc_com_off0
            self._wbc_ready = True

    def _build_joint_index(self) -> None:
        import mujoco

        m = self.model
        sem: dict[str, Any] = {}
        qposadr: dict[str, int] = {}
        dofadr: dict[str, int] = {}
        ranges: dict[str, tuple[float, float]] = {}

        prop_bodies: set[int] = set()
        ramp_bid = -1
        for b in range(m.nbody):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bname.startswith("ball_proj_") or bname.startswith("obstacle_ramp_"):
                prop_bodies.add(b)
                if bname == "obstacle_ramp_0":
                    ramp_bid = b
        self._prop_body_ids = prop_bodies
        self._robot_body_ids = {b for b in range(1, m.nbody) if b not in prop_bodies}
        self._ramp_body_id = ramp_bid
        self._ramp_geom_id = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_ramp_0_geom"))

        self._free_joint = None
        ball_joints: list[dict[str, Any]] = []
        for j in range(m.njnt):
            jt = int(m.jnt_type[j])
            bid = int(m.jnt_bodyid[j])
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bid in prop_bodies:
                if jt == int(mujoco.mjtJoint.mjJNT_FREE) and bname.startswith("ball_proj_"):
                    gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{bname}_geom"))
                    idx = len(ball_joints)
                    ball_joints.append(
                        {
                            "index": idx,
                            "name": bname,
                            "body_id": bid,
                            "joint_id": j,
                            "geom_id": gid,
                            "qpos_adr": int(m.jnt_qposadr[j]),
                            "dof_adr": int(m.jnt_dofadr[j]),
                            "park_pos": np.array([-1.5 + idx * 1.0, 0.0, _BALL_PARK_Z], dtype=float),
                        }
                    )
                continue
            if jt == int(mujoco.mjtJoint.mjJNT_FREE):
                if self._free_joint is None:
                    self._free_joint = j
                continue
            if jt not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                continue
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if not name:  # an unnamed joint cannot be addressed from the UI
                continue
            sem[name] = parse_joint(name)
            qposadr[name] = int(m.jnt_qposadr[j])
            dofadr[name] = int(m.jnt_dofadr[j])
            if bool(m.jnt_limited[j]):
                lo, hi = float(m.jnt_range[j][0]), float(m.jnt_range[j][1])
            else:
                lo, hi = (-3.14159, 3.14159) if jt == int(mujoco.mjtJoint.mjJNT_HINGE) else (-1.0, 1.0)
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo < 1e-6:
                lo, hi = -3.14159, 3.14159
            ranges[name] = (lo, hi)

        self._ball_joints = ball_joints
        if ball_joints:
            self._robot_nq = min(b["qpos_adr"] for b in ball_joints)
            self._robot_nv = min(b["dof_adr"] for b in ball_joints)
        else:
            self._robot_nq = int(m.nq)
            self._robot_nv = int(m.nv)
        self._sem = sem
        self._qposadr = qposadr
        self._dofadr = dofadr
        self._range = ranges
        self._semantic = self._build_semantic_index(sem)

    @staticmethod
    def _build_semantic_index(sem: dict[str, Any]) -> dict[str, list[str]]:
        """Alias table so keyframes may use real *or* human joint names.

        ``right_shoulder_roll_joint`` (the URDF name), ``right_shoulder_roll``,
        ``shoulder_roll``, ``waist_pitch``, ``left_knee``, ``head_yaw`` and plain
        body words such as ``elbow`` all resolve here; :meth:`resolve_joint_names`
        falls back to this table only after an exact name match fails.
        """
        index: dict[str, list[str]] = {}

        def add(key: str, name: str) -> None:
            key = key.strip().lower()
            if not key:
                return
            bucket = index.setdefault(key, [])
            if name not in bucket:
                bucket.append(name)

        for name, parsed in sem.items():
            lowered = name.lower()
            add(name, name)
            add(lowered, name)
            add(re.sub(r"_joints?$", "", lowered), name)
            role = getattr(parsed, "role", "")
            side = getattr(parsed, "side", "")
            if not role:
                continue
            add(role, name)
            body, _, axis = role.partition("_")
            if side:
                add(f"{side}_{role}", name)
                add(f"{side}_{body}", name)
                if axis:
                    add(f"{side}_{body}_{axis}", name)
            add(body, name)
        return index

    def resolve_joint_names(self, key: Any) -> list[str]:
        """Map one keyframe joint key onto the model's real joint names."""
        text = str(key or "").strip()
        if not text:
            return []
        if text in self._range:
            return [text]
        lowered = text.lower().replace("-", "_").replace(" ", "_")
        if lowered in self._range:
            return [lowered]
        names = self._semantic.get(lowered)
        if names:
            return list(names)
        stripped = re.sub(r"_joints?$", "", lowered)
        if stripped in self._semantic:
            return list(self._semantic[stripped])
        return []

    def _build_actuators(self) -> None:
        import mujoco

        m = self.model
        acts: dict[str, dict[str, Any]] = {}
        for ai in range(m.nu):
            if int(m.actuator_trntype[ai]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                continue
            jid = int(m.actuator_trnid[ai, 0])
            if jid < 0:
                continue
            jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if not jname:
                continue
            gain_fixed = int(m.actuator_gaintype[ai]) == int(mujoco.mjtGain.mjGAIN_FIXED)
            bias_affine = int(m.actuator_biastype[ai]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
            limited = bool(m.actuator_ctrllimited[ai])
            lo, hi = float(m.actuator_ctrlrange[ai][0]), float(m.actuator_ctrlrange[ai][1])
            acts[jname] = {
                "index": ai,
                "jid": jid,
                "mode": "position" if (gain_fixed and bias_affine) else "torque",
                "limited": limited, "lo": lo, "hi": hi,
            }
        self._actuators = acts
        self._orig_gainprm = np.asarray(m.actuator_gainprm, dtype=float).copy() if m.nu > 0 else None
        self._orig_biasprm = np.asarray(m.actuator_biasprm, dtype=float).copy() if m.nu > 0 else None
        self._sync_position_actuator_gains(free_mode=(self.control_mode == "free_physics"))

    def _sync_position_actuator_gains(self, *, free_mode: bool = False) -> None:
        """Scale MuJoCo ``<position>`` actuator ``gainprm``/``biasprm`` live with Kp/Kd."""
        if self.model is None or self._orig_gainprm is None or self._orig_biasprm is None:
            return
        m = self.model
        if int(m.nu) <= 0:
            return
        kp_scale = _clamp(float(self.kp) / 120.0, 0.08, 3.5)
        kd_scale = _clamp(float(self.kd) / 8.0, 0.06, 5.0)
        for info in self._actuators.values():
            if info["mode"] != "position":
                continue
            ai = int(info["index"])
            if free_mode:
                m.actuator_gainprm[ai, 0] = 0.0
                m.actuator_biasprm[ai, 1] = 0.0
                m.actuator_biasprm[ai, 2] = self._orig_biasprm[ai, 2] * 0.1
            else:
                m.actuator_gainprm[ai, 0] = self._orig_gainprm[ai, 0] * kp_scale
                m.actuator_biasprm[ai, 1] = self._orig_biasprm[ai, 1] * kp_scale
                m.actuator_biasprm[ai, 2] = self._orig_biasprm[ai, 2] * kd_scale

    def _park_balls(self) -> None:
        if self.data is None or not self._ball_joints:
            return
        d = self.data
        for b in self._ball_joints:
            qadr = int(b["qpos_adr"])
            dadr = int(b["dof_adr"])
            d.qpos[qadr : qadr + 3] = b["park_pos"]
            d.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
            d.qvel[dadr : dadr + 6] = 0.0
        self._active_balls.clear()

    def _maintain_balls(self) -> None:
        """Keep parked softballs frozen underground and recycle expired active balls."""
        if self.data is None or not self._ball_joints:
            return
        d = self.data
        now = float(d.time)
        expired: list[int] = []
        for idx, b in enumerate(self._ball_joints):
            qadr = int(b["qpos_adr"])
            dadr = int(b["dof_adr"])
            if idx not in self._active_balls:
                d.qpos[qadr : qadr + 3] = b["park_pos"]
                d.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
                d.qvel[dadr : dadr + 6] = 0.0
            else:
                pos = d.qpos[qadr : qadr + 3]
                launch_t = self._active_balls[idx]
                if (
                    not np.all(np.isfinite(pos))
                    or float(pos[2]) < -3.0
                    or abs(float(pos[0])) > 16.0
                    or abs(float(pos[1])) > 16.0
                    or (now - launch_t) > 14.0
                ):
                    expired.append(idx)
        for idx in expired:
            self._active_balls.pop(idx, None)
            b = self._ball_joints[idx]
            qadr = int(b["qpos_adr"])
            dadr = int(b["dof_adr"])
            d.qpos[qadr : qadr + 3] = b["park_pos"]
            d.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
            d.qvel[dadr : dadr + 6] = 0.0

    def _ensure_ball_pool(self) -> None:
        """Lazily inject the 4 projectile balls into the live model without losing robot state."""
        import mujoco

        if self._ball_joints:
            return
        robot_type = robot_type_of(self.model_id)
        if robot_type == "hand":
            raise ValueError("灵巧手模型不支持软球投射")
        spec = get_model_spec(self.model_id)
        if spec is None:
            raise KeyError(f"未知模型: {self.model_id}")
        old_nq = int(self._robot_nq or self.model.nq)
        old_nv = int(self._robot_nv or self.model.nv)
        saved_qpos = np.asarray(self.data.qpos[:old_nq], dtype=float).copy()
        saved_qvel = np.asarray(self.data.qvel[:old_nv], dtype=float).copy()
        saved_ctrl = np.asarray(self.data.ctrl, dtype=float).copy() if self.model.nu > 0 else None
        saved_time = float(self.data.time)
        saved_target = dict(self._target)
        saved_target_qvel = dict(self._target_qvel)

        model = _load_augmented_model(spec.path, robot_type, inject_balls=True)
        data = mujoco.MjData(model)
        apply_model_look(model, self.look, renderer=None)
        self.model = model
        self.data = data
        self.enable_props = True
        self._balls_injected = True
        self._orig_geom_friction = np.asarray(model.geom_friction, dtype=float).copy()
        self._build_joint_index()
        self._build_actuators()
        self._park_balls()

        n_copy_q = min(saved_qpos.size, self._robot_nq)
        n_copy_v = min(saved_qvel.size, self._robot_nv)
        data.qpos[:n_copy_q] = saved_qpos[:n_copy_q]
        data.qvel[:n_copy_v] = saved_qvel[:n_copy_v]
        if saved_ctrl is not None and model.nu == saved_ctrl.size:
            data.ctrl[:] = saved_ctrl
        data.time = saved_time
        self._target = saved_target
        self._target_qvel = saved_target_qvel
        mujoco.mj_forward(model, data)
        self._apply_gravity()
        self._apply_surface_friction()
        self._ik_solver = None
        self._look_epoch += 1
        self._scene_epoch += 1

    def _init_standing(self) -> None:
        """Reset to keyframe 0 (or the model default) and land on the floor."""
        import mujoco

        m, d = self.model, self.data
        if m.nkey > 0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        else:
            mujoco.mj_resetData(m, d)
            if self._free_joint is not None:
                d.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        d.qvel[:] = 0.0
        self._park_balls()
        mujoco.mj_forward(m, d)
        if self._free_joint is not None:
            lowest = self._lowest_surface_z()
            if np.isfinite(lowest) and abs(lowest) > 1e-4:
                d.qpos[2] -= lowest
                mujoco.mj_forward(m, d)
            self._base_ref = np.asarray(d.qpos[0:3], dtype=float).copy()
            quat = np.asarray(d.qpos[3:7], dtype=float).copy()
            norm = float(np.linalg.norm(quat))
            self._base_quat = quat / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])
            self.standing_base_z = float(self._base_ref[2])
        else:
            self._base_ref = np.zeros(3)
            self._base_quat = np.array([1.0, 0.0, 0.0, 0.0])
            robot_bids = list(self._robot_body_ids) if self._robot_body_ids else list(range(m.nbody))
            self.standing_base_z = float(np.max(d.xpos[robot_bids, 2])) if robot_bids else 0.0
        self._default = {name: float(d.qpos[adr]) for name, adr in self._qposadr.items()}
        self._target = dict(self._default)
        self._target_qvel = {}
        self.base_z_history = [self.current_base_z()]

    def _lowest_surface_z(self) -> float:
        """Lowest point of the posed robot (floor plane and props ignored).

        Exact for meshes (uses the real vertex cloud) which is what makes the
        ground alignment trustworthy for the STL-heavy Robotera models.
        """
        import mujoco

        m, d = self.model, self.data
        lowest = math.inf
        verts = getattr(m, "mesh_vert", None)
        robot_bids = self._robot_body_ids
        for g in range(m.ngeom):
            gt = int(m.geom_type[g])
            if gt == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            bid = int(m.geom_bodyid[g])
            if robot_bids and bid not in robot_bids:
                continue
            xpos = np.asarray(d.geom_xpos[g], dtype=float)
            xmat = np.asarray(d.geom_xmat[g], dtype=float).reshape(3, 3)
            size = np.asarray(m.geom_size[g], dtype=float)
            if gt == int(mujoco.mjtGeom.mjGEOM_MESH) and verts is not None and int(m.geom_dataid[g]) >= 0:
                mid = int(m.geom_dataid[g])
                adr, num = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                if num > 0:
                    pts = np.asarray(verts[adr:adr + num], dtype=float) @ xmat.T + xpos
                    lowest = min(lowest, float(pts[:, 2].min()))
                    continue
            if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                lowest = min(lowest, float(xpos[2] - size[0]))
            elif gt in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
                half_len = float(size[1])
                rad = float(size[0])
                axis_z = abs(float(xmat[2, 2]))
                if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                    lowest = min(lowest, float(xpos[2] - (half_len * axis_z + rad)))
                else:
                    radial_z = math.sqrt(max(0.0, 1.0 - axis_z * axis_z))
                    lowest = min(lowest, float(xpos[2] - (half_len * axis_z + rad * radial_z)))
            elif gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                lowest = min(lowest, float(xpos[2] - float(np.max(size))))
            elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
                signs = np.array([[sx * size[0], sy * size[1], sz * size[2]]
                                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                pts = signs @ xmat.T + xpos
                lowest = min(lowest, float(pts[:, 2].min()))
            else:
                lowest = min(lowest, float(xpos[2] - float(np.max(size))))
        return float(lowest)

    # ------------------------------------------------------------------
    # parameters & live environment
    # ------------------------------------------------------------------
    def _apply_gravity(self) -> None:
        if self.model is not None:
            theta = math.radians(float(self.slope_deg))
            g_mag = abs(float(self.gravity_z))
            g_sign = -1.0 if float(self.gravity_z) <= 0.0 else 1.0
            gx = g_mag * math.sin(theta)
            gz = g_sign * g_mag * math.cos(theta)
            self.model.opt.gravity[:] = (gx, 0.0, gz)

    def _apply_surface_friction(self) -> None:
        """Apply live surface friction to floor (priority=1) and low-mu foot geoms."""
        if self.model is None:
            return
        import mujoco

        m = self.model
        mu = _clamp(float(self.friction_mu), 0.02, 2.0)
        plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
        for g in range(int(m.ngeom)):
            gt = int(m.geom_type[g])
            if gt == plane_t or g == self._ramp_geom_id:
                m.geom_priority[g] = 1
                m.geom_friction[g, 0] = mu
                m.geom_friction[g, 1] = mu * 0.005
                m.geom_friction[g, 2] = mu * 0.0001
                continue
            if self._orig_geom_friction is not None:
                bid = int(m.geom_bodyid[g])
                bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
                if any(tok in bname for tok in ("foot", "ankle", "toe", "sole")):
                    orig_mu = float(self._orig_geom_friction[g, 0])
                    if mu < 0.5:
                        m.geom_friction[g, 0] = min(orig_mu, max(mu, 0.02))
                    else:
                        m.geom_friction[g, 0] = orig_mu

    def set_environment(
        self,
        *,
        gravity_preset: str | None = None,
        gravity_z: float | None = None,
        surface_preset: str | None = None,
        friction_mu: float | None = None,
        slope_deg: float | None = None,
        wind_n: float | None = None,
    ) -> dict[str, Any]:
        """Update planet gravity, ground friction, slope angle, and lateral wind live."""
        with self.lock:
            if gravity_preset is not None:
                gp = str(gravity_preset).strip().lower()
                if gp not in ENV_GRAVITY_PRESETS and gp != "custom":
                    raise ValueError(f"未知重力预设: {gravity_preset}")
                self._env_gravity_preset = gp
                if gp != "custom":
                    self.gravity_z = float(ENV_GRAVITY_PRESETS[gp])
                self.gravity_preset = gp if gp in GRAVITY_PRESETS else "custom"
            if gravity_z is not None:
                self.gravity_z = finite_float(gravity_z, "gravity_z", lo=-30.0, hi=30.0)
                if gravity_preset is None:
                    matched_env = next(
                        (k for k, v in ENV_GRAVITY_PRESETS.items() if abs(self.gravity_z - v) < 1e-6),
                        "custom",
                    )
                    self._env_gravity_preset = matched_env
                    self.gravity_preset = matched_env if matched_env in GRAVITY_PRESETS else "custom"
            if surface_preset is not None:
                sp = str(surface_preset).strip().lower()
                if sp not in SURFACE_PRESETS and sp != "custom":
                    raise ValueError(f"未知地面材质预设: {surface_preset}")
                self.surface_preset = sp
                if sp != "custom":
                    self.friction_mu = float(SURFACE_PRESETS[sp]["mu"])
            if friction_mu is not None:
                self.friction_mu = finite_float(friction_mu, "friction_mu", lo=0.02, hi=2.0)
                if surface_preset is None:
                    matched_surf = next(
                        (k for k, v in SURFACE_PRESETS.items() if abs(self.friction_mu - float(v["mu"])) < 1e-4),
                        "custom",
                    )
                    self.surface_preset = matched_surf
            if slope_deg is not None:
                self.slope_deg = finite_float(slope_deg, "slope_deg", lo=-20.0, hi=20.0)
            if wind_n is not None:
                self.wind_n = finite_float(wind_n, "wind_n", lo=-80.0, hi=80.0)
            self._apply_gravity()
            self._apply_surface_friction()
        return self.get_environment()

    def get_environment(self) -> dict[str, Any]:
        surf_meta = SURFACE_PRESETS.get(self.surface_preset)
        return {
            "gravity_preset": self._env_gravity_preset,
            "gravity_label": GRAVITY_LABELS.get(self._env_gravity_preset, "自定义重力"),
            "gravity_z": safe_float(self.gravity_z, -9.81, 4),
            "surface_preset": self.surface_preset,
            "surface_label": surf_meta["label"] if surf_meta else "自定义摩擦",
            "friction_mu": safe_float(self.friction_mu, 0.9, 4),
            "slope_deg": safe_float(self.slope_deg, 0.0, 2),
            "wind_n": safe_float(self.wind_n, 0.0, 2),
        }

    def set_params(self, gravity_preset: str | None = None, gravity_z: float | None = None,
                   speed: float | None = None, kp: float | None = None,
                   kd: float | None = None, kp_scale: float | None = None,
                   kd_scale: float | None = None) -> dict[str, Any]:
        with self.lock:
            if gravity_preset is not None:
                preset = str(gravity_preset)
                if preset not in GRAVITY_PRESETS and preset != "custom":
                    raise ValueError(f"未知重力预设: {preset}")
                self.gravity_preset = preset
                self._env_gravity_preset = preset
                if preset != "custom":
                    self.gravity_z = GRAVITY_PRESETS[preset]
            if gravity_z is not None:
                self.gravity_z = finite_float(gravity_z, "gravity_z", lo=-30.0, hi=30.0)
                if gravity_preset is None:
                    matched = next(
                        (k for k, v in GRAVITY_PRESETS.items() if abs(self.gravity_z - v) < 1e-6),
                        "custom",
                    )
                    self.gravity_preset = matched
                    self._env_gravity_preset = matched
            if speed is not None:
                self.speed = finite_float(speed, "speed", lo=SPEED_RANGE[0], hi=SPEED_RANGE[1])
            if kp_scale is not None:
                ks = finite_float(kp_scale, "kp_scale", lo=0.08, hi=3.5)
                self.kp = _clamp(ks * 120.0, *KP_RANGE)
            if kd_scale is not None:
                ds = finite_float(kd_scale, "kd_scale", lo=0.06, hi=5.0)
                self.kd = _clamp(ds * 8.0, *KD_RANGE)
            if kp is not None:
                self.kp = finite_float(kp, "kp", lo=KP_RANGE[0], hi=KP_RANGE[1])
            if kd is not None:
                self.kd = finite_float(kd, "kd", lo=KD_RANGE[0], hi=KD_RANGE[1])
            self._apply_gravity()
            self._sync_position_actuator_gains(free_mode=(self.control_mode == "free_physics"))
        return self.params()

    def params(self) -> dict[str, Any]:
        return {
            "gravity_preset": self.gravity_preset,
            "gravity_z": safe_float(self.gravity_z, -9.81, 4),
            "speed": safe_float(self.speed, 1.0, 3),
            "kp": safe_float(self.kp, 120.0, 2),
            "kd": safe_float(self.kd, 8.0, 2),
        }

    def set_mode(self, control_mode: str) -> dict[str, Any]:
        if control_mode not in CONTROL_MODES:
            raise ValueError(f"未知控制模式: {control_mode}")
        import mujoco

        with self.lock:
            prev = self.control_mode
            self.control_mode = control_mode
            if control_mode != "paused":
                self._last_active_mode = control_mode
            self._wbc_prev_com = None
            self._sync_position_actuator_gains(free_mode=(control_mode == "free_physics"))
            if control_mode == "free_physics" and self.data is not None and self.model.nu > 0:
                self.data.ctrl[:] = 0.0
            if control_mode == "standing_hold" and prev in ("pd_servo", "free_physics"):
                self._write_standing_pose(self._base_z_offset())
                mujoco.mj_forward(self.model, self.data)
            elif control_mode == "pd_servo" and (prev == "free_physics" or self.fell):
                self._init_standing()
                self.fell = False
            if control_mode == "standing_hold":
                self.fell = False
        return {"control_mode": self.control_mode, "control_mode_label": CONTROL_MODE_LABELS[self.control_mode]}

    # ------------------------------------------------------------------
    # joints
    # ------------------------------------------------------------------
    def _joint_atom(self, name: str) -> dict[str, Any]:
        sem = self._sem[name]
        lo, hi = self._range[name]
        value = float(self.data.qpos[self._qposadr[name]])
        return {
            "name": name,
            "label_zh": label_zh(sem),
            "group": group_for(sem, robot_type_of(self.model_id)),
            "group_label": GROUP_LABEL[group_for(sem, robot_type_of(self.model_id))],
            "min": round(lo, 4),
            "max": round(hi, 4),
            "value": round(value, 5),
            "deg": round(math.degrees(value), 1),
            "default": round(self._default[name], 5),
            "role": sem.role,
            "side": sem.side,
            "finger": sem.finger,
            "actuated": name in self._actuators,
        }

    def joint_list(self) -> list[dict[str, Any]]:
        with self.lock:
            return [self._joint_atom(name) for name in self._qposadr]

    def get_joint_groups(self) -> list[dict[str, Any]]:
        """All adjustable joints bucketed into Chinese slider groups."""
        robot_type = robot_type_of(self.model_id)
        atoms = self.joint_list()
        buckets: dict[str, list[dict[str, Any]]] = {key: [] for key in GROUP_ORDER}
        for atom in atoms:
            buckets.setdefault(atom["group"], []).append(atom)
        out: list[dict[str, Any]] = []
        for key in GROUP_ORDER:
            items = buckets.get(key) or []
            if not items:
                continue
            out.append({
                "key": key,
                "label": GROUP_LABEL.get(key, key),
                "count": len(items),
                "joints": items,
            })
        return out

    def _resolve_targets(self, values: dict[str, float]) -> dict[str, float]:
        applied: dict[str, float] = {}
        for name, raw in values.items():
            if name not in self._range:
                continue
            lo, hi = self._range[name]
            self._target[name] = finite_float(raw, name, lo=lo, hi=hi)
            applied[name] = self._target[name]
        return applied

    def set_joints(self, values: dict[str, float], keep_action: bool = False) -> dict[str, Any]:
        with self.lock:
            if not keep_action:
                self.action = None
                self.motion = None
            applied = self._resolve_targets(values)
            if self.control_mode == "paused":
                self._apply_targets_kinematic()
            elif self.control_mode == "standing_hold":
                self._seat_on_floor_once()
            return {"applied": {k: round(v, 5) for k, v in applied.items()},
                    "unknown": [k for k in values if k not in self._range]}

    def nudge_group(self, group: str, delta: float) -> dict[str, Any]:
        with self.lock:
            names = [n for n, s in self._sem.items()
                     if group_for(s, robot_type_of(self.model_id)) == group]
            return self.nudge_joints(names, delta)

    def nudge_joints(self, names: Iterable[str], delta: float,
                     signed: bool = False) -> dict[str, Any]:
        """Add ``delta`` to the targets; ``signed`` follows each joint's usable turn."""
        delta_val = finite_float(delta, "delta", lo=-10.0, hi=10.0)
        with self.lock:
            values = {}
            for name in names:
                if name not in self._range:
                    continue
                step = delta_val * (self._sign(name) if signed else 1.0)
                values[name] = self._target.get(name, self._default.get(name, 0.0)) + step
            self.action = None
            self.motion = None
            applied = self._resolve_targets(values)
            if self.control_mode == "paused":
                self._apply_targets_kinematic()
            elif self.control_mode == "standing_hold":
                self._seat_on_floor_once()
            return {"applied": {k: round(v, 5) for k, v in applied.items()}}

    def role_joints(self, role_prefix: str, side: str | None = None,
                    finger: str | None = None) -> list[str]:
        """Joints whose parsed role matches ``role_prefix`` (``''`` = any)."""
        out: list[str] = []
        for name, sem in self._sem.items():
            role = sem.role
            if role_prefix:
                if role_prefix.endswith("_"):
                    if not role.startswith(role_prefix):
                        continue
                elif not (role == role_prefix or role.startswith(role_prefix + "_")):
                    continue
            if side and sem.side != side:
                continue
            if finger and sem.finger != finger:
                continue
            out.append(name)
        return out

    def nudge_roles(self, role_prefix: str, delta: float, side: str | None = None,
                    finger: str | None = None, signed: bool = True) -> dict[str, Any]:
        return self.nudge_joints(self.role_joints(role_prefix, side=side, finger=finger),
                                 delta, signed=signed)

    # ------------------------------------------------------------------
    # presets
    # ------------------------------------------------------------------
    def get_presets(self) -> list[dict[str, Any]]:
        robot_type = robot_type_of(self.model_id)
        specs = PRESET_SPECS.get(robot_type, PRESET_SPECS["humanoid"])
        return [{"id": aid, "label": label, "duration": dur, "loop": loop,
                 "robot_type": robot_type} for aid, label, dur, loop in specs]

    def _present(self, role_prefix: str, side: str | None = None,
                 finger: str | None = None) -> list[str]:
        return self.role_joints(role_prefix, side=side, finger=finger)

    def _sign(self, name: str) -> float:
        lo, hi = self._range[name]
        return 1.0 if (lo + hi) * 0.5 >= 0 else -1.0

    def _put(self, pose: dict[str, float], role_prefix: str, amount: float,
             side: str | None = None, finger: str | None = None,
             absolute: bool = False) -> None:
        for name in self._present(role_prefix, side=side, finger=finger):
            lo, hi = self._range[name]
            base = self._default[name]
            value = amount if absolute else base + amount * self._sign(name)
            pose[name] = _clamp(value, lo, hi)

    def _put_dir(self, pose: dict[str, float], role_prefix: str, amount: float,
                 dir_kind: str = "pitch_fwd", side: str | None = None) -> None:
        """Apply ``amount`` (rad) along a calibrated anatomical world direction."""
        for name in self._present(role_prefix, side=side):
            lo, hi = self._range[name]
            base = self._default[name]
            sem = self._sem.get(name)
            if dir_kind == "pitch_fwd":
                sgn = self._pitch_fwd_sign.get(name, self._sign(name))
            elif dir_kind == "knee_flex":
                sgn = -self._pitch_fwd_sign.get(name, -self._sign(name))
            elif dir_kind == "roll_out":
                ls = self._roll_left_sign.get(name, 1.0)
                sgn = ls if (sem is None or sem.side != "right") else -ls
            elif dir_kind == "yaw_left":
                sgn = self._yaw_left_sign.get(name, 1.0)
            else:
                sgn = self._sign(name)
            pose[name] = _clamp(base + amount * sgn, lo, hi)

    def _curl(self, pose: dict[str, float], ratio: float, fingers: Iterable[str] | None = None,
              parts: Iterable[str] | None = None, include_abduction: bool = False) -> None:
        """Close the given fingers: ``ratio`` 0 = open, 1 = fully closed.

        Excludes lateral abduction axes (``mcp0`` / ``j4`` / ``spread`` / ``j0``
        on 4-finger non-thumb chains) by default so curling into a fist never
        smashes fingers sideways into each other.
        """
        wanted_fingers = set(fingers) if fingers else None
        wanted_parts = set(parts) if parts else None
        abduction_parts = {"mcp0", "spread", "j4"}
        for name, sem in self._sem.items():
            if not sem.finger:
                continue
            if wanted_fingers is not None and sem.finger not in wanted_fingers:
                continue
            if wanted_parts is not None and sem.part not in wanted_parts:
                continue
            if not include_abduction and wanted_parts is None:
                if sem.part in abduction_parts and sem.finger != "thumb":
                    continue
                if sem.part == "j0" and sem.finger != "thumb" and "allegro" in self.model_id:
                    continue
            lo, hi = self._range[name]
            base = self._default[name]
            target = hi if (hi - base) >= (base - lo) else lo
            pose[name] = _clamp(base + (target - base) * float(ratio), lo, hi)

    def _spread(self, pose: dict[str, float], targets_rad: dict[str, float]) -> None:
        """Set lateral abduction (``mcp0`` / ``j4``) per finger in radians."""
        for name, sem in self._sem.items():
            if not sem.finger or sem.finger not in targets_rad:
                continue
            if sem.part not in ("mcp0", "spread", "j4"):
                continue
            lo, hi = self._range[name]
            pose[name] = _clamp(float(targets_rad[sem.finger]), lo, hi)

    def _preset_pose(self, action_id: str, phase: float) -> tuple[dict[str, float], float]:
        """Return ``(joint targets, intentional lift)`` for one preset at ``phase`` 0..1.

        ``lift`` is only for poses that leave the floor on purpose (the drone
        hover); keeping the feet on the ground is solved exactly by
        :meth:`_build_ground_profile`, not by a hand-tuned constant.
        """
        robot_type = robot_type_of(self.model_id)
        pose: dict[str, float] = {}
        drop = 0.0
        tau = 2.0 * math.pi * phase
        if robot_type == "humanoid":
            if action_id in ("stand", "reset"):
                pose = {}
            elif action_id == "wave":
                self._put_dir(pose, "shoulder_roll", 1.35 + 0.14 * math.sin(tau * 3.0), "roll_out", side="right")
                self._put_dir(pose, "shoulder_pitch", 0.45, "pitch_fwd", side="right")
                self._put_dir(pose, "elbow_pitch", 1.15 + 0.24 * math.sin(tau * 3.0), "pitch_fwd", side="right")
                self._put_dir(pose, "wrist_roll", 0.45 * math.sin(tau * 3.0), "roll_out", side="right")
                self._put_dir(pose, "head_yaw", 0.15 * math.sin(tau), "yaw_left")
            elif action_id == "hands_up":
                lift = 0.08 * math.sin(tau)
                for side in ("left", "right"):
                    self._put_dir(pose, "shoulder_pitch", 2.45 + lift, "pitch_fwd", side=side)
                    self._put_dir(pose, "shoulder_roll", 0.22, "roll_out", side=side)
                    self._put_dir(pose, "elbow_pitch", 0.20, "pitch_fwd", side=side)
            elif action_id == "march":
                swing = math.sin(tau * 1.5)
                l_lift, r_lift = max(0.0, swing), max(0.0, -swing)
                self._put_dir(pose, "hip_pitch", 0.52 * l_lift - 0.12 * r_lift, "pitch_fwd", side="left")
                self._put_dir(pose, "hip_pitch", 0.52 * r_lift - 0.12 * l_lift, "pitch_fwd", side="right")
                self._put_dir(pose, "knee", 0.85 * l_lift, "knee_flex", side="left")
                self._put_dir(pose, "knee", 0.85 * r_lift, "knee_flex", side="right")
                self._put_dir(pose, "ankle_pitch", 0.30 * l_lift, "pitch_fwd", side="left")
                self._put_dir(pose, "ankle_pitch", 0.30 * r_lift, "pitch_fwd", side="right")
                self._put_dir(pose, "shoulder_pitch", 0.38 * r_lift - 0.14 * l_lift, "pitch_fwd", side="left")
                self._put_dir(pose, "shoulder_pitch", 0.38 * l_lift - 0.14 * r_lift, "pitch_fwd", side="right")
            elif action_id == "squat":
                # True flat-foot human squat: hip flexes FORWARD, knee bends over toes,
                # ankle dorsiflexes so foot stays 0 deg horizontal on floor (hip + ankle == knee).
                # Cap knee depth by actual model jnt_range so hip+ankle never exceeds knee!
                k = 0.5 - 0.5 * math.cos(tau)          # 0 -> 1 -> 0
                knee_max = 1.24
                for jn in self._present("knee"):
                    lo_k, hi_k = self._range[jn]
                    base_k = self._default[jn]
                    sgn_k = -self._pitch_fwd_sign.get(jn, -1.0)
                    avail = (hi_k - base_k) if sgn_k > 0 else (base_k - lo_k)
                    if avail > 0.25:
                        knee_max = min(knee_max, avail * 0.96)
                knee_ang = knee_max * k
                hip_ang = 0.53 * knee_ang
                ankle_ang = 0.47 * knee_ang
                for side in ("left", "right"):
                    self._put_dir(pose, "hip_pitch", hip_ang, "pitch_fwd", side=side)
                    self._put_dir(pose, "knee", knee_ang, "knee_flex", side=side)
                    self._put_dir(pose, "ankle_pitch", ankle_ang, "pitch_fwd", side=side)
                    self._put_dir(pose, "shoulder_pitch", 0.62 * k, "pitch_fwd", side=side)
                    self._put_dir(pose, "elbow_pitch", 0.25 * k, "pitch_fwd", side=side)
            elif action_id == "twist":
                self._put_dir(pose, "waist_yaw", 0.55 * math.sin(tau * 1.5), "yaw_left")
                self._put_dir(pose, "shoulder_roll", 0.20, "roll_out")
                self._put_dir(pose, "head_yaw", -0.30 * math.sin(tau * 1.5), "yaw_left")
            else:
                raise KeyError(f"未知预设动作: {action_id}")
        elif robot_type == "hand":
            if action_id == "reset":
                self._curl(pose, 0.0)
                self._spread(pose, {"index": 0.06, "middle": 0.0, "ring": -0.04, "little": -0.08})
            elif action_id == "open_hand":
                self._curl(pose, 0.0)
                self._spread(pose, {"index": 0.16, "middle": 0.0, "ring": -0.10, "little": -0.20})
            elif action_id == "fist":
                self._spread(pose, {"index": 0.02, "middle": 0.0, "ring": -0.02, "little": -0.04})
                self._curl(pose, 0.88, fingers=("index", "middle", "ring", "little"))
                self._curl(pose, 0.65, fingers=("thumb",), parts=("mcp0",))
                self._curl(pose, 0.55, fingers=("thumb",), parts=("mcp1", "pip", "j1", "j2", "j3"))
            elif action_id == "peace":
                self._curl(pose, 0.88, fingers=("ring", "little"))
                self._curl(pose, 0.68, fingers=("thumb",), parts=("mcp0",))
                self._curl(pose, 0.62, fingers=("thumb",), parts=("mcp1", "pip", "j1", "j2", "j3"))
                self._curl(pose, 0.02, fingers=("index", "middle"))
                self._spread(pose, {"index": 0.28, "middle": -0.20, "ring": -0.05, "little": -0.08})
            elif action_id == "ok_sign":
                self._curl(pose, 0.62, fingers=("index",))
                self._curl(pose, 0.58, fingers=("thumb",), parts=("mcp0",))
                self._curl(pose, 0.48, fingers=("thumb",), parts=("mcp1", "pip", "j1", "j2", "j3"))
                self._curl(pose, 0.04, fingers=("middle", "ring", "little"))
                self._spread(pose, {"index": 0.05, "middle": -0.04, "ring": -0.12, "little": -0.22})
            elif action_id == "pinch":
                self._curl(pose, 0.54, fingers=("index",))
                self._curl(pose, 0.64, fingers=("thumb",), parts=("mcp0",))
                self._curl(pose, 0.42, fingers=("thumb",), parts=("mcp1", "pip", "j1", "j2", "j3"))
                self._curl(pose, 0.25, fingers=("middle", "ring", "little"))
                self._spread(pose, {"index": 0.06, "middle": -0.04, "ring": -0.10, "little": -0.16})
            elif action_id == "power_grasp":
                self._spread(pose, {"index": 0.04, "middle": 0.0, "ring": -0.03, "little": -0.06})
                self._curl(pose, 0.68, fingers=("index", "middle", "ring", "little"))
                self._curl(pose, 0.72, fingers=("thumb",), parts=("mcp0",))
                self._curl(pose, 0.45, fingers=("thumb",), parts=("mcp1", "pip", "j1", "j2", "j3"))
            elif action_id == "wave_fingers":
                self._spread(pose, {"index": 0.12, "middle": 0.0, "ring": -0.08, "little": -0.15})
                order = ("index", "middle", "ring", "little", "thumb")
                for i, finger in enumerate(order):
                    wave = 0.5 + 0.5 * math.sin(tau * 2.0 - i * 0.9)
                    self._curl(pose, 0.65 * wave, fingers=(finger,), parts=("mcp", "mcp1", "pip", "dip"))
            else:
                raise KeyError(f"未知预设动作: {action_id}")
        elif robot_type == "quadruped":
            if action_id in ("stand", "reset"):
                pose = {}
            elif action_id == "crouch":
                for side in ("left", "right"):
                    self._put(pose, "hip_pitch", 0.45, side=side)
                    self._put(pose, "knee", 0.75, side=side)
            elif action_id == "sway":
                self._put(pose, "hip_roll", 0.22 * math.sin(tau))
            elif action_id == "trot":
                swing = math.sin(tau * 2.0)
                for side, sign in (("left", 1.0), ("right", -1.0)):
                    front = [n for n in self._present("hip_pitch", side=side)
                             if self._sem[n].pair != "rear"]
                    rear = [n for n in self._present("hip_pitch", side=side)
                            if self._sem[n].pair == "rear"]
                    for name in front:
                        lo, hi = self._range[name]
                        pose[name] = _clamp(self._default[name] + 0.30 * swing * sign * self._sign(name), lo, hi)
                    for name in rear:
                        lo, hi = self._range[name]
                        pose[name] = _clamp(self._default[name] - 0.30 * swing * sign * self._sign(name), lo, hi)
                for name in self._present("knee"):
                    lo, hi = self._range[name]
                    phase_shift = 1.0 if self._sem[name].pair == "rear" else -1.0
                    flex = 0.35 * max(0.0, swing * phase_shift * (1.0 if self._sem[name].side == "left" else -1.0))
                    pose[name] = _clamp(self._default[name] + flex * self._sign(name), lo, hi)
            else:
                raise KeyError(f"未知预设动作: {action_id}")
        else:  # arm_drone
            if action_id == "reset":
                pose = {}
            elif action_id == "arm_wave":
                if self._present("shoulder_pitch"):
                    self._put(pose, "shoulder_pitch", 0.6 + 0.5 * math.sin(tau * 2.0))
                    self._put(pose, "shoulder_roll", 0.35 * math.sin(tau))
                    self._put(pose, "elbow_pitch", 0.7 + 0.35 * math.sin(tau * 2.0 + 0.6))
                    self._put(pose, "wrist_pitch", 0.35 * math.sin(tau * 3.0))
                    self._put(pose, "gripper", 0.25 + 0.25 * math.sin(tau * 4.0))
                else:
                    drop = 0.04 * math.sin(tau)
            elif action_id == "hover":
                drop = 0.05 * math.sin(tau) + 0.02
                if self._present("shoulder_pitch"):
                    self._put(pose, "shoulder_pitch", 0.15 * math.sin(tau * 0.5))
                    self._put(pose, "elbow_pitch", 0.2 + 0.1 * math.sin(tau))
            else:
                raise KeyError(f"未知预设动作: {action_id}")
        return pose, drop

    def play_action(self, action_id: str, loop: bool | None = None,
                    duration: float | None = None, speed: float | None = None) -> dict[str, Any]:
        with self.lock:
            specs = {s[0]: s for s in PRESET_SPECS.get(robot_type_of(self.model_id),
                                                       PRESET_SPECS["humanoid"])}
            if action_id not in specs:
                raise KeyError(f"当前机型不支持预设动作: {action_id}")
            _, label, dur, default_loop = specs[action_id]
            dur_val = finite_float(dur if duration is None else duration, "duration", lo=0.0, hi=60.0)
            spd_val = finite_float(1.0 if speed is None else speed, "speed", lo=SPEED_RANGE[0], hi=SPEED_RANGE[1])
            self.action = ActiveAction(
                kind="preset", action_id=action_id, label=label,
                duration=dur_val,
                loop=bool(default_loop if loop is None else loop),
                speed=spd_val,
            )
            self.motion = None
            self._target = dict(self._default)
            self._target_qvel = {}
            self.steps = 0
            self.fell = False
            self._extra_offset = 0.0
            if action_id == "reset":
                self._push_state = None
                self._perturb_state = None
                self._init_standing()
                self.data.xfrc_applied[:, :] = 0.0
                self.data.ctrl[:] = 0.0
            self._build_ground_profile()
            self._apply_action_pose(0.0)
        return {"active_action": self.action.as_dict()}

    # ------------------------------------------------------------------
    # free-form keyframes (LLM / script driven)
    # ------------------------------------------------------------------
    def _normalise_keyframes(self, keyframes: Any) -> list[dict[str, Any]]:
        """Validate a keyframe list into ``[{"duration", "joints"}...]``.

        ``joints`` keys may be real URDF joint names or the semantic aliases
        handled by :meth:`resolve_joint_names`; every value is clipped into the
        joint's own ``jnt_range`` so an over-eager plan can never explode the
        simulation.
        """
        if isinstance(keyframes, dict):
            keyframes = keyframes.get("keyframes", keyframes.get("frames"))
        if not isinstance(keyframes, (list, tuple)):
            raise ValueError("keyframes 必须是数组")
        frames: list[dict[str, Any]] = []
        for raw in keyframes:
            if not isinstance(raw, dict):
                continue
            try:
                dur = finite_float(raw.get("duration", raw.get("duration_s", 0.8)) or 0.8, "duration", lo=1e-3, hi=30.0)
            except (TypeError, ValueError):
                dur = 0.8
            joints: dict[str, float] = {}
            raw_joints = raw.get("joints") or raw.get("pose") or {}
            if isinstance(raw_joints, dict):
                for key, value in raw_joints.items():
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        amount = float(value)
                    else:
                        continue
                    for name in self.resolve_joint_names(key):
                        lo, hi = self._range[name]
                        joints[name] = _clamp(amount, lo, hi)
            frames.append({"duration": max(dur, 1e-3), "joints": joints})
        if not frames:
            raise ValueError("keyframes 不能为空")
        return frames

    def _keyframe_pose(self, frames: list[dict[str, Any]], phase: float) -> dict[str, float]:
        """Cosine-eased interpolation across the keyframe sequence.

        ``0.5 - 0.5 * cos(pi * u)`` gives zero velocity at both ends of every
        segment, which is what keeps the feet from snapping between poses.
        """
        targets = dict(self._default)
        if not frames:
            return targets
        total = sum(float(f["duration"]) for f in frames) or 1.0
        t = min(max(float(phase), 0.0), 1.0) * total
        previous = dict(self._default)
        for frame in frames:
            current = dict(self._default)
            current.update({k: v for k, v in frame["joints"].items() if k in self._range})
            duration = max(float(frame["duration"]), 1e-9)
            if t <= duration:
                u = min(max(t / duration, 0.0), 1.0)
                smoothed = 0.5 - 0.5 * math.cos(math.pi * u)
                for name, base in previous.items():
                    targets[name] = base + (current.get(name, self._default.get(name, 0.0)) - base) * smoothed
                return targets
            t -= duration
            previous = current
        return previous

    def _pose_for_phase(self, action: ActiveAction, phase: float) -> dict[str, float]:
        """Full joint-target dict of one action at ``phase``."""
        if action.kind == "keyframes":
            return self._keyframe_pose(action.keyframes, phase)
        try:
            pose, _drop = self._preset_pose(action.action_id, phase)
        except KeyError:
            return dict(self._default)
        targets = dict(self._default)
        targets.update({k: v for k, v in pose.items() if k in self._range})
        return targets

    def play_keyframes(self, keyframes: Any, label: str = "自定义动作",
                       loop: bool = False, speed: float = 1.0) -> dict[str, Any]:
        """Play an arbitrary keyframe sequence (what the LLM track emits).

        Example::

            studio.play_keyframes([
                {"duration": 0.8, "joints": {"waist_pitch": 0.6,
                                             "left_shoulder_pitch_joint": -1.4}},
                {"duration": 0.6, "joints": {"waist_pitch": 0.0}},
            ], label="鞠躬")
        """
        with self.lock:
            frames = self._normalise_keyframes(keyframes)
            total = float(sum(f["duration"] for f in frames))
            signature = "kf:" + ";".join(
                f"{f['duration']:.3f}=" + ",".join(f"{k}:{v:.4f}" for k, v in sorted(f["joints"].items()))
                for f in frames)
            spd_val = finite_float(1.0 if speed is None else speed, "speed", lo=SPEED_RANGE[0], hi=SPEED_RANGE[1])
            self.action = ActiveAction(
                kind="keyframes", action_id="keyframes", label=str(label or "自定义动作"),
                duration=max(total, 1e-3), loop=bool(loop), speed=spd_val,
                keyframes=frames, signature=signature,
            )
            self.motion = None
            self._target = dict(self._default)
            self._target_qvel = {}
            self.steps = 0
            self.fell = False
            self._extra_offset = 0.0
            self._build_ground_profile()
            self._apply_action_pose(0.0)
            self._target = self._pose_for_phase(self.action, 0.0)
            payload = {"active_action": self.action.as_dict(),
                       "keyframes": len(frames),
                       "duration": round(total, 3),
                       "joint_labels": sorted({k for f in frames for k in f["joints"]})}
        return payload

    # ------------------------------------------------------------------
    # motion library playback
    # ------------------------------------------------------------------
    def available_motions(self) -> list[dict[str, Any]]:
        from .motion_library import list_motions

        items = []
        for meta in list_motions(self.motions_dir):
            items.append({
                "motion_id": meta["motion_id"],
                "name": meta.get("name", meta["motion_id"]),
                "model_id": meta.get("model_id", ""),
                "frame_count": meta.get("frame_count", 0),
                "duration": meta.get("duration", 0.0),
                "matches_current": meta.get("model_id") == self.model_id,
            })
        return items

    def play_motion(self, motion_id: str, speed: float | None = None, loop: bool = True,
                    auto_load_model: bool = True) -> dict[str, Any]:
        from .motion_library import load_metadata, load_trajectory, motion_dir

        target = motion_dir(motion_id, self.motions_dir)
        if not (target / "metadata.json").exists():
            raise FileNotFoundError(f"未找到动作: {motion_id}")
        meta = load_metadata(target)
        data_npz = load_trajectory(target)
        qpos = np.asarray(data_npz["qpos"], dtype=float)
        model_id = str(meta.get("model_id", ""))
        timestamps = np.asarray(data_npz["timestamps"], dtype=float)
        duration = float(timestamps[-1] - timestamps[0]) if len(timestamps) else 0.0
        with self.lock:
            if auto_load_model and model_id and model_id != self.model_id and get_model_spec(model_id) is not None:
                self.load_model(model_id)
            if qpos.shape[1] not in (self.model.nq, self._robot_nq):
                raise ValueError(
                    f"动作 nq={qpos.shape[1]} 与模型 nq={self._robot_nq} 不一致，请先切换到 {model_id}"
                )
            self.motion = {
                "motion_id": str(meta.get("motion_id", motion_id)),
                "qpos": qpos,
                "qvel": np.asarray(data_npz["qvel"], dtype=float) if "qvel" in data_npz else None,
                "ctrl": np.asarray(data_npz["ctrl"], dtype=float) if "ctrl" in data_npz else None,
                "timestamps": timestamps,
                "fps": float(data_npz.get("fps", 30.0)),
                "name": str(meta.get("name", motion_id)),
                "model_id": model_id,
            }
            spd_val = finite_float(1.0 if speed is None else speed, "speed", lo=SPEED_RANGE[0], hi=SPEED_RANGE[1])
            self.action = ActiveAction(kind="motion", action_id=str(meta.get("motion_id", motion_id)),
                                       label=str(meta.get("name", motion_id)),
                                       duration=max(duration, 1e-3), loop=bool(loop),
                                       speed=spd_val)
            self.steps = 0
            self.fell = False
            self._ground_profile = []
            self._extra_offset = 0.0
            self._target_qvel = {}
            self._write_motion_frame(0.0)
            self._sample_motion_targets(0.0)
        return {"active_action": self.action.as_dict(),
                "motion": {"motion_id": self.motion["motion_id"], "name": self.motion["name"],
                           "frames": int(qpos.shape[0]), "duration": round(duration, 3),
                           "model_id": model_id}}

    def _write_motion_frame(self, local_t: float) -> None:
        if self.motion is None:
            return
        import mujoco

        qpos = self.motion["qpos"]
        ts = self.motion["timestamps"]
        t0 = float(ts[0]) if ts.size > 0 else 0.0
        idx = int(np.searchsorted(ts, t0 + local_t, side="right") - 1)
        idx = int(np.clip(idx, 0, qpos.shape[0] - 1))
        n = min(qpos.shape[1], self.data.qpos.size)
        self.data.qpos[:n] = qpos[idx, :n]
        self.data.qvel[: self._robot_nv] = 0.0
        self._maintain_balls()
        mujoco.mj_forward(self.model, self.data)

    def _sample_motion_targets(self, local_t: float) -> None:
        """Interpolate motion target ``qpos(t)`` and joint velocities for real ``pd_servo`` tracking."""
        if self.motion is None:
            return
        qpos = self.motion["qpos"]
        ts = self.motion["timestamps"]
        n_frames = qpos.shape[0]
        if n_frames <= 0:
            return
        if n_frames == 1 or ts.size <= 1:
            q_interp = qpos[0]
            qd_interp = np.zeros_like(q_interp)
        else:
            t_target = float(ts[0]) + local_t
            t_c = float(np.clip(t_target, float(ts[0]), float(ts[-1])))
            idx = int(np.searchsorted(ts, t_c, side="right") - 1)
            idx = int(np.clip(idx, 0, n_frames - 2))
            t0, t1 = float(ts[idx]), float(ts[idx + 1])
            span = max(t1 - t0, 1e-5)
            alpha = _clamp((t_c - t0) / span, 0.0, 1.0)
            q0, q1 = qpos[idx], qpos[idx + 1]
            q_interp = q0 + (q1 - q0) * alpha
            qd_interp = (q1 - q0) / span

        q_len = q_interp.shape[0]
        target_qvel: dict[str, float] = {}
        for jname, adr in self._qposadr.items():
            if adr < q_len:
                lo, hi = self._range[jname]
                self._target[jname] = _clamp(float(q_interp[adr]), lo, hi)
                target_qvel[jname] = _clamp(float(qd_interp[adr]), -12.0, 12.0)
        self._target_qvel = target_qvel

    # ------------------------------------------------------------------
    # stepping
    # ------------------------------------------------------------------
    def _base_z_offset(self) -> float:
        """Vertical offset applied to the free base this frame."""
        extra = float(getattr(self, "_extra_offset", 0.0))
        if self.action is None or self.action.kind not in ("preset", "keyframes"):
            return extra
        phase = self.action.progress
        offset = self._interp_ground(phase)
        lift = 0.0
        if self.action.kind == "preset":
            try:
                _, lift = self._preset_pose(self.action.action_id, phase)
            except KeyError:
                lift = 0.0
        return offset + float(lift) + extra

    def _interp_ground(self, phase: float) -> float:
        prof = getattr(self, "_ground_profile", None) or []
        if not prof:
            return 0.0
        if len(prof) == 1:
            return float(prof[0][1])
        phase = min(max(float(phase), 0.0), 1.0)
        step = 1.0 / (len(prof) - 1)
        idx = int(phase / step)
        idx = min(idx, len(prof) - 2)
        p0, v0 = prof[idx]
        p1, v1 = prof[idx + 1]
        span = max(p1 - p0, 1e-6)
        frac = (phase - p0) / span
        return float(v0 + (v1 - v0) * min(max(frac, 0.0), 1.0))

    def _build_ground_profile(self, samples: int = 21) -> None:
        """Measure the base height that keeps the feet on the floor, per phase.

        Doing this per rendered frame would cost a full mesh transform sweep
        (up to ~30 ms for the mesh-heavy models), so it is sampled once when an
        action starts and interpolated afterwards.
        """
        import mujoco

        self._ground_profile = []
        if self.action is None or self.action.kind not in ("preset", "keyframes") \
                or self._free_joint is None:
            return
        action = self.action
        cache_key = action.action_id if action.kind == "preset" else action.signature
        cached = self._profile_cache.get(cache_key)
        if cached:
            self._ground_profile = list(cached)
            return
        n = max(2, int(samples))
        profile: list[tuple[float, float]] = []
        try:
            for i in range(n):
                phase = i / (n - 1)
                targets = self._pose_for_phase(action, phase)
                self._write_pose_raw(targets, 0.0)
                lowest = self._lowest_surface_z()
                profile.append((phase, -lowest if np.isfinite(lowest) else 0.0))
        except KeyError:
            profile = []
        finally:
            self._write_pose_raw(self._target, self._base_z_offset())
            mujoco.mj_forward(self.model, self.data)
        self._ground_profile = profile
        if profile:
            self._profile_cache[cache_key] = list(profile)

    def _seat_on_floor_once(self) -> None:
        """Apply the current targets now, then re-seat the feet on the floor."""
        self._write_pose_raw(self._target, self._base_z_offset())
        if self._free_joint is None:
            return
        lowest = self._lowest_surface_z()
        if np.isfinite(lowest) and abs(lowest) > 5e-4:
            self._extra_offset = float(getattr(self, "_extra_offset", 0.0)) - float(lowest)
            self._write_pose_raw(self._target, self._base_z_offset())

    def _write_pose_raw(self, targets: dict[str, float], base_offset: float = 0.0) -> None:
        """Write joint targets + an upright locked base, then ``mj_forward``."""
        import mujoco

        m, d = self.model, self.data
        for name, adr in self._qposadr.items():
            d.qpos[adr] = targets.get(name, self._default.get(name, 0.0))
        if self._free_joint is not None:
            d.qpos[0:3] = self._base_ref + np.array([0.0, 0.0, float(base_offset)])
            d.qpos[3:7] = self._base_quat
            d.qvel[0:6] = 0.0
        mujoco.mj_forward(m, d)

    def _write_standing_pose(self, base_offset: float = 0.0) -> None:
        self._write_pose_raw(self._target, base_offset)
        self._lift_out_of_floor()

    def _apply_targets_kinematic(self) -> None:
        with self.lock:
            self._write_standing_pose(self._base_z_offset())

    def _lift_out_of_floor(self, tolerance: float = 0.002) -> None:
        """Push the free base up when a bent-knee pose pushes a foot underground."""
        if self._free_joint is None:
            return
        import mujoco

        m, d = self.model, self.data
        lift = 0.0
        for i in range(d.ncon):
            con = d.contact[i]
            body_a = int(m.geom_bodyid[int(con.geom1)])
            body_b = int(m.geom_bodyid[int(con.geom2)])
            if body_a != 0 and body_b != 0:
                continue  # self-collision, not the floor
            other = body_b if body_a == 0 else body_a
            if self._robot_body_ids and other not in self._robot_body_ids:
                continue  # ignore parked underground projectile balls / environment props
            if float(con.dist) < -tolerance:
                lift = max(lift, -float(con.dist))
        if lift > 0.0:
            d.qpos[2] += lift + tolerance
            mujoco.mj_forward(m, d)

    def _write_ctrl(self) -> None:
        """Compute closed-loop actuator commands for real ``mj_step`` physics.

        For free-floating bipedal humanoids, runs a real-time **Whole-Body
        Balance Controller (WBC)** combining exact MuJoCo gravity/Coriolis
        feedforward (``qfrc_bias``), dynamic heading-frame trunk attitude and
        CoM-velocity stabilization (``mj_subtreeVel``), and live Kp/Kd scaling
        across both torque and ``<position>`` actuators.
        """
        import mujoco

        m, d = self.model, self.data
        d.ctrl[:] = 0.0
        self._sync_position_actuator_gains(free_mode=False)
        kp_scale = _clamp(float(self.kp) / 120.0, 0.08, 3.5)
        kd_scale = _clamp(float(self.kd) / 8.0, 0.06, 5.0)

        fb_ankle_pitch = 0.0
        fb_hip_pitch = 0.0
        fb_ankle_roll = 0.0
        fb_hip_roll = 0.0
        use_wbc = self._wbc_ready and not self.fell and abs(float(self.gravity_z)) > 0.2
        if use_wbc:
            mujoco.mj_subtreeVel(m, d)
            R_cur = d.xmat[self._wbc_root_bid].reshape(3, 3)

            # 1) Dynamic heading frame projected onto world XY plane (tracks live root yaw)
            cur_fwd = R_cur @ self._wbc_local_fwd
            cur_fwd_xy = np.array([float(cur_fwd[0]), float(cur_fwd[1]), 0.0], dtype=float)
            fn = float(np.linalg.norm(cur_fwd_xy))
            fwd_ax = cur_fwd_xy / fn if fn > 1e-5 else self._wbc_R_head[:, 0]
            up_ax = np.array([0.0, 0.0, 1.0], dtype=float)
            left_ax = np.cross(up_ax, fwd_ax)
            ln = float(np.linalg.norm(left_ax))
            left_ax = left_ax / ln if ln > 1e-5 else self._wbc_R_head[:, 1]
            R_head = np.column_stack([fwd_ax, left_ax, up_ax])

            # Upright reference aligned to current yaw
            R_ref = R_head @ (self._wbc_R_head.T @ self._wbc_rot0)
            R_err = R_head.T @ (R_cur @ R_ref.T) @ R_head
            trunk_pitch = math.atan2(float(R_err[0, 2]), float(R_err[2, 2]))
            trunk_roll = math.atan2(-float(R_err[1, 2]), float(R_err[2, 2]))

            # 2) Transform body-local root angular velocity to world before heading projection
            dof0 = int(m.jnt_dofadr[self._free_joint]) if self._free_joint is not None else 0
            omega_body = np.asarray(d.qvel[dof0 + 3 : dof0 + 6], dtype=float)
            omega_world = R_cur @ omega_body
            ang_head = R_head.T @ omega_world
            pitch_rate, roll_rate = float(ang_head[1]), float(ang_head[0])

            # 3) Exact CoM velocity via mj_subtreeVel
            sup = 0.5 * (d.xpos[self._wbc_lfoot_bid] + d.xpos[self._wbc_rfoot_bid])
            com = np.asarray(d.subtree_com[self._wbc_root_bid], dtype=float)
            v_com = np.asarray(d.subtree_linvel[self._wbc_root_bid], dtype=float)
            self._wbc_prev_com = com.copy()

            com_err_fwd = float(np.dot(com - sup, fwd_ax)) - float(self._wbc_com_off0_head[0])
            com_vel_fwd = float(np.dot(v_com, fwd_ax))
            com_err_lat = float(np.dot(com - sup, left_ax)) - float(self._wbc_com_off0_head[1])
            com_vel_lat = float(np.dot(v_com, left_ax))

            fb_ankle_pitch = _clamp(
                -(2.4 * com_err_fwd + 0.35 * com_vel_fwd + 0.90 * trunk_pitch + 0.14 * pitch_rate),
                -0.45,
                0.45,
            )
            fb_hip_pitch = _clamp(-(0.55 * trunk_pitch + 0.10 * pitch_rate), -0.35, 0.35)
            fb_ankle_roll = _clamp(
                -(2.2 * com_err_lat + 0.30 * com_vel_lat - 0.80 * trunk_roll - 0.12 * roll_rate),
                -0.35,
                0.35,
            )
            lat_hip_k = 1.6 if not self._wbc_has_ankle_roll else 0.35
            fb_hip_roll = _clamp(
                -(lat_hip_k * com_err_lat + 0.22 * com_vel_lat + 0.60 * (-trunk_roll) + 0.10 * (-roll_rate)),
                -0.35,
                0.35,
            )

        for name, info in self._actuators.items():
            if name not in self._qposadr:
                continue
            q = float(d.qpos[self._qposadr[name]])
            qd = float(d.qvel[self._dofadr[name]])
            qd_target = float(self._target_qvel.get(name, 0.0))
            target = float(self._target.get(name, self._default.get(name, 0.0)))
            sem = self._sem.get(name)
            role = sem.role if sem is not None else ""

            kp_j = float(self.kp)
            kd_j = float(self.kd)
            if use_wbc:
                ps = self._pitch_fwd_sign.get(name, 1.0)
                rs = self._roll_left_sign.get(name, 1.0)
                if role == "hip_pitch":
                    target += ps * fb_hip_pitch
                    kp_j, kd_j = 320.0 * kp_scale, 22.0 * kd_scale
                elif role == "knee":
                    kp_j, kd_j = 360.0 * kp_scale, 24.0 * kd_scale
                elif role == "ankle_pitch":
                    target += ps * fb_ankle_pitch
                    kp_j, kd_j = 260.0 * kp_scale, 18.0 * kd_scale
                elif role == "hip_roll":
                    target += rs * fb_hip_roll
                    kp_j, kd_j = 280.0 * kp_scale, 20.0 * kd_scale
                elif role == "ankle_roll":
                    target += rs * fb_ankle_roll
                    kp_j, kd_j = 200.0 * kp_scale, 14.0 * kd_scale
                elif role == "hip_yaw":
                    kp_j, kd_j = 200.0 * kp_scale, 14.0 * kd_scale
                elif role.startswith("waist"):
                    kp_j, kd_j = 240.0 * kp_scale, 16.0 * kd_scale
                elif role.startswith("shoulder") or role.startswith("elbow"):
                    kp_j, kd_j = 80.0 * kp_scale, 6.0 * kd_scale

            lo_j, hi_j = self._range.get(name, (-3.14, 3.14))
            target = _clamp(target, lo_j, hi_j)
            if info["mode"] == "position":
                cmd = target
            else:
                ff = float(d.qfrc_bias[self._dofadr[name]]) * (0.90 if use_wbc else 0.75) * min(kp_scale, 1.0)
                cmd = ff + kp_j * (target - q) - kd_j * (qd - qd_target)
            if info["limited"]:
                cmd = _clamp(cmd, info["lo"], info["hi"])
            d.ctrl[info["index"]] = cmd

    def _advance_action(self, dt: float) -> None:
        if self.action is None:
            return
        act = self.action
        act.t += dt * max(act.speed, 1e-3)
        if self.motion is not None and act.kind == "motion":
            if act.t > act.duration:
                if act.loop:
                    act.t = math.fmod(act.t, max(act.duration, 1e-6))
                else:
                    act.t = act.duration
            return
        if act.duration > 1e-6 and act.t > act.duration:
            if act.loop:
                act.t = math.fmod(act.t, act.duration)
            else:
                act.t = act.duration

    def _apply_action_pose(self, _phase: float | None = None) -> None:
        if self.action is None:
            return
        if self.action.kind == "motion":
            self._write_motion_frame(self.action.t)
            return
        self._target = self._pose_for_phase(self.action, self.action.progress)

    def _substep(self, dt: float) -> None:
        import mujoco

        if self.control_mode == "paused":
            return
        self._advance_action(dt)
        if self.control_mode == "standing_hold":
            self.data.xfrc_applied[:, :] = 0.0
            if self.action is not None and self.action.kind == "motion" and self.motion is not None:
                self._write_motion_frame(self.action.t)
            else:
                if self.action is not None:
                    self._apply_action_pose()
                self._write_standing_pose(self._base_z_offset())
            self._maintain_balls()
        elif self.control_mode == "pd_servo":
            self._apply_active_push(dt)
            if self.action is not None and self.action.kind == "motion" and self.motion is not None:
                self._sample_motion_targets(self.action.t)
            else:
                self._target_qvel = {}
                if self.action is not None and self.action.kind in ("preset", "keyframes"):
                    self._apply_action_pose()
            self._write_ctrl()
            mujoco.mj_step(self.model, self.data)
            self._maintain_balls()
        else:  # free_physics: zero actuator torque, gravity + external pushes decide
            self._sync_position_actuator_gains(free_mode=True)
            if self.model.nu > 0:
                self.data.ctrl[:] = 0.0
            self._apply_active_push(dt)
            mujoco.mj_step(self.model, self.data)
            self._maintain_balls()
        self.steps += 1
        self._track_metrics()
        self.arena_session.step_gauntlet(self, dt)

    def _track_metrics(self) -> None:
        import mujoco

        finite = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
        runaway = False
        if finite and self._robot_nq > 0:
            q_max = float(np.max(np.abs(self.data.qpos[: self._robot_nq])))
            v_max = float(np.max(np.abs(self.data.qvel[: self._robot_nv]))) if self._robot_nv > 0 else 0.0
            runaway = (q_max > 1e4) or (v_max > 1e4)

        if not finite or runaway:
            self.last_error = "仿真状态出现 NaN/Inf，已自动保护恢复"
            self.data.xfrc_applied[:, :] = 0.0
            if self.model is not None and self.model.nu > 0:
                self.data.ctrl[:] = 0.0
            self.data.qvel[:] = 0.0
            if (
                self._last_safe_qpos is not None
                and self._last_safe_qpos.size == self.data.qpos.size
                and np.all(np.isfinite(self._last_safe_qpos))
            ):
                self.data.qpos[:] = self._last_safe_qpos
                mujoco.mj_forward(self.model, self.data)
            else:
                self._init_standing()
            self.fell = True
        else:
            self._last_safe_qpos = np.asarray(self.data.qpos, dtype=float).copy()
            z = self.current_base_z()
            if self._free_joint is not None and self.standing_base_z > 1e-6:
                upright = self._upright_z()
                # tilt is the real fall signal: crouching deliberately drops the base
                self.fell = bool(upright < 0.5 or z < 0.3 * self.standing_base_z)
            else:
                self.fell = False

        self.base_z_history.append(self.current_base_z())
        if len(self.base_z_history) > 600:
            del self.base_z_history[: len(self.base_z_history) - 600]

    def _upright_z(self) -> float:
        """World z of the base's local up axis (1 = upright, 0 = on its side)."""
        if self._free_joint is None:
            return 1.0
        q = np.asarray(self.data.qpos[3:7], dtype=float)
        w, x, y = float(q[0]), float(q[1]), float(q[2])
        return float(1.0 - 2.0 * (x * x + y * y))

    def current_base_z(self) -> float:
        if self.model is None:
            return 0.0
        if self._free_joint is None:
            return float(self.standing_base_z)
        return float(self.data.qpos[2])

    def step(self, n: int = 1) -> dict[str, Any]:
        """Advance ``n`` physics steps (one ``model.opt.timestep`` each)."""
        with self.lock:
            steps_n = max(1, int(n))
            for _ in range(steps_n):
                self._substep(self._sub_dt)
            self._camera_elapsed += steps_n * self._sub_dt
        return self.metrics()

    def advance(self, dt: float) -> dict[str, Any]:
        """Advance ``dt`` wall-clock seconds, respecting the speed multiplier."""
        with self.lock:
            n = int(round(max(dt, 1e-3) * self.speed / max(self._sub_dt, 1e-5)))
            n = max(1, min(n, 80))
            for _ in range(n):
                self._substep(self._sub_dt)
            self._camera_elapsed += float(max(dt, 1e-3))
        return self.metrics()

    def _apply_active_push(self, dt: float) -> None:
        self.data.xfrc_applied[:, :] = 0.0
        if abs(float(self.wind_n)) > 1e-4 and self.model is not None:
            wbid = self._wbc_root_bid if 0 < self._wbc_root_bid < self.model.nbody else (1 if self.model.nbody > 1 else 0)
            if wbid > 0:
                gust = 1.0 + 0.12 * math.sin(float(self.data.time) * 2.7)
                self.data.xfrc_applied[wbid, 1] += float(self.wind_n) * gust
        if self._push_state is not None:
            if self._push_state["remaining_s"] > 0.0:
                bid = int(self._push_state["body_id"])
                self.data.xfrc_applied[bid, :3] += self._push_state["force"]
                self._push_state["remaining_s"] -= float(dt)
            else:
                self._push_state = None
        if self._perturb_state is not None:
            if self._perturb_state["remaining_s"] > 0.0:
                bid = int(self._perturb_state["body_id"])
                self.data.xfrc_applied[bid, :3] += self._perturb_state["force"]
                self._perturb_state["remaining_s"] -= float(dt)
            else:
                self._perturb_state = None

    def apply_push_impulse(
        self,
        force_n: float = 80.0,
        direction_deg: float = 0.0,
        duration_s: float = 0.25,
    ) -> dict[str, Any]:
        """Apply a planar external force impulse (N) to the robot trunk/root.

        Auto-switches ``standing_hold`` -> ``pd_servo`` so the disturbance
        visibly tests real closed-loop physics balance.
        """
        with self.lock:
            if self.model is None or self.data is None:
                raise RuntimeError("仿真模型尚未加载")
            if self.control_mode in ("standing_hold", "paused"):
                self.set_mode("pd_servo")
            if self._free_joint is not None:
                body_id = int(self.model.jnt_bodyid[self._free_joint])
            else:
                body_id = 1 if self.model.nbody > 1 else 0
            f_val = finite_float(force_n, "force_n", lo=-400.0, hi=400.0)
            deg_val = finite_float(direction_deg, "direction_deg") % 360.0
            dur = finite_float(duration_s, "duration_s", lo=0.0, hi=2.0)
            rad = math.radians(deg_val)
            fx = f_val * math.cos(rad)
            fy = f_val * math.sin(rad)
            self._push_state = {
                "body_id": body_id,
                "force": [fx, fy, 0.0],
                "remaining_s": dur,
            }
            self.last_push = {
                "force_n": round(f_val, 2),
                "angle_deg": round(deg_val, 2),
                "duration_s": round(dur, 4),
                "t": safe_float(self.data.time, 0.0, 4),
            }
            if dur > 0.0:
                self.data.xfrc_applied[:, :] = 0.0
                self.data.xfrc_applied[body_id, :3] = [fx, fy, 0.0]
            self.arena_session.record_impact(abs(f_val) * dur, kind="push")
            return {"ok": True, "body_id": body_id, **self.last_push}

    def throw_ball(
        self,
        mass_kg: float = 3.0,
        speed_mps: float = 9.0,
        azimuth_deg: float = 0.0,
        elevation_deg: float = 12.0,
        target_height_m: float = 1.0,
        radius_m: float = 0.12,
    ) -> dict[str, Any]:
        """Launch a physical softball from the projectile pool toward the robot torso."""
        import mujoco

        with self.lock:
            if self.model is None or self.data is None:
                raise RuntimeError("仿真模型尚未加载")
            self._ensure_ball_pool()
            if not self._ball_joints:
                raise RuntimeError("当前场景未启用投射球池")
            if self.control_mode in ("standing_hold", "paused"):
                self.set_mode("pd_servo")

            m_kg = finite_float(mass_kg, "mass_kg", lo=0.4, hi=15.0)
            spd = finite_float(speed_mps, "speed_mps", lo=2.0, hi=24.0)
            rad_m = finite_float(radius_m, "radius_m", lo=0.06, hi=0.25)
            tgt_h = finite_float(target_height_m, "target_height_m", lo=0.15, hi=2.2)
            az_deg = finite_float(azimuth_deg, "azimuth_deg") % 360.0
            el_deg = finite_float(elevation_deg, "elevation_deg", lo=-15.0, hi=45.0)

            slot = self._next_ball_slot % len(self._ball_joints)
            self._next_ball_slot += 1
            binfo = self._ball_joints[slot]
            bid = int(binfo["body_id"])
            gid = int(binfo["geom_id"])
            qadr = int(binfo["qpos_adr"])
            dadr = int(binfo["dof_adr"])

            # Live mass, inertia, and radius update
            self.model.body_mass[bid] = m_kg
            inertia = 0.4 * m_kg * (rad_m ** 2)
            self.model.body_inertia[bid, :] = (inertia, inertia, inertia)
            mujoco.mj_setConst(self.model, self.data)
            if gid >= 0:
                self.model.geom_size[gid, 0] = rad_m
                self.model.geom_rbound[gid] = rad_m

            root_bid = self._wbc_root_bid if 0 < self._wbc_root_bid < self.model.nbody else (1 if self.model.nbody > 1 else 0)
            root_pos = np.asarray(self.data.xpos[root_bid], dtype=float)
            target_pos = np.array([float(root_pos[0]), float(root_pos[1]), tgt_h], dtype=float)

            dist = 1.65
            az_rad = math.radians(az_deg)
            el_rad = math.radians(el_deg)
            spawn_pos = np.array(
                [
                    target_pos[0] + dist * math.cos(az_rad),
                    target_pos[1] + dist * math.sin(az_rad),
                    max(0.25, tgt_h - 0.12 + 0.18 * math.sin(el_rad)),
                ],
                dtype=float,
            )
            horiz_speed = max(spd * math.cos(el_rad), 2.5)
            t_flight = _clamp(dist / horiz_speed, 0.12, 1.2)
            gx, gy, gz = (float(self.model.opt.gravity[0]), float(self.model.opt.gravity[1]), float(self.model.opt.gravity[2]))
            vx = (target_pos[0] - spawn_pos[0] - 0.5 * gx * t_flight * t_flight) / t_flight
            vy = (target_pos[1] - spawn_pos[1] - 0.5 * gy * t_flight * t_flight) / t_flight
            vz = (target_pos[2] - spawn_pos[2] - 0.5 * gz * t_flight * t_flight) / t_flight

            self.data.qpos[qadr : qadr + 3] = spawn_pos
            self.data.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
            self.data.qvel[dadr : dadr + 3] = (vx, vy, vz)
            self.data.qvel[dadr + 3 : dadr + 6] = (0.0, 0.0, 0.0)
            self._active_balls[slot] = float(self.data.time)
            mujoco.mj_forward(self.model, self.data)
            self.arena_session.record_impact(m_kg * spd, kind="ball")

            return {
                "ok": True,
                "ball_id": slot,
                "ball_name": binfo["name"],
                "mass_kg": round(m_kg, 2),
                "speed_mps": round(spd, 2),
                "radius_m": round(rad_m, 3),
                "azimuth_deg": round(az_deg, 1),
                "elevation_deg": round(el_deg, 1),
                "spawn_pos": [round(float(v), 3) for v in spawn_pos],
                "velocity": [round(float(v), 3) for v in (vx, vy, vz)],
                "target_pos": [round(float(v), 3) for v in target_pos],
                "control_mode": self.control_mode,
                "scene_epoch": int(self._scene_epoch),
            }

    def clear_balls(self) -> dict[str, Any]:
        """Park all projectile balls underground and zero their velocities."""
        import mujoco

        with self.lock:
            self._park_balls()
            if self.model is not None and self.data is not None:
                mujoco.mj_forward(self.model, self.data)
            return {"ok": True, "active_balls": 0}

    def step_once(self, steps: int = 1) -> dict[str, Any]:
        """Advance ``steps`` physics substeps even while ``control_mode == 'paused'``."""
        with self.lock:
            count = int(_clamp(float(steps), 1.0, 20.0))
            was_paused = self.control_mode == "paused"
            if was_paused:
                self.control_mode = self._last_active_mode if self._last_active_mode != "paused" else "pd_servo"
            try:
                for _ in range(count):
                    self._substep(self._sub_dt)
                self._camera_elapsed += count * self._sub_dt
            finally:
                if was_paused:
                    self.control_mode = "paused"
            return {
                "ok": True,
                "steps_advanced": count,
                "control_mode": self.control_mode,
                "metrics": self.metrics(),
                "telemetry": self.telemetry(),
            }

    def focus_camera_on_body(self, body_name: str) -> dict[str, Any]:
        """Focus the viewport camera lookat and zoom smoothly onto ``body_name``."""
        import mujoco

        with self.lock:
            bname = str(body_name or "").strip()
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname) if bname else -1
            if bid <= 0:
                raise KeyError(f"未找到刚体: {bname}")
            mujoco.mj_forward(self.model, self.data)
            if self._view_bounds is None:
                self._view_bounds = self._movable_bounds()
            center, _radius = self._view_bounds
            bpos = np.asarray(self.data.xpos[bid], dtype=float)
            robot_type = robot_type_of(self.model_id)
            base_dist = float(DEFAULT_DISTANCE_BY_TYPE.get(robot_type, 2.9))
            self.set_camera(
                pan=[_clamp(float(bpos[0] - center[0]), -3.0, 3.0), _clamp(float(bpos[1] - center[1]), -3.0, 3.0)],
                distance_scale=_clamp(base_dist * 0.62, 0.75, 4.5),
            )
            self.selected_body = self._describe_body(bid, hit_pos=bpos)
            return {
                "ok": True,
                "body_id": int(bid),
                "body_name": bname,
                "body_pos": [round(float(v), 4) for v in bpos],
                "camera": self.camera_dict(),
                "selected_body": self.selected_body,
            }

    def start_gauntlet(self, difficulty: str = "normal") -> dict[str, Any]:
        """Start escalating push + softball survival waves in real physics mode."""
        with self.lock:
            if self.control_mode == "standing_hold" or self.control_mode == "paused":
                self.set_mode("pd_servo")
            if self.fell:
                self.reset()
                self.set_mode("pd_servo")
            if robot_type_of(self.model_id) != "hand":
                self._ensure_ball_pool()
            score = self.arena_session.start_gauntlet(difficulty=difficulty)
            return {"ok": True, "control_mode": self.control_mode, "scene_epoch": int(self._scene_epoch), **score}

    def stop_gauntlet(self) -> dict[str, Any]:
        with self.lock:
            score = self.arena_session.stop_gauntlet(reason="stopped")
            return {"ok": True, **score}

    def gauntlet_status(self) -> dict[str, Any]:
        with self.lock:
            return {"ok": True, **self.arena_session.get_scorecard()}

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self.action = None
            self.motion = None
            self._target_qvel = {}
            self._ground_profile = []
            self._extra_offset = 0.0
            self._push_state = None
            self.last_push = None
            self._perturb_state = None
            self.arena_session.reset_stats()
            if self.data is not None:
                self.data.xfrc_applied[:, :] = 0.0
                if self.model is not None and self.model.nu > 0:
                    self.data.ctrl[:] = 0.0
            self._init_standing()
            self._wbc_prev_com = None
            self.fell = False
            self.steps = 0
        return self.metrics()

    # ------------------------------------------------------------------
    # camera
    # ------------------------------------------------------------------
    def refresh_framing(self) -> None:
        """Recompute the orbit target from the current pose."""
        with self.lock:
            self._view_bounds = None

    def reset_camera(self) -> dict[str, Any]:
        robot_type = robot_type_of(self.model_id)
        with self.lock:
            self._view_bounds = None
            self.camera = {
                "azimuth": DEFAULT_AZIMUTH_BY_TYPE.get(robot_type, 210.0),
                "elevation": DEFAULT_ELEVATION_BY_TYPE.get(robot_type, -8.0),
                "distance_scale": DEFAULT_DISTANCE_BY_TYPE.get(robot_type, 2.9),
                "pan": [0.0, 0.0],
            }
        return dict(self.camera)

    def set_camera(self, azimuth: float | None = None, elevation: float | None = None,
                   distance_scale: float | None = None, pan: Iterable[float] | None = None,
                   delta_azimuth: float | None = None, delta_elevation: float | None = None,
                   delta_zoom: float | None = None, delta_pan: Iterable[float] | None = None,
                   reset: bool = False) -> dict[str, Any]:
        with self.lock:
            if reset:
                return self.reset_camera()
            cam = self.camera
            if azimuth is not None:
                cam["azimuth"] = finite_float(azimuth, "azimuth")
            if elevation is not None:
                cam["elevation"] = finite_float(elevation, "elevation", lo=-89.0, hi=89.0)
            if distance_scale is not None:
                cam["distance_scale"] = finite_float(distance_scale, "distance_scale", lo=0.4, hi=6.0)
            if pan is not None:
                values = [finite_float(v, "pan", lo=-5.0, hi=5.0) for v in list(pan)[:2]]
                while len(values) < 2:
                    values.append(0.0)
                cam["pan"] = values
            if delta_pan is not None:
                dp = [finite_float(v, "delta_pan", lo=-5.0, hi=5.0) for v in list(delta_pan)[:2]]
                while len(dp) < 2:
                    dp.append(0.0)
                _, _, right_ax, up_ax, dist = self._camera_basis()
                scale = max(dist * 0.65, 0.2)
                shift = right_ax * (-dp[0] * scale) + up_ax * (dp[1] * scale)
                cur_pan = cam.get("pan") or [0.0, 0.0]
                cam["pan"] = [
                    _clamp(float(cur_pan[0]) + float(shift[0]), -3.0, 3.0),
                    _clamp(float(cur_pan[1]) + float(shift[1]), -3.0, 3.0),
                ]
            if delta_azimuth is not None:
                cam["azimuth"] = float(cam["azimuth"]) + finite_float(delta_azimuth, "delta_azimuth")
            if delta_elevation is not None:
                cam["elevation"] = _clamp(
                    float(cam["elevation"]) + finite_float(delta_elevation, "delta_elevation"), -89.0, 89.0
                )
            if delta_zoom is not None:
                dz = finite_float(delta_zoom, "delta_zoom", lo=0.1, hi=10.0)
                cam["distance_scale"] = _clamp(float(cam["distance_scale"]) * dz, 0.4, 6.0)
            cam["azimuth"] = float(cam["azimuth"]) % 360.0
            cam["elevation"] = _clamp(float(cam["elevation"]), -89.0, 89.0)
        return self.camera_dict()

    def _robot_front_azimuth(self) -> float:
        """Compute MuJoCo camera azimuth facing the robot's front."""
        robot_type = robot_type_of(self.model_id)
        if robot_type == "hand":
            return float(DEFAULT_AZIMUTH_BY_TYPE.get("hand", 152.0))
        try:
            from studio.retarget.ik_solver import DifferentialIKSolver, IKConfig
            from studio.retarget.smplx_importer import _robot_heading_matrix

            solver = DifferentialIKSolver(
                self.model, IKConfig(backend="dls_ik", max_iters=1, ground_align=False)
            )
            R_head, _ = _robot_heading_matrix(self.model, solver)
            fwd = R_head[:, 0]
            return float(math.degrees(math.atan2(-float(fwd[1]), -float(fwd[0]))) % 360.0)
        except Exception:
            return float(DEFAULT_AZIMUTH_BY_TYPE.get(robot_type, 210.0))

    def set_camera_preset(self, preset: str) -> dict[str, Any]:
        """Snap viewport camera to a named ergonomic view (front/hero/side/back/top)."""
        key = str(preset or "hero").strip().lower()
        robot_type = robot_type_of(self.model_id)
        base_dist = float(DEFAULT_DISTANCE_BY_TYPE.get(robot_type, 2.9))
        front_az = self._robot_front_azimuth()
        if key == "front":
            return self.set_camera(azimuth=front_az, elevation=-8.0, distance_scale=base_dist, pan=[0.0, 0.0])
        if key == "side":
            return self.set_camera(azimuth=(front_az - 90.0) % 360.0, elevation=-8.0, distance_scale=base_dist, pan=[0.0, 0.0])
        if key == "back":
            return self.set_camera(azimuth=(front_az + 180.0) % 360.0, elevation=-10.0, distance_scale=base_dist, pan=[0.0, 0.0])
        if key == "top":
            return self.set_camera(azimuth=front_az, elevation=-78.0, distance_scale=base_dist * 1.15, pan=[0.0, 0.0])
        if key == "reset":
            return self.reset_camera()
        # hero 3/4 view
        return self.set_camera(
            azimuth=(front_az - 26.0) % 360.0,
            elevation=-12.0 if robot_type != "hand" else -18.0,
            distance_scale=base_dist,
            pan=[0.0, 0.0],
        )

    def _camera_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Return ``(cam_pos, forward, right, up, distance)`` for the active camera."""
        if self._last_cam_tuple is not None:
            lookat, az_deg, el_deg, dist = self._last_cam_tuple
        else:
            if self._view_bounds is None:
                self._view_bounds = self._movable_bounds()
            center, radius = self._view_bounds
            pan = self.camera.get("pan") or [0.0, 0.0]
            lookat = np.asarray(center, dtype=float) + np.array([float(pan[0]), float(pan[1]), 0.0], dtype=float)
            az_deg = float(self.camera.get("azimuth", 210.0))
            el_deg = float(self.camera.get("elevation", -8.0))
            dist = max(float(radius) * float(self.camera.get("distance_scale", 2.9)), 0.05)
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(fwd, world_up)
        rn = float(np.linalg.norm(right))
        if rn < 1e-5:
            right = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            right /= rn
        up = np.cross(right, fwd)
        up /= max(float(np.linalg.norm(up)), 1e-9)
        cam_pos = np.asarray(lookat, dtype=float) - fwd * float(dist)
        return cam_pos, fwd, right, up, float(dist)

    def set_overlays(self, **kwargs: Any) -> dict[str, bool]:
        """Toggle MuJoCo physics overlays (contact forces, CoM, joint axes, collision hulls)."""
        with self.lock:
            for key in ("contact_points", "contact_forces", "com", "joint_axes", "collision_hulls"):
                if key in kwargs and kwargs[key] is not None:
                    self.overlays[key] = bool(kwargs[key])
            return dict(self.overlays)

    def _describe_body(self, body_id: int, geom_id: int = -1, hit_pos: np.ndarray | None = None) -> dict[str, Any]:
        import mujoco

        bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        gname = (
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if geom_id >= 0
            else ""
        ) or ""
        joints: list[str] = []
        for j in range(self.model.njnt):
            if int(self.model.jnt_bodyid[j]) == body_id:
                jn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
                if jn:
                    joints.append(jn)
        pos = hit_pos if hit_pos is not None else np.asarray(self.data.xpos[body_id], dtype=float)
        return {
            "hit": True,
            "body_id": int(body_id),
            "body_name": bname,
            "geom_name": gname,
            "mass": round(float(self.model.body_mass[body_id]), 3),
            "pos": [round(float(v), 4) for v in pos],
            "joints": joints,
        }

    def pick_body(self, relx: float, rely: float) -> dict[str, Any]:
        """Raycast from normalized viewport coords ``(relx, rely)`` in ``[0, 1]`` to pick a robot body."""
        import mujoco

        with self.lock:
            mujoco.mj_forward(self.model, self.data)
            cam_pos, fwd, right, up, _ = self._camera_basis()
            rx = finite_float(relx, "relx", lo=0.0, hi=1.0)
            ry = finite_float(rely, "rely", lo=0.0, hi=1.0)
            fovy = float(self.model.vis.global_.fovy or 45.0)
            aspect = float(self.width) / max(float(self.height), 1.0)
            tan_half = math.tan(math.radians(fovy) * 0.5)
            ndc_x = 2.0 * rx - 1.0
            ndc_y = 1.0 - 2.0 * ry
            ray_dir = fwd + ndc_x * aspect * tan_half * right + ndc_y * tan_half * up
            ray_dir /= max(float(np.linalg.norm(ray_dir)), 1e-9)

            geomid = np.array([-1], dtype=np.int32)
            geomgroup = np.ones(6, dtype=np.uint8)
            dist = float(
                mujoco.mj_ray(
                    self.model,
                    self.data,
                    cam_pos,
                    ray_dir,
                    geomgroup,
                    0,  # flg_static=0 ignores floor plane and static scenery
                    0,  # bodyexclude=0 (world)
                    geomid,
                )
            )
            if dist >= 0.0 and int(geomid[0]) >= 0:
                gid = int(geomid[0])
                bid = int(self.model.geom_bodyid[gid])
                if bid > 0:
                    info = self._describe_body(bid, gid, cam_pos + ray_dir * dist)
                    self.selected_body = info
                    return dict(info)

            # Soft angular fallback to nearest movable robot body (ignoring parked props)
            best_bid = -1
            best_ang = 0.14  # ~8 deg cone
            for b in self._robot_body_ids:
                v = np.asarray(self.data.xpos[b], dtype=float) - cam_pos
                nrm = float(np.linalg.norm(v))
                if nrm < 1e-4:
                    continue
                cos_a = _clamp(float(np.dot(v / nrm, ray_dir)), -1.0, 1.0)
                ang = math.acos(cos_a)
                if ang < best_ang:
                    best_ang = ang
                    best_bid = b
            if best_bid > 0:
                info = self._describe_body(best_bid)
                self.selected_body = info
                return dict(info)

            self.selected_body = None
            return {"hit": False, "body_id": -1, "body_name": "", "geom_name": "", "mass": 0.0, "pos": [0.0, 0.0, 0.0], "joints": []}

    def drag_perturb(
        self,
        *,
        body_id: int | None = None,
        body_name: str | None = None,
        dx: float = 0.0,
        dy: float = 0.0,
        strength: float = 220.0,
        clear: bool = False,
    ) -> dict[str, Any]:
        """Apply continuous camera-plane physical drag force to a selected robot body."""
        import mujoco

        with self.lock:
            if clear:
                self._perturb_state = None
                if self.data is not None:
                    self.data.xfrc_applied[:, :] = 0.0
                return {"ok": True, "active": False}
            bid: int | None = None
            if body_name:
                found = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, str(body_name))
                if found > 0:
                    bid = int(found)
            if bid is None and body_id is not None and 0 < int(body_id) < self.model.nbody:
                bid = int(body_id)
            if bid is None and self.selected_body and self.selected_body.get("body_id", -1) > 0:
                bid = int(self.selected_body["body_id"])
            if bid is None:
                bid = int(self.model.jnt_bodyid[self._free_joint]) if self._free_joint is not None else (1 if self.model.nbody > 1 else 0)
            if bid <= 0:
                return {"ok": False, "error": "无可施加外力的刚体"}
            if self.control_mode == "standing_hold":
                self.set_mode("pd_servo")
            dx_val = finite_float(dx, "dx", lo=-10.0, hi=10.0)
            dy_val = finite_float(dy, "dy", lo=-10.0, hi=10.0)
            str_val = finite_float(strength, "strength", lo=0.0, hi=600.0)
            _, _, right, up, _ = self._camera_basis()
            # Scale normalized screen delta (or pixel delta normalized by viewport) into Newtons
            f_vec = (dx_val * right - dy_val * up) * str_val
            f_norm = float(np.linalg.norm(f_vec))
            if not math.isfinite(f_norm):
                f_vec = np.zeros(3, dtype=float)
            elif f_norm > 420.0:
                f_vec = f_vec * (420.0 / f_norm)
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            self._perturb_state = {
                "body_id": bid,
                "body_name": bname,
                "force": f_vec.tolist(),
                "remaining_s": 0.28,
            }
            self.data.xfrc_applied[bid, :3] = f_vec
            return {
                "ok": True,
                "active": True,
                "body_id": bid,
                "body_name": bname,
                "force_xyz": [round(float(v), 2) for v in f_vec],
                "force_n": round(float(np.linalg.norm(f_vec)), 2),
                "control_mode": self.control_mode,
            }

    def drag_ik_target(
        self,
        *,
        body_name: str | None = None,
        dx: float = 0.0,
        dy: float = 0.0,
        target_pos: Iterable[float] | None = None,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Solve live Mink/DLS differential IK to drag an end-effector body in 3D."""
        import mujoco

        from studio.retarget.ik_solver import DifferentialIKSolver, IKConfig

        with self.lock:
            if reset:
                self._ik_solver = None
                return {"ok": True, "reset": True}
            if self._ik_solver is None or getattr(self._ik_solver, "model", None) is not self.model:
                self._ik_solver = DifferentialIKSolver(
                    self.model,
                    IKConfig(backend="mink", max_iters=8, ground_align=False, posture_cost=0.06),
                )
            bname = str(body_name or "").strip()
            if not bname and self.selected_body and self.selected_body.get("body_name"):
                bname = str(self.selected_body["body_name"])
            if not bname:
                # Default to right or left wrist if available, else last body
                for cand in ("right_wrist", "left_wrist"):
                    if cand in self._ik_solver.body_map:
                        bname = self._ik_solver.body_map[cand]
                        break
            if not bname and self.model.nbody > 1:
                bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.nbody - 1) or ""
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname) if bname else -1
            if bid <= 0:
                raise KeyError(f"未找到可拖拽刚体: {bname}")

            mujoco.mj_forward(self.model, self.data)
            cur_pos = np.asarray(self.data.xpos[bid], dtype=float).copy()
            if target_pos is not None:
                raw_tp = list(target_pos)
                if len(raw_tp) < 3:
                    raise ValueError("target_pos 必须包含 3 个坐标 [x, y, z]")
                goal = np.asarray([finite_float(v, "target_pos", lo=-10.0, hi=10.0) for v in raw_tp[:3]], dtype=float)
            else:
                dx_val = finite_float(dx, "dx", lo=-5.0, hi=5.0)
                dy_val = finite_float(dy, "dy", lo=-5.0, hi=5.0)
                _, _, right, up, dist = self._camera_basis()
                scale = max(dist * 0.85, 0.18)
                goal = cur_pos + (dx_val * right - dy_val * up) * scale

            q_new, err = self._ik_solver.solve_body_target(
                self.data.qpos, bname, goal, lock_base=True, iters=8
            )
            # Cancel competing scripted actions/motions and commit IK targets
            self.action = None
            self.motion = None
            for jname, adr in self._qposadr.items():
                lo, hi = self._range[jname]
                self._target[jname] = _clamp(float(q_new[adr]), lo, hi)
            if self.control_mode in ("standing_hold", "paused"):
                self.data.qpos[: self._robot_nq] = q_new[: self._robot_nq]
                self.data.qvel[: self._robot_nv] = 0.0
                mujoco.mj_forward(self.model, self.data)
            achieved = np.asarray(self.data.xpos[bid], dtype=float)
            self.selected_body = self._describe_body(bid, hit_pos=achieved)
            return {
                "ok": True,
                "body_id": int(bid),
                "body_name": bname,
                "ik_backend": self._ik_solver.backend,
                "target_pos": [round(float(v), 4) for v in goal],
                "achieved_pos": [round(float(v), 4) for v in achieved],
                "error_cm": round(float(err) * 100.0, 2),
                "joint_values": self.joint_values(),
            }

    def export_episode(
        self,
        *,
        fmt: str = "npz",
        duration_sec: float = 2.5,
        fps: float = 30.0,
        exports_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Record a short research trajectory episode to ``.npz`` (LeRobot-ready) or ``.csv``."""
        import csv
        import json

        from studio.core.config import EXPORTS_DIR, ensure_dir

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

        with self.lock:
            joint_names = list(self._qposadr.keys())
            qpos_indices = [self._qposadr[n] for n in joint_names]
            model_id = self.model_id
            mode = self.control_mode
            for i in range(n_frames):
                if i > 0:
                    self.advance(step_dt)
                qpos_list.append(np.asarray(self.data.qpos, dtype=np.float64).copy())
                qvel_list.append(np.asarray(self.data.qvel, dtype=np.float64).copy())
                ctrl_list.append(np.asarray(self.data.ctrl, dtype=np.float64).copy() if self.model.nu else np.zeros(0))
                xpos_list.append(np.asarray(self.data.xpos, dtype=np.float64).copy())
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

    def camera_dict(self) -> dict[str, Any]:
        cam = self.camera
        return {
            "azimuth": safe_float(cam["azimuth"], 125.0, 2),
            "elevation": safe_float(cam["elevation"], -14.0, 2),
            "distance_scale": safe_float(cam["distance_scale"], 2.9, 3),
            "pan": [safe_float(v, 0.0, 3) for v in cam["pan"]],
        }

    # ------------------------------------------------------------------
    # studio look / visual preset & camera mode
    # ------------------------------------------------------------------
    def visual_dict(self) -> dict[str, Any]:
        with self.lock:
            return self.look.as_dict()

    def set_visual(
        self,
        *,
        visual_preset: str | None = None,
        material_override: bool | None = None,
        color_scheme: str | None = None,
        camera_mode: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            prev_cam_mode = self.look.camera_mode
            prev_mat_sig = (self.look.visual_preset, self.look.material_override, self.look.color_scheme)
            self.look.update(
                visual_preset=visual_preset,
                material_override=material_override,
                color_scheme=color_scheme,
                camera_mode=camera_mode,
            )
            if self.look.camera_mode != prev_cam_mode:
                self._camera_elapsed = 0.0
                self._tracking_lookat = None
            if self.model is not None:
                # Never upload GL textures from non-GL HTTP threads; GL loop invalidates via _look_epoch
                apply_model_look(self.model, self.look, renderer=None)
                if self._renderer is not None:
                    self._renderer._applied_look_key = None
            self._look_epoch += 1
            if (self.look.visual_preset, self.look.material_override, self.look.color_scheme) != prev_mat_sig:
                self._scene_epoch += 1
            return self.look.as_dict()

    def telemetry(self) -> dict[str, Any]:
        """Real-time physics telemetry: per-foot GRF, CoP, CoM margin, slip, friction cone, tilt, collisions."""
        import mujoco

        with self.lock:
            m, d = self.model, self.data
            if m is None or d is None:
                return {}
            root_bid = self._wbc_root_bid if 0 < self._wbc_root_bid < m.nbody else (1 if m.nbody > 1 else 0)
            com = np.asarray(d.subtree_com[root_bid], dtype=float)
            upright = float(self._upright_z())
            tilt_deg = math.degrees(math.acos(_clamp(upright, -1.0, 1.0)))

            left_grf = 0.0
            right_grf = 0.0
            total_grf = 0.0
            cop_num = np.zeros(2, dtype=float)
            cop_den = 0.0
            self_col = 0
            max_fric_util = 0.0
            foot_contact_bids: set[int] = set()

            plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
            cf = np.zeros(6, dtype=np.float64)
            mu_eff = max(float(self.friction_mu), 0.02)

            for i in range(int(d.ncon)):
                con = d.contact[i]
                g1, g2 = int(con.geom1), int(con.geom2)
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                if b1 in self._robot_body_ids and b2 in self._robot_body_ids:
                    self_col += 1
                    continue
                is_floor_1 = b1 == 0 or int(m.geom_type[g1]) == plane_t or b1 == self._ramp_body_id
                is_floor_2 = b2 == 0 or int(m.geom_type[g2]) == plane_t or b2 == self._ramp_body_id
                if not (is_floor_1 or is_floor_2):
                    continue
                other_b = b2 if is_floor_1 else b1
                if other_b not in self._robot_body_ids:
                    continue
                mujoco.mj_contactForce(m, d, i, cf)
                fn = float(max(0.0, cf[0]))
                ft = float(math.hypot(float(cf[1]), float(cf[2])))
                total_grf += fn
                if fn > 1e-2:
                    cop_num += np.asarray(con.pos[:2], dtype=float) * fn
                    cop_den += fn
                    max_fric_util = max(max_fric_util, ft / max(mu_eff * fn, 1e-3))
                    foot_contact_bids.add(other_b)
                bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b) or "").lower()
                if any(tok in bname for tok in ("left", "l_foot", "lfoot", "fl_", "rl_")):
                    left_grf += fn
                elif any(tok in bname for tok in ("right", "r_foot", "rfoot", "fr_", "rr_")):
                    right_grf += fn

            cop_xyz: list[float] | None = (
                [round(float(cop_num[0] / cop_den), 4), round(float(cop_num[1] / cop_den), 4), 0.0]
                if cop_den > 1e-2
                else None
            )

            # Foot slip speed (m/s) among bodies currently touching the floor
            foot_slip = 0.0
            vel6 = np.zeros(6, dtype=np.float64)
            for fbid in foot_contact_bids:
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, fbid, vel6, 0)
                slip_xy = float(math.hypot(float(vel6[3]), float(vel6[4])))
                if slip_xy > foot_slip:
                    foot_slip = slip_xy

            # CoM stability margin (cm) relative to bipedal foot support segment + foot half-length
            com_xy = com[:2]
            if self._wbc_lfoot_bid >= 0 and self._wbc_rfoot_bid >= 0:
                p_l = np.asarray(d.xpos[self._wbc_lfoot_bid][:2], dtype=float)
                p_r = np.asarray(d.xpos[self._wbc_rfoot_bid][:2], dtype=float)
                seg = p_r - p_l
                seg_len2 = float(np.dot(seg, seg))
                if seg_len2 > 1e-6:
                    proj = _clamp(float(np.dot(com_xy - p_l, seg) / seg_len2), 0.0, 1.0)
                    closest = p_l + proj * seg
                else:
                    closest = 0.5 * (p_l + p_r)
                dist_m = float(np.linalg.norm(com_xy - closest))
                com_margin_cm = (0.11 - dist_m) * 100.0
            elif cop_xyz is not None:
                dist_m = float(np.linalg.norm(com_xy - np.asarray(cop_xyz[:2], dtype=float)))
                com_margin_cm = (0.12 - dist_m) * 100.0
            else:
                com_margin_cm = 0.0

            peak_torque = (
                safe_float(np.max(np.abs(d.actuator_force)), 0.0, 2)
                if (m.nu > 0 and d.actuator_force.size > 0)
                else 0.0
            )
            return {
                "left_grf_n": safe_float(left_grf, 0.0, 2),
                "right_grf_n": safe_float(right_grf, 0.0, 2),
                "total_grf_n": safe_float(total_grf, 0.0, 2),
                "cop_xyz": [safe_float(v, 0.0, 4) for v in cop_xyz] if cop_xyz is not None else None,
                "com_xyz": [safe_float(v, 0.0, 4) for v in com],
                "com_margin_cm": safe_float(com_margin_cm, 0.0, 2),
                "foot_slip_mps": safe_float(foot_slip, 0.0, 4),
                "friction_utilization": safe_float(_clamp(max_fric_util, 0.0, 2.0), 0.0, 3),
                "tilt_deg": safe_float(tilt_deg, 0.0, 2),
                "self_collision_count": int(self_col),
                "peak_torque_nm": peak_torque,
                "base_z": safe_float(self.current_base_z(), 0.0, 4),
                "fell": bool(self.fell),
                "upright_z": safe_float(upright, 1.0, 4),
                "contacts_count": int(d.ncon),
                "environment": self.get_environment(),
                "arena_stats": self.arena_session.get_scorecard(),
            }

    # ------------------------------------------------------------------
    # reporting / rendering
    # ------------------------------------------------------------------
    def metrics(self) -> dict[str, Any]:
        finite = bool(self.model is not None and np.all(np.isfinite(self.data.qpos))
                      and np.all(np.isfinite(self.data.qvel)))
        com_bid = 1 if (self.model is not None and self.model.nbody > 1) else 0
        com_xyz = (
            [safe_float(v, 0.0, 3) for v in self.data.subtree_com[com_bid]]
            if self.data is not None and self.model is not None
            else [0.0, 0.0, 0.0]
        )
        peak_torque = (
            safe_float(np.max(np.abs(self.data.actuator_force)), 0.0, 2)
            if (self.model is not None and self.model.nu > 0 and self.data is not None)
            else 0.0
        )
        return {
            "base_z": safe_float(self.current_base_z(), 0.0, 4),
            "fell": bool(self.fell),
            "finite": finite,
            "steps": int(self.steps),
            "contacts_count": int(self.data.ncon) if self.data is not None else 0,
            "com_xyz": com_xyz,
            "peak_torque_nm": peak_torque,
            "active_action": self.action.as_dict() if self.action else None,
            "control_mode": self.control_mode,
            "model_id": self.model_id,
            "error": self.last_error,
        }

    def joint_values(self) -> dict[str, float]:
        with self.lock:
            return {name: safe_float(self.data.qpos[adr], 0.0, 5) for name, adr in self._qposadr.items()}

    def state(self, light: bool = False) -> dict[str, Any]:
        """Everything the console needs to render one panel of controls."""
        spec = get_model_spec(self.model_id)
        with self.lock:
            base: dict[str, Any] = {
                "model_id": self.model_id,
                "model_name": getattr(spec, "name", self.model_id),
                "vendor": getattr(spec, "vendor", ""),
                "model_path": getattr(spec, "rel_path", ""),
                "robot_type": robot_type_of(self.model_id),
                "robot_type_label": ROBOT_TYPE_LABELS.get(robot_type_of(self.model_id), ""),
                "using_builtin_fallback": bool(self.using_builtin_fallback),
                "requested_model_id": self.requested_model_id,
                "fallback_reason": self.fallback_reason,
                "builtin_model_id": BUILTIN_SANDBOX_MODEL_ID,
                "control_mode": self.control_mode,
                "control_mode_label": CONTROL_MODE_LABELS.get(self.control_mode, self.control_mode),
                "control_modes": [{"id": m, "label": CONTROL_MODE_LABELS[m]} for m in CONTROL_MODES],
                "params": self.params(),
                "environment": self.get_environment(),
                "scene_epoch": int(self._scene_epoch),
                "camera": self.camera_dict(),
                "metrics": self.metrics(),
                "active_action": self.action.as_dict() if self.action else None,
                "nq": int(self.model.nq), "nu": int(self.model.nu), "nbody": int(self.model.nbody),
                "has_free_joint": self._free_joint is not None,
                "supports_keyframes": True,
                "standing_base_z": round(self.standing_base_z, 4),
                "model_count": len(MODELS),
                "default_model_id": DEFAULT_MODEL_ID,
                "visual": self.visual_dict(),
                "overlays": dict(self.overlays),
                "selected_body": self.selected_body,
                "recording": bool(self.recording),
            }
            if light:
                return base
            base.update({
                "presets": self.get_presets(),
                "joint_groups": self.get_joint_groups(),
                "joints": self.joint_list(),
                "motions": self.available_motions(),
                "joint_values": self.joint_values(),
            })
            return base

    def _movable_bounds(self) -> tuple[np.ndarray, float]:
        """Framing box of the *articulated* part of the scene.

        ``scene_bounds`` frames every geom, so a fixed welding pedestal or the
        ManiSkill table next to a Shadow/LEAP hand would shrink the robot to a
        corner. Bodies that carry joints (the robot itself) are what the user
        wants to look at; falls back to the generic bounds when a model has no
        articulated geoms at all.
        """
        import mujoco

        m, d = self.model, self.data
        pts: list[np.ndarray] = []
        for g in range(m.ngeom):
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            body = int(m.geom_bodyid[g])
            if body <= 0 or body not in self._robot_body_ids or int(m.body_dofnum[body]) == 0:
                continue
            xpos = np.asarray(d.geom_xpos[g], dtype=float)
            xmat = np.asarray(d.geom_xmat[g], dtype=float).reshape(3, 3)
            size = np.asarray(m.geom_size[g], dtype=float)
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                reach = float(m.geom_rbound[g])
            else:
                reach = float(np.max(size))
            pts.append(xpos + xmat @ np.array([reach * 0.5, 0.0, 0.0]))
            pts.append(xpos - xmat @ np.array([reach * 0.5, 0.0, 0.0]))
            pts.append(xpos + np.array([0.0, 0.0, reach * 0.5]))
            pts.append(xpos - np.array([0.0, 0.0, reach * 0.5]))
        if not pts:
            center, radius = scene_bounds(d, m)
            return np.asarray(center, dtype=float), float(radius) * 1.08
        arr = np.asarray(pts, dtype=float)
        center = arr.mean(axis=0)
        center[2] = 0.5 * (float(arr[:, 2].max()) + float(arr[:, 2].min()))
        radius = float(np.max(np.linalg.norm(arr - center, axis=1)) + 1e-3)
        return center, radius * 1.08

    def render_rgb(
        self,
        renderer: OffscreenRenderer | None = None,
        *,
        aspect_ratio: str | None = None,
        elapsed_sec: float | None = None,
        look_override: StudioLookConfig | None = None,
    ) -> np.ndarray:
        """Render the current frame. Call from the single GL thread only."""
        with self.lock:
            active_look = look_override if look_override is not None else self.look
            rend = renderer
            if rend is not None and getattr(rend, "model", None) is not self.model:
                # A renderer belongs to exactly one MjModel: mixing it with the
                # qpos of a model loaded later is a use-after-free (SIGSEGV in
                # mj_transmission). Never render with a foreign renderer.
                rend = None
            if rend is None:
                if self._renderer is None or getattr(self._renderer, "model", None) is not self.model:
                    if self._renderer is not None:
                        self._renderer.close()
                    self._renderer = OffscreenRenderer(
                        self.model, height=self.height, width=self.width, look=active_look
                    )
                rend = self._renderer
            if self._view_bounds is None:
                # frame once per model so a squat or a jump does not zoom the
                # camera in and out on every rendered frame
                self._view_bounds = self._movable_bounds()
            center, radius = self._view_bounds
            t_cam = self._camera_elapsed if elapsed_sec is None else float(elapsed_sec)
            lookat, az, el, dist_scale, smooth = compute_studio_camera(
                active_look.camera_mode,
                self.camera,
                center,
                radius,
                t_cam,
                model=self.model,
                data=self.data,
                aspect_ratio=aspect_ratio,
                prev_lookat=self._tracking_lookat,
            )
            self._tracking_lookat = smooth
            self._last_cam_tuple = (
                np.asarray(lookat, dtype=float).copy(),
                float(az),
                float(el),
                max(float(radius) * float(dist_scale), 0.05),
            )
            active_overlays = dict(self.overlays)
            if self._perturb_state is not None or self._push_state is not None:
                active_overlays["pert_force"] = True
            return rend.render(
                self.data,
                center=lookat,
                radius=radius,
                azimuth=az,
                elevation=el,
                distance_scale=dist_scale,
                pan=None,
                look=active_look,
                overlays=active_overlays,
            )

    def _ensure_gl_pool(self) -> ThreadPoolExecutor:
        if self._gl_pool is None:
            self._gl_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-export-gl")
        return self._gl_pool

    def export_mp4(
        self,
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

        with self._export_lock:
            prev_mode = self.control_mode
            exp_renderer: OffscreenRenderer | None = None
            exporter: VideoExporter | None = None
            pool: ThreadPoolExecutor | None = None
            try:
                with self.lock:
                    self.recording = True
                    exp_look = self.look.copy().update(
                        visual_preset=visual_preset,
                        color_scheme=color_scheme,
                        material_override=material_override,
                        camera_mode=camera_mode,
                    )
                    if motion_id:
                        self.play_motion(str(motion_id), loop=True)
                    elif action_id:
                        self.play_action(str(action_id), loop=True)
                    prev_mode = self.control_mode
                    if prev_mode == "paused":
                        self.control_mode = "standing_hold"
                    model_ref = self.model
                    self._tracking_lookat = None

                pool = self._ensure_gl_pool()
                exp_renderer = pool.submit(
                    OffscreenRenderer, model_ref, height=h, width=w, look=exp_look
                ).result(timeout=15.0)
                exporter = VideoExporter(
                    prefix=f"sim_{self.model_id}",
                    fps=fps_val,
                    exports_dir=exports_dir or EXPORTS_DIR,
                )

                def _render_step(frame_idx: int) -> np.ndarray | None:
                    with self.lock:
                        if self.model is not model_ref:
                            return None
                        self.advance(dt)
                        return self.render_rgb(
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
                    "model_id": self.model_id,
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
                with self.lock:
                    self.recording = False
                    if prev_mode == "paused":
                        self.control_mode = "paused"
                    if self.model is not None:
                        apply_model_look(self.model, self.look, renderer=None)
                        if self._renderer is not None:
                            self._renderer._applied_look_key = None
                    self._look_epoch += 1

    def render_jpeg_b64(self, renderer: OffscreenRenderer | None = None, quality: int = 75) -> str:
        from studio.core.render import encode_jpeg_b64

        rgb = self.render_rgb(renderer)
        return encode_jpeg_b64(rgb, quality=quality)

    def close(self) -> None:
        with self.lock:
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
        if self._gl_pool is not None:
            pool, self._gl_pool = self._gl_pool, None
            pool.shutdown(wait=False)

    def as_frame(self, frame_b64: str = "", include_joints: bool = True) -> dict[str, Any]:
        """Payload for ``WS /ws/sim`` (one rendered frame + full state)."""
        with self.lock:
            m = self.metrics()
            payload = {
                "type": "sim_frame",
                "t": time.time(),
                "frame_jpeg": frame_b64,
                "model_id": self.model_id,
                "model_name": getattr(get_model_spec(self.model_id), "name", self.model_id),
                "robot_type": robot_type_of(self.model_id),
                "control_mode": self.control_mode,
                "params": self.params(),
                "environment": self.get_environment(),
                "scene_epoch": int(self._scene_epoch),
                "active_action": self.action.as_dict() if self.action else None,
                "base_z": m["base_z"],
                "fell": m["fell"],
                "finite": m["finite"],
                "contacts_count": m["contacts_count"],
                "com_xyz": m["com_xyz"],
                "peak_torque_nm": m["peak_torque_nm"],
                "camera": self.camera_dict(),
                "visual": self.visual_dict(),
                "overlays": dict(self.overlays),
                "selected_body": self.selected_body,
                "steps": int(self.steps),
            }
            if include_joints:
                payload["joint_values"] = self.joint_values()
            return payload


__all__ = [
    "CONTROL_MODES", "CONTROL_MODE_LABELS", "DEFAULT_MODEL_ID", "DEFAULT_DISTANCE_BY_TYPE",
    "DEFAULT_ELEVATION_BY_TYPE", "ENV_GRAVITY_PRESETS", "GRAVITY_LABELS",
    "GRAVITY_PRESETS", "PRESET_SPECS", "ROBOT_TYPE_BY_MODEL", "ROBOT_TYPE_LABELS",
    "SURFACE_PRESETS", "SimStudio", "robot_type_of",
]
