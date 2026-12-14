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

from studio.core.config import EXPORTS_DIR, LOG, MOTIONS_DIR
from studio.core.registry import MODEL_BY_ID, MODELS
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

DEFAULT_MODEL_ID = "robotera_l7"
CONTROL_MODES = ("standing_hold", "pd_servo", "free_physics", "paused")
CONTROL_MODE_LABELS = {
    "standing_hold": "站立保持",
    "pd_servo": "PD 伺服",
    "free_physics": "自由重力",
    "paused": "暂停",
}
GRAVITY_PRESETS = {"earth": -9.81, "moon": -1.62, "mars": -3.72, "zero_g": 0.0}
GRAVITY_LABELS = {
    "earth": "地球重力", "moon": "月球重力", "mars": "火星重力",
    "zero_g": "失重", "custom": "自定义重力",
}
SPEED_RANGE = (0.25, 2.0)
KP_RANGE = (10.0, 400.0)
KD_RANGE = (0.5, 40.0)

ROBOT_TYPE_BY_MODEL: dict[str, str] = {
    # 人形 / 双足
    "robotera_l7": "humanoid", "robotera_star1": "humanoid", "robotera_xbot_l": "humanoid",
    "unitree_g1": "humanoid", "unitree_h1": "humanoid", "booster_t1": "humanoid",
    "fourier_n1": "humanoid", "fourier_gr2": "humanoid",
    "agibot_x2": "humanoid", "agility_cassie": "humanoid",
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
DEFAULT_DISTANCE_BY_TYPE = {"humanoid": 2.9, "hand": 2.0, "quadruped": 2.7, "arm_drone": 2.4}
DEFAULT_AZIMUTH_BY_TYPE = {"humanoid": 210.0, "hand": 170.0, "quadruped": 205.0, "arm_drone": 200.0}
DEFAULT_ELEVATION_BY_TYPE = {"humanoid": -8.0, "hand": -32.0, "quadruped": -14.0, "arm_drone": -12.0}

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
    return float(lo) if value < lo else float(hi) if value > hi else float(value)


class SimStudio:
    """One interactive robot: standing hold + presets + live physics parameters."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, control_mode: str = "standing_hold",
                 width: int = 640, height: int = 480, motions_dir: Path | None = None,
                 look: StudioLookConfig | None = None) -> None:
        import mujoco  # noqa: F401 - imported here so importing the module stays cheap

        self.lock = threading.RLock()
        self.width = int(width)
        self.height = int(height)
        self.motions_dir = Path(motions_dir) if motions_dir else MOTIONS_DIR
        self.model_id: str = ""
        self.model: Any = None
        self.data: Any = None
        self.control_mode = control_mode if control_mode in CONTROL_MODES else "standing_hold"
        self.gravity_preset = "earth"
        self.gravity_z = GRAVITY_PRESETS["earth"]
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
        self._actuators: dict[int, dict[str, Any]] = {}
        self._free_joint: int | None = None
        self._ground_profile: list[tuple[float, float]] = []
        self._profile_cache: dict[str, list[tuple[float, float]]] = {}
        self._extra_offset = 0.0
        self._base_ref = np.zeros(3)
        self._base_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.standing_base_z = 0.0
        self._push_state: dict[str, Any] | None = None
        self.last_push: dict[str, Any] | None = None
        self.look = look if look is not None else StudioLookConfig()
        self._camera_elapsed: float = 0.0
        self._tracking_lookat: np.ndarray | None = None
        self.recording: bool = False
        self._look_epoch: int = 0
        self._export_lock = threading.Lock()
        self._gl_pool: ThreadPoolExecutor | None = None
        self.load_model(model_id, control_mode=self.control_mode)

    # ------------------------------------------------------------------
    # loading / standing reference
    # ------------------------------------------------------------------
    def load_model(self, model_id: str, control_mode: str | None = None) -> dict[str, Any]:
        """Load ``model_id`` (all 21 registered models are supported)."""
        import mujoco

        if model_id not in MODEL_BY_ID:
            raise KeyError(f"未知模型: {model_id}")
        spec = MODEL_BY_ID[model_id]
        if not Path(spec.path).exists():
            raise FileNotFoundError(f"模型文件缺失: {spec.rel_path}")
        with self.lock:
            model = load_model_with_studio_skybox(spec.path)
            data = mujoco.MjData(model)
            apply_model_look(model, self.look, renderer=None)
            self.model = model
            self.data = data
            self.model_id = model_id
            self._sub_dt = float(model.opt.timestep) if model.opt.timestep > 0 else 1.0 / 60.0
            if control_mode in CONTROL_MODES:
                self.control_mode = control_mode
            self.action = None
            self.motion = None
            self.steps = 0
            self.fell = False
            self.base_z_history = []
            self.last_error = ""
            self._ground_profile = []
            self._profile_cache = {}
            self._extra_offset = 0.0
            self._push_state = None
            self.last_push = None
            self._camera_elapsed = 0.0
            self._tracking_lookat = None
            self._look_epoch += 1
            self._build_joint_index()
            self._build_actuators()
            self._view_bounds = None
            robot_type = robot_type_of(model_id)
            self.camera["distance_scale"] = DEFAULT_DISTANCE_BY_TYPE.get(robot_type, 2.9)
            self.camera["azimuth"] = DEFAULT_AZIMUTH_BY_TYPE.get(robot_type, 210.0)
            self.camera["elevation"] = DEFAULT_ELEVATION_BY_TYPE.get(robot_type, -8.0)
            self._init_standing()
            self._apply_gravity()
            self.reset_camera()
        return self.state(light=True)

    def _build_joint_index(self) -> None:
        import mujoco

        m = self.model
        sem: dict[str, Any] = {}
        qposadr: dict[str, int] = {}
        dofadr: dict[str, int] = {}
        ranges: dict[str, tuple[float, float]] = {}
        self._free_joint = None
        for j in range(m.njnt):
            jt = int(m.jnt_type[j])
            if jt == int(mujoco.mjtJoint.mjJNT_FREE):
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
        acts: dict[int, dict[str, Any]] = {}
        for ai in range(m.nu):
            if int(m.actuator_trntype[ai]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                continue
            jid = int(m.actuator_trnid[ai, 0])
            if jid < 0:
                continue
            gain_fixed = int(m.actuator_gaintype[ai]) == int(mujoco.mjtGain.mjGAIN_FIXED)
            bias_affine = int(m.actuator_biastype[ai]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
            limited = bool(m.actuator_ctrllimited[ai])
            lo, hi = float(m.actuator_ctrlrange[ai][0]), float(m.actuator_ctrlrange[ai][1])
            acts[jid] = {
                "index": ai,
                "mode": "position" if (gain_fixed and bias_affine) else "torque",
                "limited": limited, "lo": lo, "hi": hi,
            }
        self._actuators = acts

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
            self.standing_base_z = float(np.max(d.xpos[:, 2])) if m.nbody else 0.0
        self._default = {name: float(d.qpos[adr]) for name, adr in self._qposadr.items()}
        self._target = dict(self._default)
        self.base_z_history = [self.current_base_z()]

    def _lowest_surface_z(self) -> float:
        """Lowest point of the posed robot (floor plane ignored).

        Exact for meshes (uses the real vertex cloud) which is what makes the
        ground alignment trustworthy for the STL-heavy Robotera models.
        """
        import mujoco

        m, d = self.model, self.data
        lowest = math.inf
        verts = getattr(m, "mesh_vert", None)
        for g in range(m.ngeom):
            gt = int(m.geom_type[g])
            if gt == int(mujoco.mjtGeom.mjGEOM_PLANE):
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
                lowest = min(lowest, float(xpos[2] - max(size[0], size[1])))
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
    # parameters
    # ------------------------------------------------------------------
    def _apply_gravity(self) -> None:
        if self.model is not None:
            self.model.opt.gravity[:] = (0.0, 0.0, float(self.gravity_z))

    def set_params(self, gravity_preset: str | None = None, gravity_z: float | None = None,
                   speed: float | None = None, kp: float | None = None,
                   kd: float | None = None) -> dict[str, Any]:
        with self.lock:
            if gravity_preset is not None:
                preset = str(gravity_preset)
                if preset not in GRAVITY_PRESETS and preset != "custom":
                    raise ValueError(f"未知重力预设: {preset}")
                self.gravity_preset = preset
                if preset != "custom":
                    self.gravity_z = GRAVITY_PRESETS[preset]
            if gravity_z is not None:
                self.gravity_z = _clamp(float(gravity_z), -30.0, 30.0)
                if gravity_preset is None and not any(
                    abs(self.gravity_z - v) < 1e-6 for v in GRAVITY_PRESETS.values()
                ):
                    self.gravity_preset = "custom"
            if speed is not None:
                self.speed = _clamp(float(speed), *SPEED_RANGE)
            if kp is not None:
                self.kp = _clamp(float(kp), *KP_RANGE)
            if kd is not None:
                self.kd = _clamp(float(kd), *KD_RANGE)
            self._apply_gravity()
        return self.params()

    def params(self) -> dict[str, Any]:
        return {
            "gravity_preset": self.gravity_preset,
            "gravity_z": round(self.gravity_z, 4),
            "speed": round(self.speed, 3),
            "kp": round(self.kp, 2),
            "kd": round(self.kd, 2),
        }

    def set_mode(self, control_mode: str) -> dict[str, Any]:
        if control_mode not in CONTROL_MODES:
            raise ValueError(f"未知控制模式: {control_mode}")
        import mujoco

        with self.lock:
            prev = self.control_mode
            self.control_mode = control_mode
            if control_mode in ("standing_hold", "paused") and prev in ("pd_servo", "free_physics"):
                # re-seat the robot on its standing reference before taking over
                self._write_standing_pose(self._base_z_offset())
                mujoco.mj_forward(self.model, self.data)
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
            "actuated": self._dofadr[name] in self._actuators,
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
            self._target[name] = _clamp(float(raw), lo, hi)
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
        with self.lock:
            values = {}
            for name in names:
                if name not in self._range:
                    continue
                step = float(delta) * (self._sign(name) if signed else 1.0)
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

    def _curl(self, pose: dict[str, float], ratio: float, fingers: Iterable[str] | None = None,
              parts: Iterable[str] | None = None) -> None:
        """Close the given fingers: ``ratio`` 0 = open, 1 = fully closed."""
        wanted_fingers = set(fingers) if fingers else None
        wanted_parts = set(parts) if parts else None
        for name, sem in self._sem.items():
            if not sem.finger:
                continue
            if wanted_fingers is not None and sem.finger not in wanted_fingers:
                continue
            if wanted_parts is not None and sem.part not in wanted_parts:
                continue
            lo, hi = self._range[name]
            base = self._default[name]
            target = hi if (hi - base) >= (base - lo) else lo
            pose[name] = _clamp(base + (target - base) * float(ratio), lo, hi)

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
                # raise the right upper arm laterally, bend the elbow so the
                # forearm points up, then swing the wrist: a readable greeting
                self._put(pose, "shoulder_roll", 2.25 + 0.2 * math.sin(tau * 3.0), side="right")
                self._put(pose, "shoulder_pitch", 0.25, side="right")
                self._put(pose, "elbow_pitch", 1.35, side="right")
                self._put(pose, "wrist_roll", 0.55 * math.sin(tau * 3.0), side="right")
                self._put(pose, "head_yaw", 0.15 * math.sin(tau))
            elif action_id == "hands_up":
                lift = 2.4 + 0.12 * math.sin(tau)
                for side in ("left", "right"):
                    self._put(pose, "shoulder_roll", lift, side=side)
                    self._put(pose, "shoulder_pitch", 0.3, side=side)
                    self._put(pose, "elbow_pitch", 0.25, side=side)
            elif action_id == "march":
                swing = math.sin(tau * 1.5)
                self._put(pose, "hip_pitch", 0.45 * swing, side="left")
                self._put(pose, "hip_pitch", -0.45 * swing, side="right")
                self._put(pose, "knee", 0.55 * max(0.0, swing), side="left")
                self._put(pose, "knee", 0.55 * max(0.0, -swing), side="right")
                self._put(pose, "ankle_pitch", -0.15 * swing, side="left")
                self._put(pose, "ankle_pitch", 0.15 * swing, side="right")
                self._put(pose, "shoulder_pitch", -0.35 * swing, side="left")
                self._put(pose, "shoulder_pitch", 0.35 * swing, side="right")
            elif action_id == "squat":
                k = 0.5 - 0.5 * math.cos(tau)          # 0 -> 1 -> 0
                for side in ("left", "right"):
                    self._put(pose, "hip_pitch", 0.85 * k, side=side)
                    self._put(pose, "knee", 1.15 * k, side=side)
                    self._put(pose, "ankle_pitch", -0.55 * k, side=side)
                self._put(pose, "shoulder_pitch", 0.75 * k)
            elif action_id == "twist":
                self._put(pose, "waist_yaw", 0.65 * math.sin(tau * 1.5))
                self._put(pose, "shoulder_roll", 0.18 * math.sin(tau * 1.5))
                self._put(pose, "head_yaw", -0.35 * math.sin(tau * 1.5))
            else:
                raise KeyError(f"未知预设动作: {action_id}")
        elif robot_type == "hand":
            if action_id in ("reset", "open_hand"):
                self._curl(pose, 0.0)
            elif action_id == "fist":
                self._curl(pose, 0.95)
            elif action_id == "peace":
                self._curl(pose, 0.95, fingers=("thumb", "ring", "little"))
                self._curl(pose, 0.05, fingers=("index", "middle"))
            elif action_id == "ok_sign":
                self._curl(pose, 0.75, fingers=("thumb", "index"))
                self._curl(pose, 0.05, fingers=("middle", "ring", "little"))
            elif action_id == "wave_fingers":
                order = ("index", "middle", "ring", "little", "thumb")
                for i, finger in enumerate(order):
                    wave = 0.5 + 0.5 * math.sin(tau * 2.0 - i * 0.9)
                    self._curl(pose, 0.65 * wave, fingers=(finger,), parts=("mcp", "mcp1", "pip"))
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
            self.action = ActiveAction(
                kind="preset", action_id=action_id, label=label,
                duration=float(dur if duration is None else duration),
                loop=bool(default_loop if loop is None else loop),
                speed=float(speed if speed is not None else 1.0),
            )
            self.motion = None
            self._target = dict(self._default)
            self.steps = 0
            self.fell = False
            self._extra_offset = 0.0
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
                dur = float(raw.get("duration", raw.get("duration_s", 0.8)) or 0.8)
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
            self.action = ActiveAction(
                kind="keyframes", action_id="keyframes", label=str(label or "自定义动作"),
                duration=max(total, 1e-3), loop=bool(loop), speed=float(speed or 1.0),
                keyframes=frames, signature=signature,
            )
            self.motion = None
            self._target = dict(self._default)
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
        if auto_load_model and model_id and model_id != self.model_id and model_id in MODEL_BY_ID:
            self.load_model(model_id)
        if qpos.shape[1] != self.model.nq:
            raise ValueError(f"动作 nq={qpos.shape[1]} 与模型 nq={self.model.nq} 不一致，请先切换到 {model_id}")
        timestamps = np.asarray(data_npz["timestamps"], dtype=float)
        duration = float(timestamps[-1] - timestamps[0]) if len(timestamps) else 0.0
        with self.lock:
            self.motion = {
                "motion_id": str(meta.get("motion_id", motion_id)),
                "qpos": qpos,
                "ctrl": np.asarray(data_npz["ctrl"], dtype=float) if "ctrl" in data_npz else None,
                "timestamps": timestamps,
                "fps": float(data_npz.get("fps", 30.0)),
                "name": str(meta.get("name", motion_id)),
                "model_id": model_id,
            }
            self.action = ActiveAction(kind="motion", action_id=str(meta.get("motion_id", motion_id)),
                                       label=str(meta.get("name", motion_id)),
                                       duration=max(duration, 1e-3), loop=bool(loop),
                                       speed=float(speed if speed is not None else 1.0))
            self.steps = 0
            self.fell = False
            self._ground_profile = []
            self._extra_offset = 0.0
            self._write_motion_frame(0.0)
        return {"active_action": self.action.as_dict(),
                "motion": {"motion_id": self.motion["motion_id"], "name": self.motion["name"],
                           "frames": int(qpos.shape[0]), "duration": round(duration, 3),
                           "model_id": model_id}}

    def _write_motion_frame(self, local_t: float) -> None:
        if self.motion is None:
            return
        import mujoco

        qpos = self.motion["qpos"]
        idx = int(np.searchsorted(self.motion["timestamps"], local_t, side="right") - 1)
        idx = int(np.clip(idx, 0, qpos.shape[0] - 1))
        self.data.qpos[:] = qpos[idx]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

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
            if float(con.dist) < -tolerance:
                lift = max(lift, -float(con.dist))
        if lift > 0.0:
            d.qpos[2] += lift + tolerance
            mujoco.mj_forward(m, d)

    def _write_ctrl(self) -> None:
        m, d = self.model, self.data
        d.ctrl[:] = 0.0
        for name, info in self._actuators.items():
            if name not in self._qposadr:
                continue
            q = float(d.qpos[self._qposadr[name]])
            qd = float(d.qvel[self._dofadr[name]])
            target = float(self._target.get(name, self._default.get(name, 0.0)))
            if info["mode"] == "position":
                cmd = target
            else:
                cmd = self.kp * (target - q) - self.kd * qd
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
        elif self.control_mode == "pd_servo":
            self._apply_active_push(dt)
            if self.action is not None and self.action.kind == "motion" and self.motion is not None:
                self._write_motion_frame(self.action.t)
            else:
                if self.action is not None and self.action.kind in ("preset", "keyframes"):
                    self._apply_action_pose()
                self._write_ctrl()
                mujoco.mj_step(self.model, self.data)
        else:  # free_physics: no control force at all, gravity alone decides
            self._apply_active_push(dt)
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        self._track_metrics()

    def _track_metrics(self) -> None:
        self.base_z_history.append(self.current_base_z())
        if len(self.base_z_history) > 600:
            del self.base_z_history[: len(self.base_z_history) - 600]
        finite = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
        if not finite:
            self.last_error = "仿真状态出现 NaN/Inf"
        z = self.current_base_z()
        if self._free_joint is not None and self.standing_base_z > 1e-6:
            upright = self._upright_z()
            # tilt is the real fall signal: crouching deliberately drops the base
            self.fell = bool(upright < 0.5 or z < 0.3 * self.standing_base_z)
        else:
            self.fell = False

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
        if self._push_state is None:
            return
        if self._push_state["remaining_s"] > 0.0:
            bid = int(self._push_state["body_id"])
            self.data.xfrc_applied[:, :] = 0.0
            self.data.xfrc_applied[bid, :3] = self._push_state["force"]
            self._push_state["remaining_s"] -= float(dt)
        else:
            self.data.xfrc_applied[:, :] = 0.0
            self._push_state = None

    def apply_push_impulse(
        self,
        force_n: float = 80.0,
        direction_deg: float = 0.0,
        duration_s: float = 0.15,
    ) -> dict[str, Any]:
        """Apply a planar external force impulse (N) to the robot trunk/root."""
        with self.lock:
            if self.model is None or self.data is None:
                raise RuntimeError("仿真模型尚未加载")
            if self._free_joint is not None:
                body_id = int(self.model.jnt_bodyid[self._free_joint])
            else:
                body_id = 1 if self.model.nbody > 1 else 0
            rad = math.radians(float(direction_deg))
            fx = float(force_n) * math.cos(rad)
            fy = float(force_n) * math.sin(rad)
            dur = max(float(duration_s), 0.0)
            self._push_state = {
                "body_id": body_id,
                "force": [fx, fy, 0.0],
                "remaining_s": dur,
            }
            self.last_push = {
                "force_n": round(float(force_n), 2),
                "angle_deg": round(float(direction_deg), 2),
                "duration_s": round(dur, 4),
                "t": round(float(self.data.time), 4),
            }
            if dur > 0.0:
                self.data.xfrc_applied[:, :] = 0.0
                self.data.xfrc_applied[body_id, :3] = [fx, fy, 0.0]
            return {"ok": True, "body_id": body_id, **self.last_push}

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self.action = None
            self.motion = None
            self._ground_profile = []
            self._extra_offset = 0.0
            self._push_state = None
            self.last_push = None
            if self.data is not None:
                self.data.xfrc_applied[:, :] = 0.0
            self._init_standing()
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
                   delta_zoom: float | None = None, reset: bool = False) -> dict[str, Any]:
        with self.lock:
            if reset:
                return self.reset_camera()
            cam = self.camera
            if azimuth is not None:
                cam["azimuth"] = float(azimuth)
            if elevation is not None:
                cam["elevation"] = float(elevation)
            if distance_scale is not None:
                cam["distance_scale"] = _clamp(float(distance_scale), 0.4, 6.0)
            if pan is not None:
                values = [float(v) for v in pan][:2]
                while len(values) < 2:
                    values.append(0.0)
                cam["pan"] = values
            if delta_azimuth is not None:
                cam["azimuth"] = float(cam["azimuth"]) + float(delta_azimuth)
            if delta_elevation is not None:
                cam["elevation"] = _clamp(float(cam["elevation"]) + float(delta_elevation), -89.0, 89.0)
            if delta_zoom is not None:
                cam["distance_scale"] = _clamp(float(cam["distance_scale"]) * float(delta_zoom), 0.4, 6.0)
            cam["azimuth"] = float(cam["azimuth"]) % 360.0
            cam["elevation"] = _clamp(float(cam["elevation"]), -89.0, 89.0)
        return self.camera_dict()

    def camera_dict(self) -> dict[str, Any]:
        cam = self.camera
        return {
            "azimuth": round(float(cam["azimuth"]), 2),
            "elevation": round(float(cam["elevation"]), 2),
            "distance_scale": round(float(cam["distance_scale"]), 3),
            "pan": [round(float(v), 3) for v in cam["pan"]],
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
                raw_rend = getattr(self._renderer, "renderer", None) if self._renderer is not None else None
                apply_model_look(self.model, self.look, renderer=raw_rend)
                if self._renderer is not None:
                    self._renderer._applied_look_key = None
            self._look_epoch += 1
            return self.look.as_dict()

    # ------------------------------------------------------------------
    # reporting / rendering
    # ------------------------------------------------------------------
    def metrics(self) -> dict[str, Any]:
        finite = bool(self.model is not None and np.all(np.isfinite(self.data.qpos))
                      and np.all(np.isfinite(self.data.qvel)))
        return {
            "base_z": round(self.current_base_z(), 4),
            "fell": bool(self.fell),
            "finite": finite,
            "steps": int(self.steps),
            "active_action": self.action.as_dict() if self.action else None,
            "control_mode": self.control_mode,
            "model_id": self.model_id,
            "error": self.last_error,
        }

    def joint_values(self) -> dict[str, float]:
        with self.lock:
            return {name: round(float(self.data.qpos[adr]), 5) for name, adr in self._qposadr.items()}

    def state(self, light: bool = False) -> dict[str, Any]:
        """Everything the console needs to render one panel of controls."""
        spec = MODEL_BY_ID.get(self.model_id)
        with self.lock:
            base: dict[str, Any] = {
                "model_id": self.model_id,
                "model_name": getattr(spec, "name", self.model_id),
                "vendor": getattr(spec, "vendor", ""),
                "model_path": getattr(spec, "rel_path", ""),
                "robot_type": robot_type_of(self.model_id),
                "robot_type_label": ROBOT_TYPE_LABELS.get(robot_type_of(self.model_id), ""),
                "control_mode": self.control_mode,
                "control_mode_label": CONTROL_MODE_LABELS.get(self.control_mode, self.control_mode),
                "control_modes": [{"id": m, "label": CONTROL_MODE_LABELS[m]} for m in CONTROL_MODES],
                "params": self.params(),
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
            if body <= 0 or int(m.body_dofnum[body]) == 0:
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
            return rend.render(
                self.data,
                center=lookat,
                radius=radius,
                azimuth=az,
                elevation=el,
                distance_scale=dist_scale,
                pan=None,
                look=active_look,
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
        fps_val = max(5.0, min(float(fps), 60.0))
        dur = max(0.5, min(float(duration_sec), 30.0))
        n_frames = max(2, int(round(dur * fps_val)))
        dt = 1.0 / fps_val

        with self._export_lock:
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

            try:
                for idx in range(n_frames):
                    rgb = pool.submit(_render_step, idx).result(timeout=10.0)
                    if rgb is None:
                        break
                    exporter.write_frame(rgb)
                res = exporter.close()
                if reveal_finder:
                    reveal_in_finder(exporter.path)
                out = res.as_dict()
                out.update({
                    "aspect_ratio": aspect_ratio,
                    **exp_look.as_dict(),
                    "model_id": self.model_id,
                })
                return out
            finally:
                try:
                    pool.submit(exp_renderer.close).result(timeout=5.0)
                except Exception:  # pragma: no cover
                    pass
                with self.lock:
                    self.recording = False
                    if prev_mode == "paused":
                        self.control_mode = "paused"
                    if self.model is not None:
                        raw_rend = getattr(self._renderer, "renderer", None) if self._renderer is not None else None
                        apply_model_look(self.model, self.look, renderer=raw_rend)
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
            payload = {
                "type": "sim_frame",
                "t": time.time(),
                "frame_jpeg": frame_b64,
                "model_id": self.model_id,
                "model_name": getattr(MODEL_BY_ID.get(self.model_id), "name", self.model_id),
                "robot_type": robot_type_of(self.model_id),
                "control_mode": self.control_mode,
                "params": self.params(),
                "active_action": self.action.as_dict() if self.action else None,
                "base_z": round(self.current_base_z(), 4),
                "fell": bool(self.fell),
                "finite": bool(np.all(np.isfinite(self.data.qpos))),
                "camera": self.camera_dict(),
                "visual": self.visual_dict(),
                "steps": int(self.steps),
            }
            if include_joints:
                payload["joint_values"] = self.joint_values()
            return payload


__all__ = [
    "CONTROL_MODES", "CONTROL_MODE_LABELS", "DEFAULT_MODEL_ID", "DEFAULT_DISTANCE_BY_TYPE",
    "DEFAULT_ELEVATION_BY_TYPE", "GRAVITY_LABELS",
    "GRAVITY_PRESETS", "PRESET_SPECS", "ROBOT_TYPE_BY_MODEL", "ROBOT_TYPE_LABELS",
    "SimStudio", "robot_type_of",
]
