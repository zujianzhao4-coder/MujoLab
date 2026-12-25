"""Shared constants, preset metadata, and action state for ``SimStudio``."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from studio.core.registry import BUILTIN_SANDBOX_MODEL_ID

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
DEFAULT_DISTANCE_BY_TYPE = {"humanoid": 2.9, "hand": 2.55, "quadruped": 2.7, "arm_drone": 2.4}
DEFAULT_AZIMUTH_BY_TYPE = {"humanoid": 210.0, "hand": 152.0, "quadruped": 205.0, "arm_drone": 200.0}
DEFAULT_ELEVATION_BY_TYPE = {"humanoid": -8.0, "hand": -18.0, "quadruped": -14.0, "arm_drone": -12.0}

ROBOT_TYPE_LABELS = {
    "humanoid": "人形 / 双足机器人",
    "hand": "灵巧手",
    "quadruped": "四足机器人",
    "arm_drone": "机械臂与飞行器",
}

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


def clamp(value: float, lo: float, hi: float) -> float:
    v = float(value)
    if math.isnan(v):
        return float(lo) if 0.0 < lo else float(hi) if 0.0 > hi else 0.0
    return float(lo) if v < lo else float(hi) if v > hi else v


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
    keyframes: list[dict[str, Any]] = field(default_factory=list)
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
