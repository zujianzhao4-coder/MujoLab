"""Natural language console: local Chinese intent engine + optional LLM track.

Track 1 (always available, no API key)
    A deterministic Chinese parser. It splits one sentence into serial steps
    (``再`` / ``然后`` / ``接着`` / ``并且`` / ``并`` / ``之后``), then finds every intent
    in each step -- model switch, preset action, joint nudge, physics parameter,
    control mode, recorded motion playback -- ordered by where it appears in the
    sentence, and applies them to :class:`studio.sim.engine.SimStudio` immediately.

Track 2 (optional)
    When the user configures an OpenAI/DeepSeek compatible endpoint, the same
    sentence is sent to ``/chat/completions`` and the returned JSON plan is
    validated and applied. Any failure (network, HTTP, bad JSON, unknown model)
    falls back to Track 1 and the response says ``mode: "local_fallback"``.

The API key lives in ``$HOME/.config/robotera-mujoco-studio/llm_config.json``
(mode ``0600``) or in ``DEEPSEEK_API_KEY`` / ``OPENAI_API_KEY``; it is never
returned by the HTTP API and never written into the project tree.
"""

from __future__ import annotations

import json
import os
import re
import stat
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from studio.core.config import LOG
from studio.core.registry import MODEL_BY_ID
from studio.sim.engine import (
    CONTROL_MODE_LABELS,
    CONTROL_MODES,
    GRAVITY_LABELS,
    GRAVITY_PRESETS,
    ROBOT_TYPE_BY_MODEL,
    robot_type_of,
)

CONFIG_DIR = Path(os.environ.get("ROBOTERA_CONFIG_DIR", "") or (Path.home() / ".config" / "robotera-mujoco-studio"))
CONFIG_FILE = CONFIG_DIR / "llm_config.json"

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "custom": {"base_url": "", "model": ""},
}
ENV_KEYS = {"deepseek": "DEEPSEEK_API_KEY", "openai": "OPENAI_API_KEY"}

#: model keywords -> model_id; ASCII aliases are matched on word boundaries.
MODEL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "robotera_l7": ("robotera_l7", "l7", "星动l7", "星动 l7"),
    "robotera_star1": ("robotera_star1", "star1", "star 1", "星动star1", "星动 star1"),
    "robotera_xbot_l": ("robotera_xbot_l", "xbot-l", "xbot_l", "xbot", "星动xbot"),
    "robotera_xhand_right": ("robotera_xhand_right", "xhand右手", "xhand 右手", "xhand_right", "右手灵巧手"),
    "robotera_xhand_left": ("robotera_xhand_left", "xhand左手", "xhand 左手", "xhand_left", "左手灵巧手"),
    "unitree_g1": ("unitree_g1", "g1", "宇树g1", "宇树 g1"),
    "unitree_h1": ("unitree_h1", "h1", "宇树h1", "宇树 h1"),
    "booster_t1": ("booster_t1", "booster", "加速进化", "t1"),
    "fourier_n1": ("fourier_n1", "fourier", "傅利叶", "n1"),
    "fourier_gr2": ("fourier_gr2", "gr2", "gr-2"),
    "agibot_x2": ("agibot_x2", "agibot", "灵犀", "智元", "x2"),
    "agility_cassie": ("agility_cassie", "cassie"),
    "shadow_hand": ("shadow_hand", "shadow", "影子手"),
    "allegro_hand": ("allegro_hand", "allegro"),
    "leap_hand": ("leap_hand", "leap"),
    "aloha": ("aloha",),
    "franka_panda": ("franka_panda", "franka", "panda", "弗兰卡"),
    "unitree_go2": ("unitree_go2", "go2", "go 2", "宇树go2"),
    "spot": ("spot", "波士顿"),
    "anymal_c": ("anymal_c", "anymal", "anymal c"),
    "crazyflie_2": ("crazyflie_2", "crazyflie", "无人机", "四旋翼"),
}

#: Chinese phrase -> preset action id (longer, more specific phrases first).
ACTION_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reset", ("恢复默认站立", "恢复默认", "恢复站立", "复位", "重置", "回到默认")),
    ("stand", ("立正站稳", "立正", "站稳", "站好", "站立", "站姿", "站直")),
    ("wave", ("招手", "打招呼", "挥挥手", "挥手")),
    ("hands_up", ("双手举高", "举起双手", "举双手", "双手举起", "举手")),
    ("march", ("原地踏步", "踏步", "走两步", "抬腿")),
    ("squat", ("深蹲", "蹲下", "下蹲")),
    ("twist", ("扭腰", "扭一扭", "热身")),
    ("open_hand", ("张开五指", "五指张开", "张开手掌", "把手张开", "手张开", "手指张开")),
    ("fist", ("握拳", "攥拳", "捏拳")),
    ("peace", ("比耶", "剪刀手", "比个耶")),
    ("ok_sign", ("ok手势", "ok 手势", "比ok", "比个ok", "ok")),
    ("wave_fingers", ("波浪弹指", "弹指", "手指波浪")),
    ("crouch", ("趴下", "蹲伏", "卧倒")),
    ("sway", ("左右摇摆", "摇摆", "晃一晃")),
    ("trot", ("小跑", "跑两步", "慢跑")),
    ("arm_wave", ("挥臂", "手臂演示")),
    ("hover", ("悬停", "起飞")),
)
HAND_ACTIONS = {"open_hand", "fist", "peace", "ok_sign", "wave_fingers"}

#: Open-ended Chinese phrases a fixed preset cannot express. They are executed
#: as :meth:`studio.sim.engine.SimStudio.play_keyframes` sequences, so the local
#: engine (no API key) and the LLM track behave the same way.
COMPOSITE_ACTIONS: tuple[tuple[str, tuple[str, ...], str, tuple[dict[str, Any], ...]], ...] = (
    ("bow", ("鞠个躬", "鞠躬", "弯腰行礼", "弯腰", "行个礼"), "鞠躬", (
        {"duration": 0.7, "joints": {"waist_pitch": 0.55, "left_shoulder_roll": 0.4,
                                     "right_shoulder_roll": 0.4, "left_elbow_pitch": 0.35,
                                     "right_elbow_pitch": 0.35}},
        {"duration": 0.6, "joints": {"waist_pitch": 0.9, "left_shoulder_roll": 0.55,
                                     "right_shoulder_roll": 0.55, "left_elbow_pitch": 0.5,
                                     "right_elbow_pitch": 0.5, "head_pitch": 0.3}},
        {"duration": 0.9, "joints": {"waist_pitch": 0.0}},
    )),
    ("salute", ("敬个礼", "敬礼", "行个军礼"), "敬礼", (
        {"duration": 0.5, "joints": {"right_shoulder_roll": 1.05, "right_shoulder_pitch": 0.35,
                                     "right_elbow_pitch": 1.75, "right_wrist_pitch": 0.25}},
        {"duration": 0.7, "joints": {"right_shoulder_roll": 1.15, "right_shoulder_pitch": 0.4,
                                     "right_elbow_pitch": 1.85, "right_wrist_pitch": 0.35}},
        {"duration": 0.5, "joints": {"right_shoulder_roll": 0.0, "right_shoulder_pitch": 0.0,
                                     "right_elbow_pitch": 0.0, "right_wrist_pitch": 0.0}},
    )),
    ("left_arm_wave", ("举起左手", "举左手", "抬左手", "左手举起"), "举起左手挥手", (
        {"duration": 0.6, "joints": {"left_shoulder_roll": 2.15, "left_elbow_pitch": 0.75,
                                     "left_shoulder_pitch": 0.2}},
        {"duration": 0.35, "joints": {"left_shoulder_roll": 2.15, "left_elbow_pitch": 1.15,
                                      "left_wrist_roll": 0.5}},
        {"duration": 0.35, "joints": {"left_shoulder_roll": 2.05, "left_elbow_pitch": 0.45,
                                      "left_wrist_roll": -0.5}},
        {"duration": 0.35, "joints": {"left_shoulder_roll": 2.15, "left_elbow_pitch": 1.15,
                                      "left_wrist_roll": 0.5}},
        {"duration": 0.35, "joints": {"left_shoulder_roll": 2.05, "left_elbow_pitch": 0.45,
                                      "left_wrist_roll": -0.5}},
        {"duration": 0.5, "joints": {"left_shoulder_roll": 2.15, "left_elbow_pitch": 0.8}},
    )),
    ("flamingo", ("金鸡独立", "单脚站立", "单腿站立", "单脚站"), "单脚金鸡独立", (
        {"duration": 0.8, "joints": {"left_hip_pitch": 0.9, "left_knee": 1.25,
                                     "left_ankle_pitch": -0.4, "right_hip_roll": -0.05,
                                     "left_shoulder_roll": 1.2, "right_shoulder_roll": 1.2}},
        {"duration": 1.2, "joints": {"left_hip_pitch": 0.95, "left_knee": 1.3,
                                     "left_ankle_pitch": -0.45, "left_shoulder_roll": 1.35,
                                     "right_shoulder_roll": 1.35}},
    )),
)

#: which robot type owns a preset, for a helpful "switch model first" reply
PRESET_ROBOT_TYPE = {
    **{a: "hand" for a in HAND_ACTIONS},
    "crouch": "quadruped", "sway": "quadruped", "trot": "quadruped",
    "arm_wave": "arm_drone", "hover": "arm_drone",
}
SAMPLE_MODEL_BY_TYPE = {"humanoid": "robotera_l7", "hand": "robotera_xhand_right",
                        "quadruped": "unitree_go2", "arm_drone": "franka_panda"}

SPLIT_RE = re.compile(r"然后|接着|并且|之后|再|并|，|,|；|;|\n")
FILLER_RE = re.compile(r"^(?:请|麻烦|帮我|帮忙|给我|让|把|给|我想|我想要|想要|先|一下|那个|然后|就)+")

MODEL_SWITCH_RE = re.compile(
    r"(?:切换?到|换成|换到|改用|打开|加载|使用|用|切到|跳到|看看|展示)\s*$"
)
GRAVITY_WORDS = {
    "moon": ("月球重力", "月球", "月面重力", "moon"),
    "mars": ("火星重力", "火星", "mars"),
    "earth": ("地球重力", "地球", "正常重力", "标准重力", "earth"),
    "zero_g": ("失重", "零重力", "无重力", "微重力", "zero_g", "太空"),
}
SPEED_SLOW_WORDS = ("放慢", "慢一点", "慢速", "减速", "缓缓", "慢慢")
SPEED_FAST_WORDS = ("加速", "快一点", "快速", "快点")
MODE_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pd_servo", ("pd伺服", "pd 伺服", "pd控制", "pd模式", "切换到pd", "伺服模式")),
    ("free_physics", ("自由重力", "自由落体", "自由物理", "纯物理", "自由落体模式")),
    ("standing_hold", ("站立保持", "保持站立", "站住别倒", "锁住站立", "站立模式")),
    ("paused", ("暂停", "停一下", "先停", "冻结")),
    ("__resume__", ("继续", "恢复播放", "接着动")),
)
LLM_SYSTEM_PROMPT = (
    "你是一个双足/四足机器人 MuJoCo 仿真台的指令编译器。"
    "只输出 JSON，不要输出任何解释或 Markdown。JSON 结构必须是："
    '{{"reply": "中文回复", "model_id": "模型ID或null", "control_mode": "控制模式或null", '
    '"params": {{"gravity_preset": "earth|moon|mars|zero_g|custom 或 null", "speed": 数字或null, '
    '"kp": 数字或null, "kd": 数字或null}}, '
    '"steps": [{{"action": "预设动作ID", "duration": 秒数, "joints": {{"关节名": 弧度值}}}}], '
    '"keyframes": [{{"duration": 秒数, "joints": {{"关节名": 弧度值}}}}], '
    '"label": "动作中文名", "loop": false}}。'
    "可用模型：{models}。可用控制模式：{modes}。每个机型可用的预设动作：{presets}。"
    "当前机型：{current}。当前机型可动关节（真实名称(中文名,最小..最大 弧度)）：{joints}。"
    "强制规则："
    "1) 命中固定预设（站立/挥手/双手举高/踏步/深蹲/扭腰/复位/张手/握拳/比耶/OK 等）时用 steps[].action，"
    "不要为这些动作编造 keyframes；"
    "2) 开放式自由指令（例如「鞠个躬」「举起左手挥三下」「单脚金鸡独立」「敬个礼」「先弯腰再直起来」）"
    "必须输出 keyframes：按时间顺序给出 2~8 个关键帧，每帧 "
    '{{"duration": 秒, "joints": {{"关节名": 弧度}}}}，关节名可以使用上面的真实名称，'
    "也可以使用语义别名（side_role，如 left_shoulder_roll / right_elbow_pitch / waist_pitch / "
    "left_knee / left_hip_pitch / head_yaw），服务端会自动解析并按 jnt_range 裁剪；"
    "动作幅度必须足够大（主要发力关节 >= 0.5 弧度），首尾帧回到 0 或接近 0，"
    "loop 表示是否循环播放，label 是这个自由动作的中文名；"
    "3) 一条指令可以同时包含 model_id / params / steps / keyframes，按此顺序执行；"
    "4) 若指令与机器人无关，把 steps 与 keyframes 都设为空数组并在 reply 里说明。"
)


@dataclass
class NLResult:
    reply: str
    actions: list[dict[str, Any]] = field(default_factory=list)
    params_changed: dict[str, Any] = field(default_factory=dict)
    mode: str = "local"
    steps: list[dict[str, Any]] = field(default_factory=list)
    model_id: str = ""
    warning: str = ""
    understood: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "actions": self.actions,
            "params_changed": self.params_changed,
            "mode": self.mode,
            "steps": self.steps,
            "model_id": self.model_id,
            "warning": self.warning,
            "understood": self.understood,
        }


def _alias_pattern(alias: str) -> re.Pattern[str]:
    """ASCII aliases must not match inside longer identifiers (``g1`` != ``g1234``)."""
    escaped = re.escape(alias)
    if alias.isascii() and any(ch.isalnum() for ch in alias):
        return re.compile(rf"(?<![0-9a-z_]){escaped}(?![0-9a-z_])", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


_MODEL_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (model_id, alias, _alias_pattern(alias))
    for model_id, aliases in MODEL_KEYWORDS.items()
    for alias in aliases
]
_MODEL_PATTERNS.sort(key=lambda item: -len(item[1]))


def split_steps(text: str) -> list[str]:
    parts = [seg.strip() for seg in SPLIT_RE.split(str(text or ""))]
    return [seg for seg in parts if seg]


def _strip_filler(segment: str) -> str:
    return FILLER_RE.sub("", segment).strip()


def detect_model(text: str) -> tuple[str, int] | None:
    lowered = text.lower()
    best: tuple[str, int] | None = None
    for model_id, _alias, pattern in _MODEL_PATTERNS:
        match = pattern.search(lowered)
        if match:
            if best is None or match.start() < best[1]:
                best = (model_id, match.start())
    return best


class NLController:
    """Executes Chinese commands against a :class:`SimStudio`."""

    def __init__(self, studio: Any = None, motions_dir: Path | None = None,
                 studio_getter: Callable[[], Any] | None = None) -> None:
        self._studio = studio
        self._studio_getter = studio_getter
        self.motions_dir = motions_dir

    #: The studio is resolved *live* when a getter is supplied: capturing an
    #: instance once is what let the API run two studios (one bound here, one
    #: rendered), so the NL engine kept animating an invisible double.
    @property
    def studio(self) -> Any:
        if self._studio_getter is not None:
            resolved = self._studio_getter()
            if resolved is not None:
                self._studio = resolved
        return self._studio

    @studio.setter
    def studio(self, value: Any) -> None:
        self._studio = value
        self._studio_getter = None

    # ------------------------------------------------------------------
    # configuration (never exposes the key)
    # ------------------------------------------------------------------
    def load_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "provider": "deepseek",
            "base_url": PROVIDER_PRESETS["deepseek"]["base_url"],
            "model": PROVIDER_PRESETS["deepseek"]["model"],
            "api_key": "",
            "use_llm": True,
            "source": "none",
        }
        try:
            if CONFIG_FILE.exists():
                raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update({k: raw[k] for k in ("provider", "base_url", "model", "api_key", "use_llm")
                                if k in raw and raw[k] is not None})
                    cfg["source"] = "runtime"
        except Exception as exc:  # pragma: no cover - corrupt file
            LOG.warning("读取大模型配置失败：%s", exc)
        env_name = ENV_KEYS.get(str(cfg.get("provider", "deepseek")), "")
        if not cfg.get("api_key") and env_name and os.environ.get(env_name):
            cfg["api_key"] = os.environ[env_name]
            cfg["source"] = "env"
        if not cfg.get("base_url"):
            cfg["base_url"] = PROVIDER_PRESETS.get(str(cfg.get("provider")), {}).get("base_url", "")
        if not cfg.get("model"):
            cfg["model"] = PROVIDER_PRESETS.get(str(cfg.get("provider")), {}).get("model", "")
        return cfg

    @staticmethod
    def _mask(key: str) -> str:
        key = str(key or "")
        if not key:
            return ""
        if len(key) <= 8:
            return "****"
        return f"{key[:4]}…{key[-4:]}"

    def public_config(self) -> dict[str, Any]:
        cfg = self.load_config()
        api_key = str(cfg.get("api_key") or "")
        return {
            "configured": bool(api_key),
            "masked_key": self._mask(api_key),
            "provider": cfg.get("provider", "deepseek"),
            "base_url": cfg.get("base_url", ""),
            "model": cfg.get("model", ""),
            "use_llm": bool(cfg.get("use_llm", True)),
            "source": cfg.get("source", "none"),
            "config_path": str(CONFIG_FILE),
            "providers": [{"id": key, **value} for key, value in PROVIDER_PRESETS.items()],
            "env_vars": list(ENV_KEYS.values()),
        }

    def save_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        cfg = self.load_config()
        provider = str(payload.get("provider") or cfg.get("provider") or "deepseek")
        if provider not in PROVIDER_PRESETS:
            raise ValueError(f"未知服务商: {provider}")
        cfg["provider"] = provider
        if payload.get("base_url"):
            cfg["base_url"] = str(payload["base_url"]).strip().rstrip("/")
        if payload.get("model"):
            cfg["model"] = str(payload["model"]).strip()
        if payload.get("api_key") is not None:
            key = str(payload["api_key"]).strip()
            cfg["api_key"] = key
        if payload.get("use_llm") is not None:
            cfg["use_llm"] = bool(payload["use_llm"])
        if payload.get("clear_key"):
            cfg["api_key"] = ""
        if not cfg.get("base_url"):
            cfg["base_url"] = PROVIDER_PRESETS[provider]["base_url"]
        if not cfg.get("model"):
            cfg["model"] = PROVIDER_PRESETS[provider]["model"]
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(CONFIG_DIR, stat.S_IRWXU)
        except OSError:  # pragma: no cover - platform dependent
            pass
        fd = os.open(str(CONFIG_FILE), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({k: cfg[k] for k in ("provider", "base_url", "model", "api_key", "use_llm")},
                      fh, ensure_ascii=False, indent=2)
        try:
            os.chmod(CONFIG_FILE, 0o600)
        except OSError:  # pragma: no cover
            pass
        return self.public_config()

    # ------------------------------------------------------------------
    # public entry point
    # ------------------------------------------------------------------
    def handle(self, text: str, use_llm: bool | None = None) -> dict[str, Any]:
        text = str(text or "").strip()
        if not text:
            return NLResult(reply="请先说一条指令，例如：切到宇树 G1 并做深蹲",
                            understood=False, mode="local").as_dict()
        cfg = self.load_config()
        want_llm = bool(cfg.get("use_llm", True)) if use_llm is None else bool(use_llm)
        if want_llm and cfg.get("api_key"):
            try:
                result = self._llm_command(text, cfg)
                if result is not None:
                    return result.as_dict()
            except Exception as exc:
                LOG.warning("大模型解析失败，降级到本地引擎：%s: %s", type(exc).__name__, exc)
                fallback = self._local_command(text)
                fallback.mode = "local_fallback"
                fallback.warning = f"大模型增强不可用（{type(exc).__name__}: {exc}），已用本地中文引擎执行"
                return fallback.as_dict()
        return self._local_command(text).as_dict()

    # ------------------------------------------------------------------
    # Track 1: local Chinese engine
    # ------------------------------------------------------------------
    def _local_command(self, text: str) -> NLResult:
        studio = self.studio
        actions: list[dict[str, Any]] = []
        fragments: list[str] = []
        params_changed: dict[str, Any] = {}
        steps: list[dict[str, Any]] = []
        for segment in split_steps(text):
            segment = _strip_filler(segment)
            if not segment:
                continue
            intents = self._segment_intents(segment)
            if not intents:
                continue
            for intent in intents:
                fragment, action, changed = self._execute(intent, segment)
                if fragment:
                    fragments.append(fragment)
                if action:
                    actions.append(action)
                if changed:
                    params_changed.update(changed)
        if not fragments:
            return NLResult(
                reply="这条指令我还没听懂。可以试试：切到宇树 G1 / 向我挥右手 / 月球重力 / 深蹲 / 播放闪身步。",
                actions=[],
                params_changed={},
                mode="local",
                model_id=studio.model_id,
                understood=False,
            )
        reply = "；".join(fragments) + "。"
        return NLResult(reply=reply, actions=actions, params_changed=params_changed,
                        mode="local", steps=steps, model_id=studio.model_id)

    def _segment_intents(self, segment: str) -> list[dict[str, Any]]:
        """Find every intent in one step, ordered by position in the sentence."""
        lowered = segment.lower()
        intents: list[dict[str, Any]] = []
        model_hit = detect_model(segment)
        if model_hit is not None:
            model_id, pos = model_hit
            intents.append({"kind": "model", "model_id": model_id, "pos": pos})
        motion_hit = self._detect_motion(segment)
        if motion_hit is not None:
            intents.append({"kind": "motion", **motion_hit})
        for action_id, phrases in ACTION_PHRASES:
            for phrase in phrases:
                pos = lowered.find(phrase.lower())
                if pos >= 0:
                    intents.append({"kind": "action", "action_id": action_id, "pos": pos,
                                    "phrase": phrase})
                    break
        # open-ended poses a fixed preset cannot express -> keyframe sequence
        composites: list[dict[str, Any]] = []
        for composite_id, phrases, label, frames in COMPOSITE_ACTIONS:
            for phrase in phrases:
                pos = lowered.find(phrase.lower())
                if pos >= 0:
                    composites.append({"kind": "composite", "composite_id": composite_id,
                                       "label": label, "frames": list(frames), "pos": pos,
                                       "phrase": phrase})
                    break
        intents.extend(composites)
        # "向我挥右手" / "挥左手" -- a wave aimed at one side. Skipped when the
        # step already matched a free-form arm pose ("举起左手挥三下"), which
        # would otherwise be overwritten by the generic wave preset.
        wave_side = re.search(r"挥(一下)?(?:向)?(左|右)手|(左|右)手挥", segment)
        if wave_side and not composites and not any(
                i["kind"] == "action" and i["action_id"] == "wave" for i in intents):
            side = "left" if "左" in wave_side.group(0) else "right"
            intents.append({"kind": "action", "action_id": "wave", "pos": wave_side.start(),
                            "side": side, "phrase": wave_side.group(0)})
        intents.extend(self._detect_joint_adjust(segment))
        intents.extend(self._detect_params(segment))
        # "恢复默认站立" means reset, not reset + stand: a reset phrase swallows
        # the weaker action phrases of the same step.
        resets = [i for i in intents if i["kind"] == "action" and i.get("action_id") == "reset"
                  and str(i.get("phrase", "")).startswith(("恢复", "复位", "重置", "回到"))]
        if resets:
            intents = [i for i in intents
                       if i["kind"] != "action" or i.get("action_id") == "reset"]
        # de-duplicate identical intents that matched two phrases
        seen: set[tuple[Any, ...]] = set()
        unique: list[dict[str, Any]] = []
        for intent in sorted(intents, key=lambda i: i.get("pos", 0)):
            key = (intent["kind"], intent.get("action_id"), intent.get("role"),
                   intent.get("param"), intent.get("motion_id"), intent.get("composite_id"))
            if key in seen:
                continue
            seen.add(key)
            unique.append(intent)
        return unique

    def _detect_motion(self, segment: str) -> dict[str, Any] | None:
        for motion in self.studio.available_motions():
            name = str(motion.get("name") or "").strip()
            candidates = [name, name.replace("演示", ""), str(motion.get("motion_id", "")).split("_")[0]]
            for cand in candidates:
                if cand and len(cand) >= 2 and cand in segment:
                    speed = self._detect_speed_value(segment)
                    return {"motion_id": motion["motion_id"], "pos": segment.find(cand),
                            "name": name, "speed": speed}
        return None

    def _detect_speed_value(self, segment: str) -> float | None:
        match = re.search(r"(\d+(?:\.\d+)?)\s*(?:倍速|倍|倍速度)", segment)
        if match:
            return float(match.group(1))
        if any(word in segment for word in ("两倍", "二倍")):
            return 2.0
        if any(word in segment for word in SPEED_SLOW_WORDS):
            return 0.5
        if any(word in segment for word in SPEED_FAST_WORDS):
            return 1.5
        return None

    def _detect_joint_adjust(self, segment: str) -> list[dict[str, Any]]:
        intents: list[dict[str, Any]] = []
        side = "left" if "左" in segment else "right" if "右" in segment else None
        small = 0.15 if any(word in segment for word in ("一点", "稍微", "一点点")) else 0.3
        if re.search(r"(?:手臂|双手|双臂|胳膊|手)(?:抬高|举高|抬起来|向上)", segment):
            intents.append({"kind": "joints", "role": "shoulder_roll", "amount": small,
                            "side": side, "pos": segment.find("抬")})
        elif re.search(r"(?:手臂|双手|双臂|胳膊)(?:张开|打开|分开)", segment):
            intents.append({"kind": "joints", "role": "shoulder_roll", "amount": small * 1.6,
                            "side": None, "pos": segment.find("张")})
        elif re.search(r"头(?:向|往)?左", segment):
            intents.append({"kind": "joints", "role": "head_yaw", "amount": 0.35,
                            "side": None, "pos": segment.find("头")})
        elif re.search(r"头(?:向|往)?右", segment):
            intents.append({"kind": "joints", "role": "head_yaw", "amount": -0.35,
                            "side": None, "pos": segment.find("头")})
        elif re.search(r"(?:左腿|右腿|腿)(?:抬高|抬起来|抬起|向上)", segment):
            intents.append({"kind": "joints", "role": "hip_pitch", "amount": 0.35,
                            "side": side, "pos": segment.find("腿")})
        return intents

    def _detect_params(self, segment: str) -> list[dict[str, Any]]:
        intents: list[dict[str, Any]] = []
        lowered = segment.lower()
        for preset, words in GRAVITY_WORDS.items():
            for word in words:
                pos = lowered.find(word.lower())
                if pos >= 0:
                    intents.append({"kind": "params", "param": "gravity", "value": preset, "pos": pos})
                    break
        speed = self._detect_speed_value(segment)
        if speed is not None and re.search(r"倍速|放慢|加速|慢一点|快一点|速度", segment):
            intents.append({"kind": "params", "param": "speed", "value": speed,
                            "pos": segment.find("速") if "速" in segment else 0})
        stiff = re.search(r"刚度\s*(?:设为|调到|调成|设置成|=)?\s*(\d+(?:\.\d+)?)", segment)
        if stiff:
            intents.append({"kind": "params", "param": "kp", "value": float(stiff.group(1)),
                            "pos": stiff.start()})
        elif "刚度" in segment:
            up = any(word in segment for word in ("调高", "提高", "增大", "高一点"))
            intents.append({"kind": "params", "param": "kp", "value": "up" if up else "down",
                            "pos": segment.find("刚度")})
        damp = re.search(r"阻尼\s*(?:设为|调到|调成|设置成|=)?\s*(\d+(?:\.\d+)?)", segment)
        if damp:
            intents.append({"kind": "params", "param": "kd", "value": float(damp.group(1)),
                            "pos": damp.start()})
        elif "阻尼" in segment:
            up = any(word in segment for word in ("调高", "提高", "增大", "高一点"))
            intents.append({"kind": "params", "param": "kd", "value": "up" if up else "down",
                            "pos": segment.find("阻尼")})
        for mode, words in MODE_WORDS:
            for word in words:
                pos = lowered.find(word.lower())
                if pos >= 0:
                    intents.append({"kind": "mode", "mode": mode, "pos": pos})
                    break
        return intents

    def _execute(self, intent: dict[str, Any], segment: str) -> tuple[str, dict[str, Any] | None,
                                                                  dict[str, Any]]:
        studio = self.studio
        kind = intent["kind"]
        if kind == "model":
            model_id = intent["model_id"]
            if model_id == studio.model_id:
                return f"当前已是「{MODEL_BY_ID[model_id].name}」", None, {}
            studio.load_model(model_id)
            return f"已切换到「{MODEL_BY_ID[model_id].name}」（{CONTROL_MODE_LABELS[studio.control_mode]}）", \
                {"type": "load_model", "model_id": model_id}, {}
        if kind == "action":
            return self._run_action(intent, segment)
        if kind == "composite":
            return self._run_composite(intent)
        if kind == "joints":
            applied = studio.nudge_roles(intent["role"], float(intent["amount"]),
                                         side=intent.get("side"))
            names = applied.get("applied", {})
            if not names:
                return f"当前机型「{MODEL_BY_ID[studio.model_id].name}」没有对应的可调关节", \
                    None, {}
            first = next(iter(names))
            return f"已微调 {len(names)} 个关节（{first}）", \
                {"type": "joints", **intent, "applied": names}, {}
        if kind == "params":
            return self._run_params(intent)
        if kind == "mode":
            mode = intent["mode"]
            if mode == "__resume__":
                mode = "standing_hold"
            studio.set_mode(mode)
            return f"控制模式切换为「{CONTROL_MODE_LABELS[mode]}」", \
                {"type": "mode", "control_mode": mode}, {}
        if kind == "motion":
            speed = intent.get("speed")
            payload = studio.play_motion(intent["motion_id"],
                                         speed=speed if speed else studio.speed, loop=True)
            act = payload["active_action"]
            speed_text = f"{payload['active_action']['speed']:g} 倍速" if speed else "当前速度"
            return (f"正在以{speed_text}播放动作「{payload['motion']['name']}」"
                    f"（{payload['motion']['frames']} 帧 / {payload['motion']['duration']:.1f}s）"), \
                {"type": "motion", **payload["motion"]}, {}
        return "", None, {}

    def _run_action(self, intent: dict[str, Any], segment: str) -> tuple[str, dict[str, Any] | None,
                                                                        dict[str, Any]]:
        studio = self.studio
        action_id = str(intent["action_id"])
        # a hand gesture on a humanoid: open the matching dexterous hand first
        if action_id in HAND_ACTIONS and robot_type_of(studio.model_id) != "hand":
            target = "robotera_xhand_left" if intent.get("side") == "left" or "左手" in segment \
                else "robotera_xhand_right"
            studio.load_model(target)
        presets = {p["id"] for p in studio.get_presets()}
        if action_id not in presets:
            hint = PRESET_ROBOT_TYPE.get(action_id)
            if hint:
                sample = SAMPLE_MODEL_BY_TYPE.get(hint, "")
                name = MODEL_BY_ID[sample].name if sample in MODEL_BY_ID else hint
                return (f"当前机型「{MODEL_BY_ID[studio.model_id].name}」没有这个动作，"
                        f"请先切换到{name}（例如：切到 {sample}）"), None, {}
            return "", None, {}
        speed = 1.0
        if any(word in segment for word in ("慢慢", "缓慢", "慢一点")):
            speed = 0.6
        payload = studio.play_action(action_id, loop=True, speed=speed)
        act = payload["active_action"]
        text = "已恢复默认站立姿态" if action_id == "reset" else f"执行「{act['label']}」"
        return text, {"type": "action", "action_id": action_id,
                      "label": act["label"], "speed": speed}, {}

    def _run_composite(self, intent: dict[str, Any]) -> tuple[str, dict[str, Any] | None,
                                                              dict[str, Any]]:
        """Play one open-ended pose as a keyframe sequence."""
        studio = self.studio
        label = str(intent.get("label") or "自定义动作")
        if robot_type_of(studio.model_id) != "humanoid":
            return (f"当前机型「{MODEL_BY_ID[studio.model_id].name}」不是人形机器人，"
                    f"无法执行「{label}」，请先切换到人形机型（例如 L7）"), None, {}
        payload = studio.play_keyframes(intent["frames"], label=label, loop=False)
        return (f"执行自由动作「{label}」（{payload['keyframes']} 段关键帧 / "
                f"{payload['duration']:.1f}s）"), \
            {"type": "keyframes", "action_id": str(intent.get("composite_id") or "keyframes"),
             "label": label, "keyframes": payload["keyframes"],
             "duration": payload["duration"]}, {}

    def _run_params(self, intent: dict[str, Any]) -> tuple[str, dict[str, Any] | None,
                                                           dict[str, Any]]:
        studio = self.studio
        param = intent["param"]
        value = intent["value"]
        if param == "gravity":
            params = studio.set_params(gravity_preset=str(value))
            return f"重力切换为「{GRAVITY_LABELS.get(str(value), value)}」({params['gravity_z']} m/s²)", \
                {"type": "params", "params": params}, {"gravity_preset": value}
        if param == "speed":
            params = studio.set_params(speed=float(value))
            return f"速度设为 {params['speed']:g} 倍", {"type": "params", "params": params}, \
                {"speed": params["speed"]}
        if param == "kp":
            kp = float(value) if isinstance(value, (int, float)) else \
                (studio.kp * 1.25 if value == "up" else studio.kp * 0.8)
            params = studio.set_params(kp=kp)
            return f"刚度 Kp 调整为 {params['kp']:g}", {"type": "params", "params": params}, \
                {"kp": params["kp"]}
        if param == "kd":
            kd = float(value) if isinstance(value, (int, float)) else \
                (studio.kd * 1.25 if value == "up" else studio.kd * 0.8)
            params = studio.set_params(kd=kd)
            return f"阻尼 Kd 调整为 {params['kd']:g}", {"type": "params", "params": params}, \
                {"kd": params["kd"]}
        return "", None, {}

    # ------------------------------------------------------------------
    # Track 2: optional LLM plan
    # ------------------------------------------------------------------
    def _llm_command(self, text: str, cfg: dict[str, Any]) -> NLResult | None:
        base_url = str(cfg.get("base_url") or "").rstrip("/")
        if not base_url:
            raise ValueError("未配置 base_url")
        url = base_url + "/chat/completions"
        plan = self._call_llm(url, str(cfg.get("api_key")), str(cfg.get("model") or ""), text)
        return self._apply_llm_plan(plan, text)

    def _joint_catalog(self, limit: int = 40) -> str:
        """Compact ``name(中文名,min..max)`` list for the system prompt."""
        studio = self.studio
        try:
            atoms = studio.joint_list()
        except Exception:  # pragma: no cover - studio without joints
            return "（无）"
        entries: list[str] = []
        for atom in atoms:
            if atom.get("finger") or atom.get("group") == "hand":
                continue
            entries.append(f"{atom['name']}({atom['label_zh']},{atom['min']}..{atom['max']})")
            if len(entries) >= limit:
                break
        return "，".join(entries) if entries else "（无）"

    def _call_llm(self, url: str, api_key: str, model: str, text: str) -> dict[str, Any]:
        studio = self.studio
        presets = ", ".join(f"{p['id']}({p['label']})" for p in studio.get_presets())
        system = LLM_SYSTEM_PROMPT.format(
            models=", ".join(MODEL_BY_ID.keys()),
            modes=", ".join(CONTROL_MODES),
            presets=presets,
            current=f"{studio.model_id}（{robot_type_of(studio.model_id)}）",
            joints=self._joint_catalog(),
        )
        payload = {
            "model": model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except Exception as exc:  # pragma: no cover - provider shape
            raise RuntimeError(f"响应缺少 choices: {str(body)[:200]}") from exc
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```[a-zA-Z]*\n?|```$", "", content).strip()
        return json.loads(content)

    def _apply_llm_plan(self, plan: dict[str, Any], text: str) -> NLResult:
        if not isinstance(plan, dict):
            raise ValueError("大模型返回的不是 JSON 对象")
        studio = self.studio
        actions: list[dict[str, Any]] = []
        params_changed: dict[str, Any] = {}
        steps_applied: list[dict[str, Any]] = []
        model_id = plan.get("model_id")
        if isinstance(model_id, str) and model_id in MODEL_BY_ID and model_id != studio.model_id:
            studio.load_model(model_id)
            actions.append({"type": "load_model", "model_id": model_id})
        mode = plan.get("control_mode")
        if isinstance(mode, str) and mode in CONTROL_MODES:
            studio.set_mode(mode)
            actions.append({"type": "mode", "control_mode": mode})
        params = plan.get("params") or {}
        if isinstance(params, dict):
            allowed = {k: params[k] for k in ("gravity_preset", "gravity_z", "speed", "kp", "kd")
                       if params.get(k) is not None}
            if allowed:
                changed = studio.set_params(**{k: float(v) if k != "gravity_preset" else str(v)
                                               for k, v in allowed.items()})
                params_changed.update({k: changed[k] for k in allowed if k in changed})
                actions.append({"type": "params", "params": changed})
        steps = plan.get("steps") or []
        if not isinstance(steps, list):
            raise ValueError("steps 必须是数组")
        # A free-form plan may carry the keyframe sequence at the top level.
        top_applied = self._apply_keyframes(plan.get("keyframes"), plan.get("label"),
                                            plan.get("loop", False))
        if top_applied is not None:
            actions.append(top_applied)
            steps_applied.append(top_applied)
        for step in steps[:8]:
            if not isinstance(step, dict):
                continue
            applied: dict[str, Any] = {"type": "step"}
            action_id = step.get("action")
            if isinstance(action_id, str) and action_id in {p["id"] for p in studio.get_presets()}:
                duration = step.get("duration")
                payload = studio.play_action(
                    action_id, loop=True,
                    duration=float(duration) if isinstance(duration, (int, float)) and duration > 0 else None,
                )
                applied.update({"action_id": action_id, "label": payload["active_action"]["label"]})
            joints = step.get("joints")
            if isinstance(joints, dict):
                clipped = studio.set_joints({str(k): float(v) for k, v in joints.items()
                                             if isinstance(v, (int, float))}, keep_action=True)
                applied["joints"] = clipped.get("applied", {})
            step_applied = self._apply_keyframes(step.get("keyframes"),
                                                 step.get("label") or plan.get("label"),
                                                 step.get("loop", plan.get("loop", False)))
            if step_applied is not None:
                applied.update(step_applied)
            if len(applied) > 1:
                actions.append(applied)
                steps_applied.append(applied)
        reply = plan.get("reply")
        if not isinstance(reply, str) or not reply.strip():
            reply = "已按大模型解析结果执行：" + "；".join(
                a.get("label") or a.get("type", "") for a in actions) if actions else "没有可执行的步骤"
        return NLResult(reply=reply.strip(), actions=actions, params_changed=params_changed,
                        mode="llm", steps=steps_applied, model_id=studio.model_id)

    def _apply_keyframes(self, keyframes: Any, label: Any, loop: Any) -> dict[str, Any] | None:
        """Play one ``keyframes`` block, or return ``None`` when there is none."""
        if isinstance(keyframes, dict):
            keyframes = keyframes.get("keyframes") or keyframes.get("frames")
        if not isinstance(keyframes, list) or not keyframes:
            return None
        payload = self.studio.play_keyframes(
            keyframes, label=str(label or "自定义动作"), loop=bool(loop))
        return {
            "type": "keyframes",
            "label": payload["active_action"]["label"],
            "keyframes": payload["keyframes"],
            "duration": payload["duration"],
            "joints": payload["joint_labels"],
        }

    # ------------------------------------------------------------------
    # suggestions for the console UI
    # ------------------------------------------------------------------
    def suggestions(self, limit: int = 10) -> list[str]:
        studio = self.studio
        robot_type = robot_type_of(studio.model_id)
        common = [
            "切换到月球重力并做深蹲",
            "放慢到 0.5 倍速",
            "切换到 PD 伺服",
            "恢复默认站立",
            "切到宇树 G1",
            "把刚度设为 200",
            "自由重力",
        ]
        by_type = {
            "humanoid": ["让 L7 站稳向我挥右手", "先挥手再深蹲", "原地踏步", "扭腰热身"],
            "hand": ["张开五指", "把右手张开再慢慢握拳", "比耶", "OK 手势"],
            "quadruped": ["小跑两步", "趴下", "左右摇摆"],
            "arm_drone": ["挥臂演示", "悬停演示", "归位"],
        }
        motions = [f"播放{m['name'].replace('演示', '')}" for m in studio.available_motions()[:2]]
        pool = by_type.get(robot_type, []) + common + motions
        seen: list[str] = []
        for item in pool:
            if item not in seen:
                seen.append(item)
        return seen[: max(1, int(limit))]
    # ------------------------------------------------------------------


def mask_key(key: str) -> str:
    return NLController._mask(key)


__all__ = [
    "CONFIG_DIR", "CONFIG_FILE", "MODEL_KEYWORDS", "NLController", "NLResult",
    "PROVIDER_PRESETS", "mask_key", "split_steps",
]
