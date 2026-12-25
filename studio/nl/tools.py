"""OpenAI-compatible Simulator Tool-Calling Registry & Safe Executor for V3.

Exposes 12 real MuJoCo simulator tools (``SIM_TOOLS``) and ``SimToolExecutor``
that acquires ``studio.lock`` strictly around brief live mutations/reads while
running multi-second A/B experiments and motion feasibility showdowns on
isolated ephemeral ``SimStudio`` instances so the live 60fps viewport never
stutters.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

from studio.core.config import MOTIONS_DIR, finite_float
from studio.core.registry import MODEL_BY_ID
from studio.sim.curriculum import (
    _execute_single_variant,
    apply_environment_to_studio,
    compute_sim_telemetry,
    run_ab_experiment,
)
from studio.sim.engine import CONTROL_MODES

#: 12 OpenAI-compatible function-calling tool schemas for DeepSeek / OpenAI.
SIM_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_sim_telemetry",
            "description": "读取当前 MuJoCo 仿真台的实时物理遥测指标（质心高度 base_z、是否摔倒 fell、躯干倾角 tilt_deg、双足接触力 left/right_grf_n、峰值力矩 peak_torque_nm、自碰撞数、当前环境与 PD 参数等）。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_robot_model",
            "description": "切换并加载 21 款已注册机器人模型之一（如 robotera_l7, robotera_star1, unitree_g1, unitree_h1, robotera_xhand_right, unitree_go2, franka_panda 等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "机器人模型 ID（如 robotera_l7, unitree_g1, robotera_xhand_right, unitree_go2）。",
                    },
                    "control_mode": {
                        "type": "string",
                        "enum": list(CONTROL_MODES),
                        "description": "可选：加载后的初始控制模式（standing_hold / pd_servo / free_physics / paused）。",
                    },
                },
                "required": ["model_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_pd_gains",
            "description": "实时调节关节空间 PD 控制器的刚度 Kp、阻尼 Kd 或仿真回放倍速 speed。",
            "parameters": {
                "type": "object",
                "properties": {
                    "kp": {"type": "number", "description": "比例刚度 Kp（建议范围 10~400，典型值 120~180）。"},
                    "kd": {"type": "number", "description": "微分阻尼 Kd（建议范围 0.5~40，典型值 8~16）。"},
                    "speed": {"type": "number", "description": "仿真时间倍速（0.25~2.0）。"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_physics_environment",
            "description": "设置物理世界环境：星球重力预设（earth/moon/mars/jupiter/zero_g）、自定义重力、地面材质/摩擦系数（asphalt/rubber/wet_tile/ice）、坡度角与侧风。",
            "parameters": {
                "type": "object",
                "properties": {
                    "gravity_preset": {
                        "type": "string",
                        "enum": ["earth", "moon", "mars", "jupiter", "zero_g", "custom"],
                        "description": "星球重力预设。",
                    },
                    "gravity_z": {"type": "number", "description": "自定义 Z 轴重力加速度 (m/s²)，例如 -9.81 或 -1.62。"},
                    "surface_preset": {
                        "type": "string",
                        "enum": ["asphalt", "rubber", "wet_tile", "ice"],
                        "description": "地面材质预设（决定静/动摩擦系数 μ）。",
                    },
                    "friction_mu": {"type": "number", "description": "自定义地面摩擦系数 μ（如 0.05 冰面、0.95 柏油）。"},
                    "slope_deg": {"type": "number", "description": "等效地面斜坡倾角（度，-30~30）。"},
                    "wind_n": {"type": "number", "description": "持续侧向风力（N，-150~150）。"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_control_mode",
            "description": "切换仿真控制模式：standing_hold（运动学站立保持）、pd_servo（真物理闭环 PD+WBC）、free_physics（无控自由物理）或 paused（暂停）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "control_mode": {
                        "type": "string",
                        "enum": list(CONTROL_MODES),
                        "description": "目标控制模式。",
                    },
                },
                "required": ["control_mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_overlays",
            "description": "开关 3D 物理可视化叠加层：足底接触力矢量、接触点、质心 CoM 投影、关节坐标轴、碰撞包络体。",
            "parameters": {
                "type": "object",
                "properties": {
                    "contact_forces": {"type": "boolean", "description": "是否显示接触力矢量。"},
                    "contact_points": {"type": "boolean", "description": "是否显示接触点。"},
                    "com": {"type": "boolean", "description": "是否显示质心 CoM 投影。"},
                    "joint_axes": {"type": "boolean", "description": "是否显示关节旋转轴。"},
                    "collision_hulls": {"type": "boolean", "description": "是否显示简化碰撞体包络。"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "focus_camera_on_joint",
            "description": "高亮并聚焦 3D 视口相机到指定连杆/关节（支持中英文名如 左膝/手腕/脚底/left_knee_link），或切换标准视角预设。",
            "parameters": {
                "type": "object",
                "properties": {
                    "body_name": {"type": "string", "description": "要高亮聚焦的连杆或关节名称（如 left_knee, right_wrist, 膝盖, 脚底, 躯干）。"},
                    "preset": {
                        "type": "string",
                        "enum": ["hero", "front", "side", "back", "top", "reset"],
                        "description": "可选：标准视角预设。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_action_or_motion",
            "description": "播放内置预设动作（stand/wave/hands_up/march/squat/twist/reset/open_hand/fist 等）或动作库中的录制动作（如 闪身步）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action_id": {"type": "string", "description": "内置预设动作 ID（如 wave, squat, march, sidestep, stand, reset）。"},
                    "motion_id": {"type": "string", "description": "动作库中的录制动作 ID 或中文名称（如 闪身步）。"},
                    "loop": {"type": "boolean", "description": "是否循环播放，默认 true。"},
                    "speed": {"type": "number", "description": "播放倍速（0.25~2.0）。"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_push_perturbation",
            "description": "向机器人躯干施加真实物理外力推击冲量（会自动切入真物理 pd_servo 模式）并返回推击后的实时平衡响应。",
            "parameters": {
                "type": "object",
                "properties": {
                    "force_n": {"type": "number", "description": "推力大小（牛顿 N，建议 20~200）。"},
                    "direction_deg": {"type": "number", "description": "推力水平方向角（度：0=向前, 90=向左侧, 180=向后, 270=向右侧）。"},
                    "duration_s": {"type": "number", "description": "推力持续时间（秒，默认 0.14）。"},
                },
                "required": ["force_n", "direction_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "throw_physics_ball",
            "description": "朝机器人发射一颗真实物理软球撞击以检验抗冲击能力（若当前引擎无实体球池则自动换算为等效物理冲量碰撞）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "mass_kg": {"type": "number", "description": "软球质量（kg，默认 3.0，范围 0.5~10）。"},
                    "speed_mps": {"type": "number", "description": "撞击初速度（m/s，默认 6.0，范围 1~15）。"},
                    "azimuth_deg": {"type": "number", "description": "来球方位角（度，默认 45）。"},
                    "elevation_deg": {"type": "number", "description": "来球仰角（度，默认 10）。"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_ab_comparison",
            "description": "在隔离 MuJoCo 物理实例上运行成对 A/B 参数对照实验（如低 Kp vs 高 Kp、地球 vs 月球、柏油 vs 冰面、轻推 vs 重推），返回量化指标、曲线与对比卡片 comparison_card。",
            "parameters": {
                "type": "object",
                "properties": {
                    "module_id": {
                        "type": "string",
                        "description": "可选：课程关卡 ID（lab_physics_mjcf / lab_pd_control / lab_wholebody_ik / lab_dexterous_hand / lab_video_retarget / lab_rl_sim2sim）。",
                    },
                    "experiment_id": {"type": "string", "description": "可选：内置对照实验 ID。"},
                    "label_a": {"type": "string", "description": "可选：自定义方案 A 名称。"},
                    "config_a": {
                        "type": "object",
                        "description": "可选：自定义方案 A 配置，可包含 control_mode, kp, kd, gravity_preset, gravity_z, surface_preset, friction_mu, action, push 等。",
                    },
                    "label_b": {"type": "string", "description": "可选：自定义方案 B 名称。"},
                    "config_b": {
                        "type": "object",
                        "description": "可选：自定义方案 B 配置。",
                    },
                    "probe_action": {"type": "string", "description": "可选：两组共同执行的测试动作（如 squat, march, stand）。"},
                    "push_force_n": {"type": "number", "description": "可选：两组共同承受的侧向推力（N）。"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_motion_feasibility",
            "description": "对指定视频重定向动作运行「运动学参考 vs 真物理闭环」Showdown 物理可行性诊断，输出 0~100 可行性评分、关节 RMSE、倾角、力矩饱和率、根因与调参建议。",
            "parameters": {
                "type": "object",
                "properties": {
                    "motion_id": {"type": "string", "description": "可选：动作 ID 或中文名称（如 闪身步），省略时自动选择当前或首个动作。"},
                    "controller": {
                        "type": "string",
                        "enum": ["pd_wbc", "pd_only"],
                        "description": "评估所用物理控制器（pd_wbc=全身平衡闭环，pd_only=裸 PD）。",
                    },
                    "kp": {"type": "number", "description": "可选：测试刚度 Kp（默认 140）。"},
                    "kd": {"type": "number", "description": "可选：测试阻尼 Kd（默认 12）。"},
                },
                "required": [],
            },
        },
    },
]

_BODY_ALIASES_ZH: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("左膝", ("left_knee", "l_knee", "left_shin", "left_calf")),
    ("右膝", ("right_knee", "r_knee", "right_shin", "right_calf")),
    ("膝盖", ("left_knee", "right_knee", "knee")),
    ("左踝", ("left_ankle", "l_ankle", "left_foot")),
    ("右踝", ("right_ankle", "r_ankle", "right_foot")),
    ("脚底", ("left_ankle", "left_foot", "right_ankle", "right_foot", "foot")),
    ("脚踝", ("left_ankle", "right_ankle", "ankle")),
    ("左手腕", ("left_wrist", "l_wrist", "left_hand")),
    ("右手腕", ("right_wrist", "r_wrist", "right_hand")),
    ("手腕", ("left_wrist", "right_wrist", "wrist", "hand")),
    ("左肘", ("left_elbow", "l_elbow")),
    ("右肘", ("right_elbow", "r_elbow")),
    ("肘", ("left_elbow", "right_elbow", "elbow")),
    ("左肩", ("left_shoulder", "l_shoulder")),
    ("右肩", ("right_shoulder", "r_shoulder")),
    ("肩", ("left_shoulder", "right_shoulder", "shoulder")),
    ("左髋", ("left_hip", "l_hip")),
    ("右髋", ("right_hip", "r_hip")),
    ("髋", ("left_hip", "right_hip", "hip")),
    ("腰", ("waist", "torso", "pelvis")),
    ("躯干", ("torso", "pelvis", "base", "trunk")),
    ("骨盆", ("pelvis", "base", "trunk")),
    ("质心", ("pelvis", "torso", "base")),
    ("头", ("head", "neck")),
)


def _normalize_variant_config(
    label: str | None,
    raw_cfg: dict[str, Any] | None,
    probe_action: str | None = None,
    push_force_n: float | None = None,
) -> dict[str, Any] | None:
    if raw_cfg is None and label is None and probe_action is None and push_force_n is None:
        return None
    src = dict(raw_cfg or {})
    out: dict[str, Any] = {}
    if label:
        out["label"] = str(label)
    elif src.get("label"):
        out["label"] = str(src["label"])

    if src.get("model_id"):
        out["model_id"] = str(src["model_id"])
    if src.get("control_mode"):
        out["control_mode"] = str(src["control_mode"])
    if src.get("kind"):
        out["kind"] = str(src["kind"])
    if src.get("disable_wbc") is not None:
        out["disable_wbc"] = bool(src["disable_wbc"])

    params = dict(src.get("params") or {})
    for k in ("gravity_preset", "gravity_z", "speed", "kp", "kd"):
        if k in src and src[k] is not None and k not in params:
            params[k] = src[k]
    if params:
        out["params"] = params

    env = dict(src.get("environment") or {})
    for k in ("surface_preset", "friction_mu", "slope_deg", "wind_n"):
        if k in src and src[k] is not None and k not in env:
            env[k] = src[k]
    if env:
        out["environment"] = env

    action = src.get("action") or probe_action
    if action:
        out["action"] = str(action)

    push = dict(src.get("push") or {})
    if push_force_n is not None and not push.get("force_n"):
        pf = finite_float(push_force_n, "push_force_n", lo=0.0, hi=400.0)
        if pf > 0:
            push["force_n"] = pf
            push.setdefault("direction_deg", 90.0)
            push.setdefault("duration_s", 0.14)
            push.setdefault("at_s", 0.16)
    elif src.get("push_force_n") is not None and not push.get("force_n"):
        pf = finite_float(src["push_force_n"], "push_force_n", lo=0.0, hi=400.0)
        if pf > 0:
            push["force_n"] = pf
            push.setdefault("direction_deg", 90.0)
            push.setdefault("duration_s", 0.14)
            push.setdefault("at_s", 0.16)
    if push:
        out["push"] = push

    if isinstance(src.get("ik_drag"), dict):
        out["ik_drag"] = dict(src["ik_drag"])
    return out


def _ab_to_comparison_card(ab: dict[str, Any]) -> dict[str, Any]:
    ma = ab.get("metrics_a") or {}
    mb = ab.get("metrics_b") or {}
    va = ab.get("variant_a") or {}
    vb = ab.get("variant_b") or {}
    primary = str(ab.get("primary_metric") or "max_tilt_deg")

    metric_specs = [
        ("survived", "是否站稳", ""),
        ("feasibility_score", "物理可行性评分", "/100"),
        ("final_ik_error_cm", "末端 IK 误差", "cm"),
        ("com_shift_cm", "质心偏移", "cm"),
        ("joint_limit_hits", "限位触顶关节数", "个"),
        ("max_tilt_deg", "最大躯干倾角", "°"),
        ("oscillation_std_deg", "倾角震荡标准差", "°"),
        ("base_z_drop_m", "重心最大下坠", "m"),
        ("slip_disp_m", "足底水平滑移", "m"),
        ("peak_torque_nm", "峰值关节力矩", "N·m"),
        ("peak_grf_n", "峰值地面反力 GRF", "N"),
        ("recovery_time_s", "恢复耗时", "s"),
        ("joint_rmse_deg", "关节追踪 RMSE", "°"),
    ]
    rows: list[dict[str, Any]] = []
    for key, label, unit in metric_specs:
        if key in ma and key in mb:
            # Skip uninformative all-zero rows unless primary
            if key != primary and ma[key] == 0 and mb[key] == 0 and key in ("slip_disp_m", "final_ik_error_cm", "com_shift_cm", "joint_limit_hits"):
                continue
            rows.append({
                "key": key,
                "label": label,
                "unit": unit,
                "a": ma[key],
                "b": mb[key],
                "delta": (ab.get("deltas") or {}).get(key),
                "primary": key == primary,
            })

    return {
        "kind": "ab_comparison",
        "module_id": ab.get("module_id"),
        "experiment_id": ab.get("experiment_id"),
        "title": ab.get("title"),
        "description": ab.get("description"),
        "model_id": ab.get("model_id"),
        "label_a": va.get("label", "方案 A"),
        "label_b": vb.get("label", "方案 B"),
        "metrics_a": ma,
        "metrics_b": mb,
        "rows": rows[:8],
        "curves_a": va.get("curves") or {},
        "curves_b": vb.get("curves") or {},
        "winner": ab.get("winner"),
        "winner_label": ab.get("winner_label"),
        "winner_note": ab.get("winner_note"),
        "engineering_takeaway": ab.get("engineering_takeaway"),
    }


#: Agent-to-Sim-to-Real research tool names provided by ``studio.agent.research_tools``.
def _load_research_tools_module() -> Any | None:
    """Lazily import ``studio.agent.research_tools`` without failing standalone imports."""
    try:
        from studio.agent import research_tools  # noqa: PLC0415

        return research_tools
    except ModuleNotFoundError as exc:
        if exc.name in ("studio.agent", "studio.agent.research_tools"):
            return None
        raise


def _extract_research_tool_schemas(mod: Any) -> list[dict[str, Any]]:
    raw = getattr(mod, "RESEARCH_TOOLS", None)
    if not isinstance(raw, (list, tuple)):
        return []
    return [t for t in raw if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict)]


def get_all_agent_tools() -> list[dict[str, Any]]:
    """Return all 12 core ``SIM_TOOLS`` plus all 19 ``RESEARCH_TOOLS``."""
    merged: list[dict[str, Any]] = list(SIM_TOOLS)
    seen: set[str] = {
        str((t.get("function") or {}).get("name") or "")
        for t in merged
        if isinstance(t, dict)
    }
    mod = _load_research_tools_module()
    if mod is not None:
        for tool in _extract_research_tool_schemas(mod):
            name = str((tool.get("function") or {}).get("name") or "")
            if name and name not in seen:
                seen.add(name)
                merged.append(tool)
    return merged


RESEARCH_TOOL_NAMES: tuple[str, ...] = tuple(
    str((t.get("function") or {}).get("name") or "")
    for t in (_extract_research_tool_schemas(_load_research_tools_module()) if _load_research_tools_module() else [])
)


class SimToolExecutor:
    """Executes the 12 core MuJoCo simulator tools plus Agent-to-Sim-to-Real research tools."""

    def __init__(self, state: Any, app_state: Any = None) -> None:
        self._state = state
        self._app_state = app_state
        self._research_executor: Any = None

    @property
    def app_state(self) -> Any:
        if self._app_state is not None:
            return self._app_state
        return self._state

    @property
    def studio(self) -> Any:
        if hasattr(self._state, "ensure_studio"):
            return self._state.ensure_studio()
        return self._state

    @property
    def motions_dir(self) -> Path:
        if hasattr(self._state, "motions_dir") and self._state.motions_dir:
            return Path(self._state.motions_dir)
        studio = self.studio
        if hasattr(studio, "motions_dir") and studio.motions_dir:
            return Path(studio.motions_dir)
        return MOTIONS_DIR

    def _execute_research_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        """Lazily dispatch an Agent-to-Sim-to-Real research tool via ``studio.agent.research_tools``."""
        mod = _load_research_tools_module()
        if mod is None:
            return None
        schema_names = {
            str((t.get("function") or {}).get("name") or "")
            for t in _extract_research_tool_schemas(mod)
        }
        if name not in schema_names:
            return None
        try:
            if self._research_executor is None:
                self._research_executor = mod.ResearchAgentExecutor(self.app_state)
            return self._research_executor.execute(name, args)
        except Exception as exc:
            return {"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"}

    def execute(self, name: str, arguments: dict[str, Any] | str | None = None) -> dict[str, Any]:
        if isinstance(arguments, str):
            try:
                args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return {"ok": False, "tool": str(name), "error": f"工具参数 JSON 解析失败: {exc}"}
        elif isinstance(arguments, dict):
            args = dict(arguments)
        elif arguments is None:
            args = {}
        else:
            return {"ok": False, "tool": str(name), "error": "工具参数必须为 JSON 对象"}

        handlers = {
            "get_sim_telemetry": self.get_sim_telemetry,
            "load_robot_model": self.load_robot_model,
            "set_pd_gains": self.set_pd_gains,
            "set_physics_environment": self.set_physics_environment,
            "set_control_mode": self.set_control_mode,
            "set_overlays": self.set_overlays,
            "focus_camera_on_joint": self.focus_camera_on_joint,
            "play_action_or_motion": self.play_action_or_motion,
            "apply_push_perturbation": self.apply_push_perturbation,
            "throw_physics_ball": self.throw_physics_ball,
            "run_ab_comparison": self.run_ab_comparison,
            "diagnose_motion_feasibility": self.diagnose_motion_feasibility,
        }
        fn = handlers.get(str(name))
        if fn is None:
            research_res = self._execute_research_tool(str(name), args)
            if research_res is not None:
                return research_res
            return {"ok": False, "error": f"未知仿真工具: {name}"}
        try:
            sig = inspect.signature(fn)
            filtered = {k: v for k, v in args.items() if k in sig.parameters}
            return fn(**filtered)
        except Exception as exc:
            return {"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------
    # 1. get_sim_telemetry
    # ------------------------------------------------------------------
    def get_sim_telemetry(self) -> dict[str, Any]:
        studio = self.studio
        with studio.lock:
            tel = compute_sim_telemetry(studio)
        return {"ok": True, **tel}

    # ------------------------------------------------------------------
    # 2. load_robot_model
    # ------------------------------------------------------------------
    def load_robot_model(self, model_id: str, control_mode: str | None = None) -> dict[str, Any]:
        req = str(model_id or "").strip()
        resolved = req if req in MODEL_BY_ID else None
        if resolved is None:
            # Fuzzy fallback via controller MODEL_KEYWORDS
            from studio.nl.controller import detect_model

            hit = detect_model(req)
            if hit is not None:
                resolved = hit[0]
        if resolved is None or resolved not in MODEL_BY_ID:
            return {
                "ok": False,
                "error": f"未知机器人模型: {model_id}",
                "available_models": list(MODEL_BY_ID.keys()),
            }
        mode = str(control_mode).strip() if control_mode else None
        if mode is not None and mode not in CONTROL_MODES:
            mode = "standing_hold"
        studio = self.studio
        with studio.lock:
            state = studio.load_model(resolved, control_mode=mode)
            tel = compute_sim_telemetry(studio)
        return {
            "ok": True,
            "model_id": resolved,
            "model_name": MODEL_BY_ID[resolved].name,
            "control_mode": state["control_mode"],
            "telemetry": tel,
        }

    # ------------------------------------------------------------------
    # 3. set_pd_gains
    # ------------------------------------------------------------------
    def set_pd_gains(
        self,
        kp: float | None = None,
        kd: float | None = None,
        speed: float | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if kp is not None:
            kwargs["kp"] = finite_float(kp, "kp")
        if kd is not None:
            kwargs["kd"] = finite_float(kd, "kd")
        if speed is not None:
            kwargs["speed"] = finite_float(speed, "speed")
        if not kwargs:
            return {"ok": False, "error": "至少需要提供 kp / kd / speed 之一"}
        studio = self.studio
        with studio.lock:
            params = studio.set_params(**kwargs)
            tel = compute_sim_telemetry(studio)
        return {"ok": True, "params": params, "telemetry": tel}

    # ------------------------------------------------------------------
    # 4. set_physics_environment
    # ------------------------------------------------------------------
    def set_physics_environment(
        self,
        gravity_preset: str | None = None,
        gravity_z: float | None = None,
        surface_preset: str | None = None,
        friction_mu: float | None = None,
        slope_deg: float | None = None,
        wind_n: float | None = None,
    ) -> dict[str, Any]:
        env_cfg = {
            k: v
            for k, v in {
                "gravity_preset": gravity_preset,
                "gravity_z": finite_float(gravity_z, "gravity_z") if gravity_z is not None else None,
                "surface_preset": surface_preset,
                "friction_mu": finite_float(friction_mu, "friction_mu") if friction_mu is not None else None,
                "slope_deg": finite_float(slope_deg, "slope_deg") if slope_deg is not None else None,
                "wind_n": finite_float(wind_n, "wind_n") if wind_n is not None else None,
            }.items()
            if v is not None
        }
        if not env_cfg:
            return {"ok": False, "error": "请指定至少一项环境参数（gravity_preset/gravity_z/surface_preset/friction_mu/slope_deg/wind_n）"}
        studio = self.studio
        with studio.lock:
            env = apply_environment_to_studio(studio, env_cfg)
            params = studio.params()
            tel = compute_sim_telemetry(studio)
        return {"ok": True, "environment": env, "params": params, "telemetry": tel}

    # ------------------------------------------------------------------
    # 5. set_control_mode
    # ------------------------------------------------------------------
    def set_control_mode(self, control_mode: str) -> dict[str, Any]:
        mode = str(control_mode or "").strip()
        if mode not in CONTROL_MODES:
            return {"ok": False, "error": f"未知控制模式: {mode}，可选: {', '.join(CONTROL_MODES)}"}
        studio = self.studio
        with studio.lock:
            res = studio.set_mode(mode)
            tel = compute_sim_telemetry(studio)
        return {"ok": True, **res, "telemetry": tel}

    # ------------------------------------------------------------------
    # 6. set_overlays
    # ------------------------------------------------------------------
    def set_overlays(
        self,
        contact_forces: bool | None = None,
        contact_points: bool | None = None,
        com: bool | None = None,
        joint_axes: bool | None = None,
        collision_hulls: bool | None = None,
    ) -> dict[str, Any]:
        studio = self.studio
        with studio.lock:
            overlays = studio.set_overlays(
                contact_forces=contact_forces,
                contact_points=contact_points,
                com=com,
                joint_axes=joint_axes,
                collision_hulls=collision_hulls,
            )
        return {"ok": True, "overlays": overlays}

    # ------------------------------------------------------------------
    # 7. focus_camera_on_joint
    # ------------------------------------------------------------------
    def focus_camera_on_joint(
        self,
        body_name: str | None = None,
        preset: str | None = None,
    ) -> dict[str, Any]:
        import mujoco

        studio = self.studio
        selected: dict[str, Any] | None = None
        with studio.lock:
            if preset:
                cam = studio.set_camera_preset(str(preset))
            else:
                cam = studio.camera_dict()

            if body_name:
                query = str(body_name).strip()
                bid = mujoco.mj_name2id(studio.model, mujoco.mjtObj.mjOBJ_BODY, query)
                if bid <= 0:
                    # Try matching a joint name -> its owning body
                    jid = mujoco.mj_name2id(studio.model, mujoco.mjtObj.mjOBJ_JOINT, query)
                    if jid >= 0:
                        bid = int(studio.model.jnt_bodyid[jid])
                if bid <= 0:
                    # Resolve Chinese alias or case-insensitive substring match
                    patterns: list[str] = [query.lower()]
                    for zh, eng_list in _BODY_ALIASES_ZH:
                        if zh in query:
                            patterns = list(eng_list) + patterns
                            break
                    for pat in patterns:
                        for b in range(1, int(studio.model.nbody)):
                            bn = (mujoco.mj_id2name(studio.model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
                            if pat in bn:
                                bid = b
                                break
                        if bid > 0:
                            break
                if bid > 0:
                    matched_name = mujoco.mj_id2name(studio.model, mujoco.mjtObj.mjOBJ_BODY, bid) or query
                    if hasattr(studio, "focus_camera_on_body"):
                        focused = studio.focus_camera_on_body(matched_name)
                        selected = focused.get("selected_body")
                        cam = focused.get("camera", studio.camera_dict())
                    else:
                        mujoco.mj_forward(studio.model, studio.data)
                        selected = studio._describe_body(bid)
                        studio.selected_body = selected
                        cur_dist = float(studio.camera.get("distance_scale", 2.9))
                        cam = studio.set_camera(distance_scale=min(cur_dist, 1.95))
                else:
                    return {
                        "ok": False,
                        "error": f"当前模型 {studio.model_id} 中未找到匹配「{query}」的连杆/关节",
                        "camera": cam,
                    }
        return {"ok": True, "selected_body": selected, "camera": cam, "preset": preset}

    # ------------------------------------------------------------------
    # 8. play_action_or_motion
    # ------------------------------------------------------------------
    def play_action_or_motion(
        self,
        action_id: str | None = None,
        motion_id: str | None = None,
        loop: bool | None = None,
        speed: float | None = None,
    ) -> dict[str, Any]:
        studio = self.studio
        lp = True if loop is None else bool(loop)
        spd = finite_float(speed, "speed", lo=0.25, hi=2.0) if speed is not None else None

        with studio.lock:
            # Map "sidestep" to recorded 闪身步 motion if present
            if not motion_id and action_id and str(action_id).strip().lower() in ("sidestep", "闪身步"):
                for m in studio.available_motions():
                    if "闪身步" in str(m.get("name", "")) or "sidestep" in str(m.get("motion_id", "")).lower():
                        motion_id = m["motion_id"]
                        break

            if motion_id:
                req = str(motion_id).strip()
                avail = studio.available_motions()
                match = next(
                    (m for m in avail if m["motion_id"] == req or req in str(m.get("name", "")) or req.lower() in m["motion_id"].lower()),
                    None,
                )
                if match is None:
                    return {
                        "ok": False,
                        "error": f"未找到录制动作: {motion_id}",
                        "available_motions": [m["motion_id"] for m in avail],
                    }
                res = studio.play_motion(match["motion_id"], speed=spd, loop=lp)
                return {"ok": True, "kind": "motion", **res, "model_id": studio.model_id}

            if action_id:
                aid = str(action_id).strip().lower()
                presets = {p["id"] for p in studio.get_presets()}
                if aid not in presets:
                    if aid == "sidestep" and "march" in presets:
                        aid = "march"
                    else:
                        return {
                            "ok": False,
                            "error": f"当前机型 {studio.model_id} 不支持预设动作 {action_id}",
                            "available_presets": sorted(presets),
                        }
                res = studio.play_action(aid, loop=lp, speed=spd)
                return {"ok": True, "kind": "preset", **res, "model_id": studio.model_id}

        return {"ok": False, "error": "请提供 action_id 或 motion_id"}

    # ------------------------------------------------------------------
    # 9. apply_push_perturbation
    # ------------------------------------------------------------------
    def apply_push_perturbation(
        self,
        force_n: float = 70.0,
        direction_deg: float = 90.0,
        duration_s: float = 0.14,
    ) -> dict[str, Any]:
        fn = finite_float(force_n, "force_n", lo=5.0, hi=350.0)
        ang = finite_float(direction_deg, "direction_deg") % 360.0
        dur = finite_float(duration_s, "duration_s", lo=0.04, hi=0.6)
        studio = self.studio
        peak_tilt = 0.0
        min_z = 99.0

        with studio.lock:
            if studio.control_mode in ("standing_hold", "paused"):
                studio.set_mode("pd_servo")
            push_info = studio.apply_push_impulse(force_n=fn, direction_deg=ang, duration_s=dur)
            # Advance a short responsive slice (~0.28s) so live state & returned telemetry capture real reaction
            probe_s = min(dur + 0.16, 0.32)
            n_slices = max(6, int(round(probe_s / 0.02)))
            for _ in range(n_slices):
                studio.advance(0.02)
                t_now = compute_sim_telemetry(studio)
                peak_tilt = max(peak_tilt, float(t_now["tilt_deg"]))
                min_z = min(min_z, float(t_now["base_z"]))
            tel = compute_sim_telemetry(studio)

        return {
            "ok": True,
            "push": push_info,
            "peak_tilt_deg": round(peak_tilt, 2),
            "min_base_z": round(min_z, 4),
            "survived_initial": not bool(tel["fell"]),
            "telemetry": tel,
        }

    # ------------------------------------------------------------------
    # 10. throw_physics_ball
    # ------------------------------------------------------------------
    def throw_physics_ball(
        self,
        mass_kg: float = 3.0,
        speed_mps: float = 6.0,
        azimuth_deg: float = 45.0,
        elevation_deg: float = 10.0,
    ) -> dict[str, Any]:
        m_kg = finite_float(mass_kg, "mass_kg", lo=0.5, hi=12.0)
        spd = finite_float(speed_mps, "speed_mps", lo=2.0, hi=24.0)
        az = finite_float(azimuth_deg, "azimuth_deg") % 360.0
        el = finite_float(elevation_deg, "elevation_deg", lo=-15.0, hi=45.0)
        studio = self.studio

        with studio.lock:
            if studio.control_mode in ("standing_hold", "paused"):
                studio.set_mode("pd_servo")
            if hasattr(studio, "throw_ball") and callable(studio.throw_ball):
                try:
                    res = studio.throw_ball(
                        mass_kg=m_kg,
                        speed_mps=spd,
                        azimuth_deg=az,
                        elevation_deg=el,
                    )
                    for _ in range(10):
                        studio.advance(0.02)
                    tel = compute_sim_telemetry(studio)
                    return {"ok": True, "mode": "physics_ball", "ball": res, "telemetry": tel}
                except RuntimeError:
                    # Only fall back to equivalent impulse when model has no projectile ball pool
                    pass

        # Safe fallback: equivalent momentum impulse F = (1.4 * m * v) / dt_impact
        dt_imp = 0.12
        eq_force = float(max(25.0, min((1.4 * m_kg * spd) / dt_imp, 260.0)))
        impact_dir = (az + 180.0) % 360.0
        push_res = self.apply_push_perturbation(force_n=eq_force, direction_deg=impact_dir, duration_s=dt_imp)
        return {
            "ok": True,
            "mode": "impulse_fallback",
            "mass_kg": round(m_kg, 2),
            "speed_mps": round(spd, 2),
            "azimuth_deg": round(az, 1),
            "elevation_deg": round(el, 1),
            "equivalent_force_n": round(eq_force, 1),
            "peak_tilt_deg": push_res.get("peak_tilt_deg"),
            "survived_initial": push_res.get("survived_initial"),
            "telemetry": push_res.get("telemetry"),
        }

    # ------------------------------------------------------------------
    # 11. run_ab_comparison (runs isolated ephemeral SimStudio copies!)
    # ------------------------------------------------------------------
    def run_ab_comparison(
        self,
        module_id: str | None = None,
        experiment_id: str | None = None,
        label_a: str | None = None,
        config_a: dict[str, Any] | None = None,
        label_b: str | None = None,
        config_b: dict[str, Any] | None = None,
        probe_action: str | None = None,
        push_force_n: float | None = None,
    ) -> dict[str, Any]:
        va = _normalize_variant_config(label_a, config_a, probe_action=probe_action, push_force_n=push_force_n)
        vb = _normalize_variant_config(label_b, config_b, probe_action=probe_action, push_force_n=push_force_n)
        # Do NOT hold live studio.lock while stepping isolated A/B physics!
        ab = run_ab_experiment(
            module_id=module_id,
            experiment_id=experiment_id,
            variant_a=va,
            variant_b=vb,
            apply_winner_to=None,
            motions_dir=self.motions_dir,
        )
        card = _ab_to_comparison_card(ab)
        return {
            "ok": True,
            "module_id": ab["module_id"],
            "experiment_id": ab["experiment_id"],
            "title": ab["title"],
            "metrics_a": ab["metrics_a"],
            "metrics_b": ab["metrics_b"],
            "deltas": ab["deltas"],
            "winner": ab["winner"],
            "winner_label": ab["winner_label"],
            "winner_note": ab["winner_note"],
            "engineering_takeaway": ab["engineering_takeaway"],
            "comparison_card": card,
        }

    # ------------------------------------------------------------------
    # 12. diagnose_motion_feasibility (isolated physics showdown!)
    # ------------------------------------------------------------------
    def diagnose_motion_feasibility(
        self,
        motion_id: str | None = None,
        controller: str = "pd_wbc",
        kp: float | None = None,
        kd: float | None = None,
    ) -> dict[str, Any]:
        ctrl = str(controller or "pd_wbc").strip().lower()
        if ctrl not in ("pd_wbc", "pd_only"):
            ctrl = "pd_wbc"
        kp_val = finite_float(kp, "kp", lo=10.0, hi=400.0) if kp is not None else 140.0
        kd_val = finite_float(kd, "kd", lo=0.5, hi=40.0) if kd is not None else 12.0

        # Resolve motion_id against available motions without blocking live sim
        studio = self.studio
        with studio.lock:
            cur_model = str(studio.model_id)
            avail = studio.available_motions()
        resolved_motion_id: str | None = None
        resolved_model = cur_model if cur_model in MODEL_BY_ID else "robotera_l7"
        if motion_id:
            req = str(motion_id).strip()
            found = next(
                (m for m in avail if m["motion_id"] == req or req in str(m.get("name", "")) or req.lower() in m["motion_id"].lower()),
                None,
            )
            if found is not None:
                resolved_motion_id = found["motion_id"]
                resolved_model = str(found.get("model_id") or resolved_model)
        elif avail:
            same = next((m for m in avail if m.get("model_id") == cur_model), avail[0])
            resolved_motion_id = same["motion_id"]
            resolved_model = str(same.get("model_id") or resolved_model)

        # Prefer Track A playground.run_showdown if available
        try:
            from studio.sim import playground as pg  # type: ignore[attr-defined]

            if hasattr(pg, "run_showdown") and callable(pg.run_showdown):
                target_mid = resolved_motion_id or "preset:squat"
                sig = inspect.signature(pg.run_showdown)
                kw = {
                    k: v
                    for k, v in {
                        "motion_id": target_mid,
                        "model_id": resolved_model,
                        "controller": ctrl,
                        "kp": kp_val,
                        "kd": kd_val,
                        "max_duration_s": 2.4,
                        "motions_dir": self.motions_dir,
                    }.items()
                    if v is not None and (k in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()))
                }
                showdown = pg.run_showdown(**kw)
                if isinstance(showdown, dict) and showdown.get("ok", True):
                    score = float(showdown.get("feasibility_score", 0.0))
                    verdict = str(showdown.get("verdict") or "")
                    diags = list(showdown.get("diagnostics") or [])
                    tl = list(showdown.get("timeline") or [])
                    survived = showdown.get("fall_time_s") is None
                    phys_metrics = {
                        "feasibility_score": score,
                        "survived": survived,
                        "survival_ratio": round(float(showdown.get("survival_pct", 0.0)) / 100.0, 3),
                        "joint_rmse_deg": float(showdown.get("joint_rmse_deg", 0.0)),
                        "max_tilt_deg": float(showdown.get("max_tilt_deg", 0.0)),
                        "com_drift_cm": round(float(showdown.get("root_drift_m", 0.0)) * 100.0, 2),
                        "peak_torque_nm": float(showdown.get("peak_torque_nm", 0.0)),
                        "torque_saturation_pct": float(showdown.get("torque_saturation_pct", 0.0)),
                        "self_collision_frames": int(showdown.get("self_collision_frames", 0)),
                        "com_outside_pct": float(showdown.get("com_outside_pct", 0.0)),
                        "fall_time_s": showdown.get("fall_time_s"),
                    }
                    kin_metrics = {
                        "feasibility_score": 100.0,
                        "survived": True,
                        "max_tilt_deg": 0.0,
                        "joint_rmse_deg": 0.0,
                        "com_drift_cm": 0.0,
                        "torque_saturation_pct": 0.0,
                        "self_collision_frames": 0,
                    }
                    curves_a = {
                        "t": [p.get("t", 0.0) for p in tl],
                        "base_z": [p.get("kin_base_z", 0.0) for p in tl],
                        "tilt_deg": [0.0 for _ in tl],
                        "grf_n": [0.0 for _ in tl],
                    }
                    curves_b = {
                        "t": [p.get("t", 0.0) for p in tl],
                        "base_z": [p.get("phy_base_z", 0.0) for p in tl],
                        "tilt_deg": [p.get("tilt_deg", 0.0) for p in tl],
                        "grf_n": [p.get("grf_n", 0.0) for p in tl],
                    }
                    m_label = str(showdown.get("motion_name") or target_mid)
                    ctrl_label = f"真物理闭环 ({'PD+WBC' if ctrl == 'pd_wbc' else 'PD Only'}, Kp={kp_val:g}, Kd={kd_val:g})"
                    card = {
                        "kind": "feasibility_showdown",
                        "title": f"物理可行性诊断：{m_label}",
                        "description": f"运动学理想参考 vs {ctrl_label}",
                        "model_id": resolved_model,
                        "motion_id": str(showdown.get("motion_id") or target_mid),
                        "feasibility_score": score,
                        "verdict": verdict,
                        "label_a": "运动学参考 (Kinematic)",
                        "label_b": ctrl_label,
                        "metrics_a": kin_metrics,
                        "metrics_b": phys_metrics,
                        "rows": [
                            {"key": "feasibility_score", "label": "物理可行性评分", "unit": "/100", "a": 100.0, "b": score, "primary": True},
                            {"key": "survived", "label": "是否站稳", "unit": "", "a": True, "b": survived},
                            {"key": "max_tilt_deg", "label": "最大躯干倾角", "unit": "°", "a": 0.0, "b": phys_metrics["max_tilt_deg"]},
                            {"key": "joint_rmse_deg", "label": "关节追踪 RMSE", "unit": "°", "a": 0.0, "b": phys_metrics["joint_rmse_deg"]},
                            {"key": "com_drift_cm", "label": "质心水平漂移", "unit": "cm", "a": 0.0, "b": phys_metrics["com_drift_cm"]},
                            {"key": "torque_saturation_pct", "label": "力矩饱和占比", "unit": "%", "a": 0.0, "b": phys_metrics["torque_saturation_pct"]},
                            {"key": "self_collision_frames", "label": "自碰撞帧数", "unit": "帧", "a": 0, "b": phys_metrics["self_collision_frames"]},
                        ],
                        "curves_a": curves_a,
                        "curves_b": curves_b,
                        "root_causes": diags[:1] if len(diags) > 1 else diags,
                        "recommended_fixes": diags[1:] if len(diags) > 1 else diags,
                        "winner": "B" if score >= 80 else "A",
                        "winner_label": verdict,
                        "winner_note": diags[0] if diags else verdict,
                        "engineering_takeaway": diags[-1] if diags else verdict,
                    }
                    return {
                        "ok": True,
                        "source": "playground_showdown",
                        "model_id": resolved_model,
                        "motion_id": str(showdown.get("motion_id") or target_mid),
                        "motion_name": m_label,
                        "controller": ctrl,
                        "kp": kp_val,
                        "kd": kd_val,
                        "feasibility_score": score,
                        "verdict": verdict,
                        "metrics": phys_metrics,
                        "root_causes": diags[:1] if len(diags) > 1 else diags,
                        "recommended_fixes": diags[1:] if len(diags) > 1 else diags,
                        "comparison_card": card,
                    }
        except Exception:
            pass

        # Local isolated Kinematic vs Real-Physics Showdown probe
        kin_metrics = {
            "feasibility_score": 100.0,
            "survived": True,
            "survival_ratio": 1.0,
            "joint_rmse_rad": 0.0,
            "joint_rmse_deg": 0.0,
            "max_tilt_deg": 0.0,
            "base_z_drop_m": 0.0,
            "com_drift_cm": 0.0,
            "peak_torque_nm": 0.0,
            "torque_saturation_pct": 0.0,
            "self_collision_frames": 0,
        }
        phys_cfg = {
            "label": f"真物理闭环 ({'PD+WBC' if ctrl == 'pd_wbc' else 'PD Only'}, Kp={kp_val:g}, Kd={kd_val:g})",
            "kind": "motion_track",
            "model_id": resolved_model,
            "control_mode": "pd_servo",
            "disable_wbc": (ctrl == "pd_only"),
            "motion_id": resolved_motion_id,
            "probe_push_n": 0.0 if resolved_motion_id else 35.0,
            "params": {"gravity_preset": "earth", "kp": kp_val, "kd": kd_val},
        }
        phys_metrics, phys_curves = _execute_single_variant(phys_cfg, resolved_model, 1.8, self.motions_dir)
        kin_curves = {
            "t": phys_curves["t"],
            "base_z": [phys_curves["base_z"][0] if phys_curves["base_z"] else 0.9] * len(phys_curves["t"]),
            "tilt_deg": [0.0] * len(phys_curves["t"]),
            "torque_nm": [0.0] * len(phys_curves["t"]),
            "grf_n": [0.0] * len(phys_curves["t"]),
        }

        score = float(phys_metrics["feasibility_score"])
        causes: list[str] = []
        fixes: list[str] = []
        if not phys_metrics["survived"]:
            causes.append(f"真物理追踪中发生失稳倾倒（存活比例 {phys_metrics['survival_ratio']*100:.0f}%，最大倾角 {phys_metrics['max_tilt_deg']}°）。")
            if ctrl == "pd_only":
                fixes.append("启用 PD+WBC 全身平衡反馈（而非裸 PD）以补偿质心与躯干倾角。")
            else:
                fixes.append("放慢动作播放倍速至 0.6~0.75× 并适当提高腿部刚度/阻尼（如 Kp=160~180, Kd=14~18）。")
        elif phys_metrics["max_tilt_deg"] > 12.0:
            causes.append(f"动态过程中躯干晃动偏大（最大倾角 {phys_metrics['max_tilt_deg']}°），质心偏移 {phys_metrics['com_drift_cm']} cm。")
            fixes.append("适当提升阻尼 Kd（14~18）并检查重定向防滑脚/重心平滑滤波。")
        if phys_metrics["joint_rmse_deg"] > 8.0:
            causes.append(f"关节追踪误差偏高（RMSE {phys_metrics['joint_rmse_deg']}°），目标动作加速度超出当前刚度响应带宽。")
            fixes.append("适度提高 Kp（150~200）或在视频重定向阶段增强 One-Euro / Savitzky-Golay 平滑。")
        if phys_metrics["torque_saturation_pct"] > 10.0:
            causes.append(f"执行器存在力矩饱和（饱和占比 {phys_metrics['torque_saturation_pct']}%，峰值 {phys_metrics['peak_torque_nm']} N·m）。")
            fixes.append("降低动作加速度峰值或适当下调过高 Kp 避免高频饱和。")
        if phys_metrics["self_collision_frames"] > 0:
            causes.append(f"检测到 {phys_metrics['self_collision_frames']} 帧肢体自碰撞。")
            fixes.append("在 Mink 逆解中收紧关节限位安全裕度并检查碰撞包络间隙。")
        if not causes:
            causes.append(f"动作在真物理闭环下表现稳健：最大倾角 {phys_metrics['max_tilt_deg']}°，关节 RMSE {phys_metrics['joint_rmse_deg']}°，未出现失稳。")
            fixes.append("当前 Kp/Kd 参数可直接用于实时演示，或小幅提高动作速度探索极限。")

        motion_label = resolved_motion_id or phys_metrics.get("motion_used") or "动态动作基准"
        verdict = "可直接真物理运行" if score >= 80 else ("基本可行，建议微调参数" if score >= 55 else "物理风险较高，需要平衡补偿或降速")
        card = {
            "kind": "feasibility_showdown",
            "title": f"物理可行性诊断：{motion_label}",
            "description": f"运动学理想参考 vs 真物理 {'PD+WBC' if ctrl == 'pd_wbc' else 'PD Only'} 闭环（Kp={kp_val:g}, Kd={kd_val:g}）",
            "model_id": resolved_model,
            "motion_id": motion_label,
            "feasibility_score": score,
            "verdict": verdict,
            "label_a": "运动学参考 (Kinematic)",
            "label_b": phys_cfg["label"],
            "metrics_a": kin_metrics,
            "metrics_b": phys_metrics,
            "rows": [
                {"key": "feasibility_score", "label": "物理可行性评分", "unit": "/100", "a": 100.0, "b": score, "primary": True},
                {"key": "survived", "label": "是否站稳", "unit": "", "a": True, "b": phys_metrics["survived"]},
                {"key": "max_tilt_deg", "label": "最大躯干倾角", "unit": "°", "a": 0.0, "b": phys_metrics["max_tilt_deg"]},
                {"key": "joint_rmse_deg", "label": "关节追踪 RMSE", "unit": "°", "a": 0.0, "b": phys_metrics["joint_rmse_deg"]},
                {"key": "com_drift_cm", "label": "质心水平漂移", "unit": "cm", "a": 0.0, "b": phys_metrics["com_drift_cm"]},
                {"key": "torque_saturation_pct", "label": "力矩饱和占比", "unit": "%", "a": 0.0, "b": phys_metrics["torque_saturation_pct"]},
                {"key": "self_collision_frames", "label": "自碰撞帧数", "unit": "帧", "a": 0, "b": phys_metrics["self_collision_frames"]},
            ],
            "curves_a": kin_curves,
            "curves_b": phys_curves,
            "root_causes": causes,
            "recommended_fixes": fixes,
            "winner": "B" if score >= 80 else "A",
            "winner_label": verdict,
            "winner_note": causes[0],
            "engineering_takeaway": fixes[0],
        }
        return {
            "ok": True,
            "source": "local_physics_probe",
            "model_id": resolved_model,
            "motion_id": motion_label,
            "controller": ctrl,
            "kp": kp_val,
            "kd": kd_val,
            "feasibility_score": score,
            "verdict": verdict,
            "metrics": phys_metrics,
            "root_causes": causes,
            "recommended_fixes": fixes,
            "comparison_card": card,
        }


__all__ = ["RESEARCH_TOOL_NAMES", "SIM_TOOLS", "SimToolExecutor", "get_all_agent_tools"]
