"""Schema-driven persistent workspace settings store for MujoLab.

Single source of truth shared by:
  - REST API (`/api/settings`, `/api/settings/raw`, `/api/settings/schema`, `/api/settings/integrations`)
  - Settings Workbench UI (Form mode + `settings.json` source editor)
  - MCP / Research Agent tools (`get_workspace_settings`, `update_workspace_settings`)

Persists atomically to ``<config_dir>/settings.json`` where ``<config_dir>``
respects ``MUJOLAB_CONFIG_DIR`` / ``ROBOTERA_CONFIG_DIR`` (defaulting to
``~/.config/mujolab``).
"""

from __future__ import annotations

import copy
import ipaddress
import json
import math
import os
import re
import threading
import urllib.parse
from pathlib import Path
from typing import Any

SETTINGS_VERSION = 1

_LOCK = threading.RLock()

SETTINGS_SECTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "workbench",
        "title": "工作台与外观",
        "description": "主题配色、3D 影棚照明、面板默认尺寸与遥测采样缓冲",
    },
    {
        "id": "simulation",
        "title": "仿真与物理默认",
        "description": "默认机器人模型、控制模式、PD 增益、重力/摩擦环境与录屏参数",
    },
    {
        "id": "agent",
        "title": "Agent 与大模型",
        "description": "默认 Agent 运行时、本机 ACP/CLI 偏好、多轮工具预算与外部 API 配置",
    },
    {
        "id": "training",
        "title": "算力与 RL 训练",
        "description": "默认训练框架、算力节点、任务模板与评估时长",
    },
    {
        "id": "sim2real",
        "title": "Sim2Real 门禁",
        "description": "真机打包默认 SDK、控制频率、倾角与力矩安全阈值",
    },
    {
        "id": "integrations",
        "title": "接口与外部集成",
        "description": "REST / WebSocket / MCP 接入、自定义资产目录与事件 Webhook",
    },
    {
        "id": "keybindings",
        "title": "快捷键绑定",
        "description": "工作台高频操作快捷键，支持自定义按键组合（Mod 代表 ⌘ / Ctrl）",
    },
)

SETTINGS_SCHEMA: tuple[dict[str, Any], ...] = (
    # --- 1. Workbench ---
    {
        "key": "workbench.theme",
        "section": "workbench",
        "type": "enum",
        "title": "工作台界面主题",
        "description": "默认使用 Daylight Swiss Lab 浅色实验室配色，可切换至暗色 IDE 模式。",
        "default": "light",
        "enum": ["light", "dark"],
        "enum_labels": {"light": "Daylight Lab（浅色实验室）", "dark": "Dark IDE（暗色模式）"},
    },
    {
        "key": "workbench.stage_theme",
        "section": "workbench",
        "type": "enum",
        "title": "3D 视口影棚照明",
        "description": "独立控制 Three.js 3D 舞台背景与灯光预设（浅色陶瓷白棚 / 暗色工程棚）。",
        "default": "light",
        "enum": ["light", "dark"],
        "enum_labels": {"light": "陶瓷白棚（Daylight）", "dark": "工程暗棚（Dark Studio）"},
    },
    {
        "key": "workbench.default_activity",
        "section": "workbench",
        "type": "enum",
        "title": "启动默认工作阶段",
        "description": "打开工作台时顶部主线导航默认聚焦的阶段。",
        "default": "scene",
        "enum": ["scene", "motion", "train", "verify", "labs"],
        "enum_labels": {
            "scene": "仿真 (Sim)",
            "motion": "动作 (Motion)",
            "train": "训练 (Train)",
            "verify": "部署 (Deploy)",
            "labs": "互动微课 (Labs)",
        },
    },
    {
        "key": "workbench.sidebar_width",
        "section": "workbench",
        "type": "integer",
        "title": "仿真左侧控制栏宽度 (px)",
        "description": "在「仿真」页面拖动左侧控制栏分隔条时会自动同步到此配置。",
        "default": 272,
        "min": 200,
        "max": 440,
        "step": 4,
    },
    {
        "key": "workbench.agent_width",
        "section": "workbench",
        "type": "integer",
        "title": "右侧 Agent 面板宽度 (px)",
        "description": "右侧常驻 Agent 工作区的默认宽度。",
        "default": 392,
        "min": 300,
        "max": 640,
        "step": 4,
    },
    {
        "key": "workbench.bottom_height",
        "section": "workbench",
        "type": "integer",
        "title": "底部面板高度 (px)",
        "description": "底部问题/遥测/终端停靠面板的默认高度。",
        "default": 248,
        "min": 160,
        "max": 520,
        "step": 4,
    },
    {
        "key": "workbench.auto_open_problems_on_fail",
        "section": "workbench",
        "type": "boolean",
        "title": "审计或门禁失败时自动展开问题面板",
        "description": "执行 MJCF 审计或 Sim2Real 门禁检查发现错误时自动拉起底部 Problems 面板。",
        "default": True,
    },
    {
        "key": "workbench.telemetry_history_samples",
        "section": "workbench",
        "type": "integer",
        "title": "遥测波形缓存点数",
        "description": "底部实时遥测波形图保留的滑动窗口样本数量（60~600）。",
        "default": 120,
        "min": 60,
        "max": 600,
        "step": 20,
    },
    # --- 2. Simulation ---
    {
        "key": "simulation.default_model_id",
        "section": "simulation",
        "type": "string",
        "title": "默认机器人模型 ID",
        "description": "点击「应用仿真默认」或新会话初始化时加载的模型 ID（如 robotera_l7、unitree_g1）。",
        "default": "robotera_l7",
    },
    {
        "key": "simulation.default_control_mode",
        "section": "simulation",
        "type": "enum",
        "title": "默认控制模式",
        "description": "物理仿真启动时的控制器模式。",
        "default": "standing_hold",
        "enum": ["standing_hold", "pd_servo", "free_physics", "paused"],
        "enum_labels": {
            "standing_hold": "站立保持 (standing_hold)",
            "pd_servo": "真物理 PD 伺服 (pd_servo)",
            "free_physics": "自由物理 (free_physics)",
            "paused": "暂停 (paused)",
        },
    },
    {
        "key": "simulation.render_mode",
        "section": "simulation",
        "type": "enum",
        "title": "默认 3D 渲染后端",
        "description": "Three.js WebGL 60FPS 客户端渲染或 MuJoCo 服务端离屏渲染流。",
        "default": "webgl",
        "enum": ["webgl", "mujoco"],
        "enum_labels": {"webgl": "Three.js WebGL (60FPS)", "mujoco": "MuJoCo 服务端离屏渲染"},
    },
    {
        "key": "simulation.sim_speed",
        "section": "simulation",
        "type": "number",
        "title": "默认仿真倍速",
        "description": "时间步进倍率（0.25x ~ 2.0x）。",
        "default": 1.0,
        "min": 0.25,
        "max": 2.0,
        "step": 0.25,
    },
    {
        "key": "simulation.default_kp",
        "section": "simulation",
        "type": "number",
        "title": "PD 默认刚度 Kp",
        "description": "关节 PD 控制默认位置刚度。",
        "default": 120.0,
        "min": 10.0,
        "max": 500.0,
        "step": 5.0,
    },
    {
        "key": "simulation.default_kd",
        "section": "simulation",
        "type": "number",
        "title": "PD 默认阻尼 Kd",
        "description": "关节 PD 控制默认速度阻尼。",
        "default": 8.0,
        "min": 0.5,
        "max": 80.0,
        "step": 0.5,
    },
    {
        "key": "simulation.default_gravity_preset",
        "section": "simulation",
        "type": "enum",
        "title": "默认重力环境",
        "description": "应用仿真默认参数时设置的重力场预设。",
        "default": "earth",
        "enum": ["earth", "moon", "mars", "zero_g"],
        "enum_labels": {
            "earth": "地球 (-9.81 m/s²)",
            "moon": "月球 (-1.62 m/s²)",
            "mars": "火星 (-3.72 m/s²)",
            "zero_g": "失重 (0.0 m/s²)",
        },
    },
    {
        "key": "simulation.default_surface_preset",
        "section": "simulation",
        "type": "enum",
        "title": "默认地面材质",
        "description": "应用仿真默认参数时设置的地面摩擦预设。",
        "default": "asphalt",
        "enum": ["asphalt", "rubber", "wet_tile", "ice"],
        "enum_labels": {
            "asphalt": "柏油 (μ=0.9)",
            "rubber": "橡胶 (μ=1.2)",
            "wet_tile": "湿滑瓷砖 (μ=0.3)",
            "ice": "冰面 (μ=0.05)",
        },
    },
    {
        "key": "simulation.video_export_fps",
        "section": "simulation",
        "type": "integer",
        "title": "MP4 录屏默认帧率 (FPS)",
        "description": "从 3D 视口导出高清 MP4 视频时的默认采样帧率。",
        "default": 30,
        "min": 15,
        "max": 60,
        "step": 5,
    },
    {
        "key": "simulation.video_export_aspect",
        "section": "simulation",
        "type": "enum",
        "title": "MP4 录屏默认画幅",
        "description": "导出视频画幅比例。",
        "default": "16:9",
        "enum": ["16:9", "9:16", "1:1"],
        "enum_labels": {"16:9": "16:9 横屏演示", "9:16": "9:16 竖屏短视频", "1:1": "1:1 方形"},
    },
    # --- 3. Agent ---
    {
        "key": "agent.runtime_mode",
        "section": "agent",
        "type": "enum",
        "title": "默认 Agent 运行模式",
        "description": "优先使用本机 ACP 常驻会话、本机 CLI Agent 还是直连 OpenAI/DeepSeek API。",
        "default": "acp",
        "enum": ["acp", "cli", "api"],
        "enum_labels": {
            "acp": "本机 ACP 常驻会话（零 Key）",
            "cli": "本机 CLI Agent（Claude / Codex / Gemini）",
            "api": "OpenAI / DeepSeek / Ollama API",
        },
    },
    {
        "key": "agent.preferred_cli_agent",
        "section": "agent",
        "type": "enum",
        "title": "优先本机 CLI Agent",
        "description": "检测到多个本机 Agent CLI 时优先默认选中的提供方。",
        "default": "agy",
        "enum": ["agy", "claude", "codex", "gemini", "opencode"],
        "enum_labels": {
            "agy": "Antigravity CLI (AGY)",
            "claude": "Claude Code CLI",
            "codex": "OpenAI Codex CLI",
            "gemini": "Gemini CLI",
            "opencode": "OpenCode CLI",
        },
    },
    {
        "key": "agent.max_tool_rounds",
        "section": "agent",
        "type": "integer",
        "title": "API 模式最大工具调用轮次",
        "description": "单次对话允许 Agent 连续自动调用仿真/科研工具的最大步数（1~16）。",
        "default": 10,
        "min": 1,
        "max": 16,
        "step": 1,
    },
    {
        "key": "agent.auto_attach_workspace_context",
        "section": "agent",
        "type": "boolean",
        "title": "自动注入工作台上下文",
        "description": "发送指令时自动附带当前机器人模型、激活 RL Run 与 Sim2Real 门禁摘要。",
        "default": True,
    },
    # --- 4. Training ---
    {
        "key": "training.default_framework",
        "section": "training",
        "type": "enum",
        "title": "默认 RL 训练框架",
        "description": "新建训练计划时优先选用的仿真加速后端。",
        "default": "mjx",
        "enum": ["mjx", "pytorch_mjlab"],
        "enum_labels": {"mjx": "MuJoCo MJX (JAX)", "pytorch_mjlab": "PyTorch / mjlab"},
    },
    {
        "key": "training.default_compute_target",
        "section": "training",
        "type": "string",
        "title": "默认算力节点 ID",
        "description": "训练任务默认调度目标（local 或已配置的远程 SSH / Colab 节点 ID）。",
        "default": "local",
    },
    {
        "key": "training.default_task",
        "section": "training",
        "type": "enum",
        "title": "默认训练任务模板",
        "description": "RL 实验室初始化时的默认控制任务。",
        "default": "walk",
        "enum": ["walk", "stand", "shanshenbu"],
        "enum_labels": {
            "walk": "双足行走 (walk)",
            "stand": "抗扰站立 (stand)",
            "shanshenbu": "参考轨迹模仿 (shanshenbu)",
        },
    },
    {
        "key": "training.default_eval_duration_sec",
        "section": "training",
        "type": "number",
        "title": "Sim2Sim 评测默认时长 (s)",
        "description": "门禁一键运行真重力评测的仿真时长。",
        "default": 5.0,
        "min": 2.0,
        "max": 30.0,
        "step": 1.0,
    },
    # --- 5. Sim2Real ---
    {
        "key": "sim2real.default_target_sdk",
        "section": "sim2real",
        "type": "enum",
        "title": "默认真机部署 SDK",
        "description": "Sim2Real 打包界面默认选中的硬件接口格式。",
        "default": "generic_onnx",
        "enum": ["generic_onnx", "robotera_sdk", "unitree_sdk2", "ros2_control"],
        "enum_labels": {
            "generic_onnx": "通用 Python / ONNX Runtime (50Hz)",
            "robotera_sdk": "Robotera SDK (星动纪元真机)",
            "unitree_sdk2": "Unitree SDK2 (宇树 DDS)",
            "ros2_control": "ROS 2 Control (rclpy / joint_state)",
        },
    },
    {
        "key": "sim2real.control_hz",
        "section": "sim2real",
        "type": "integer",
        "title": "真机控制环频率 (Hz)",
        "description": "Sim2Real 契约校验与导出脚手架使用的目标控制频率。",
        "default": 50,
        "min": 20,
        "max": 500,
        "step": 10,
    },
    {
        "key": "sim2real.max_tilt_deg",
        "section": "sim2real",
        "type": "number",
        "title": "门禁最大倾角阈值 (°)",
        "description": "直立稳定性门禁允许的躯干峰值倾角上限。",
        "default": 25.0,
        "min": 5.0,
        "max": 60.0,
        "step": 1.0,
    },
    {
        "key": "sim2real.max_torque_utilization_pct",
        "section": "sim2real",
        "type": "number",
        "title": "关节力矩利用率警戒线 (%)",
        "description": "峰值力矩占电机额定上限的比例超过此值时触发门禁告警。",
        "default": 85.0,
        "min": 50.0,
        "max": 100.0,
        "step": 1.0,
    },
    {
        "key": "sim2real.require_stress_pass",
        "section": "sim2real",
        "type": "boolean",
        "title": "打包前要求通过 5 项鲁棒性压测",
        "description": "控制是否在导出真机部署包前强制提示补齐多维抗扰压测。",
        "default": True,
    },
    # --- 6. Integrations ---
    {
        "key": "integrations.custom_models_dir",
        "section": "integrations",
        "type": "path",
        "title": "自定义 MJCF/URDF 模型目录",
        "description": "可选：指定本机额外机器人资产目录路径（供外部脚本与扩展资产扫描使用）。",
        "default": "",
    },
    {
        "key": "integrations.custom_exports_dir",
        "section": "integrations",
        "type": "path",
        "title": "自定义导出产物目录",
        "description": "可选：覆盖默认 exports/ 输出路径（留空则使用项目内 exports/）。",
        "default": "",
    },
    {
        "key": "integrations.webhook_url",
        "section": "integrations",
        "type": "url",
        "title": "事件通知 Webhook URL",
        "description": "可选：训练完成或 Sim2Real 打包完成后接收 JSON POST 通知（仅允许 https:// 或本机 loopback）。",
        "default": "",
    },
    {
        "key": "integrations.webhook_on_train_complete",
        "section": "integrations",
        "type": "boolean",
        "title": "RL 训练结束发送 Webhook",
        "description": "当后台训练任务完成或失败时推送状态载荷。",
        "default": False,
    },
    {
        "key": "integrations.webhook_on_sim2real_export",
        "section": "integrations",
        "type": "boolean",
        "title": "Sim2Real 导出完成发送 Webhook",
        "description": "生成真机部署 Zip 包后推送产物摘要与 SHA-256。",
        "default": False,
    },
    {
        "key": "integrations.mcp_auto_discover_live_studio",
        "section": "integrations",
        "type": "boolean",
        "title": "MCP 自动附着实时 Studio 实例",
        "description": "允许外部 MCP 客户端（Claude Code / Cursor / Codex / AGY）自动操控当前运行中的 3D 视口。",
        "default": True,
    },
    # --- 7. Keybindings ---
    {
        "key": "keybindings.command_palette",
        "section": "keybindings",
        "type": "keybinding",
        "title": "打开命令面板",
        "description": "全局模糊搜索模型、RL Run、门禁与命令。",
        "default": "Mod+P",
    },
    {
        "key": "keybindings.open_settings",
        "section": "keybindings",
        "type": "keybinding",
        "title": "打开工作台设置",
        "description": "打开 Settings 标签页与 settings.json 源码编辑器。",
        "default": "Mod+,",
    },
    {
        "key": "keybindings.toggle_sidebar",
        "section": "keybindings",
        "type": "keybinding",
        "title": "显示 / 隐藏左侧资源栏",
        "description": "折叠或展开左侧上下文资源浏览器。",
        "default": "Mod+B",
    },
    {
        "key": "keybindings.toggle_bottom_panel",
        "section": "keybindings",
        "type": "keybinding",
        "title": "显示 / 隐藏底部面板",
        "description": "折叠或展开问题门禁 / 遥测波形 / 终端面板。",
        "default": "Mod+J",
    },
    {
        "key": "keybindings.toggle_agent",
        "section": "keybindings",
        "type": "keybinding",
        "title": "显示 / 隐藏右侧 Agent 工作区",
        "description": "折叠或展开右侧常驻 Agent 协作侧栏。",
        "default": "Mod+K",
    },
    {
        "key": "keybindings.toggle_split",
        "section": "keybindings",
        "type": "keybinding",
        "title": "切换双栏分屏视图",
        "description": "左侧锁定 3D 视口，右侧并排查看训练/轨迹/门禁分析页。",
        "default": "Mod+\\",
    },
)

_SCHEMA_BY_KEY: dict[str, dict[str, Any]] = {item["key"]: item for item in SETTINGS_SCHEMA}
_VALID_SECTIONS: frozenset[str] = frozenset(sec["id"] for sec in SETTINGS_SECTIONS)
_KEYBINDING_RE = re.compile(r"^(?:(?:Mod|Ctrl|Alt|Shift)\+){0,3}(?:[A-Za-z0-9,./\\;\[\]\-=]|Enter|Escape|Space|Tab|F[1-9]|F1[0-2])$")


def settings_config_dir() -> Path:
    raw = (
        os.environ.get("MUJOLAB_CONFIG_DIR", "").strip()
        or os.environ.get("ROBOTERA_CONFIG_DIR", "").strip()
    )
    return Path(raw).expanduser() if raw else (Path.home() / ".config" / "mujolab")


def settings_file_path() -> Path:
    return settings_config_dir() / "settings.json"


def build_defaults() -> dict[str, dict[str, Any]]:
    defaults: dict[str, dict[str, Any]] = {sec["id"]: {} for sec in SETTINGS_SECTIONS}
    for spec in SETTINGS_SCHEMA:
        section, leaf = spec["key"].split(".", 1)
        defaults[section][leaf] = copy.deepcopy(spec["default"])
    return defaults


def _is_restricted_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_webhook_url(raw: str) -> str:
    """Validate optional webhook URL against SSRF (allows https:// public or loopback http/https)."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if len(text) > 512 or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("webhook_url 包含非法空白或控制字符")
    parsed = urllib.parse.urlsplit(text)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("https", "http") or not host:
        raise ValueError("webhook_url 必须为合法的 https://（或本机 http://127.0.0.1 / localhost）地址")
    if host in ("127.0.0.1", "localhost", "::1"):
        return text
    if scheme != "https":
        raise ValueError("外部 Webhook 仅允许使用 https:// 协议（本机调试可使用 http://127.0.0.1）")
    if host.endswith(".local") or host.endswith(".internal") or "." not in host:
        raise ValueError("外部 Webhook 不允许指向内网主机名")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and _is_restricted_ip(ip_obj):
        raise ValueError("外部 Webhook 不允许指向私有/回环/元数据网段 IP")
    return text


def validate_setting_value(key: str, raw_value: Any) -> Any:
    spec = _SCHEMA_BY_KEY.get(key)
    if spec is None:
        raise ValueError(f"未知配置项: {key}")

    stype = spec["type"]
    if stype == "boolean":
        if not isinstance(raw_value, bool):
            raise ValueError(f"{key} 必须为布尔值 (true/false)")
        return bool(raw_value)

    if stype == "integer":
        if isinstance(raw_value, bool) or raw_value is None:
            raise ValueError(f"{key} 必须为整数")
        try:
            fval = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} 必须为整数") from exc
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"{key} 必须为有限整数")
        ival = int(fval)
        if "min" in spec and ival < int(spec["min"]):
            raise ValueError(f"{key} 不能小于 {spec['min']}")
        if "max" in spec and ival > int(spec["max"]):
            raise ValueError(f"{key} 不能大于 {spec['max']}")
        return ival

    if stype == "number":
        if isinstance(raw_value, bool) or raw_value is None:
            raise ValueError(f"{key} 必须为数值")
        try:
            fval = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} 必须为数值") from exc
        if not math.isfinite(fval):
            raise ValueError(f"{key} 必须为有限数值")
        if "min" in spec and fval < float(spec["min"]):
            raise ValueError(f"{key} 不能小于 {spec['min']}")
        if "max" in spec and fval > float(spec["max"]):
            raise ValueError(f"{key} 不能大于 {spec['max']}")
        return round(fval, 4)

    if stype == "enum":
        val = str(raw_value or "").strip()
        allowed = list(spec.get("enum") or [])
        if val not in allowed:
            raise ValueError(f"{key} 取值必须为以下之一: {', '.join(allowed)}")
        return val

    if stype == "url":
        return validate_webhook_url(str(raw_value or ""))

    if stype == "path":
        text = str(raw_value or "").strip()
        if len(text) > 512 or "\x00" in text or any(ord(c) < 32 for c in text):
            raise ValueError(f"{key} 路径包含非法控制字符")
        return text

    if stype == "keybinding":
        text = str(raw_value or "").strip()
        if not text or len(text) > 32 or not _KEYBINDING_RE.match(text):
            raise ValueError(f"{key} 快捷键格式非法（示例：Mod+K、Mod+Shift+P、Mod+,）")
        return text

    # Default: string
    if raw_value is None:
        return ""
    text = str(raw_value).strip()
    if len(text) > 256 or any(ord(c) < 32 for c in text):
        raise ValueError(f"{key} 包含非法字符或超出长度限制")
    return text


def _flatten_patch(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize either nested ``{'simulation': {'default_kp': 150}}`` or dotted ``{'simulation.default_kp': 150}``."""
    if not isinstance(payload, dict):
        raise ValueError("配置更新载荷必须为 JSON 对象")
    flat: dict[str, Any] = {}
    for k, v in payload.items():
        if k in ("version", "$schema"):
            continue
        if "." in k:
            flat[k] = v
        elif k in _VALID_SECTIONS and isinstance(v, dict):
            for sub_k, sub_v in v.items():
                flat[f"{k}.{sub_k}"] = sub_v
        else:
            raise ValueError(f"未知配置分组或键名: {k}")
    return flat


def _read_user_overrides_unlocked() -> dict[str, dict[str, Any]]:
    path = settings_file_path()
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    clean: dict[str, dict[str, Any]] = {}
    try:
        flat = _flatten_patch(raw)
    except ValueError:
        # Tolerate legacy/partial unknown fields on disk when reading; keep valid ones
        flat = {}
        for k, v in raw.items():
            if "." in k and k in _SCHEMA_BY_KEY:
                flat[k] = v
            elif k in _VALID_SECTIONS and isinstance(v, dict):
                for sk, sv in v.items():
                    dk = f"{k}.{sk}"
                    if dk in _SCHEMA_BY_KEY:
                        flat[dk] = sv
    defaults = build_defaults()
    for dk, raw_v in flat.items():
        if dk not in _SCHEMA_BY_KEY:
            continue
        try:
            val = validate_setting_value(dk, raw_v)
        except ValueError:
            continue
        sec, leaf = dk.split(".", 1)
        if val != defaults[sec][leaf]:
            clean.setdefault(sec, {})[leaf] = val
    return clean


def _write_user_overrides_unlocked(overrides: dict[str, dict[str, Any]]) -> Path:
    path = settings_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Persist clean nested JSON (with version header)
    doc: dict[str, Any] = {"version": SETTINGS_VERSION}
    for sec in SETTINGS_SECTIONS:
        sid = sec["id"]
        if overrides.get(sid):
            doc[sid] = dict(overrides[sid])
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _merge_effective(defaults: dict[str, dict[str, Any]], overrides: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    eff = copy.deepcopy(defaults)
    for sec, sec_vals in overrides.items():
        if sec in eff and isinstance(sec_vals, dict):
            eff[sec].update(copy.deepcopy(sec_vals))
    return eff


def _list_modified_keys(overrides: dict[str, dict[str, Any]]) -> list[str]:
    keys: list[str] = []
    for sec in SETTINGS_SECTIONS:
        sid = sec["id"]
        for leaf in sorted((overrides.get(sid) or {}).keys()):
            keys.append(f"{sid}.{leaf}")
    return keys


def get_settings_snapshot() -> dict[str, Any]:
    with _LOCK:
        defaults = build_defaults()
        overrides = _read_user_overrides_unlocked()
        effective = _merge_effective(defaults, overrides)
        modified = _list_modified_keys(overrides)
        return {
            "ok": True,
            "version": SETTINGS_VERSION,
            "config_path": str(settings_file_path()),
            "sections": [dict(s) for s in SETTINGS_SECTIONS],
            "schema": [copy.deepcopy(f) for f in SETTINGS_SCHEMA],
            "defaults": defaults,
            "user": overrides,
            "effective": effective,
            "modified_keys": modified,
        }


def get_effective_settings() -> dict[str, dict[str, Any]]:
    with _LOCK:
        defaults = build_defaults()
        overrides = _read_user_overrides_unlocked()
        return _merge_effective(defaults, overrides)


def patch_settings(patch: dict[str, Any]) -> dict[str, Any]:
    """Validate and merge a partial settings patch (nested or dotted keys) atomically."""
    flat = _flatten_patch(patch)
    if not flat:
        return get_settings_snapshot()

    validated: dict[str, Any] = {}
    errors: list[str] = []
    for dk, raw_v in flat.items():
        try:
            validated[dk] = validate_setting_value(dk, raw_v)
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("; ".join(errors))

    with _LOCK:
        defaults = build_defaults()
        overrides = _read_user_overrides_unlocked()
        for dk, val in validated.items():
            sec, leaf = dk.split(".", 1)
            if val == defaults[sec][leaf]:
                if sec in overrides:
                    overrides[sec].pop(leaf, None)
                    if not overrides[sec]:
                        overrides.pop(sec, None)
            else:
                overrides.setdefault(sec, {})[leaf] = val
        _write_user_overrides_unlocked(overrides)
    return get_settings_snapshot()


def replace_settings_raw(raw_settings: dict[str, Any]) -> dict[str, Any]:
    """Validate and replace user settings from a complete settings.json document."""
    flat = _flatten_patch(raw_settings)
    validated: dict[str, Any] = {}
    errors: list[str] = []
    for dk, raw_v in flat.items():
        try:
            validated[dk] = validate_setting_value(dk, raw_v)
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("; ".join(errors))

    with _LOCK:
        defaults = build_defaults()
        overrides: dict[str, dict[str, Any]] = {}
        for dk, val in validated.items():
            sec, leaf = dk.split(".", 1)
            if val != defaults[sec][leaf]:
                overrides.setdefault(sec, {})[leaf] = val
        _write_user_overrides_unlocked(overrides)
    return get_settings_snapshot()


def reset_settings(*, section: str | None = None, keys: list[str] | None = None) -> dict[str, Any]:
    if section is not None and section not in _VALID_SECTIONS:
        raise ValueError(f"未知配置分组: {section}")
    if keys is not None:
        unknown = [k for k in keys if k not in _SCHEMA_BY_KEY]
        if unknown:
            raise ValueError(f"未知配置项: {', '.join(unknown)}")

    with _LOCK:
        overrides = _read_user_overrides_unlocked()
        if section is None and not keys:
            overrides = {}
        else:
            if section is not None:
                overrides.pop(section, None)
            if keys:
                for dk in keys:
                    sec, leaf = dk.split(".", 1)
                    if sec in overrides:
                        overrides[sec].pop(leaf, None)
                        if not overrides[sec]:
                            overrides.pop(sec, None)
        _write_user_overrides_unlocked(overrides)
    return get_settings_snapshot()


def export_json_schema() -> dict[str, Any]:
    """Return standard JSON Schema (draft-2020-12) describing ``settings.json``."""
    section_props: dict[str, Any] = {}
    for sec in SETTINGS_SECTIONS:
        sid = sec["id"]
        props: dict[str, Any] = {}
        for field in SETTINGS_SCHEMA:
            if field["section"] != sid:
                continue
            leaf = field["key"].split(".", 1)[1]
            stype = field["type"]
            prop: dict[str, Any] = {
                "title": field["title"],
                "description": field["description"],
                "default": field["default"],
            }
            if stype == "boolean":
                prop["type"] = "boolean"
            elif stype == "integer":
                prop["type"] = "integer"
                if "min" in field:
                    prop["minimum"] = field["min"]
                if "max" in field:
                    prop["maximum"] = field["max"]
            elif stype == "number":
                prop["type"] = "number"
                if "min" in field:
                    prop["minimum"] = field["min"]
                if "max" in field:
                    prop["maximum"] = field["max"]
            elif stype == "enum":
                prop["type"] = "string"
                prop["enum"] = list(field.get("enum") or [])
            else:
                prop["type"] = "string"
            props[leaf] = prop
        section_props[sid] = {
            "type": "object",
            "title": sec["title"],
            "description": sec["description"],
            "additionalProperties": False,
            "properties": props,
        }

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://mujolab.local/schemas/settings.schema.json",
        "title": "MujoLab Workspace Settings",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "version": {"type": "integer", "const": SETTINGS_VERSION},
            **section_props,
        },
    }
