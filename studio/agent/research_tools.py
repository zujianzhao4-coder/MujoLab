"""Unified Research Agent Tool Registry & Executor for the Agent-to-Sim-to-Real loop.

Combines:
- 12 live MuJoCo simulator tools (``SIM_TOOLS`` via ``SimToolExecutor``)
- 19 research, dataset & scientific inspection tools (``RESEARCH_TOOLS``) spanning
  local environment inspection, compute target discovery/probing, Eureka RL
  experiment planning, RL training launch/monitoring, policy installation, CPU
  Sim2Sim evaluation, multi-scenario stress testing, DR robustness sweeps,
  multi-view filmstrip capture, joint diagnostics, MJCF & Sim2Sim contract
  audits, RL run comparison, 7-check Sim2Real deployment readiness verification,
  hardware deployment bundle export, trajectory quality checking, and LeRobot
  v2.1/v3.0 dataset export (31 unified tools total).
"""

from __future__ import annotations

import inspect
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from studio.core.config import EXPORTS_DIR, POLICIES_DIR, ROOT_DIR, finite_float
from studio.rl.compute import DEFAULT_RL_FRAMEWORK, VALID_RL_FRAMEWORKS, validate_rl_framework
from studio.rl.sim2real import (
    DEFAULT_RL_OUTPUTS_DIR,
    SIM2REAL_TARGETS,
    evaluate_sim2real_readiness,
    export_sim2real_bundle,
    validate_run_id,
)

#: 19 OpenAI-compatible function-calling schemas covering the research, dataset & scientific audit pipeline.
RESEARCH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_local_environment",
            "description": "检测本机具身仿真与 RL 运行环境（Python 虚拟环境、MuJoCo/ONNXRuntime/MediaPipe 依赖、机器人模型资产、AI 权重、外部 CLI 与权限），返回就绪状态与缺失项。",
            "parameters": {
                "type": "object",
                "properties": {
                    "categories": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["runtime", "packages", "models", "weights", "tools", "permissions"],
                        },
                        "description": "可选：只检测指定分类，省略则全量检测。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_compute_targets",
            "description": "列出所有可用的训练与推理算力目标（本机 CPU/MPS/CUDA、Google Colab GPU、已注册远程 SSH/云端算力节点等）。",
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
            "name": "probe_compute_target",
            "description": "主动探测指定算力目标的实时连通性、硬件型号、可用显存/额度或活跃会话。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_id": {
                        "type": "string",
                        "description": "算力目标 ID（如 local、colab 或已注册的远程 SSH 节点 ID）。",
                    },
                },
                "required": ["target_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_rl_experiment",
            "description": "基于自然语言科研目标与历史训练指标，调用 Eureka 规划器生成结构化的 RL 奖励覆盖与训练实验方案。",
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "自然语言实验目标或调参指令（如「提升全向行走速度追踪精度并减小足底打滑」）。",
                    },
                    "run_id": {
                        "type": "string",
                        "description": "可选：作为基线的历史运行 ID（如 l7_walk_v1、l7_stand_v1、l7_shanshenbu_v1）。",
                    },
                },
                "required": ["instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_rl_training",
            "description": "启动一项强化学习策略训练任务（支持 stand / walk / shanshenbu），支持指定算力目标、奖励权重覆盖与 dry_run 安全预检。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "enum": ["stand", "walk", "shanshenbu"],
                        "description": "训练任务类型：stand（抗推站立）、walk（全向行走）、shanshenbu（29-DoF 闪身步模仿）。",
                    },
                    "framework": {
                        "type": "string",
                        "enum": list(VALID_RL_FRAMEWORKS),
                        "description": "可选：RL 训练框架，mjx（默认 JAX / MuJoCo MJX）或 pytorch_mjlab（PyTorch / mjlab）。",
                    },
                    "compute_target": {
                        "type": "string",
                        "description": "可选：目标算力节点 ID（如 colab、local 或自定义 SSH 算力目标）。",
                    },
                    "iterations": {
                        "type": "integer",
                        "description": "可选：PPO 训练迭代轮数（1~10000）。",
                    },
                    "num_envs": {
                        "type": "integer",
                        "description": "可选：MJX 并行仿真环境数（16~65536）。",
                    },
                    "policy_id": {
                        "type": "string",
                        "description": "可选：输出策略/运行 ID（仅限字母数字下划线连字符）。",
                    },
                    "reward_overrides": {
                        "type": "object",
                        "description": "可选：覆盖 RewardConfig 中的奖励权重与域随机化参数。",
                    },
                    "ref_npz": {
                        "type": "string",
                        "description": "可选：29-DoF 模仿任务 (shanshenbu) 的自定义参考轨迹路径（须位于 rl_lab/assets/ 下）。",
                    },
                    "gpu": {
                        "type": "string",
                        "enum": ["T4", "L4", "A100", "H100"],
                        "description": "可选：云端 Colab GPU 型号（T4 / L4 / A100 / H100）。",
                    },
                    "keep_session": {
                        "type": "boolean",
                        "description": "可选：训练结束后是否保留远程 GPU 会话（默认 true）。",
                    },
                    "dry_run": {
                        "type": "boolean",
                        "description": "可选：为 true 时仅校验配置并生成执行计划，不真正启动后台训练进程。",
                    },
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_rl_training_status",
            "description": "查询当前活跃 RL 训练作业的实时进度、日志摘要，以及指定 run_id 或历史训练运行列表。",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "可选：查询指定运行 ID 的详细指标、Sim2Sim 评测与压力测试结果。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sim2sim_evaluation",
            "description": "在本地 CPU 真物理 MuJoCo 引擎上对指定 ONNX 策略运行闭环 Sim2Sim 评测与抗推扫描，生成 sim2sim_eval.json。",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "要评测的训练运行 ID（如 l7_walk_v1、l7_stand_v1、l7_shanshenbu_v1）。",
                    },
                    "vx": {"type": "number", "description": "可选：前向速度指令 (m/s，默认 0.0)。"},
                    "vy": {"type": "number", "description": "可选：侧向速度指令 (m/s，默认 0.0)。"},
                    "yaw_rate": {"type": "number", "description": "可选：偏航角速度指令 (rad/s，默认 0.0)。"},
                    "duration_sec": {"type": "number", "description": "可选：评测仿真时长（秒，默认 5.0）。"},
                },
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_sim2real_readiness",
            "description": "对指定策略运行 7 项 Sim2Real 部署检查（ONNX 完整性与前向有限性、契约对齐、直立稳定性、速度追踪、力矩余量、抗扰鲁棒性、安全限幅），输出 0~100 分、等级 A/B/C/F、安全限幅与建议。",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "训练运行 ID 或已安装策略 ID（如 l7_walk_v1、l7_stand_v1、xbot_l_walk_v1）。",
                    },
                },
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_sim2real_bundle",
            "description": "导出经过校验的自包含真机部署包 (.zip)，内含 policy.onnx、deploy_manifest.json、joint_mapping.yaml、可独立运行自检的 sim2real_runner.py（含 SafetyGuard 与目标 SDK 适配模板）及 VERIFICATION_REPORT.md。",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "要导出的训练运行 ID 或策略 ID（如 l7_walk_v1）。",
                    },
                    "target_sdk": {
                        "type": "string",
                        "enum": list(SIM2REAL_TARGETS.keys()),
                        "description": "可选：目标硬件 SDK 适配模板（generic_onnx / robotera_sdk / unitree_sdk2 / ros2_control），默认 generic_onnx。",
                    },
                },
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "install_rl_policy",
            "description": "将已完成的 RL 训练产出（rl_lab/outputs/<run_id> 中的 policy.onnx 与 policy_meta.json）安装到 Studio 策略库（policies/<policy_id>），使其可直接加载到 3D 策略运行台与压力测试。",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "源 RL 训练运行 ID（如 l7_walk_v1）。",
                    },
                    "policy_id": {
                        "type": "string",
                        "description": "可选：安装到 policies/ 的目标策略 ID（省略则沿用 run 的 policy_id）。",
                    },
                },
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "capture_sim_filmstrip",
            "description": "对当前 3D MuJoCo 仿真推进并拍摄多视角/多帧拼接胶片（filmstrip），导出到 exports/ 并可选返回 base64 图像供多模态 Agent 直接视觉审查姿态与接触。",
            "parameters": {
                "type": "object",
                "properties": {
                    "views": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：视角列表（最多 3 个，如 [\"front\", \"side\", \"hero\"]）。",
                    },
                    "num_frames": {
                        "type": "integer",
                        "description": "可选：采样帧数（1~8，默认 4）。",
                    },
                    "duration_s": {
                        "type": "number",
                        "description": "可选：采样期间推进仿真的总时长（秒，0~5.0，默认 1.5）。",
                    },
                    "include_base64": {
                        "type": "boolean",
                        "description": "可选：是否内嵌 base64 图像字段 image_b64（MCP 客户端会自动转为标准 image 视觉块，默认 true）。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_joint_diagnostics",
            "description": "读取当前机器人逐关节实时物理诊断（力矩利用率、限位裕度、速度、热/饱和风险排名），返回最关键的 Top-K 关节诊断列表。",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_k": {
                        "type": "integer",
                        "description": "可选：返回风险/负载排名前 K 个关节（1~64，默认 10）。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_policy_stress_suite",
            "description": "对指定 ONNX 策略执行 5 项隔离物理压力测试（标称、100N 强侧推、低摩擦 μ=0.25、+8kg 负重、20ms 通信延迟+噪声），并将 stress_test.json 同步写入 policies/<id>/ 与 rl_lab/outputs/<id>/ 以满足 Sim2Real 检查项 6。",
            "parameters": {
                "type": "object",
                "properties": {
                    "policy_id": {
                        "type": "string",
                        "description": "已安装策略 ID 或训练运行 ID（如 l7_walk_v1、l7_stand_v1、xbot_l_walk_v1）。",
                    },
                },
                "required": ["policy_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_dr_robustness_sweep",
            "description": "在隔离 MuJoCo 实例上运行域随机化二维网格扫描（grid，如摩擦×推力/刚度×阻尼）或全向极坐标抗推边界扫描（polar_push），输出存活热力图/鲁棒边界与量化评分。",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "可选：机器人模型 ID（省略则使用当前模型或 robotera_l7）。",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["grid", "polar_push"],
                        "description": "可选：扫描模式，grid（二维参数网格）或 polar_push（全向极坐标抗推扫描），默认 grid。",
                    },
                    "axis_x": {
                        "type": "string",
                        "description": "可选：grid 模式 X 轴参数名（如 friction_mu、kp、gravity_z、slope_deg）。",
                    },
                    "axis_y": {
                        "type": "string",
                        "description": "可选：grid 模式 Y 轴参数名（如 push_force_n、kd、wind_n）。",
                    },
                    "duration_s": {
                        "type": "number",
                        "description": "可选：每个采样点的仿真时长（秒，0.3~5.0，默认 1.5）。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_mjcf_asset",
            "description": "对指定机器人模型 ID 或工作区内 MJCF XML 文件执行模型结构检查（质量惯性合理性、关节限位与执行器匹配、接触/碰撞几何体、初始渗透与数值稳定性）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id_or_path": {
                        "type": "string",
                        "description": "已注册模型 ID（如 robotera_l7、unitree_g1）或工作区内 MJCF XML 路径。",
                    },
                },
                "required": ["model_id_or_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_sim2sim_contract",
            "description": "对指定 RL 运行或策略执行 Sim2Sim 观测/动作/PD 契约一致性审计（校验 ONNX 输入输出维度、joint_names 与 MJCF 关节/执行器对齐、kps/kds/default_dof_pos 长度与控制频率）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "训练运行 ID 或已安装策略 ID（如 l7_walk_v1、l7_stand_v1、xbot_l_walk_v1）。",
                    },
                },
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_rl_runs",
            "description": "横向对比 2~4 个 RL 训练运行的奖励权重差异（reward_config diff）、训练终态指标、Sim2Sim 实测表现与 Sim2Real 部署检查得分，输出对比矩阵与推荐策略。",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 4,
                        "description": "要横向对比的 2~4 个运行 ID（如 [\"l7_walk_v1\", \"l7_stand_v1\"]）。",
                    },
                },
                "required": ["run_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_trajectory_quality",
            "description": "对动作库中的指定轨迹执行物理与数值质量检查（NaN/Inf 有限性、三阶加加速度 jerk 平滑度、关节限位饱和/越界率、静止帧比例与时长），输出 0~100 分、等级、通过状态、各项指标与问题列表。",
            "parameters": {
                "type": "object",
                "properties": {
                    "motion_id": {
                        "type": "string",
                        "description": "动作库中的动作 ID（如 闪身步_原版视频_robotera_l7）或动作名称。",
                    },
                },
                "required": ["motion_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_lerobot_dataset",
            "description": "将动作库轨迹或当前仿真动作导出为 HuggingFace LeRobot v2.1 或 v3.0 标准格式 .zip 数据集，保存至 exports/ 目录并返回下载链接、帧数统计与质量检查摘要。",
            "parameters": {
                "type": "object",
                "properties": {
                    "motion_id": {
                        "type": "string",
                        "description": "可选：要导出的动作库动作 ID（省略则录制当前仿真或指定 action_id）。",
                    },
                    "action_id": {
                        "type": "string",
                        "description": "可选：在线录制导出时执行的内置预设动作 ID（如 squat、wave、march）。",
                    },
                    "duration_sec": {
                        "type": "number",
                        "description": "可选：在线录制仿真轨迹的时长（秒，0.2~30.0，默认 2.5）。",
                    },
                    "fps": {
                        "type": "number",
                        "description": "可选：数据集采样帧率（5~120 Hz，默认 30.0）。",
                    },
                    "format_version": {
                        "type": "string",
                        "enum": ["v2.1", "v3.0"],
                        "description": "可选：LeRobot 数据集格式版本（v2.1 或 v3.0，默认 v2.1）。",
                    },
                    "dataset_name": {
                        "type": "string",
                        "description": "可选：导出数据集名称前缀（省略则自动按模型/动作命名）。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_workspace_settings",
            "description": "读取 MujoLab 持久化工作台配置（workbench、simulation、agent、training、sim2real、integrations、keybindings）与已修改项。",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": [
                            "workbench",
                            "simulation",
                            "agent",
                            "training",
                            "sim2real",
                            "integrations",
                            "keybindings",
                        ],
                        "description": "可选：仅读取指定配置分组，省略则返回全部生效配置。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_workspace_settings",
            "description": "按 schema 校验并持久化修改 MujoLab settings.json（支持嵌套对象或点分键如 simulation.default_kp），可选立即同步仿真默认参数到实时 MuJoCo 引擎。",
            "parameters": {
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "object",
                        "description": "待更新的配置字典，例如 {'simulation.default_kp': 150} 或 {'sim2real': {'default_target_sdk': 'robotera_sdk'}}。",
                    },
                    "apply_to_sim": {
                        "type": "boolean",
                        "description": "若为 true，写入后立即将 simulation.* 默认参数应用到当前实时 MuJoCo 视口。",
                    },
                },
                "required": ["patch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "import_custom_robot",
            "description": "导入自定义 URDF/MJCF XML 文本并通过 MjSpec 自动修复惯量、视觉/碰撞分流、自碰排除与执行器，注册为 custom:<slug>。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "自定义机器人名称"},
                    "xml_text": {"type": "string", "description": "URDF 或 MJCF XML 全文"},
                    "auto_fix": {"type": "boolean", "description": "是否自动运行 MjSpec 洁净编译（默认 true）"},
                },
                "required": ["name", "xml_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "auto_fix_mjcf_asset",
            "description": "对已有模型（内置或 custom:<slug>）执行 MjSpec 确定性洁净编译（修复 mjMINVAL、分流视觉/碰撞、补执行器与排除静置自碰）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {"type": "string", "description": "目标模型 ID"},
                    "collision_mode": {"type": "string", "enum": ["primitive_capsule", "coacd", "keep"]},
                },
                "required": ["model_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_mjlab_scaffold",
            "description": "为任意内置或 BYOR 机器人自动生成标准 mjlab (MuJoCo Warp + rsl_rl) 可训练任务包与预对齐 deploy_contract.yaml。",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {"type": "string", "description": "目标机器人 ID"},
                    "task_type": {"type": "string", "enum": ["velocity_flat", "velocity_rough", "motion_tracking"]},
                    "num_envs": {"type": "integer", "description": "并行环境数（默认 4096）"},
                },
                "required": ["model_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "import_policy_contract",
            "description": "解析 Isaac Lab env.yaml / mjlab / unitree_rl_lab deploy.yaml 或声明式契约 YAML，并可选热更新到当前已加载策略。",
            "parameters": {
                "type": "object",
                "properties": {
                    "yaml_text": {"type": "string", "description": "契约 YAML/JSON 文本"},
                    "model_id": {"type": "string", "description": "可选目标模型 ID"},
                    "apply": {"type": "boolean", "description": "是否立即热应用到当前策略运行器"},
                },
                "required": ["yaml_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scrub_policy_debug",
            "description": "时间旅行调试 Sim2Sim 策略：查询回放缓冲区、倒带/单步定位异常帧并检查逐维观测/动作通道。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["status", "scrub", "step", "channels"]},
                    "index": {"type": "integer", "description": "目标回放帧索引（scrub/channels 时使用）"},
                    "delta": {"type": "integer", "description": "单步偏移量（+1 前进 / -1 后退）"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sysid_calibration",
            "description": "运行 Real2Sim 动力学辨识（使用当前真机日志或自动生成演示扰动日志），拟合阻尼/惯量/干摩擦/延迟并输出 ±2σ DR 区间与校准 MJCF。",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {"type": "string", "description": "模型 ID（未加载日志时自动生成该机型演示日志）"},
                    "fit_delay": {"type": "boolean", "description": "是否执行离散控制延迟扫描（默认 true）"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compose_scene",
            "description": "使用 MjSpec 在当前机器人上程序化组合地形、台阶、操作台与多机位虚拟相机（或一键加载 SO-101 桌面 VLA 沙盒）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "preset_id": {"type": "string", "enum": ["so101_tabletop", "stairs_course", "rough_cobble", "tabletop_manipulation"]},
                    "base_model_id": {"type": "string", "description": "基准机器人 ID（so101_tabletop 可省略）"},
                    "load_into_studio": {"type": "boolean", "description": "是否立即载入实时 3D 视口（默认 true）"},
                },
                "required": ["preset_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_vla_benchmark",
            "description": "连接远程 OpenPi WebSocket / LeRobot HTTP 或本地 Mock VLA 策略，在随机化桌面场景运行多回合评测并返回成功率与 3D 预测动作轨迹。",
            "parameters": {
                "type": "object",
                "properties": {
                    "protocol": {"type": "string", "enum": ["mock_local_chunk", "openpi_ws", "lerobot_http"]},
                    "endpoint_url": {"type": "string", "description": "远程 VLA 服务端 URL"},
                    "prompt": {"type": "string", "description": "自然语言任务指令"},
                    "episodes": {"type": "integer", "description": "评测回合数（默认 3）"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_lerobot_v3_dataset",
            "description": "录制并导出严格符合 LeRobotDataset v3.0 规范（合并分片 Parquet + 多相机 MP4 + GR00T modality.json）的多回合视觉数据集。",
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_name": {"type": "string", "description": "数据集名称"},
                    "task_description": {"type": "string", "description": "自然语言任务描述"},
                    "record_demo_episodes": {"type": "integer", "description": "导出前若会话为空，自动采集的示例回合数（默认 2）"},
                },
                "required": [],
            },
        },
    },
]


def _load_sim_tools() -> list[dict[str, Any]]:
    try:
        from studio.nl.tools import SIM_TOOLS  # noqa: PLC0415

        return list(SIM_TOOLS)
    except Exception:
        return []


def get_all_tools() -> list[dict[str, Any]]:
    """Return unified OpenAI-compatible tool definitions (``SIM_TOOLS`` + ``RESEARCH_TOOLS``)."""
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for item in [*_load_sim_tools(), *RESEARCH_TOOLS]:
        fn = item.get("function") if isinstance(item, dict) else None
        name = str(fn.get("name") or "") if isinstance(fn, dict) else ""
        if name and name not in seen:
            seen.add(name)
            merged.append(item)
    return merged


def openai_tool_to_mcp(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAI function-calling tool schema into an MCP ``Tool`` object."""
    fn = tool.get("function") if isinstance(tool, dict) else {}
    if not isinstance(fn, dict):
        fn = {}
    params = fn.get("parameters")
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}, "required": []}
    return {
        "name": str(fn.get("name") or ""),
        "description": str(fn.get("description") or ""),
        "inputSchema": params,
    }


def get_mcp_tools() -> list[dict[str, Any]]:
    """Return all unified tools formatted for MCP ``tools/list``."""
    return [openai_tool_to_mcp(t) for t in get_all_tools()]


def _normalize_target_item(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    for attr in ("as_dict", "to_dict"):
        fn = getattr(item, attr, None)
        if callable(fn):
            out = fn()
            if isinstance(out, dict):
                return dict(out)
    return {"id": str(getattr(item, "id", item)), "raw": repr(item)}


def _detect_local_compute_info() -> dict[str, Any]:
    cpu_count = os.cpu_count() or 1
    arch = platform.machine()
    sys_name = platform.system()
    has_nvidia_smi = bool(shutil.which("nvidia-smi"))
    mps_available = sys_name == "Darwin" and arch in ("arm64", "aarch64")
    accelerator = "cuda" if has_nvidia_smi else ("mps" if mps_available else "cpu")
    return {
        "id": "local",
        "name": f"本机 {sys_name} ({arch}, {cpu_count} CPU 核)",
        "kind": "local",
        "provider": "local",
        "accelerator": accelerator,
        "cpu_count": cpu_count,
        "platform": platform.platform(),
        "python": sys.executable,
        "available": True,
        "status": "ready",
        "supports": ["sim2sim_eval", "sim2real_export", "onnx_inference", "short_rl_test"],
    }


def _call_compatible(fn: Any, pos_args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Call ``fn(*pos_args, **accepted_kwargs)`` while filtering kwargs to its signature."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    bound_pos = {p.name for p in params[: len(pos_args)]}
    if has_var_kw:
        filtered = {k: v for k, v in kwargs.items() if k not in bound_pos}
    else:
        accepted = {p.name for p in params} - bound_pos
        filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return fn(*pos_args, **filtered)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


class ResearchAgentExecutor:
    """Unified executor dispatching both ``RESEARCH_TOOLS`` and ``SIM_TOOLS``."""

    def __init__(self, state: Any) -> None:
        self._state = state
        self._sim_executor: Any = None

    def _get_sim_executor(self) -> Any:
        if self._sim_executor is None:
            from studio.nl.tools import SimToolExecutor  # noqa: PLC0415

            self._sim_executor = SimToolExecutor(self._state)
        return self._sim_executor

    def _get_studio(self) -> Any:
        if hasattr(self._state, "ensure_studio"):
            return self._state.ensure_studio()
        studio = getattr(self._state, "studio", None)
        if studio is not None:
            return studio
        return self._get_sim_executor().studio

    def _get_policy_runner(self) -> Any:
        if hasattr(self._state, "ensure_policy"):
            return self._state.ensure_policy()
        runner = getattr(self._state, "policy", None)
        if runner is not None:
            return runner
        from studio.policy.runner import PolicyRunner  # noqa: PLC0415

        return PolicyRunner(policies_dir=self._policies_dir())

    def _get_rl_manager(self) -> Any:
        if hasattr(self._state, "ensure_rl"):
            return self._state.ensure_rl()
        return getattr(self._state, "rl_manager", None)

    def _get_env_manager(self) -> Any:
        if hasattr(self._state, "ensure_env"):
            return self._state.ensure_env()
        return getattr(self._state, "env_manager", None)

    def _rl_outputs_dir(self) -> Path:
        rl_mgr = self._get_rl_manager()
        out_dir = getattr(rl_mgr, "outputs_dir", None)
        return Path(out_dir) if out_dir else DEFAULT_RL_OUTPUTS_DIR

    def _policies_dir(self) -> Path:
        pol_dir = getattr(self._state, "policies_dir", None)
        return Path(pol_dir) if pol_dir else POLICIES_DIR

    def _exports_dir(self) -> Path:
        exp_dir = getattr(self._state, "exports_dir", None)
        return Path(exp_dir) if exp_dir else EXPORTS_DIR

    def _motions_dir(self) -> Path:
        m_dir = getattr(self._state, "motions_dir", None)
        if m_dir:
            return Path(m_dir)
        from studio.core.config import MOTIONS_DIR  # noqa: PLC0415

        return MOTIONS_DIR

    def _get_compute_registry(self) -> Any:
        rl_mgr = self._get_rl_manager()
        reg = getattr(rl_mgr, "compute_registry", None)
        if reg is not None:
            return reg
        reg = getattr(self._state, "compute_registry", None)
        if reg is not None:
            return reg
        from studio.rl.compute import ComputeRegistry  # noqa: PLC0415

        return ComputeRegistry()

    def list_tools(self) -> list[dict[str, Any]]:
        return get_all_tools()

    def list_mcp_tools(self) -> list[dict[str, Any]]:
        return get_mcp_tools()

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

        research_handlers = {
            "inspect_local_environment": self.inspect_local_environment,
            "list_compute_targets": self.list_compute_targets,
            "probe_compute_target": self.probe_compute_target,
            "propose_rl_experiment": self.propose_rl_experiment,
            "start_rl_training": self.start_rl_training,
            "get_rl_training_status": self.get_rl_training_status,
            "run_sim2sim_evaluation": self.run_sim2sim_evaluation,
            "check_sim2real_readiness": self.check_sim2real_readiness,
            "export_sim2real_bundle": self.export_sim2real_bundle,
            "install_rl_policy": self.install_rl_policy,
            "capture_sim_filmstrip": self.capture_sim_filmstrip,
            "get_joint_diagnostics": self.get_joint_diagnostics,
            "run_policy_stress_suite": self.run_policy_stress_suite,
            "run_dr_robustness_sweep": self.run_dr_robustness_sweep,
            "audit_mjcf_asset": self.audit_mjcf_asset,
            "audit_sim2sim_contract": self.audit_sim2sim_contract,
            "compare_rl_runs": self.compare_rl_runs,
            "check_trajectory_quality": self.check_trajectory_quality,
            "export_lerobot_dataset": self.export_lerobot_dataset,
            "get_workspace_settings": self.get_workspace_settings,
            "update_workspace_settings": self.update_workspace_settings,
            "import_custom_robot": self.import_custom_robot,
            "auto_fix_mjcf_asset": self.auto_fix_mjcf_asset,
            "generate_mjlab_scaffold": self.generate_mjlab_scaffold,
            "import_policy_contract": self.import_policy_contract,
            "scrub_policy_debug": self.scrub_policy_debug,
            "run_sysid_calibration": self.run_sysid_calibration,
            "compose_scene": self.compose_scene,
            "run_vla_benchmark": self.run_vla_benchmark,
            "export_lerobot_v3_dataset": self.export_lerobot_v3_dataset,
        }

        tool_name = str(name or "").strip()
        fn = research_handlers.get(tool_name)
        if fn is not None:
            try:
                sig = inspect.signature(fn)
                filtered = {k: v for k, v in args.items() if k in sig.parameters}
                return fn(**filtered)
            except Exception as exc:
                return {"ok": False, "tool": tool_name, "error": f"{type(exc).__name__}: {exc}"}

        sim_names = {
            str((t.get("function") or {}).get("name") or "")
            for t in _load_sim_tools()
        }
        if tool_name in sim_names:
            return self._get_sim_executor().execute(tool_name, args)

        return {
            "ok": False,
            "tool": tool_name,
            "error": f"未知工具: {tool_name}",
            "available_tools": sorted([*research_handlers.keys(), *sim_names]),
        }

    # ------------------------------------------------------------------
    # 1. inspect_local_environment
    # ------------------------------------------------------------------
    def inspect_local_environment(self, categories: list[str] | None = None) -> dict[str, Any]:
        env_mgr = self._get_env_manager()
        if env_mgr is None:
            return {"ok": False, "error": "EnvManager 未初始化"}
        cat_list = [str(c).strip() for c in categories if str(c).strip()] if isinstance(categories, list) else None
        return env_mgr.inspect(categories=cat_list)

    # ------------------------------------------------------------------
    # 2. list_compute_targets
    # ------------------------------------------------------------------
    def list_compute_targets(self) -> dict[str, Any]:
        reg = self._get_compute_registry()
        if reg is not None and callable(getattr(reg, "list_targets", None)):
            raw = reg.list_targets()
            if isinstance(raw, dict) and "targets" in raw:
                targets = [_normalize_target_item(t) for t in (raw.get("targets") or [])]
                return {"ok": True, "source": "compute_registry", "count": len(targets), **raw, "targets": targets}
            if isinstance(raw, list):
                targets = [_normalize_target_item(t) for t in raw]
                return {"ok": True, "source": "compute_registry", "count": len(targets), "targets": targets}

        # Fallback only if custom state injects a non-standard compute_registry
        targets = [_detect_local_compute_info()]
        rl_mgr = self._get_rl_manager()
        colab_info: dict[str, Any] = {}
        if rl_mgr is not None and hasattr(rl_mgr, "_probe_colab_nonblocking"):
            try:
                colab_info = rl_mgr._probe_colab_nonblocking()
            except Exception:
                colab_info = {}
        elif rl_mgr is not None and hasattr(rl_mgr, "probe_colab"):
            try:
                colab_info = rl_mgr.probe_colab(force=False)
            except Exception:
                colab_info = {}

        targets.append(
            {
                "id": "colab",
                "name": "Google Colab 云端 GPU (T4 / L4 / A100 / H100)",
                "kind": "colab",
                "provider": "colab_cli",
                "available": bool(colab_info.get("available")),
                "installed": bool(colab_info.get("installed")),
                "status": "ready" if colab_info.get("available") else "unavailable",
                "balance": colab_info.get("balance"),
                "sessions": colab_info.get("sessions") or [],
                "error": colab_info.get("error") or "",
                "supports": ["mjx_rl_train"],
            }
        )
        return {
            "ok": True,
            "source": "builtin_fallback",
            "count": len(targets),
            "targets": targets,
        }

    # ------------------------------------------------------------------
    # 3. probe_compute_target
    # ------------------------------------------------------------------
    def probe_compute_target(self, target_id: str) -> dict[str, Any]:
        tid = str(target_id or "").strip()
        if not tid:
            return {"ok": False, "error": "请提供 target_id"}

        reg = self._get_compute_registry()
        if reg is not None and callable(getattr(reg, "probe_target", None)):
            res = reg.probe_target(tid)
            if isinstance(res, dict):
                reachable = bool(
                    res.get("reachable")
                    if "reachable" in res
                    else res.get("available", res.get("ok", True))
                )
                return {"ok": bool(res.get("ok", True)), "target_id": tid, "reachable": reachable, **res}
            norm = _normalize_target_item(res)
            reachable = bool(
                norm.get("reachable")
                if "reachable" in norm
                else norm.get("available", norm.get("status") != "unreachable")
            )
            return {"ok": True, "target_id": tid, "reachable": reachable, "probe": norm}

        return {"ok": False, "target_id": tid, "error": f"未找到算力目标: {tid}"}

    # ------------------------------------------------------------------
    # 4. propose_rl_experiment
    # ------------------------------------------------------------------
    def propose_rl_experiment(self, instruction: str, run_id: str | None = None) -> dict[str, Any]:
        text = str(instruction or "").strip()
        if not text:
            return {"ok": False, "error": "请提供自然语言科研目标 instruction"}
        rl_mgr = self._get_rl_manager()
        if rl_mgr is None:
            return {"ok": False, "error": "RLTrainingManager 未初始化"}
        rid = str(run_id).strip() if run_id is not None and str(run_id).strip() else None
        plan = rl_mgr.nl_plan(instruction=text, run_id=rid)
        return {"ok": True, **plan} if isinstance(plan, dict) else {"ok": True, "plan": plan}

    # ------------------------------------------------------------------
    # 5. start_rl_training
    # ------------------------------------------------------------------
    def start_rl_training(
        self,
        task: str,
        framework: str | None = None,
        compute_target: str | None = None,
        iterations: int | None = None,
        num_envs: int | None = None,
        policy_id: str | None = None,
        reward_overrides: dict[str, Any] | None = None,
        ref_npz: str | None = None,
        gpu: str | None = None,
        keep_session: bool | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        task_clean = str(task or "").strip().lower()
        if task_clean not in ("stand", "walk", "shanshenbu"):
            return {"ok": False, "error": f"不支持的 task: {task!r}，可选: stand, walk, shanshenbu"}

        framework_clean = validate_rl_framework(framework if framework is not None else DEFAULT_RL_FRAMEWORK)
        payload: dict[str, Any] = {"task": task_clean, "framework": framework_clean}
        if compute_target is not None and str(compute_target).strip():
            payload["compute_target"] = str(compute_target).strip()
        if iterations is not None:
            it_val = int(iterations)
            if not (1 <= it_val <= 10000):
                return {"ok": False, "error": "iterations 必须在 1..10000 之间"}
            payload["iterations"] = it_val
        if num_envs is not None:
            ne_val = int(num_envs)
            if not (2 <= ne_val <= 65536):
                return {"ok": False, "error": "num_envs 必须在 2..65536 之间"}
            payload["num_envs"] = ne_val
        if policy_id is not None and str(policy_id).strip():
            payload["policy_id"] = validate_run_id(str(policy_id).strip())
        if reward_overrides is not None:
            if not isinstance(reward_overrides, dict):
                return {"ok": False, "error": "reward_overrides 必须是 JSON 对象"}
            payload["reward_overrides"] = dict(reward_overrides)
        if ref_npz is not None and str(ref_npz).strip():
            ref_clean = str(ref_npz).strip()
            if "\x00" in ref_clean or ".." in ref_clean:
                return {"ok": False, "error": f"非法 ref_npz 路径: {ref_npz!r}"}
            ref_candidate = Path(ref_clean)
            if not ref_candidate.is_absolute():
                ref_candidate = (ROOT_DIR / ref_candidate).resolve()
            else:
                ref_candidate = ref_candidate.resolve()
            assets_root = (ROOT_DIR / "rl_lab" / "assets").resolve()
            if not (ref_candidate == assets_root or assets_root in ref_candidate.parents):
                return {"ok": False, "error": f"ref_npz 必须位于 rl_lab/assets/ 目录内: {ref_npz!r}"}
            if not ref_candidate.is_file():
                return {"ok": False, "error": f"参考轨迹文件不存在: {ref_npz!r}"}
            payload["ref_npz"] = ref_clean
        if gpu is not None and str(gpu).strip():
            gpu_clean = str(gpu).strip().upper()
            if gpu_clean not in ("T4", "L4", "A100", "H100"):
                return {"ok": False, "error": f"不支持的 gpu: {gpu!r}，可选: T4, L4, A100, H100"}
            payload["gpu"] = gpu_clean
        if keep_session is not None:
            payload["keep_session"] = bool(keep_session)

        if bool(dry_run):
            target_id = payload.get("compute_target") or "colab"
            reg = self._get_compute_registry()
            if reg is not None and callable(getattr(reg, "get_target", None)):
                try:
                    reg.get_target(target_id)
                except Exception as exc:
                    return {"ok": False, "dry_run": True, "validated": False, "error": f"无效算力目标 {target_id}: {exc}"}
            rl_mgr = self._get_rl_manager()
            active_job = rl_mgr.get_active_job(include_idle=False) if rl_mgr is not None else None
            active_conflict = bool(active_job and active_job.get("status") in ("starting", "running"))
            return {
                "ok": True,
                "dry_run": True,
                "validated": True,
                "active_job_conflict": active_conflict,
                "task": task_clean,
                "framework": framework_clean,
                "compute_target": target_id,
                "payload": payload,
                "message": (
                    "dry_run 校验通过（注意：当前已有活跃训练任务运行中，正式启动前请先停止或等待完成）"
                    if active_conflict
                    else "dry_run 校验通过（未写入磁盘、未启动真实训练子进程）"
                ),
            }

        rl_mgr = self._get_rl_manager()
        if rl_mgr is None:
            return {"ok": False, "error": "RLTrainingManager 未初始化"}
        res = rl_mgr.start_training(payload)
        return {"ok": True, **res} if isinstance(res, dict) else {"ok": True, "result": res}

    # ------------------------------------------------------------------
    # 6. get_rl_training_status
    # ------------------------------------------------------------------
    def get_rl_training_status(self, run_id: str | None = None) -> dict[str, Any]:
        rl_mgr = self._get_rl_manager()
        if rl_mgr is None:
            return {"ok": False, "error": "RLTrainingManager 未初始化"}

        active_job = rl_mgr.get_active_job(include_idle=True)
        runs = rl_mgr.list_runs()
        detail: dict[str, Any] | None = None
        if run_id is not None and str(run_id).strip():
            detail = rl_mgr.get_run_detail(str(run_id).strip())

        return {
            "ok": True,
            "active_job": active_job,
            "runs_count": len(runs),
            "recent_runs": runs[:10],
            "run_detail": detail,
        }

    # ------------------------------------------------------------------
    # 7. run_sim2sim_evaluation
    # ------------------------------------------------------------------
    def run_sim2sim_evaluation(
        self,
        run_id: str,
        vx: float = 0.0,
        vy: float = 0.0,
        yaw_rate: float = 0.0,
        duration_sec: float = 5.0,
    ) -> dict[str, Any]:
        rl_mgr = self._get_rl_manager()
        if rl_mgr is None:
            return {"ok": False, "error": "RLTrainingManager 未初始化"}
        return rl_mgr.run_sim2sim_eval(
            str(run_id).strip(),
            vx=finite_float(vx, "vx", lo=-2.0, hi=2.0),
            vy=finite_float(vy, "vy", lo=-1.5, hi=1.5),
            yaw_rate=finite_float(yaw_rate, "yaw_rate", lo=-2.0, hi=2.0),
            duration_sec=finite_float(duration_sec, "duration_sec", lo=0.5, hi=30.0),
            export_mp4=False,
        )

    # ------------------------------------------------------------------
    # 8. check_sim2real_readiness
    # ------------------------------------------------------------------
    def check_sim2real_readiness(self, run_id: str) -> dict[str, Any]:
        return evaluate_sim2real_readiness(
            str(run_id).strip(),
            rl_outputs_dir=self._rl_outputs_dir(),
            policies_dir=self._policies_dir(),
        )

    # ------------------------------------------------------------------
    # 9. export_sim2real_bundle
    # ------------------------------------------------------------------
    def export_sim2real_bundle(
        self,
        run_id: str,
        target_sdk: str = "generic_onnx",
    ) -> dict[str, Any]:
        return export_sim2real_bundle(
            str(run_id).strip(),
            target_sdk=str(target_sdk or "generic_onnx").strip(),
            exports_dir=self._exports_dir(),
            rl_outputs_dir=self._rl_outputs_dir(),
            policies_dir=self._policies_dir(),
        )

    # ------------------------------------------------------------------
    # 10. install_rl_policy
    # ------------------------------------------------------------------
    def install_rl_policy(
        self,
        run_id: str,
        policy_id: str | None = None,
    ) -> dict[str, Any]:
        clean_run = validate_run_id(run_id)
        clean_pid = validate_run_id(policy_id) if policy_id is not None and str(policy_id).strip() else None
        rl_mgr = self._get_rl_manager()
        if rl_mgr is None:
            return {"ok": False, "error": "RLTrainingManager 未初始化"}
        res = rl_mgr.install_run_policy(clean_run, policy_id=clean_pid)
        return {"ok": True, **res} if isinstance(res, dict) else {"ok": True, "result": res}

    # ------------------------------------------------------------------
    # 11. capture_sim_filmstrip
    # ------------------------------------------------------------------
    def capture_sim_filmstrip(
        self,
        views: list[str] | None = None,
        num_frames: int = 4,
        duration_s: float = 1.5,
        include_base64: bool = True,
    ) -> dict[str, Any]:
        from studio.sim.sweep import capture_sim_filmstrip as _capture  # noqa: PLC0415

        studio = self._get_studio()
        n_frames = max(1, min(int(num_frames), 8))
        dur = finite_float(duration_s, "duration_s", lo=0.0, hi=5.0)
        clean_views = (
            [str(v).strip() for v in views if str(v).strip()][:3]
            if isinstance(views, list)
            else None
        )
        kwargs: dict[str, Any] = {
            "exports_dir": self._exports_dir(),
            "num_frames": n_frames,
            "duration_s": dur,
            "include_base64": bool(include_base64),
        }
        gl_dispatch = getattr(self._state, "run_on_gl_thread", None)
        if callable(gl_dispatch):
            kwargs["gl_dispatch"] = gl_dispatch
        if clean_views is not None:
            kwargs["views"] = clean_views
        res = _call_compatible(_capture, (studio,), kwargs)
        return {"ok": True, **res} if isinstance(res, dict) else {"ok": True, "result": res}

    # ------------------------------------------------------------------
    # 12. get_joint_diagnostics
    # ------------------------------------------------------------------
    def get_joint_diagnostics(self, top_k: int = 10) -> dict[str, Any]:
        from studio.sim.sweep import get_joint_diagnostics as _diag  # noqa: PLC0415

        studio = self._get_studio()
        k = max(1, min(int(top_k), 64))
        res = _call_compatible(_diag, (studio,), {"top_k": k})
        return {"ok": True, **res} if isinstance(res, dict) else {"ok": True, "result": res}

    # ------------------------------------------------------------------
    # 13. run_policy_stress_suite
    # ------------------------------------------------------------------
    def run_policy_stress_suite(self, policy_id: str) -> dict[str, Any]:
        clean_pid = validate_run_id(policy_id)
        policies_root = self._policies_dir()
        outputs_root = self._rl_outputs_dir()

        report: dict[str, Any]
        has_managed_runner = hasattr(self._state, "ensure_policy") or getattr(self._state, "policy", None) is not None
        runner = self._get_policy_runner()
        owned_runner = (not has_managed_runner) and hasattr(runner, "close")
        try:
            try:
                report = runner.run_stress_suite(policy_id=clean_pid)
            except FileNotFoundError:
                # Allow running stress suite directly on an uninstalled rl_lab/outputs/<id> run
                run_dir = (outputs_root.resolve() / clean_pid).resolve()
                if run_dir.parent != outputs_root.resolve() or not run_dir.is_dir():
                    raise
                from studio.policy.runner import PolicyRunner  # noqa: PLC0415

                temp_runner = PolicyRunner(policies_dir=outputs_root, look=getattr(runner, "look", None))
                try:
                    report = temp_runner.run_stress_suite(policy_id=clean_pid)
                finally:
                    temp_runner.close()
        finally:
            if owned_runner:
                runner.close()

        saved_paths: list[str] = []
        serialized = json.dumps(report, ensure_ascii=False, indent=2)
        for root in (policies_root, outputs_root):
            try:
                base_res = root.resolve()
                cand_dir = (base_res / clean_pid).resolve()
                if cand_dir.parent == base_res and cand_dir.is_dir():
                    target = cand_dir / "stress_test.json"
                    target.write_text(serialized, encoding="utf-8")
                    saved_paths.append(str(target))
            except OSError:
                continue

        if isinstance(report, dict):
            return {"ok": True, **report, "stress_test_saved_paths": saved_paths}
        return {"ok": True, "report": report, "stress_test_saved_paths": saved_paths}

    # ------------------------------------------------------------------
    # 14. run_dr_robustness_sweep
    # ------------------------------------------------------------------
    def run_dr_robustness_sweep(
        self,
        model_id: str | None = None,
        mode: str = "grid",
        axis_x: str | None = None,
        axis_y: str | None = None,
        duration_s: float = 1.5,
    ) -> dict[str, Any]:
        from studio.sim.sweep import run_dr_robustness_sweep as _sweep  # noqa: PLC0415

        mode_clean = str(mode or "grid").strip().lower()
        if mode_clean not in ("grid", "polar_push"):
            return {"ok": False, "error": f"不支持的 mode: {mode!r}，可选: grid, polar_push"}
        dur = finite_float(duration_s, "duration_s", lo=0.3, hi=5.0)
        resolved_model = str(model_id or "").strip() or None
        if not resolved_model:
            st_studio = getattr(self._state, "studio", None)
            resolved_model = str(getattr(st_studio, "model_id", "") or "robotera_l7")
        kwargs: dict[str, Any] = {
            "model_id": resolved_model,
            "mode": mode_clean,
            "duration_s": dur,
        }
        if axis_x is not None and str(axis_x).strip():
            kwargs["axis_x"] = str(axis_x).strip()
        if axis_y is not None and str(axis_y).strip():
            kwargs["axis_y"] = str(axis_y).strip()
        motions_dir = getattr(self._state, "motions_dir", None)
        if motions_dir is not None:
            kwargs["motions_dir"] = Path(motions_dir)
        res = _call_compatible(_sweep, (), kwargs)
        return {"ok": True, **res} if isinstance(res, dict) else {"ok": True, "result": res}

    # ------------------------------------------------------------------
    # 15. audit_mjcf_asset
    # ------------------------------------------------------------------
    def audit_mjcf_asset(self, model_id_or_path: str) -> dict[str, Any]:
        from studio.sim.sweep import audit_mjcf_asset as _audit  # noqa: PLC0415

        target = str(model_id_or_path or "").strip()
        if not target or "\x00" in target:
            return {"ok": False, "error": "请提供合法的 model_id_or_path"}
        res = _call_compatible(_audit, (target,), {})
        return {"ok": True, **res} if isinstance(res, dict) else {"ok": True, "result": res}

    # ------------------------------------------------------------------
    # 16. audit_sim2sim_contract
    # ------------------------------------------------------------------
    def audit_sim2sim_contract(self, run_id: str) -> dict[str, Any]:
        from studio.sim.sweep import audit_sim2sim_contract as _audit  # noqa: PLC0415

        clean_id = validate_run_id(run_id)
        kwargs: dict[str, Any] = {
            "rl_outputs_dir": self._rl_outputs_dir(),
            "policies_dir": self._policies_dir(),
        }
        res = _call_compatible(_audit, (clean_id,), kwargs)
        return {"ok": True, **res} if isinstance(res, dict) else {"ok": True, "result": res}

    # ------------------------------------------------------------------
    # 17. compare_rl_runs
    # ------------------------------------------------------------------
    def compare_rl_runs(self, run_ids: list[str]) -> dict[str, Any]:
        if not isinstance(run_ids, list):
            return {"ok": False, "error": "run_ids 必须是包含 2~4 个运行 ID 的数组"}
        clean_ids: list[str] = []
        for raw in run_ids:
            cid = validate_run_id(str(raw))
            if cid not in clean_ids:
                clean_ids.append(cid)
        if len(clean_ids) < 2 or len(clean_ids) > 4:
            return {"ok": False, "error": "compare_rl_runs 需要 2~4 个不同的 run_id"}

        rl_mgr = self._get_rl_manager()
        if rl_mgr is not None and callable(getattr(rl_mgr, "compare_runs", None)):
            res = rl_mgr.compare_runs(clean_ids)
            if isinstance(res, dict):
                return {"ok": True, **self._normalize_compare_runs_payload(res, clean_ids)}
            return {"ok": True, "comparison": res}

        return self._compare_rl_runs_fallback(clean_ids)

    @staticmethod
    def _normalize_compare_runs_payload(raw: dict[str, Any], run_ids: list[str]) -> dict[str, Any]:
        """Ensure consistent dual-key compatibility between RLTrainingManager.compare_runs and UI cards."""
        out = dict(raw)
        runs = out.get("runs")
        if isinstance(runs, list):
            norm_runs: list[dict[str, Any]] = []
            for item in runs:
                if not isinstance(item, dict):
                    continue
                row = dict(item)
                if "sim2sim" in row and "sim2sim_eval" not in row and isinstance(row["sim2sim"], dict):
                    row["sim2sim_eval"] = dict(row["sim2sim"])
                elif "sim2sim_eval" in row and "sim2sim" not in row and isinstance(row["sim2sim_eval"], dict):
                    row["sim2sim"] = dict(row["sim2sim_eval"])
                if "stress" in row and "stress_test" not in row and isinstance(row["stress"], dict):
                    row["stress_test"] = dict(row["stress"])
                elif "stress_test" in row and "stress" not in row and isinstance(row["stress_test"], dict):
                    row["stress"] = dict(row["stress_test"])
                norm_runs.append(row)
            out["runs"] = norm_runs

        # Populate reward_config_diff map from changed_weights array if absent
        if not isinstance(out.get("reward_config_diff"), dict):
            diff_map: dict[str, dict[str, Any]] = {}
            for entry in out.get("changed_weights") or []:
                if isinstance(entry, dict) and entry.get("key"):
                    vals = entry.get("values")
                    if isinstance(vals, dict):
                        diff_map[str(entry["key"])] = vals
            out["reward_config_diff"] = diff_map

        if not out.get("summary") and isinstance(out.get("runs"), list):
            n_diff = len(out.get("reward_config_diff") or {})
            best_id = out.get("recommended_run_id") or out.get("best_run_id") or (run_ids[-1] if run_ids else "")
            out["summary"] = (
                f"已对比 {len(out['runs'])} 个 RL 运行（{', '.join(run_ids)}），共发现 {n_diff} 项奖励权重差异"
                + (f"；建议优先关注 {best_id}。" if best_id else "。")
            )
        return out

    def _compare_rl_runs_fallback(self, run_ids: list[str]) -> dict[str, Any]:
        outputs_root = self._rl_outputs_dir()
        policies_root = self._policies_dir()

        rows: list[dict[str, Any]] = []
        all_reward_keys: set[str] = set()
        for rid in run_ids:
            run_dir = (outputs_root.resolve() / rid).resolve()
            pol_dir = (policies_root.resolve() / rid).resolve()
            search_dirs = [
                d
                for d, root in ((run_dir, outputs_root.resolve()), (pol_dir, policies_root.resolve()))
                if d.parent == root and d.is_dir()
            ]
            if not search_dirs:
                raise FileNotFoundError(f"未找到训练运行目录: {rid}")

            def _load_first(names: tuple[str, ...]) -> dict[str, Any]:
                for d in search_dirs:
                    for nm in names:
                        parsed = _read_json_dict(d / nm)
                        if parsed is not None:
                            return parsed
                return {}

            meta = _load_first(("policy_meta.json", "meta.json"))
            metrics_hist = _load_first(("metrics_history.json",))
            sim2sim_eval = _load_first(("sim2sim_eval.json",))
            stress_test = _load_first(("stress_test.json",))
            reward_cfg = _load_first(("reward_config.json",))
            if not reward_cfg:
                rc = meta.get("reward_config") or metrics_hist.get("reward_config")
                if isinstance(rc, dict):
                    reward_cfg = dict(rc)
            all_reward_keys.update(str(k) for k in reward_cfg.keys())

            hist = metrics_hist.get("history") if isinstance(metrics_hist.get("history"), list) else []
            final_metrics = (
                meta.get("final_metrics")
                if isinstance(meta.get("final_metrics"), dict)
                else (hist[-1] if hist and isinstance(hist[-1], dict) else {})
            )

            readiness_brief: dict[str, Any] = {}
            try:
                rep = evaluate_sim2real_readiness(
                    rid,
                    rl_outputs_dir=outputs_root,
                    policies_dir=policies_root,
                )
                readiness_brief = {
                    "score": rep.get("score"),
                    "grade": rep.get("grade"),
                    "ready": rep.get("ready"),
                }
            except Exception:
                readiness_brief = {"score": None, "grade": None, "ready": False}

            rows.append(
                {
                    "run_id": rid,
                    "policy_id": str(meta.get("policy_id") or rid),
                    "model_id": str(meta.get("model_id") or sim2sim_eval.get("model_id") or "robotera_l7"),
                    "task": str(meta.get("train_task") or meta.get("task") or ""),
                    "train_iterations": meta.get("train_iterations") or (len(hist) if hist else None),
                    "train_total_steps": meta.get("train_total_steps"),
                    "reward_config": reward_cfg,
                    "final_metrics": final_metrics,
                    "sim2sim_eval": {
                        "survived": sim2sim_eval.get("survived"),
                        "max_tilt_deg": sim2sim_eval.get("max_tilt_deg"),
                        "v_fwd_mean": sim2sim_eval.get("v_fwd_mean"),
                        "mean_slip_mm_s": sim2sim_eval.get("mean_slip_mm_s"),
                        "torque_rms_nm": sim2sim_eval.get("torque_rms_nm"),
                    }
                    if sim2sim_eval
                    else {},
                    "stress_test": {
                        "verdict": stress_test.get("verdict"),
                        "passed_count": stress_test.get("passed_count"),
                        "total_count": stress_test.get("total_count"),
                        "readiness_score": stress_test.get("readiness_score"),
                    }
                    if stress_test
                    else {},
                    "sim2real": readiness_brief,
                }
            )

        reward_diff: dict[str, dict[str, Any]] = {}
        for key in sorted(all_reward_keys):
            vals = {r["run_id"]: r["reward_config"].get(key) for r in rows}
            if len({json.dumps(v, sort_keys=True, ensure_ascii=False) for v in vals.values()}) > 1:
                reward_diff[key] = vals

        metric_rows = [
            {
                "metric": "sim2real_score",
                "label": "Sim2Real 部署检查得分",
                "unit": "/100",
                "values": {r["run_id"]: r["sim2real"].get("score") for r in rows},
            },
            {
                "metric": "sim2real_grade",
                "label": "Sim2Real 等级",
                "unit": "",
                "values": {r["run_id"]: r["sim2real"].get("grade") for r in rows},
            },
            {
                "metric": "max_tilt_deg",
                "label": "Sim2Sim 最大倾角",
                "unit": "°",
                "values": {r["run_id"]: r["sim2sim_eval"].get("max_tilt_deg") for r in rows},
            },
            {
                "metric": "v_fwd_mean",
                "label": "平均前向速度",
                "unit": "m/s",
                "values": {r["run_id"]: r["sim2sim_eval"].get("v_fwd_mean") for r in rows},
            },
            {
                "metric": "torque_rms_nm",
                "label": "关节力矩 RMS",
                "unit": "N·m",
                "values": {r["run_id"]: r["sim2sim_eval"].get("torque_rms_nm") for r in rows},
            },
            {
                "metric": "stress_readiness_score",
                "label": "压力测试评分",
                "unit": "/100",
                "values": {r["run_id"]: r["stress_test"].get("readiness_score") for r in rows},
            },
        ]

        def _rank_key(r: dict[str, Any]) -> tuple[float, float, int]:
            s2r = r["sim2real"].get("score")
            stress = r["stress_test"].get("readiness_score")
            surv = 1 if r["sim2sim_eval"].get("survived") else 0
            return (
                float(s2r) if isinstance(s2r, (int, float)) else -1.0,
                float(stress) if isinstance(stress, (int, float)) else -1.0,
                surv,
            )

        best = max(rows, key=_rank_key)
        best_id = str(best["run_id"])
        best_score = best["sim2real"].get("score")
        summary = (
            f"已对比 {len(rows)} 个 RL 运行（{', '.join(run_ids)}），共发现 {len(reward_diff)} 项奖励配置差异；"
            f"综合表现最优为 {best_id}"
            + (f"（Sim2Real {best_score}/100, {best['sim2real'].get('grade')}）" if best_score is not None else "")
            + "。"
        )
        return {
            "ok": True,
            "source": "local_fallback",
            "run_ids": run_ids,
            "count": len(rows),
            "runs": rows,
            "changed_weight_keys": sorted(reward_diff.keys()),
            "changed_weights": [{"key": k, "values": v} for k, v in reward_diff.items()],
            "reward_config_diff": reward_diff,
            "metric_comparison": metric_rows,
            "best_run_id": best_id,
            "recommended_run_id": best_id,
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # 18. check_trajectory_quality
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_motion_token(raw_id: str) -> str:
        clean = str(raw_id or "").strip()
        if not clean:
            raise ValueError("motion_id 不能为空")
        if "\x00" in clean or "/" in clean or "\\" in clean or ".." in clean or clean in (".", ".."):
            raise ValueError(f"非法 motion_id（禁止路径穿越或目录分隔符）: {raw_id!r}")
        return clean

    def _resolve_motion_token(self, motion_id: str) -> str:
        clean = self._validate_motion_token(motion_id)
        motions_root = self._motions_dir()
        if (motions_root / clean).is_dir():
            return clean
        try:
            from studio.sim.motion_library import list_motions  # noqa: PLC0415

            for item in list_motions(motions_root):
                mid = str(item.get("motion_id") or "").strip()
                mname = str(item.get("name") or "").strip()
                if clean == mid or (mname and (clean == mname or clean in mname or clean in mid)):
                    return mid
        except Exception:
            pass
        return clean

    def check_trajectory_quality(self, motion_id: str) -> dict[str, Any]:
        from studio.core.lerobot_export import (  # noqa: PLC0415
            check_trajectory_quality as _check_quality,
            load_motion_arrays,
        )

        clean_id = self._resolve_motion_token(motion_id)
        motions_dir = self._motions_dir()

        sig_load = inspect.signature(load_motion_arrays)
        load_params = list(sig_load.parameters.values())
        if load_params and load_params[0].name in ("motion_dir", "path", "dir_path"):
            from studio.sim.motion_library import motion_dir as _motion_dir  # noqa: PLC0415

            loaded = _call_compatible(load_motion_arrays, (_motion_dir(clean_id, motions_dir),), {})
        else:
            loaded = _call_compatible(
                load_motion_arrays,
                (clean_id,),
                {"motions_dir": motions_dir, "motion_id": clean_id},
            )

        sig_chk = inspect.signature(_check_quality)
        chk_params = list(sig_chk.parameters.values())
        chk_param_names = {p.name for p in chk_params}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in chk_params)

        if isinstance(loaded, dict):
            first_p = chk_params[0] if chk_params else None
            matched_keys = set(loaded.keys()) & chk_param_names
            can_unpack = bool(first_p is not None and first_p.name in loaded) or (
                bool(matched_keys)
                and all(
                    p.default is not inspect.Parameter.empty
                    or p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    or p.name in loaded
                    or p.name == "motion_id"
                    for p in chk_params
                )
            )
            if can_unpack:
                call_kw = {k: v for k, v in loaded.items() if has_var_kw or k in chk_param_names}
                if "motion_id" in chk_param_names and "motion_id" not in call_kw:
                    call_kw["motion_id"] = clean_id
                res = _check_quality(**call_kw)
            else:
                res = _call_compatible(_check_quality, (loaded,), {"motion_id": clean_id})
        elif isinstance(loaded, tuple):
            pos_slots = [
                p
                for p in chk_params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in chk_params)
            pos_to_pass = loaded if has_var_pos else loaded[: len(pos_slots)]
            res = _call_compatible(_check_quality, pos_to_pass, {"motion_id": clean_id})
        else:
            res = _call_compatible(_check_quality, (loaded,), {"motion_id": clean_id})

        if not isinstance(res, dict):
            for attr in ("as_dict", "to_dict"):
                fn = getattr(res, attr, None)
                if callable(fn):
                    res = fn()
                    break

        if isinstance(res, dict):
            extra_meta: dict[str, Any] = {}
            if isinstance(loaded, dict):
                if loaded.get("model_id"):
                    extra_meta["model_id"] = loaded["model_id"]
                if loaded.get("name"):
                    extra_meta["name"] = loaded["name"]
            out = {"ok": True, "motion_id": clean_id, **extra_meta, **res}
            out.setdefault("score", None)
            out.setdefault("grade", None)
            out.setdefault("passed", bool(out.get("ok")))
            out.setdefault("metrics", {})
            out.setdefault("issues", [])
            return out
        return {"ok": True, "motion_id": clean_id, "result": res}

    # ------------------------------------------------------------------
    # 19. export_lerobot_dataset
    # ------------------------------------------------------------------
    def export_lerobot_dataset(
        self,
        motion_id: str | None = None,
        action_id: str | None = None,
        duration_sec: float | None = None,
        fps: float | None = None,
        format_version: str = "v2.1",
        dataset_name: str | None = None,
    ) -> dict[str, Any]:
        from studio.core.lerobot_export import (  # noqa: PLC0415
            export_lerobot_dataset as _export_lerobot,
        )

        ver_raw = str(format_version or "v2.1").strip().lower()
        ver_map = {"v2.1": "v2.1", "2.1": "v2.1", "v3.0": "v3.0", "3.0": "v3.0"}
        if ver_raw not in ver_map:
            return {"ok": False, "error": f"不支持的 format_version: {format_version!r}，可选: v2.1, v3.0"}
        fmt_ver = ver_map[ver_raw]

        clean_motion_id: str | None = None
        if motion_id is not None and str(motion_id).strip():
            clean_motion_id = self._resolve_motion_token(str(motion_id))

        clean_action_id: str | None = None
        if action_id is not None and str(action_id).strip():
            clean_action_id = str(action_id).strip()

        clean_ds_name: str | None = None
        if dataset_name is not None and str(dataset_name).strip():
            ds_raw = str(dataset_name).strip()
            if "\x00" in ds_raw or "/" in ds_raw or "\\" in ds_raw or ".." in ds_raw:
                return {"ok": False, "error": f"非法 dataset_name: {dataset_name!r}"}
            clean_ds_name = ds_raw

        dur = finite_float(duration_sec, "duration_sec", lo=0.2, hi=30.0) if duration_sec is not None else None
        rate = finite_float(fps, "fps", lo=5.0, hi=120.0) if fps is not None else None

        sig_exp = inspect.signature(_export_lerobot)
        exp_params = sig_exp.parameters
        kwargs: dict[str, Any] = {
            "exports_dir": self._exports_dir(),
            "motions_dir": self._motions_dir(),
            "format_version": fmt_ver,
        }
        if "version" in exp_params and "format_version" not in exp_params:
            kwargs["version"] = fmt_ver
        if clean_motion_id is not None:
            kwargs["motion_id"] = clean_motion_id
        if clean_action_id is not None:
            kwargs["action_id"] = clean_action_id
        if dur is not None:
            kwargs["duration_sec"] = dur
        if rate is not None:
            kwargs["fps"] = rate
        if clean_ds_name is not None:
            kwargs["dataset_name"] = clean_ds_name
        if "studio" in exp_params:
            studio_param = exp_params["studio"]
            if clean_motion_id is None or studio_param.default is inspect.Parameter.empty:
                kwargs["studio"] = self._get_studio()
        if "state" in exp_params:
            kwargs["state"] = self._state
        if "model_id" in exp_params and clean_motion_id is None:
            st_studio = getattr(self._state, "studio", None)
            kwargs["model_id"] = str(getattr(st_studio, "model_id", "") or "robotera_l7")

        res = _call_compatible(_export_lerobot, (), kwargs)
        if not isinstance(res, dict):
            for attr in ("as_dict", "to_dict"):
                fn = getattr(res, attr, None)
                if callable(fn):
                    res = fn()
                    break
        if isinstance(res, dict):
            return {"ok": True, "format_version": fmt_ver, **res}
        return {"ok": True, "format_version": fmt_ver, "result": res}

    # ------------------------------------------------------------------
    # 20. get_workspace_settings
    # ------------------------------------------------------------------
    def get_workspace_settings(self, section: str | None = None) -> dict[str, Any]:
        from studio.core.settings import get_settings_snapshot  # noqa: PLC0415

        snap = get_settings_snapshot()
        sec = str(section or "").strip()
        if sec:
            if sec not in snap["effective"]:
                return {"ok": False, "error": f"未知配置分组: {sec}"}
            return {
                "ok": True,
                "section": sec,
                "config_path": snap["config_path"],
                "effective": snap["effective"][sec],
                "defaults": snap["defaults"][sec],
                "modified_keys": [k for k in snap["modified_keys"] if k.startswith(f"{sec}.")],
            }
        return {
            "ok": True,
            "config_path": snap["config_path"],
            "effective": snap["effective"],
            "modified_keys": snap["modified_keys"],
        }

    # ------------------------------------------------------------------
    # 21. update_workspace_settings
    # ------------------------------------------------------------------
    def update_workspace_settings(
        self,
        patch: dict[str, Any] | None = None,
        apply_to_sim: bool = False,
    ) -> dict[str, Any]:
        from studio.api.routes_settings import apply_simulation_defaults_to_studio  # noqa: PLC0415
        from studio.core.settings import patch_settings  # noqa: PLC0415

        if not isinstance(patch, dict) or not patch:
            return {"ok": False, "error": "patch 必须为非空 JSON 对象"}
        snap = patch_settings(patch)
        applied_sim: dict[str, Any] = {}
        if apply_to_sim:
            applied_sim = apply_simulation_defaults_to_studio(self._state, snap["effective"])
        return {
            "ok": True,
            "config_path": snap["config_path"],
            "effective": snap["effective"],
            "modified_keys": snap["modified_keys"],
            "applied_sim": applied_sim,
        }

    def import_custom_robot(self, name: str, xml_text: str, auto_fix: bool = True) -> dict[str, Any]:
        from studio.assets.compiler import import_custom_robot as _imp

        return _imp(name=name, xml_text=xml_text, auto_fix=bool(auto_fix))

    def auto_fix_mjcf_asset(self, model_id: str, collision_mode: str = "primitive_capsule") -> dict[str, Any]:
        from studio.assets.compiler import compile_clean_mjcf, sanitize_slug
        from studio.core.config import ensure_dir
        from studio.core.registry import CUSTOM_MODELS_DIR, get_model_spec

        spec = get_model_spec(model_id)
        if spec is None or not spec.path.is_file():
            return {"ok": False, "error": f"模型不存在: {model_id}"}
        slug = model_id[len("custom:") :] if model_id.startswith("custom:") else sanitize_slug(f"{model_id}_clean")
        out_dir = ensure_dir(CUSTOM_MODELS_DIR / slug / "compiled")
        return compile_clean_mjcf(spec.path, out_dir, slug=slug, display_name=spec.name, collision_mode=collision_mode)

    def generate_mjlab_scaffold(
        self, model_id: str, task_type: str = "velocity_flat", num_envs: int = 4096
    ) -> dict[str, Any]:
        from studio.rl.scaffold import generate_mjlab_scaffold as _gen

        return _gen(model_id=model_id, task_type=task_type, num_envs=int(num_envs), exports_dir=self._exports_dir())

    def import_policy_contract(
        self, yaml_text: str, model_id: str | None = None, apply: bool = False
    ) -> dict[str, Any]:
        from studio.policy.contract import parse_external_contract

        parsed = parse_external_contract(yaml_text, model_id=model_id)
        if apply:
            runner = self._get_policy_runner()
            applied = runner.apply_contract_override(parsed["contract"])
            return {**parsed, "applied": True, "state": applied["state"]}
        return parsed

    def scrub_policy_debug(self, action: str = "status", index: int | None = None, delta: int = 1) -> dict[str, Any]:
        runner = self._get_policy_runner()
        if action == "scrub":
            return runner.rewind_scrub(int(index or 0))
        if action == "step":
            return runner.rewind_step(int(delta))
        if action == "channels":
            return runner.debug_channels(index)
        return runner.rewind_status()

    def run_sysid_calibration(self, model_id: str | None = None, fit_delay: bool = True) -> dict[str, Any]:
        mgr = self._state.ensure_sysid()
        if mgr.status().get("active_log") is None:
            mid = str(model_id or getattr(self._state.studio, "model_id", "") or "mujolab_sandbox_biped")
            mgr.create_demo_log(mid)
        res = mgr.calibrate({"fit_delay": bool(fit_delay)})
        return {k: v for k, v in res.items() if k not in ("before_replay", "after_replay")}

    def compose_scene(
        self, preset_id: str, base_model_id: str | None = None, load_into_studio: bool = True
    ) -> dict[str, Any]:
        from studio.scene.composer import compose_scene_mjcf

        studio = self._get_studio()
        mid = str(base_model_id or studio.model_id)
        res = compose_scene_mjcf(base_model_id=mid, preset_id=preset_id)
        if load_into_studio:
            studio.load_model(res["model_id"])
        return res

    def run_vla_benchmark(
        self,
        protocol: str = "mock_local_chunk",
        endpoint_url: str = "",
        prompt: str = "pick up the red cube and place it in the green bin",
        episodes: int = 3,
    ) -> dict[str, Any]:
        vla = self._state.ensure_vla()
        vla.configure(protocol=protocol, endpoint_url=endpoint_url, prompt=prompt)
        return vla.run_benchmark(episodes=int(episodes), max_chunks=4, prompt=prompt)

    def export_lerobot_v3_dataset(
        self,
        dataset_name: str | None = None,
        task_description: str | None = None,
        record_demo_episodes: int = 2,
    ) -> dict[str, Any]:
        mgr = self._state.ensure_lerobot_v3()
        if mgr.status().get("episode_count", 0) == 0:
            studio = self._get_studio()
            for _ in range(max(1, min(5, int(record_demo_episodes)))):
                mgr.record_demo_episode(
                    studio,
                    duration_sec=0.8,
                    task_description=task_description or "robot manipulation demo",
                    render_cameras=False,
                )
        return mgr.export_v3_zip(dataset_name=dataset_name, exports_dir=self._exports_dir())


def get_research_pipeline_state(state: Any) -> dict[str, Any]:
    """Return the live 5-stage Agent-to-Sim-to-Real pipeline status (env, sim, compute, rl, sim2real)."""
    executor = ResearchAgentExecutor(state)

    # Stage 1: env
    env_stage: dict[str, Any]
    try:
        env_mgr = executor._get_env_manager()
        if env_mgr is not None:
            env_sum = env_mgr.quick_summary()
            env_stage = {
                "stage": "env",
                "status": env_sum.get("readiness", "unknown"),
                **env_sum,
            }
        else:
            env_stage = {"stage": "env", "status": "unavailable"}
    except Exception as exc:
        env_stage = {"stage": "env", "status": "error", "error": f"{type(exc).__name__}: {exc}"}

    # Stage 2: sim
    studio = getattr(state, "studio", None)
    if studio is not None:
        try:
            with studio.lock:
                m = studio.metrics()
                sim_stage = {
                    "stage": "sim",
                    "status": "ready",
                    "initialized": True,
                    "model_id": getattr(studio, "model_id", ""),
                    "control_mode": getattr(studio, "control_mode", ""),
                    "steps": int(getattr(studio, "steps", 0)),
                    "base_z": m.get("base_z"),
                    "fell": m.get("fell"),
                    "finite": m.get("finite"),
                }
        except Exception as exc:
            sim_stage = {"stage": "sim", "status": "error", "initialized": True, "error": str(exc)}
    else:
        sim_stage = {
            "stage": "sim",
            "status": "standby",
            "initialized": False,
            "model_id": None,
            "control_mode": None,
        }

    # Stage 3: compute
    compute_res = executor.list_compute_targets()
    targets = compute_res.get("targets") or []
    ready_targets = [
        t for t in targets if t.get("available") or t.get("status") == "ready" or t.get("enabled")
    ]
    compute_stage = {
        "stage": "compute",
        "status": "ready" if ready_targets else "degraded",
        "source": compute_res.get("source", "builtin_fallback"),
        "total_targets": len(targets),
        "available_targets": len(ready_targets),
        "target_ids": [t.get("id") for t in targets],
        "targets": targets,
    }

    # Stage 4: rl
    rl_mgr = executor._get_rl_manager()
    runs: list[dict[str, Any]] = []
    active_job: dict[str, Any] | None = None
    if rl_mgr is not None:
        try:
            runs = rl_mgr.list_runs()
            active_job = rl_mgr.get_active_job(include_idle=False)
        except Exception:
            runs = []
            active_job = None

    rl_status = "running" if (active_job and active_job.get("status") in ("starting", "running")) else ("ready" if runs else "idle")
    rl_stage = {
        "stage": "rl",
        "status": rl_status,
        "runs_count": len(runs),
        "active_job": active_job,
        "latest_run_id": runs[0].get("run_id") if runs else None,
        "run_ids": [r.get("run_id") for r in runs[:10]],
    }

    # Stage 5: sim2real
    exports_dir = executor._exports_dir()
    exported_bundles = (
        sorted(
            [p.name for p in exports_dir.glob("sim2real_*.zip") if p.is_file()],
            reverse=True,
        )
        if exports_dir.is_dir()
        else []
    )
    candidate_run_id: str | None = None
    for r in runs:
        if r.get("has_onnx") and r.get("run_id"):
            candidate_run_id = str(r["run_id"])
            break

    readiness_snapshot: dict[str, Any] | None = None
    if candidate_run_id:
        try:
            rep = evaluate_sim2real_readiness(
                candidate_run_id,
                rl_outputs_dir=executor._rl_outputs_dir(),
                policies_dir=executor._policies_dir(),
            )
            readiness_snapshot = {
                "run_id": rep["run_id"],
                "score": rep["score"],
                "grade": rep["grade"],
                "ready": rep["ready"],
                "summary": rep["summary"],
            }
        except Exception:
            readiness_snapshot = None

    sim2real_stage = {
        "stage": "sim2real",
        "status": "ready" if (readiness_snapshot and readiness_snapshot.get("ready")) else ("needs_review" if readiness_snapshot else "idle"),
        "target_sdks": list(SIM2REAL_TARGETS.keys()),
        "latest_readiness": readiness_snapshot,
        "exported_bundles_count": len(exported_bundles),
        "recent_bundles": exported_bundles[:10],
    }

    return {
        "ok": True,
        "updated_at": time.time(),
        "tools_count": len(get_all_tools()),
        "env": env_stage,
        "sim": sim_stage,
        "compute": compute_stage,
        "rl": rl_stage,
        "sim2real": sim2real_stage,
        "stages": {
            "env": env_stage,
            "sim": sim_stage,
            "compute": compute_stage,
            "rl": rl_stage,
            "sim2real": sim2real_stage,
        },
    }
