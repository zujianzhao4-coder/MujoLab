"""Interactive Embodied AI Learning Lab curriculum, automated A/B runner & benchmarks.

Each lab module couples structured robotics theory (30-second intuition, key
concepts, governing equations, reading references), runnable A/B MuJoCo
comparison experiments, curated DeepSeek coach prompts, interactive parameter
sliders, and a one-click live simulation launcher so learners verify equations
directly on real physics.
"""

from __future__ import annotations

import copy
import inspect
import math
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import MOTIONS_DIR, finite_float, safe_float
from studio.core.registry import MODEL_BY_ID
from studio.sim.engine import CONTROL_MODES, GRAVITY_PRESETS, SimStudio

EXTENDED_GRAVITY_PRESETS: dict[str, float] = {
    **GRAVITY_PRESETS,
    "jupiter": -24.79,
}

SURFACE_FRICTION_PRESETS: dict[str, float] = {
    "asphalt": 0.95,
    "rubber": 1.15,
    "wet_tile": 0.28,
    "ice": 0.05,
}

SURFACE_LABELS: dict[str, str] = {
    "asphalt": "柏油地面",
    "rubber": "高摩擦橡胶",
    "wet_tile": "湿滑瓷砖",
    "ice": "冰面",
}

DEFAULT_SLIDERS: list[dict[str, Any]] = [
    {"key": "kp", "label": "刚度 Kp", "min": 10.0, "max": 400.0, "step": 5.0, "default": 120.0, "unit": "N·m/rad"},
    {"key": "kd", "label": "阻尼 Kd", "min": 0.5, "max": 40.0, "step": 0.5, "default": 8.0, "unit": "N·m·s/rad"},
    {"key": "gravity_z", "label": "重力加速度 g", "min": -25.0, "max": 0.0, "step": 0.1, "default": -9.81, "unit": "m/s²"},
    {"key": "friction_mu", "label": "地面摩擦 μ", "min": 0.02, "max": 1.5, "step": 0.02, "default": 0.95, "unit": ""},
    {"key": "push_force_n", "label": "扰动推力", "min": 10.0, "max": 200.0, "step": 5.0, "default": 60.0, "unit": "N"},
]


def _sliders_with_defaults(**overrides: float) -> list[dict[str, Any]]:
    sliders = copy.deepcopy(DEFAULT_SLIDERS)
    for item in sliders:
        if item["key"] in overrides:
            item["default"] = float(overrides[item["key"]])
    return sliders


CURRICULUM_MODULES: list[dict[str, Any]] = [
    {
        "id": "lab_physics_mjcf",
        "index": "01",
        "title": "刚体动力学与 MJCF 物理建模",
        "subtitle": "Rigid-Body Dynamics, Contact Cones & Collision Envelopes",
        "level": "入门 · Foundation",
        "duration_min": 15,
        "target_view": "studio",
        "interaction_mode": "perturb",
        "summary": "理解广义坐标 (q, qdot)、视觉网格与碰撞体分离原则（Menagerie 规范）、以及地面反作用力与质心投影如何决定人形机器人静/动态平衡。",
        "concept_30s": "机器人不是漂浮在空中的动画：MJCF 把外观（Visual Mesh）和物理碰撞体（Collision Hull）拆开。只要关闭运动学锁定进入真实动力学积分（mj_step），重力与足底接触反作用力会立刻接管——质心一旦离开双足支撑面，没有闭环力矩就会倾倒。",
        "equation": "M(q) q̈ + C(q, q̇) q̇ + g(q) = τ + J_cᵀ f_c",
        "equation_note": "质量矩阵 M(q)、科氏/离心项 C、重力项 g 与接触约束力 f_c 共同决定每一步 mj_step 的加速度。",
        "key_concepts": [
            "Visual Mesh (group=2) vs Primitive Collision Hull (group=3)",
            "摩擦锥与接触维度 (condim=3/4) 及防穿透软接触参数 (solref/solimp)",
            "支撑多边形 (Support Polygon) 与质心投影 (CoM Projection)",
            "运动学前向 mj_forward 与动力学积分 mj_step 的区别",
        ],
        "tasks": [
            "打开「碰撞体」与「接触力」叠加层，观察星动 L7 脚底双足支撑面与法向力矢量",
            "在「物理推拽」模式下轻拉躯干，观察质心 (CoM) 偏出支撑面后的失衡过程",
            "将重力切换为「月球 (-1.62 m/s²)」与「地球 (-9.81 m/s²)」，对比下落与接触响应",
        ],
        "sim_config": {
            "model_id": "robotera_l7",
            "control_mode": "pd_servo",
            "params": {"gravity_preset": "earth", "kp": 120.0, "kd": 8.0, "speed": 1.0},
            "overlays": {
                "contact_points": True,
                "contact_forces": True,
                "com": True,
                "joint_axes": False,
                "collision_hulls": True,
            },
            "camera_preset": "hero",
        },
        "experiments": [
            {
                "id": "gravity_earth_vs_moon",
                "title": "地球 (-9.81) vs 月球 (-1.62) 自由重力下落对比",
                "description": "在无控自由物理模式下释放 Robotera L7，定量对比地球与月球重力下的重心下落速度、倾倒角与地面冲击力。",
                "model_id": "robotera_l7",
                "duration_s": 1.4,
                "primary_metric": "base_z_drop_m",
                "lower_is_better": True,
                "variant_a": {
                    "label": "地球重力 (-9.81 m/s²)",
                    "control_mode": "free_physics",
                    "params": {"gravity_preset": "earth"},
                },
                "variant_b": {
                    "label": "月球重力 (-1.62 m/s²)",
                    "control_mode": "free_physics",
                    "params": {"gravity_preset": "moon"},
                },
                "expected_takeaway": "月球重力仅约为地球的 1/6，相同时间内重心下坠幅度和足底冲击反力显著更小，给平衡控制器留出更充裕的响应窗口。",
            },
            {
                "id": "kinematic_vs_free_physics",
                "title": "运动学站立锁定 (standing_hold) vs 真物理无控 (free_physics)",
                "description": "直观对比仅做 mj_forward 的运动学展示与真实 mj_step 动力学积分的本质差异。",
                "model_id": "robotera_l7",
                "duration_s": 1.2,
                "primary_metric": "max_tilt_deg",
                "lower_is_better": True,
                "variant_a": {
                    "label": "真物理无控 (free_physics)",
                    "control_mode": "free_physics",
                    "params": {"gravity_preset": "earth"},
                },
                "variant_b": {
                    "label": "运动学保持 (standing_hold)",
                    "control_mode": "standing_hold",
                    "params": {"gravity_preset": "earth"},
                },
                "expected_takeaway": "standing_hold 只做几何位姿写入（mj_forward），不承受重力与接触力；真正的控制算法必须在 free_physics / pd_servo 下对抗重力项 g(q)。",
            },
        ],
        "coach_prompts": [
            "帮我跑一下地球和月球重力的对照实验，并解释为什么冲击力差这么多",
            "打开质心和接触力叠加层，告诉我现在 L7 的双脚受力均衡吗？",
            "什么是 MJCF 的视觉网格和碰撞体分离？为什么不能直接拿渲染网格做碰撞？",
        ],
        "interactive_sliders": _sliders_with_defaults(gravity_z=-9.81, kp=120.0, kd=8.0, friction_mu=0.95, push_force_n=50.0),
        "references": [
            {"name": "google-deepmind/mujoco", "url": "https://github.com/google-deepmind/mujoco", "tag": "物理引擎"},
            {"name": "google-deepmind/mujoco_menagerie", "url": "https://github.com/google-deepmind/mujoco_menagerie", "tag": "高质量 MJCF 规范"},
            {"name": "mujocolab/mjviser", "url": "https://github.com/mujocolab/mjviser", "tag": "交互可视化"},
        ],
    },
    {
        "id": "lab_pd_control",
        "index": "02",
        "title": "PD 伺服控制、阻抗与抗扰动",
        "subtitle": "Joint-Space PD Control, Damping Ratio & Impulse Rejection",
        "level": "进阶 · Control",
        "duration_min": 20,
        "target_view": "studio",
        "interaction_mode": "perturb",
        "summary": "在真实物理模式下调节刚度 Kp 与阻尼 Kd，直观观察欠阻尼震荡、过阻尼迟缓与重力稳态误差，并用实时交互推拽检验闭环抗扰动能力。",
        "concept_30s": "Kp 像弹簧的劲度系数，决定关节顶住重力和纠偏的力度；Kd 像减震器，吸收冲击动能防止来回甩动。高 Kp 配极低 Kd 会引发高频欠阻尼震荡甚至力矩饱和；合理提高 Kd 接近临界阻尼（ζ≈0.7~1.0），才能挨一推后稳稳刹停。",
        "equation": "τ = K_p (q_des − q) − K_d q̇",
        "equation_note": "过高 Kp 配合低 Kd 会诱发高频接触震颤；合理配比阻尼比 ζ = K_d / (2√(I·K_p)) ≈ 0.7~1.0 是 Sim2Real 关键。",
        "key_concepts": [
            "比例刚度 Kp 对抗重力下垂（稳态误差）的作用",
            "微分阻尼 Kd 抑制接触冲击与关节震荡",
            "执行器力矩饱和 (ctrlrange / forcerange) 与非线性失稳",
            "外力冲量扰动 (xfrc_applied) 与恢复裕度评估",
        ],
        "tasks": [
            "将 Kp 降至 40 并切换到 PD 物理模式，观察 Robotera L7 在重力下产生明显静态下垂",
            "将 Kp 升至 260 同时把 Kd 降到 1.5，观察关节出现高频欠阻尼抖动",
            "调回 Kp=140, Kd=14，施加 60N 侧向推力并观察临界阻尼闭环快速回正",
        ],
        "sim_config": {
            "model_id": "robotera_l7",
            "control_mode": "pd_servo",
            "params": {"gravity_preset": "earth", "kp": 120.0, "kd": 8.0, "speed": 1.0},
            "overlays": {
                "contact_points": True,
                "contact_forces": True,
                "com": True,
                "joint_axes": True,
                "collision_hulls": False,
            },
            "camera_preset": "front",
        },
        "experiments": [
            {
                "id": "pd_underdamped_vs_critical",
                "title": "欠阻尼震荡 (Kp=260, Kd=1.5) vs 临界阻尼稳态 (Kp=140, Kd=14)",
                "description": "对 Robotera L7 施加相同的 60N 外力推击，定量对比高刚度低阻尼与临界阻尼配比的倾角震荡、峰值力矩与恢复稳定性。",
                "model_id": "robotera_l7",
                "duration_s": 1.6,
                "primary_metric": "peak_torque_nm",
                "lower_is_better": True,
                "variant_a": {
                    "label": "欠阻尼震荡 (Kp=260, Kd=1.5)",
                    "control_mode": "pd_servo",
                    "params": {"gravity_preset": "earth", "kp": 260.0, "kd": 1.5},
                    "push": {"force_n": 60.0, "direction_deg": 90.0, "duration_s": 0.14, "at_s": 0.16},
                },
                "variant_b": {
                    "label": "临界阻尼稳态 (Kp=140, Kd=14)",
                    "control_mode": "pd_servo",
                    "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 14.0},
                    "push": {"force_n": 60.0, "direction_deg": 90.0, "duration_s": 0.14, "at_s": 0.16},
                },
                "expected_takeaway": "高 Kp 配合过低 Kd 缺乏速度阻尼耗散，推击后诱发更剧烈的峰值力矩与足底冲击反力（GRF 尖峰与接触震颤）；Kp=140, Kd=14 接近临界阻尼，峰值力矩与足底冲击均大幅降低且零自碰。",
            },
            {
                "id": "pd_low_kp_sag_vs_nominal",
                "title": "低刚度下垂 (Kp=25, Kd=4) vs 正常刚度 (Kp=140, Kd=12)",
                "description": "无额外推力下直接对比低 Kp 导致的重力静态下垂与标准刚度支撑高度。",
                "model_id": "robotera_l7",
                "duration_s": 1.4,
                "primary_metric": "base_z_drop_m",
                "lower_is_better": True,
                "variant_a": {
                    "label": "低刚度下垂 (Kp=25, Kd=4)",
                    "control_mode": "pd_servo",
                    "params": {"gravity_preset": "earth", "kp": 25.0, "kd": 4.0},
                },
                "variant_b": {
                    "label": "标准刚度 (Kp=140, Kd=12)",
                    "control_mode": "pd_servo",
                    "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 12.0},
                },
                "expected_takeaway": "Kp 过小时关节回复力矩不足以平衡重力矩，膝/髋产生静态下垂误差；适当增大 Kp 能显著收紧稳态高度误差。",
            },
        ],
        "coach_prompts": [
            "跑一次欠阻尼 (Kp=260, Kd=1.5) vs 临界阻尼 (Kp=140, Kd=14) 对比实验并解读曲线",
            "把当前仿真台调到 Kp=140, Kd=14，再往右侧推 60N 看看能不能站稳",
            "为什么把 Kp 调很高反而容易让机器人发抖甚至摔倒？",
        ],
        "interactive_sliders": _sliders_with_defaults(kp=140.0, kd=14.0, gravity_z=-9.81, friction_mu=0.95, push_force_n=60.0),
        "references": [
            {"name": "roboterax/humanoid-gym", "url": "https://github.com/roboterax/humanoid-gym", "tag": "星动纪元 RL/PD"},
            {"name": "google-deepmind/mujoco_playground", "url": "https://github.com/google-deepmind/mujoco_playground", "tag": "MJX 物理训练"},
        ],
    },
    {
        "id": "lab_wholebody_ik",
        "index": "03",
        "title": "全身微分逆运动学 (Mink QP-IK)",
        "subtitle": "Task-Space Differential IK, Jacobians & Joint-Limit QP",
        "level": "进阶 · Kinematics",
        "duration_min": 20,
        "target_view": "studio",
        "interaction_mode": "ik",
        "summary": "基于 Mink 二次规划微分逆解，在保持双脚与骨盆稳定的前提下，用鼠标直接拖拽机器人手腕/肘部末端，实时体验多任务加权与关节限位约束。",
        "concept_30s": "正向运动学告诉你“关节转这么多，手在哪”，逆运动学（IK）反过来算“手要到这儿，全身关节怎么配合”。Mink 把末端误差、姿态舒适度与关节硬限位写成每帧可解的二次规划（QP）；一旦目标超出工作空间或接近奇异点，求解误差会陡增且多个关节顶到限位。",
        "equation": "min_v  Σ w_i ‖J_i v − e_i‖² + λ‖v‖²   s.t.  q_min ≤ q + vΔt ≤ q_max",
        "equation_note": "Mink 将末端位置误差 e_i、姿态正则 (PostureTask) 与关节软限位统一为每帧毫秒级 QP 问题。",
        "key_concepts": [
            "几何雅可比矩阵 J(q) 与任务空间速度映射",
            "多任务权重优先级：脚底锁定 > 末端追踪 > 舒适姿态正则",
            "阻尼最小二乘 (DLS) 避免奇异点速度爆炸",
            "交互式示教采样：一键导出 NPZ/CSV 轨迹数据集",
        ],
        "tasks": [
            "进入「IK 拖拽」模式，点击选中星动 L7 的左手或右手末端连杆并拖动",
            "观察拖拽过程中脚底保持贴地、肩肘腰部协同联动且不突破限位",
            "运行稳态触达 (0.08m) vs 过伸奇异边缘 (0.32m) A/B 实验，对比 IK 残差与质心偏移",
        ],
        "sim_config": {
            "model_id": "robotera_l7",
            "control_mode": "standing_hold",
            "params": {"gravity_preset": "earth", "speed": 1.0},
            "overlays": {
                "contact_points": False,
                "contact_forces": False,
                "com": True,
                "joint_axes": True,
                "collision_hulls": False,
            },
            "camera_preset": "front",
        },
        "experiments": [
            {
                "id": "ik_reach_vs_singular",
                "title": "稳态触达 (dx=0.08m) vs 过伸奇异边缘 (dx=0.32m)",
                "description": "用 Mink QP-IK 分别牵引左腕至工作空间内部与手臂过伸奇异边缘，量化末端追踪误差 (cm)、质心偏移 (cm) 与关节限位触发数。",
                "model_id": "robotera_l7",
                "duration_s": 1.2,
                "primary_metric": "final_ik_error_cm",
                "lower_is_better": True,
                "variant_a": {
                    "label": "稳态触达 (dx=0.08m)",
                    "kind": "ik_drag",
                    "control_mode": "standing_hold",
                    "ik_drag": {"body_name": "left_wrist_roll_link", "offset_xyz": [0.08, 0.02, 0.04]},
                },
                "variant_b": {
                    "label": "过伸奇异边缘 (dx=0.32m)",
                    "kind": "ik_drag",
                    "control_mode": "standing_hold",
                    "ik_drag": {"body_name": "left_wrist_roll_link", "offset_xyz": [0.32, 0.55, 0.45]},
                },
                "expected_takeaway": "在舒适工作空间内 (0.08m) Mink QP-IK 误差可达厘米级且质心几乎不偏移；拉向 0.32m 过伸奇异边界时，肘/肩关节迅速触及限位导致末端误差与质心偏移同步上升。",
            },
        ],
        "coach_prompts": [
            "运行稳态触达 (0.08m) vs 过伸奇异边缘 (0.32m) 对比实验，看看 IK 误差和质心变化",
            "把相机聚焦到左肘和左腕关节，打开关节坐标轴和质心投影",
            "Mink 里的阻尼项 λ‖v‖² 和 PostureTask 分别起到什么保护作用？",
        ],
        "interactive_sliders": _sliders_with_defaults(kp=120.0, kd=8.0, gravity_z=-9.81, friction_mu=0.95, push_force_n=45.0),
        "references": [
            {"name": "kevinzakka/mink", "url": "https://github.com/kevinzakka/mink", "tag": "QP 微分逆解"},
            {"name": "nerfstudio-project/viser", "url": "https://github.com/nerfstudio-project/viser", "tag": "Web 3D 交互标杆"},
        ],
    },
    {
        "id": "lab_dexterous_hand",
        "index": "04",
        "title": "摩擦力、接触力学与多指灵巧手",
        "subtitle": "Friction Cones, Tactile Forces & 20-DoF XHand1 Pro-U",
        "level": "高阶 · Manipulation",
        "duration_min": 25,
        "target_view": "hand",
        "interaction_mode": "orbit",
        "summary": "理解库仑摩擦锥（‖f_t‖ ≤ μ·f_n）如何同时支配足底防滑与灵巧手抓握，并解剖 XHand1 Pro-U 20 自由度零自碰包络与五指触觉接触力。",
        "concept_30s": "无论是指尖捏住光滑物体还是双脚踩在地面抗侧推，核心都是同一条库仑摩擦锥不等式 ‖f_tangent‖ ≤ μ·f_normal。在冰面（μ≈0.05）上摩擦锥极窄，很小的侧向切力就会突破静摩擦导致持续打滑；提高 μ 或增加法向夹紧力才能锁住接触。",
        "equation": "‖f_tangent‖ ≤ μ · f_normal,   τ_finger = J_tipᵀ f_contact",
        "equation_note": "指尖弹性垫片与足底橡胶的高摩擦椭圆锥 (condim=3/4) 配合零自碰包络，是稳定抓握与双足抓地的物理基石。",
        "key_concepts": [
            "库仑摩擦锥边界：柏油 (μ=0.9) vs 冰面 (μ=0.05) 对侧向抗滑移的决定性影响",
            "MuJoCo 接触优先级 (geom_priority) 与摩擦合成规则",
            "原始 CAD 47 万三角面导致指间粘连的包络简化方案",
            "每指实时接触力 (mj_contactForce) 与触觉反馈闭环",
        ],
        "tasks": [
            "运行「柏油高摩擦 (μ=0.9) vs 冰面低摩擦 (μ=0.05)」A/B 对照实验，观察相同侧推力下的足底滑移距离差异",
            "加载 XHand 右手依次演示「张开 / 剪刀手 / OK / 捏取」，验证精简碰撞包络下零自碰分离",
            "在桌面抓取场景闭合五指接触物体，观察五指实时接触力 (N) 变化",
        ],
        "sim_config": {
            "model_id": "robotera_xhand_right",
            "control_mode": "standing_hold",
            "params": {"gravity_preset": "earth", "speed": 1.0},
            "overlays": {
                "contact_points": True,
                "contact_forces": True,
                "com": False,
                "joint_axes": False,
                "collision_hulls": False,
            },
            "camera_preset": "hero",
            "enable_grasp_scene": True,
        },
        "experiments": [
            {
                "id": "friction_asphalt_vs_ice",
                "title": "柏油高摩擦 (μ=0.9) vs 冰面低摩擦 (μ=0.05) 侧向抗滑移实验",
                "description": "对 Robotera L7 施加相同的 75N 侧向推力，在柏油地与冰面上直接对比水平滑移位移 (m)、倾角与平衡保持能力。",
                "model_id": "robotera_l7",
                "duration_s": 1.6,
                "primary_metric": "slip_disp_m",
                "lower_is_better": True,
                "variant_a": {
                    "label": "柏油高摩擦 (μ=0.90)",
                    "control_mode": "pd_servo",
                    "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 12.0},
                    "environment": {"surface_preset": "asphalt", "friction_mu": 0.90},
                    "push": {"force_n": 75.0, "direction_deg": 90.0, "duration_s": 0.16, "at_s": 0.14},
                },
                "variant_b": {
                    "label": "冰面低摩擦 (μ=0.05)",
                    "control_mode": "pd_servo",
                    "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 12.0},
                    "environment": {"surface_preset": "ice", "friction_mu": 0.05},
                    "push": {"force_n": 75.0, "direction_deg": 90.0, "duration_s": 0.16, "at_s": 0.14},
                },
                "expected_takeaway": "柏油地 (μ=0.9) 的静摩擦上限远高于 75N 侧推力，脚底几乎原地咬合；冰面 (μ=0.05) 最大切向摩擦力不足以抵消冲击，足底产生明显侧向滑移甚至引发倾倒。",
            },
        ],
        "coach_prompts": [
            "跑一下柏油高摩擦 (μ=0.9) vs 冰面低摩擦 (μ=0.05) 对照实验，看看滑移距离差多少",
            "把当前地面切换成冰面，再轻推机器人 65N 现场演示打滑",
            "MuJoCo 里两个接触面摩擦系数不同时怎么合成？为什么需要设置 geom_priority？",
        ],
        "interactive_sliders": _sliders_with_defaults(friction_mu=0.90, push_force_n=75.0, kp=140.0, kd=12.0, gravity_z=-9.81),
        "references": [
            {"name": "roboterax/xhand1-pro-u", "url": "https://github.com/roboterax/xhand1-pro-u", "tag": "星动灵巧手官方模型"},
            {"name": "dexsuite/dex-retargeting", "url": "https://github.com/dexsuite/dex-retargeting", "tag": "向量优化手部重定向"},
        ],
    },
    {
        "id": "lab_video_retarget",
        "index": "05",
        "title": "视频人体提姿与 GMR 动作重定向",
        "subtitle": "MediaPipe Heavy / RTMW3D -> Anatomical Bone-Scaled Mink IK",
        "level": "高阶 · Retargeting",
        "duration_min": 25,
        "target_view": "motion",
        "interaction_mode": "orbit",
        "summary": "掌握单目视频到人形机器人动作数据的完整管线：3D 骨架识别、GMR 解剖骨长比例映射、滤波防滑脚，以及在真实动力学下检验重定向动作的物理可行性。",
        "concept_30s": "视频提取出的运动学轨迹（qpos）在纯播放模式下看起来完美，是因为它忽略了牛顿定律。一旦放到真实 MuJoCo 物理引擎里追踪，没有重心/姿态闭环补偿的纯 PD 极易倾倒，只有叠加全身平衡控制（WBC）与平滑防滑脚处理才能把人类动作真正站稳地跑出来。",
        "equation": "p_child^R = p_parent^R + L_bone^R · unit(p_child^H − p_parent^H)",
        "equation_note": "按机器人真实骨长重构绝对解剖目标并约束接触脚不滑移，再用真物理追踪验证动力学可行性。",
        "key_concepts": [
            "MediaPipe BlazePose Heavy (33点) vs RTMW3D ONNX (133点) 对比",
            "逐关键点置信度门控与 One-Euro / Savitzky-Golay 保峰滤波",
            "脚底接触检测与水平滑步漂移抑制 (Foot-Skating mm/s)",
            "运动学参考 vs 真物理 (PD Only vs PD+WBC) 物理可行性诊断",
        ],
        "tasks": [
            "运行「PD Only 无平衡 vs PD+WBC 真物理追踪」A/B 实验，对比动态动作追踪误差与站立存活率",
            "在视频动作迁移室对比源视频骨架与 3D 机器人同步姿态，检查滑脚与关节限位",
            "让 DeepSeek 对《闪身步》运行物理可行性诊断并给出调参修复建议",
        ],
        "sim_config": {
            "model_id": "robotera_l7",
            "control_mode": "standing_hold",
        },
        "experiments": [
            {
                "id": "retarget_pd_only_vs_wbc",
                "title": "PD Only 无平衡 vs PD+WBC 真物理动作追踪",
                "description": "在真实 MuJoCo 动力学步进下追踪同一段动态动作，对比裸关节 PD 控制与全身平衡控制 (PD+WBC) 的倾角、存活率、关节 RMSE 与可行性评分。",
                "model_id": "robotera_l7",
                "duration_s": 1.6,
                "primary_metric": "feasibility_score",
                "lower_is_better": False,
                "variant_a": {
                    "label": "PD Only（无平衡补偿）",
                    "kind": "motion_track",
                    "control_mode": "pd_servo",
                    "disable_wbc": True,
                    "params": {"gravity_preset": "earth", "kp": 130.0, "kd": 10.0},
                },
                "variant_b": {
                    "label": "PD + WBC（全身平衡追踪）",
                    "kind": "motion_track",
                    "control_mode": "pd_servo",
                    "disable_wbc": False,
                    "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 12.0},
                },
                "expected_takeaway": "仅靠关节空间 PD 追踪视频动作无法抵抗重心偏移与地面反力扰动，极易失稳；叠加 CoM+躯干姿态 WBC 反馈后，可行性评分和动态存活时间大幅提升。",
            },
        ],
        "coach_prompts": [
            "帮我诊断一下闪身步的物理可行性，给出评分和修复参数建议",
            "运行 PD Only vs PD+WBC 真物理动作追踪对比实验，看看差距有多大",
            "为什么单目视频重定向经常出现滑脚（Foot-Skating）？工程上怎么治理？",
        ],
        "interactive_sliders": _sliders_with_defaults(kp=140.0, kd=12.0, gravity_z=-9.81, friction_mu=0.95, push_force_n=50.0),
        "references": [
            {"name": "YanjieZe/GMR", "url": "https://github.com/YanjieZe/GMR", "tag": "通用运动重定向 SOTA"},
            {"name": "open-mmlab/rtmlib", "url": "https://github.com/open-mmlab/rtmlib", "tag": "RTMW3D ONNX"},
            {"name": "zju3dv/GVHMR", "url": "https://github.com/zju3dv/GVHMR", "tag": "世界系 3D 人体恢复"},
        ],
    },
    {
        "id": "lab_rl_sim2sim",
        "index": "06",
        "title": "抗推扰动与 Sim2Real 域随机化",
        "subtitle": "Push Recovery, Domain Randomization & ONNX Sim2Sim",
        "level": "研究 · RL & Sim2Sim",
        "duration_min": 30,
        "target_view": "policy",
        "interaction_mode": "orbit",
        "summary": "用渐进式外力推击与物理软球撞击测量控制器的抗扰动边界（Push Recovery Threshold），并理解域随机化（摩擦/质量/推力）为何能帮助 RL 策略跨越 Sim2Real 鸿沟。",
        "concept_30s": "仿真里完美的策略搬到真机常会失效，因为真实世界有未知推力、地面摩擦变化和执行器延迟。通过系统施加不同强度的外力冲击（45N → 130N）并监测最大倾角、足底 GRF 峰值与恢复时间，我们能定量找出当前控制器的抗扰动安全边界。",
        "equation": "a_t = π_θ(o_t),   q_target = q_0 + α · clip(a_t, −1, 1)",
        "equation_note": "策略在 50Hz 输出残差关节角指令，底层以 500Hz PD 力矩执行；抗推恢复裕度是 Sim2Sim/Sim2Real 核心指标。",
        "key_concepts": [
            "抗推恢复阈值 (Push Recovery Threshold) 与 ZMP/倾角边界",
            "域随机化：在训练期随机扰动地面摩擦 μ、重心质量与外力冲量",
            "高低频解耦控制（Policy Decimation = 10）与观测对齐",
            "同源动作跨本体迁移：L7 / Star1 / G1 / H1 / X2 横向对比",
        ],
        "tasks": [
            "运行「温和推力 (45N) vs 强冲击扰动 (130N)」A/B 实验，对比最大倾角、足底峰值 GRF 与是否失稳",
            "在仿真台发射物理软球撞击机器人，观察瞬时冲量下的回正过程",
            "结合策略评估室或多机竞技场，对比不同机型与参数在推击下的生存表现",
        ],
        "sim_config": {
            "model_id": "robotera_l7",
            "control_mode": "pd_servo",
            "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 12.0, "speed": 1.0},
            "overlays": {
                "contact_points": True,
                "contact_forces": True,
                "com": True,
                "joint_axes": False,
                "collision_hulls": False,
            },
            "camera_preset": "hero",
        },
        "experiments": [
            {
                "id": "push_gentle_vs_heavy",
                "title": "温和推力 (45N) vs 强冲击扰动 (130N) 抗扰极限评测",
                "description": "对站立平衡中的 Robotera L7 分别施加 45N 与 130N 侧向推力冲量，测量最大躯干倾角、足底峰值反力 GRF、恢复耗时与倾倒阈值。",
                "model_id": "robotera_l7",
                "duration_s": 1.8,
                "primary_metric": "max_tilt_deg",
                "lower_is_better": True,
                "variant_a": {
                    "label": "温和推力 (45N)",
                    "control_mode": "pd_servo",
                    "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 12.0},
                    "push": {"force_n": 45.0, "direction_deg": 90.0, "duration_s": 0.14, "at_s": 0.16},
                },
                "variant_b": {
                    "label": "强冲击扰动 (130N)",
                    "control_mode": "pd_servo",
                    "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 12.0},
                    "push": {"force_n": 130.0, "direction_deg": 90.0, "duration_s": 0.18, "at_s": 0.16},
                },
                "expected_takeaway": "45N 扰动处于踝-髋平衡策略的线性恢复区内，躯干小幅晃动后迅速回正；130N 强冲击会逼近或突破单靠原地脚踝策略的恢复边界，需要迈步策略 (Capture Point) 或更强 RL 抗扰策略。",
            },
        ],
        "coach_prompts": [
            "跑一次温和推力 (45N) vs 强冲击扰动 (130N) 实验，分析最大倾角和足底 GRF",
            "朝机器人扔一个 4kg、6m/s 的物理软球，看看它能不能抗住",
            "Sim2Real 训练中为什么要做域随机化（Domain Randomization）？通常随机化哪些物理参数？",
        ],
        "interactive_sliders": _sliders_with_defaults(push_force_n=90.0, kp=140.0, kd=12.0, friction_mu=0.95, gravity_z=-9.81),
        "references": [
            {"name": "roboterax/humanoid-gym", "url": "https://github.com/roboterax/humanoid-gym", "tag": "Isaac -> MuJoCo Sim2Sim"},
            {"name": "huggingface/lerobot", "url": "https://github.com/huggingface/lerobot", "tag": "具身数据集与策略生态"},
            {"name": "datawhalechina/every-embodied", "url": "https://github.com/datawhalechina/every-embodied", "tag": "中文具身开源教程"},
        ],
    },
]

CURATED_RESOURCES: list[dict[str, str]] = [
    {
        "name": "YanjieZe / GMR",
        "category": "动作重定向 SOTA",
        "author": "Yanjie Ze (Stanford)",
        "url": "https://github.com/YanjieZe/GMR",
        "highlight": "两阶段通用运动重定向（解剖骨长缩放 + Mink 非线性 IK），当前人形遥操作/动作迁移黄金标准",
    },
    {
        "name": "kevinzakka / mink",
        "category": "全身微分逆解",
        "author": "Kevin Zakka (DeepMind / Berkeley)",
        "url": "https://github.com/kevinzakka/mink",
        "highlight": "基于 MuJoCo 的轻量级 QP 任务空间微分 IK，支持 SE(3) 姿态追踪与关节/速度限位",
    },
    {
        "name": "roboterax / humanoid-gym & xhand1-pro-u",
        "category": "星动纪元开源生态",
        "author": "Robotera 星动纪元",
        "url": "https://github.com/roboterax/humanoid-gym",
        "highlight": "星动纪元官方 Sim2Sim 强化学习训练框架与 XHand1 灵巧手模型仓库",
    },
    {
        "name": "google-deepmind / mujoco & mujoco_playground",
        "category": "物理引擎与 GPU 训练",
        "author": "Google DeepMind MuJoCo Team",
        "url": "https://github.com/google-deepmind/mujoco_playground",
        "highlight": "MuJoCo 4.0 + MJX/Warp 端到端 GPU 加速具身训练与 Menagerie 资产规范",
    },
    {
        "name": "nerfstudio-project / viser & mujocolab / mjviser",
        "category": "现代 3D 交互标杆",
        "author": "Brent Yi / MuJoCoLab",
        "url": "https://github.com/nerfstudio-project/viser",
        "highlight": "Web 端极简人体工学 3D 仿真交互、坐标轴拖拽与调试叠加层设计典范",
    },
    {
        "name": "open-mmlab / rtmlib (RTMW3D)",
        "category": "单目 3D 提姿",
        "author": "OpenMMLab",
        "url": "https://github.com/Tau-J/rtmlib",
        "highlight": "零 PyTorch 依赖的 ONNX 133 点全身+手部 3D 姿态估计，跨平台高效推理",
    },
    {
        "name": "huggingface / lerobot",
        "category": "具身数据集与策略",
        "author": "HuggingFace LeRobot",
        "url": "https://github.com/huggingface/lerobot",
        "highlight": "具身智能开源社区标准数据格式（ACT / Diffusion / VLA 策略与仿真基准）",
    },
    {
        "name": "datawhalechina / every-embodied",
        "category": "中文具身学习路线",
        "author": "Datawhale 开源社区",
        "url": "https://github.com/datawhalechina/every-embodied",
        "highlight": "系统化中文具身智能学习教程，串联运动学、仿真、VLA 与真机部署",
    },
]

MODULE_BY_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in CURRICULUM_MODULES}


def list_learning_modules() -> dict[str, Any]:
    """Return full interactive curriculum modules and curated research map."""
    return {
        "ok": True,
        "count": len(CURRICULUM_MODULES),
        "modules": CURRICULUM_MODULES,
        "resources": CURATED_RESOURCES,
    }


# ---------------------------------------------------------------------------
# MuJoCo environment & telemetry helpers (compatible with V2 & V3 SimStudio)
# ---------------------------------------------------------------------------
def apply_environment_to_studio(studio: Any, env_cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply gravity/surface/friction/slope/wind cleanly with graceful V2 fallback.

    Caller must hold ``studio.lock`` when mutating a shared live studio.
    """
    import mujoco

    if not env_cfg:
        return read_environment_from_studio(studio)

    gravity_preset = env_cfg.get("gravity_preset")
    gravity_z = env_cfg.get("gravity_z")
    surface_preset = env_cfg.get("surface_preset")
    friction_mu = env_cfg.get("friction_mu")
    slope_deg = env_cfg.get("slope_deg")
    wind_n = env_cfg.get("wind_n")

    # Prefer Track A native set_environment when present
    if hasattr(studio, "set_environment") and callable(studio.set_environment):
        sig = inspect.signature(studio.set_environment)
        accepted = {
            k: v
            for k, v in {
                "gravity_preset": gravity_preset,
                "gravity_z": gravity_z,
                "surface_preset": surface_preset,
                "friction_mu": friction_mu,
                "slope_deg": slope_deg,
                "wind_n": wind_n,
            }.items()
            if v is not None and (k in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()))
        }
        if accepted:
            res = studio.set_environment(**accepted)
            if isinstance(res, dict):
                return res

    # Fallback: directly mutate SimStudio parameters + MuJoCo model physics
    cache: dict[str, Any] = dict(getattr(studio, "_v3_env_cache", None) or {
        "gravity_preset": getattr(studio, "gravity_preset", "earth"),
        "gravity_z": float(getattr(studio, "gravity_z", -9.81)),
        "surface_preset": "asphalt",
        "friction_mu": 0.95,
        "slope_deg": 0.0,
        "wind_n": 0.0,
    })

    if gravity_preset is not None:
        gp = str(gravity_preset).strip().lower()
        if gp in GRAVITY_PRESETS:
            studio.set_params(gravity_preset=gp)
            cache["gravity_preset"] = gp
            cache["gravity_z"] = float(GRAVITY_PRESETS[gp])
        elif gp in EXTENDED_GRAVITY_PRESETS:
            gz = float(EXTENDED_GRAVITY_PRESETS[gp])
            studio.set_params(gravity_z=gz)
            cache["gravity_preset"] = gp
            cache["gravity_z"] = gz
        elif gp == "custom" and gravity_z is not None:
            studio.set_params(gravity_z=float(gravity_z))
            cache["gravity_preset"] = "custom"
            cache["gravity_z"] = float(studio.gravity_z)
        else:
            raise ValueError(f"未知重力预设: {gravity_preset}")
    if gravity_z is not None:
        studio.set_params(gravity_z=float(gravity_z))
        cache["gravity_z"] = float(studio.gravity_z)
        if gravity_preset is None:
            matched = next((k for k, v in EXTENDED_GRAVITY_PRESETS.items() if abs(v - float(studio.gravity_z)) < 1e-4), "custom")
            cache["gravity_preset"] = matched

    mu_val: float | None = None
    if surface_preset is not None:
        sp = str(surface_preset).strip().lower()
        if sp not in SURFACE_FRICTION_PRESETS:
            raise ValueError(f"未知地面材质预设: {surface_preset}")
        mu_val = SURFACE_FRICTION_PRESETS[sp]
        cache["surface_preset"] = sp
    if friction_mu is not None:
        mu_val = finite_float(friction_mu, "friction_mu", lo=0.01, hi=3.0)
        if surface_preset is None:
            matched_surf = next((k for k, v in SURFACE_FRICTION_PRESETS.items() if abs(v - mu_val) < 0.02), "custom")
            cache["surface_preset"] = matched_surf
    if mu_val is not None and studio.model is not None:
        cache["friction_mu"] = round(mu_val, 4)
        m = studio.model
        for gid in range(int(m.ngeom)):
            is_plane = int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
            is_world = int(m.geom_bodyid[gid]) == 0
            gname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            if is_plane or (is_world and (any(w in gname for w in ("floor", "ground", "plane", "terrain")) or int(m.geom_contype[gid]) > 0)):
                m.geom_priority[gid] = max(int(m.geom_priority[gid]), 3)
                m.geom_friction[gid, 0] = mu_val
                m.geom_friction[gid, 1] = max(mu_val * 0.01, 1e-4)
                m.geom_friction[gid, 2] = max(mu_val * 0.001, 1e-5)

    if slope_deg is not None and studio.model is not None:
        sd = finite_float(slope_deg, "slope_deg", lo=-30.0, hi=30.0)
        cache["slope_deg"] = round(sd, 2)
        gz = float(cache["gravity_z"])
        rad = math.radians(sd)
        studio.model.opt.gravity[0] = abs(gz) * math.sin(rad)
        studio.model.opt.gravity[1] = 0.0
        studio.model.opt.gravity[2] = gz * math.cos(rad)
    elif (gravity_preset is not None or gravity_z is not None) and abs(float(cache.get("slope_deg", 0.0))) > 1e-4 and studio.model is not None:
        gz = float(cache["gravity_z"])
        rad = math.radians(float(cache["slope_deg"]))
        studio.model.opt.gravity[0] = abs(gz) * math.sin(rad)
        studio.model.opt.gravity[1] = 0.0
        studio.model.opt.gravity[2] = gz * math.cos(rad)

    if wind_n is not None:
        cache["wind_n"] = round(finite_float(wind_n, "wind_n", lo=-150.0, hi=150.0), 2)

    studio._v3_env_cache = cache
    return dict(cache)


def read_environment_from_studio(studio: Any) -> dict[str, Any]:
    """Read current environment settings gracefully from V2 or V3 SimStudio."""
    for attr in ("get_environment", "environment"):
        if hasattr(studio, attr) and callable(getattr(studio, attr)):
            try:
                env = getattr(studio, attr)()
                if isinstance(env, dict):
                    return dict(env)
            except Exception:
                pass
    cache = getattr(studio, "_v3_env_cache", None)
    if isinstance(cache, dict):
        out = dict(cache)
        out["gravity_z"] = round(float(getattr(studio, "gravity_z", out.get("gravity_z", -9.81))), 4)
        return out
    return {
        "gravity_preset": str(getattr(studio, "gravity_preset", "earth")),
        "gravity_z": round(float(getattr(studio, "gravity_z", -9.81)), 4),
        "surface_preset": "asphalt",
        "friction_mu": 0.95,
        "slope_deg": 0.0,
        "wind_n": 0.0,
    }


def compute_sim_telemetry(studio: Any) -> dict[str, Any]:
    """Collect unified physics telemetry (uses studio.telemetry() when present)."""
    import mujoco

    raw_tel: dict[str, Any] = {}
    if hasattr(studio, "telemetry") and callable(studio.telemetry):
        try:
            got = studio.telemetry()
            if isinstance(got, dict):
                raw_tel = dict(got)
        except Exception:
            raw_tel = {}

    m, d = studio.model, studio.data
    metrics = studio.metrics()
    upright_z = float(raw_tel.get("upright_z", studio._upright_z() if hasattr(studio, "_upright_z") else 1.0))
    tilt_deg = float(raw_tel.get("tilt_deg", math.degrees(math.acos(max(-1.0, min(1.0, upright_z))))))

    left_grf = raw_tel.get("left_grf_n")
    right_grf = raw_tel.get("right_grf_n")
    self_col = raw_tel.get("self_collision_count")

    if left_grf is None or right_grf is None or self_col is None:
        l_bid = int(getattr(studio, "_wbc_lfoot_bid", -1))
        r_bid = int(getattr(studio, "_wbc_rfoot_bid", -1))
        l_sum = 0.0
        r_sum = 0.0
        total_grf = 0.0
        sc_count = 0
        if m is not None and d is not None:
            f6 = np.zeros(6, dtype=float)
            for i in range(int(d.ncon)):
                con = d.contact[i]
                b1 = int(m.geom_bodyid[int(con.geom1)])
                b2 = int(m.geom_bodyid[int(con.geom2)])
                if b1 > 0 and b2 > 0:
                    sc_count += 1
                    continue
                if b1 == 0 and b2 == 0:
                    continue
                rb = b2 if b1 == 0 else b1
                mujoco.mj_contactForce(m, d, i, f6)
                fn = float(abs(f6[0]))
                total_grf += fn
                bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, rb) or "").lower()
                if rb == l_bid or ("left" in bname and any(k in bname for k in ("foot", "ankle", "sole", "toe"))):
                    l_sum += fn
                elif rb == r_bid or ("right" in bname and any(k in bname for k in ("foot", "ankle", "sole", "toe"))):
                    r_sum += fn
                else:
                    # Attribute unclassified ground contact by lateral side
                    if l_bid < 0 and r_bid < 0:
                        if float(con.pos[1]) >= 0.0:
                            l_sum += fn
                        else:
                            r_sum += fn
        if left_grf is None:
            left_grf = round(l_sum, 2)
        if right_grf is None:
            right_grf = round(r_sum, 2)
        if self_col is None:
            self_col = int(sc_count)

    out = {
        "model_id": str(studio.model_id),
        "control_mode": str(studio.control_mode),
        "base_z": round(float(raw_tel.get("base_z", metrics.get("base_z", 0.0))), 4),
        "fell": bool(raw_tel.get("fell", metrics.get("fell", False))),
        "tilt_deg": round(tilt_deg, 2),
        "upright_z": round(upright_z, 4),
        "contacts_count": int(raw_tel.get("contacts_count", metrics.get("contacts_count", 0))),
        "self_collision_count": int(self_col),
        "left_grf_n": round(float(left_grf), 2),
        "right_grf_n": round(float(right_grf), 2),
        "peak_torque_nm": round(float(raw_tel.get("peak_torque_nm", metrics.get("peak_torque_nm", 0.0))), 2),
        "com_xyz": raw_tel.get("com_xyz", metrics.get("com_xyz", [0.0, 0.0, 0.0])),
        "params": studio.params(),
        "environment": read_environment_from_studio(studio),
        "active_action": metrics.get("active_action"),
    }
    return out


# ---------------------------------------------------------------------------
# Automated Paired MuJoCo A/B Physics Experiment Runner
# ---------------------------------------------------------------------------
def _default_wrist_body(sim: SimStudio) -> str:
    import mujoco

    for cand in ("left_wrist_roll_link", "left_wrist_yaw_link", "left_hand", "right_wrist_roll_link", "right_hand"):
        if mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, cand) > 0:
            return cand
    for bid in range(1, int(sim.model.nbody)):
        name = (mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
        if "wrist" in name or "hand" in name:
            return mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, bid)
    return mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, max(1, int(sim.model.nbody) - 1)) or ""


def _run_ik_variant(sim: SimStudio, cfg: dict[str, Any], duration_s: float) -> tuple[dict[str, Any], dict[str, list[float]]]:
    import mujoco

    ik_cfg = cfg.get("ik_drag") or {}
    body_name = str(ik_cfg.get("body_name") or "").strip()
    if not body_name or mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, body_name) <= 0:
        body_name = _default_wrist_body(sim)
    bid = int(mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, body_name))
    offset = np.asarray(ik_cfg.get("offset_xyz") or [0.10, 0.0, 0.05], dtype=float)

    mujoco.mj_forward(sim.model, sim.data)
    p0 = np.asarray(sim.data.xpos[bid], dtype=float).copy()
    com_bid = 1 if sim.model.nbody > 1 else 0
    com0 = np.asarray(sim.data.subtree_com[com_bid], dtype=float).copy()
    q0 = {k: float(sim.data.qpos[adr]) for k, adr in sim._qposadr.items()}

    n_steps = 16
    t_curve: list[float] = []
    z_curve: list[float] = []
    tilt_curve: list[float] = []
    err_curve: list[float] = []
    com_shift_curve: list[float] = []
    torque_curve: list[float] = []
    grf_curve: list[float] = []
    max_err_cm = 0.0
    final_err_cm = 0.0
    max_com_shift_cm = 0.0
    max_tilt_deg = 0.0

    for idx in range(1, n_steps + 1):
        alpha = idx / float(n_steps)
        goal = p0 + offset * alpha
        res = sim.drag_ik_target(body_name=body_name, target_pos=goal.tolist())
        err_cm = float(res.get("error_cm", 0.0))
        final_err_cm = err_cm
        max_err_cm = max(max_err_cm, err_cm)
        com_cur = np.asarray(sim.data.subtree_com[com_bid], dtype=float)
        com_shift_cm = float(np.linalg.norm(com_cur - com0) * 100.0)
        max_com_shift_cm = max(max_com_shift_cm, com_shift_cm)

        upright_z = float(sim._upright_z()) if hasattr(sim, "_upright_z") else 1.0
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, upright_z))))
        max_tilt_deg = max(max_tilt_deg, tilt_deg)
        pk_tau = (
            float(np.max(np.abs(sim.data.actuator_force)))
            if (sim.model.nu > 0 and sim.data.actuator_force.size > 0)
            else 0.0
        )

        t_curve.append(round(alpha * duration_s, 3))
        z_curve.append(round(sim.current_base_z(), 4))
        tilt_curve.append(round(tilt_deg, 2))
        err_curve.append(round(err_cm, 2))
        com_shift_curve.append(round(com_shift_cm, 2))
        torque_curve.append(round(pk_tau, 2))
        grf_curve.append(0.0)

    limit_hits = 0
    deltas: list[float] = []
    for jname, adr in sim._qposadr.items():
        qval = float(sim.data.qpos[adr])
        lo, hi = sim._range[jname]
        if (hi - lo) > 0.05 and (qval <= lo + 0.02 or qval >= hi - 0.02):
            limit_hits += 1
        deltas.append(abs(qval - q0[jname]))

    metrics = {
        "final_ik_error_cm": round(final_err_cm, 2),
        "max_ik_error_cm": round(max_err_cm, 2),
        "com_shift_cm": round(max_com_shift_cm, 2),
        "joint_limit_hits": int(limit_hits),
        "mean_joint_delta_rad": round(float(np.mean(deltas)) if deltas else 0.0, 4),
        "max_tilt_deg": round(max_tilt_deg, 2),
        "base_z_drop_m": 0.0,
        "peak_torque_nm": round(max(torque_curve) if torque_curve else 0.0, 2),
        "peak_grf_n": 0.0,
        "survived": True,
        "target_offset_m": round(float(np.linalg.norm(offset)), 3),
        "body_name": body_name,
    }
    curves = {
        "t": t_curve,
        "base_z": z_curve,
        "tilt_deg": tilt_curve,          # real torso tilt (deg)
        "ik_error_cm": err_curve,        # real IK tracking error (cm)
        "com_shift_cm": com_shift_curve, # real CoM shift (cm)
        "torque_nm": torque_curve,       # real actuator torque (N·m)
        "grf_n": grf_curve,
    }
    return metrics, curves


def _run_motion_track_variant(
    sim: SimStudio,
    cfg: dict[str, Any],
    duration_s: float,
    motions_dir: Path,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    import mujoco

    disable_wbc = bool(cfg.get("disable_wbc", False))
    if disable_wbc:
        sim._wbc_ready = False

    # Build a realistic joint-target trajectory: use matching recorded motion if present,
    # otherwise synthesize a dynamic squat + sway reference so tests without motions/ still work.
    ref_qpos: np.ndarray | None = None
    ref_fps = 30.0
    req_motion = str(cfg.get("motion_id") or "").strip()
    avail = sim.available_motions()
    chosen: dict[str, Any] | None = None
    if req_motion == "__synthetic__":
        chosen = None
    else:
        if req_motion:
            chosen = next((m for m in avail if m["motion_id"] == req_motion or req_motion in m["name"]), None)
        if chosen is None:
            chosen = next((m for m in avail if m.get("model_id") == sim.model_id), None)

    if chosen is not None:
        traj_file = motions_dir / chosen["motion_id"] / "trajectory.npz"
        if traj_file.exists():
            try:
                with np.load(traj_file) as npz:
                    q_arr = np.asarray(npz["qpos"], dtype=float)
                    if q_arr.ndim == 2 and q_arr.shape[1] == sim.model.nq and q_arr.shape[0] >= 10:
                        ref_qpos = q_arr
                        if "fps" in npz:
                            fps_arr = np.asarray(npz["fps"], dtype=float).reshape(-1)
                            ref_fps = float(fps_arr[0]) if fps_arr.size > 0 else 30.0
                        else:
                            ref_fps = 30.0
            except Exception:
                ref_qpos = None

    sub_dt = max(float(sim._sub_dt), 1e-4)
    sample_dt = 0.02
    substeps_per_sample = max(1, int(round(sample_dt / sub_dt)))
    n_samples = max(12, int(round(duration_s / sample_dt)))

    com_bid = 1 if sim.model.nbody > 1 else 0
    com0 = np.asarray(sim.data.subtree_com[com_bid], dtype=float).copy()
    z0 = sim.current_base_z()

    t_curve: list[float] = []
    z_curve: list[float] = []
    tilt_curve: list[float] = []
    torque_curve: list[float] = []
    grf_curve: list[float] = []
    slip_curve: list[float] = []

    sq_errs: list[float] = []
    max_tilt = 0.0
    min_z = z0
    max_com_drift = 0.0
    peak_torque = 0.0
    peak_grf = 0.0
    sat_steps = 0
    total_ctrl_steps = 0
    self_col_frames = 0
    survived_samples = 0

    for k in range(n_samples):
        t_cur = k * sample_dt
        # Update target joint positions for this timestamp
        if ref_qpos is not None:
            f_idx = min(int(round(t_cur * ref_fps)), ref_qpos.shape[0] - 1)
            q_ref = ref_qpos[f_idx]
            for jname, adr in sim._qposadr.items():
                lo, hi = sim._range[jname]
                sim._target[jname] = float(max(lo, min(hi, float(q_ref[adr]))))
        else:
            # Dynamic squat + twist reference
            phase = (t_cur / max(duration_s, 0.5)) % 1.0
            raw_pose = sim._preset_pose("squat", phase)
            pose = dict(raw_pose[0] if isinstance(raw_pose, tuple) else raw_pose)
            # Add gentle waist & shoulder dynamics to challenge balance
            for jname in sim._qposadr:
                if "waist_yaw" in jname:
                    pose[jname] = 0.22 * math.sin(2.0 * math.pi * phase)
            for jname, val in pose.items():
                if jname in sim._range:
                    lo, hi = sim._range[jname]
                    sim._target[jname] = float(max(lo, min(hi, float(val))))

        # Apply slight realistic push disturbance mid-motion if no recorded motion (so PD Only vs WBC diverges clearly)
        if k == int(n_samples * 0.25) and cfg.get("probe_push_n", 45.0) > 0:
            sim.apply_push_impulse(force_n=float(cfg.get("probe_push_n", 45.0)), direction_deg=90.0, duration_s=0.12)

        for _ in range(substeps_per_sample):
            sim._apply_active_push(sub_dt)
            sim._write_ctrl()
            mujoco.mj_step(sim.model, sim.data)
            sim.steps += 1
            sim._track_metrics()

        tel = compute_sim_telemetry(sim)
        tilt = float(tel["tilt_deg"])
        z = float(tel["base_z"])
        pk_t = float(tel["peak_torque_nm"])
        grf = float(tel["left_grf_n"]) + float(tel["right_grf_n"])
        com_cur = np.asarray(sim.data.subtree_com[com_bid], dtype=float)
        com_drift = float(np.linalg.norm(com_cur[:2] - com0[:2]) * 100.0)

        # Joint tracking error
        errs = [
            (float(sim.data.qpos[adr]) - float(sim._target.get(jname, sim._default.get(jname, 0.0)))) ** 2
            for jname, adr in sim._qposadr.items()
        ]
        if errs:
            sq_errs.append(float(np.mean(errs)))

        # Actuator saturation check
        if sim.model.nu > 0:
            for info in sim._actuators.values():
                if info.get("limited"):
                    total_ctrl_steps += 1
                    u = float(sim.data.ctrl[info["index"]])
                    lo_u, hi_u = float(info["lo"]), float(info["hi"])
                    if hi_u > lo_u and (abs(u - hi_u) < 0.03 * (hi_u - lo_u) or abs(u - lo_u) < 0.03 * (hi_u - lo_u)):
                        sat_steps += 1

        if int(tel["self_collision_count"]) > 0:
            self_col_frames += 1
        if not sim.fell:
            survived_samples += 1

        max_tilt = max(max_tilt, tilt)
        min_z = min(min_z, z)
        max_com_drift = max(max_com_drift, com_drift)
        peak_torque = max(peak_torque, pk_t)
        peak_grf = max(peak_grf, grf)

        t_curve.append(round(t_cur, 3))
        z_curve.append(round(z, 4))
        tilt_curve.append(round(tilt, 2))
        torque_curve.append(round(pk_t, 2))
        grf_curve.append(round(grf, 2))
        slip_val = float(tel.get("slip_mm_s", 0.0)) / 1000.0
        slip_curve.append(round(slip_val, 4))

    rmse_rad = math.sqrt(float(np.mean(sq_errs))) if sq_errs else 0.0
    survival_ratio = survived_samples / float(n_samples)
    sat_pct = (100.0 * sat_steps / max(1, total_ctrl_steps))
    survived = (not sim.fell) and survival_ratio >= 0.98

    # Composite engineering feasibility score (0-100)
    score = 100.0
    score -= (1.0 - survival_ratio) * 55.0
    score -= min(28.0, max(0.0, max_tilt - 4.0) * 0.75)
    score -= min(18.0, rmse_rad * 32.0)
    score -= min(10.0, sat_pct * 0.25)
    score -= min(10.0, self_col_frames * 0.5)
    score = max(0.0, min(100.0, score))

    metrics = {
        "feasibility_score": round(score, 1),
        "survived": bool(survived),
        "survival_ratio": round(survival_ratio, 3),
        "joint_rmse_rad": round(rmse_rad, 4),
        "joint_rmse_deg": round(math.degrees(rmse_rad), 2),
        "max_tilt_deg": round(max_tilt, 2),
        "base_z_drop_m": round(max(0.0, z0 - min_z), 4),
        "com_drift_cm": round(max_com_drift, 2),
        "peak_torque_nm": round(peak_torque, 2),
        "torque_saturation_pct": round(sat_pct, 1),
        "peak_grf_n": round(peak_grf, 2),
        "self_collision_frames": int(self_col_frames),
        "motion_used": chosen["motion_id"] if chosen is not None else "synthetic_squat_sway",
    }
    curves = {
        "t": t_curve,
        "base_z": z_curve,
        "tilt_deg": tilt_curve,
        "torque_nm": torque_curve,
        "grf_n": grf_curve,
        "slip_disp_m": slip_curve,
    }
    return metrics, curves


def _run_physics_variant(sim: SimStudio, cfg: dict[str, Any], duration_s: float) -> tuple[dict[str, Any], dict[str, list[float]]]:
    import mujoco

    action_id = cfg.get("action") or cfg.get("probe_action")
    if isinstance(action_id, str) and action_id:
        presets = {p["id"] for p in sim.get_presets()}
        if action_id in presets:
            sim.play_action(action_id, loop=True)

    push_cfg = cfg.get("push") or {}
    push_force = finite_float(push_cfg.get("force_n", 0.0), "force_n", lo=0.0, hi=400.0)
    push_dir = finite_float(push_cfg.get("direction_deg", 90.0), "direction_deg")
    push_dur = finite_float(push_cfg.get("duration_s", 0.14), "duration_s", lo=0.0, hi=2.0)
    push_at = finite_float(push_cfg.get("at_s", 0.16), "at_s", lo=0.0, hi=5.0)
    pushed = False

    env_cfg = cfg.get("environment") or {}
    wind_n = finite_float(env_cfg.get("wind_n", 0.0), "wind_n", lo=-150.0, hi=150.0)
    root_bid = int(sim.model.jnt_bodyid[sim._free_joint]) if sim._free_joint is not None else (1 if sim.model.nbody > 1 else 0)

    sub_dt = max(float(sim._sub_dt), 1e-4)
    sample_dt = 0.02
    substeps_per_sample = max(1, int(round(sample_dt / sub_dt)))
    n_samples = max(12, int(round(duration_s / sample_dt)))

    mujoco.mj_forward(sim.model, sim.data)
    z0 = sim.current_base_z()
    xy0 = np.asarray(sim.data.qpos[:2], dtype=float).copy() if sim._free_joint is not None else np.zeros(2)
    lfoot_bid = int(getattr(sim, "_wbc_lfoot_bid", -1))
    foot0 = np.asarray(sim.data.xpos[lfoot_bid][:2], dtype=float).copy() if lfoot_bid > 0 else xy0.copy()

    t_curve: list[float] = []
    z_curve: list[float] = []
    tilt_curve: list[float] = []
    torque_curve: list[float] = []
    grf_curve: list[float] = []
    slip_curve: list[float] = []

    post_push_tilts: list[float] = []
    max_tilt = 0.0
    min_z = z0
    peak_torque = 0.0
    peak_grf = 0.0
    max_slip = 0.0
    self_col_frames = 0
    survived_samples = 0
    recovery_time_s: float | None = None

    for k in range(n_samples):
        t_cur = k * sample_dt
        if push_force > 0.0 and not pushed and t_cur >= push_at:
            sim.apply_push_impulse(force_n=push_force, direction_deg=push_dir, duration_s=push_dur)
            pushed = True

        for _ in range(substeps_per_sample):
            if abs(wind_n) > 1e-3 and root_bid > 0 and sim.control_mode in ("pd_servo", "free_physics"):
                sim._substep(sub_dt)
                sim.data.xfrc_applied[root_bid, 1] += wind_n
            else:
                sim._substep(sub_dt)

        tel = compute_sim_telemetry(sim)
        tilt = float(tel["tilt_deg"])
        z = float(tel["base_z"])
        pk_t = float(tel["peak_torque_nm"])
        grf = float(tel["left_grf_n"]) + float(tel["right_grf_n"])

        if lfoot_bid > 0:
            foot_xy = np.asarray(sim.data.xpos[lfoot_bid][:2], dtype=float)
            slip = float(np.linalg.norm(foot_xy - foot0))
        elif sim._free_joint is not None:
            slip = float(np.linalg.norm(np.asarray(sim.data.qpos[:2], dtype=float) - xy0))
        else:
            slip = 0.0

        max_tilt = max(max_tilt, tilt)
        min_z = min(min_z, z)
        peak_torque = max(peak_torque, pk_t)
        peak_grf = max(peak_grf, grf)
        max_slip = max(max_slip, slip)

        if int(tel["self_collision_count"]) > 0:
            self_col_frames += 1
        if not sim.fell:
            survived_samples += 1

        if pushed and t_cur >= push_at + push_dur:
            post_push_tilts.append(tilt)
            if recovery_time_s is None and tilt < 3.5 and len(post_push_tilts) >= 5 and max(post_push_tilts[-5:]) < 3.5:
                recovery_time_s = round(t_cur - (push_at + push_dur), 3)

        t_curve.append(round(t_cur, 3))
        z_curve.append(round(z, 4))
        tilt_curve.append(round(tilt, 2))
        torque_curve.append(round(pk_t, 2))
        grf_curve.append(round(grf, 2))
        slip_curve.append(round(slip, 4))

    osc_std = float(np.std(post_push_tilts)) if len(post_push_tilts) >= 3 else float(np.std(tilt_curve))
    mean_torque = float(np.mean(torque_curve)) if torque_curve else 0.0
    mean_grf = float(np.mean(grf_curve)) if grf_curve else 0.0
    survival_ratio = survived_samples / float(n_samples)

    metrics = {
        "survived": bool((not sim.fell) and survival_ratio >= 0.95),
        "survival_ratio": round(survival_ratio, 3),
        "max_tilt_deg": round(max_tilt, 2),
        "final_tilt_deg": round(tilt_curve[-1] if tilt_curve else 0.0, 2),
        "oscillation_std_deg": round(osc_std, 2),
        "base_z_start_m": round(z0, 4),
        "base_z_min_m": round(min_z, 4),
        "base_z_end_m": round(z_curve[-1] if z_curve else z0, 4),
        "base_z_drop_m": round(max(0.0, z0 - min_z), 4),
        "peak_torque_nm": round(peak_torque, 2),
        "mean_torque_nm": round(mean_torque, 2),
        "peak_grf_n": round(peak_grf, 2),
        "mean_grf_n": round(mean_grf, 2),
        "slip_disp_m": round(max_slip, 4),
        "recovery_time_s": recovery_time_s if recovery_time_s is not None else round(duration_s, 3),
        "self_collision_frames": int(self_col_frames),
    }
    curves = {
        "t": t_curve,
        "base_z": z_curve,
        "tilt_deg": tilt_curve,
        "torque_nm": torque_curve,
        "grf_n": grf_curve,
        "slip_disp_m": slip_curve,
    }
    return metrics, curves


def _execute_single_variant(
    variant_cfg: dict[str, Any],
    default_model_id: str,
    default_duration_s: float,
    motions_dir: Path,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    model_id = str(variant_cfg.get("model_id") or default_model_id or "robotera_l7")
    if model_id not in MODEL_BY_ID:
        model_id = "robotera_l7"
    control_mode = str(variant_cfg.get("control_mode") or "pd_servo")
    if control_mode not in CONTROL_MODES:
        control_mode = "pd_servo"
    duration_s = finite_float(
        variant_cfg.get("duration_s") if variant_cfg.get("duration_s") is not None else default_duration_s,
        "duration_s",
        lo=0.4,
        hi=3.0,
    )

    sim = SimStudio(model_id=model_id, control_mode=control_mode, motions_dir=motions_dir)
    try:
        params = dict(variant_cfg.get("params") or {})
        # Extract non-standard params (e.g. friction_mu/surface_preset/jupiter) into environment
        env_cfg = dict(variant_cfg.get("environment") or {})
        for k in ("surface_preset", "friction_mu", "slope_deg", "wind_n"):
            if k in params and k not in env_cfg:
                env_cfg[k] = params.pop(k)
        if params.get("gravity_preset") == "jupiter":
            env_cfg["gravity_preset"] = params.pop("gravity_preset")

        std_params = {k: v for k, v in params.items() if k in ("gravity_preset", "gravity_z", "speed", "kp", "kd") and v is not None}
        if std_params:
            sim.set_params(**std_params)
        if env_cfg:
            apply_environment_to_studio(sim, env_cfg)

        kind = str(variant_cfg.get("kind") or "physics")
        if kind == "ik_drag":
            return _run_ik_variant(sim, variant_cfg, duration_s)
        if kind == "motion_track":
            return _run_motion_track_variant(sim, variant_cfg, duration_s, motions_dir)
        return _run_physics_variant(sim, variant_cfg, duration_s)
    finally:
        sim.close()


def _apply_variant_to_live_studio(studio: Any, variant_cfg: dict[str, Any], default_model_id: str) -> None:
    model_id = str(variant_cfg.get("model_id") or default_model_id or studio.model_id)
    control_mode = str(variant_cfg.get("control_mode") or "pd_servo")
    if control_mode not in CONTROL_MODES:
        control_mode = "pd_servo"
    params = dict(variant_cfg.get("params") or {})
    env_cfg = dict(variant_cfg.get("environment") or {})
    for k in ("surface_preset", "friction_mu", "slope_deg", "wind_n"):
        if k in params and k not in env_cfg:
            env_cfg[k] = params.pop(k)
    if params.get("gravity_preset") == "jupiter":
        env_cfg["gravity_preset"] = params.pop("gravity_preset")

    with studio.lock:
        if model_id in MODEL_BY_ID and model_id != studio.model_id:
            studio.load_model(model_id, control_mode=control_mode)
        else:
            studio.set_mode(control_mode)
        std_params = {k: v for k, v in params.items() if k in ("gravity_preset", "gravity_z", "speed", "kp", "kd") and v is not None}
        if std_params:
            studio.set_params(**std_params)
        if env_cfg:
            apply_environment_to_studio(studio, env_cfg)


def _compute_deltas(metrics_a: dict[str, Any], metrics_b: dict[str, Any]) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for k, va in metrics_a.items():
        vb = metrics_b.get(k)
        if isinstance(va, bool) or isinstance(vb, bool):
            continue
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            deltas[k] = round(float(vb) - float(va), 4)
    return deltas


def _choose_winner(
    metrics_a: dict[str, Any],
    metrics_b: dict[str, Any],
    label_a: str,
    label_b: str,
    primary_metric: str,
    lower_is_better: bool,
) -> tuple[str, str, str]:
    surv_a = bool(metrics_a.get("survived", True))
    surv_b = bool(metrics_b.get("survived", True))
    if surv_a != surv_b and primary_metric != "base_z_drop_m":
        if surv_b:
            return "B", label_b, f"方案 B（{label_b}）保持稳定未摔倒，方案 A（{label_a}）失稳倾倒。"
        return "A", label_a, f"方案 A（{label_a}）保持稳定未摔倒，方案 B（{label_b}）失稳倾倒。"

    va = metrics_a.get(primary_metric)
    vb = metrics_b.get(primary_metric)
    if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
        diff = float(vb) - float(va)
        if abs(diff) <= 1e-4:
            return "tie", "两者相当", f"在主指标 {primary_metric} 上两种配置表现接近（A={va}, B={vb}）。"
        b_wins = (diff < 0.0) if lower_is_better else (diff > 0.0)
        if b_wins:
            return "B", label_b, f"方案 B（{label_b}）在核心指标 {primary_metric} 上更优（{vb} vs {va}）。"
        return "A", label_a, f"方案 A（{label_a}）在核心指标 {primary_metric} 上更优（{va} vs {vb}）。"

    return "tie", "对照完成", "已完成两组真实 MuJoCo 物理仿真对比。"


def run_ab_experiment(
    module_id: str | None = None,
    experiment_id: str | None = None,
    variant_a: dict[str, Any] | None = None,
    variant_b: dict[str, Any] | None = None,
    apply_winner_to: Any = None,
    motions_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a paired A/B real-physics MuJoCo comparison on isolated SimStudio instances.

    Never mutates the caller's live studio unless ``apply_winner_to`` is passed.
    """
    m_dir = Path(motions_dir) if motions_dir else MOTIONS_DIR
    spec: dict[str, Any] | None = None
    mod = MODULE_BY_ID.get(str(module_id or ""))

    if mod is not None:
        exps = list(mod.get("experiments") or [])
        if experiment_id:
            spec = next((e for e in exps if e["id"] == experiment_id), None)
        if spec is None and exps:
            spec = exps[0]
    elif experiment_id:
        for m in CURRICULUM_MODULES:
            found = next((e for e in (m.get("experiments") or []) if e["id"] == experiment_id), None)
            if found is not None:
                spec = found
                module_id = m["id"]
                break

    if spec is None and variant_a is None and variant_b is None:
        # Default to lab_pd_control primary A/B when called with no args
        mod = MODULE_BY_ID["lab_pd_control"]
        module_id = "lab_pd_control"
        spec = mod["experiments"][0]

    base_a = copy.deepcopy(spec["variant_a"]) if spec is not None else {
        "label": "方案 A",
        "control_mode": "pd_servo",
        "params": {"gravity_preset": "earth", "kp": 80.0, "kd": 4.0},
    }
    base_b = copy.deepcopy(spec["variant_b"]) if spec is not None else {
        "label": "方案 B",
        "control_mode": "pd_servo",
        "params": {"gravity_preset": "earth", "kp": 140.0, "kd": 14.0},
    }

    if isinstance(variant_a, dict):
        for k, v in variant_a.items():
            if k in ("params", "environment", "push", "ik_drag") and isinstance(v, dict):
                base_a[k] = {**(base_a.get(k) or {}), **v}
            elif v is not None:
                base_a[k] = v
    if isinstance(variant_b, dict):
        for k, v in variant_b.items():
            if k in ("params", "environment", "push", "ik_drag") and isinstance(v, dict):
                base_b[k] = {**(base_b.get(k) or {}), **v}
            elif v is not None:
                base_b[k] = v

    default_model_id = str((spec or {}).get("model_id") or base_a.get("model_id") or "robotera_l7")
    duration_s = float((spec or {}).get("duration_s") or 1.5)
    primary_metric = str((spec or {}).get("primary_metric") or "max_tilt_deg")
    lower_is_better = bool((spec or {}).get("lower_is_better", True))

    label_a = str(base_a.get("label") or "方案 A")
    label_b = str(base_b.get("label") or "方案 B")
    exp_id = str((spec or {}).get("id") or experiment_id or "custom_ab")
    title = str((spec or {}).get("title") or f"{label_a} vs {label_b}")
    description = str((spec or {}).get("description") or f"在真实 MuJoCo 物理引擎中对比 {label_a} 与 {label_b}。")

    metrics_a, curves_a = _execute_single_variant(base_a, default_model_id, duration_s, m_dir)
    metrics_b, curves_b = _execute_single_variant(base_b, default_model_id, duration_s, m_dir)
    deltas = _compute_deltas(metrics_a, metrics_b)
    winner, winner_label, winner_note = _choose_winner(
        metrics_a, metrics_b, label_a, label_b, primary_metric, lower_is_better
    )

    takeaway = str((spec or {}).get("expected_takeaway") or "")
    if not takeaway:
        takeaway = (
            f"实测显示 {label_a} 最大倾角 {metrics_a.get('max_tilt_deg', 0)}° / "
            f"峰值力矩 {metrics_a.get('peak_torque_nm', 0)} N·m，而 {label_b} 为 "
            f"{metrics_b.get('max_tilt_deg', 0)}° / {metrics_b.get('peak_torque_nm', 0)} N·m。{winner_note}"
        )

    applied_to_live = False
    if apply_winner_to is not None:
        chosen_cfg = base_b if winner in ("B", "tie") else base_a
        _apply_variant_to_live_studio(apply_winner_to, chosen_cfg, default_model_id)
        applied_to_live = True

    _primary_curve_map: dict[str, tuple[str, str, str]] = {
        "final_ik_error_cm": ("ik_error_cm", "IK 末端误差", "cm"),
        "max_ik_error_cm": ("ik_error_cm", "IK 末端误差", "cm"),
        "com_shift_cm": ("com_shift_cm", "质心偏移", "cm"),
        "max_tilt_deg": ("tilt_deg", "躯干倾角", "°"),
        "peak_torque_nm": ("torque_nm", "峰值关节力矩", "N·m"),
        "base_z_drop_m": ("base_z", "骨盆高度", "m"),
        "slip_disp_m": ("slip_disp_m", "足底滑移位移", "m"),
        "feasibility_score": ("tilt_deg", "躯干倾角", "°"),
    }
    pm_key, pm_label, pm_unit = _primary_curve_map.get(primary_metric, ("tilt_deg", "躯干倾角", "°"))
    if pm_key not in curves_a or pm_key not in curves_b:
        pm_key, pm_label, pm_unit = ("tilt_deg", "躯干倾角", "°")

    return {
        "ok": True,
        "module_id": module_id or "custom",
        "experiment_id": exp_id,
        "title": title,
        "description": description,
        "model_id": default_model_id,
        "duration_s": duration_s,
        "primary_metric": primary_metric,
        "primary_metric_key": pm_key,
        "primary_metric_label": pm_label,
        "primary_metric_unit": pm_unit,
        "variant_a": {
            "label": label_a,
            "config": base_a,
            "metrics": metrics_a,
            "curves": curves_a,
        },
        "variant_b": {
            "label": label_b,
            "config": base_b,
            "metrics": metrics_b,
            "curves": curves_b,
        },
        "metrics_a": metrics_a,
        "metrics_b": metrics_b,
        "deltas": deltas,
        "winner": winner,
        "winner_label": winner_label,
        "winner_note": winner_note,
        "engineering_takeaway": takeaway,
        "applied_to_live": applied_to_live,
    }
