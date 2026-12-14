# Robotera MuJoCo Studio

面向 **Apple Silicon / macOS 与 MuJoCo 4.0** 的具身智能全栈仿真实验室。集成了星动纪元（Robotera）与主流开源人形/灵巧手/四足共 **21 款机器人资产**，提供 **5 大交互式控制台视图**，打通 **路线 A（GVHMR 视频提姿 → Mink/DLS 微分 IK → 多机同屏对比 PK → XHAND 桌面抓方块）** 与 **路线 B（Humanoid-Gym 云端 RL → ONNX → 本地真重力 -9.81 Sim2Sim 抗摔闭环）**。

---

## 核心特性

1. **互动仿真台 (`studio`)**：默认加载星动纪元 L7，支持 4 种控制模式（站立保持 / PD 物理伺服 / 自由重力 / 暂停）、地球/月球/火星/失重环境实时切换、中文分组关节滑块、21 模型抽屉浏览器、双轨中文自然语言指挥台（本地免 Key 意图引擎 + 可选 OpenAI/DeepSeek 增强），以及 **Level 1 影棚级渲染与运镜系统**（4 套非破坏性影棚预设 `studio_dark` / `gallery_light` / `cyber_neon` / `classic_raw`、3 套工业级机身配色 `star_titanium` / `night_carbon` / `space_silver`、4 种电影运镜 `static` / `orbit` / `hero` / `tracking`，支持 `9:16` `1080×1920` 与 `16:9` `1920×1080` 一键出片）。
2. **多机对比 PK (`arena`)**：2–4 台人形机器人（如 `L7` / `G1` / `X2` / `GR2`）同屏同步执行同一预设或动作库轨迹，实时量化关节限位触顶率、自由度利用率、跟踪误差与躯干高度，支持 `9:16` / `16:9` 一键导出对比视频 MP4。
3. **真物理 Sim2Sim (`policy`)**：内置 RobotEra 官方 `xbot_l_walk_v1`（来自 `roboterax/humanoid-gym`）ONNX 策略，严格在真实重力 `-9.81 m/s²` 与地面接触下以 100 Hz 闭环运行（无任何运动学托举），支持速度指令摇杆、外力抗摔冲击测试、双通道实时遥测曲线、自定义 `.onnx` + `meta.json` 上传及 `9:16` / `16:9` 演示录屏 MP4（默认 `tracking` 运镜）。
4. **摄像头手部模仿 & 抓方块 (`hand`)**：AVFoundation 纯元数据枚举（绝不误唤醒 iPhone 连续互通相机），3D 腕部正交局部坐标系 + One-Euro 自适应滤波，支持 XHAND1 Pro-U 左右手 / Shadow Hand 实时重定向，并内置「桌面抓方块物理互动」场景与 `9:16` / `16:9` MP4 录屏。
5. **视频与动作烧录 (`motion`) & Level 2 云端 4K 渲染桥接**：支持本地 `.mp4/.mov` 视频与云端 GVHMR 导出的 `.npz`（SMPL-X）一键微分 IK 重定向（`mink` + `daqp` / 阻尼最小二乘兜底），烧录标准动作包（`trajectory.npz` / `metadata.json` / `keyframe.xml` / `preview.png`）；可通过右上角「Colab 4K & 云盘」抽屉导出 6-DoF `.npz` 轨迹包并经由 `rclone` 同步至 Google Drive，搭配 `cloud/03_Blender_Cinematic_Render.ipynb` 在云端 GPU 上使用 Blender Cycles 4.x 渲染 4K 影视级成片。

---

## 分层架构

```
Robotera MuJoCo Studio
├── app/                         # 原生桌面应用封装
│   ├── app_launcher.c           # arm64 + x86_64 Mach-O 启动器（接管旧进程、重定向日志）
│   ├── desktop_app.py           # pywebview 单实例桌面窗口 + WKWebView 缓存清理
│   └── make_app_icon.py         # 1024×1024 AppIcon.icns 打包
├── studio/                      # Python 核心引擎与 API 服务
│   ├── core/                    # 路径配置、One-Euro 滤波、21 模型注册表、影棚 PBR 光影/运镜 (studio_look.py)、GL 离屏渲染、MP4 导出与 rclone 云盘桥接 (cloud_sync.py)
│   ├── sim/                     # SimStudio 引擎、多机 PK Arena、关节语义、动作库与回放器
│   ├── retarget/                # Mink/DLS 微分 IK、SMPL-X/GVHMR .npz 导入、视频/手部重定向
│   ├── policy/                  # ONNX Runtime 真重力 (-9.81) Sim2Sim 闭环 Runner
│   ├── teleop/                  # AVFoundation 摄像头选型、MediaPipe 追踪、XHAND 桌面抓方块
│   ├── nl/                      # 本地中文意图引擎 + 可选 OpenAI/DeepSeek 兼容增强
│   └── api/                     # FastAPI 路由（sim/hand/motion/nl/arena/policy/cloud）与 WebSocket (/ws/sim, /ws/arena, /ws/policy, /ws/hand)
├── web/                         # 零构建离线 ES Module 单页控制台（5 大视图 + 21 模型抽屉 + Colab 4K/云盘抽屉）
│   ├── index.html / styles.css / app.js
│   └── js/                      # core, models, studio, nl, arena, policy, hand, motion, cloud
├── cloud/                       # Google Colab / 云端 GPU 训练、提姿与 Blender 4K 渲染 Notebook
│   ├── 01_GVHMR_Video_to_SMPLX.ipynb
│   ├── 02_Humanoid_RL_Train_to_ONNX.ipynb
│   ├── 03_Blender_Cinematic_Render.ipynb
│   └── CLOUD_COMPUTE_GUIDE.md
├── policies/                    # 预训练 ONNX 策略包（含 xbot_l_walk_v1）
├── motions/                     # 标准动作包（trajectory.npz / metadata.json / keyframe.xml）
├── examples/                    # 内置演示视频与 sample_smplx_sidestep.npz
└── scripts/                     # build_app.py, fetch_assets.py, prepare_models.py, verify_all.py, e2e_browser.py
```

---

## 3 步极速上手

### 第 1 步：克隆仓库与准备模型资产

```bash
git clone <your-repo-url>
cd Robotera-MuJoCo-Studio

# 检查 21 模型资产状态；若刚从 GitHub 克隆，按脚本提示拉取上游模型网格后执行预处理
python3 scripts/fetch_assets.py
python3 scripts/prepare_models.py
```

### 第 2 步：安装独立 `.venv` 依赖（macOS Apple Silicon 实测锁定）

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt

# 修正 mediapipe 0.10.21 macOS wheel 元数据标签（不改动二进制，确保 pip check 为 0 错误）
./.venv/bin/python scripts/fix_wheel_tags.py
./.venv/bin/python -m pip check
```

> 关键版本约束：`mujoco==4.0.1`、`numpy==1.26.4`、`mediapipe==0.10.21`（保留 `mp.solutions` 的最后可用版本）、`mink==1.4.0`、`onnxruntime==1.32.0`。请勿在项目 `.venv` 安装 `dex-retargeting`（会强制升级 `numpy>=2` 破坏 MediaPipe）。

### 第 3 步：启动桌面控制台或 Web 服务

```bash
# 方式 A：构建并启动原生 macOS .app（自动接管 8765 端口）
./.venv/bin/python scripts/build_app.py
open "Robotera 仿真实验室.app"

# 方式 B：终端直接运行原生窗口（跳过 Finder TCC 首次授权弹窗）
./.venv/bin/python -m app.desktop_app

# 方式 C：仅启动 Web 控制台（浏览器访问 http://127.0.0.1:8800/）
./.venv/bin/python -m studio.api.server --host 127.0.0.1 --port 8800

# 方式 D：启动单模型原生 MuJoCo 3D 交互窗
./.venv/bin/mjpython run_sim.py -m robotera_l7
```

---

## 路线 A 与路线 B 全闭环工作流

### 路线 A：视频提姿 → 微分 IK 烧录 → 多机同屏 PK → 灵巧手抓方块

```
手机/演示视频 (.mp4)
   │
   ▼  云端 GPU (cloud/01_GVHMR_Video_to_SMPLX.ipynb) 或本地 MediaPipe Pose
gvhmr_motion.npz (SMPL-X 3D 关节与根节点轨迹)
   │
   ▼  本地 Mink + DAQP 微分 IK (POST /api/motions/import_npz)
motions/<动作名>_<model_id>/ (trajectory.npz + metadata.json + keyframe.xml)
   │
   ├──▶ 互动仿真台回放 / keyframe.xml 复用
   └──▶ 多机对比 PK (2–4 台同屏量化对比 + 一键导出 MP4 → exports/arena_*.mp4)

摄像头 / 浏览器 / 合成手势 (21 点关键点)
   │
   ▼  手腕正交局部坐标 + One-Euro 滤波 + 桌面物理场景 (POST /api/hand/grasp_scene)
XHAND1 Pro-U 桌面抓方块互动 + 一键录屏 MP4 → exports/hand_*.mp4
```

### 路线 B：云端强化学习 → ONNX 导出 → 本地真重力 Sim2Sim

```
Isaac Gym / Humanoid-Gym PPO 训练 (cloud/02_Humanoid_RL_Train_to_ONNX.ipynb)
   │
   ▼  导出 TorchScript → ONNX opset 14 + 观测/PD 契约元数据
policies/<policy_id>/ (policy.onnx + policy_meta.json)
   │
   ▼  本地 ONNX Runtime + MuJoCo 真重力 -9.81 (POST /api/policy/load & start)
100 Hz 无托举闭环步进
   ├──▶ 速度指令控制 (vx / vy / yaw_rate)
   ├──▶ 抗摔外力冲击测试 (POST /api/policy/push, 30–200 N)
   └──▶ 双通道遥测曲线 (base_z / RPY / 足底接触) + 一键录制 MP4 → exports/policy_*.mp4
```

---

## 云端算力与本地 Mac 分工表

> 完整省钱配置与排障说明见 [cloud/CLOUD_COMPUTE_GUIDE.md](cloud/CLOUD_COMPUTE_GUIDE.md)。

| 阶段 | 运行位置 | 推荐规格 | 预期耗时 | 产出的轻量协议文件 |
| :--- | :--- | :--- | :--- | :--- |
| 视频提姿 (`01_GVHMR_Video_to_SMPLX.ipynb`) | 云端 GPU（Colab / GCP） | T4 16GB / L4 24GB | 1–3 分钟 | `gvhmr_motion.npz`（几十 KB–数 MB） |
| 微分 IK 重定向与烧录 (`import_npz`) | Mac 本地 CPU | Apple Silicon + `mink` | 0.6–4 秒 / 90 帧 | `motions/<name>_<model>/` |
| 多机 PK & 抓方块 MP4 导出 | Mac 本地 CPU + GL | 离屏 OpenGL 线程 | 实时 12–24 FPS | `exports/{arena,hand}_*.mp4` |
| 强化学习策略训练 (`02_Humanoid_RL_Train_to_ONNX.ipynb`) | 云端 GPU（Colab Pro / L4 / A100） | L4 24GB / A100 40GB | 15–45 分钟 | `policy.onnx` + `policy_meta.json` |
| 真重力 Sim2Sim 闭环与抗推验收 | Mac 本地 CPU | `onnxruntime` + MuJoCo 4.0 | 实时 50–100 Hz | `exports/policy_*.mp4` |
| 云端 4K Cycles 渲染 (`03_Blender_Cinematic_Render.ipynb`) | 云端 GPU（Colab T4/L4/A100） | Blender 4.2 LTS + OptiX/CUDA | 1–5 分钟 / 90 帧 | `CreatorHub/03_Ready_Clips/*.mp4` |

---

## 21 模型资产与第三方协议总表

> 详细路径、上游 Commit 与策略许可证声明见 [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md)，REST & WebSocket 接口契约见 [docs/API_CONTRACT.md](docs/API_CONTRACT.md)，项目代码本身采用 [LICENSE](LICENSE)（MIT）。

| 分类 | `model_id` | 名称 | 厂商 / 来源 | 协议 |
| :--- | :--- | :--- | :--- | :--- |
| 星动纪元 | `robotera_l7` | 星动纪元 L7 (29-DoF 人形) | `roboterax/humanoid-lab` | Apache-2.0 |
| 星动纪元 | `robotera_star1` | 星动纪元 STAR1 (55-DoF 含手人形) | `roboterax/models` | BSD-3-Clause |
| 星动纪元 | `robotera_xbot_l` | 星动纪元 XBot-L (全尺寸双足) | `roboterax/humanoid-gym` | BSD-3-Clause |
| 星动纪元 | `robotera_xhand_left` | 星动纪元 XHAND1 Pro-U 左手 | `roboterax/xhand1-pro-u` | MIT |
| 星动纪元 | `robotera_xhand_right` | 星动纪元 XHAND1 Pro-U 右手 | `roboterax/xhand1-pro-u` | MIT |
| 人形双足 | `unitree_g1` | 宇树 Unitree G1 | `google-deepmind/mujoco_menagerie` | BSD-3-Clause |
| 人形双足 | `unitree_h1` | 宇树 Unitree H1 | `google-deepmind/mujoco_menagerie` | BSD-3-Clause |
| 人形双足 | `booster_t1` | 加速进化 Booster T1 | `google-deepmind/mujoco_menagerie` | Apache-2.0 |
| 人形双足 | `fourier_n1` | 傅利叶 Fourier N1 | `google-deepmind/mujoco_menagerie` | Apache-2.0 / MIT |
| 人形双足 | `fourier_gr2` | 傅利叶 Fourier GR2 | `FFTAI/Wiki-GRx-Models` | GPL-3.0 / MIT |
| 人形双足 | `agibot_x2` | 智元灵犀 AgiBot X2-Ultra | `AgibotTech/agibot_x2_urdf` | MulanPSL-2.0 / Apache-2.0 |
| 人形双足 | `agility_cassie` | Agility Cassie 双足 | `google-deepmind/mujoco_menagerie` | BSD-3-Clause |
| 灵巧手与机械臂 | `shadow_hand` | Shadow Dexterous Hand (右手) | `google-deepmind/mujoco_menagerie` | Apache-2.0 |
| 灵巧手与机械臂 | `allegro_hand` | Wonik Allegro Hand (右手) | `google-deepmind/mujoco_menagerie` | BSD-2-Clause |
| 灵巧手与机械臂 | `leap_hand` | LEAP Hand (右手) | `google-deepmind/mujoco_menagerie` | MIT |
| 灵巧手与机械臂 | `aloha` | ALOHA 双臂操作工作站 | `google-deepmind/mujoco_menagerie` | BSD-3-Clause |
| 灵巧手与机械臂 | `franka_panda` | Franka Emika Panda 机械臂 | `google-deepmind/mujoco_menagerie` | Apache-2.0 |
| 四足与飞行器 | `unitree_go2` | 宇树 Unitree Go2 四足 | `google-deepmind/mujoco_menagerie` | BSD-3-Clause |
| 四足与飞行器 | `spot` | Boston Dynamics Spot 四足 | `google-deepmind/mujoco_menagerie` | BSD-3-Clause |
| 四足与飞行器 | `anymal_c` | ANYbotics ANYmal C 四足 | `google-deepmind/mujoco_menagerie` | BSD-3-Clause |
| 四足与飞行器 | `crazyflie_2` | Bitcraze Crazyflie 2 无人机 | `google-deepmind/mujoco_menagerie` | MIT |

---

## 质量校验与测试

```bash
./.venv/bin/python -m pip check                                # 依赖完整性检查
./.venv/bin/python scripts/verify_all.py                      # 21 模型加载与 100 步物理校验
./.venv/bin/python run_sim.py --verify                        # CLI 入口等效校验
./.venv/bin/python -m pytest tests -q -p no:cacheprovider     # 全量单元测试
```

详细工程运维记录、防缓存机制与真实浏览器 E2E 复现步骤见 [WORKFLOW.md](WORKFLOW.md)。
