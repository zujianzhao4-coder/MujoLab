# MujoLab

MuJoCo 4.x 跨本体机器人仿真工作台：60Hz Three.js 视口、GMR 视频动作重定向、Mink QP-IK、MJX / PyTorch mjlab 强化学习训练、Sim2Real 部署检查、ACP Agent 运行时、内置 IDE 终端与 31 工具 MCP 服务。

[English README](README_EN.md) · [技术论文 (PDF)](docs/paper/mujolab_bench_paper.pdf) · [基准评测报告](docs/BENCHMARK_REPORT.md) · [系统架构](docs/ARCHITECTURE.md) · [API 契约](docs/API_CONTRACT.md) · [开源对标](docs/RESEARCH_BENCHMARKS.md) · [第三方资产许可](docs/THIRD_PARTY_LICENSES.md) · [更新日志](CHANGELOG.md)

---

## 快速开始

### 方式 1 · 0 安装浏览器直开（GitHub Codespaces）

在 GitHub 打开 [zujianzhao4-coder/robotera-mujoco-studio](https://github.com/zujianzhao4-coder/robotera-mujoco-studio) → **Code → Codespaces → Create codespace**。`.devcontainer/devcontainer.json` 会使用 `uv` 自动创建 Python 3.12 环境、安装精简核心包并转发 `8765` 端口；启动后内置零网格人形模型直接可用：

```bash
./.venv/bin/mujolab serve --host 0.0.0.0 --port 8765
```

### 方式 2 · Docker 一行启动

```bash
git clone https://github.com/zujianzhao4-coder/robotera-mujoco-studio.git
cd mujolab
docker compose up
```

启动后浏览器打开 `http://127.0.0.1:8765`。默认挂载 `./models`、`./policies` 与 `./exports`，无需预先下载 STL 网格即可运行。

### 方式 3 · 本机 15 秒极速安装（`uv` / 跨平台 Core & Full）

```bash
git clone https://github.com/zujianzhao4-coder/robotera-mujoco-studio.git
cd mujolab

# macOS / Linux（默认安装 ~60 MB 精简核心，支持 --full / --fetch-models / --mirror tsinghua）
./install.sh
./.venv/bin/mujolab --open

# Windows PowerShell
.\install.ps1
.\.venv\Scripts\mujolab.exe --open

# 或使用仅依赖 Python 3 标准库的浏览器安装向导
python3 scripts/bootstrap.py --serve-setup --open-browser
```

分层依赖说明（定义于 `pyproject.toml`）：
- **Core（默认，~60 MB）**：包含 `mujoco`、`fastapi`、`uvicorn`、`mink`、`onnxruntime` 等，不安装 MediaPipe 与 OpenCV，即可运行 3D 仿真、WebGL 策略评测、ACP Agent、终端与 MCP 服务。
- **`[vision]`**：`./.venv/bin/python -m pip install -e ".[vision]"`，补充 `mediapipe==0.10.21`、`opencv`、`rtmlib`，用于视频动作重定向与摄像头灵巧手遥操。
- **`[desktop]` / `[terminal]` / `[full]`**：分别提供桌面原生窗口（`pywebview`）、Windows PTY 后端（`pywinpty`）与完整组合。

macOS 用户可直接双击根目录 `launch_sim.command`（缺失 `.venv` 时自动唤起引导页），或运行 `./.venv/bin/python scripts/build_app.py && open "MujoLab.app"` 生成独立应用包。如需配置云端 LLM Key 或 `rclone` 同步，可复制 `cp .env.example .env`。

---

## 零网格冷启动与按需资产下载

Git 仓库仅跟踪轻量级 `.xml` / `.urdf` / `LICENSE` 清单，不包含数百 MB 的二进制 `.stl` / `.obj` / `.dae` 网格：

- **`<0.5s` 零网格冷启动**：仓库内置 21-DoF 程序化几何人形模型 [`models/builtin/mujolab_sandbox_biped.xml`](models/builtin/mujolab_sandbox_biped.xml)（`14.8 KB`，零外部网格引用）。首次克隆未拉取上游模型时，`SimStudio` 自动切换至该内置模型（`using_builtin_fallback: true`），全部物理模式、外力推拽与叠加层立即可用。
- **按需单模型或全量拉取**：可在 Web 界面模型抽屉点击单模型下载（`POST /api/models/{id}/fetch`），或在命令行执行：

```bash
./.venv/bin/mujolab fetch                                   # 检查 21 款模型就绪状态
./.venv/bin/mujolab fetch --download --prepare              # 拉取全部上游网格并生成 generated/
./.venv/bin/mujolab fetch --download --group robotera --prepare  # 仅拉取指定分组
```

| 分类 | `model_id` | 来源仓库 | 许可 |
| :--- | :--- | :--- | :--- |
| 内置零网格沙盒 | `mujolab_sandbox_biped` | `models/builtin/`（随仓内置） | MIT |
| 星动纪元 | `robotera_l7`, `robotera_star1`, `robotera_xbot_l`, `robotera_xhand_left/right` | `roboterax/*` | Apache-2.0 / BSD-3 / MIT |
| 人形双足 | `unitree_g1`, `unitree_h1`, `booster_t1`, `fourier_n1`, `fourier_gr2`, `agibot_x2`, `agility_cassie` | `mujoco_menagerie` / `FFTAI` / `AgibotTech` | BSD-3 / Apache-2.0 / GPL-3.0 / MulanPSL-2.0 |
| 灵巧手与机械臂 | `shadow_hand`, `allegro_hand`, `leap_hand`, `aloha`, `franka_panda` | `mujoco_menagerie` | Apache-2.0 / BSD / MIT |
| 四足与飞行器 | `unitree_go2`, `spot`, `anymal_c`, `crazyflie_2` | `mujoco_menagerie` | BSD-3 / MIT |

完整上游许可与致谢见 [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md)。

---

## ACP 统一 Agent 运行时与内置 IDE 终端

### 原生 ACP 持久化多轮 Agent（免 API Key）
全局 AI 抽屉（`⌘K` / `Ctrl+K`）实现了标准 Agent Client Protocol（Stdio JSON-RPC 2.0，`/api/agent/acp/*`）：
- **内置原生 ACP 支持**：自动探测 `agy acp`（Antigravity CLI）、`gemini --acp`（Gemini CLI）、`opencode acp`（OpenCode）、`claude-code-acp` 与 `codex-acp`，并支持通过 `POST /api/agent/acp/agents/custom` 注册任意自定义 ACP Agent。
- **实时控制与安全审批**：会话自动挂载 MujoLab 31 工具 MCP 服务，支持服务端发起的交互式 `session/request_permission` 权限审批（单次允许 / 会话允许 / 拒绝）、运行中实时切换模型与思考深度/模式（`session/set_config_option` / `session/set_mode`）以及 `session/cancel` 回合中断。
- **双向回退与 RL Eureka 免 Key 规划**：未安装 ACP 适配器时自动回退至本机 `claude` / `codex` CLI 桥接或 DeepSeek / OpenAI / Ollama / vLLM / OpenRouter；`rl_lab/eureka_coach.py` 同样支持优先调用本机 ACP / CLI Agent 生成奖励函数修改方案。

### 底部可折叠 IDE PTY 终端（`` Ctrl+` `` / `⌘J`）
- **真 PTY 多标签会话**：macOS / Linux 基于标准库 `pty.openpty`，Windows 可通过 `pip install -e ".[terminal]"` 启用 `pywinpty`；支持 `64 KB` 环形滚动回放与动态窗口尺寸同步。
- **3 类开箱预设**：本机 Shell（自动注入 `.venv/bin` 与 `MUJOLAB_STUDIO_URL`）、交互式 Agent TUI（`claude` / `agy` / `codex` / `gemini` / `opencode`）以及已保存的云端 GPU 节点一键 SSH。
- **CSWSH 安全隔离**：`/api/terminal/*` 与 `WS /ws/terminal/{session_id}` 独立于全局通配符 CORS，默认仅允许本机回环 IP、回环 `Host`（防 DNS 重绑定）与回环 `Origin`（防跨站 WebSocket 劫持），所有写入与 WS 握手均需通过进程级随机令牌校验（`X-MujoLab-Terminal-Token` / `?token=...`）。

---

## 5 大工作区与架构

前端基于 React 19 + TypeScript + Three.js（`frontend/` 构建至 `web/`），提供 60Hz WebGL 3D 视口（含服务端 MuJoCo 离屏渲染回退）：

1. **互动仿真台 (`studio`)**：21 款上游机器人 + 内置沙盒即时切换，4 种控制模式（站立保持 / 真物理 PD / 自由重力 / 暂停），物理推拽 (`Perturb`)、Mink QP-IK 末端拖拽、射线点选刚体、物理叠加层（CoM / 接触力 / 关节轴 / 碰撞包络）与 MP4 / 轨迹导出。
2. **学习实验室 (`learn`)**：6 组交互实验（刚体动力学、PD 伺服抗扰、Mink 全身逆解、灵巧手抓取、GMR 重定向、ONNX Sim2Sim RL），含核心方程对照、真实 MuJoCo A/B 对照与实验现场载入。
3. **视频动作迁移 (`motion`)**：支持 `.mp4/.mov`（MediaPipe Heavy 33 点 / RTMW3D ONNX 133 点）与 GVHMR/SMPL-X `.npz` 导入，采用 GMR 骨长缩放 + Mink QP-IK + 脚底防滑锁，输出 `trajectory.npz`、`keyframe.xml`、`skeleton_strip.png` 与 LeRobot `v2.1` / `v3.0` 数据集。
4. **物理游乐场 (`playground`)**：真重力外力推击、投球冲击、分级抗扰闯关、运动学 vs 真物理三方对照（`PD` / `PD+WBC` / `ONNX RL`）与 3D Showdown 同步回放（`ShowdownReplay3D`）。
5. **RL 训练台 (`rl_lab`)**：支持 `mjx`（JAX / MuJoCo MJX）与 `pytorch_mjlab`（PyTorch / mjlab）双后端、`local` / `ssh` / `colab` 可插拔算力节点、60FPS WebGL 策略与参考动作 Ghost 叠加（`WS /ws/policy?mode=webgl`）、5 项抗扰压力测试以及 7 项 Sim2Real 部署检查 + 4 种 SDK 真机包导出（`generic_onnx` / `robotera_sdk` / `unitree_sdk2` / `ros2_control`）。

```mermaid
flowchart LR
    Agent["外部 / 本机 Agent (ACP / CLI / Cursor)"] <-->|"ACP / Stdio MCP (31 tools)"| Bridge["ACP Runtime + MCP Server (studio/agent/)"]
    Web["React 19 + Three.js + PTY Terminal (frontend/ -> web/)"] <-->|"REST / WebSocket / SSE"| API["FastAPI 服务 (studio/api/)"]
    Bridge --> Tools["统一工具层 (studio/nl/tools.py + research_tools.py)"]
    API --> Tools
    API --> PTY["IDE PTY Terminal + CSWSH Guard (routes_terminal.py)"]
    API --> Sim["SimStudio / Playground / Learning Lab (studio/sim/)"]
    API --> Retarget["MediaPipe / RTMW3D + Mink QP-IK (studio/retarget/)"]
    API --> Policy["真重力 ONNX Sim2Sim + WebGL Ghost (studio/policy/)"]
    Tools --> RL["MJX / PyTorch mjlab + BYOGPU + Sim2Real (studio/rl/, rl_lab/)"]
    Tools --> Dataset["LeRobot v2.1 / v3.0 导出 (studio/core/lerobot_export.py)"]
```

部分关键实测数据：
- **XHand1 Pro-U 洁净 MJCF**：分离 50 个视觉 STL 网格与胶囊碰撞体，静止自碰 `23 -> 0`，桌面抓取静止峰值速度 `203.02 -> 0.28 rad/s`。
- **GMR 视频重定向**：在内置《闪身步》实拍片段上检出率 `100%`，全身平均追踪误差 `2.65 cm`，限位触顶率 `0.86%`。

---

## 预训练 RL 旗舰策略库（`policies/` 精选 8 套跨本体策略，支持应用内一键删旧）

仓库保留跨 `robotera_l7`、`robotera_xbot_l`、`unitree_g1` 与 `unitree_go2` 三大形态的 8 套验证 ONNX 策略及其 `policy_meta.json` / `sim2sim_eval.json` / `stress_test.json`，完整多随机种子消融与 Real2Sim SysID 见 [基准评测报告](docs/BENCHMARK_REPORT.md) 与 [技术论文 (PDF)](docs/paper/mujolab_bench_paper.pdf)。支持在 UI 或通过 `DELETE /api/policy/{id}`、`POST /api/policy/prune` 随时清理本地旧版策略：

| `policy_id` | 机型与自由度 | 任务 / 训练方式 | 实测验证结果 |
| :--- | :--- | :--- | :--- |
| **`l7_kungfu_kick_v1`** | `robotera_l7` · 29-DoF | 单腿高鞭腿连击（右前高踢 + 左斜踢，TPU v5e-1 560 iter / 27.5M steps，CG 6/6，`matmul=highest`） | **右踢 `65.95 cm`（`100.8%`）、左踢 `65.47 cm`（`102.5%`）**；滑移 **`22.42 mm/s`**；`6/6` 摩擦、`172.5 N` 推击；**5/5 压测 `96.4/100` · 7/7 门禁 READY**；ONNX 偏差 `1.43e-6` |
| **`l7_athletic_jump_v1`** | `robotera_l7` · 29-DoF | 蓄力深蹲纵跳 + 柔顺落地 + 振臂庆祝（BeyondMimic + `condim=4` + 摩擦 DR） | **连续 2 周期（`10.0s`）零摔倒**；**双脚同时离地 `17.69 cm`**（右 `19.10 cm`）；标称滑移 **`13.93 mm/s`**、`μ=0.20–1.20` 全过；**6/7 BLOCKED**（`+8 kg` 压测 `3.34s` 倒地） |
| **`l7_shanshenbu_v5`** | `robotera_l7` · 29-DoF | 零滑步全地形闪身步 BeyondMimic（`condim=4` + 脚底四角防滑/扭脚 + 摩擦 DR，360 iter / 17.7M steps） | **标称滑移 `91.27 mm/s`**；**5/5 压测 `89.9/100` · 7/7 门禁 READY**；`6/6` 摩擦 + `4/4` 负重全过；8 向推击均值 **`327.5 N`** |
| **`l7_walk_v3`** | `robotera_l7` · 12-DoF | 全地形行走（摩擦 DR + Sim2Real DR，420 iter / 20.6M steps） | **5/5 压测 `84.9/100` · 7/7 READY**；`priority=2` `μ=0.25` 稳态通行；`CoT+ = 0.662`；`180 N` 全向推击 |
| **`l7_stand_v1`** | `robotera_l7` · 12-DoF | 真重力抗推站立（120 iter / 5.9M steps） | **5/5 压测 `97.6/100` · 7/7 READY**；标称最大倾角 `2.74°`，`150 N` 抗推 |
| **`go2_trot_v1`** | `unitree_go2` · 12-DoF | 四足对角小跑（T4 450 iter / 22.1M steps，`51,895 FPS`） | **5/5 压测 READY · 7/7 READY**；`μ=0.12` 湿滑稳态通行；比冲量 **`1.137 N·s/kg`**；ONNX 偏差 `1.59e-6` |
| **`g1_walk_v1`** | `unitree_g1` · 12-DoF 驱动 | 紧凑人形两阶段行走（T4 580 iter / 28.5M steps，`11,742 FPS`） | **5/5 压测 READY**（速度误差 `0.012 m/s`，`μ=0.12` 通行）；门禁 **conditional 6/7**（逐关节 `action_scale` 通过；Gate 5 `85.1%` 侧推饱和告警） |
| `xbot_l_walk_v1` | `robotera_xbot_l` · 12-DoF | 官方双足行走（`roboterax/humanoid-gym` BSD-3-Clause，`100 Hz`） | 15 帧堆叠（`obs_dim=705`），跨本体参考（待补评测 `3/7`） |

### 关键基准结论与论文图表

- **4×3 多随机种子因果消融（`141.6M` 步 / `612` 次 Full-STL 评测）**：单独开启 `condim=4` 对滑移无显著改善（`303.3` vs `302.7 mm/s`，`+0.2%`）；加入脚底四角防滑与扭脚惩罚将滑移直降 **`-64.3%`**（`108.0 mm/s`）、偏航扭脚降 **`-32.1%`**；叠加完整域随机化将 24 格摩擦-负重 OOD 存活率由 `56.9%` 拉升至 **`84.7%`**（`+27.8 pp`，冰面 `μ=0.15` 与湿大理石 `μ=0.22/+12kg` 均 `100%`）。
- **15 次随机化三工况 Real2Sim SysID**：`unitree_go2` 未见验证窗 RMSE 中位数直降 **`-95.6%`**（`13.85° → 0.62°`，`12/15` 精确延迟）；零阻尼 `robotera_l7` 开环力矩下降 `-49.7%`（`7/15` 延迟），**闭环 PD 轨迹跟踪**将延迟辨识拉升至 **`14/15`（`93.3%`）**、RMSE 压至 **`0.53°`**（`-76.1%`）、`kp` 误差降至 **`7.14%`**。

![MujoLab 多随机种子接触消融](docs/paper/figures/fig2_ablation_learning_curves.png)
![MujoLab 跨本体生物力学缩放](docs/paper/figures/fig5_cross_embodiment_biomechanics.png)

---

## MCP Server（31 工具）

内置零额外依赖 JSON-RPC 2.0 Stdio MCP Server，暴露 12 个实时仿真工具 + 19 个环境/算力/RL/诊断/Sim2Real/LeRobot 工具，自动发现并联动当前运行的 Studio 3D 视口：

```bash
./.venv/bin/mujolab mcp --list-tools
claude mcp add mujolab -- ./.venv/bin/python -m studio.agent.mcp_server
./.venv/bin/python scripts/agent_cli.py status
./.venv/bin/python scripts/agent_cli.py call get_sim_telemetry
```

通用 MCP 客户端 JSON 配置（Codex / Cursor / Claude Desktop）：

```json
{
  "mcpServers": {
    "mujolab": {
      "command": "/path/to/mujolab/.venv/bin/python",
      "args": ["-m", "studio.agent.mcp_server"],
      "cwd": "/path/to/mujolab"
    }
  }
}
```

---

## 本地自检与测试

```bash
python3 scripts/bootstrap.py --check
./.venv/bin/python -m pip check
./.venv/bin/python -m pytest tests/test_cold_start_and_packaging.py -q -p no:cacheprovider
./.venv/bin/python -m pytest tests -q -p no:cacheprovider
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

本项目代码采用 [MIT License](LICENSE)；第三方机器人模型与预训练策略沿用各自上游许可证。仓库地址：[https://github.com/zujianzhao4-coder/robotera-mujoco-studio](https://github.com/zujianzhao4-coder/robotera-mujoco-studio)。贡献说明见 [CONTRIBUTING.md](CONTRIBUTING.md)，安全披露见 [SECURITY.md](SECURITY.md)。
