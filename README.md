# MujoLab

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1456D9?style=flat-square" alt="License MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/MuJoCo-4.x-0E8A5F?style=flat-square" alt="MuJoCo 4.x" />
  <img src="https://img.shields.io/badge/Tests-400%2B%20passing-0E8A5F?style=flat-square" alt="Tests 400+ passing" />
  <a href="docs/paper/mujolab_bench_paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-14181F?style=flat-square" alt="Benchmark Paper PDF" /></a>
</p>

**跨本体 MuJoCo 4.x 仿真与 RL 工作台**：内置零网格人形 `<0.5s` 冷启动，按需拉取 21 款机器人，集成 Mink QP-IK、GMR 视频动作重定向、8 套验证 ONNX 策略与 31 工具 MCP 服务。

[English](README_EN.md) · [技术论文 (PDF)](docs/paper/mujolab_bench_paper.pdf) · [基准评测](docs/BENCHMARK_REPORT.md) · [系统架构](docs/ARCHITECTURE.md) · [API 契约](docs/API_CONTRACT.md) · [第三方资产许可](docs/THIRD_PARTY_LICENSES.md) · [更新日志](CHANGELOG.md)

---

## 实证结果预览

无需安装即可直观检视 `MujoLab-Bench` 的三项核心实验结论（完整多随机种子数据见 [BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) 与 [论文 PDF](docs/paper/mujolab_bench_paper.pdf)）：

![MujoLab 多随机种子接触消融学习曲线](docs/paper/figures/fig2_ablation_learning_curves.png)
![MujoLab 24 格摩擦与负重 OOD 存活率热力图](docs/paper/figures/fig3_friction_payload_heatmaps.png)
![MujoLab 跨本体生物力学缩放对比](docs/paper/figures/fig5_cross_embodiment_biomechanics.png)

- **4×3 多随机种子接触消融（`141.6M` 步 / `612` 次 Full-STL 评测）**：单独开启 `condim=4` 对滑移无改善（`303.3` vs `302.7 mm/s`，`+0.2%`）；加入脚底四角防滑与扭脚惩罚将滑移直降 **`-64.3%`**（`108.0 mm/s`）、偏航扭脚降 **`-32.1%`**；叠加域随机化将 24 格摩擦-负重 OOD 存活率由 `56.9%` 拉升至 **`84.7%`**（`+27.8 pp`）。
- **3 工况 15 次 Real2Sim SysID**：`unitree_go2` 未见验证窗 RMSE 中位数下降 **`-95.6%`**（`13.85° → 0.62°`，`12/15` 精确延迟）；零阻尼 `robotera_l7` 开环力矩下降 `-49.7%`（`7/15` 延迟），采用反馈 PD 轨迹跟踪后延迟辨识升至 **`14/15`（`93.3%`）**、RMSE 压至 **`0.53°`**（`-76.1%`）、`kp` 误差降至 **`7.14%`**。
- **XHand1 Pro-U 洁净 MJCF**：分离 50 个视觉 STL 网格与胶囊碰撞体，静止自碰 `23 -> 0`，桌面抓取静止峰值速度 `203.02 -> 0.28 rad/s`。

---

## 快速开始

### 本机 15 秒安装（默认 ~60 MB Core）

```bash
git clone https://github.com/zujianzhao4-coder/MujoLab.git
cd MujoLab

# macOS / Linux（支持 --full / --fetch-models / --mirror tsinghua）
./install.sh
./.venv/bin/mujolab --open

# Windows PowerShell
.\install.ps1
.\.venv\Scripts\mujolab.exe --open
```

仓库内置 21-DoF 程序化零网格人形 [`models/builtin/mujolab_sandbox_biped.xml`](models/builtin/mujolab_sandbox_biped.xml)（`14.8 KB`），首次克隆无需下载数百 MB 上游 STL 网格即可 **`<0.5s` 冷启动**（`using_builtin_fallback: true`）。

### 其他启动方式

- **GitHub Codespaces**：打开 [zujianzhao4-coder/MujoLab](https://github.com/zujianzhao4-coder/MujoLab) → **Code → Codespaces → Create codespace**，然后运行 `./.venv/bin/mujolab serve --host 0.0.0.0 --port 8765`。
- **Docker**：`docker compose up`，浏览器打开 `http://127.0.0.1:8765`。
- **纯标准库引导页**：`python3 scripts/bootstrap.py --serve-setup --open-browser`。
- **分层依赖**：默认 Core（`mujoco` / `fastapi` / `mink` / `onnxruntime`）；可选 `.[vision]`（MediaPipe / OpenCV / RTMW3D）、`.[desktop]`（`pywebview`）、`.[terminal]`（`pywinpty`）、`.[full]`。

---

## 核心架构模块

```mermaid
flowchart LR
    Agent["外部 / 本机 Agent (ACP / CLI / Cursor)"] <-->|"ACP / Stdio MCP (31 tools)"| Bridge["ACP Runtime + MCP (studio/agent/)"]
    Web["React 19 + Three.js + PTY (frontend/ -> web/)"] <-->|"REST / WS / SSE"| API["FastAPI (studio/api/)"]
    Bridge --> Tools["统一工具层 (studio/nl/tools.py)"]
    API --> Tools
    API --> Sim["SimStudio / Playground / Lab (studio/sim/)"]
    API --> Retarget["GMR + Mink QP-IK (studio/retarget/)"]
    API --> Policy["ONNX Sim2Sim + Ghost (studio/policy/)"]
    Tools --> RL["MJX / mjlab + Sim2Real (studio/rl/, rl_lab/)"]
```

| 模块 | 职责 | 关键能力 |
| :--- | :--- | :--- |
| `studio/sim/` | 仿真引擎与物理游乐场 | 21 款机器人切换、4 种控制模式、物理推拽与 Mink QP-IK 拖拽、碰撞叠加层、MP4 与轨迹导出 |
| `studio/retarget/` | 视频动作迁移 | MediaPipe Heavy 33 点 / RTMW3D 133 点 + GMR 骨长缩放 + 脚底防滑锁 + LeRobot `v2.1/v3.0` 导出 |
| `studio/policy/` | ONNX Sim2Sim 评估 | 真重力 `-9.81 m/s²` 推理、60FPS WebGL Ghost 参考叠加、5 项抗扰压力测试 |
| `studio/rl/` & `rl_lab/` | 训练与部署检查 | MJX / PyTorch `mjlab` 双后端、`local/ssh/colab` 算力节点、7 项 Sim2Real 部署检查与 4 种 SDK 打包 |
| `studio/agent/` | ACP 与 MCP 运行时 | 31 工具零依赖 JSON-RPC 2.0 Stdio MCP Server、原生 ACP 会话（`agy`/`gemini`/`opencode`/`claude`/`codex`） |
| `frontend/` | 工作台前端 | React 19 + TypeScript + Three.js（构建输出至 `web/`）、CSWSH 隔离的内置 PTY 终端（`` Ctrl+` `` / `⌘J`） |

---

## 按需拉取 21 款机器人资产

```bash
./.venv/bin/mujolab fetch                                       # 检查 21 款模型就绪状态
./.venv/bin/mujolab fetch --download --prepare                   # 拉取上游网格并构建 generated/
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

## 预训练策略摘要（`policies/` 共 8 套）

| `policy_id` | 机型与自由度 | 任务 / 训练方式 | 实测验证结果 |
| :--- | :--- | :--- | :--- |
| **`l7_kungfu_kick_v1`** | `robotera_l7` · 29-DoF | 单腿高鞭腿连击（TPU v5e-1，560 iter / 27.5M steps） | 右踢 **`65.95 cm`**、左踢 **`65.47 cm`**；滑移 **`22.42 mm/s`**；5/5 压测 **`96.4/100`** · **7/7 READY**；ONNX 偏差 `1.43e-6` |
| **`l7_athletic_jump_v1`** | `robotera_l7` · 29-DoF | 深蹲纵跳 + 落地（BeyondMimic + `condim=4` + DR） | 连续 `10.0s` 零摔倒；双脚离地 **`17.69 cm`**；滑移 **`13.93 mm/s`**；**6/7 BLOCKED**（`+8 kg` 压测 `3.34s` 倒地） |
| **`l7_shanshenbu_v5`** | `robotera_l7` · 29-DoF | 全地形闪身步（四角防滑/扭脚 + DR，360 iter / 17.7M steps） | 标称滑移 **`91.27 mm/s`**；5/5 压测 **`89.9/100`** · **7/7 READY**；8 向推击均值 **`327.5 N`** |
| **`l7_walk_v3`** | `robotera_l7` · 12-DoF | 全地形行走（420 iter / 20.6M steps） | 5/5 压测 **`84.9/100`** · **7/7 READY**；`μ=0.25` 稳态通行；`CoT+ = 0.662`；`180 N` 抗推 |
| **`l7_stand_v1`** | `robotera_l7` · 12-DoF | 真重力抗推站立（120 iter / 5.9M steps） | 5/5 压测 **`97.6/100`** · **7/7 READY**；最大倾角 `2.74°`，`150 N` 抗推 |
| **`go2_trot_v1`** | `unitree_go2` · 12-DoF | 四足对角小跑（T4，450 iter / 22.1M steps，`51,895 FPS`） | 5/5 压测 **READY** · **7/7 READY**；`μ=0.12` 通行；比冲量 **`1.137 N·s/kg`**；ONNX 偏差 `1.59e-6` |
| **`g1_walk_v1`** | `unitree_g1` · 12-DoF | 紧凑人形两阶段行走（T4，580 iter / 28.5M steps，`11,742 FPS`） | 5/5 压测 **READY**（速度误差 `0.012 m/s`）；**conditional 6/7**（Gate 5 `85.1%` 侧推饱和告警） |
| `xbot_l_walk_v1` | `robotera_xbot_l` · 12-DoF | 官方双足行走（`roboterax/humanoid-gym`，`100 Hz`） | 15 帧堆叠（`obs_dim=705`），跨本体参考（`3/7`） |

---

## MCP Server（31 工具）

```bash
./.venv/bin/mujolab mcp --list-tools
claude mcp add mujolab -- ./.venv/bin/python -m studio.agent.mcp_server
./.venv/bin/python scripts/agent_cli.py status
./.venv/bin/python scripts/agent_cli.py call get_sim_telemetry
```

## 本地验证

```bash
python3 scripts/bootstrap.py --check
./.venv/bin/python -m pip check
./.venv/bin/python -m pytest tests -q -p no:cacheprovider
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

代码采用 [MIT License](LICENSE)；第三方机器人模型与预训练策略沿用各自上游许可证。仓库地址：[github.com/zujianzhao4-coder/MujoLab](https://github.com/zujianzhao4-coder/MujoLab)。见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [SECURITY.md](SECURITY.md)。
