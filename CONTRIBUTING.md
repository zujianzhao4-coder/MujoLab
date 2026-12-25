# Contributing to MujoLab

欢迎提交关于机器人模型适配、动作重定向、RL 训练、Sim2Real 检查、前端交互、文档与测试的改进。

## 本地开发环境

```bash
git clone https://github.com/zujianzhao4-coder/robotera-mujoco-studio.git
cd mujolab

# 1. 创建独立 Python 3.12 虚拟环境并安装锁定依赖
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python scripts/fix_wheel_tags.py   # macOS Apple Silicon 校准 mediapipe wheel 标签
./.venv/bin/python -m pip check

# 2. 拉取上游机器人网格资产并生成洁净 MJCF/URDF
./.venv/bin/python scripts/fetch_assets.py --download --prepare

# 3. 安装前端依赖（仅修改 frontend/ 时需要）
npm --prefix frontend ci
```

> **依赖约束**：项目锁定 `numpy==1.26.4` 与 `mediapipe==0.10.21`（保留 `mp.solutions` API）。请勿安装会把 `numpy` 升级到 `>=2` 的包（例如 `dex-retargeting`）。

## 代码目录

- `studio/core/`：路径配置、21 模型注册表、离屏渲染、影棚光影、Three.js 场景导出、环境管理、LeRobot 数据集导出
- `studio/sim/`：`SimStudio` 仿真引擎、物理游乐场、多机 PK、动作库、交互学习课程与鲁棒性扫描
- `studio/retarget/`：视频 3D 提姿（MediaPipe Heavy / RTMW3D）、GMR 骨长重定向、Mink QP-IK、灵巧手映射
- `studio/teleop/`：摄像头枚举、手部追踪与桌面抓方块物理场景
- `studio/policy/`：真重力 `-9.81 m/s²` ONNX Sim2Sim 策略评估器
- `studio/rl/`：可插拔算力后端（Local / SSH / Colab）、MJX & PyTorch mjlab 训练管理、7 项 Sim2Real 部署检查与导出
- `studio/agent/`：31 工具统一注册表、零依赖 JSON-RPC 2.0 Stdio MCP Server 与本机 CLI Agent 桥接
- `studio/api/`：FastAPI REST / WebSocket / SSE 薄路由层（业务逻辑放在引擎层）
- `frontend/`：React 19 + TypeScript + Vite + Three.js 源码（`npm --prefix frontend run build` 输出至 `web/`）
- `rl_lab/`：MJX / PyTorch mjlab 训练脚本、SSH/Local/Colab 执行器与 Eureka 奖励规划器

## 提交前必跑检查

```bash
./.venv/bin/python -m pip check
./.venv/bin/python scripts/bootstrap.py --check
./.venv/bin/python scripts/verify_all.py
./.venv/bin/python -m studio.agent.mcp_server --list-tools >/dev/null
./.venv/bin/python -m pytest tests -q -p no:cacheprovider
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

## Pull Request 规范

1. 从 `main` 切出清晰分支（`feat/...`、`fix/...`、`docs/...`）。
2. 每个 PR 聚焦单个问题，附带 `tests/` 单元测试；修改前端时同步提交 `web/` 构建产物或说明构建命令。
3. 新增机器人资产需同步更新 `scripts/fetch_assets.py`、`studio/core/registry.py` 和 `docs/THIRD_PARTY_LICENSES.md`。**不要把 `.stl` / `.obj` / `.dae` / `.glb` 等大体积网格提交到 Git**。
4. 禁止硬编码本机绝对路径（如个人主目录路径）或任何 API Key；遵循 [Conventional Commits](https://www.conventionalcommits.org/)。
