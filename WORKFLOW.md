# WORKFLOW — 06_MuJoCo仿真 扩展工作流（手部模仿 / 视频动作重定向 / FastAPI 控制台）

本文记录本目录新增能力（依赖安装、手部重定向、视频姿态提取与动作烧录、双模式回放、后端接口、测试）
的标准操作步骤与排障流程。日常运维改这里即可，不需要翻代码。

---

## 0. 目录速览（新增部分）

| 路径 | 作用 |
| :--- | :--- |
| `requirements.txt` | 精确锁版本的依赖清单（mujoco / numpy / mediapipe / opencv / scipy / fastapi / pywebview …） |
| `src/common.py` | 路径定位（全部基于 `Path(__file__).resolve()`）、MediaPipe 版本守卫、平滑工具、配置 dataclass |
| `src/hand_model.py` | 从真实 `MjModel` 读取 `jnt_names` / `jnt_range`，把 XHAND1 Pro-U 左右手与 Shadow Hand 映射到统一轴 |
| `src/hand_retarget.py` | 第六章关节角空间重定向（mcp1 / pip / mcp0 / 拇指对掌 / 掌侧 / DIP 耦合 / 天然手位锚定 / 指数平滑 / 限位裁剪） |
| `src/hand_tracker.py` | 摄像头逐设备探测（`0/1/2`，需非黑屏有效帧）+ MediaPipe Hands；无摄像头自动转模拟手势 |
| `src/hand_live_viewer.py` | `mjpython` 原生 3D 交互窗口 / 离屏视频 / 无头自检三种模式 |
| `src/synthetic_hand.py` | 合成 21 点手势流（张开→展指→握拳→捏取→波浪），测试与无摄像头兜底共用 |
| `src/synthetic_person.py` | 合成演示视频（真实人形轮廓，供 MediaPipe Pose 高检出率） |
| `src/video_retarget.py` | 视频 → MediaPipe Pose → 清洗/重采样/平滑 → 5 款人形关节重定向 → 物理轨迹采样 |
| `src/motion_library.py` | 动作烧录：`trajectory.npz` / `metadata.json` / `keyframe.xml` / `preview.png` |
| `src/motion_player.py` | `kinematic`（默认，防摔倒）与 `pd_control`（PD 跟踪尝试）双模式回放 |
| `src/render_utils.py` | 离屏渲染光照 / 取景 / JPEG 编码（XHAND 深色材质提亮） |
| `src/sim_studio.py` | 互动仿真引擎：站立保持 / PD 伺服 / 自由重力 / 暂停 四种模式、中文关节分组、一键预设动作、动作库回放、轨道相机 |
| `src/nl_controller.py` | 双轨自然语言指挥台：本地中文意图引擎（无需 Key）+ 可选 OpenAI/DeepSeek 兼容增强 |
| `src/joint_semantics.py` | 21 个模型 8 种关节命名风格 → 统一 `(side, role, axis)` 语义与中文标签 |
| `src/app_server.py` | FastAPI + Uvicorn + 单 GL 线程离屏渲染 + WebSocket（`/ws/hand`、`/ws/sim`）后端 |
| `web/index.html` | 极简占位页（仅用于后端自测；正式前端由前端 Worker 负责） |
| `examples/sidestep_demo.mp4` | 内置演示视频（真实 MediaPipe Pose 检出率 100%） |
| `motions/` | 已烧录动作库（每个动作一个目录，目录名 `<动作名>_<模型id>`） |
| `tests/` | `test_retarget.py` / `test_video_pipeline.py` / `test_api.py` |

---

## 1. 依赖安装（唯一可复现的组合）

```bash
cd "$(dirname "$0")"                     # 06_MuJoCo仿真
./.venv/bin/python -m pip install -r requirements.txt
```

关键约束（不要随意升级）：

1. **mediapipe 必须是 0.10.21**：`0.10.30+` 与 `1.x` 已删除 `mp.solutions.hands` / `mp.solutions.pose`；
   PyPI 上 `0.10.14` 已被移除（`pip` 报 *no matching distribution*），`0.10.21` 是保留 `solutions` 且
   macOS arm64 有 wheel 的最后一个版本。
2. **numpy 必须是 1.26.4**：mediapipe `0.10.21` 声明 `numpy<2`；`mujoco 4.0.1` 与 1.26.4 兼容
   （21 个模型 `--verify` 全部通过）。
3. **`pip check` 必须是 exit 0**（`No broken requirements found.`）。上游 `mediapipe` 的 macOS wheel 元数据有缺陷：
   0.10.15 / 0.10.18 / 0.10.20 / 0.10.21 在 PyPI 上只有 `macosx_11_0_universal2` 与 `macosx_11_0_x86_64` 两种
   `cp312` wheel，但**两者内部的 `WHEEL` 都写着 `Tag: cp312-cp312-macosx_14_0_x86_64`**，而二进制本体其实是
   `x86_64 + arm64` 的 universal binary。Apple Silicon 上据此会误报 `mediapipe 0.10.21 is not supported on this platform`。
   本项目**不改二进制、不伪造架构**，只在安装目录里把 `Tag` 修正为 wheel 文件名所声明的真实平台标签：

```bash
# (a) 修正 WHEEL 平台标签（幂等；重装 mediapipe 后重跑一次）
./.venv/bin/python scripts/fix_wheel_tags.py

# (b) 验收：必须输出 No broken requirements found. 且 exit 0
./.venv/bin/python -m pip check; echo "exit=$?"

# (c) 真实导入断言（含 solutions）
./.venv/bin/python -c "import mujoco, mediapipe, cv2, webview, fastapi; assert hasattr(mediapipe,'solutions'); print('OK', mujoco.__version__, mediapipe.__version__, cv2.__version__)"
```

> 实测：`pip check` → `No broken requirements found.`（exit 0）；导入断言 → `OK 4.0.1 0.10.21 4.11.0`；
> `run_sim.py --verify` → `21/21 通过, 0 失败`。


4. 不要把 `opencv-python` 与 `opencv-contrib-python` 之外的第三方 `cv2` 装进同一 venv；两者同版本共存时
   共享 `cv2` 命名空间，`cv2.aruco` 等 contrib 功能仍可用（已实测）。

---

## 2. 摄像头手部模仿（第六章）

```bash
# 原生 3D 交互窗口（macOS 必须用 mjpython）
./.venv/bin/mjpython -m src.hand_live_viewer --model robotera_xhand_right --mode auto

# 强制模拟手势（无摄像头/未授权时也可演示）
./.venv/bin/mjpython -m src.hand_live_viewer --mode simulated

# 摄像头设备探测（先用 AVFoundation 纯元数据枚举，只探测内置/外接，绝不碰 iPhone）
./.venv/bin/python -m src.hand_live_viewer --probe-camera

# 无头自检 / 离屏渲染视频
./.venv/bin/python -m src.hand_live_viewer --headless --duration 2
./.venv/bin/python -m src.hand_live_viewer --offscreen --duration 4 \
    --save-video /tmp/hand_retarget.mp4 --save-png /tmp/hand_retarget.png
```

* `--mode auto`：探测到 **非黑屏有效帧** 的摄像头就用（macOS 未授权时设备可 `isOpened()` 但只返回黑帧
   或亮度极低，会被判为不可用，自动降级为模拟手势，不会闪退）。
* `--mode camera`：**绝不降级**。打不开就返回 `mode="error"` + 真实中文原因（`running=False`），
  状态栏不会再出现「摄像头跟随中」的假象。只有 `auto` 才允许降级并带 `fallback=true`。
* 交互窗口内：`c` 标定张开手（`calib_base`）、`Space` 暂停、`q`/关闭窗口退出。
* 无摄像头时 `status.reason` 会写明降级原因（API `/api/hand/status` 同样可查）。

排障顺序：

1. `--probe-camera` 每个设备的 `luma` 值；`luma < 3` 视为黑帧，`opened=True` 但 `frame_ok=False` 即占坑设备。
2. 系统设置 → 隐私与安全性 → 摄像头，确认终端/Orca 已授权。
3. 报 `MediaPipe 的 solutions API 不可用` → 检查是否误装了 mediapipe ≥ 0.10.30。

---

## 3. 视频姿态提取 → 人形重定向 → 动作烧录

```bash
# 1) 生成/刷新内置演示视频（真实 MediaPipe Pose 检出率自检）
./.venv/bin/python - <<'PY'
from src.synthetic_person import write_video, measure_detection
p = write_video("examples/sidestep_demo.mp4", duration=6.0, fps=30)
print(measure_detection(p))   # 期望 detection_rate = 1.0
PY

# 2) 命令行重定向并查看动作库
./.venv/bin/python -m src.motion_player --list

# 3) 回放（kinematic 默认防摔倒；pd_control 为 PD 跟踪尝试）
./.venv/bin/mjpython -m src.motion_player --motion "motions/闪身步演示_robotera_l7" \
    --mode kinematic --speed 1.0 --loop
./.venv/bin/python -m src.motion_player --motion "motions/闪身步演示_unitree_g1" \
    --mode pd_control --offscreen
```

烧录产物（`motions/<动作名>_<模型id>/`）：

* `trajectory.npz`：`qpos` `qvel` `ctrl` `timestamps` `fps` `joint_names` `joint_positions`
  `root_positions` `ground_clearance` `keyframe_indices`
* `metadata.json`：动作名、`model_id`、源视频、源/目标 FPS、帧数、时长、关节映射表、创建时间、回放模式
* `keyframe.xml`：可直接粘贴进 `<mujoco>` 的 `<keyframe>` 片段（起始帧 + 等距代表帧）
* `preview.png`：关键帧预览条（`GET /api/motions/{id}/preview?image=true` 直接返回）

**两种模式差异（务必按需选择）**：

| 模式 | 做法 | 适用 |
| :--- | :--- | :--- |
| `kinematic`（默认） | 每帧写 `data.qpos`（含根节点落地对齐）+ `mj_forward` | 演示/验收，闪身步等高难动作 100% 复现不摔倒 |
| `pd_control` | 初始化后 `data.ctrl` 按 `ctrlrange` 裁剪 + `mj_step` | 研究用，自由浮动基座可能倒地属预期现象 |

---

## 4. FastAPI 后端

```bash
./.venv/bin/python -m src.app_server --host 127.0.0.1 --port 8800
# 需要原生窗口时（pywebview）：
./.venv/bin/python -m src.app_server --native
```

接口一览（前端 Worker 按此对接）：

* `GET /api/health` — 版本与 MediaPipe `solutions` 状态
* `GET /api/models` — 21 个模型，按「星动纪元 / 人形双足 / 灵巧手与机械臂 / 四足与飞行器」分组
* `POST /api/models/{id}/launch` — 独立子进程拉起 `mjpython run_sim.py --model <id>`（不等窗口）
* `GET /api/hand/status`、`POST /api/hand/{start,stop,calibrate,config,launch_3d}`
* `WS /ws/hand` — 每帧推送：`gesture_jpeg`（摄像头/模拟手势 base64）、`hand_jpeg`（灵巧手离屏渲染 base64）、
  `state.joints`（含 `value` / `travel` / `range`）、`status`、`calibration_samples`
* `GET /api/examples`（含 `/api/examples/{name}` 原始视频流）
* `POST /api/motions/extract`（表单：`file` 或 `example_name` + `model_id` + `motion_name`）→ 返回 `job_id`
* `GET /api/motions/jobs/{job_id}`、`GET /api/motions`
* `POST /api/motions/{id}/play`（`mode` / `speed` / `loop`）、`GET /api/motions/{id}/preview`、`DELETE /api/motions/{id}`

排障：

* 后台任务失败 → `GET /api/motions/jobs/{job_id}` 的 `error` 字段即原始异常（`类型: 消息`）。
* `WebSocket` 立即断开 → 检查 `ROBOTERA_WS_DEBUG=1` 启动日志；已知历史原因是静态挂载抢占了 `/ws/*`，
  现改为静态资源挂在 `/static`，`/` 显式返回 `web/index.html`。
* 子进程（3D 窗口）PID 可在 `/api/health` 的 `children` 查看；被强行关闭后该列表自动清理。

---

## 4.1 桌面应用「Robotera 仿真实验室.app」

双击 `Robotera 仿真实验室.app`（或在终端 `open "$HOME/Desktop/Robotera/06_MuJoCo仿真/Robotera 仿真实验室.app"`）
即打开完整控制台。启动链路：

1. `Contents/MacOS/RoboteraMuJoCoStudio`（原生 Mach-O，arm64 + x86_64）解析项目目录：
   先自 bundle 向上最多 4 层找 `run_sim.py`（bundle 就在项目根内也能命中），再试环境变量
   `ROBOTERA_PROJECT_ROOT`，最后回退 `$HOME/Desktop/Robotera/06_MuJoCo仿真`；
   进入项目目录并把 `stdout/stderr` 追加到 `logs/desktop_app.log`；
   **随后按 `logs/desktop_app.pid` 终止上一版进程**（SIGTERM，1.5 s 未退出则 SIGKILL），
   再 `exec <项目>/.venv/bin/python -m src.desktop_app`（**不是** `mjpython`：窗口由 pywebview 负责，3D 窗口才走 `mjpython`）。
2. `src/desktop_app.py` 先 `terminate_stale_instances()` 接管 `8765`（PID 文件 / 端口 LISTEN / 同项目
   `python -m src.desktop_app` 三类来源，排除自身与父进程链，超时 3 s 后 SIGKILL）并写入自己的 PID；
   再选端口（优先 `8765`，占用则由系统分配空闲端口），后台 daemon 线程跑 uvicorn
   `src.app_server:app`，轮询 `GET /api/health`（45 s 超时）后才建窗口；失败会弹出说明并写日志，不会静默退出。
3. 窗口关闭回调依次执行：`app_server.STATE.close()`（停手部追踪 + 渲染线程）→ uvicorn `should_exit` →
   后台线程 join → 删除 `logs/desktop_app.pid`。子进程由 FastAPI 的 `lifespan` 钩子统一 `terminate`。

维护命令：

```bash
# 重建图标（Pillow 绘制 1024x1024 + iconutil 打包真 .icns）
./.venv/bin/python scripts/make_app_icon.py

# 重建原生启动器（arm64 + x86_64）
clang -O2 -Wall -Wextra -arch arm64 -arch x86_64 -mmacosx-version-min=13.0 \
  -o "Robotera 仿真实验室.app/Contents/MacOS/RoboteraMuJoCoStudio" scripts/app_launcher.c

# 校验包结构 + 清 xattr + adhoc 重签（顺序不能颠倒：先清属性再签，否则报 detritus）
plutil -lint "Robotera 仿真实验室.app/Contents/Info.plist"
xattr -cr "Robotera 仿真实验室.app"
codesign --force --deep --sign - "Robotera 仿真实验室.app"
codesign --verify --deep --strict --verbose=2 "Robotera 仿真实验室.app"   # 期望 exit 0
lipo -archs "Robotera 仿真实验室.app/Contents/MacOS/RoboteraMuJoCoStudio" # 期望 x86_64 arm64

# 冒烟测试后端链路（只开服务 + 等 /api/health 就绪 + 停掉，不建窗口）
./.venv/bin/python -c "from src.desktop_app import DesktopServer, find_free_port, wait_for_health; port = find_free_port(); srv = DesktopServer(port); srv.start(); print('health ok:', bool(wait_for_health(port, 40))); srv.stop()"
```

包内固定字段：`CFBundleIdentifier=com.robotera.mujoco-studio`、`CFBundleShortVersionString=1.0.0`、
`NSHighResolutionCapable=true`、`LSMinimumSystemVersion=13.0`、`LSMultipleInstancesProhibited=true`、
`NSCameraUsageDescription="Robotera 仿真实验室需要访问摄像头以实现实时手部追踪与灵巧手控制。"`。
`LSMultipleInstancesProhibited=true` 只禁止 LaunchServices 再开第二个 bundle 实例，**不**覆盖
`python -m src.desktop_app` 这类直接启动，所以真正的单实例保证由下面的 PID 接管负责。

### 4.2 防旧进程残留 + 防 WKWebView 缓存（2026-12-12 根治）

**症状**：重编 `.app` 后点验仍是旧界面（无「互动仿真台」、无 `#hand-camera-select`、旧文案）。
**根因**：14:12 启动的旧 `src.desktop_app` 一直占着 `127.0.0.1:8765` 与它自己的窗口，新 bundle 起来后
要么端口被占、要么 WKWebView 直接复用旧文档；同时 `GET /` 与 `/static/*` 之前没有缓存头，
`index.html` 里的资源 URL 也不带版本号，浏览器缓存层会把旧前端再端出来。

四道防线（都在本仓库内，无需手工清缓存）：

| 防线 | 位置 | 行为 |
|---|---|---|
| 启动器接管 | `scripts/app_launcher.c` → `terminate_stale_instance()` | 读 `<root>/logs/desktop_app.pid`，存活且非自身则 SIGTERM，轮询最多 1.5 s，仍未退出 SIGKILL |
| 进程内接管 | `src/desktop_app.py` → `terminate_stale_instances()` | PID 文件 + `lsof` 端口 LISTEN + `ps` 同项目 `python -m src.desktop_app` 三路合并，SIGTERM 等 3 s 再 SIGKILL；写完自己的 PID 才继续 |
| 响应头 | `src/app_server.py` → `_no_store_frontend` 中间件 | `/` 与 `/static/*` 强制 `Cache-Control: no-store, no-cache, must-revalidate, max-age=0` + `Pragma: no-cache` + `Expires: 0` |
| 版本号 | `src/app_server.py` → `new_asset_version()` / `versioned_assets()` | 每次 `create_app()` 生成唯一版本（`<epoch秒>-<进程内计数>`），把 `index.html` 的 `styles.css` / `app.js` 改写成 `?v=<版本>`；窗口 URL 另带 `?v=<时间戳>`；启动时还会 `clear_webkit_cache()`（pyobjc 清 `WKWebsiteDataStore` 的 disk/memory cache，失败只记日志） |

运维命令：

```bash
# 当前进程与端口（应为同一个 PID）
cat logs/desktop_app.pid; lsof -nP -iTCP:8765 -sTCP:LISTEN

# 缓存头与资源版本号实测（应看到 no-store 与 ?v=）
curl -sI http://127.0.0.1:8765/ | grep -i cache-control
curl -s http://127.0.0.1:8765/ | grep -o '/static/app.js?v=[^"]*'

# 只跑接管逻辑（不会建窗口），确认旧进程会被收掉
./.venv/bin/python -c "from src.desktop_app import terminate_stale_instances; print(terminate_stale_instances())"
```

单测覆盖：`tests/test_api.py`（no-store 头、`?v=` 注入、关键 DOM id、版本号每次变化）与
`tests/test_desktop_app.py`（PID 文件读写/垃圾内容、SIGTERM→SIGKILL 升级、端口与同项目 PID 合并、
自身与父进程链豁免、命令行匹配器正反例）。

**TCC 注意（重签名后首次启动）**：`.app` 是 adhoc 签名，`codesign --force --deep --sign -` 会改变代码标识，
macOS 会作废它此前拿到的「完全磁盘访问/桌面文件夹」授权。重签后**第一次**双击启动需要屏幕已解锁并在弹窗里
点「允许」（项目在 `~/Desktop` 下，`.venv` 的 `pyvenv.cfg` 与 site-packages 都属受保护目录）。若屏幕锁屏，
`python` 子进程会卡在 `TCCAccessRequest(kTCCServiceSystemPolicyAllPermissions)` 上、CPU 时间停在 0.02 s、
日志停在启动器最后一行 —— 这不是代码缺陷，解锁后再双击一次即可；也可在「系统设置 → 隐私与安全性 →
完全磁盘访问」里预先勾选该 `.app`。

桌面同步（iCloud `com.apple.fileprovider`）会在运行后重新给 bundle 贴 `com.apple.FinderInfo`，此时
`codesign --verify` 会报 `resource fork, Finder information, or similar detritus not allowed`。
处置：`xattr -dr com.apple.FinderInfo "Robotera 仿真实验室.app"` 后重新 `codesign --verify --deep --strict`
即可（不必重签，签名本身没坏）。

3D 子进程在 `.app` 环境下的稳定性处理（`AppState.launch_child`）：

* 解释器只用项目内 `.venv/bin/mjpython` 绝对路径，不依赖 `PATH`；
* `cwd` 固定为项目根目录，因此含中文与空格的路径无需转义；
* 独立会话 `start_new_session=True`、`stdin=DEVNULL`、输出重定向到 `logs/<kind>-<时间戳>-<pid>.log`，
  不阻塞 UI 线程，也不会把 bundle 里不存在的 fd 传下去；
* 关闭窗口时由 lifespan 钩子统一回收，测试后用 `pgrep -f mjpython` 确认无残留。

---

## 5. 测试与验收（每次改动后必跑）

```bash
./.venv/bin/python -m pip check                         # 期望 No broken requirements found. (exit 0)
./.venv/bin/python run_sim.py --verify                 # 期望 21/21 PASS
./.venv/bin/python -m pytest tests -q                  # 期望全绿（100 passed）
```

> 前端/后端改动还须跑一次真实浏览器 E2E（Playwright + 真实 uvicorn，89 项断言）：
> 复现步骤、实测数据与已知限制见 §12。

覆盖点（Stage 3 之后共 100 项）：三只手（XHAND 左/右、Shadow）输出维度与限位、DIP 耦合、平滑收敛、无摄像头降级、
演示视频检出率 ≥ 90%、5 款人形（`robotera_l7` `robotera_star1` `unitree_g1` `unitree_h1` `agibot_x2`）
重定向无 NaN、烧录产物齐全、`kinematic` 站立不倒（躯干高度 > 0.6 m）、`pd_control` 无 NaN、
全部 `/api/*`、`/ws/hand` 与 `/ws/sim`；站立保持稳定性、21 模型预设、中文关节裁剪、
8 条中文自然语言指令、摄像头枚举/权限/不唤醒 iPhone 回归；测试只写入 pytest 临时目录，
不会污染 `motions/`，也不会打开任何真实摄像头设备（`cv2.VideoCapture` 与 AVFoundation 均被 mock）。

> 注：pytest 若报告 `could not create cache path ... Operation not permitted`，只是 `.pytest_cache`
> 写权限问题，不影响结论；需要缓存时加 `-p no:cacheprovider` 或换可写目录运行。

---

## 6. 已知限制

1. **镜头为正面单目**：MediaPipe `pose_world_landmarks` 的深度轴不稳定，关节角因此由 `pose_landmarks`
   （图像平面）推算；横向位移来自图像髋中心折算。侧向（屏幕左右）闪身步可复现，**前后纵深位移不可得**
   （已固定为 0，避免错误猜测）。
2. **检测器热启动帧**：每个视频开头若干帧可能是错误骨架，`build_pose_track` 会按「肢体方向/长度与全片中位数
   偏差」剔除并插值（`interpolated_frames` 可见数量）。
3. **STAR1 为固定基座 + 视觉专用脚**：没有 `freejoint`，根节点位移自动禁用；地面对齐用最低脚面网格，
   其躯干基准高度因此与其它机型不同（属模型约定，不是错误）。
4. **`pd_control` 可能倒地**：自由浮动基座 + 纯 PD 位置跟踪没有平衡控制器，倒地属预期；演示请用 `kinematic`。
5. **XHAND1 Pro-U 无关节执行器**：手部回放/预览均以运动学方式驱动，不依赖 `ctrl`。
6. `motions/` 里当前只保留 2 个干净演示包（L7 / G1 的闪身步），测试生成的临时动作均在临时目录内。
7. **从 Finder / `open` 首次启动可能需要一次「文件访问」授权**：`.app` 由 launchd 拉起时，macOS 的隐私层会先
   拦截项目目录（`~/Desktop/Robotera/06_MuJoCo仿真`）内的文件读取，直到系统弹出「允许访问桌面文件夹」并在
   屏幕上点击「允许」。在**屏幕已解锁**的正常桌面会话里这就是一次点击；若用户远程/无人值守启动，进程会停在
   那个授权弹窗上等待。排查方法：`logs/desktop_app.log` 只有启动器的 `[launcher] starting ...` 行、没有
   `robotera.desktop` 的启动行，且 `sample <pid>` 停在 `dyld ... getCWD` 或 `NSAlert runModal`。
   授权后（或改在终端里直接 `./.venv/bin/python -m src.desktop_app`，终端继承的授权不受此限制）即可正常打开。
   这也是「必须在真实桌面上做人工点验」的唯一技术原因。
8. **摄像头偶发全黑**：同一台机器上 Studio Display / MacBook Pro 相机可能被其它应用占坑或受屏幕状态影响，
   探测阶段即判定「设备已打开但画面全黑」。此时 `POST /api/hand/start` 返回 `mode="error"` + 中文原因，
   界面显示横幅与「摄像头打开失败」角标，可一键切「模拟手势演示」；重试「开启跟随」通常即可恢复
   （详见 §12.7）。
9. **`.app` 为 adhoc 签名、未公证**：`codesign --verify --deep --strict` 通过，但 `spctl --assess`
   仍 `rejected`；本机构建与 Finder 双击运行不受影响，分发给他人才需要 Developer ID + 公证。

---

## 7. 互动仿真核心引擎（`src/sim_studio.py`）

`SimStudio` 是互动仿真台的唯一状态源：一个 `MjModel` + `MjData`、镜头、参数、动作轨迹。
所有 REST/WS 都改它，离屏渲染由后端唯一的 GL 线程负责（见 §9）。

### 7.1 四种控制模式（`control_mode`）

| 模式 | 行为 | 用途 |
| :--- | :--- | :--- |
| `standing_hold`（**默认**） | 按目标关节角运动学写入 + 锁住 `freejoint` 根节点直立/基准高度 + `mj_forward` | 任何模型加载后都站得住，预设动作/滑块即时生效 |
| `pd_servo` | 由站立姿态出发，按 `kp`/`kd` 计算伺服指令写 `ctrl`（位置执行器直接写目标，力矩执行器算 `kp·(q*-q)-kd·qd`）后 `mj_step` | 观察 PD 跟踪效果；自由基座仍可能倒地（属预期） |
| `free_physics` | 无控制力纯 `mj_step` | 重力/失重环境切换的真实掉落观感 |
| `paused` | 不步进，仅在拖动滑块/视角时 `mj_forward` | 静态检查姿态 |

站立保持的关键实现：

* 加载后先 `mj_resetDataKeyframe(0)`（无 keyframe 则 `mj_resetData` + 直立四元数），
  再用 **真实网格顶点** 求最低点把脚面落到 z=0（`_lowest_surface_z`，l7 约 2 ms/次）。
* 弯膝类动作（深蹲/趴下/踏步）不能靠手写常量压高度：`_build_ground_profile()` 在动作开始时
  采样 21 个相位，记录「让最低点贴地所需的基座高度」，运行时线性插值（误差 ≤ 4 mm）并按
  `model_id+action_id` 缓存；重播同一动作 0 ms 额外开销。
* 每帧仍保留 `_lift_out_of_floor()` 接触兜底（穿透 > 2 mm 立即上抬），保证不穿模。
* 实测：`robotera_l7` 默认站立保持步进 100 步，`base_z = 0.9145 m`，标准差 `0.0`，`fell=False`。

### 7.2 物理参数（实时写 `model.opt.gravity[2]`）

| 参数 | 范围 | 默认 | 说明 |
| :--- | :--- | :--- | :--- |
| `gravity_preset` | `earth` / `moon` / `mars` / `zero_g` / `custom` | `earth` | `-9.81 / -1.62 / -3.72 / 0.0` |
| `speed` | 0.25 – 2.0 | 1.0 | 时间倍速 |
| `kp` | 10 – 400 | 120 | PD 刚度 |
| `kd` | 0.5 – 40 | 8 | PD 阻尼 |

### 7.3 中文关节分组

`get_joint_groups()` 遍历 `model.njnt` 的 `hinge`/`slide` 关节（跳过未命名关节），按
`src/joint_semantics.py` 解析出的语义自适应归入 `head / left_arm / right_arm / waist /
left_leg / right_leg / hand / other`，每个关节返回
`name / label_zh / group / min / max / value / deg / default / role / side / finger / actuated`。
`jnt_range` 未限制时给 `±3.14`（移动关节 `±1.0`）；`set_joints()` 一律按 `jnt_range` 裁剪。

命名风格覆盖：`left_shoulder_pitch_joint`(L7/G1/H1/X2)、`left_arm_yaw_joint`(L7/STAR1)、
`Left_Shoulder_Pitch`(Booster)、`left-hip-pitch`(Cassie)、`left/elbow`(ALOHA)、`joint1..7`(Franka)、
`FL_thigh_joint`(Go2)、`LF_HFE`(ANYmal)、`fl_hx`(Spot)、`right_hand_index_mcp1_joint`(XHAND)、
`if_mcp`(LEAP)、`ffj0`(Allegro)、`rh_FFJ3`(Shadow)。

### 7.4 预设动作（按机型自动切换）

| `robot_type` | 预设 |
| :--- | :--- |
| `humanoid` | `stand` `wave` `hands_up` `march` `squat` `twist` `reset` |
| `hand` | `open_hand` `fist` `peace` `ok_sign` `wave_fingers` `reset` |
| `quadruped` | `stand` `crouch` `sway` `trot` `reset` |
| `arm_drone` | `reset` `arm_wave` `hover` |

预设用「语义角色 + 该关节可动方向」生成正弦/关键帧轨迹（`_put()` 会按 `jnt_range` 裁剪），
因此同一份 `wave` 在 L7/G1/H1/STAR1/X2 上都能正确抬臂。**方向符号是启发式的**：取
`jnt_range` 中点较大的一侧为“可用转向”，对同族机型一致，但不是严格解剖学标定（见 §11）。

### 7.5 动作库回放

`play_motion(motion_id, speed, loop)` 直接读 `motions/<id>/trajectory.npz`；模型不匹配时
自动加载该动作对应模型（`auto_load_model=True`），`nq` 不一致则报中文错误。
`available_motions()` 返回动作库列表并标注 `matches_current`。

### 7.6 相机与实时流

`set_camera(azimuth/elevation/distance_scale/pan/delta_azimuth/delta_elevation/delta_zoom/reset)`；
默认视角按机型给：人形 `az=210,el=-8,dist=2.9`，灵巧手 `170/-32/2.0`，四足 `205/-14/2.7`，
机械臂 `200/-12/2.4`；`azimuth` 归一化到 `[0,360)`。
取景框只在模型加载时算一次（`_movable_bounds()` 只用**有关节的刚体**，避免焊接底座/桌面把
镜头拉远），因此深蹲、跳跃不会出现画面忽远忽近。

---

## 8. 双轨自然语言指挥台（`src/nl_controller.py`）

### 8.1 Track 1：本地中文引擎（默认，零 Key）

* 按 `然后 / 接着 / 并且 / 之后 / 再 / 并 / ，/ ；` 切分多步指令，每段内按词出现位置排序执行
  （所以「让 L7 站稳向我挥右手」= 切模型 → 站稳 → 挥右手）。
* 支持：切模型、预设动作、局部关节微调、物理参数、控制模式、动作库回放。
* 手势指令作用在人形上时**自动打开对应灵巧手**（「把右手张开」→ XHAND 右手 + `open_hand`）；
  机型和动作不匹配时给明确建议（「趴下」→ 提示先切 Go2）。
* 返回：`reply`（通俗中文）、`actions`（执行清单）、`params_changed`、`mode="local"`、`steps`。

### 8.2 Track 2：可选大模型增强

* 配置优先级：`$HOME/.config/robotera-mujoco-studio/llm_config.json`（`0600`，目录 `0700`）
  → `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`。**Key 永不写入项目目录，也永不通过 HTTP 返回**，
  `GET /api/nl/config` 只给 `configured / masked_key / provider / base_url / model / use_llm`。
* 调用标准 `/chat/completions`（`urllib.request`，timeout 15 s，无新增依赖），要求严格 JSON：
  `{reply, model_id, control_mode, params, steps:[{action,duration,joints}]}`；结果经
  `jnt_range` 裁剪后执行。任何失败（网络/HTTP/JSON/未知模型）自动降级 Track 1 并标
  `mode="local_fallback"` + 中文 `warning`。

---

## 9. 摄像头权限与设备选型（macOS）

### 9.1 四个已修复的真机 Bug

1. `MediaPipeHandDetector.draw` 用了 `self._hands.HAND_CONNECTIONS`（`Hands` 实例没有此属性），
   真机一检测到手就 `AttributeError`，线程静默死亡而 `running` 仍是 `True`。现改为模块级
   `solutions.hands.HAND_CONNECTIONS`，并在 `_loop()` 外层捕获所有异常 →
   `mode="error"` + `running=False` + 中文原因，绝不假装还在跟随。
2. 盲扫 `cv2.VideoCapture(0/1/2)` 会唤醒 iPhone 连续互通相机。现在**先**通过
   `AVFoundation`（`objc.loadBundle`，无需新增依赖）纯元数据枚举
   `localizedName/modelID/uniqueID/deviceType`，再决定打开哪个设备号。
3. 权限弹窗必须在主线程请求（`requestAccessForMediaType:completionHandler:` +
   `NSRunLoop` 自旋），否则 OpenCV 会打印 `can not spin main run loop from other thread`。
   `src/desktop_app.py::prepare_camera_permission()` 在 `webview.start()` 之前完成授权，
   随后设置 `OPENCV_AVFOUNDATION_SKIP_AUTH=1`，采集线程不再二次请求。
4. 探测预热不足：`probe_cameras()` 原来 10 ms 内连读 6 帧就下结论，把「刚上电、自动曝光还没完成」
   的全黑首帧当成故障（同一台 MacBook 相机 luma 在 0.52 / 96.63 / 0.0 之间跳变）。
   现在默认 `warmup=20`、帧间 `sleep(0.05)`、并以 **`warmup_budget=1.0` 秒**硬上限兜住
   阻塞式 `read()`；拿到 `luma >= MIN_LUMA` 立即返回，真机探测耗时 23.1 s → 2.5 s，
   回归测试见 `tests/test_hand_camera.py::test_probe_waits_for_slow_first_frame` 等 3 条。

### 9.2 设备分类与选型规则

| 分类 | 判定 | 自动选型 |
| :--- | :--- | :--- |
| `builtin` | `AVCaptureDeviceTypeBuiltInWideAngleCamera` + 名称含 MacBook/FaceTime/内置，且非 UVC | ✅ 首选 |
| `external` | 非内置、非连续互通（如 `UVC Camera`、`Studio Display`） | ✅ 内置不可用时 |
| `continuity` | `ContinuityCamera`/`DeskViewCamera`，或 `modelID/localizedName` 含 `iPhone/iPad/Continuity/桌上视角` | ❌ 仅手动 `camera_index` |

* 设备 `index` = AVFoundation `devicesWithMediaType:` 的顺序（与 OpenCV 的 AVFoundation 后端一致）；
  过滤后索引不重排，前端下拉框直接用该值即可。
* `_open_camera()` 还有最后一道保险：即使设备顺序在两次枚举间变化，只要目标被识别为
  `continuity` 且用户未显式指定，直接拒绝打开。
* 探测顺序 = 内置 → 外接，每台设备最多等 `warmup_budget=1.0 s` 出图；外接 UVC（Studio Display）
  常常比内置晚一两帧才出图，`probe_cameras()` 会一直读到有效帧或预算耗尽为止。
* 权限为 `not_determined` 时**不打开任何设备**（否则 OpenCV 会在子线程请求权限），
  而是返回中文提示 + `POST /api/system/request_camera`（主线程弹窗）/
  `POST /api/system/open_camera_privacy`（跳系统设置）两条修复路径。
* 浏览器 / 无 TCC 环境兜底：`POST /api/hand/push_frame` 接收前端 `getUserMedia` 的
  base64 帧，MediaPipe 照常跑，帧标注为 `source="browser"`（不冒充本地摄像头）。

### 9.3 排障顺序

1. `GET /api/hand/cameras` 看 `cameras[].kind` 与 `auth.label_zh`。
2. `auth.status=2(denied)` → `POST /api/system/open_camera_privacy` 打开
   系统设置 → 隐私与安全性 → 摄像头，勾选 `Robotera 仿真实验室`。
3. `status=0(not_determined)` → 在 `.app` 窗口内触发 `POST /api/system/request_camera`
   （必须是主线程，服务进程内调用会明确返回“必须在主线程请求”）。
4. 想用 iPhone 相机：下拉框选它（`camera_index` 显式传入），系统会弹一次连续互通确认。

---

## 10. Stage 1 接口契约（供前端对接）

### 10.1 互动仿真台

| 方法 | 路径 | 关键入参 | 返回要点 |
| :--- | :--- | :--- | :--- |
| GET | `/api/sim/state` | – | `model_id/model_name/robot_type/control_mode/params/presets/joint_groups/joints/motions/camera/metrics` |
| POST | `/api/sim/load` | `{model_id, control_mode?}` | 切换模型，默认进入 `standing_hold`；未知模型 404，缺文件 409 |
| POST | `/api/sim/mode` | `{control_mode}` | `standing_hold/pd_servo/free_physics/paused`，非法 400 |
| POST | `/api/sim/params` | `{gravity_preset?,gravity_z?,speed?,kp?,kd?}` | 裁剪后的 `params` |
| POST | `/api/sim/action` | `{action_id?,motion_id?,loop?,duration?,speed?}` | `active_action`；未知动作 400，动作缺失 404/409 |
| POST | `/api/sim/joints` | `{joints:{name:value}}` 或 `{group,delta}` / `{role,delta,side?}` | `applied`（已按 `jnt_range` 裁剪） |
| POST | `/api/sim/camera` | `{azimuth?,elevation?,distance_scale?,pan?,delta_*?,reset?}` | `camera` |
| POST | `/api/sim/launch_3d` | `{model_id?}` | 独立 `mjpython` 窗口 `pid/log` |
| WS | `/ws/sim` | 上行 JSON：`camera/action/params/mode/joints/load/nl` | 下行 `sim_frame`（约 16 FPS，见下） |

`/ws/sim` 下行帧字段：

```json
{"type":"sim_frame","t":1740000000.0,"frame_jpeg":"<base64>","model_id":"robotera_l7",
 "model_name":"星动纪元 L7 (29-DoF 人形)","robot_type":"humanoid","control_mode":"standing_hold",
 "params":{"gravity_preset":"earth","gravity_z":-9.81,"speed":1.0,"kp":120.0,"kd":8.0},
 "active_action":{"kind":"preset","action_id":"wave","label":"挥手打招呼","progress":0.42},
 "base_z":0.9145,"fell":false,"finite":true,"camera":{"azimuth":210.0,"elevation":-8.0,
 "distance_scale":2.9,"pan":[0,0]},"steps":312,"joint_values":{"left_hip_pitch_joint":0.0}}
```

### 10.2 手部 / 摄像头

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| GET | `/api/hand/cameras` | `cameras[]{index,name,kind,is_builtin,is_continuity,auto_selectable}` + `auth` + `auto_candidates` |
| POST | `/api/hand/start` | `{mode:"auto"\|"camera"\|"simulated", model_id?, camera_index?, smoothing?}`；`camera` 失败时 `ok=false` + `detail` |
| POST | `/api/hand/push_frame` | `{image:"data:image/jpeg;base64,..."}` → `source="browser"` |
| POST | `/api/system/request_camera` | 主线程触发系统授权（限原生进程） |
| POST | `/api/system/open_camera_privacy` | 打开系统设置摄像头页 |
| WS | `/ws/hand` | `gesture_jpeg`（摄像头真实画面带 21 点骨架 / SIMULATED / BROWSER）+ `hand_jpeg` + `state.joints` |

### 10.3 自然语言

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| GET | `/api/nl/config` | `configured/masked_key/provider/base_url/model/use_llm/source`（无明文 Key） |
| POST | `/api/nl/config` | `{provider?,base_url?,model?,api_key?,use_llm?,clear_key?}` → 写 `~/.config/.../llm_config.json`（0600） |
| POST | `/api/nl/command` | `{text, use_llm?}` → `reply/actions/params_changed/mode/steps/model_id` + `state` |
| GET | `/api/nl/suggestions` | 随当前机型变化的推荐指令 |

---

## 11. Stage 1 验收数据（2026-12 实测）

```bash
./.venv/bin/python run_sim.py --verify          # 21/21 通过, 0 失败
./.venv/bin/python -m pytest tests -q           # 97 passed
```

| 项 | 结果 |
| :--- | :--- |
| `robotera_l7` 站立保持 100 步 | `base_z` 0.9145 m、标准差 0.0、`fell=False`、`finite=True`、脚面最低点 0.0000 m |
| 21 个模型逐个加载 + 全部预设 | 无 NaN/Inf；四足 `crouch` 基座 0.289→0.149 m（脚不穿地） |
| 深蹲全过程基座 | 0.917 → 0.635 m，脚面误差 −2 mm…+4 mm（21 相位插值） |
| 真机摄像头（Studio Display / MacBook） | `mode="camera"`、`camera_ok=True`、14 KB 真实画面 + 骨架；日志无 `not authorized` / `main run loop` |
| iPhone 连续互通相机 | 自动选型从未打开（单测断言 `VideoCapture` 收到的索引集合不含 2） |
| `/ws/sim` | 6 帧连续、单帧 JPEG ≈ 32 KB、上行 `params` 指令下一帧生效（`mars`） |
| 中文指令 8 条 | 全部 `mode="local"` 执行并改变模型/参数/动作 |

Stage 1 已知限制（留给 Stage 2 及后续）：

1. 预设动作的关节方向符号是启发式（取 `jnt_range` 中位较大一侧），同族机型一致但非严格解剖标定；
   精细动作请用动作库回放或关节滑块。
2. 站立保持是运动学锁定（脚贴地靠几何采样），不是平衡控制器；`pd_servo` / `free_physics`
   下自由基座仍会倒地（属预期，用于观察真实物理）。
3. 地面高度采样对网格多的机型有一次性开销（X2 最长约 0.4 s，之后走缓存）。
4. 大模型增强需要用户自备 Key；未配置时 100% 走本地引擎。

---

## 12. Stage 3 全链路 E2E 终验记录（2026-12-12）

### 12.1 环境与复现方式

真实 uvicorn 后端（随机空闲端口）+ Playwright 无头 Chromium（`chromium_headless_shell-1255`），
视口 1440×900 与 1024×700 各跑一遍。**测完必须停掉后端并确认端口关闭、无残留进程。**

```bash
cd "$HOME/Desktop/Robotera/06_MuJoCo仿真"

# 1) 起真实后端（随机空闲端口，打印 PORT）
./.venv/bin/python - <<'PY'
import os, socket, sys
sys.path.insert(0, os.getcwd())
import uvicorn
from src.app_server import create_app
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
print("PORT=%d" % port, flush=True)
uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning", access_log=False)
PY

# 2) 浏览器实测（脚本随仓库交付；截图/报告默认写入 logs/）
python scripts/e2e_browser.py "http://127.0.0.1:<PORT>"
```

> `scripts/e2e_browser.py` 需要「已安装 playwright 的 python」（本机为 `~/miniforge3/bin/python`）；
> 项目 `.venv` 故意不装 playwright，以免污染运行环境。脚本会自动在
> `~/Library/Caches/ms-playwright/` 下找 headless shell，不写死任何用户路径。

E2E 脚本用 `add_init_script` 包一层 `WebSocket`，直接采集 `/ws/sim` 帧里的
`base_z / fell / finite / model_id` 与 `/ws/hand` 的 `status`，因此判定用的是**真实推流数据**，
不是界面文本的间接推断。报告：`logs/e2e_report.json`；截图：`logs/e2e_*.png`。

### 12.2 实测结果：89/89 项通过，零报错

| 检查项 | 实测数据 |
| :--- | :--- |
| 默认首屏 | `activeView=studio`；`robotera_l7` 自动载入，HUD `模式 站立保持`，`standing_hold` 段按钮高亮 |
| 3D 画面 | `#sim-frame` 640×480 真实渲染（`naturalWidth>0`），`WS /ws/sim` 连续 21+ 帧、单帧 JPEG 数十 KB、12 FPS |
| 遥测 | 界面 `躯干高度 0.91 m` + `稳态直立`；WS 帧 `base_z=0.9145`、`fell=false`、`finite=true` |
| 布局 | 1440×900：`scrollWidth=1440=clientWidth`；1024×700：`scrollWidth=1024=clientWidth`，越界元素 0 个；1024 下 3D 视窗 628×322、导航右边界 711 < 1024 |
| 零报错 | `console error = 0`、`pageerror = 0`、`requestfailed = 0`（跨四个视图全程统计） |
| 视窗交互 | 拖拽 `210°/-8°` → `266°/10°`；滚轮 `距离 2.90 → 3.13`；双击与「重置视角」都回到 `210°/-8°/2.90` |
| 跨机型预设 | L7 7/7、XHAND1 Pro-U 右手 6/6、Go2 5/5、Panda 3/3：按钮 `is-active` + HUD 动作名 + 后端 `active_action.action_id` 三者一致 |
| 物理参数 | 月球 `-1.62`、失重 `0.00`、地球 `-9.81`；倍速 `0.5`、`Kp 200`、`Kd 15` 全部写回 `/api/sim/state`，界面数值同步 |
| 中文关节 | 5 组（左臂 7 / 右臂 7 / 腰部躯干 3 / 左腿 6 / 右腿 6）；真实鼠标拖动「左肩 · 前后」`0 → 0.7812 rad`，后端 29 关节同步；「复位当前部位」归 0 |
| 自然语言 6 条 | 全部 `mode=local` 执行成功，见 12.3 明细 |
| 模型库联动 | 21 张卡片；搜索 `Go2` 命中 1 张；「进入互动仿真台」→ 后端 `unitree_go2` + `standing_hold` |
| 动作库联动 | 2 个动作；「仿真台播放」→ 切回仿真台、`active_action.kind=motion`、`闪身步演示_robotera_l7` 循环播放 |
| 摄像头 | 下拉列出 MacBook Pro（内置）/ Studio Display（外接），iPhone 连续互通出现时标注「仅手动」；默认「自动选择内置摄像头」不选中、不探测 iPhone；探测预热 ≤1 s，开启跟随 `camera_index=1`、`camera_ok=true`、640px 真实画面、20 帧、`31–35 FPS`、角标 `摄像头 · 真实画面` + `模式 摄像头`，权限 `已授权` |
| 模拟手势降级 | 「模拟手势演示」14 帧、`detected=14`、20 轴遥测，角标 `模拟手势 · 合成骨架` 与 `模式 模拟手势` 自洽（不存在 `SIMULATED` 却标「模式 摄像头」） |
| 独立 3D 窗口 | `POST /api/sim/launch_3d` 返回 `pid`，`/api/health.children` 显示该进程 `alive=true`，验证后立即 `SIGTERM` 回收 |
| 收尾 | 后端停止后端口关闭、无 `mjpython` / `app_server` 残留；`motions/` 与 `$HOME/Desktop/Robotera` 根目录无新增文件 |

### 12.3 自然语言 6 条实测明细

| 指令 | 前端回复（节选） | 后端结果 |
| :--- | :--- | :--- |
| 让 L7 站稳向我挥右手 | 当前已是「星动纪元 L7」；执行「立正站稳」；执行「挥手打招呼」 | `action=wave`，`robotera_l7` |
| 切换到月球重力并做深蹲 | 重力切换为「月球重力」(-1.62 m/s²)；执行「深蹲」 | `gravity_preset=moon`，`action=squat` |
| 放慢到 0.5 倍速播放闪身步 | 速度设为 0.5 倍；正在以 0.5 倍速播放动作「闪身步演示」（2984 帧 / 6.0s） | `speed=0.5`，`action=闪身步演示_robotera_l7`（`kind=motion`） |
| 把右手张开再慢慢握拳 | 执行「张开五指」；执行「握拳」 | 自动切 `robotera_xhand_right`，`action=fist` |
| 切到宇树 G1 并踏步 | 已切换到「宇树 Unitree G1」（站立保持）；执行「原地踏步」 | `model=unitree_g1`，`action=march` |
| 恢复默认站立 | 已恢复默认站立姿态 | `action=reset`（按设计只复位姿态，不改重力/倍速） |

### 12.4 本轮 E2E 发现并修复的缺陷（后端崩溃）

* **现象**：快速连续切换机型 + 预设动作时，后端进程**静默 SIGSEGV**（`EXC_BAD_ACCESS`，
  崩溃栈 `mj_transmission ← mj_fwdPosition ← mj_forwardSkip`，GL 线程），前端随后全部
  `ERR_CONNECTION_REFUSED`。
* **根因**：`AppState._gl_loop` 的 `sim` 分支在**锁外**读取 `studio.model` 并创建
  `OffscreenRenderer`，之后才进锁 `advance()` 再 `render_rgb(sim_renderer)`。
  `SimStudio.load_model()` 在同一把 `RLock` 内整体替换 `self.model/self.data`，
  于是出现「旧模型的渲染器 + 新模型的 qpos」组合，`OffscreenRenderer.render()` 内部
  `mj_forward(旧 model, 新 data)` 越界 → 崩溃。
* **修复**：
  1. `src/app_server.py`：把「渲染器（重）创建 + `advance()` + `render_rgb()`」收进同一个
     `with studio.lock` 临界区，渲染器按 `id(studio.model)` 作废重建；hand 分支同样按
     `id(ret.layout.model)` 而非 `nq` 判定（不同布局可能 nq 相同但网格不同）。
  2. `src/sim_studio.py`：`render_rgb()` 增加同源校验——传入的渲染器若不属于当前
     `self.model` 一律丢弃并重建，杜绝任何调用方误用旧渲染器。
* **复测**：修复后连续 3 轮完整 E2E（含 4 次跨机型切换 + 21 次预设点击）后端零崩溃，
  每条 NL 指令的后端状态回读一致，确认 NL 引擎与 REST 共用同一个 `SimStudio` 实例。

### 12.4.1 第二轮修复：摄像头探测预热不足（`probe_cameras`）

* **现象**：同一台机器连续三次探测，MacBook 内置相机 `mean_luma` 在 `0.52 → 96.63 → 0.0`
  之间跳变，前端时而「摄像头跟随中」、时而「摄像头未能开启」。
* **根因**：`probe_cameras()` 默认 `warmup=6` 且循环内**无间隔**，10 ms 内读完 6 帧；
  传感器刚上电时的首帧空白 / 自动曝光未完成阶段被当成「画面全黑」，健康设备被判故障。
* **修复**（`src/hand_tracker.py`）：
  * 默认 `warmup=20`、`warmup_interval=0.05`，并新增 **`warmup_budget=1.0`（秒）硬上限**：
    未拿到 `luma >= MIN_LUMA` 的帧时每次 `time.sleep(0.05)` 再读，一旦出图立刻 `break`，
    正常路径零额外开销；预算同时兜住「`read()` 本身阻塞约 1 s」的设备，避免探测被拖长。
  * 真机实测（2 个设备：MacBook Pro 内置 + Studio Display 外接）：
    探测耗时从 **23.1 s → 2.5 s**（每台设备上限 ≈ 一次阻塞读 + 1 s 预算），
    外接相机稳定判为 `usable=true`（`mean_luma≈3.6`），随后 `select_camera_index()` 直接选中它，
    `HandTracker.start("camera")` 2.5 s 内累计 69 帧、`camera_ok=true`。
  * 新增 3 条回归测试：`test_probe_waits_for_slow_first_frame`（前 3 帧全黑、第 4 帧出图必须判可用）、
    `test_probe_budget_caps_a_dead_device`（全黑设备只重试 1 次即停）、
    `test_probe_never_opens_continuity_by_default`（默认集合不含 iPhone 连续互通）。
* **附带修复**：首屏 `/api/models` 返回前，模型下拉框原本显示空白占位约 2 s；
  现在先用 `/api/sim/state` 已知的当前模型占位（`web/app.js`），空白窗口从 ~1.9 s 降到 ~0.1 s，
  并避免把 `<select>` 设成不存在的选项（`selectedIndex=-1`）。

### 12.5 `.app` 包校验与桌面服务冒烟

```bash
plutil -lint "Robotera 仿真实验室.app/Contents/Info.plist"      # OK（18 项，含 NSCameraUsageDescription）
xattr -cr "Robotera 仿真实验室.app"                              # 清掉 com.apple.FinderInfo / provenance
codesign --force --deep --sign - "Robotera 仿真实验室.app"       # adhoc 重签
codesign --verify --deep --strict --verbose=2 "Robotera 仿真实验室.app"   # exit 0
```

* 未清 xattr 时 `codesign --verify --deep --strict` 报
  `resource fork, Finder information, or similar detritus not allowed`（`com.apple.FinderInfo`），
  清理后通过（`valid on disk` / `satisfies its Designated Requirement`）。
* `spctl --assess --type execute` 仍 `rejected`：adhoc 未公证，属预期，本机构建与 Finder 双击不受影响。
* 启动器 `Contents/MacOS/RoboteraMuJoCoStudio` 为 `arm64 + x86_64` universal，与
  `scripts/app_launcher.c`（03:01 构建，源码未变）一致，本轮无需重编。
* `DesktopServer` 冒烟（`find_free_port` + `start()` + `wait_for_health` + `stop()`）：
  端口 54312，**1.0 s** 健康检查通过（`model_count=21`），随后 `/api/sim/state` 返回
  `robotera_l7 / standing_hold / base_z 0.9145 / 7 预设 / 29 关节`，
  `/api/hand/cameras` 列出 `MacBook Pro相机(builtin)`、`Studio Display摄像头(external)`，
  `auto_candidates=[0,1]`（不含任何连续互通设备）；`stop()` 后端口立即关闭，
  无 `mjpython`、无 `app_server` 残留，`motions/` 与根目录未被污染。

### 12.6 终验闸门（代码定稿后执行）

```bash
./.venv/bin/python -m pip check          # No broken requirements found.  exit=0
./.venv/bin/python run_sim.py --verify   # 21/21 通过, 0 失败
./.venv/bin/python -m pytest tests -q    # 100 passed
```

### 12.7 Stage 3 已知限制

1. **摄像头偶发全黑**：Studio Display / MacBook Pro 相机可能被其它应用占坑或受屏幕状态影响，
   探测到「设备已打开但画面全黑」。此时界面严格显示原因（横幅 + `摄像头打开失败` 角标）并
   可一键切「模拟手势演示」，**不会**出现 `SIMULATED` 却标「模式 摄像头」；重试「开启跟随」即可恢复。
2. **21 关键点需要真人手入镜**：自动化验收时镜头前无手，`detected=0`，只验证「真实画面 + 诚实状态」；
   21 点管线用「模拟手势演示」验证（`detected=14`、20 轴遥测、合成骨架角标）。
3. **独立 MuJoCo 窗口**：E2E 只验证「可拉起并存活」（随后回收）；窗口画面本身仍需真实桌面人工点验，
   锁屏状态下会停在 macOS 的 TCC 授权弹窗（见 §6 第 7 条）。
4. **预设方向符号为启发式**（§11 限制 1 未变）；`pd_servo` / `free_physics` 下自由基座仍会倒地。
5. 「恢复默认站立」按设计只复位姿态与动作，**不会**把重力/倍速/Kp/Kd 恢复默认（`tests/test_sim_studio.py::test_nl_reset` 锁定该语义）。

---

## 13. Stage A & Stage B 升级：并发防裂脑 + 自由关键帧 + 3D 动作重烧 + 3D 手部 One-Euro / 镜像

### 13.1 `dex-retargeting 0.5.0` 兼容性 dry-run 实测结论

* 实测命令：`./.venv/bin/python -m pip install --dry-run dex-retargeting==0.5.0`。
* 实测结果：`dex-retargeting 0.5.0` 强依赖 `numpy>=2.0.0`（解析为 `numpy-2.5.5-cp312-cp312-macosx_14_0_arm64.whl`）及 `pin>=3.3.1` / `libpinocchio==4.1.0`，而 `.venv` 锁定的 `mediapipe==0.10.21` 要求 `numpy<2`（当前 `numpy==1.26.4`）。
* 决策：**严禁安装 `dex-retargeting`**，手部重定向继续保持纯 NumPy 3D 手腕正交局部坐标系 + One-Euro 自适应滤波实现。

### 13.2 核心修复与增强

1. **并发防裂脑 & 自由关键帧（Stage A）**：
   * `src/app_server.py`：`AppState._init_lock`（`RLock`）串行化 `ensure_studio()` / `ensure_nl()` / `ensure_retargeter()` / `ensure_tracker()`，并由 `studio_getter` 保证 NL 引擎与 REST/WebSocket 永远驱动同一个 `SimStudio`。
   * `src/sim_studio.py` + `src/nl_controller.py`：新增 `play_keyframes()`（余弦缓动插值 + `jnt_range` 限幅）支持大模型编排自由关键帧序列；NL 执行后可正确抢占回放中的动作库（置 `studio.motion = None`）。
   * `src/synthetic_person.py` + `src/video_retarget.py`：3D 姿态解算重烧 `motions/闪身步演示_robotera_l7` 与 `unitree_g1`（`闪身步演示_robotera_l7` 根节点横向位移跨度 `y_span=0.4916 m`，`left_hip_pitch_joint` 摆幅 `0.8120 rad`，`left_knee_joint` 摆幅 `0.8459 rad`，`right_hip_pitch_joint` `0.9461 rad`，`right_knee_joint` `0.9635 rad`）。
2. **3D 手部局部坐标 + One-Euro 滤波 + 镜像 + PyObjC Block 修复（Stage B）**：
   * `src/common.py`：新增 `OneEuroFilter`（`min_cutoff` / `beta` / `d_cutoff` 自适应截止频率）、`HAND_FILTER_PRESETS = {"smooth": (0.8, 0.02), "balanced": (1.4, 0.06), "fast": (2.6, 0.15)}`；`HandRetargetConfig` 新增 `filter_preset: str = "balanced"` 与 `mirror: bool = True`。
   * `src/hand_retarget.py`：引入基于 `multi_hand_world_landmarks` 的手腕正交局部坐标系 `hand_frame(world, side) -> (across, along_palm, normal)`，统一 5 指 MCP/PIP/DIP 3D 骨骼夹角、掌平面投影外展角 `mcp0` 及 3D 拇指 CMC/MCP/IP 对掌角与比例（整手 3D 坐标放大 2 倍后关节角最大误差 `< 0.05 rad`）；原固定 EMA 替换为按关节轴独立的 `OneEuroFilter`（同时保留 `smoothing` 字段兼容缩放）。
   * `src/hand_tracker.py`：`TrackerConfig` 与 `MediaPipeHandDetector` 默认提升为 `model_complexity=1`、`min_detection_confidence=0.6`、`min_tracking_confidence=0.6`、`mirror=True`；`mirror=True` 时先 `cv2.flip(bgr, 1)` 再送入 MediaPipe 检测与绘制，并将镜像反转的 `handedness`（`"Left"` ↔ `"Right"`）还原；`load_avfoundation()` 注册 `AVCaptureDevice.requestAccessForMediaType:completionHandler:` 的第 3 参数 block 签名，消除 PyObjC `TypeError: Argument 3 is a block, but no signature available`；保持不盲扫 iPhone 连续互通相机。
   * `src/app_server.py` & `web/`：`GET /api/hand/status`、`POST /api/hand/start`、`POST /api/hand/config` 支持 `mirror` 与 `filter_preset` 读写与实时生效；前端「摄像头手部模仿」控制条新增滤波手感分段按钮 `#hand-filter-preset`（顺滑 / 平衡 / 疾速）与镜像预览开关 `#hand-mirror`。

### 13.3 量化验收数据（Stage B 收口实测）

* `./.venv/bin/python -m pip check`：`No broken requirements found.`（exit 0）。
* `./.venv/bin/python run_sim.py --verify`：21/21 PASS，0 失败。
* `./.venv/bin/python -m pytest tests -q -p no:cacheprovider`：137 passed（含 8 线程并发防裂脑、NL 抢占闪身步 + 手臂关节/像素量化、Mock LLM 自由关键帧插值、闪身步位移/腿部摆幅、手部 3D 2x 缩放不变性、One-Euro 稳态与阶跃、镜像翻转与 `handedness` 还原、PyObjC block 签名元数据检查）。
* 3 张 3D 对比截图（`logs/compare_l7_stand.png` / `logs/compare_l7_wave.png` / `logs/compare_l7_sidestep_peak.png`）：已人工视觉核查，站立 vs 挥手平均像素差 `2.62`，闪身步峰值帧（`t=4.40 s, y_delta=0.273 m`）vs 站立平均像素差 `20.25`。
* 无头 Chromium（Playwright）复测：确认 `web/` 零 console error / pageerror / 请求失败，NL 可抢占 `闪身步演示_robotera_l7` 切回 `wave`，`#hand-filter-preset` 与 `#hand-mirror` 双向联动并可驱动模拟手势推流。

---

## 14. 工程级分层重构、路线 A/B 全闭环实测与 GitHub 开源就绪体检（Stage 1–3）

### 14.1 新目录入口与分层对照（Stage 1）

原 `src/` 与根目录构建脚本已统一收口至工程化分层包：

| 职责 | 新入口 / 模块路径 | 说明 |
| :--- | :--- | :--- |
| 原生桌面窗口 | `./.venv/bin/python -m app.desktop_app` | 单实例接管 `8765` + `WKWebsiteDataStore` 清缓存 + `pywebview` |
| 原生 `.app` 构建 | `./.venv/bin/python scripts/build_app.py` | 编译 `app/app_launcher.c`（`arm64 + x86_64`）、图标打包、`xattr -cr`、`codesign` |
| FastAPI + WS 后端 | `./.venv/bin/python -m uvicorn studio.api.server:app --port 8800` | 聚合 6 组路由（`sim` / `hand` / `motion` / `nl` / `arena` / `policy`） |
| 21 模型批量校验 | `./.venv/bin/python scripts/verify_all.py` | 21 个 URDF/MJCF 模型 100 步 `mj_step` 有限性校验（与 `run_sim.py --verify` 等价） |
| 资产清单与拉取指引 | `./.venv/bin/python scripts/fetch_assets.py` | 检查 21 模型磁盘就绪状态与 7 个上游仓库指引 |
| 路线 A（IK & PK & 抓方块） | `studio/retarget/{ik_solver,smplx_importer}.py`、`studio/sim/arena.py`、`studio/teleop/grasp_scene.py` | Mink/DLS 微分 IK 烧录、2–4 机同屏 PK 与 MP4 导出、XHAND 桌面抓方块物理互动 |
| 路线 B（真物理 Sim2Sim） | `studio/policy/runner.py`、`policies/xbot_l_walk_v1/` | ONNX Runtime 在 `gravity=-9.81` + 地面接触下 100 Hz 无托举闭环与外力抗摔测试 |
| 云端训练/提姿 | `cloud/01_GVHMR_Video_to_SMPLX.ipynb`、`cloud/02_Humanoid_RL_Train_to_ONNX.ipynb`、`cloud/CLOUD_COMPUTE_GUIDE.md` | Colab/GCP T4/L4/A100 提姿与 RL 导出，Mac 本地 CPU 零 Torch 依赖运行 |
| 模块化前端（5 大视图） | `web/index.html`、`web/styles.css`、`web/app.js`、`web/js/*.js` | 互动仿真台（+21 模型抽屉） / 多机对比 PK / 真物理 Sim2Sim / 摄像头手部模仿 / 视频与动作烧录 |

### 14.2 全 5 视图 E2E 与接口对齐修正

1. **前后端契约对齐**：补充 `MultiRobotArena.start(..., speed=...)` 与 `state()["speed"]`，使 `routes_arena.py` 的 `POST /api/arena/start` 透传 `web/js/arena.js` 下发的倍速配置；默认导出不再自动弹出 Finder（保留独立的「在 Finder 中定位」按钮）。
2. **UI 视觉自检修复**：
   * `web/styles.css`：为 `.arena-viewport.has-frame .sim-hud` 隐藏叠层，避免顶部 HUD 标签遮挡多机对比视频画面的内嵌指标文字；在 `@media (max-width: 1180px)` 下隐藏 `.brand-name`，确保 `1024×700` 分辨率下顶栏 5 个视图标签完整无截断。
   * `scripts/e2e_browser.py`：升级为覆盖 5 大视图 + 21 模型抽屉 + MP4 导出 `cv2.VideoCapture` 校验 + `1440×900` / `1024×700` 全视图零溢出；截图保存至 `logs/e2e_{studio,models_drawer,arena,policy,hand_grasp,motion}.png`。

### 14.3 `.app` 重建与 `8765` 托管

* 执行 `./.venv/bin/python scripts/build_app.py` 重建 `Robotera 仿真实验室.app`：`lipo -archs` 为 `x86_64 arm64`，`plutil -lint` `OK`，`xattr -cr` + `codesign --verify --deep --strict` 通过。
* 尝试 `open "Robotera 仿真实验室.app"`：在当前桌面锁屏/无人值守状态下，adhoc 重签改变了代码标识，macOS launchd 拉起子进程读取 `~/Desktop` 内 `.venv` 时停在 TCC 桌面文件夹授权弹窗（`logs/desktop_app.log` 停在 `[launcher] starting ... -m app.desktop_app`，CPU 时间停在 `0:00.02`）。
* 清理卡住的 launchd 进程后，改由终端授权链路启动 `./.venv/bin/python -m app.desktop_app` 托管 `http://127.0.0.1:8765`（已验证 `/api/health`、`model_count=21`、`/api/arena/state`、`/api/policy/list` 含 `xbot_l_walk_v1`、`Cache-Control: no-store` 与 `?v=` 资产版本号）。

### 14.4 GitHub 开源就绪体检与最终门禁

* **`.gitignore` 修正**：将原第 33 行宽泛规则 `*key*` 替换为精确规则 `*.key` / `*.pem` / `*api_key*` / `*secret*` / `.env*` / `llm_config.json`，避免误伤 `motions/*/keyframe.xml`；同时忽略 `.venv/`、`logs/`、`generated/`、`exports/`、`*.app/`、`Robotera 仿真实验室.app/`、`motions/_uploads/`、`policies/_uploads/`、`models/**/meshes/**`、`models/**/assets/**`、`models/**/visual/**`、`models/**/*.png`、`*.stl/*.STL/*.obj/*.dae/*.glb/*.msh`。
* **本地 Git 初始化与安全扫描**：已在本目录初始化本地 `main` 分支（未推送），拟追踪文件 252 个、总计 12 MB；全仓正则扫描硬编码用户家目录绝对路径、明文 API Key / Token / 私钥均为 0 命中（已将 `tests/test_desktop_app.py` 测试样例路径替换为 `/opt/demo/`）。
* **最终验证命令**（`pip check`、`scripts/verify_all.py`、`run_sim.py --verify`、`pytest tests -q -p no:cacheprovider`、`scripts/e2e_browser.py` 与 `exports/*.mp4` `cv2.VideoCapture` 实测）见本轮终验输出。

---

## 15. Level 1 影棚渲染引擎与 Level 2 云端 Blender 4K 渲染闭环（2026-12-14）

### 15.1 核心架构与交付能力

1. **Level 1 影棚视觉引擎 (`studio/core/studio_look.py`, `studio/core/render.py`, `studio/core/video_export.py`)**：
   * **4 套非破坏性影棚预设**：`studio_dark`（默认，暗黑科技展台）、`gallery_light`（暖白美术馆展厅）、`cyber_neon`（赛博科技光效）、`classic_raw`（原始工程视图，可无损还原原始材质/棋盘格与灯光）；所有修改仅在内存 `MjModel` / `MjvScene` 执行，绝不修改 `models/` 原始文件。
   * **3 套工业级机身配色与材质覆盖**：`star_titanium`（默认）、`night_carbon`、`space_silver`，配合 `material_override` 开关按几何语义区分壳体 / 关节 / 点缀，同时保留桌面抓取物（`cube_red` / `cube_teal` / `ball_cyan`）原色。
   * **4 种电影运镜模式 & 双画幅出片**：`static` / `orbit` / `hero` / `tracking`，支持 `9:16` (`1080×1920`) 与 `16:9` (`1920×1080`) 在 `studio` / `arena` / `policy` / `hand` 四条链路一键导出 MP4。
2. **Level 2 云端 Blender 4K 与 `rclone` 桥接 (`studio/core/cloud_sync.py`, `studio/api/routes_cloud.py`, `cloud/03_Blender_Cinematic_Render.ipynb`)**：
   * `GET /api/cloud/status` 真实检测 `rclone` 与 `gdrive-main:` 可用性（不伪造在线状态）；
   * `POST /api/export/scene_bundle` 采样 `body_xpos` / `body_xquat` / `qpos` 导出 6-DoF `.npz` 至 `exports/bundles/`，可选自动上传至 `gdrive-main:CreatorHub/02_Scene_Bundles/`；
   * `POST /api/cloud/sync_clip` 同步指定或最新 MP4 至 `gdrive-main:CreatorHub/03_Ready_Clips/`；
   * `cloud/03_Blender_Cinematic_Render.ipynb` 在 Colab GPU 上自动加载 `.npz` 并通过 Blender 4.2 Cycles 渲染 4K/1080p 成片。

### 15.2 Final Code & UI Review 发现与修复

1. **XHAND 桌面抓方块相机遮挡 (`studio/teleop/grasp_scene.py`)**：原 `azimuth=35°` 位于手背侧遮挡红色方块（`red_excess.max()=3.0`）；改为掌侧 3/4 视角（右手 `125°` / 左手 `235°`，`elevation=-26°`，`distance_scale=2.0`），确保灵巧手与 `cube_red` / `cube_teal` / `ball_cyan` 清晰同框；同时在切换手部模型时清空 `_hand_geom_ids`，并在 `export_mp4()` 中隔离 `HandRetargeter` 实例避免污染实时滤波与标定状态。
2. **WebSocket 与导出并发/纹理同步竞争 (`studio/sim/engine.py`, `studio/api/state.py`, `studio/sim/arena.py`, `studio/policy/runner.py`, `studio/api/routes_hand.py`)**：
   * `SimStudio.export_mp4()` 改为通过专用单线程 `_gl_pool` 执行 `OffscreenRenderer` 创建与渲染，新增 `_export_lock` 与 `_look_epoch` 计数；在 `recording=True` 期间各路 `/ws/*` 复用最近帧避免与 `export_mp4` 发生双步进及分辨率频繁重建抖动，导出结束自动递增 `_look_epoch` 触发实时视窗恢复纹理。
3. **实时切换视觉预设天空盒不刷新 (`studio/core/render.py`)**：MuJoCo 4.0.1 中 `mjr_uploadTexture` 不会刷新已创建的立方体贴图天空盒；在 `OffscreenRenderer._sync_model_look()` 检测到 `visual_preset` 变更时重建 `mujoco.Renderer` 实例，实测 `classic_raw` ↔ `studio_dark` / `gallery_light` 实时切换天空盒立即生效。
4. **前端 UI 审美与布局细节 (`web/styles.css`, `web/index.html`, `web/js/cloud.js`)**：
   * `.sim-viewport` 由 CSS Grid 改为 Flex 居中并显式限制 `img { max-height: 100%; min-height: 0; }`，解决多机 PK 视窗底部两台机器人被裁剪的问题；
   * 压缩 `.arena-bar` 垂直间距并将 `#arena-count` 并入标签行；为 `.cloud-meta-box` 增加 `white-space: pre-line; overflow-wrap: anywhere;` 消除换行粘连与单词截断，精简同步按钮文案以适配 `520px` 抽屉宽度；清理 `cloud.js` 未使用字段。
   * 重绘 `logs/compare_visual_classic_vs_studio.png`，将标题移至图像上方独立 `62px` 标题条，彻底避免压住机器人头顶。

---

## 16. 摄像头索引错位黑屏与双端切换根治（2026-12-14）

### 16.1 根因定位（真机硬件取证）

1. **OpenCV `CAP_AVFOUNDATION` 索引串号（核心根因）**：
   * macOS `AVCaptureDevice.devicesWithMediaType_("vide")` 枚举顺序为 `#0 = MacBook Pro的相机`（`unique_id: 6C707041-05AC-0011-0009-000000000001`）、`#1 = “Leo”的相机`（`iPhone18,1`，`unique_id: 275EB0CC-4C57-43A7-B42C-1D2700000001`）。
   * 实测 `cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)` 实际按 `uniqueID` 字典序打开了 `275EB0CC-...`（iPhone 连续互通相机，平放桌面黑屏 `mean_luma≈0.05`），而 `cv2.VideoCapture(1)` 才打开了 `MacBook Pro的相机`（`mean_luma≈164–181`）。因此自动选择 `#0` 时误开手机并误报「设备已打开但画面全黑（未授予摄像头权限或设备占坑）」。
2. **双次开关与状态粘滞**：
   * `HandTracker.start()` 原先在 `select_camera_index()` 探测打开/关闭一次，随后 `_open_camera()` 又重复打开一次；且传入 `camera_index=None` 切回自动选型时未清除上一次的 `self.config.camera_index`。
   * `push_frame` 未互斥停止原生采集线程，`probe_cameras()` 未屏蔽正在推流的活跃句柄。

### 16.2 架构修复与接口增强

* **`studio/teleop/hand_tracker.py`**：
  * 新增 `AVFoundationCapture`：macOS 下通过 PyObjC `AVCaptureDevice.deviceWithUniqueID:`、`AVCaptureSession`、`AVCaptureVideoDataOutput` + 私有串行 GCD 队列直接按 `unique_id` 精准绑定设备，彻底消除 OpenCV 索引漂移（单测 mock `cv2.VideoCapture` 与非 macOS 仍平滑走 `VideoCapture`）。
  * 新增进程级单实例摄像头锁 `_CAMERA_LOCK`（`RLock`）与 `_ACTIVE_CAPTURE` 注册表：打开新设备前必先释放旧设备句柄；`probe_cameras()` 跳过正在推流的活跃设备；`HandTracker.start()` 复用已预热捕获句柄避免重复开关；`HandTracker.switch_camera()` 支持 `camera_index=None` 清空粘滞配置；`_loop()` 允许连续 5 帧瞬时读取超时缓冲；`push_frame()` 互斥停止原生线程并更新 `mode="browser"`。
  * 黑屏原因区分 TCC 未授权 / 连续互通手机待唤醒解锁 / 内置镜头合盖或遮挡，不再在 `auth_status=3` 时误报「未授予摄像头权限」。
* **`studio/api/routes_hand.py` & `studio/api/state.py` & `web/js/hand.js`**：
  * `AppState.hand_lock` 改为 `threading.RLock()`；新增 `POST /api/hand/switch` 一键切换接口；`GET /api/hand/cameras` 与 `/api/hand/start` 支持 `camera_unique_id` / `selected_unique_id`。
  * 前端下拉清晰标注 `[内置]` 与 `[手机 · 连续互通/USB]`，运行中切换 `#hand-camera-select` 自动调用 `/api/hand/switch` 释放旧句柄再切设备；切换目标灵巧手模型仅热更新 `/api/hand/config` 不中断相机流；切换前端/后端通道前必先停止浏览器 `getUserMedia`。

---

## 17. 真实「闪身步」原视频重定向烧录与全量实测（2026-12-14）

### 17.1 视频来源与归档

* **原片溯源**：YouTube `https://www.youtube.com/watch?v=nW9MFuXlhmc`（`1702×1288 @ 60fps`，`45.90 s`），完整原片归档至 `assets/videos/raw_shanshenbu.mp4`（已在 `.gitignore` 中通过 `assets/videos/*.mp4` 忽略大体积视频文件）。
* **内置示例片段**：裁剪 `[00:02.45, 00:09.65]`（`7.20 s`，`1702×1288 @ 60fps`，`432` 帧，`4,247,442 bytes`，单人正面全身完整入镜）保存为 `examples/shanshenbu_original.mp4`（详见 `examples/README.md`）。
* **示例列表接入**：`studio/api/routes_motion.py`（`GET /api/examples`）与 `web/js/motion.js` 返回并展示中文标题 `闪身步原版（北舞花鼓灯）` 及说明，支持一键烧录到任意人形模型。

### 17.2 管线调优与缺陷修复

1. **真实视频 + `mink` QP-IK 管线增强（`studio/retarget/video_retarget.py` & `studio/core/config.py`）**：
   * `_reject_outliers()` 收窄为仅校验核心躯干线段（`max_angle_deg=55.0`、`max_dev=0.75`），避免误删大跨步深蹲与高摆臂动作峰帧（`shanshenbu_original.mp4` 检出率 `100.0%`，`432/432` 帧零丢帧）。
   * 根节点横向位移修正画幅宽高比（`aspect = width / height = 1.3214`）及真实左右朝向轴（L7 面朝 `+y` 故横移沿 `x` 轴，G1/X2 面朝 `+x` 故横移沿 `y` 轴）。
   * `HumanoidRetargeter._resolve_mapping()` 新增 `left_knee_pitch_joint` / `right_knee_pitch_joint` 候选映射（适配 `fourier_gr2`）。
   * 新增 `_retarget_ik()`：基于 MediaPipe 3D 世界坐标与宽高比修正根节点轨迹，调用 `DifferentialIKSolver`（`mink` QP-IK，`max_iters=8`）联合求解全身关节并经时序轻度平滑（Savitzky-Golay `window=5, poly=2`）及 `lowest_vertex_z` 足底贴地校准（零穿模、`ground_clearance ∈ [0, 0]`）。
2. **互动仿真台 & 多机对比 PK 回放修复（`studio/sim/engine.py` & `studio/sim/arena.py`）**：
   * 修复 `SimStudio._substep()` 在 `standing_hold` 模式下播放 `kind == "motion"` 动作库后被 `_write_standing_pose()` 覆写回站立姿态的缺陷。
   * 修复 `MultiRobotArena._apply_motion_to_all()` 使用 `make_motion_id(src_name, mid)` 精确匹配各机型同源烧录轨迹（消除中文括号导致的双下划线不匹配），并修正跨机型语义关键帧兜底调用 `st.play_keyframes(..., label=src_name, ...)` 的参数签名错误。

### 17.3 五款主力人形烧录与回放量化实测

| 机型 (`model_id`) | 动作目录 (`motions/...`) | 帧数 / FPS / 时长 | IK 后端 / 平均误差 | 根节点位移跨度 `(x, y, z)` m | 关键指标 / 接地 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `robotera_l7` | `闪身步_原版视频_robotera_l7` | `3584` / `500` / `7.166 s` | `mink` / `0.00770 m` | `(0.5362, 0.0110, 0.1162)` | `base_z ∈ [0.8250, 0.9401] m`, `fell=False`, `clr=0.0 m` |
| `robotera_star1` | `闪身步_原版视频_robotera_star1` | `3584` / `500` / `7.166 s` | `mink` / `0.01231 m` | 固定基座 `(0, 0, 0)` | `left_hip_roll=0.6623`, `right_hip_roll=0.7599 rad`, `finite=True` |
| `unitree_g1` | `闪身步_原版视频_unitree_g1` | `3584` / `500` / `7.166 s` | `mink` / `0.00676 m` | `(0.0053, 0.5392, 0.1630)` | `min_trunk_z=0.7254 m`, `fell=False`, `clr=0.0 m` |
| `agibot_x2` | `闪身步_原版视频_agibot_x2` | `7168` / `1000` / `7.167 s` | `mink` / `0.01071 m` | `(0.0036, 0.5396, 0.1446)` | `min_trunk_z=0.5875 m`, `fell=False`, `clr=0.0 m` |
| `fourier_gr2` | `闪身步_原版视频_fourier_gr2` | `3584` / `500` / `7.166 s` | `mink` / `0.01493 m` | 固定基座 `(0, 0, 0)` | `left_knee_pitch=0.8429`, `right_knee_pitch=0.8675 rad`, `finite=True` |

* 对比截图：`logs/compare_shanshenbu_video_vs_mujoco.png`；浏览器 E2E 截图：`logs/e2e_shanshenbu_studio.png`、`logs/e2e_shanshenbu_arena.png`。



