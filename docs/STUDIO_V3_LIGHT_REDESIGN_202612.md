# MujoLab V3 — Daylight Pro Studio & AI-Native 全栈重构架构方案

**日期**：2026-12-16  
**目标工作区**：MujoLab 仓库根目录（在保留当前 `main` 所有未提交 v2 成果基础上进行全面升级）  
**核心原则**：Light-First 明亮现代工业美学（100% 告别暗黑默认 UI）· Three.js 60fps 实时 WebGL 3D 视口 · 真物理闭环 · DeepSeek Tool-Calling 互动学习共驾 · 高精度视频姿态定位与同步校对 · 高爽感物理游乐场。

---

## 1. 现状深度审计与核心痛点诊断

### 1.1 前端视觉与 3D 引擎瓶颈
1. **暗黑系默认与高噪视觉堆砌**：`web/styles.css` 默认 `:root` 为深黑 `#0D0D0F`，`web/app.js` 默认 `'dark'`，`app/desktop_app.py` 窗口底色硬编码 `#0D0D0F`，`studio/core/studio_look.py` 默认 `studio_dark`。顶部叠放 3 层控制条 + 380px 4-Tab 嵌套抽屉，信息层级杂乱。
2. **JPEG-over-WebSocket 老旧渲染**：实时 3D 画面实为 `<img id="sim-frame">` 接收后端 896×560、24fps、JPEG-78 轮询图，交互旋转需往返单线程 OpenGL 队列，存在明显延迟、Retina 模糊与黑边。
3. **21 个机器人模型实测几何结构**：全量 21 个模型在 MuJoCo 4.0.1 编译后均可直接从 `MjModel` 导出统一顶点/索引缓冲与 7 类几何体（`MESH/BOX/SPHERE/CYLINDER/CAPSULE/ELLIPSOID/PLANE`）；其中 `robotera_l7` 压缩后仅 1.72 MB，单帧位姿流仅 ~2.5 KB，完全支持 **Three.js 60fps 零缺失路径、零外网依赖实时 3D 渲染**。同时发现 4 个厂商模型（`robotera_l7`, `robotera_xbot_l`, `fourier_gr2`, `leap_hand`）的 `grp=0` 为碰撞体、`grp=1` 为视觉网格，必须严格分流以避免 Z-fighting 与 2× GPU 负载。

### 1.2 物理仿真闭环缺陷
1. **`pd_servo` 回放动作跳过物理步进**：`studio/sim/engine.py:1467` 在 `action.kind == "motion"` 时直接调用 `_write_motion_frame()` 做运动学传送，未走 `_write_ctrl() + mj_step()`。
2. **位置执行器忽略 Kp/Kd 调参**：`unitree_g1` / `booster_t1` / `fourier_n1` 等 `<position>` 模型未动态更新 `model.actuator_gainprm` 与 `biasprm`。
3. **WBC 坐标系与切模式残留 Bug**：`d.qvel[3:6]` 为体坐标系角速度却直接乘以初始固定朝向 `_wbc_R_head.T`；切入 `free_physics` 未清零 `data.ctrl`；`apply_push_impulse()` 未暴露 HTTP/WS API 且不会自动切入真物理。
4. **摩擦、地形与投射物空白**：`geom_friction` 与 `geom_priority` 未开放（MuJoCo 默认同优先级取 `max(f1, f2)`，必须提升地面 `geom_priority=1` 或同步缩放摩擦才能实现真实冰面打滑）；`star1` / `fourier_gr2` 缺少物理碰撞地面；尚无物理软球投射池、斜坡地形与逐足 GRF/CoP 接触力遥测。

### 1.3 视频动作定位与重定向精度短板
1. **无逐关键点置信度门控**：`build_pose_track()` 仅按 8 关节均值判帧，低置信度腕/踝噪声以全权重注入 IK。
2. **滤波与防滑脚不足**：`OneEuroFilter` 未接入人体重定向；当前 `_apply_foot_contact_lock` 仅做后处理根节点 55%–65% 位移补偿，导致 `闪身步` 实测滑脚达 `135.39 mm/s`。
3. **缺少速度限位与自碰撞抑制**：`DifferentialIKSolver` 未加入 `mink.VelocityLimit` 与自碰撞安全检查；`build_trajectory()` 生成的 `qvel` 维度为 `(T, nq)` 而非 `(T, nv)`（应使用 `mujoco.mj_differentiatePos`）。
4. **缺少同步逐帧校对能力**：上传源视频在完成后被删除，且未持久化每帧 2D/3D 关键点与置信度轨迹，无法做“原画骨架叠加 ↔ 3D 机器人”逐帧校对与即时微调。

### 1.4 AI-Native 与学习体验短板
1. `studio/nl/controller.py` 仅为单轮非流式 JSON 计划，不支持 **SSE 流式输出**、**OpenAI 兼容 Tool/Function Calling 多轮控仿**、或读取实时物理遥测。
2. `WS /ws/sim` 在持有 `studio.lock` 期间调用 `nl.handle()`，联网请求会阻塞渲染与物理步进。
3. 现有学习模块偏静态图文 + 手动打勾，缺少 **自动化 A/B 参数对照实验引擎** 与 **DeepSeek 实时仿真导师**。
4. 顶部一级导航把鸡肋的“视频玩灵巧手”放在核心位置，缺少好玩、直观、有物理反馈的游乐场玩法。

---

## 2. V3 全面升级架构设计

### 2.1 明亮工业设计工作室美学（Daylight Pro Studio — Light-First）
- **绝对浅色主调**：主画布为洁白瓷感影棚渐变（`#F8F9FB` → `#FFFFFF` → `#EEF2F7`），浮层卡片 `rgba(255,255,255,0.88)` + `1px solid rgba(15,23,42,0.08)` + 柔和物理投影；强调色采用星动钴蓝 `#2563EB` 与物理语义绿 `#059669` / 琥珀 `#D97706` / 珊瑚红 `#DC2626`。
- **端到端一致明亮**：`app/desktop_app.py` 窗口背景改为 `#F6F8FB`；`studio/core/studio_look.py` 默认 `DEFAULT_VISUAL_PRESET = "gallery_light"` 并调优为纯净瓷白棚拍 Cyclorama，使离屏 MP4 导出与 Three.js 视口保持一致的现代白棚拍质感。
- **现代前端工程化**：新增 `frontend/`（**Vite 6 + React 19 + TypeScript + Tailwind CSS + Three.js + Lucide Icons**），本地离线打包输出至 `web/`（`web/index.html`, `web/styles.css`, `web/app.js`, `web/js/*`），完全兼容 FastAPI 静态路由、`no-store` 缓存头与 macOS `WKWebView` 离线双击运行。

### 2.2 Three.js 60fps 实时 3D 渲染与交互引擎
- **后端几何与流式位姿协议（`studio/core/scene_export.py`）**：
  - `GET /api/sim/scene`：返回当前模型清理后的视觉/碰撞几何清单、材质参数、关节元数据与二进制缓冲索引（应用已验证的 `grp=0/1` 视觉-碰撞分流规则）。
  - `GET /api/sim/meshes/{model_id}.bin`：gzip 压缩二进制缓冲（`float32` 顶点 + `uint32` 三角面索引，内存 LRU 缓存，L7 约 1.7 MB，本地加载 <25ms）。
  - `WS /ws/sim` 支持 `render_mode: "webgl" | "mujoco"`：在 `webgl` 模式下跳过 OpenGL 离屏渲染，仅步进物理并推送 `~2.5 KB/帧` 的 `geom_xpos/geom_xmat` 二进制 Base64 + `com_xyz` + `cop_xyz` + 逐足接触力矢量 + 关节实时角/力矩 + 投射物与地形状态，轻松跑满 **45–60 fps**！
- **前端 `MuJoCoViewport`（`frontend/src/three/MuJoCoViewport.ts`）**：
  - `WebGLRenderer`（`PCFSoftShadowMap`、`ACESFilmicToneMapping`、`RoomEnvironment` 棚拍软箱环境反射）。
  - 明亮无缝白棚 Cyclorama 地面 + 自适应材质地坪（柏油/橡胶/冰面/湿瓷砖视觉同步切换）+ 柔和接触阴影与精细测量网格。
  - 原生 3D 覆盖层：质心 COM 投影绿点与铅垂线、支撑多边形轮廓、足底接触力 3D 矢量箭头、运动轨迹拖尾、扰动推力箭头。
  - 60fps 原生 `Raycaster` 点击高亮任意关节/连杆并弹出浮层检测卡（关节名、当前角/限位进度条、实时力矩），支持轨道/推拉扰动/IK拖拽/发射软球 4 种 3D 指针交互，右上角支持一键切换 `WebGL 3D ↔ MuJoCo 离屏`。

### 2.3 清晰的 4 大核心工作台（告别散乱 6 Tab）
1. **物理仿真台 (`studio`)**：大画幅 3D 舞台 + 极简顶部模型/物理模式药丸 + 右上健康状态条 + 底部播放/单步/慢放/重置/覆盖层/相机/导出浮坞 + 右侧紧凑双栏面板（物理与关节微调 / 可折叠 DeepSeek AI 实时共驾）。灵巧手保留在 21 模型库中，选中手部模型或需调试时再展开可选“灵巧手与接触面板”，彻底移除顶级“视频玩灵巧手”鸡肋入口。
2. **AI 仿真学习室 (`learn`)**：6 大渐进式互动仿真关卡（保留现有 6 个 `module_id` 兼容）——每关配备 **30 秒概念卡 + 一键加载 3D 实验现场 + 自动化 A/B 参数对照实验引擎 + DeepSeek 实时流式导师**（可直接调用仿真器工具调参、推机器人、切覆盖层、输出对比指标卡片）。
3. **视频动作迁移室 (`motion`)**：高精度姿态重定向管线（逐点置信度门控 + PCHIP 插值 + 自适应 One-Euro / 零相位 Butterworth 滤波 + 滞回足底接触检测与 IK 内脚部钉固 + 仅足部地面校准 + `mink.VelocityLimit` + 自碰撞统计 + 正确 `nv` 维 `qvel`）+ **并排逐帧同步校对器（Sync Scrubber）**（左：视频原画 + 置信度热力骨架与触地锚点；右：同步 3D 机器人；底部：起止裁剪与 5 项即时微调校准）。
4. **物理游乐场 (`playground`)**：3 大高爽感真实物理玩法（并整合多机对比与 RL 策略评测）：
   - **抗推与软球竞技场（Push-Recovery & Ball-Throw Arena）**：自由方向/力道推击、3D 点击发射物理软球撞击（1–8 kg）、生存挑战波次与抗扰动评分；
   - **物理星球与地形沙盒（Gravity & Surface Sandbox）**：一键切换地球/月球/火星/木星/失重、柏油/橡胶/湿砖/冰面摩擦、斜坡角度与横风，实时观察滑移速度与摩擦锥利用率；
   - **真·物理对照舞台（Kinematic vs Real-Physics Showdown）**：同步双态运行任意视频动作（纯运动学参考 vs 真物理 `PD+WBC` / `PD Only`），量化输出物理可行性评分（0–100）、关节 RMSE、质心偏移、ZMP 余量、力矩饱和率与自碰撞帧数，并支持一键交由 DeepSeek 诊断与调参修复。

### 2.4 DeepSeek AI-Native 流式控仿闭环
- 扩展 `studio/nl/controller.py` 与新增 `studio/nl/tools.py`：
  - 保留原有 `CONFIG_DIR`/`CONFIG_FILE`/`PROVIDER_PRESETS` 与全部 Track 1 离线解析与 Track 2 单测兼容钩子；新增 `local_deepseek`（自动探测本机 `127.0.0.1:3425/v1` 网关）与 `deepseek_reasoner` 选项，**严禁硬编码任何密钥**。
  - 新增 `POST /api/nl/chat/stream`（SSE）与 `POST /api/learn/coach/stream`（SSE）+ `POST /api/nl/test`：实现 OpenAI 兼容多轮 Tool Calling（12 个真实仿真器工具），所有网络请求均在 `studio.lock` 之外执行，绝不阻塞物理或渲染线程；无 Key 或断网时自动退化为同样能调用工具与执行 A/B 实验的本地结构化仿真导师。

---

## 3. 验收与质量门禁
1. **后端与物理测试**：既有全部 `pytest` 100% 通过 + 新增 V3 测试套件（物理闭环不发散、冰面摩擦与软球投射、视频定位滑脚率显著下降与 `qvel` 维度正确、同步校对与重校准 API、DeepSeek Tool Calling 与 SSE 协议、A/B 对照实验、Showdown 可行性评分）。
2. **视觉与 E2E 实测**：启动本地服务（日志重定向），Playwright 实机抓取 **1440×900 与 1280×800** 全部 4 大核心工作台截图 + 零控制台报错校验，并由独立只读视觉子 Agent 逐屏严审 100% 明亮浅色 UI 与 Three.js 3D 真实清晰渲染。
3. **桌面入口与整洁性**：验证 `app/desktop_app.py` 与 `.app` 启动链路无缝可用、无平行副本、无硬编码个人路径或明文密钥。
