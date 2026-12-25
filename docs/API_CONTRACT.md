# MujoLab — REST & WebSocket API 契约

本文档定义 MujoLab 的 REST、WebSocket 与 MCP 接口契约。所有既有接口保持向后兼容。

---

## 1. 基础接口（向后兼容）

### 1.1 系统与模型
- `GET /`：前端 HTML（响应头带 `Cache-Control: no-store, no-cache, must-revalidate, max-age=0`、`Pragma: no-cache`、`Expires: 0`，静态资源自动追加 `?v=<version>`）。
- `GET /static/*`：前端静态资源（同样带 `no-store` 响应头）。
- `GET /api/health` → `{status, service, model_count, hand, sim, jobs, children, gl, details, time}`
- `GET /api/models` → `{count, categories: [{key, title, count, models}], models: [...]}`
- `POST /api/models/{model_id}/launch` → `{ok, model_id, pid, argv, running, log}`
- `POST /api/system/open_camera_privacy` → `{ok, url, ...}`
- `POST /api/system/request_camera` → `{ok, authorized, ...}`

### 1.2 互动仿真台（SimStudio）
- `GET /api/sim/state` → `{ok, model_id, model_name, vendor, model_path, robot_type, robot_type_label, control_mode, control_mode_label, control_modes, params, camera, visual, recording, metrics, active_action, nq, nu, nbody, has_free_joint, supports_keyframes, standing_base_z, model_count, default_model_id, presets, joint_groups, joints, motions, joint_values}`
- `POST /api/sim/load` (`{model_id, control_mode?}`) → `{ok, ...state(light=True)}`
- `POST /api/sim/mode` (`{control_mode}`) → `{ok, control_mode, control_mode_label, metrics}`
- `POST /api/sim/params` (`{gravity_preset?, gravity_z?, speed?, kp?, kd?}`) → `{ok, params}`
- `POST /api/sim/action` (`{action_id?, motion_id?, loop?, duration?, speed?}`) → `{ok, active_action, model_id, ...}`
- `POST /api/sim/joints` (`{joints?: {name: val}, group?, role?, delta?, side?}`) → `{ok, applied, unknown, joint_values}`
- `POST /api/sim/camera` (`{azimuth?, elevation?, distance_scale?, pan?, delta_azimuth?, delta_elevation?, delta_zoom?, reset?}`) → `{ok, camera}`
- `GET /api/sim/visual` → `{ok, visual_preset, visual_preset_label, material_override, color_scheme, color_scheme_label, camera_mode, camera_mode_label, visual_presets, color_schemes, camera_modes}`
- `POST /api/sim/visual` (`{visual_preset?, material_override?, color_scheme?, camera_mode?}`) → `{ok, visual_preset, visual_preset_label, material_override, color_scheme, color_scheme_label, camera_mode, camera_mode_label}`
  - `visual_preset`: `"gallery_light"`（默认，日光白棚展厅）/ `"studio_dark"`（暗黑科技展台）/ `"cyber_neon"`（赛博科技光效）/ `"classic_raw"`（原始工程视图）
  - `color_scheme`: `"star_titanium"`（默认，星动极简白钛）/ `"night_carbon"`（暗夜碳纤黑）/ `"space_silver"`（太空银灰）
  - `camera_mode`: `"static"`（默认，静止手动）/ `"orbit"`（缓慢环绕）/ `"hero"`（英雄低机位仰拍）/ `"tracking"`（自动跟踪）
- `POST /api/sim/export_mp4` (`{aspect_ratio?: "16:9"|"9:16"|"4:3"|"preview", duration_sec?: 4.0, fps?: 24, camera_mode?, visual_preset?, color_scheme?, material_override?, motion_id?, action_id?, reveal_finder?: false}`) → `{ok, path, filename, frames, fps, duration_sec, size_bytes, width, height, aspect_ratio, visual_preset, color_scheme, camera_mode, model_id, ...}`
  - 注：`"9:16"` 输出 `1080×1920`（竖屏自动微调取景距离）；`"16:9"` 输出 `1920×1080`。
- `GET /api/sim/scene` → 导出当前机器人 Three.js 场景清单（geoms / meshes / joints / robot_bounds / scene_epoch）
- `GET /api/sim/meshes/{model_id}.bin` → Gzip 压缩浮点顶点 + 索引二进制缓冲（供 Three.js 60Hz 渲染）
- `GET /api/sim/telemetry` → 返回实时物理遥测（`base_z`, `tilt_deg`, `left_grf_n`, `right_grf_n`, `peak_torque_nm`, `com_xyz`, `cop_xyz`, `environment`）
- `POST /api/sim/step` (`{steps?: 1..20}`) → 暂停或步进调试模式下推进固定物理步数并返回轻量状态
- `POST /api/sim/environment` (`{gravity_preset?, gravity_z?, surface_preset?, friction_mu?, slope_deg?, wind_n?}`) → 更新实时物理环境
- `POST /api/sim/push` (`{force_n, direction_deg, duration_s}`) / `POST /api/sim/throw_ball` (`{mass_kg, speed_mps, azimuth_deg, elevation_deg, target_height_m}`) / `POST /api/sim/clear_balls`
- `POST /api/sim/gauntlet` (`{action: "start"|"stop"|"status", difficulty?: "easy"|"normal"|"hard"}`) → 启动、停止或查询抗扰闯关模式计分板
- `POST /api/sim/focus_body` (`{body_name}`) → 聚焦视角并选中目标刚体
- `POST /api/sim/showdown/run` (`{motion_id, controller: "pd_only"|"pd_wbc"|"rl_policy", policy_id?, kp?, kd?, max_duration_s?}`) → 运动学 vs 真物理对照评测
- `POST /api/sim/launch_3d` (`{model_id?}`) → `{ok, model_id, pid, argv, running, log}`
- `WS /ws/sim`：
  - 上行 JSON：`{kind|type: "render_mode"|"camera"|"camera_preset"|"overlays"|"action"|"params"|"mode"|"joints"|"load"|"visual"|"pick"|"perturb"|"ik_drag"|"nl", ...}`
  - 下行 JSON：WebGL 模式下推送 `{type: "sim_frame_3d", model_id, scene_epoch, geom_xpos_b64, geom_xmat_b64, camera, selected_body, telemetry, ...}`；MuJoCo 模式下推送 `{type: "sim_frame", t, frame_jpeg, ...}`（默认服务端口 `8765`）

### 1.3 灵巧手遥操（Hand）
- `GET /api/hand/status` → `{running, mode, requested_mode, reason, ..., model_id, config, filter_presets, hand_models, calibration, state, grasp_scene, grasp_contacts}`
  - 注：`grasp_scene: bool`、`grasp_contacts: int` 为路线 A 新增向后兼容字段（默认 `false` / `0`）。
- `GET /api/hand/cameras` → `{ok, cameras, auth, selected_index, selected_unique_id, status, auto_candidates, privacy_url, note}`
- `POST /api/hand/start` (`{mode?, model_id?, filter_preset?, mirror?, smoothing?, camera_index?, camera_unique_id?}`)
- `POST /api/hand/switch` (`{mode?, model_id?, filter_preset?, mirror?, smoothing?, camera_index?, camera_unique_id?}`) — 切换前释放旧设备句柄再打开目标设备
- `POST /api/hand/stop`
- `POST /api/hand/push_frame` (`{image | frame}`)
- `POST /api/hand/calibrate` (`{frames?, reset?}`)
- `POST /api/hand/config` (`{smoothing?, filter_preset?, mirror?, model_id?, finger_scale?, ...}`)
- `POST /api/hand/camera` (`{azimuth?, elevation?, distance_scale?, delta_azimuth?, delta_elevation?, delta_zoom?, reset?}`) → 调整灵巧手离屏预览视角
- `POST /api/hand/launch_3d` (`{model_id?, mode?, smoothing?}`)
- `WS /ws/hand` → `{type: "hand_frame", t, status, gesture_jpeg, hand_jpeg, state, calibration_samples, grasp_scene, grasp_contacts}`

### 1.4 动作库与示例视频（Motions & Examples）
- `GET /api/examples` → `{count, examples: [{name, stem, size_bytes, url}]}`
- `GET /api/examples/{name}` → `video/mp4` FileResponse
- `POST /api/motions/extract` (multipart form: `file?`, `example_name?`, `model_id`, `motion_name?`, `target_fps?`, `smooth_window?`) → `{ok, job}`
- `GET /api/motions/jobs/{job_id}` → `MotionJob` dict
- `GET /api/motions` → `{count, motions, jobs}`
- `POST /api/motions/{motion_id}/play` (`{mode?, speed?, loop?}`)
- `POST /api/motions/{motion_id}/seek` (`{t}`) → 逐帧定位并返回 `{model_id, scene_epoch, geom_xpos_b64, geom_xmat_b64, com_xyz}`
- `POST /api/motions/{motion_id}/recalibrate` (`{height_offset_m?, mirror?, trunk_pitch_deg?, smooth_strength?, trim_start_s?, trim_end_s?, reset?}`) → 实时校准重定向轨迹
- `GET /api/motions/{motion_id}/preview` (`?frames=6&height=360&width=480&azimuth=90&elevation=-8&image=false`)
- `GET /api/motions/{motion_id}/video` → 返回该动作关联的源视频文件（`video/mp4` 或 `video/quicktime`）
- `GET /api/motions/{motion_id}/pose_track` → 返回源视频 2D/3D 骨架关键点轨迹与校准参数（供动作编辑器同步回放）
- `DELETE /api/motions/{motion_id}`
- `GET /api/jobs` → `{jobs}`

### 1.5 自然语言控制台（NL）
- `GET /api/nl/config` → 返回 `configured`, `masked_key`, `provider`, `base_url`, `model`, `use_llm`, `source`, `providers`, `presets`（`deepseek` / `openai` / `ollama` / `vllm` / `openrouter` / `custom`）, `env_vars`（明文 Key 永不回传）
- `POST /api/nl/config` → 保存配置至 `~/.config/mujolab/llm_config.json`（权限 `0600`）；`base_url` 受 SSRF 校验保护，仅允许外部 `https://` 域名及显式本机回环推理端口 `http://127.0.0.1:{11434,8000,1234,3425}`（`localhost` 同理）
- `POST /api/nl/test` → 校验配置并探测 `/models` 连通性
- `GET /api/nl/gateway_probe` → 探测本机 OpenAI 兼容推理网关可用性与模型列表
- `GET /api/nl/tools` → 返回 12 个核心 MuJoCo 仿真工具定义
- `POST /api/nl/command` (`{text | command, use_llm?}`)
- `POST /api/nl/chat` / `POST /api/nl/chat/stream` → 多轮工具调用 AI 仿真助手对话（自动合并 `SIM_TOOLS` 与 `RESEARCH_TOOLS` 共 31 个工具；SSE 事件流输出 `meta` / `tool_call` / `tool_result` / `comparison_card` / `rich_card` / `state_sync` / `delta` / `done`）
- `GET /api/nl/suggestions` (`?limit=10`)

---

## 2. 新增契约 — 路线 A

### 2.1 GVHMR `.npz` 导入（Motion Import）
- **`POST /api/motions/import_npz`**
  - 请求（`multipart/form-data`）：
    - `file`: `.npz` 文件（GVHMR / SMPL-X 导出的 `smpl_params_global` / `body_pose` / `global_orient` / `transl` 等）
    - `model_id`: 目标人形模型 ID（如 `robotera_l7`, `unitree_g1` 等）
    - `motion_name`: 可选，动作显示名（默认取 `.npz` 文件名主干）
  - 响应（`200 OK`）：
    ```json
    {
      "ok": true,
      "motion": {
        "motion_id": "<name>_<model_id>",
        "name": "<name>",
        "model_id": "robotera_l7",
        "frame_count": 180,
        "duration": 6.0,
        "target_fps": 30.0
      },
      "stats": {
        "frames": 180,
        "fps": 30.0,
        "mean_joint_err": 0.021,
        "backend": "mink"
      }
    }
    ```
  - 说明：`backend` 取值为 `"mink"` 或 `"dls_ik"`；烧录输出落在标准 `motions/<name>_<model_id>/`（含 `trajectory.npz`、`metadata.json`、`keyframe.xml`）。

### 2.2 多机同屏对比 PK（Arena）
- **`GET /api/arena/state`**
  - 响应：
    ```json
    {
      "ok": true,
      "running": false,
      "models": ["robotera_l7", "unitree_g1"],
      "available_humanoids": [
        {"id": "robotera_l7", "name": "星动纪元 L7 (29-DoF 人形)", "dof": 35}
      ],
      "active_motion_id": null,
      "active_action_id": "stand",
      "progress": 0.0,
      "metrics": [
        {
          "model_id": "robotera_l7",
          "name": "星动纪元 L7 (29-DoF 人形)",
          "dof": 29,
          "limit_hit_rate": 0.0,
          "dof_utilization": 0.12,
          "tracking_error_rad": 0.015,
          "base_z": 0.92
        }
      ],
      "recording": false
    }
    ```
- **`POST /api/arena/start`**
  - 请求 JSON：`{"model_ids": ["robotera_l7", "unitree_g1"], "motion_id": null, "action_id": "wave", "loop": true}`
    - `model_ids` 数量限制：`2..4` 个可用人形模型；超出范围返回 `400`，不存在返回 `404`。
  - 响应：`{"ok": true, ...state}`
- **`POST /api/arena/stop`**
  - 响应：`{"ok": true, "running": false}`
- **`POST /api/arena/action`**
  - 请求 JSON：`{"motion_id": null, "action_id": "squat", "speed": 1.0, "loop": true}`
  - 响应：`{"ok": true, ...state}`
- **`POST /api/arena/export_mp4`**
  - 请求 JSON：`{"duration_sec": 4.0, "fps": 24, "reveal_finder": false, "aspect_ratio": "16:9", "camera_mode": "static", "visual_preset": null, "color_scheme": null, "material_override": null}`
    - `aspect_ratio` 可选 `"9:16"`（`1080×1920` 竖向双拼 / 2×2 竖屏排版）、`"16:9"`（`1920×1080` 横屏排版）或省略（默认标准网格）。
  - 响应：`{"ok": true, "path": "exports/arena_<ts>.mp4", "filename": "arena_<ts>.mp4", "frames": 96, "duration_sec": 4.0, "size_bytes": 123456, "width": 1920, "height": 1080, "aspect_ratio": "16:9"}`
- **`WS /ws/arena`**
  - 推送 JSON：
    ```json
    {
      "type": "arena_frame",
      "t": 1734000000.0,
      "frame_jpeg": "<base64>",
      "models": ["robotera_l7", "unitree_g1"],
      "active_label": "wave",
      "progress": 0.42,
      "metrics": [
        {
          "model_id": "robotera_l7",
          "name": "星动纪元 L7 (29-DoF 人形)",
          "dof": 29,
          "limit_hit_rate": 0.02,
          "dof_utilization": 0.34,
          "tracking_error_rad": 0.018,
          "base_z": 0.91
        }
      ]
    }
    ```

### 2.3 XHAND 桌面抓方块（Grasp Scene）
- **`POST /api/hand/grasp_scene`**
  - 请求 JSON：`{"enabled": true, "model_id": "robotera_xhand_right"}`
  - 响应：
    ```json
    {
      "ok": true,
      "grasp_scene": true,
      "model_id": "robotera_xhand_right",
      "objects": [
        {"name": "cube_red", "shape": "box", "pos": [0.0, 0.0, 0.04]},
        {"name": "ball_cyan", "shape": "sphere", "pos": [0.06, 0.0, 0.04]}
      ]
    }
    ```
- **`POST /api/hand/grasp_reset`**
  - 响应：`{"ok": true, "grasp_scene": true, "objects": [...]}`
- **`POST /api/hand/export_mp4`**
  - 请求 JSON：`{"duration_sec": 5.0, "fps": 24, "aspect_ratio": "16:9", "camera_mode": null, "visual_preset": null, "color_scheme": null, "material_override": null, "reveal_finder": false}`
  - 响应：`{"ok": true, "path": "exports/hand_<ts>.mp4", "filename": "hand_<ts>.mp4", "frames": 120, "duration_sec": 5.0, "size_bytes": 123456, "width": 1920, "height": 1080, "aspect_ratio": "16:9"}`
- **`GET /api/hand/status`** 与 **`WS /ws/hand`** 增补字段：
  - `"grasp_scene": bool`
  - `"grasp_contacts": int`

---

## 3. 新增契约 — 路线 B（真物理 Sim2Sim ONNX 策略）

> 所有真物理策略均运行在真实重力 `gravity = [0, 0, -9.81]`、无任何运动学托举的 MuJoCo 闭环环境。

- **`GET /api/policy/list`**
  - 扫描 `policies/` 下策略包，返回：
    ```json
    {
      "ok": true,
      "count": 1,
      "policies": [
        {
          "policy_id": "l7_walk_v1",
          "name": "L7 行走策略",
          "model_id": "robotera_l7",
          "source_repo": "...",
          "license": "Apache-2.0",
          "obs_dim": 96,
          "action_dim": 29,
          "control_hz": 50.0
        }
      ]
    }
    ```
- **`GET /api/policy/state`**
  - 返回当前 Sim2Sim 闭环状态：
    ```json
    {
      "ok": true,
      "running": false,
      "paused": false,
      "policy_id": null,
      "model_id": "robotera_l7",
      "cmd_vel": {"vx": 0.0, "vy": 0.0, "yaw_rate": 0.0},
      "step_count": 0,
      "sim_time": 0.0,
      "base_z": 0.92,
      "base_rpy": [0.0, 0.0, 0.0],
      "fell": false,
      "finite": true,
      "foot_contacts": [false, false],
      "last_push": null,
      "history": {
        "t": [],
        "base_z": [],
        "pitch": [],
        "roll": [],
        "left_contact": [],
        "right_contact": []
      },
      "recording": false
    }
    ```
    其中发生外力冲击后 `last_push` 为 `{"force_n": 80.0, "angle_deg": 0.0, "t": 1.24}`。
- **`POST /api/policy/load`** (`{"policy_id": "..."}`) → 加载预置策略并初始化真重力 MuJoCo 环境（`gravity=-9.81`），返回 `{"ok": true, ...state}`。
- **`GET /api/policy/scene`** / **`GET /api/policy/meshes.bin`** → 导出当前已加载策略模型的 Three.js 场景清单与 Gzip 网格缓冲（供 WebGL 策略播放器渲染）。
- **`POST /api/policy/upload`** (`multipart/form-data`: `onnx_file`, `meta_file?`) → 上传自定义 `.onnx`（及可选 `meta.json`）并加载，返回 `{"ok": true, "policy_id": "...", ...state}`。
- **`POST /api/policy/start`** → 启动策略闭环步进
- **`POST /api/policy/pause`** → 暂停闭环步进
- **`POST /api/policy/reset`** → 重置到策略初始站姿与环境状态
- **`POST /api/policy/stop`** → 停止策略闭环
- **`POST /api/policy/command`** (`{"vx": 0.5, "vy": 0.0, "yaw_rate": 0.0}`) → 更新期望速度指令
- **`POST /api/policy/push`** (`{"force_n": 80.0, "direction_deg": 0.0, "duration_s": 0.15}`) → 向躯干施加真实物理外力脉冲
- **`POST /api/policy/environment`** / **`POST /api/policy/camera`** → 动态调节 Sim2Sim 物理环境（地面摩擦、坡度、重力、延迟）与相机视角
- **`POST /api/policy/stress_test`** (`{"policy_id": "..."}`) → 在 5 个抗扰/负重/湿滑场景下运行量化鲁棒性测试并保存 `stress_test.json`
- **`POST /api/policy/export_mp4`** (`{"duration_sec": 5.0, "fps": 24, "aspect_ratio": "16:9", "camera_mode": "tracking", "visual_preset": null, "color_scheme": null, "material_override": null, "reveal_finder": false}`) → 录制闭环仿真 MP4 至 `exports/policy_<ts>.mp4`（默认支持 `tracking` 自动跟踪行走，返回含 `width`/`height`/`aspect_ratio`）
- **`WS /ws/policy`**
  - 推送 JSON：`{"type": "policy_frame", "t": 1734000000.0, "frame_jpeg": "<base64>", "state": {...}}`

---

## 4. 通用导出目录访问（Exports）

- **`GET /api/exports`** → `{"ok": true, "count": N, "exports": [{"filename", "path", "size_bytes", "created_at", "url"}]}`
- **`GET /api/exports/{filename}`** → `video/mp4` / 二进制文件下载（严格限制在 `exports/` 目录内，防路径穿越）
- **`POST /api/exports/reveal`** (`{"filename": "..."}`) → 校验文件存在于 `exports/` 后在 macOS Finder 中选中展示（headless/非 macOS 环境安全降级返回 `{ok, path, revealed: bool}`）

---

## 5. Level 2 · 云端 Blender 4K 渲染与 `rclone` 云盘桥接

云端同步目标支持通过环境变量（`MUJOLAB_RCLONE_REMOTE`、`MUJOLAB_CLOUD_BUNDLES_DIR`、`MUJOLAB_CLOUD_CLIPS_DIR`，兼容旧前缀 `ROBOTERA_*`）或 `~/.config/mujolab/cloud_config.json` 配置；未配置时回退至默认配置。

- **`GET /api/cloud/status`**
  - 检测本机 `rclone` 与已配置远端状态及近期导出列表：
  - 响应：`{"ok": true, "rclone_available": true, "rclone_path": "...", "remote_name": "<remote>", "remote_ready": true, "gdrive_main_ready": true, "remotes": ["<remote>:"], "remote_clips_dir": "<remote>:<clips_subdir>/", "remote_bundles_dir": "<remote>:<bundles_subdir>/", "config_source": "env|config_file|default", "reason": "", "recent_exports": [...]}`
- **`POST /api/export/scene_bundle`**
  - 请求 JSON：`{"name": null, "duration_sec": 3.0, "fps": 30, "aspect_ratio": "16:9", "camera_mode": null, "visual_preset": null, "color_scheme": null, "motion_id": null, "action_id": null, "upload_to_cloud": false}`
  - 导出包含 `body_xpos (T, nbody, 3)`、`body_xquat (T, nbody, 4)`、`body_names`、`qpos`、`fps`、`metadata_json` 的 6-DoF `.npz` 至 `exports/bundles/`（若 `upload_to_cloud=true` 且配置远端可用则自动通过 `rclone copy` 上传）。
  - 响应：`{"ok": true, "path": "exports/bundles/<name>_<ts>.npz", "filename": "<name>_<ts>.npz", "frames": 90, "fps": 30.0, "nbody": 30, "cloud_synced": false, "remote_path": null, "message": "..."}`
- **`POST /api/cloud/sync_clip`**
  - 请求 JSON：`{"filename": "..."}` 或 `{"filenames": ["..."]}`（均省略时默认同步最新导出 MP4）
  - 同步至已配置的 `remote_clips_dir`：
  - 响应：`{"ok": true, "synced_files": [{"filename": "...", "ok": true, "remote_path": "<remote>:<clips_subdir>/...", "message": "..."}], "remote_dir": "<remote>:<clips_subdir>/", "message": "..."}`

---

## 6. v2.0 新增契约 — 3D 交互、GMR 诊断、触觉抓取与具身学习实验室

### 6.1 互动仿真台 v2 交互与数据集导出
- **`POST /api/sim/pick`** (`{"relx": 0.5, "rely": 0.5}`) → 射线点选刚体，返回 `{"ok": true, "hit": bool, "body_id": int, "body_name": str, "geom_name": str, "mass": float, "pos": [x, y, z], "joints": [...]}`。
- **`POST /api/sim/perturb`** (`{"body_id"?: int, "body_name"?: str, "dx": float, "dy": float, "strength"?: 220.0, "clear"?: false}`) → 沿相机平面向刚体施加实时物理推拽外力（`standing_hold` 下自动切换至 `pd_servo`）。
- **`POST /api/sim/ik_drag`** (`{"body_name"?: str, "dx": float, "dy": float, "target_pos"?: [x,y,z], "reset"?: false}`) → 实时 Mink/DLS 微分 IK 拖拽末端连杆，返回 `{"ok": true, "body_name", "ik_backend", "target_pos", "achieved_pos", "error_cm", "joint_values"}`。
- **`POST /api/sim/overlays`** (`{"contact_points"?: bool, "contact_forces"?: bool, "com"?: bool, "joint_axes"?: bool, "collision_hulls"?: bool}`) → 实时开关 MuJoCo `MjvOption` 物理叠加层。
- **`POST /api/sim/camera_preset`** (`{"preset": "hero"|"front"|"side"|"back"|"top"|"reset"}`) → 按机器人真实朝向对齐标准视角。
- **`POST /api/sim/export_episode`** (`{"format": "npz"|"csv", "duration_sec"?: 2.5, "fps"?: 30.0}`) → 导出研究轨迹数据集至 `exports/episode_*.{npz,csv}`，返回 `{"ok": true, "filename", "download_url", "frames", "nq", "nu", "size_bytes"}`。
- **`WS /ws/sim`** 新增上行类型：`camera_preset`、`overlays`、`pick`、`perturb`、`ik_drag`（以及 `camera.delta_pan`）；下行帧新增 `contacts_count`、`com_xyz`、`peak_torque_nm`、`overlays`、`selected_body`，目标频率升级至 `24 FPS`（`896×560`）。

### 6.2 视频重定向 v2 后端与诊断
- **`GET /api/motions/backends`** → 列出可用 3D 提姿后端（`mediapipe_heavy`、`rtmw3d`、`mediapipe_fast`）及可用性。
- **`POST /api/motions/extract`** 新增可选表单字段：`pose_backend`（默认 `"mediapipe_heavy"`）、`foot_lock`（默认 `true`）。
- **`GET /api/motions/{motion_id}/skeleton`** → 返回 `skeleton_strip.png`（源视频 6 帧 3D 骨架叠加诊断图）。
- **`GET /api/motions/{motion_id}/diagnostics`** → 返回定量重定向质量评分卡（`detection_rate`、`mean_tracking_err_cm`、`foot_skating_mm_s`、`limit_hit_rate`、`pose_backend`、`ik_backend`、`has_skeleton`）。

### 6.3 灵巧手抓取 v2 触觉力与手腕定位
- **`POST /api/hand/grasp_wrist`** (`{"x": 0.0, "y": 0.0, "z": 0.0}`) → 实时调节桌面抓取场景中的手腕空间偏移（米）。
- **`GET /api/hand/status`** 与 **`WS /ws/hand`** 新增 `finger_forces: {"thumb", "index", "mid", "ring", "pinky"}`（单位 N，来自 `mj_contactForce`）与 `wrist_target: [x, y, z]`。

### 6.4 具身智能交互学习实验室（Learning Lab）
- **`GET /api/learn/modules`** → 返回 6 大交互式具身学习实验模块与开源生态参考目录。
- **`POST /api/learn/launch/{module_id}`** → 自动配置 `SimStudio` / `GraspScene` 的模型、物理模式、参数、叠加层与交互指针模式，一键启动对应实时物理实验。
- **`POST /api/learn/ab_run`** (`{"module_id": str, "experiment_id"?: str, ...}`) → 运行物理 A/B 对照实验并返回曲线、指标与对比卡。
- **`POST /api/learn/coach`** / **`POST /api/learn/coach/stream`** (`{"module_id": str, "message": str, "history"?: [...], "experiment_result"?: {...}, "workspace_context"?: {...}}`) → 同步或流式 SSE 实验室导师对话（支持全部 31 个工具）。

---

## 7. 本地环境检测、一键部署与可扩展插件接口（Env Manager）

面向首次安装/克隆仓库的新用户与未来生态扩展，提供零依赖冷启动引导 (`scripts/bootstrap.py`) 与应用内环境检测及异步一键部署 API：

- **`GET /api/env/status`** (`?categories=runtime,packages&component_ids=...`)
  - 返回 `{"ok": true, "readiness": "ready"|"degraded"|"missing_required", "summary": {...}, "system": {...}, "mirror": {...}, "mirrors": [...], "categories": [...], "components": [...]}`。
  - 同时会在 `GET /api/health` 中附带精简字段 `env: {readiness, missing_required, missing_optional, warnings, total, active_job_id}`。
- **`GET /api/env/components`** → 返回当前已注册的所有环境检测与部署组件清单及镜像源列表。
- **`POST /api/env/mirror`** (`{"mirror": "tsinghua"|"aliyun"|"ustc"|"pypi"|"custom", "custom_url"?: "https://..."}`) → 切换后续 `pip` / 依赖部署使用的镜像源（仅接受合法 `http(s)://` URL）。
- **`POST /api/env/deploy`** (`{"component_id"?: str, "component_ids"?: [str], "mirror"?: str, "custom_mirror_url"?: str, "dry_run"?: false}`)
  - 仅执行白名单中已注册组件的 `deploy_fn`（不接受任意 shell 指令），启动后台异步任务并返回 `{"ok": true, "job": {...}}`；未知组件返回 `404`，不支持自动部署返回 `400`，已有非 dry-run 部署任务运行中返回 `409`。
- **`POST /api/env/deploy_all`** (`{"include_optional"?: false, "mirror"?: str, "custom_mirror_url"?: str, "dry_run"?: false}`) → 一键部署全部缺失且支持自动部署的组件。
- **`GET /api/env/jobs`** / **`GET /api/env/jobs/{job_id}`** → 查询部署任务列表或单个任务实时进度、日志流（`logs`）与部署后自动重检结果（`post_status`）。
- **`POST /api/env/jobs/{job_id}/cancel`** → 安全终止正在执行的部署子进程。
- **`WS /ws/env`** → 实时推送 `env_job` 日志与进度帧；支持上行 `{"kind": "status"}` / `{"kind": "watch", "job_id": "..."}`。
- **插件扩展接口**：外部模块可通过 `app_state.ensure_env().register(EnvComponentSpec(...))` 与 `register_mirror(...)` 动态注册新的机器人资产包、模型权重、仿真器或 CLI 工具，无需改动路由与前端抽屉即可自动进入检测与一键部署界面。

---

## 8. RL 训练、Sim2Real 部署检查、LeRobot 数据集与 MCP Agent

### 8.1 可插拔算力后端与双框架 RL 训练（`/api/rl/*`、`/api/rl/compute/*`）
支持 `local`（本机 CUDA/MPS/CPU）、`ssh`（自有 RTX/A100/H100 节点，仅接受 SSH Key / `identity_file` / `ssh-agent`，拒绝明文密码）与 `colab`（Google Colab GPU），并支持通过 `ComputeRegistry.register_provider(provider)` 注册自定义 `ComputeProvider` 插件。目标配置以 `0600` 权限保存在 `~/.config/mujolab/compute_targets.json`。

训练后端支持两种框架（通过 `framework` 字段切换）：
- `mjx`（默认）：JAX + MuJoCo MJX GPU 并行 PPO 训练。
- `pytorch_mjlab`：PyTorch + mjlab 训练后端，适合习惯 PyTorch 生态与自定义模块扩展的团队。

- **`GET /api/rl/frameworks`** → 返回可用强化学习训练框架列表与本地/远端就绪状态（`mjx`、`pytorch_mjlab`），包含默认框架、支持硬件与依赖说明。
- **`GET /api/rl/overview`** (`?force=false`) → 返回任务列表、历史运行记录、活跃训练作业、算力状态与部署策略列表。
- **`GET /api/rl/contract`** → 返回当前策略观测/动作空间契约定义。
- **`GET /api/rl/runs/{run_id}`** → 查询单次 RL 训练的曲线、超参、Sim2Sim 评估记录与导出产物。
- **`POST /api/rl/nl_plan`** (`{"instruction": str, "run_id"?: str}`) → 根据自然语言实验目标生成结构化奖励覆盖与训练方案。
- **`POST /api/rl/train/start`** (`{"task": "stand"|"walk"|"shanshenbu", "framework"?: "mjx"|"pytorch_mjlab", "compute_target"?: str, "iterations"?: int, "num_envs"?: int, "policy_id"?: str, "reward_overrides"?: {...}, "ref_npz"?: str, "gpu"?: "T4"|"L4"|"A100"|"H100", "keep_session"?: true}`) → 在指定算力目标与训练框架上启动 RL 训练（已有运行任务时返回 `409`）。
- **`POST /api/rl/train/stop`** (`{"stop_session"?: false}`) → 停止当前训练作业。
- **`POST /api/rl/colab/stop_session`** (`{"session": str}`) → 停止指定 Google Colab GPU 会话。
- **`POST /api/rl/eval/{run_id}`** (`{"vx"?: 0.0, "vy"?: 0.0, "yaw_rate"?: 0.0, "duration_sec"?: 5.0, "export_mp4"?: false}`) → 在真重力 MuJoCo 环境中运行 CPU Sim2Sim 评测。
- **`POST /api/rl/install/{run_id}`** (`{"policy_id"?: str}`) → 将训练产物安装至 `policies/` 目录。
- **`POST /api/rl/prepare_motion`** (`{"motion_id": str}`) → 将动作库轨迹预处理为模仿学习参考 `.npz` 资产。
- **`GET /api/rl/export/{run_id}`** → 直接下载该次运行的部署 `.zip` 压缩包。
- **`GET /api/rl/compute/targets`** → 返回 `{"ok": true, "default_target_id": "local", "targets": [...], "providers": [...]}`。
- **`POST /api/rl/compute/targets`** (`{"id": str, "name": str, "kind": "ssh"|"local"|"colab"|"custom", "host"?: str, "user"?: str, "port"?: 22, "identity_file"?: str, "remote_workdir"?: str, ...}`) → 新增或更新算力目标（严格校验主机名、路径与参数，拒绝选项注入与明文密码字段）。
- **`DELETE /api/rl/compute/targets/{target_id}`** → 删除用户自定义算力目标（内置 `local` / `colab` 不可删除，返回 `400`）。
- **`POST /api/rl/compute/probe`** (`{"target_id"?: str}`) → 探测单个或全部算力目标的实时连通性、GPU 显存、Python/JAX/MJX/PyTorch 就绪度。

### 8.2 Sim2Real 部署检查与真机部署包导出（`/api/sim2real/*`）
- **`GET /api/sim2real/targets`** → 列出 4 种真机部署 SDK 目标模板：
  - `generic_onnx`（50Hz 标准 ONNX Runtime 控制环）
  - `robotera_sdk`（星动纪元 L7 / XBot 低层 EtherCAT / UDP SDK）
  - `unitree_sdk2`（Unitree SDK2 CycloneDDS `rt/lowstate` / `rt/lowcmd`）
  - `ros2_control`（ROS 2 `rclpy` 控制节点）
- **`GET /api/sim2real/check/{run_id}`** / **`POST /api/sim2real/check/{run_id}`**
  - 执行 7 项定量部署检查：`onnx_integrity`（模型完整性与前向有限性）、`contract_alignment`（观测/动作契约对齐）、`upright_stability`（直立稳定性与躯干倾角）、`velocity_tracking`（速度追踪）、`torque_margin`（力矩余量与饱和率）、`disturbance_robustness`（外力抗扰与域随机化鲁棒性）、`safety_envelope`（安全限幅与急停阻尼）。
  - 返回 `{"ok": true, "run_id", "score", "grade", "verdict": "ready"|"conditional"|"incomplete"|"blocked", "ready", "physics_fingerprint", "gates": [...], "checks": [...], "summary", "safety_envelope", "recommendations"}`。
  - 每个检查项包含可读摘要字段 `measured_display`、`threshold_display` 与可执行修复动作 `fix_action`（`null | "run_eval" | "run_stress"`）。
- **`POST /api/sim2real/export/{run_id}`** (`{"target_sdk"?: "generic_onnx"|"robotera_sdk"|"unitree_sdk2"|"ros2_control"}`)
  - 打包自包含真机部署 `.zip` 至 `exports/sim2real_<run_id>_<target_sdk>_<ts>.zip`，内含 `policy.onnx`、`deploy_manifest.json`（含 SHA-256 与 MuJoCo 版本指纹）、`joint_mapping.yaml`、可独立运行的 `sim2real_runner.py`（内置 `SafetyGuard`、`HardwareBridge`、`DryRunMockBridge`、目标 SDK 适配桩与 `--self-test` 自检入口）以及 `VERIFICATION_REPORT.md`。

### 8.3 LeRobot 数据集导出与轨迹质量检查（`/api/dataset/lerobot/*`）
支持将动作库轨迹或隔离 `SimStudio` 仿真采样导出为 HuggingFace LeRobot 标准格式（`v2.1` 与 `v3.0`）`.zip` 压缩包（已安装 `pyarrow` 时输出 Apache Parquet，未安装时自动回退为 JSONL + NPZ 并保留完整 `meta/` 结构），并提供导出前的自动化轨迹质量检查。

- **`GET /api/dataset/lerobot/formats`** → 返回支持的 LeRobot 格式列表（`v2.1` / `v3.0`）、默认版本、`pyarrow_available`、`active_data_format`（`"parquet"` 或 `"jsonl+npz"`）与归档元数据文件清单。
- **`POST /api/dataset/lerobot/check`** (`{"motion_id": str}`) → 加载指定动作轨迹数组并检查数值有限性（NaN/Inf）、三阶加加速度（jerk）平滑度、关节限位饱和/越界率、静止帧比例与有效时长，返回 `{"ok": true, "motion_id", "model_id", "name", "quality": {"ok", "passed", "score", "grade", "metrics", "flagged_frames", "issues", "summary"}}`。
- **`POST /api/dataset/lerobot/export`** (`{"motion_id"?: str, "action_id"?: str, "duration_sec"?: 2.5, "fps"?: 30.0, "format_version"?: "v2.1"|"v3.0", "dataset_name"?: str, "task_description"?: str}`) → 将动作库轨迹或在线仿真采样打包为 LeRobot `v2.1` 或 `v3.0` `.zip` 文件（内含 `meta/info.json`、`meta/episodes.jsonl`、`meta/tasks.jsonl`、`meta/stats.json`、`meta/episodes_stats.jsonl`、`quality_report.json`、`README.md` 与 `data/chunk-000/episode_000000.{parquet|jsonl+npz}`）至 `exports/` 目录，返回 `{"ok": true, "dataset_name", "format_version", "data_format", "model_id", "filename", "path", "download_url", "size_bytes", "sha256", "frames", "fps", "duration_sec", "quality", "files"}`。

### 8.4 统一 Agent 工具注册表与 MCP Server（`/api/agent/*`）
- **`GET /api/agent/tools`** → 返回完整 **31 个工具**（12 个 `SIM_TOOLS` + 19 个 `RESEARCH_TOOLS`），同时提供 OpenAI function-calling schema（`tools`）与 MCP schema（`mcp_tools`）。
- **`POST /api/agent/execute`** (`{"tool": str, "arguments"?: {...}}`) → 同步执行任意已注册的仿真、RL、部署检查或数据集工具，返回结构化 JSON 结果。
- **`GET /api/agent/pipeline`** → 返回五阶段（`env` → `sim` → `compute` → `rl` → `sim2real`）实时状态快照。
- **`GET /api/agent/cli/providers`** → 自动探测本机已安装的 CLI Agent（`claude`、`gemini`、`codex`、`opencode`）并返回面向 Claude Code / Cursor / Claude Desktop / Gemini CLI / Codex CLI / Orca 的 MCP JSON 与通用 Shell CLI 配置。
- **`POST /api/agent/cli/probe`** (`{"agent_id": "claude"|"gemini"|"codex"|"opencode"}`) → 探测单个本机 CLI Agent 可用性与版本。
- **`POST /api/agent/cli/chat/stream`** (`{"agent_id"?: str, "message": str, "history"?: [...], "workspace_context"?: {...}, "model"?: str, "timeout_s"?: 180}`) → 免 API Key 调用本机已登录 CLI Agent，自动注入指向当前运行中 Studio 实例的 MCP 配置并以标准 SSE 流式返回（支持 `thinking` / `tool_call` / `tool_result` / `rich_card` / `state_sync` / `delta` / `done`）；工具调用通过 `live_server.json` / `MUJOLAB_STUDIO_URL` 实时同步驱动当前 3D 视口。
- **通用 Shell CLI（`scripts/agent_cli.py`）**：面向命令行与外部自动化脚本，自动发现运行中 Studio 实例（无 GUI 时自动回退进程内执行），支持 `status` / `tools` / `mcp-config` / `call <tool> '<json>'`。
- **Stdio MCP Server**：通过 `python -m studio.agent.mcp_server` 启动零额外依赖 JSON-RPC 2.0 MCP 服务（支持 `initialize`、`ping`、`tools/list`、`tools/call`、`--list-tools` 及多模态 `image` 内容块），供外部 Agent 直接调用全部 31 个工具。

#### 全部 31 个统一 MCP 工具清单

| 分类 | 数量 | 工具名称 |
| :--- | :---: | :--- |
| **实时仿真与物理实验 (`SIM_TOOLS`)** | 12 | `get_sim_telemetry`, `load_robot_model`, `set_pd_gains`, `set_physics_environment`, `set_control_mode`, `set_overlays`, `focus_camera_on_joint`, `play_action_or_motion`, `apply_push_perturbation`, `throw_physics_ball`, `run_ab_comparison`, `diagnose_motion_feasibility` |
| **环境与算力管理** | 3 | `inspect_local_environment`, `list_compute_targets`, `probe_compute_target` |
| **RL 规划、训练、评测与对比** | 6 | `propose_rl_experiment`, `start_rl_training`, `get_rl_training_status`, `run_sim2sim_evaluation`, `install_rl_policy`, `compare_rl_runs` |
| **视觉截图、诊断与工程检查** | 6 | `capture_sim_filmstrip`, `get_joint_diagnostics`, `run_policy_stress_suite`, `run_dr_robustness_sweep`, `audit_mjcf_asset`, `audit_sim2sim_contract` |
| **Sim2Real 部署检查与导出** | 2 | `check_sim2real_readiness`, `export_sim2real_bundle` |
| **LeRobot 数据集与轨迹质量** | 2 | `check_trajectory_quality`, `export_lerobot_dataset` |

---

## 9. v2.1 新增契约 — ACP 运行时、IDE PTY 终端、按需资产与 WebGL Ghost

### 9.1 标准 ACP 持久化多轮 Agent 运行时（`/api/agent/acp/*`）
基于 Agent Client Protocol（Stdio JSON-RPC 2.0）驱动持久化多轮 Agent 子进程，并自动挂载 MujoLab 31 工具 MCP 服务。内置支持 `agy` (`agy acp`)、`gemini` (`gemini --acp`)、`claude` (`claude-code-acp`)、`codex` (`codex-acp`)、`opencode` (`opencode acp`)，同时支持注册自定义 ACP Agent（配置文件以 `0600` 权限保存至 `~/.config/mujolab/acp_agents.json`）。

- **`GET /api/agent/acp/agents`** → 返回 `{ok, agents, default_agent_id, installed_count, live_studio_url}`（每个元素包含 `id`, `name`, `binary`, `installed`, `acp_supported`, `acp_command`, `version`, `install_hint`, `custom`, `protocol`）。
- **`POST /api/agent/acp/agents/custom`**
  - 注册/更新：`{"id": "my-agent", "name": "My ACP", "command": ["my-agent", "--acp"], "description"?: "..."}` → 返回 `{"ok": true, "agent": {...}}`（仅接受非空参数数组 `command`，禁止 shell 解释器与 shell 元字符）。
  - 删除：`{"action": "delete", "id": "custom:my-agent"}`（或 `"delete": true`）→ 返回 `{"ok": true, "deleted": true, "id": "..."}`。
- **`DELETE /api/agent/acp/agents/custom/{agent_id}`** → 删除指定自定义 ACP Agent，返回 `{"ok": true, "deleted": true, "id": "..."}`（不存在返回 `404`）。
- **`GET /api/agent/acp/sessions`** → 返回活跃 ACP 会话列表 `{ok, count, sessions}`（单实例上限 `16`）。
- **`POST /api/agent/acp/sessions`** (`{"agent_id"?: str, "auto_approve"?: false, "attach_mcp"?: true}`) → 启动并初始化持久化 ACP 会话，返回会话快照 `{ok, session_id, agent_id, agent_name, alive, auto_approve, config_options, models, modes, ...}`。
- **`POST /api/agent/acp/sessions/{session_id}/prompt`** (`{"message" | "prompt" | "text": str, "workspace_context"?: {...}, "timeout_s"?: 300}`) → 返回 `text/event-stream` SSE 事件流（兼容 `thinking` / `delta` / `tool_call` / `tool_result` / `permission_request` / `rich_card` / `state_sync` / `error` / `done`；会话已退出返回 `410`）。
- **`POST /api/agent/acp/sessions/{session_id}/permission`** (`{"request_id": str, "option_id"?: str, "cancelled"?: false, "deny"?: false, "allow_session"?: false}`) → 响应 Agent 发起的 `session/request_permission` 交互审批请求。
- **`POST /api/agent/acp/sessions/{session_id}/config`** (`{"config_id": str, "value": any}` 或简写 `{"model" | "mode" | "thought_level" | "auto_approve": ...}`) → 运行时切换模型、思考深度或权限模式（调用 `session/set_config_option` / `session/set_mode`）。
- **`POST /api/agent/acp/sessions/{session_id}/cancel`** → 向活跃回合发送 `session/cancel`，返回 `{"ok": true, "session_id": "...", "cancelled": true}`。
- **`DELETE /api/agent/acp/sessions/{session_id}`** → 终止 ACP 进程组并清理会话，返回 `{"ok": true, "session_id": "...", "closed": true}`。

### 9.2 内置 IDE PTY 终端与 CSWSH 安全隔离（`/api/terminal/*`、`WS /ws/terminal/{session_id}`）
> **安全模型（默认启用，仅在显式设置 `MUJOLAB_ENABLE_REMOTE_TERMINAL=1` 时放开远端访问）**：
> 1. `TerminalSecurityMiddleware` 隔离 `/api/terminal/*` 与 `/ws/terminal/*`，移除通配符 CORS 并附加 `Cache-Control: no-store`。
> 2. 强制校验本机回环客户端 IP、回环 `Host` 头（防 DNS 重绑定）与回环 `Origin` 头（防跨站 WebSocket 劫持 CSWSH）。
> 3. 所有变更型 REST 接口必须携带进程级随机令牌请求头 `X-MujoLab-Terminal-Token`；WebSocket 必须携带查询参数 `?token=<token>`（服务端使用 `secrets.compare_digest` 常量时间校验；未授权返回 HTTP `403` 或 WS 关闭码 `4403`）。

- **`GET /api/terminal/status`** → 返回 `{ok, enabled, remote_enabled, token, platform, pty_supported, active_sessions, max_sessions, install_hint?}`（Windows 未安装 `pywinpty` 时返回 `mujolab[terminal]` 安装提示）。
- **`GET /api/terminal/presets`** → 返回 `{ok, count, presets}`，涵盖本机 Shell（自动注入 `.venv/bin` 与 `MUJOLAB_STUDIO_URL`）、自动探测的 Agent TUI（`claude` / `agy` / `codex` / `gemini` / `opencode`）与已保存的 `ComputeRegistry` SSH 算力节点。
- **`GET /api/terminal/sessions`** → 返回 `{ok, count, active_sessions, max_sessions, sessions}`。
- **`POST /api/terminal/sessions`**（需 `X-MujoLab-Terminal-Token`；请求体 `{"preset"?: "shell", "cols"?: 120, "rows"?: 28, "title"?: str, "cwd"?: str, "command"?: [str], "initial_command"?: str}`）→ 创建新 PTY 会话并返回 `{ok, session_id, ws_path, session}`（达并发上限 `8` 返回 `429`，缺少 PTY 后端返回 `501`）。
- **`POST /api/terminal/sessions/{session_id}/resize`**（需 `X-MujoLab-Terminal-Token`；请求体 `{"cols": int, "rows": int}`）→ 调整 PTY 窗口尺寸。
- **`DELETE /api/terminal/sessions/{session_id}`**（需 `X-MujoLab-Terminal-Token`）→ 终止 PTY 进程组并返回 `{ok, deleted, active_sessions}`。
- **`WS /ws/terminal/{session_id}?token=<token>`**：
  - 连接建立后自动回放最多 `64 KB` 环形滚动缓冲：`{"type": "output", "data": "...", "replay": true}`。
  - 下行 JSON：`{"type": "output", "data": "..."}`、`{"type": "exit", "exit_code": int}`、`{"type": "pong"}`。
  - 上行 JSON：`{"type": "input", "data": "..."}`、`{"type": "resize", "cols": int, "rows": int}`、`{"type": "ping"}`。

### 9.3 零网格冷启动与按需模型拉取（`/api/models/{model_id}/fetch`）
- **`GET /api/models`** 新增字段：`ready_count`、`builtin_fallback`（指向 `mujolab_sandbox_biped`），每个模型项新增 `asset_ready`、`fetch_source`、`builtin`。
- **`GET /api/sim/state`** 新增字段：`using_builtin_fallback`、`requested_model_id`、`fallback_reason`、`builtin_model_id`。当请求的上游模型网格未下载时，`SimStudio` 启动自动回退至内置 21-DoF `models/builtin/mujolab_sandbox_biped.xml`；显式调用 `POST /api/sim/load` 加载未下载模型则返回 `409 Conflict`（`detail` 附带 `fetch_source` 与 `asset_ready: false`）。
- **`POST /api/models/{model_id}/fetch`** (`{"git_mirror"?: str, "dry_run"?: false, "force"?: false}`)
  - 串行拉取单个模型对应的上游开源仓库网格（对 `generated/*` 模型自动运行 `scripts/prepare_models.py`），刷新模型描述缓存并返回：
    ```json
    {
      "ok": true,
      "model_id": "robotera_l7",
      "source": "robotera_humanoid_lab",
      "dry_run": false,
      "downloaded": ["robotera_humanoid_lab"],
      "skipped": [],
      "prepared": false,
      "asset_ready": true,
      "logs": ["..."]
    }
    ```

### 9.4 Sim2Sim WebGL 实时渲染与参考动作 Ghost 叠加（`/api/policy/scene`、`WS /ws/policy?mode=webgl`）
- **`GET /api/policy/scene`** → 导出当前已加载 ONNX 策略对应机器人的 Three.js 场景清单（`{ok, model_id, scene_epoch, geoms, meshes, mesh_buffer: {url: "/api/policy/meshes.bin?e=<epoch>", ...}, robot_bounds, ...}`；未加载策略返回 `409`）。
- **`GET /api/policy/meshes.bin`**（可选 `?e=<scene_epoch>`）→ 返回 Gzip 压缩浮点顶点/索引二进制缓冲（`application/octet-stream`，带 `Content-Encoding: gzip`）。
- **`WS /ws/policy?mode=webgl`**（默认 `mode=mjpeg`，并支持连接后上行 `{"kind": "render_mode", "mode": "webgl" | "mjpeg"}` 动态切换）：
  - `webgl` 模式在纯 CPU 下提取 3D 姿态、接触反力与外力扰动矢量（零 OpenGL 开销，目标 45–60 Hz），推送 JSON：
    ```json
    {
      "type": "policy_webgl_frame",
      "t": 1734000000.0,
      "model_id": "robotera_l7",
      "scene_epoch": 1,
      "ngeom": 64,
      "geom_xpos_b64": "<float32-base64>",
      "geom_xmat_b64": "<float32-base64>",
      "ghost_geom_xpos_b64": "<float32-base64>",
      "ghost_geom_xmat_b64": "<float32-base64>",
      "com_xyz": [0.0, 0.0, 0.87],
      "cop_xyz": [0.0, 0.0, 0.0],
      "contacts": [],
      "perturb": {"active": false, "pos": [0.0, 0.0, 0.0], "force": [0.0, 0.0, 0.0]},
      "environment": {},
      "state": {}
    }
    ```
    其中 `ghost_geom_xpos_b64` 与 `ghost_geom_xmat_b64` 在策略附带参考轨迹（如 `ref_motion.npz`）时出现，用于前端 Three.js 半透明叠加显示参考动作 Ghost。
