# Robotera MuJoCo Studio — REST & WebSocket API 契约

本文档为 Stage 1 冻结契约，用于前后端并行对齐。所有已有接口保持 100% 向后兼容；新增接口为路线 A（GVHMR 导入、多机对比 PK、XHAND 桌面抓方块）与路线 B（真物理 Sim2Sim ONNX 策略）及通用导出目录访问。

---

## 1. 已有接口（100% 向后兼容）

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
  - `visual_preset`: `"studio_dark"`（默认，暗黑科技展台）/ `"gallery_light"`（暖白美术馆展厅）/ `"cyber_neon"`（赛博科技光效）/ `"classic_raw"`（原始工程视图）
  - `color_scheme`: `"star_titanium"`（默认，星动极简白钛）/ `"night_carbon"`（暗夜碳纤黑）/ `"space_silver"`（太空银灰）
  - `camera_mode`: `"static"`（默认，静止手动）/ `"orbit"`（缓慢环绕）/ `"hero"`（英雄低机位仰拍）/ `"tracking"`（自动跟踪）
- `POST /api/sim/export_mp4` (`{aspect_ratio?: "16:9"|"9:16"|"4:3"|"preview", duration_sec?: 4.0, fps?: 24, camera_mode?, visual_preset?, color_scheme?, material_override?, motion_id?, action_id?, reveal_finder?: false}`) → `{ok, path, filename, frames, fps, duration_sec, size_bytes, width, height, aspect_ratio, visual_preset, color_scheme, camera_mode, model_id, ...}`
  - 注：`"9:16"` 输出 `1080×1920`（竖屏自动微调取景距离）；`"16:9"` 输出 `1920×1080`。
- `POST /api/sim/launch_3d` (`{model_id?}`) → `{ok, model_id, pid, argv, running, log}`
- `WS /ws/sim`：
  - 上行 JSON：`{type: "camera"|"action"|"params"|"mode"|"joints"|"load"|"visual"|"nl", ...}`
  - 下行 JSON：`{type: "sim_frame", t, frame_jpeg, model_id, model_name, robot_type, control_mode, params, active_action, base_z, fell, finite, camera, visual, steps, joint_values}`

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
- `POST /api/hand/launch_3d` (`{model_id?, mode?, smoothing?}`)
- `WS /ws/hand` → `{type: "hand_frame", t, status, gesture_jpeg, hand_jpeg, state, calibration_samples, grasp_scene, grasp_contacts}`

### 1.4 动作库与示例视频（Motions & Examples）
- `GET /api/examples` → `{count, examples: [{name, stem, size_bytes, url}]}`
- `GET /api/examples/{name}` → `video/mp4` FileResponse
- `POST /api/motions/extract` (multipart form: `file?`, `example_name?`, `model_id`, `motion_name?`, `target_fps?`, `smooth_window?`) → `{ok, job}`
- `GET /api/motions/jobs/{job_id}` → `MotionJob` dict
- `GET /api/motions` → `{count, motions, jobs}`
- `POST /api/motions/{motion_id}/play` (`{mode?, speed?, loop?}`)
- `GET /api/motions/{motion_id}/preview` (`?frames=6&height=360&width=480&azimuth=90&elevation=-8&image=false`)
- `DELETE /api/motions/{motion_id}`
- `GET /api/jobs` → `{jobs}`

### 1.5 自然语言控制台（NL）
- `GET /api/nl/config`
- `POST /api/nl/config`
- `POST /api/nl/command` (`{text | command, use_llm?}`)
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
  - 请求 JSON：`{"duration_sec": 4.0, "fps": 24, "reveal_finder": true, "aspect_ratio": "16:9", "camera_mode": "static", "visual_preset": null, "color_scheme": null, "material_override": null}`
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
- **`POST /api/policy/upload`** (`multipart/form-data`: `onnx_file`, `meta_file?`) → 上传自定义 `.onnx`（及可选 `meta.json`）并加载，返回 `{"ok": true, "policy_id": "...", ...state}`。
- **`POST /api/policy/start`** → 启动策略闭环步进
- **`POST /api/policy/pause`** → 暂停闭环步进
- **`POST /api/policy/reset`** → 重置到策略初始站姿与环境状态
- **`POST /api/policy/stop`** → 停止策略闭环
- **`POST /api/policy/command`** (`{"vx": 0.5, "vy": 0.0, "yaw_rate": 0.0}`) → 更新期望速度指令
- **`POST /api/policy/push`** (`{"force_n": 80.0, "direction_deg": 0.0, "duration_s": 0.15}`) → 向躯干施加真实物理外力脉冲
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

- **`GET /api/cloud/status`**
  - 检测本机 `rclone` 与 `gdrive-main:` remote 状态及近期导出列表：
  - 响应：`{"ok": true, "rclone_available": true, "rclone_path": "/opt/homebrew/bin/rclone", "gdrive_main_ready": true, "remotes": ["gdrive-main:"], "remote_clips_dir": "gdrive-main:CreatorHub/03_Ready_Clips/", "remote_bundles_dir": "gdrive-main:CreatorHub/02_Scene_Bundles/", "reason": "", "recent_exports": [...]}`
- **`POST /api/export/scene_bundle`**
  - 请求 JSON：`{"name": null, "duration_sec": 3.0, "fps": 30, "aspect_ratio": "16:9", "camera_mode": null, "visual_preset": null, "color_scheme": null, "motion_id": null, "action_id": null, "upload_to_cloud": false}`
  - 导出包含 `body_xpos (T, nbody, 3)`、`body_xquat (T, nbody, 4)`、`body_names`、`qpos`、`fps`、`metadata_json` 的 6-DoF `.npz` 至 `exports/bundles/`（若 `upload_to_cloud=true` 且 `gdrive-main:` 可用则自动同步至 `gdrive-main:CreatorHub/02_Scene_Bundles/`）。
  - 响应：`{"ok": true, "path": "exports/bundles/<name>_<ts>.npz", "filename": "<name>_<ts>.npz", "frames": 90, "fps": 30.0, "nbody": 30, "cloud_synced": false, "remote_path": null, "message": "..."}`
- **`POST /api/cloud/sync_clip`**
  - 请求 JSON：`{"filename": "..."}` 或 `{"filenames": ["..."]}`（均省略时默认同步最新导出 MP4）
  - 同步至 `gdrive-main:CreatorHub/03_Ready_Clips/`：
  - 响应：`{"ok": true, "synced_files": [{"filename": "...", "ok": true, "remote_path": "gdrive-main:CreatorHub/03_Ready_Clips/...", "message": "..."}], "remote_dir": "gdrive-main:CreatorHub/03_Ready_Clips/", "message": "..."}`
