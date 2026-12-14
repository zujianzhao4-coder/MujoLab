# 云端算力与本地 Mac 分工实战指南

本指南说明如何将 **重算力 GPU 任务（GVHMR 视频提姿、Isaac Gym RL 训练）** 与 **本地 Apple Silicon / Mac 任务（Mink 微分 IK、MuJoCo 真物理 Sim2Sim、多机 PK、XHAND 遥操与 MP4 导出）** 高效拆分，最大化省钱与迭代效率。

---

## 1. 任务分工总表

| 步骤 | 执行位置 | 推荐硬件 / 环境 | 预期耗时 | 显存 / 内存需求 | 产出的标准协议文件 |
|---|---|---|---|---|---|
| 1. 视频提姿 (`01_GVHMR_Video_to_SMPLX.ipynb`) | **云端 GPU** (Colab / GCP / RunPod) | NVIDIA T4 16GB（Colab 免费版可用）或 L4 24GB | 1–3 分钟（含环境初始化；单段 10s 视频推理约 15–30s） | 8–12 GB VRAM | `gvhmr_motion.npz`（含 `joints_3d`, `body_pose`, `global_orient`, `transl`, `fps`） |
| 2. L1 微分 IK 重定向与烧录 | **Mac 本地** (`POST /api/motions/import_npz`) | CPU（Apple Silicon / x86）+ `mink 1.4.0` + `daqp` | 0.6–4 秒 / 90 帧 | < 500 MB RAM | `motions/<name>_<model_id>/` (`trajectory.npz`, `metadata.json`, `keyframe.xml`) |
| 3. 多机同屏对比 PK & MP4 导出 | **Mac 本地** (`MultiRobotArena`) | CPU + OpenGL 离屏渲染 | 实时 12–24 FPS | < 1 GB RAM | `exports/arena_<ts>.mp4` |
| 4. XHAND 桌面抓方块遥操 & 导出 | **Mac 本地** (`GraspSceneManager`) | CPU + 摄像头 / Browser / 合成手势 | 实时 15–30 FPS | < 500 MB RAM | `exports/hand_<ts>.mp4` |
| 5. L2 强化学习策略训练 (`02_Humanoid_RL_Train_to_ONNX.ipynb`) | **云端 GPU** (Colab Pro / GCP L4 / A100 / AutoDL) | L4 24GB / RTX 4090 24GB / A100 40GB（T4 16GB 可跑 `num_envs=2048`） | 15–45 分钟（1500–3000 PPO iters） | 12–20 GB VRAM（4096 envs） | `policy.onnx` + `policy_meta.json` |
| 6. L2 真重力 Sim2Sim 策略部署与抗推验收 | **Mac 本地** (`PolicyRunner` / `POST /api/policy/*`) | CPU + `onnxruntime` + MuJoCo 4.0.1 (`gravity=-9.81`) | 实时 50–100 Hz（单帧推理 < 0.3 ms） | < 400 MB RAM | `exports/policy_<ts>.mp4` |

---

## 2. 常见 GPU 规格与成本建议

| 云端 GPU | 显存 | 适合场景 | 省钱实战建议 |
|---|---|---|---|
| **T4 (16 GB)** | 16 GB | 运行 `01_GVHMR_Video_to_SMPLX.ipynb` 绰绰有余；`02_Humanoid_RL_Train_to_ONNX.ipynb` 需设 `--num_envs 2048` | Colab 免费层即可跑 GVHMR 提姿；一次把多段手机视频批量提姿导出 `.npz` 再释放实例 |
| **L4 (24 GB)** | 24 GB | 性价比最高的全能卡：`humanoid-gym` 4096 并行环境 + GVHMR 全通 | Colab Pro / GCP Spot L4 约 $0.25–$0.70/hr；先用 100 iters 冒烟验证 reward，再跑 3000 iters |
| **A100 (40 GB / 80 GB)** | 40+ GB | 大规模地形课程学习 / `unitree_rl_gym` 多任务并行 | 训练完立即在最后一个单元格导出 `policy.onnx` + `policy_meta.json` 下载，避免闲置计费 |

---

## 3. 省钱与避坑实战要点

1. **只传轻量协议包，不传大体积镜像**：云端只把几十 KB–几 MB 的 `gvhmr_motion.npz` 或 `policy.onnx` + `policy_meta.json` 下载回 Mac；所有 MuJoCo XML、Mesh 渲染和 3D 展示全部留在本地。
2. **本地预验不花一分云端钱**：在把动作送入云端 RL 训练前，先用本地 `POST /api/motions/import_npz` + `MultiRobotArena` 检查关节限位触顶率（`limit_hit_rate`）与膝关节摆幅。
3. **固定观测与 PD 契约**：导出 ONNX 时务必同时导出匹配的 `policy_meta.json`（含 `obs_adapter`, `obs_dim`, `single_obs_dim`, `frame_stack`, `action_scale`, `kps`, `kds`, `joint_names`），保证本地 `PolicyRunner` 在真实重力 `-9.81` 下零误差复现。
4. **本地推理不需要 PyTorch**：Mac 本地 `.venv` 只依赖 `onnxruntime` 即可 100 Hz 闭环推理（单步 < 0.3 ms），避免本地安装重型 CUDA/Torch 栈导致的依赖冲突。
