# Third-Party Model Assets & Licenses

本项目自身代码采用根目录 [LICENSE](../LICENSE)（MIT License）。`models/` 目录下收录了 21 个来自 Robotera（星动纪元）、Google DeepMind `mujoco_menagerie` 及社区开源仓库的机器人仿真模型；各模型资产版权及开源许可归原仓库所有。

## 1. 模型来源与许可证总表（共 21 个）

| # | `model_id` | 模型名称 | 厂商 / 机构 | 上游仓库 | 登记许可 | 本地许可文件 / 备注 |
|---:|---|---|---|---|---|---|
| 1 | `robotera_l7` | 星动纪元 L7 (29-DoF 人形) | Robotera 星动纪元 | [roboterax/humanoid-lab](https://github.com/roboterax/humanoid-lab) | Apache-2.0 | `models/robotera/l7/`（目录下无独立 LICENSE 文件，按上游仓库登记为 Apache-2.0） |
| 2 | `robotera_star1` | 星动纪元 STAR1 (55-DoF 含手人形) | Robotera 星动纪元 | [roboterax/models](https://github.com/roboterax/models) | BSD-3-Clause | [models/robotera/star1/LICENSE](../models/robotera/star1/LICENSE) (`BSD 3-Clause License`, Copyright (c) 2024, RobotEra) |
| 3 | `robotera_xbot_l` | 星动纪元 XBot-L (全尺寸双足) | Robotera 星动纪元 | [roboterax/humanoid-gym](https://github.com/roboterax/humanoid-gym) | BSD-3-Clause | `models/robotera/xbot_l/`（目录下无独立 LICENSE 文件，按上游仓库登记为 BSD-3-Clause） |
| 4 | `robotera_xhand_left` | 星动纪元 XHAND1 Pro-U 左手 | Robotera 星动纪元 | [roboterax/xhand1-pro-u](https://github.com/roboterax/xhand1-pro-u) | MIT | [models/robotera/xhand1_pro_u/LICENSE](../models/robotera/xhand1_pro_u/LICENSE) (`MIT License`, Copyright 2026 Beijing Xingdongjiyuan Co. Ltd.) |
| 5 | `robotera_xhand_right` | 星动纪元 XHAND1 Pro-U 右手 | Robotera 星动纪元 | [roboterax/xhand1-pro-u](https://github.com/roboterax/xhand1-pro-u) | MIT | [models/robotera/xhand1_pro_u/LICENSE](../models/robotera/xhand1_pro_u/LICENSE) (`MIT License`, Copyright 2026 Beijing Xingdongjiyuan Co. Ltd.) |
| 6 | `unitree_g1` | 宇树 Unitree G1 | Unitree 宇树科技 | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | BSD-3-Clause | [models/menagerie/unitree_g1/LICENSE](../models/menagerie/unitree_g1/LICENSE) (Unitree Robotics BSD-3-Clause) |
| 7 | `unitree_h1` | 宇树 Unitree H1 | Unitree 宇树科技 | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1) | BSD-3-Clause | [models/menagerie/unitree_h1/LICENSE](../models/menagerie/unitree_h1/LICENSE) (Unitree Robotics BSD-3-Clause) |
| 8 | `booster_t1` | 加速进化 Booster T1 | Booster Robotics 加速进化 | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/booster_t1) | Apache-2.0 | [models/menagerie/booster_t1/LICENSE](../models/menagerie/booster_t1/LICENSE) (Apache-2.0) |
| 9 | `fourier_n1` | 傅利叶 Fourier N1 | Fourier 傅利叶 | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/fourier_n1) | Apache-2.0 / MIT | [models/menagerie/fourier_n1/LICENSE](../models/menagerie/fourier_n1/LICENSE) 为 Apache-2.0（`registry.py` 登记为 MIT） |
| 10 | `fourier_gr2` | 傅利叶 Fourier GR2 | Fourier 傅利叶 | [FFTAI/Wiki-GRx-Models](https://github.com/FFTAI/Wiki-GRx-Models) | GPL-3.0 / MIT | [models/community_vendors/fourier_gr2/LICENSE](../models/community_vendors/fourier_gr2/LICENSE) 为 GNU GPL v3（`registry.py` 登记为 MIT） |
| 11 | `agibot_x2` | 智元灵犀 AgiBot X2-Ultra | AgiBot 智元机器人 | [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) | MulanPSL-2.0 / Apache-2.0 | [models/community_vendors/agibot_x2/LICENSE](../models/community_vendors/agibot_x2/LICENSE) 为木兰宽松许可证第 2 版（MulanPSL-2.0）；`registry.py` 登记为 Apache-2.0 |
| 12 | `agility_cassie` | Agility Cassie 双足 | Agility Robotics | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/agility_cassie) | BSD-3-Clause | [models/menagerie/agility_cassie/LICENSE](../models/menagerie/agility_cassie/LICENSE) (Agility Robotics MIT-style / BSD-style 文本) |
| 13 | `shadow_hand` | Shadow Dexterous Hand (右手) | Shadow Robot | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/shadow_hand) | Apache-2.0 | [models/menagerie/shadow_hand/LICENSE](../models/menagerie/shadow_hand/LICENSE) (Apache-2.0) |
| 14 | `allegro_hand` | Wonik Allegro Hand (右手) | Wonik Robotics | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/wonik_allegro) | BSD-2-Clause | [models/menagerie/wonik_allegro/LICENSE](../models/menagerie/wonik_allegro/LICENSE) (Copyright (c) 2016, SimLab, BSD-2-Clause) |
| 15 | `leap_hand` | LEAP Hand (右手) | CMU / LEAP | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/leap_hand) | MIT | [models/menagerie/leap_hand/LICENSE](../models/menagerie/leap_hand/LICENSE) (MIT, Copyright 2023 Ananye Agarwal) |
| 16 | `aloha` | ALOHA 双臂操作工作站 | Google DeepMind / Stanford | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha) | BSD-3-Clause | [models/menagerie/aloha/LICENSE](../models/menagerie/aloha/LICENSE) (Copyright (c) 2023, Trossen Robotics, BSD-3-Clause) |
| 17 | `franka_panda` | Franka Emika Panda 机械臂 | Franka Robotics | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) | Apache-2.0 | [models/menagerie/franka_emika_panda/LICENSE](../models/menagerie/franka_emika_panda/LICENSE) (Apache-2.0) |
| 18 | `unitree_go2` | 宇树 Unitree Go2 四足 | Unitree 宇树科技 | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2) | BSD-3-Clause | [models/menagerie/unitree_go2/LICENSE](../models/menagerie/unitree_go2/LICENSE) (Unitree Robotics BSD-3-Clause) |
| 19 | `spot` | Boston Dynamics Spot 四足 | Boston Dynamics | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/boston_dynamics_spot) | BSD-3-Clause | [models/menagerie/boston_dynamics_spot/LICENSE](../models/menagerie/boston_dynamics_spot/LICENSE) (Clearpath Robotics BSD-3-Clause) |
| 20 | `anymal_c` | ANYbotics ANYmal C 四足 | ANYbotics | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/anybotics_anymal_c) | BSD-3-Clause | [models/menagerie/anybotics_anymal_c/LICENSE](../models/menagerie/anybotics_anymal_c/LICENSE) (ANYbotics AG BSD-3-Clause) |
| 21 | `crazyflie_2` | Bitcraze Crazyflie 2 无人机 | Bitcraze | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/bitcraze_crazyflie_2) | MIT | [models/menagerie/bitcraze_crazyflie_2/LICENSE](../models/menagerie/bitcraze_crazyflie_2/LICENSE) (MIT, Copyright (c) 2024 whoenig) |

## 2. 上游整合说明

- `models/menagerie/` 整体汇总许可与上游说明见 [models/menagerie/LICENSE](../models/menagerie/LICENSE) 与 [models/menagerie/README.md](../models/menagerie/README.md)。
- 对 `robotera_star1`、`robotera_xbot_l`、`robotera_xhand_left`、`robotera_xhand_right`、`fourier_gr2` 的路径与 MuJoCo 4.x 兼容性预处理由 `scripts/prepare_models.py` 生成至 `generated/`，不修改 `models/` 内原始许可证文件。
- 分发或公开部署时，请遵守对应模型目录内 `LICENSE` 文件与上游仓库条款（特别是 GPL-3.0 与 MulanPSL-2.0 条款）。

## 3. 内置预训练 RL 策略来源与许可证

| `policy_id` | 对应模型 | 上游仓库与 Commit | 原始权重路径 | 登记许可 | 观测 / 动作 / 控制频率 |
|---|---|---|---|---|---|
| `xbot_l_walk_v1` | `robotera_xbot_l` | [roboterax/humanoid-gym](https://github.com/roboterax/humanoid-gym) (`ae46e201c85a2b17e7f2cea59a441dae7ea88a8f`) | `logs/XBot_ppo/exported/policies/policy_example.pt`（无修改权重数值，仅以 TorchScript -> ONNX opset 14 导出至 `policies/xbot_l_walk_v1/policy.onnx`） | `BSD-3-Clause` (Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD.) | `obs_dim=705` (15×47 `humanoid_gym` 栈), `action_dim=12`, `control_hz=100.0` (`sim_dt=0.001, decimation=10`), `action_scale=0.25`, PD `kps=[200,200,350,350,15,15]*2` / `kds=[10]*12` |

- 导出脚本与协议定义见 `policies/xbot_l_walk_v1/policy_meta.json` 与 `cloud/02_Humanoid_RL_Train_to_ONNX.ipynb`。
- 运行环境严格采用真实重力 `gravity = [0, 0, -9.81]` 与自由浮动基座，无任何运动学锁定或托举力。
