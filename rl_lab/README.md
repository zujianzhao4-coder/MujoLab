# `rl_lab` — MuJoCo MJX RL Training & Sim2Sim Verification

`rl_lab` provides pure-JAX MuJoCo MJX PPO training, local full-STL CPU Sim2Sim verification, natural-language reward diagnosis, and an open ONNX policy contract for MujoLab (`studio/policy/runner.py`).

## Architecture

```text
models/robotera/l7/l7_29dof_neck_fixed.xml (full STL)
        │
        ▼ build_l7_mjx_xml.py
rl_lab/assets/l7_mjx.xml (primitive-collision MJX XML)
        │
        ▼ train_l7_mjx.py (12-DoF stand/walk) / train_l7_mimic.py (29-DoF DeepMimic)
        │ (local GPU or Colab GPU via colab_launcher.py)
        ▼
rl_lab/outputs/<policy_id>/
  ├── policy.onnx          # Ops-14 actor MLP with baked RunningMeanStd
  ├── policy_meta.json     # Control loop, joint order, PD gains, obs_adapter
  ├── metrics_history.json # Per-iteration training telemetry & reward breakdown
  └── sim2sim_eval.json    # Full-STL CPU MuJoCo benchmark report
        │
        ▼ eval_local.py / eval_shanshenbu.py  &  POST /api/rl/install/{run_id}
policies/<policy_id>/  ──►  studio/policy/runner.py (50 Hz closed-loop Sim2Sim)
```

### Module Layout

| File | Responsibility |
| :--- | :--- |
| `config.py` | Shared L7 12-DoF joint order, PD gains, control-loop constants, `RewardConfig`, and `build_policy_meta()`. |
| `build_l7_mjx_xml.py` | Builds `assets/l7_mjx.xml` from the original L7 XML with MJX-friendly primitive collision geoms. |
| `prepare_mimic_ref.py` | Converts a retargeted `trajectory.npz` into a 50 Hz heading-frame DeepMimic reference pack (`*.npz`). |
| `train_l7_mjx.py` | Pure-JAX MJX PPO trainer for 12-DoF `stand` and `walk` tasks with ONNX export and `[RL_TELEMETRY]` streaming. |
| `train_l7_mimic.py` | Pure-JAX MJX DeepMimic PPO trainer for 29-DoF whole-body motion tracking (`shanshenbu`). |
| `colab_launcher.py` | Automates Colab CLI GPU session provisioning, file upload, live log streaming, artifact download, and cleanup. |
| `eval_local.py` | Full-STL CPU Sim2Sim evaluator for 12-DoF locomotion policies (survival, tracking, progressive push sweep, optional MP4). |
| `eval_shanshenbu.py` | Dedicated 29-DoF DeepMimic Sim2Sim evaluator against `assets/shanshenbu_ref.npz` (joint RMSE, foot skating, push sweep). |
| `eureka_coach.py` | Natural-language training planner and telemetry-grounded reward diagnostic engine (optional DeepSeek API + deterministic fallback). |

## Quickstart Commands

All commands assume you are in the repository root and using the project virtual environment (`./.venv/bin/python`).

### 1. Build MJX XML (when robot XML changes)

```bash
./.venv/bin/python rl_lab/build_l7_mjx_xml.py
```

### 2. Launch Training on Colab GPU

Requires the `colab` CLI (`~/.local/bin/colab`) authenticated with your Google Colab account.

```bash
# 12-DoF push-resistant standing
./.venv/bin/python rl_lab/colab_launcher.py \
  --gpu L4 --task stand --iterations 120 --num-envs 2048 --install-policy

# 12-DoF omnidirectional walking
./.venv/bin/python rl_lab/colab_launcher.py \
  --gpu L4 --task walk --iterations 300 --num-envs 2048 --install-policy

# 29-DoF whole-body Shanshenbu DeepMimic
./.venv/bin/python rl_lab/colab_launcher.py \
  --gpu L4 --task shanshenbu --iterations 240 --num-envs 2048 --install-policy
```

You can also run the trainers directly on any local CUDA/JAX machine:

```bash
./.venv/bin/python rl_lab/train_l7_mjx.py --task stand --iterations 120 --out-dir rl_lab/outputs/l7_stand_local
./.venv/bin/python rl_lab/train_l7_mimic.py --task shanshenbu --iterations 240 --out-dir rl_lab/outputs/l7_shanshenbu_local
```

### 3. Run Local Full-STL Sim2Sim Evaluation

```bash
# Locomotion (stand / walk)
./.venv/bin/python rl_lab/eval_local.py rl_lab/outputs/l7_stand_v1 --duration 5.0

# 29-DoF DeepMimic (pass --no-mp4 to skip video export)
./.venv/bin/python rl_lab/eval_shanshenbu.py rl_lab/outputs/l7_shanshenbu_v1 --no-mp4
```

### 4. Natural-Language Planning & Reward Diagnosis

```bash
./.venv/bin/python rl_lab/eureka_coach.py "诊断上一轮策略，减少脚底打滑并提高抗推能力"
```

## Custom Robot & ONNX Integration Contract

Any external RL framework (Isaac Gym, Isaac Lab, MuJoCo Playground, MJX, legged_gym, humanoid-gym) can run closed-loop Sim2Sim inside Studio by supplying two files:

1. `policy.onnx` — opset-14 ONNX graph taking `obs: float32[batch, obs_dim]` and returning `action: float32[batch, action_dim]` (optional recurrent state inputs `h_in`, `c_in` are also supported). Bake observation `RunningMeanStd` normalization directly into the ONNX graph.
2. `policy_meta.json` — declares the robot model, observation adapter, scaling factors, joint order, and PD gains.

### Control Law (`studio/policy/runner.py`)

At `control_hz` (default 50 Hz, `sim_dt = 0.002`, `decimation = 10`), the runner clips raw network output to `[-clip_actions, clip_actions]` and applies joint PD control at every physics substep:

```text
target_q = action * action_scale + default_dof_pos
tau      = clip((target_q - q) * kps - dq * kds, -tau_limit, tau_limit)
```

Uncontrolled upper-body joints (when training a lower-body 12-DoF policy on a 29-DoF robot) are passively held around their default pose with `kp = 80.0`, `kd = 4.0`.

### Observation Adapters (`obs_adapter`)

Let `N = action_dim`. Each single-step vector has `single_obs_dim = 11 + 3 * N`, stacked over `frame_stack` consecutive control steps (`obs_dim = single_obs_dim * frame_stack`):

- **`unitree_rl_gym`** (default for `rl_lab` and `legged_gym`):
  `[base_ang_vel * ang_vel_scale (3), projected_gravity (3), cmd * cmd_scale (3), (q - default_dof_pos) * dof_pos_scale (N), dq * dof_vel_scale (N), last_action (N), sin(2*pi*phase) (1), cos(2*pi*phase) (1)]`
- **`humanoid_gym`** (compatible with RobotEra XBot-L `humanoid-gym`):
  `[sin(2*pi*phase) (1), cos(2*pi*phase) (1), cmd * cmd_scale (3), (q - default_dof_pos) * dof_pos_scale (N), dq * dof_vel_scale (N), last_action (N), base_ang_vel * ang_vel_scale (3), base_euler_rpy (3)]`

### Minimal `policy_meta.json` Template

```json
{
  "policy_id": "my_custom_l7_policy",
  "name": "Custom L7 Locomotion Policy",
  "model_id": "robotera_l7",
  "obs_adapter": "unitree_rl_gym",
  "obs_dim": 141,
  "single_obs_dim": 47,
  "frame_stack": 3,
  "action_dim": 12,
  "control_hz": 50.0,
  "sim_dt": 0.002,
  "decimation": 10,
  "cycle_time": 0.7,
  "action_scale": 0.25,
  "ang_vel_scale": 0.25,
  "dof_pos_scale": 1.0,
  "dof_vel_scale": 0.05,
  "cmd_scale": [2.0, 2.0, 1.0],
  "clip_obs": 18.0,
  "clip_actions": 10.0,
  "tau_limit": 350.0,
  "joint_names": [
    "left_hip_roll_joint", "left_hip_yaw_joint", "left_hip_pitch_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_roll_joint", "right_hip_yaw_joint", "right_hip_pitch_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"
  ],
  "default_dof_pos": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  "kps": [200, 150, 250, 250, 40, 40, 200, 150, 250, 250, 40, 40],
  "kds": [10, 8, 12, 12, 4, 4, 10, 8, 12, 12, 4, 4],
  "cmd_default": [0.4, 0.0, 0.0],
  "base_body": "pelvis",
  "left_foot_body": "left_ankle_roll_link",
  "right_foot_body": "right_ankle_roll_link"
}
```

## HTTP API Endpoints

Studio exposes the RL cockpit and ONNX policy contract on `http://127.0.0.1:8765`:

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/rl/overview` | Colab GPU status, active job telemetry, local runs, ablation table, installed policies. |
| `GET` | `/api/rl/contract` | Machine-readable ONNX / `policy_meta.json` / CLI / API integration spec. |
| `GET` | `/api/rl/runs/{run_id}` | Full `policy_meta.json`, sanitized `metrics_history.json`, and `sim2sim_eval.json`. |
| `POST` | `/api/rl/nl_plan` | Convert natural-language instruction (+ optional `run_id`) into a training/Eureka plan. |
| `POST` | `/api/rl/train/start` | Launch a background Colab GPU training run with live telemetry streaming. |
| `POST` | `/api/rl/train/stop` | Stop the active training job (optionally stopping the Colab session). |
| `POST` | `/api/rl/colab/stop_session` | Stop a named Colab GPU session (`{"session": "l7-rl-lab"}`). |
| `POST` | `/api/rl/eval/{run_id}` | Run local CPU Sim2Sim evaluation (`eval_local.py` or `eval_shanshenbu.py`). |
| `POST` | `/api/rl/install/{run_id}` | Copy `policy.onnx` and `policy_meta.json` into `policies/<policy_id>/`. |
| `POST` | `/api/policy/upload` | Upload `.onnx` + optional `policy_meta.json`; persists to `policies/<policy_id>/` by default when `meta_file` is supplied. |
| `GET` | `/api/policy/list` | List all installed ONNX policies available in Studio. |

### Examples

```bash
# Fetch machine-readable contract
curl -s http://127.0.0.1:8765/api/rl/contract | jq .

# Upload & persist a custom ONNX policy
curl -X POST http://127.0.0.1:8765/api/policy/upload \
  -F "onnx_file=@policy.onnx" \
  -F "meta_file=@policy_meta.json"

# Start a Colab RL training run with reward overrides
curl -X POST http://127.0.0.1:8765/api/rl/train/start \
  -H "Content-Type: application/json" \
  -d '{"task":"stand","gpu":"L4","iterations":120,"policy_id":"l7_stand_custom","reward_overrides":{"w_upright":3.5}}'
```
