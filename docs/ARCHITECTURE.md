# System Architecture — MujoLab

## 1. Layered Overview

```mermaid
flowchart LR
    EXT["External AI Agents (Claude Code / Codex / Cursor)"] <-->|"JSON-RPC 2.0 MCP (stdio)"| MCP["MCP Server (studio/agent/mcp_server.py)"]
    UI["Web / Native App (React 19 + Three.js, built from frontend/ to web/)"] <-->|"REST + WebSockets + SSE"| API["FastAPI Server (studio/api/)"]
    MCP --> AGENT["Unified Tool Registry (studio/agent/research_tools.py + studio/nl/tools.py)"]
    API --> AGENT
    API --> SIM["SimStudio Engine (studio/sim/engine.py)"]
    API --> LEARN["Learning Lab Curriculum (studio/sim/curriculum.py)"]
    API --> MOTION["GMR Retargeting & Pose Backends (studio/retarget/)"]
    API --> HAND["Hand Teleop & Tabletop Grasp (studio/teleop/)"]
    API --> POLICY["ONNX Real-Gravity Sim2Sim (studio/policy/)"]
    AGENT --> ENV["Env Manager (studio/core/env_manager.py)"]
    AGENT --> RL["RL Manager & BYOGPU Compute (studio/rl/manager.py, compute.py)"]
    AGENT --> S2R["Sim2Real Gate & Exporter (studio/rl/sim2real.py)"]
    SIM --> GL["Single Dedicated OpenGL Thread (AppState._gl_loop)"]
    HAND --> GL
    SIM --> MJ["MuJoCo 4.x + Mink QP-IK (daqp)"]
    MOTION --> MJ
    POLICY --> MJ
```

## 2. Single-Thread OpenGL Discipline

On macOS Apple Silicon, OpenGL contexts are thread-affine and mixing an `OffscreenRenderer` compiled for one `MjModel` with the `MjData` of another causes immediate `SIGSEGV`.

- `AppState._gl_loop` (`studio/api/state.py`) owns **all** long-lived `OffscreenRenderer` instances on one dedicated thread (`mujoco-gl`).
- Every render step acquires `studio.lock`, verifies `id(studio.model)` matches the cached renderer, recreates the renderer atomically on model switch, advances physics, and renders with active `StudioLookConfig` + `MjvOption` physics overlays.

## 3. Menagerie-Grade Dexterous Hand Pipeline (`scripts/prepare_models.py`)

Raw upstream CAD URDFs (e.g., XHand1 Pro-U's 470,000-triangle meshes) generate dozens of deep self-contacts at rest and explode under contact physics.

1. `build_xhand_clean_mjcf()` preserves all 50 visual STL meshes in **`group=2, contype=0, conaffinity=0`** for faithful visual rendering.
2. Replaces finger/palm collision hulls with slim primitive capsules & palm boxes in **`group=3, contype=1, conaffinity=1, condim=4`** leaving >9 mm inter-finger air gaps.
3. Explicitly inserts `<contact><exclude>` pairs between parent/child links and adjacent MCP knuckles, adds fingertip `<site>` markers, joint damping/armature, and 20 calibrated `<position>` actuators.
4. `GraspSceneManager` mounts the clean MJCF cleanly above a `z=0` tabletop and measures per-finger contact forces (`mj_contactForce`) in real time.

## 4. GMR-Style Video Pose & Retargeting Pipeline (`studio/retarget/`)

1. **Pluggable 3D Pose Extraction (`pose_backends.py`)**:
   - `mediapipe_heavy` (`model_complexity=2`, default, offline-ready on Apple Silicon)
   - `rtmw3d` (OpenMMLab `rtmlib` 133-pt ONNX WholeBody 3D with primary-person locking & graceful fallback)
   - Captures a 6-frame `skeleton_strip.png` diagnostic overlay directly from source frames.
2. **Anatomical Bone-Scaled IK (`video_retarget.py` + `ik_solver.py`)**:
   - Measures the target robot's exact resting bone lengths (`r_pelvis_half_w`, `r_thigh`, `r_shin`, `r_torso`, `r_sh_half_w`, `r_upper_arm`, `r_forearm`) from `qpos0`.
   - Constructs absolute reachable 3D task targets in the robot's heading frame (`R_head`) — no frame-0 posture subtraction — paired with SE(3) pelvis/torso orientation and ground-level foot orientation.
   - Solves per-frame QP-IK via `mink` (`daqp`) with MuJoCo DLS-IK fallback, Savitzky-Golay smoothing, exact lowest-vertex ground alignment, and anti-foot-skating contact lock.

## 5. Interactive 3D Viewport Pipeline (`studio/sim/engine.py`)

- **Camera Basis & Raycast Picking**: `_camera_basis()` computes exact `(cam_pos, fwd, right, up, dist)` matching the last rendered `MjvCamera`. `pick_body(relx, rely)` casts an exact perspective ray through `mujoco.mj_ray` (`flg_static=0`) with a soft angular fallback for thin links.
- **Physical Perturbation (`drag_perturb`)**: Projects viewport drag deltas into camera-plane 3D world forces applied via `data.xfrc_applied`, automatically transitioning from `standing_hold` to `pd_servo` for immediate physical feedback.
- **Real-Time Mink EE IK (`drag_ik_target`)**: Reuses a cached `DifferentialIKSolver` calling `solve_body_target()` with pelvis/foot anchors and strong end-effector weight (`11.0`) for responsive interactive posing.

## 6. Agent-to-Sim-to-Real Research Loop

```mermaid
flowchart LR
    ENV["1. Env Check\n(studio/core/env_manager.py)"] --> SIM["2. MuJoCo Sim & Retarget\n(studio/sim/, studio/retarget/)"]
    SIM --> COMP["3. BYOGPU Compute & RL\n(studio/rl/compute.py, manager.py)"]
    COMP --> EVAL["4. Real-Gravity Sim2Sim\n(studio/policy/runner.py)"]
    EVAL --> GATE["5. 7-Gate Sim2Real & Bundle\n(studio/rl/sim2real.py)"]
```

### 6.1 Pluggable Compute Backends (`studio/rl/compute.py`)
- Built-in targets: `local` (CUDA / Apple Silicon MPS / CPU via `rl_lab/local_runner.py`), `ssh` (remote GPU hosts over key-based SSH via `rl_lab/ssh_runner.py`), and `colab` (Google Colab GPU via `rl_lab/colab_launcher.py`).
- Custom compute backends subclass `ComputeProvider` and register at runtime with `ComputeRegistry.register_provider(provider)`.
- Target configs persist to `~/.config/mujolab/compute_targets.json` with mode `0600`. Plaintext SSH passwords and shell metacharacters are rejected at validation time; subprocess calls never use `shell=True`.

### 6.2 Sim2Real Readiness Gate & Deployment Exporter (`studio/rl/sim2real.py`)
- `evaluate_sim2real_readiness()` scores a trained run across 7 quantitative checks: `onnx_integrity`, `contract_alignment`, `upright_stability`, `velocity_tracking`, `torque_margin`, `disturbance_robustness`, and `safety_envelope`.
- `export_sim2real_bundle()` writes a self-contained `.zip` archive targeting `generic_onnx`, `robotera_sdk`, `unitree_sdk2`, or `ros2_control`:
  - `policy.onnx`
  - `deploy_manifest.json` (model metadata, contract dimensions, SHA-256 checksums, gate results)
  - `joint_mapping.yaml` (joint ordering, limits, PD gains)
  - `sim2real_runner.py` (standalone 50 Hz ONNX control loop with `SafetyGuard`, `HardwareBridge`, `DryRunMockBridge`, SDK adapter stub, and `--self-test`)
  - `VERIFICATION_REPORT.md`

### 6.3 Built-In Copilot & Stdio MCP Server (`studio/nl/`, `studio/agent/`)
- **Unified Tool Suite (31 tools)**: `studio/nl/tools.py` merges the 12 core `SIM_TOOLS` with the 19 `RESEARCH_TOOLS` from `studio/agent/research_tools.py` via `get_all_agent_tools()` and dispatches through `SimToolExecutor` / `ResearchAgentExecutor`.
- **Open-Source LLM Providers (`studio/nl/controller.py`)**: `LLM_PROVIDER_PRESETS` covers `deepseek`, `openai`, `ollama` (`http://127.0.0.1:11434/v1`), `vllm` (`http://127.0.0.1:8000/v1`), `openrouter`, and `custom`. `validate_llm_base_url()` blocks private/metadata/internal SSRF targets while permitting explicit loopback ports (`11434`, `8000`, `1234`, `3425`).
- **Stdio MCP Server (`studio/agent/mcp_server.py`)**: Zero-extra-dependency JSON-RPC 2.0 server exposing all 31 tools over stdio (`python -m studio.agent.mcp_server`) for external agents such as Claude Code, Codex, and Cursor.

## 7. Open-Source Portability Invariants
- `scripts/prepare_models.py` writes only POSIX relative paths (`../models/...`) into `generated/*.xml` and `generated/*.urdf`; `studio/teleop/grasp_scene.py` resolves relative `meshdir` against `spec.path.parent` in memory before `from_xml_string()`.
- `studio/core/cloud_sync.py` reads `MUJOLAB_RCLONE_REMOTE`, `MUJOLAB_CLOUD_BUNDLES_DIR`, and `MUJOLAB_CLOUD_CLIPS_DIR` (or `~/.config/mujolab/cloud_config.json`, with legacy `ROBOTERA_*` env fallback) via `get_cloud_config()`.
