# Changelog

All notable changes to **MujoLab** (formerly Robotera MuJoCo Studio) are documented in this file.

## [Unreleased]

### Added
- **29-DoF Deep Squat & Ballistic Vertical Jump Skill (`l7_athletic_jump_v1`, `rl_lab/generate_skill_refs.py`)**: Added a procedural CoM-balanced 29-DoF skill reference generator (`athletic_jump_ref.npz` with exact `-9.81 m/s²` ballistic flight parabola) and trained `l7_athletic_jump_v1` on Colab GPU: completes 2 consecutive jump cycles (`9.6s`) zero falls, lifts **both feet `20.5 cm` airborne simultaneously** (`0.33s` hang time per jump, `40.4 cm` vertical excursion), achieves `17.4 mm/s` nominal foot slip (`33.9 mm/s` on `μ=0.25` wet tile PASS), and survives `120N` omnidirectional pushes.
- **Policy Lifecycle Management & One-Click Legacy Pruner (`DELETE /api/policy/{id}`, `POST /api/policy/prune`, `DELETE /api/rl/runs/{run_id}`, `RLLabView`, `Sim2SimPolicyPlayer`)**: Added family-version tagging (`is_legacy`, `disk_bytes`), safe active-policy auto-unload deletion, dry-run previewed one-click legacy pruning (preserving the newest version per family, `baseline_pure_pd`, and active training runs), and pruned 6 superseded local versions (`14.44 MB` freed).
- **Zero-Skating All-Terrain Flash-Step Policy (`l7_shanshenbu_v5`) & Anti-Skating Physics Pipeline (`rl_lab/assets/l7_mjx.xml`, `rl_lab/train_l7_mimic.py`, `rl_lab/train_l7_mjx.py`, `rl_lab/config.py`)**: Upgraded foot/floor contact to `condim="4"` torsional friction (`0.05`), added 4-corner sole min-Z contact detection, L1+L2 tangential foot-slip and sole Z-axis twist penalties, and reference contact-phase matching. Trained `l7_shanshenbu_v5` on Colab L4 (360 iters / 17.7M steps), cutting local Sim2Sim foot skating by **54.7%** (`220.1 → 99.65 mm/s`), lifting 5-scenario Stress QA from `81.0` to **`89.9/100 READY`** (`μ=0.25` wet tile, `+8 kg` payload, `100N` push, `+20ms` latency all PASS), lowering lower/upper joint RMSE to `4.26° / 5.16°`, and scoring **`90.3/100`** on Playground Showdown (`120N` push resistance).

### Fixed
- **Multi-Cycle Ghost Reference Drift (`studio/policy/runner.py`)**: Accumulated per-cycle net XY reference displacement (`cycle_idx * (ref_qpos[-1, :2] - ref_qpos[0, :2])`) in `_compute_ghost_pose_b64_locked()` so looping DeepMimic playback no longer snaps the blue reference ghost backwards every `7.16s` cycle.

## [2.1.0] — 2026-12-21

### Added
- **ACP Unified Agent Runtime (`studio/agent/acp_client.py`, `/api/agent/acp/*`)**: Added persistent multi-turn JSON-RPC 2.0 stdio sessions for native ACP agents (`agy acp`, `gemini --acp`, `opencode acp`, `claude-code-acp`, `codex-acp`, plus custom registered ACP agents), automatic 31-tool MujoLab MCP server attachment, interactive `session/request_permission` approvals, live `session/set_config_option` / `session/set_mode` switches, `session/cancel` turn interruption, and zero-API-key RL Eureka planning via local ACP/CLI agents.
- **IDE PTY Terminal Dock & CSWSH Security (`studio/agent/terminal_pty.py`, `studio/api/routes_terminal.py`)**: Added a collapsible bottom multi-tab PTY terminal (`` Ctrl+` `` / `⌘J`) backed by POSIX `pty` (macOS/Linux) and optional `pywinpty` (Windows via `mujolab[terminal]`), 64 KB scrollback replay, presets for local Shell / interactive Agent TUIs / 1-click Cloud GPU SSH, and strict loopback Client/Host/Origin + per-process token (`X-MujoLab-Terminal-Token` / `WS ?token=...`) CSWSH isolation.
- **Zero-Mesh Cold Start & Per-Model On-Demand Fetch (`models/builtin/mujolab_sandbox_biped.xml`, `POST /api/models/{model_id}/fetch`)**: Bundled a 21-DoF procedural `mujolab_sandbox_biped.xml` (`14.8 KB`, zero external STLs) with automatic `SimStudio` fallback (`using_builtin_fallback`) so fresh clones boot in `<0.5s`, alongside on-demand per-model asset fetching from the UI or `mujolab fetch`.
- **Cross-Platform Layered Packaging, CLI & Dev Containers (`pyproject.toml`, `studio/cli.py`, `install.sh`, `install.ps1`, `Dockerfile`, `docker-compose.yml`, `.devcontainer/devcontainer.json`)**: Added unified `mujolab` CLI (`serve`, `setup`, `check`, `mcp`, `fetch`), `uv`-accelerated ~15s lightweight core (~60 MB) with optional `[vision]` / `[desktop]` / `[terminal]` / `[full]` extras, one-line Docker Compose, GitHub Codespaces auto-forward (`:8765`), and a 3-OS CI smoke matrix (Ubuntu / macOS / Windows).
- **60FPS WebGL Policy Ghost & 3D Showdown Replay (`GET /api/policy/scene`, `WS /ws/policy?mode=webgl`, `ShowdownReplay3D`)**: Added pure-CPU WebGL pose/GRF/perturbation streaming with reference-motion ghost overlay (`ghost_geom_xpos_b64` / `ghost_geom_xmat_b64`) and synchronized 3D kinematic-vs-physics showdown playback.
- **Verified Pretrained RL Policies (`policies/`)**: Added friction-DR + Sim2Real-DR `l7_walk_v3` (5/5 Stress QA `84.9/100 READY`, `μ=0.25` wet tile `0.547 m/s` zero falls, `180N` omnidirectional push) and `l7_shanshenbu_v4` (29-DoF flash-step `PASS`, `12.37 cm` right-foot lift `102.6%`, 5/5 Stress QA `81.0/100`, Playground Showdown `92.3/100`, `120N` push), retaining v1–v4 policies for ablation reproduction.

### Changed
- Rebranded the project, web console, desktop `.app` bundle, CLI bridge, and MCP server from Robotera MuJoCo Studio to **MujoLab** (`mujolab`, config directory `~/.config/mujolab`, `MUJOLAB_*` env vars with legacy `ROBOTERA_*` fallback). Kept all supported robot model IDs (`robotera_l7`, `robotera_star1`, `robotera_xbot_l`, `robotera_xhand_left/right`), Python `studio.*` imports, and REST/WebSocket routes unchanged.

## [2.0.0] — 2026-12-16

### Added
- **Menagerie-Grade XHand1 Pro-U Clean MJCF (`scripts/prepare_models.py`)**: Separated 50 visual STL meshes (`group=2, contype=0`) from slim primitive collision capsules/boxes (`group=3, contype=1, condim=4`) with explicit self-collision exclusions, fingertip sites, joint armature/damping, and 20 calibrated position actuators. Rest self-contacts dropped from **23 deep penetrations to `0`** (`GraspScene` rest `max_qvel` dropped from `203.02 rad/s` to `0.28 rad/s`).
- **Dual-Backend 3D Video Pose Estimation (`studio/retarget/pose_backends.py`)**: Added pluggable `mediapipe_heavy` (`model_complexity=2`), `rtmw3d` (OpenMMLab `rtmlib` 133-pt ONNX with graceful fallback), and `mediapipe_fast`, plus automatic 6-frame `skeleton_strip.png` diagnostic overlay rendering.
- **GMR-Style Absolute Anatomical Retargeting & Foot-Lock (`studio/retarget/video_retarget.py`)**: Replaced frame-0 delta subtraction with absolute robot-bone-scaled kinematic chain targets, SE(3) pelvis/torso/flat-sole foot tracking, anti-foot-skating contact lock, auto-front 3/4 camera framing, and quantitative retarget diagnostics (`GET /api/motions/{id}/diagnostics`, `GET /api/motions/{id}/skeleton`, `GET /api/motions/backends`).
- **Direct 3D Viewport Interaction & Research Export (`studio/sim/engine.py`, `studio/api/routes_sim.py`)**:
  - Upgraded studio viewport to `896×560` @ `24 FPS`.
  - Right-drag / Alt-drag camera panning (`delta_pan`) + quick view presets (`POST /api/sim/camera_preset`).
  - Exact MuJoCo raycast click-to-select body inspector (`POST /api/sim/pick`).
  - Live mouse-drag physical perturbation (`POST /api/sim/perturb`) and real-time Mink QP-IK end-effector dragging (`POST /api/sim/ik_drag`).
  - Real-time MuJoCo physics overlays (`POST /api/sim/overlays`: contact points/forces, CoM, joint axes, collision hulls).
  - LeRobot-ready trajectory dataset export (`POST /api/sim/export_episode` in `.npz` / `.csv`).
- **Dexterous Hand Tactile Forces & Wrist Control**: Per-finger real-time contact force telemetry (`mj_contactForce`) and interactive wrist XYZ positioning (`POST /api/hand/grasp_wrist`).
- **Interactive Embodied AI Learning Lab (`view-learn`, `studio/sim/curriculum.py`, `studio/api/routes_learn.py`)**: 6 theory-to-physics interactive curriculum labs with equations, checklists, curated GitHub ecosystem radar, personal notes, and 1-click live simulation launcher (`GET /api/learn/modules`, `POST /api/learn/launch/{id}`).
- **Precision Robotics Atelier UI Redesign (`web/`)**: Viewport-first ergonomic 2-column cockpit (70% 3D stage + 396px 4-tab inspector), Deep Lab Dark & Daylight Atelier Light dual themes, and full keyboard shortcuts (`Space`, `R`, `C`, `O/P/I`, `G`, `1-6`, `?`).
- **Open-Source Governance**: Bilingual `README.md` / `README_EN.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, `docs/RESEARCH_BENCHMARKS.md`, and `.github/` CI & Issue/PR templates.

### Fixed
- Eliminated XHand1 Pro-U lateral finger clumping by decoupling `mcp0` abduction joints from `_curl()` in `studio/sim/engine.py` and removing double `neutral_frac` offset initialization in `studio/retarget/hand_retarget.py`.
- Fixed rear/cropped humanoid preview angles in `studio/sim/motion_player.py` via heading-aware front-3/4 auto-azimuth.

## [1.2.0] — 2026-12-13
- Added Level 1 Studio Look PBR lighting/material presets & cinema camera modes (`studio_look.py`), Level 2 Colab Blender 4K 6-DoF bundle export & `rclone` Google Drive bridge (`cloud_sync.py`), Multi-Robot Arena PK, and Real-Physics Sim2Sim ONNX Runner (`xbot_l_walk_v1`).
