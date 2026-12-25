# MujoLab

MuJoCo 4.x robotics simulation workbench with a 60Hz Three.js viewport, GMR video motion retargeting, interactive Mink QP-IK, MJX & PyTorch mjlab RL training, Sim2Real deployment verification, native ACP agent runtime, integrated IDE PTY terminal, and a 31-tool stdio MCP server.

[中文文档 (README.md)](README.md) · [Technical Paper (PDF)](docs/paper/mujolab_bench_paper.pdf) · [Benchmark Report](docs/BENCHMARK_REPORT.md) · [Architecture](docs/ARCHITECTURE.md) · [API Contract](docs/API_CONTRACT.md) · [Research Benchmarks](docs/RESEARCH_BENCHMARKS.md) · [Third-Party Licenses](docs/THIRD_PARTY_LICENSES.md) · [Changelog](CHANGELOG.md)

---

## Quick Start

### Tier 1 · Zero-Install in Browser (GitHub Codespaces)

Open [zujianzhao4-coder/robotera-mujoco-studio](https://github.com/zujianzhao4-coder/robotera-mujoco-studio) on GitHub → **Code → Codespaces → Create codespace**. `.devcontainer/devcontainer.json` creates a Python 3.12 `.venv` with `uv`, installs the core package, auto-forwards port `8765`, and boots directly onto the built-in zero-mesh humanoid:

```bash
./.venv/bin/mujolab serve --host 0.0.0.0 --port 8765
```

### Tier 2 · One-Line Docker

```bash
git clone https://github.com/zujianzhao4-coder/robotera-mujoco-studio.git
cd mujolab
docker compose up
```

Open `http://127.0.0.1:8765`. Mounts `./models`, `./policies`, and `./exports` and runs immediately without pre-downloading STL meshes.

### Tier 3 · Local 15s Setup (`uv` / Cross-Platform Core & Full)

```bash
git clone https://github.com/zujianzhao4-coder/robotera-mujoco-studio.git
cd mujolab

# macOS / Linux (defaults to lightweight ~60 MB core; supports --full / --fetch-models / --mirror tsinghua)
./install.sh
./.venv/bin/mujolab --open

# Windows PowerShell
.\install.ps1
.\.venv\Scripts\mujolab.exe --open

# Or use the Python 3 stdlib-only browser setup wizard
python3 scripts/bootstrap.py --serve-setup --open-browser
```

Layered dependency profiles (`pyproject.toml`):
- **Core (default, ~60 MB)**: `mujoco`, `fastapi`, `uvicorn`, `mink`, `onnxruntime`, etc. Runs 3D simulation, WebGL policy evaluation, ACP agents, PTY terminal, and MCP server without MediaPipe or OpenCV.
- **`[vision]`**: `./.venv/bin/python -m pip install -e ".[vision]"` adds `mediapipe==0.10.21`, `opencv`, and `rtmlib` for video motion retargeting and webcam hand teleop.
- **`[desktop]` / `[terminal]` / `[full]`**: Adds native desktop window (`pywebview`), Windows PTY support (`pywinpty`), or all extras combined.

On macOS, double-click `launch_sim.command` (opens the setup wizard if `.venv` is missing) or run `./.venv/bin/python scripts/build_app.py && open "MujoLab.app"`. Copy `.env.example` to `.env` only if you want API-key LLM providers or `rclone` cloud sync.

---

## Zero-Mesh Cold Start & On-Demand Robot Assets

Git tracks lightweight `.xml` / `.urdf` / `LICENSE` manifests under `models/` without committing large binary meshes (`.stl`, `.obj`, `.dae`, `.msh`):

- **`<0.5s` Zero-Mesh Cold Start**: Bundles the 21-DoF procedural [`models/builtin/mujolab_sandbox_biped.xml`](models/builtin/mujolab_sandbox_biped.xml) (`14.8 KB`, zero external mesh files). On a fresh clone before fetching upstream meshes, `SimStudio` falls back to `mujolab_sandbox_biped` (`using_builtin_fallback: true`) so all physics modes, perturbations, and overlays work immediately.
- **On-Demand Fetch**: Download any of the 21 upstream robots from the UI model drawer (`POST /api/models/{id}/fetch`) or via CLI:

```bash
./.venv/bin/mujolab fetch                                        # Inspect readiness across all 21 models
./.venv/bin/mujolab fetch --download --prepare                   # Fetch all upstream meshes & build generated/
./.venv/bin/mujolab fetch --download --group robotera --prepare  # Fetch a single group
```

| Category | `model_id` | Upstream Repo | License |
| :--- | :--- | :--- | :--- |
| Built-in Sandbox | `mujolab_sandbox_biped` | `models/builtin/` (bundled) | MIT |
| Robotera | `robotera_l7`, `robotera_star1`, `robotera_xbot_l`, `robotera_xhand_left/right` | `roboterax/*` | Apache-2.0 / BSD-3 / MIT |
| Humanoids | `unitree_g1`, `unitree_h1`, `booster_t1`, `fourier_n1`, `fourier_gr2`, `agibot_x2`, `agility_cassie` | `mujoco_menagerie` / `FFTAI` / `AgibotTech` | BSD-3 / Apache-2.0 / GPL-3.0 / MulanPSL-2.0 |
| Hands & Arms | `shadow_hand`, `allegro_hand`, `leap_hand`, `aloha`, `franka_panda` | `mujoco_menagerie` | Apache-2.0 / BSD / MIT |
| Quadrupeds & UAV | `unitree_go2`, `spot`, `anymal_c`, `crazyflie_2` | `mujoco_menagerie` | BSD-3 / MIT |

See [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md) for all upstream licenses and attribution.

---

## ACP Unified Agent Runtime & IDE PTY Terminal

### Native ACP Persistent Multi-Turn Agents (Zero API Keys)
The global AI drawer (`⌘K` / `Ctrl+K`) implements Agent Client Protocol (stdio JSON-RPC 2.0, `/api/agent/acp/*`):
- **Built-In ACP Support**: Auto-detects `agy acp` (Antigravity CLI), `gemini --acp` (Gemini CLI), `opencode acp` (OpenCode), `claude-code-acp`, and `codex-acp`, plus user-registered custom ACP agents (`POST /api/agent/acp/agents/custom`).
- **Live Controls & Permissions**: Automatically attaches MujoLab's 31-tool MCP server, handles server-initiated `session/request_permission` approvals (allow once / allow session / deny), supports live model/mode/thought-level switching (`session/set_config_option` / `session/set_mode`), and supports `session/cancel`.
- **Fallback & RL Eureka Planning**: Falls back cleanly to bidirectional local CLI bridging (`claude` / `codex`) or OpenAI-compatible endpoints (DeepSeek / OpenAI / Ollama / vLLM / OpenRouter). `rl_lab/eureka_coach.py` routes reward-refinement planning to installed local ACP/CLI agents with zero API keys.

### Collapsible IDE PTY Terminal Dock (`` Ctrl+` `` / `⌘J`)
- **Multi-Tab Real PTY**: Uses POSIX `pty.openpty` on macOS/Linux and optional `pywinpty` (`mujolab[terminal]`) on Windows, with 64 KB ring-buffer scrollback replay and live resize.
- **Built-In Presets**: Local Shell (with `.venv/bin` and `MUJOLAB_STUDIO_URL` injected), interactive Agent TUIs (`claude`, `agy`, `codex`, `gemini`, `opencode`), and 1-click Cloud GPU SSH for saved `ComputeRegistry` targets.
- **CSWSH Security Hardening**: `/api/terminal/*` and `WS /ws/terminal/{session_id}` strip wildcard CORS, enforce loopback client IP, loopback `Host` (DNS rebinding guard), and loopback `Origin` (CSWSH guard), and require a per-process secret token (`X-MujoLab-Terminal-Token` / `WS ?token=...`; remote terminal access stays disabled unless `MUJOLAB_ENABLE_REMOTE_TERMINAL=1`).

---

## Core Workspaces & Architecture

The frontend (`frontend/` -> `web/`) uses React 19, TypeScript, Vite, and Three.js over REST, WebSockets, and SSE:

1. **Interactive Studio (`studio`)**: Switch across 21 upstream robots + built-in sandbox, toggle `standing_hold` / `pd_servo` / `free_physics` / `paused`, drag bodies with physical perturbation or Mink QP-IK, inspect raycasted links, toggle physics overlays (CoM, contact forces, joint axes, collision hulls), and export MP4 or episode trajectories.
2. **Learning Lab (`learn`)**: Six interactive physics labs (Rigid-Body Dynamics, PD Servo Control, Mink Whole-Body IK, Dexterous Grasping, GMR Retargeting, ONNX Sim2Sim RL) with real MuJoCo A/B runs and 1-click scene launch.
3. **Motion Retargeting (`motion`)**: Retarget `.mp4`/`.mov` videos (MediaPipe Heavy 33-pt or RTMW3D ONNX 133-pt) and GVHMR/SMPL-X `.npz` files with GMR bone-length scaling, Mink QP-IK, and anti-foot-skating lock; export `trajectory.npz`, `keyframe.xml`, `skeleton_strip.png`, and LeRobot `v2.1` / `v3.0` archives.
4. **Physics Playground (`playground`)**: True-gravity push perturbations, projectile impacts, survival gauntlets, kinematic-vs-physics showdowns (`PD`, `PD+WBC`, `ONNX RL`), and synchronized 3D Showdown Replay (`ShowdownReplay3D`).
5. **RL Training Lab (`rl_lab`)**: Dual-framework training (`mjx` via JAX/MuJoCo MJX and `pytorch_mjlab` via PyTorch/mjlab) on pluggable compute targets (`local`, key-based `ssh`, `colab`), 60FPS WebGL policy playback with reference-motion Ghost overlay (`WS /ws/policy?mode=webgl`), 5-scenario stress testing, and 7-gate Sim2Real verification + hardware bundle export (`generic_onnx`, `robotera_sdk`, `unitree_sdk2`, `ros2_control`).

---

## Cross-Embodiment Pretrained RL Portfolio (8 Curated ONNX Policies in `policies/`)

MujoLab ships 8 verified ONNX policies spanning `robotera_l7`, `robotera_xbot_l`, `unitree_g1`, and `unitree_go2`. Full multi-seed ablations, biomechanical scaling, and Real2Sim SysID results appear in the [Benchmark Report](docs/BENCHMARK_REPORT.md) and [Technical Paper (PDF)](docs/paper/mujolab_bench_paper.pdf). Legacy versions can be deleted or pruned via UI, `DELETE /api/policy/{id}`, or `POST /api/policy/prune`:

| `policy_id` | Robot & DoF | Task & Training Setup | Verified Metrics |
| :--- | :--- | :--- | :--- |
| **`l7_kungfu_kick_v1`** | `robotera_l7` · 29-DoF | Dual single-leg high kicks (TPU v5e-1, 560 iter / 27.5M steps, CG 6/6, `matmul=highest`) | **Right `65.95 cm` (`100.8%`), Left `65.47 cm` (`102.5%`)**; **`22.42 mm/s` slip**; `6/6` friction; `172.5 N` push; **5/5 Stress `96.4/100` · 7/7 READY**; ONNX `|Δ|=1.43e-6` |
| **`l7_athletic_jump_v1`** | `robotera_l7` · 29-DoF | Deep squat + ballistic vertical jump (BeyondMimic + `condim=4` + DR) | **2 cycles (`10.0s`) zero falls**; **both feet airborne `17.69 cm`** (R `19.10 cm`); **`13.93 mm/s` slip**; **6/7 BLOCKED** (`+8 kg` stress fell at `3.34s`) |
| **`l7_shanshenbu_v5`** | `robotera_l7` · 29-DoF | Zero-skating flash-step (`condim=4` + 4-corner anti-skate + DR, 360 iter / 17.7M steps) | **`91.27 mm/s` nominal slip**; **5/5 Stress `89.9/100` · 7/7 READY**; `6/6` friction & `4/4` payload; **`327.5 N`** mean 8-dir push |
| **`l7_walk_v3`** | `robotera_l7` · 12-DoF | All-terrain walking (420 iter / 20.6M steps, L4 GPU) | **5/5 Stress `84.9/100` · 7/7 READY**; `priority=2` `μ=0.25` pass; `CoT+ = 0.662`; `180 N` push |
| **`l7_stand_v1`** | `robotera_l7` · 12-DoF | True-gravity push-resistant standing (120 iter / 5.9M steps) | **5/5 Stress `97.6/100` · 7/7 READY**; `2.74°` max tilt; `150 N` push |
| **`go2_trot_v1`** | `unitree_go2` · 12-DoF | Quadruped trot (T4, 450 iter / 22.1M steps, `51,895 FPS`) | **5/5 Stress READY · 7/7 READY**; `μ=0.12` pass; **`1.137 N·s/kg`** impulse; ONNX `|Δ|=1.59e-6` |
| **`g1_walk_v1`** | `unitree_g1` · 12-act. | Two-stage compact humanoid walk (T4, 580 iter / 28.5M steps, `11,742 FPS`) | **5/5 Stress READY** (`|Δv|=0.012 m/s`, `μ=0.12` pass); **conditional 6/7** (per-joint `action_scale` PASS; Gate 5 `85.1%` push sat. warn) |
| `xbot_l_walk_v1` | `robotera_xbot_l` · 12-DoF | Upstream bipedal walk (`roboterax/humanoid-gym`, `100 Hz`) | 15-frame stack (`obs_dim=705`), reference (`incomplete 3/7`) |

### Key Benchmark Highlights

- **4×3 Multi-Seed Contact Ablation (`141.6M` steps, `612` Full-STL rollouts)**: Enabling `condim=4` alone yields zero slip reduction (`303.3` vs `302.7 mm/s`, `+0.2%`). Adding four-corner sole anti-skate and twist penalties cuts slip by **`-64.3%`** (`108.0 mm/s`) and twist by **`-32.1%`**. Full domain randomization boosts 24-cell OOD friction-payload survival from `56.9%` to **`84.7%`** (`+27.8 pp`), reaching `100%` on ice (`μ=0.15`) and wet marble (`μ=0.22/+12 kg`).
- **3-Regime 15-Trial Real2Sim SysID**: Bounded trust-region optimization cuts held-out joint RMSE by a median of **`-95.6%`** on `unitree_go2` (`13.85° → 0.62°`, `12/15` exact lag), degrades under open-loop torque on zero-damping `robotera_l7` (`-49.7%`, `7/15` lag), and is rescued by **closed-loop PD tracking** (`-76.1%` to **`0.53°`**, **`14/15` exact lag**, `7.14%` `kp` error).

![MujoLab Multi-Seed Contact Ablation](docs/paper/figures/fig2_ablation_learning_curves.png)
![MujoLab Cross-Embodiment Biomechanics](docs/paper/figures/fig5_cross_embodiment_biomechanics.png)

---

## 31-Tool Stdio MCP Server

`studio.agent.mcp_server` implements JSON-RPC 2.0 over stdio with zero extra dependencies and auto-discovers any running local Studio server so external agents drive the live 3D viewport:

```bash
./.venv/bin/mujolab mcp --list-tools
claude mcp add mujolab -- ./.venv/bin/python -m studio.agent.mcp_server
./.venv/bin/python scripts/agent_cli.py status
./.venv/bin/python scripts/agent_cli.py call get_sim_telemetry
```

Generic MCP client config (Codex / Cursor / Claude Desktop):

```json
{
  "mcpServers": {
    "mujolab": {
      "command": "/path/to/mujolab/.venv/bin/python",
      "args": ["-m", "studio.agent.mcp_server"],
      "cwd": "/path/to/mujolab"
    }
  }
}
```

---

## Verification

```bash
python3 scripts/bootstrap.py --check
./.venv/bin/python -m pip check
./.venv/bin/python -m pytest tests/test_cold_start_and_packaging.py -q -p no:cacheprovider
./.venv/bin/python -m pytest tests -q -p no:cacheprovider
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

## License

Code in this repository is licensed under the [MIT License](LICENSE). Third-party robot models and policy weights remain under their upstream licenses in [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md). Repository: [https://github.com/zujianzhao4-coder/robotera-mujoco-studio](https://github.com/zujianzhao4-coder/robotera-mujoco-studio). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
