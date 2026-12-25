# MujoLab

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1456D9?style=flat-square" alt="License MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/MuJoCo-4.x-0E8A5F?style=flat-square" alt="MuJoCo 4.x" />
  <img src="https://img.shields.io/badge/Tests-400%2B%20passing-0E8A5F?style=flat-square" alt="Tests 400+ passing" />
  <a href="docs/paper/mujolab_bench_paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-14181F?style=flat-square" alt="Benchmark Paper PDF" /></a>
</p>

A cross-embodiment MuJoCo 4.x simulation workbench for humanoid RL, motion retargeting, and Sim2Real verification. Zero-mesh cold start in under 0.5 s. 21 robots on demand. 8 verified ONNX policies. 31-tool MCP server.

[中文](README.md) · [Paper (PDF)](docs/paper/mujolab_bench_paper.pdf) · [Benchmarks](docs/BENCHMARK_REPORT.md) · [Architecture](docs/ARCHITECTURE.md) · [API Contract](docs/API_CONTRACT.md) · [Third-Party Licenses](docs/THIRD_PARTY_LICENSES.md) · [Changelog](CHANGELOG.md)

---

## Verified Benchmark Evidence

Empirical results from `MujoLab-Bench` (full multi-seed tables in [BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) and the [technical paper](docs/paper/mujolab_bench_paper.pdf)):

![MujoLab Multi-Seed Contact Ablation Learning Curves](docs/paper/figures/fig2_ablation_learning_curves.png)
![MujoLab 24-Cell OOD Friction-Payload Survival Heatmaps](docs/paper/figures/fig3_friction_payload_heatmaps.png)
![MujoLab Cross-Embodiment Biomechanics Scaling](docs/paper/figures/fig5_cross_embodiment_biomechanics.png)

- **4×3 Multi-Seed Contact Ablation (`141.6M` steps, `612` Full-STL rollouts)**: Enabling `condim=4` alone yields zero slip reduction (`303.3` vs `302.7 mm/s`, `+0.2%`). Adding four-corner sole anti-skate and twist penalties cuts slip by **`-64.3%`** (`108.0 mm/s`) and yaw twist by **`-32.1%`**. Full domain randomization lifts 24-cell OOD friction-payload survival from `56.9%` to **`84.7%`** (`+27.8 pp`).
- **3-Regime 15-Trial Real2Sim SysID**: Bounded trust-region optimization cuts held-out RMSE by a median of **`-95.6%`** on `unitree_go2` (`13.85° → 0.62°`, `12/15` exact lag), drops `-49.7%` under open-loop torque on zero-damping `robotera_l7` (`7/15` lag), and reaches **`14/15` exact lag (`93.3%`)**, **`0.53°` RMSE** (`-76.1%`), and **`7.14%` `kp` error** under closed-loop PD tracking.
- **XHand1 Pro-U Clean MJCF**: Separates 50 visual STL meshes from capsule collision hulls, reducing resting self-collisions `23 -> 0` and resting peak velocity `203.02 -> 0.28 rad/s`.

---

## Quick Start

### Local 15s Setup (~60 MB Core)

```bash
git clone https://github.com/zujianzhao4-coder/MujoLab.git
cd MujoLab

# macOS / Linux (supports --full / --fetch-models / --mirror tsinghua)
./install.sh
./.venv/bin/mujolab --open

# Windows PowerShell
.\install.ps1
.\.venv\Scripts\mujolab.exe --open
```

Ships with the 21-DoF procedural zero-mesh humanoid [`models/builtin/mujolab_sandbox_biped.xml`](models/builtin/mujolab_sandbox_biped.xml) (`14.8 KB`), booting in **`<0.5s`** on a fresh clone with no upstream STL download (`using_builtin_fallback: true`).

### Alternative Launch Options

- **GitHub Codespaces**: Open [zujianzhao4-coder/MujoLab](https://github.com/zujianzhao4-coder/MujoLab) → **Code → Codespaces → Create codespace**, then run `./.venv/bin/mujolab serve --host 0.0.0.0 --port 8765`.
- **Docker**: `docker compose up` and open `http://127.0.0.1:8765`.
- **Stdlib Setup Wizard**: `python3 scripts/bootstrap.py --serve-setup --open-browser`.
- **Dependency Profiles**: Default Core (`mujoco`, `fastapi`, `mink`, `onnxruntime`); optional `.[vision]` (MediaPipe / OpenCV / RTMW3D), `.[desktop]` (`pywebview`), `.[terminal]` (`pywinpty`), and `.[full]`.

---

## Architecture & Modules

```mermaid
flowchart LR
    Agent["Local / External Agents (ACP / CLI / Cursor)"] <-->|"ACP / Stdio MCP (31 tools)"| Bridge["ACP Runtime + MCP (studio/agent/)"]
    Web["React 19 + Three.js + PTY (frontend/ -> web/)"] <-->|"REST / WS / SSE"| API["FastAPI (studio/api/)"]
    Bridge --> Tools["Unified Tool Layer (studio/nl/tools.py)"]
    API --> Tools
    API --> Sim["SimStudio / Playground / Lab (studio/sim/)"]
    API --> Retarget["GMR + Mink QP-IK (studio/retarget/)"]
    API --> Policy["ONNX Sim2Sim + Ghost (studio/policy/)"]
    Tools --> RL["MJX / mjlab + Sim2Real (studio/rl/, rl_lab/)"]
```

| Module | Role | Capabilities |
| :--- | :--- | :--- |
| `studio/sim/` | Simulation & Playground | 21 robots on demand, 4 control modes, physical perturbation & Mink QP-IK drag, overlays, MP4/trajectory export |
| `studio/retarget/` | Motion Retargeting | MediaPipe Heavy 33-pt / RTMW3D 133-pt, GMR bone scaling, anti-skate lock, LeRobot `v2.1/v3.0` export |
| `studio/policy/` | ONNX Sim2Sim | True-gravity `-9.81 m/s²` rollout, 60FPS WebGL Ghost overlay, 5-scenario stress test |
| `studio/rl/` & `rl_lab/` | RL & Verification | MJX / PyTorch `mjlab`, `local/ssh/colab` compute targets, 7-check Sim2Real verification & 4 SDK bundles |
| `studio/agent/` | ACP & MCP Runtime | 31-tool zero-dep JSON-RPC 2.0 Stdio MCP server, native ACP agents (`agy`/`gemini`/`opencode`/`claude`/`codex`) |
| `frontend/` | Workbench UI | React 19 + TypeScript + Three.js (built to `web/`), CSWSH-isolated IDE PTY terminal (`` Ctrl+` `` / `⌘J`) |

---

## On-Demand Robot Assets (21 Models)

```bash
./.venv/bin/mujolab fetch                                       # Inspect readiness across 21 models
./.venv/bin/mujolab fetch --download --prepare                   # Fetch upstream meshes & build generated/
./.venv/bin/mujolab fetch --download --group robotera --prepare  # Fetch a single group
```

| Category | `model_id` | Upstream Repo | License |
| :--- | :--- | :--- | :--- |
| Built-in Sandbox | `mujolab_sandbox_biped` | `models/builtin/` (bundled) | MIT |
| Robotera | `robotera_l7`, `robotera_star1`, `robotera_xbot_l`, `robotera_xhand_left/right` | `roboterax/*` | Apache-2.0 / BSD-3 / MIT |
| Humanoids | `unitree_g1`, `unitree_h1`, `booster_t1`, `fourier_n1`, `fourier_gr2`, `agibot_x2`, `agility_cassie` | `mujoco_menagerie` / `FFTAI` / `AgibotTech` | BSD-3 / Apache-2.0 / GPL-3.0 / MulanPSL-2.0 |
| Hands & Arms | `shadow_hand`, `allegro_hand`, `leap_hand`, `aloha`, `franka_panda` | `mujoco_menagerie` | Apache-2.0 / BSD / MIT |
| Quadrupeds & UAV | `unitree_go2`, `spot`, `anymal_c`, `crazyflie_2` | `mujoco_menagerie` | BSD-3 / MIT |

See [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md) for upstream licenses and attribution.

---

## Pretrained RL Portfolio (8 Curated ONNX Policies in `policies/`)

| `policy_id` | Robot & DoF | Task & Setup | Verified Metrics |
| :--- | :--- | :--- | :--- |
| **`l7_kungfu_kick_v1`** | `robotera_l7` · 29-DoF | Dual high kicks (TPU v5e-1, 560 iter / 27.5M steps) | R **`65.95 cm`**, L **`65.47 cm`**; slip **`22.42 mm/s`**; 5/5 stress **`96.4/100`** · **7/7 READY**; ONNX `|Δ|=1.43e-6` |
| **`l7_athletic_jump_v1`** | `robotera_l7` · 29-DoF | Squat jump & landing (BeyondMimic + `condim=4` + DR) | `10.0s` zero falls; airborne **`17.69 cm`**; slip **`13.93 mm/s`**; **6/7 BLOCKED** (`+8 kg` fell at `3.34s`) |
| **`l7_shanshenbu_v5`** | `robotera_l7` · 29-DoF | All-terrain flash-step (4-corner anti-skate + DR, 360 iter / 17.7M steps) | Slip **`91.27 mm/s`**; 5/5 stress **`89.9/100`** · **7/7 READY**; mean 8-dir push **`327.5 N`** |
| **`l7_walk_v3`** | `robotera_l7` · 12-DoF | All-terrain walking (420 iter / 20.6M steps) | 5/5 stress **`84.9/100`** · **7/7 READY**; `μ=0.25` pass; `CoT+ = 0.662`; `180 N` push |
| **`l7_stand_v1`** | `robotera_l7` · 12-DoF | Push-resistant standing (120 iter / 5.9M steps) | 5/5 stress **`97.6/100`** · **7/7 READY**; `2.74°` max tilt, `150 N` push |
| **`go2_trot_v1`** | `unitree_go2` · 12-DoF | Quadruped trot (T4, 450 iter / 22.1M steps, `51,895 FPS`) | 5/5 stress **READY** · **7/7 READY**; `μ=0.12` pass; **`1.137 N·s/kg`** impulse; ONNX `|Δ|=1.59e-6` |
| **`g1_walk_v1`** | `unitree_g1` · 12-act. | Two-stage compact humanoid walk (T4, 580 iter / 28.5M steps, `11,742 FPS`) | 5/5 stress **READY** (`|Δv|=0.012 m/s`); **conditional 6/7** (Gate 5 `85.1%` push sat. warn) |
| `xbot_l_walk_v1` | `robotera_xbot_l` · 12-DoF | Upstream bipedal walk (`roboterax/humanoid-gym`, `100 Hz`) | 15-frame stack (`obs_dim=705`), reference (`3/7`) |

---

## 31-Tool Stdio MCP Server

```bash
./.venv/bin/mujolab mcp --list-tools
claude mcp add mujolab -- ./.venv/bin/python -m studio.agent.mcp_server
./.venv/bin/python scripts/agent_cli.py status
./.venv/bin/python scripts/agent_cli.py call get_sim_telemetry
```

## Verification

```bash
python3 scripts/bootstrap.py --check
./.venv/bin/python -m pip check
./.venv/bin/python -m pytest tests -q -p no:cacheprovider
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

## License

Code in this repository is licensed under the [MIT License](LICENSE). Third-party models and policy weights remain under their upstream licenses in [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md). Repository: [github.com/zujianzhao4-coder/MujoLab](https://github.com/zujianzhao4-coder/MujoLab). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
