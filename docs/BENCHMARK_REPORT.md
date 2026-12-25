# MujoLab-Bench Empirical Benchmark Report

[Technical Paper (PDF)](paper/mujolab_bench_paper.pdf) · [LaTeX Source](paper/mujolab_bench_paper.tex) · [BibTeX](paper/references.bib) · [中文 README](../README.md) · [English README](../README_EN.md)

All statistics in this report are drawn directly from serialized benchmark outputs under `benchmarks/results/` and policy manifests under `policies/`. Deterministic CPU Sim2Sim evaluations executed on **MuJoCo 4.0.1** and **ONNX Runtime 1.32.0**; multi-seed RL ablations and high-kick training executed in pure-JAX **MJX** (**JAX 0.11.2**) on Cloud TPU v5e-1 and NVIDIA L4/T4 GPUs.

---

## 1. System Architecture & Verified Throughput Scaling

![MujoLab Architecture and Throughput](paper/figures/fig1_architecture_throughput.png)

Setting `JAX_DEFAULT_MATMUL_PRECISION=highest` reduces worst-case JAX-to-ONNX Runtime parity discrepancy by three orders of magnitude relative to earlier reduced-precision GPU exports (`9.94e-4` to `1.86e-3` -> `1.07e-6` to `2.03e-6`).

| Run / Policy | Embodiment (DoF) | Accelerator | Envs | Total Steps (M) | Steady FPS | Max ONNX `|Δ|` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `go2_trot_v1` | `unitree_go2` (12-DoF) | Tesla T4 | 2048 | 22.1 | 51,895 | `1.59e-6` |
| Track C `C0` (`condim=3`) | `robotera_l7` (29-DoF) | TPU v5e-1 | 2048 | 11.8 | 14,116 | `2.03e-6` |
| `l7_walk_v3` | `robotera_l7` (12-DoF) | L4 GPU | 2048 | 20.6 | 13,898 | `1.59e-3` |
| `l7_stand_v1` | `robotera_l7` (12-DoF) | L4 GPU | 2048 | 5.9 | 13,871 | `9.94e-4` |
| Track C `C3` (`condim=4` + DR) | `robotera_l7` (29-DoF) | TPU v5e-1 | 2048 | 11.8 | 12,543 | `1.91e-6` |
| Track C `C1` / `C2` (`condim=4`) | `robotera_l7` (29-DoF) | TPU v5e-1 | 2048 | 11.8 | 12,331 | `1.91e-6` |
| `g1_walk_v1` (2-stage) | `unitree_g1` (12-act.) | Tesla T4 | 2048 | 28.5 | 11,742 | `1.19e-6` |
| `l7_shanshenbu_v5` | `robotera_l7` (29-DoF) | L4 GPU | 2048 | 17.7 | 11,445 | `1.86e-3` |
| `l7_kungfu_kick_v1` (CG 6/6) | `robotera_l7` (29-DoF) | TPU v5e-1 | 2048 | 27.5 | 11,076 | `1.43e-6` |
| `l7_athletic_jump_v1` | `robotera_l7` (29-DoF) | Tesla T4 | 1024 | 6.9 | 4,938 | `1.19e-6` |

*Source*: `benchmarks/results/track_b_cross_embodiment.json`, `benchmarks/results/track_c_contact_ablation_12runs.json`, `policies/*/policy_meta.json`, and `rl_lab/outputs/*/metrics_history.json`. Physics substeps equal `10×` control FPS at `50 Hz` (`sim_dt = 2 ms`).

---

## 2. Multi-Seed Torsional Contact & DR Causal Ablation (`N=12`, `612` Rollouts)

Four conditions × three independent seeds (`0, 1, 2`) on 29-DoF `robotera_l7` (`shanshenbu_ref.npz`, `7.16 s` cycle), each trained for `240` PPO iterations (`11,796,480` steps/run, `141.6M` steps total) on Cloud TPU v5e-1 and evaluated deterministically in Full-STL CPU MuJoCo 4.0.1.

![Multi-Seed Contact Ablation Learning Curves](paper/figures/fig2_ablation_learning_curves.png)

| Condition (`n=3` seeds) | Train s | 1-cyc Slip (mm/s) | Yaw Twist (deg/s) | Lower RMSE (deg) | 1-cyc Surv. (%) | OOD 24-cell Surv. (%) | Grid Slip (mm/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0`: `condim=3` baseline | 849.9 | `302.69 ± 33.19` | `17.36 ± 4.00` | `3.18 ± 0.10` | `100.0 ± 0.0` | `56.94 ± 2.41` | `371.92 ± 42.39` |
| `C1`: `condim=4` only | 1009.3 | `303.26 ± 32.11` | `17.04 ± 1.81` | `3.16 ± 0.20` | `100.0 ± 0.0` | `55.56 ± 9.62` | `367.11 ± 25.95` |
| `C2`: `condim=4` + 4-corner | 1008.7 | **`108.01 ± 20.08`** | **`11.79 ± 2.29`** | `4.28 ± 0.06` | `100.0 ± 0.0` | `61.11 ± 8.67` | **`186.95 ± 15.53`** |
| `C3`: Full MujoLab DR | 994.1 | `159.76 ± 114.90` | `12.99 ± 2.25` | `5.35 ± 0.75` | `66.7 ± 57.7` | **`84.72 ± 6.36`** | `201.91 ± 70.82` |
| `Δ C1` vs `C0` | +18.8% | `+0.19%` | `-1.81%` | `-0.88%` | `0.0 pp` | `-1.39 pp` | `-1.29%` |
| `Δ C2` vs `C0` | +18.7% | **`-64.32%`** | **`-32.09%`** | `+34.34%` | `0.0 pp` | `+4.17 pp` | **`-49.73%`** |
| `Δ C3` vs `C0` | +17.0% | `-47.22%` | `-25.16%` | `+67.99%` | `-33.3 pp` | **`+27.78 pp`** | `-45.71%` |

![Friction-Payload Heatmaps and Latency Cliff](paper/figures/fig3_friction_payload_heatmaps.png)

Key causal findings:
1. **`condim=4` alone produces a null effect.** `C1` adds `+18.8%` compute cost while leaving stance slip (`+0.19%`), yaw twist (`-1.81%`), and OOD survival (`-1.39 pp`) statistically unchanged.
2. **Four-corner sole anti-skate and twist shaping cuts skating.** `C2` drops nominal stance slip by **`-64.32%`** (`302.69 → 108.01 mm/s`), 2-cycle slip by `-67.6%` (`318.90 → 103.22 mm/s`), yaw twist by **`-32.09%`**, and surviving OOD grid slip by **`-49.73%`**.
3. **Domain randomization drives extreme low-friction generalization.** `C3` lifts 24-cell (`μ ∈ {0.15, 0.22, 0.30, 0.50, 0.80, 1.10}` × `payload ∈ {0, 4, 8, 12} kg`) survival to **`84.72 ± 6.36%`** (`+27.78 pp`), hitting `100%` on ice (`μ=0.15, 0 kg` and `+4 kg`) and across the entire wet-marble row (`μ=0.22, 0..+12 kg`) where `C0–C2` fail (`0%` at `μ=0.15`).
4. **240-iteration budget and high-stiction trade-off.** At 240 iterations under simultaneous randomization, `C3` reaches `245.9 ± 37.9` training episode length (vs `482.4–490.9` for `C0–C2`), producing wider nominal variance (per-seed 1-cycle slip: `67.5 / 123.4 / 288.5 mm/s`; seed 0 ends at `6.22/7.16 s`; seed 1 reaches `67.47 mm/s` slip). At `μ=1.10, +12 kg`, both `C2` and `C3` fail (`0%`), motivating `360–560` iteration production schedules (`l7_shanshenbu_v5` at 360 iters reaches `91.27 mm/s` slip, `6/6` friction, `4/4` payload, and `7/7 READY`).
5. **Unanimous 20 ms latency cliff.** Across all four conditions, survival stays `100%` for `C0–C2` at `0–10 ms` (with `C2` at `134.9 mm/s` slip vs `504.6 mm/s` on `C0`), then collapses to `0%` at `20 ms` (one full `50 Hz` control period).

---

## 3. Complete 8-Policy Portfolio & 29-DoF Agile Skills

![29-DoF Agile Skills, High Kick Trajectory, Push Envelope, and 7-Gate Matrix](paper/figures/fig4_agile_skills_kinematics_push.png)

| `policy_id` | Robot (DoF) | Obs / Act | Steps (M) | Nominal Key Metric | Slip (mm/s) | 5D Stress QA | 7-Gate Sim2Real | ONNX `|Δ|` |
| :--- | :--- | :---: | ---: | :--- | ---: | :---: | :---: | ---: |
| `l7_kungfu_kick_v1` | `robotera_l7` (29) | 163 / 29 | 27.5 | R `65.95 cm` (`100.8%`), L `65.47 cm` (`102.5%`) | 22.4 | 5/5 (`96.4`) | **ready (7/7)** | `1.43e-6` |
| `l7_athletic_jump_v1` | `robotera_l7` (29) | 163 / 29 | 6.9 | Both feet airborne `17.69 cm` (R `19.10 cm`) | 13.9 | 3/5 (`52.2`) | blocked (6/7)¹ | `1.19e-6` |
| `l7_shanshenbu_v5` | `robotera_l7` (29) | 163 / 29 | 17.7 | R lift `11.38 cm`, `327.5 N` mean 8-dir push | 91.3 | 5/5 (`89.9`) | **ready (7/7)** | `1.86e-3` |
| `l7_walk_v3` | `robotera_l7` (12) | 141 / 12 | 20.6 | `v=0.687 m/s`, `180 N` push | 139.0 | 5/5 (`84.9`) | **ready (7/7)** | `1.59e-3` |
| `l7_stand_v1` | `robotera_l7` (12) | 141 / 12 | 5.9 | Max tilt `2.74°`, `150 N` push | — | 5/5 (`97.6`) | **ready (7/7)** | `9.94e-4` |
| `xbot_l_walk_v1` | `robotera_xbot_l` (12) | 705 / 12 | — | Upstream reference (`100 Hz`) | — | — | incomplete (3/7) | — |
| `g1_walk_v1` | `unitree_g1` (12-act.) | 141 / 12 | 28.5 | `v=0.462 m/s`, `|Δv|=0.012` | 513.5 | 5/5 (READY) | conditional (6/7)² | `1.19e-6` |
| `go2_trot_v1` | `unitree_go2` (12) | 141 / 12 | 22.1 | `v=0.627 m/s`, `|Δv|=0.027` | 196.7 | 5/5 (READY) | **ready (7/7)** | `1.59e-6` |

- ¹ `l7_athletic_jump_v1` fails Gate 6 (`disturbance_robustness`): `+8 kg` stress payload fell at `3.34 s` (`80.1°` tilt), `+20 ms` latency hit `64.1°` tilt (`1/4` payload sweep passed in Track A).
- ² `g1_walk_v1` passes Gate 7 with per-joint 12-DoF `action_scale` preservation (`[0.18..0.06]`) and all `5/5` stress scenarios, while Gate 5 warns (`83.7%` steady nominal, `85.1%` peak saturation under `80 N` lateral push).

**`l7_kungfu_kick_v1` highlight**: trained for `560` iterations on Cloud TPU v5e-1 (`27.5M` steps, `2633.8 s`), exhibiting a balance phase transition between iterations `340` and `440` (`ep_len = 203.0 → 391.4`, best checkpoint `554` at `497.1`, peak logged `515.8` at iter `532`). Over deterministic Full-STL CPU rollout (`10 s` benchmark & `12.0 s` 2-cycle Fig. 4b), it hits R `65.95 cm` (`100.8%`) and L `65.47 cm` (`102.5%`) with `0` falls, `4.18° / 6.23°` lower/upper RMSE, `22.42 mm/s` skating, `6/6` friction, `3/4` payload (`+12 kg` falls at `4.12 s`), and `172.5 N` mean 8-direction push tolerance (`100 N` weakest at single-leg azimuths `135°/180°/225°`).

---

## 4. Cross-Embodiment Biomechanical Scaling

Evaluated under an identical `10 s` Full-STL CPU MuJoCo 4.0.1 protocol with `floor priority=2` enforced on every friction sweep (`benchmarks/results/track_b_cross_embodiment.json`).

![Cross-Embodiment Biomechanical Scaling](paper/figures/fig5_cross_embodiment_biomechanics.png)

| Robot (`policy_id`) | Mass (kg) | `h_hip` (m) | `v_cmd / v_fwd` (m/s) | Froude `Fr` | `CoT+` (total / legs) | `J_max / M` (N·s/kg) | `μ_min` Survived | Slip (mm/s) |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: |
| `robotera_l7` (`l7_walk_v3`) | 64.56 | 0.754 | `0.50 / 0.687` | 0.064 | `0.662 / 0.653` | `0.706` (`0.50–1.25`) | `0.25` | 139.0 |
| `unitree_g1` (`g1_walk_v1`) | 33.34 | 0.687 | `0.45 / 0.462` | 0.032 | `1.703 / 1.696` | `0.669` (`0.50–0.80`) | `0.12` | 513.5 |
| `unitree_go2` (`go2_trot_v1`) | 15.21 | 0.270 | `0.60 / 0.627` | 0.149 | `1.873 / 1.873` | `1.137` (`0.80–1.50`) | `0.12` | 196.7 |

Across all three morphologies, Full-STL CPU tilt and skating match or improve on MJX training values (`Δtilt = -0.09° to -2.61°`, `Δslip = -13.5 to -109.0 mm/s`). Go2's quadruped support polygon delivers `1.61×–1.70×` higher mass-normalized push impulse tolerance than both bipeds.

---

## 5. Real2Sim Nonlinear Least-Squares SysID (`N=15` Trials / Robot)

Bounded Trust-Region Reflective optimization (`scipy.optimize.least_squares(..., method="trf")`) calibrated on the first `60%` of each `4.0 s` (`50 Hz`, `σ_q = 0.003 rad` noise) trajectory and evaluated strictly on the unseen final `40%` window (`benchmarks/results/track_c_sysid_15trials.json`).

![15-Trial Real2Sim SysID Parameter Recovery](paper/figures/fig6_sysid_parameter_recovery.png)

| Metric (`N=15` identical seeds `0..14`) | `unitree_go2` (damped) | `robotera_l7` (open-loop) | `robotera_l7` (closed-loop PD) |
| :--- | ---: | ---: | ---: |
| Val RMSE before — mean ± SD (median) | `14.23 ± 6.19°` (`13.85°`) | `66.31 ± 7.24°` (`67.08°`) | **`2.02 ± 1.06°`** (**`1.52°`**) |
| Val RMSE after — mean ± SD (median) | `1.34 ± 1.93°` (`0.62°`) | `35.44 ± 17.87°` (`33.93°`) | **`0.58 ± 0.31°`** (**`0.53°`**) |
| RMSE reduction — median [IQR] | **`95.6%`** `[89.9, 98.0]` | `49.7%` `[18.6, 62.5]` | `76.1%` `[56.7, 83.5]` |
| RMSE reduction — mean ± SD | `80.7 ± 44.7%` | `46.6 ± 25.6%` | `63.0 ± 35.5%` |
| Median rel. error: `damping_scale` | **`5.57%`** | `32.81%` | `35.24%` |
| Median rel. error: `kp_scale` | **`5.16%`** | `25.76%` | **`7.14%`** |
| Median rel. error: `frictionloss` | **`10.67%`** | `98.02%` | `98.55%` |
| Median rel. error: `armature_scale` | **`15.51%`** | `25.74%` | **`15.92%`** |
| Discrete lag exact match (`{0,1,2}` steps) | `12/15` (`80.0%`) | `7/15` (`46.7%`) | **`14/15` (`93.3%`)** |
| Mean wall time per trial | `2.88 s` | `7.41 s` | `13.23 s` |

All three Go2 lag errors (seeds `2, 4, 6`) map true `20 ms` delay to `0 ms` while pushing `armature_scale` to its upper bound (`5.05–6.0×`), isolating delay--armature confounding. Seed `8` starts near nominal (`3.03° → 5.33°`, `-76.1%`), pulling the mean reduction below the `95.6%` median. On `robotera_l7`, unbraked zero-passive-damping joints hit hard limits under open-loop torque excitation (`66.31°` baseline RMSE, `7/15` lag), whereas **closed-loop PD trajectory tracking** eliminates joint-stop saturation (`2.02° → 0.58°`), lifts exact lag recovery to **`14/15` (`93.3%`)**, cuts `kp_scale` error `3.6×` (`25.76% → 7.14%`), and matches Go2's `armature_scale` accuracy (`15.92%`), while revealing that active PD feedback masks passive joint damping and sub-Nm `frictionloss` (`98.6%`).

---

## 6. Reproduction Commands

```bash
# Track A: 29-DoF agile skills benchmark (L7 shanshenbu / jump / kick)
./.venv/bin/python benchmarks/eval_agile_skills.py

# Track B: Cross-embodiment locomotion scaling (L7 / G1 / Go2, priority=2 floor)
./.venv/bin/python benchmarks/run_cross_embodiment_bench.py

# Track C: 12-run TPU ablation local Full-STL evaluation (612 deterministic rollouts)
./.venv/bin/python benchmarks/eval_contact_ablation_local.py

# Track C: 15-trial Real2Sim SysID benchmark (unitree_go2 + robotera_l7)
./.venv/bin/python benchmarks/run_sysid_benchmark.py --trials 15

# Regenerate all 6 publication-grade PDF + 300 DPI PNG figures
./.venv/bin/python scripts/generate_paper_figures.py

# Verify repository integrity, benchmarks, paper artifacts, and all unit tests
./.venv/bin/python -m pytest -q
```
