#!/usr/bin/env python3
"""Track C: 4x3 = 12-Run Colab GPU Contact-Physics & DR Factorial Ablation Orchestrator.

Runs all 12 controlled MJX PPO training jobs (4 conditions x 3 seeds) inside ONE
dedicated Colab GPU session (default: ``mujo-ablation-c1``) with:
  - Shared persistent XLA compilation cache (``JAX_COMPILATION_CACHE_DIR``)
  - Controlled telescopic XML + MimicRewardConfig variants derived directly from
    ``rl_lab/assets/l7_mjx.xml`` and the calibrated ``l7_shanshenbu_v5`` weights
  - Single ``.tar.gz`` archive download of all 12 ONNX policies, metadata, and
    per-iteration learning curves
  - Guaranteed ``try ... finally`` Colab session shutdown when created here
    (or always when ``--always-stop`` is passed)

Conditions:
  1. C0_condim3_baseline:   condim=3, mu=0.8, slip/twist/contact=0, DR=off
  2. C1_condim4_only:       condim=4, mu=0.8, slip/twist/contact=0, DR=off
  3. C2_condim4_4corner_nodr: condim=4, mu=0.8, 4-corner L1/L2 slip + twist + contact_match, DR=off
  4. C3_full_mujolab_dr:    condim=4, 4-corner anti-skate + full DR (mu in [0.22, 1.20], payload, delay, kp/kd, push)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = ROOT_DIR / "rl_lab"
BENCH_DIR = ROOT_DIR / "benchmarks"
CKPT_DIR = BENCH_DIR / "ablation_checkpoints"
RESULTS_DIR = BENCH_DIR / "results"

SEEDS: tuple[int, ...] = (0, 1, 2)

# Shared tracking, smoothness, RSI, and termination hyperparameters matching l7_shanshenbu_v5
BASE_REWARD_CONFIG: dict[str, Any] = {
    "w_alive": 0.4,
    "w_q_lower": 5.4,
    "sigma_q_lower": 0.017,
    "w_q_upper": 3.1,
    "sigma_q_upper": 0.034,
    "w_dq": 1.2,
    "sigma_dq": 2.5,
    "w_root_vel": 3.9,
    "sigma_root_vel": 0.17,
    "w_omega_z": 0.8,
    "sigma_omega_z": 0.30,
    "w_root_z": 2.6,
    "sigma_root_z": 0.004,
    "w_root_ori": 2.0,
    "sigma_root_ori": 0.05,
    "w_feet_pos": 4.8,
    "sigma_feet_pos": 0.012,
    "w_action_rate": -0.02,
    "w_torque": -0.012,
    "w_termination": -8.0,
    "min_pelvis_z": 0.52,
    "max_proj_g_z": -0.55,
    "max_lower_mse": 0.09,
    "max_feet_err2": 0.18,
    "rsi_prob": 0.85,
    "dynamic_rsi_boost": 3.0,
    "init_z_min": 0.975,
    "init_z_max": 1.005,
    "init_q_noise": 0.03,
    "init_dq_noise": 0.05,
    "slip_contact_z": 0.015,
    "push_interval_steps": 150,
    "push_duration_steps": 8,
}

CONDITION_SPECS: list[dict[str, Any]] = [
    {
        "id": "C0_condim3_baseline",
        "label": "condim=3 Baseline (No Anti-Skate, No DR)",
        "xml_name": "l7_mjx_condim3_mu08.xml",
        "condim": 3,
        "nominal_mu": 0.8,
        "reward_overrides": {
            "w_foot_slip": 0.0,
            "w_foot_slip_l1": 0.0,
            "w_foot_twist": 0.0,
            "w_contact_match": 0.0,
            "obs_noise_scale": 0.40,
            "push_force_max_n": 0.0,
            "action_delay_prob": 0.0,
            "kp_rand_range": 0.0,
            "kd_rand_range": 0.0,
            "ext_down_force_max_n": 0.0,
            "friction_min": 0.0,
            "friction_max": 0.0,
        },
    },
    {
        "id": "C1_condim4_only",
        "label": "condim=4 Torsional Only (No Anti-Skate, No DR)",
        "xml_name": "l7_mjx_condim4_mu08.xml",
        "condim": 4,
        "nominal_mu": 0.8,
        "reward_overrides": {
            "w_foot_slip": 0.0,
            "w_foot_slip_l1": 0.0,
            "w_foot_twist": 0.0,
            "w_contact_match": 0.0,
            "obs_noise_scale": 0.40,
            "push_force_max_n": 0.0,
            "action_delay_prob": 0.0,
            "kp_rand_range": 0.0,
            "kd_rand_range": 0.0,
            "ext_down_force_max_n": 0.0,
            "friction_min": 0.0,
            "friction_max": 0.0,
        },
    },
    {
        "id": "C2_condim4_4corner_nodr",
        "label": "condim=4 + 4-Corner Anti-Skate (No DR)",
        "xml_name": "l7_mjx_condim4_mu08.xml",
        "condim": 4,
        "nominal_mu": 0.8,
        "reward_overrides": {
            "w_foot_slip": -2.0,
            "w_foot_slip_l1": -1.15,
            "w_foot_twist": -0.30,
            "w_contact_match": 0.90,
            "obs_noise_scale": 0.40,
            "push_force_max_n": 0.0,
            "action_delay_prob": 0.0,
            "kp_rand_range": 0.0,
            "kd_rand_range": 0.0,
            "ext_down_force_max_n": 0.0,
            "friction_min": 0.0,
            "friction_max": 0.0,
        },
    },
    {
        "id": "C3_full_mujolab_dr",
        "label": "condim=4 + 4-Corner Anti-Skate + Full DR",
        "xml_name": "l7_mjx_condim4_dr.xml",
        "condim": 4,
        "nominal_mu": None,  # Randomized per env in [0.22, 1.20]
        "reward_overrides": {
            "w_foot_slip": -2.0,
            "w_foot_slip_l1": -1.15,
            "w_foot_twist": -0.30,
            "w_contact_match": 0.90,
            "obs_noise_scale": 0.55,
            "push_force_max_n": 85.0,
            "action_delay_prob": 0.50,
            "kp_rand_range": 0.12,
            "kd_rand_range": 0.12,
            "ext_down_force_max_n": 80.0,
            "friction_min": 0.22,
            "friction_max": 1.20,
        },
    },
]

_TRANSIENT_MARKERS = (
    "sslerror",
    "unexpected_eof_while_reading",
    "connection was lost",
    "connectionreseterror",
    "connection aborted",
    "connection closed",
    "broken pipe",
    "websocket",
    "bad gateway",
    "service unavailable",
    "timed out",
    "temporarily unavailable",
)


def _find_colab() -> str:
    exe = shutil.which("colab")
    if exe:
        return exe
    cand = Path.home() / ".local" / "bin" / "colab"
    if cand.is_file():
        return str(cand)
    raise FileNotFoundError("colab CLI not found in PATH or ~/.local/bin/colab")


def _is_transient(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _TRANSIENT_MARKERS)


def _run_cmd(cmd: list[str], *, check: bool = True, retries: int = 2, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    last: subprocess.CompletedProcess[str] | None = None
    for attempt in range(retries + 1):
        print(f"$ {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
        if proc.stdout:
            print(proc.stdout.strip(), flush=True)
        if proc.stderr:
            print(proc.stderr.strip(), file=sys.stderr, flush=True)
        last = proc
        if proc.returncode == 0:
            return proc
        if attempt < retries and _is_transient(f"{proc.stdout}\n{proc.stderr}"):
            wait_s = 3.0 * (attempt + 1)
            print(f"[Colab] Transient error; retrying in {wait_s:.0f}s ({attempt + 1}/{retries})...", flush=True)
            time.sleep(wait_s)
            continue
        break
    assert last is not None
    if check and last.returncode != 0:
        raise RuntimeError(f"Command failed (rc={last.returncode}): {' '.join(cmd)}")
    return last


def _run_stream(cmd: list[str], *, timeout_retries: int = 2) -> None:
    for attempt in range(timeout_retries + 1):
        print(f"$ {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        tail: list[str] = []
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line)
            if len(tail) > 250:
                tail.pop(0)
        rc = proc.wait()
        if rc == 0:
            return
        if attempt < timeout_retries and _is_transient("".join(tail)):
            wait_s = 5.0 * (attempt + 1)
            print(f"[Colab] Stream interrupted; retrying in {wait_s:.0f}s...", flush=True)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"Streaming command failed (rc={rc}): {' '.join(cmd)}")


def _session_exists(colab_bin: str, session: str) -> bool:
    for attempt in range(3):
        proc = subprocess.run([colab_bin, "sessions"], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return session in (proc.stdout or "")
        if attempt < 2:
            time.sleep(2.0 * (attempt + 1))
    return False


def _patch_contact_xml(base_xml_text: str, *, condim: int, sliding_mu: float | None, solver: str = "Newton") -> str:
    """Create a controlled XML variant altering only solver, contact condim, and sliding friction."""
    patched = re.sub(r'solver="(Newton|CG|PGS)"', f'solver="{solver}"', base_xml_text, count=1)
    for geom_name in ("left_foot", "right_foot", "floor"):
        def _repl(match: re.Match[str]) -> str:
            tag = match.group(0)
            tag = re.sub(r'condim="\d+"', f'condim="{condim}"', tag)
            if sliding_mu is not None:
                tag = re.sub(
                    r'friction="([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)"',
                    rf'friction="{sliding_mu:.2f} \2 \3"',
                    tag,
                )
            return tag

        pattern = re.compile(rf'<geom\s+name="{geom_name}"[^>]*/>')
        new_patched, count = pattern.subn(_repl, patched, count=1)
        if count != 1:
            raise ValueError(f"Expected 1 geom named '{geom_name}' in l7_mjx.xml, found {count}")
        patched = new_patched
    return patched


def _build_local_bundle(
    stage_dir: Path,
    *,
    num_envs: int,
    iterations: int,
    seeds: list[int],
    conditions: list[dict[str, Any]],
    solver: str = "Newton",
) -> dict[str, Any]:
    """Generate controlled XMLs, reward JSONs, and manifest for remote Colab execution."""
    assets_dir = stage_dir / "assets"
    configs_dir = stage_dir / "configs"
    assets_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    base_xml = (RL_DIR / "assets" / "l7_mjx.xml").read_text(encoding="utf-8")
    xml_written: set[str] = set()
    runs: list[dict[str, Any]] = []

    for spec in conditions:
        xml_name = str(spec["xml_name"])
        if xml_name not in xml_written:
            xml_text = _patch_contact_xml(base_xml, condim=int(spec["condim"]), sliding_mu=spec["nominal_mu"], solver=solver)
            (assets_dir / xml_name).write_text(xml_text, encoding="utf-8")
            xml_written.add(xml_name)

        rcfg = dict(BASE_REWARD_CONFIG)
        rcfg.update(spec["reward_overrides"])
        cfg_name = f"{spec['id']}.json"
        (configs_dir / cfg_name).write_text(json.dumps(rcfg, indent=2), encoding="utf-8")

        for seed in seeds:
            runs.append(
                {
                    "run_id": f"{spec['id']}_seed{seed}",
                    "condition_id": spec["id"],
                    "condition_label": spec["label"],
                    "seed": int(seed),
                    "condim": int(spec["condim"]),
                    "nominal_mu": spec["nominal_mu"],
                    "solver": solver,
                    "xml_name": xml_name,
                    "config_name": cfg_name,
                    "num_envs": int(num_envs),
                    "iterations": int(iterations),
                    "reward_config": rcfg,
                }
            )

    manifest = {
        "num_envs": int(num_envs),
        "iterations": int(iterations),
        "solver": solver,
        "rollout_steps": 24,
        "episode_steps": 500,
        "lr": 3e-4,
        "seeds": list(seeds),
        "runs": runs,
    }
    (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _make_remote_orchestrator(remote_root: str) -> str:
    """Return Python script executed on Colab accelerator to run all 12 jobs sequentially and tar results."""
    return f"""
import json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

ROOT = Path("{remote_root}")
OUT_BASE = ROOT / "outputs"
CACHE_DIR = Path("/content/jax_xla_cache")
OUT_BASE.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(CACHE_DIR)
os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
os.environ["PYTHONUNBUFFERED"] = "1"

manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
runs = manifest["runs"]
hw_info = ""
try:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False
    )
    hw_info = res.stdout.strip()
except FileNotFoundError:
    hw_info = ""
if not hw_info:
    hw_probe = subprocess.run(
        [sys.executable, "-c", "import jax; print(f'JAX {{jax.__version__}} | {{jax.devices()}}')"],
        capture_output=True, text=True, check=False, env=dict(os.environ)
    )
    hw_info = hw_probe.stdout.strip() or "TPU/CPU"
print(f"[Remote] Hardware: {{hw_info}} | Total runs: {{len(runs)}}", flush=True)

results_meta = []
t_batch0 = time.perf_counter()

for idx, run in enumerate(runs, 1):
    rid = run["run_id"]
    run_out = OUT_BASE / rid
    done_flag = run_out / "policy.onnx"
    metrics_flag = run_out / "metrics_history.json"
    if done_flag.is_file() and metrics_flag.is_file() and done_flag.stat().st_size > 1000:
        print(f"[Batch {{idx}}/{{len(runs)}}] SKIP (already complete): {{rid}}", flush=True)
        meta_obj = json.loads((run_out / "policy_meta.json").read_text(encoding="utf-8"))
        results_meta.append({{"run_id": rid, "elapsed_sec": meta_obj.get("train_elapsed_sec", 0.0), "skipped": True}})
        continue

    if run_out.exists():
        shutil.rmtree(run_out)
    run_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", str(ROOT / "train_l7_mimic.py"),
        "--xml", str(ROOT / "assets" / run["xml_name"]),
        "--ref-npz", str(ROOT / "assets" / "shanshenbu_ref.npz"),
        "--task", "shanshenbu",
        "--num-envs", str(run["num_envs"]),
        "--iterations", str(run["iterations"]),
        "--rollout-steps", str(manifest["rollout_steps"]),
        "--episode-steps", str(manifest["episode_steps"]),
        "--lr", str(manifest["lr"]),
        "--seed", str(run["seed"]),
        "--log-every", "20",
        "--reward-config", str(ROOT / "configs" / run["config_name"]),
        "--policy-id", rid,
        "--policy-name", f"{{run['condition_label']}} (seed {{run['seed']}})",
        "--out-dir", str(run_out),
    ]
    print(f"\\n[Batch {{idx}}/{{len(runs)}}] START {{rid}} (condim={{run['condim']}}, mu={{run['nominal_mu']}}, seed={{run['seed']}})", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=dict(os.environ))
    assert proc.stdout is not None
    log_lines = []
    for line in proc.stdout:
        if line.startswith("[RL_TELEMETRY]"):
            continue
        sys.stdout.write(line)
        sys.stdout.flush()
        log_lines.append(line)
        if len(log_lines) > 120:
            log_lines.pop(0)
    rc = proc.wait()
    dt = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"Run {{rid}} failed (rc={{rc}}):\\n" + "".join(log_lines[-40:]))

    # Stamp ablation provenance inside policy_meta.json without leaking host paths
    meta_path = run_out / "policy_meta.json"
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj["ablation"] = {{
        "run_id": rid,
        "condition_id": run["condition_id"],
        "condition_label": run["condition_label"],
        "seed": run["seed"],
        "condim": run["condim"],
        "nominal_mu": run["nominal_mu"],
        "gpu": hw_info,
        "wall_clock_sec": round(dt, 2),
    }}
    meta_path.write_text(json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save space in tarball by omitting duplicated ref_motion.npz (shared shanshenbu_ref.npz exists in repo)
    ref_copy = run_out / "ref_motion.npz"
    if ref_copy.is_file():
        ref_copy.unlink()

    results_meta.append({{"run_id": rid, "elapsed_sec": round(dt, 2), "skipped": False}})
    print(f"[Batch {{idx}}/{{len(runs)}}] DONE {{rid}} in {{dt:.1f}}s (batch elapsed {{time.perf_counter()-t_batch0:.1f}}s)", flush=True)

summary_path = ROOT / "batch_summary.json"
summary_path.write_text(json.dumps({{
    "hardware": hw_info,
    "solver": manifest.get("solver", "Newton"),
    "matmul_precision": "highest",
    "total_wall_clock_sec": round(time.perf_counter() - t_batch0, 2),
    "runs": results_meta,
}}, indent=2), encoding="utf-8")

archive_path = ROOT / "track_c_ablation_bundle.tar.gz"
with tarfile.open(archive_path, "w:gz") as tf:
    tf.add(OUT_BASE, arcname="outputs")
    tf.add(summary_path, arcname="batch_summary.json")
    tf.add(ROOT / "manifest.json", arcname="manifest.json")

print(f"[Archive] Saved {{archive_path}} ({{archive_path.stat().st_size / 1e6:.2f}} MB)", flush=True)
"""


def _extract_archive(archive_path: Path, ckpt_dir: Path, raw_curves_dir: Path) -> dict[str, Any]:
    """Unpack ONNX checkpoints, policy_meta.json, and learning curves into repo layout."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_curves_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    with tarfile.open(archive_path, "r:gz") as tf:
        with tempfile.TemporaryDirectory() as td:
            tf.extractall(td, filter="data")
            td_path = Path(td)
            sum_file = td_path / "batch_summary.json"
            if sum_file.is_file():
                summary = json.loads(sum_file.read_text(encoding="utf-8"))
            outputs_dir = td_path / "outputs"
            if outputs_dir.is_dir():
                for run_dir in sorted(outputs_dir.iterdir()):
                    if not run_dir.is_dir():
                        continue
                    rid = run_dir.name
                    dst_ckpt = ckpt_dir / rid
                    dst_ckpt.mkdir(parents=True, exist_ok=True)
                    for fname in ("policy.onnx", "policy_meta.json"):
                        src = run_dir / fname
                        if src.is_file():
                            shutil.copy2(src, dst_ckpt / fname)
                    metrics_src = run_dir / "metrics_history.json"
                    if metrics_src.is_file():
                        shutil.copy2(metrics_src, raw_curves_dir / f"{rid}_metrics_history.json")
            manifest_src = td_path / "manifest.json"
            if manifest_src.is_file():
                shutil.copy2(manifest_src, raw_curves_dir / "manifest.json")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run Track C 4x3=12 Colab Contact & DR Factorial Ablation")
    p.add_argument("--session", type=str, default="mujo-probe")
    p.add_argument("--gpu", type=str, default="A100", choices=("A100", "L4", "T4"))
    p.add_argument("--solver", type=str, default="CG", choices=("Newton", "CG", "PGS"))
    p.add_argument("--remote-root", type=str, default="/content/track_c")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--iterations", type=int, default=240)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--conditions", type=str, default="", help="Optional comma-separated condition IDs subset")
    p.add_argument("--always-stop", action="store_true", help="Always stop Colab session on exit even if reused")
    p.add_argument("--keep-session", action="store_true", help="Keep session alive after completion")
    p.add_argument("--prepare-only", action="store_true", help="Build XMLs/configs locally without calling Colab")
    p.add_argument("--skip-exec", action="store_true", help="Skip remote training and only download/unpack bundle")
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]
    cond_filter = {c.strip() for c in args.conditions.split(",") if c.strip()} if args.conditions else None
    conditions = [c for c in CONDITION_SPECS if (cond_filter is None or c["id"] in cond_filter)]
    if not conditions:
        raise ValueError("No matching condition IDs selected")

    stage_dir = BENCH_DIR / "_colab_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    raw_curves_dir = RESULTS_DIR / "track_c_learning_curves"

    manifest = _build_local_bundle(
        stage_dir,
        num_envs=args.num_envs,
        iterations=args.iterations,
        seeds=seeds,
        conditions=conditions,
        solver=args.solver,
    )
    print(f"[Stage] Built {len(manifest['runs'])} run specs (solver={args.solver}, envs={args.num_envs}, iters={args.iterations}) in {stage_dir}", flush=True)
    if args.prepare_only:
        return

    colab_bin = _find_colab()
    session = args.session
    created_here = False
    remote_root = args.remote_root

    if not _session_exists(colab_bin, session):
        proc = _run_cmd([colab_bin, "new", "--gpu", args.gpu, "-s", session], check=False, retries=1)
        if proc.returncode != 0 and args.gpu == "A100":
            print("[Colab] A100 unavailable; falling back immediately to L4...", flush=True)
            _run_cmd([colab_bin, "new", "--gpu", "L4", "-s", session], check=True, retries=1)
        elif proc.returncode != 0:
            raise RuntimeError(f"Failed to provision Colab session {session} ({args.gpu})")
        created_here = True
    else:
        print(f"[Colab] Reusing active session: {session}", flush=True)

    try:
        if not args.skip_exec:
            # 1. Install dependencies once and inspect accelerator (in subprocess to avoid locking libtpu.so)
            setup_py = f"""
import os, shutil, subprocess, sys
os.makedirs("{remote_root}/assets", exist_ok=True)
os.makedirs("{remote_root}/configs", exist_ok=True)
for probe in (shutil.rmtree,):
    pass
for d in ("{remote_root}/_probe_newton_4096", "{remote_root}/_probe_cg_4096", "{remote_root}/_probe_cg_2048"):
    if os.path.isdir(d):
        shutil.rmtree(d)
if os.path.isfile("{remote_root}/assets/_probe_c0_cg.xml"):
    os.remove("{remote_root}/assets/_probe_c0_cg.xml")
try:
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=False)
except FileNotFoundError:
    pass
check_code = '''
import sys, subprocess
pkgs = []
for mod, pip_name in [
    ("mujoco", "mujoco"),
    ("mujoco.mjx", "mujoco-mjx"),
    ("optax", "optax"),
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
]:
    try:
        __import__(mod)
    except Exception:
        pkgs.append(pip_name)
if pkgs:
    print("Installing:", pkgs, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
import jax, mujoco
print("Ready! JAX:", jax.__version__, "devices:", jax.devices(), "| MuJoCo:", mujoco.__version__, flush=True)
'''
res = subprocess.run([sys.executable, "-c", check_code], check=True)
"""
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(setup_py)
                setup_file = Path(tf.name)
            try:
                _run_stream([colab_bin, "exec", "-s", session, "--timeout", "360", "-f", str(setup_file)])
            finally:
                setup_file.unlink(missing_ok=True)

            # 2. Upload trainer, ref npz, XMLs, configs, and manifest
            uploads: list[tuple[Path, str]] = [
                (RL_DIR / "config.py", f"{remote_root}/config.py"),
                (RL_DIR / "train_l7_mimic.py", f"{remote_root}/train_l7_mimic.py"),
                (RL_DIR / "assets" / "shanshenbu_ref.npz", f"{remote_root}/assets/shanshenbu_ref.npz"),
                (stage_dir / "manifest.json", f"{remote_root}/manifest.json"),
            ]
            for f in sorted((stage_dir / "assets").glob("*.xml")):
                uploads.append((f, f"{remote_root}/assets/{f.name}"))
            for f in sorted((stage_dir / "configs").glob("*.json")):
                uploads.append((f, f"{remote_root}/configs/{f.name}"))
            for loc, rem in uploads:
                _run_cmd([colab_bin, "upload", "-s", session, str(loc), rem], retries=2)

            # 3. Execute batch orchestrator (all 12 runs on warm GPU with XLA disk cache)
            orch_code = _make_remote_orchestrator(remote_root)
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(orch_code)
                orch_file = Path(tf.name)
            try:
                _run_stream([colab_bin, "exec", "-s", session, "--timeout", "7200", "-f", str(orch_file)], timeout_retries=2)
            finally:
                orch_file.unlink(missing_ok=True)

        # 4. Download single tarball and unpack
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        archive_local = RESULTS_DIR / "track_c_ablation_bundle.tar.gz"
        _run_cmd(
            [colab_bin, "download", "-s", session, f"{remote_root}/track_c_ablation_bundle.tar.gz", str(archive_local)],
            retries=3,
        )
        summary = _extract_archive(archive_local, CKPT_DIR, raw_curves_dir)
        (raw_curves_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[Done] Extracted checkpoints to {CKPT_DIR} and curves to {raw_curves_dir}", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        should_stop = (not args.keep_session) and (created_here or args.always_stop)
        if should_stop:
            print(f"[Colab] Stopping session {session}...", flush=True)
            _run_cmd([colab_bin, "stop", "-s", session], check=False, retries=3)
            _run_cmd([colab_bin, "sessions"], check=False, retries=2)


if __name__ == "__main__":
    main()
