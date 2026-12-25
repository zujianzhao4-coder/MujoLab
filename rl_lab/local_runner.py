#!/usr/bin/env python3
"""Local GPU / Apple Silicon / CPU RL training runner for Robotera L7.

Runs ``rl_lab/train_l7_mjx.py`` (stand/walk) or ``rl_lab/train_l7_mimic.py``
(shanshenbu) directly on the host machine with live ``[RL_TELEMETRY]``
streaming, actionable dependency checks, optional Studio policy installation,
and ``--dry-run`` preview mode.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = ROOT_DIR / "rl_lab"


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError, ImportError):
        return False


def _detect_local_cuda() -> tuple[bool, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False, ""
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if proc.returncode == 0 and (proc.stdout or "").strip():
            return True, proc.stdout.strip().splitlines()[0].strip()
    except (subprocess.TimeoutExpired, OSError):
        pass
    return False, ""


def _check_dependencies(python_bin: str) -> list[str]:
    """Return list of missing pip package names for MJX training."""
    required = [
        ("jax", "jax"),
        ("mujoco", "mujoco"),
        ("mujoco.mjx", "mujoco-mjx"),
        ("optax", "optax"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
    ]
    # Fast in-process check when using current interpreter
    if Path(python_bin).resolve() == Path(sys.executable).resolve():
        return [pip_name for mod, pip_name in required if not _has_module(mod)]

    probe_code = (
        "import importlib.util, json\n"
        "req = [('jax','jax'),('mujoco','mujoco'),('mujoco.mjx','mujoco-mjx'),"
        "('optax','optax'),('onnx','onnx'),('onnxruntime','onnxruntime')]\n"
        "miss = []\n"
        "for mod, pkg in req:\n"
        "    try:\n"
        "        ok = importlib.util.find_spec(mod) is not None\n"
        "    except Exception:\n"
        "        ok = False\n"
        "    if not ok:\n"
        "        miss.append(pkg)\n"
        "print(json.dumps(miss))\n"
    )
    proc = subprocess.run(
        [python_bin, "-c", probe_code],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    if proc.returncode != 0:
        return ["jax", "mujoco-mjx", "optax", "onnx"]
    try:
        parsed = json.loads((proc.stdout or "").strip().splitlines()[-1])
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return ["jax", "mujoco-mjx", "optax", "onnx"]


def build_train_command(args: argparse.Namespace) -> tuple[list[str], Path, str, Path | None]:
    task = str(args.task).strip().lower()
    is_mimic = task == "shanshenbu"
    policy_id = (args.policy_id or f"l7_{task}_local").strip()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (RL_DIR / "outputs" / policy_id).resolve()
    xml_path = Path(args.xml).resolve() if args.xml else (RL_DIR / "assets" / "l7_mjx.xml").resolve()
    trainer_script = (RL_DIR / ("train_l7_mimic.py" if is_mimic else "train_l7_mjx.py")).resolve()
    python_bin = str(args.python_bin or sys.executable).strip()

    if not trainer_script.is_file():
        raise FileNotFoundError(f"未找到本地训练脚本: {trainer_script}")
    if not xml_path.is_file():
        raise FileNotFoundError(f"未找到 L7 MJX XML: {xml_path}")

    ref_local: Path | None = None
    if is_mimic:
        ref_local = Path(args.ref_npz or (RL_DIR / "assets" / "shanshenbu_ref.npz")).resolve()
        if not ref_local.is_file():
            raise FileNotFoundError(f"未找到 DeepMimic 参考轨迹: {ref_local}")

    cmd = [
        python_bin,
        "-u",
        str(trainer_script),
        "--xml",
        str(xml_path),
        "--task",
        task,
        "--num-envs",
        str(int(args.num_envs)),
        "--iterations",
        str(int(args.iterations)),
        "--log-every",
        str(int(args.log_every)),
        "--policy-id",
        policy_id,
        "--out-dir",
        str(out_dir),
    ]
    if is_mimic and ref_local is not None:
        cmd.extend(["--ref-npz", str(ref_local)])
    if args.policy_name:
        cmd.extend(["--policy-name", str(args.policy_name)])
    if args.reward_config:
        rcfg_path = Path(args.reward_config).resolve()
        cmd.extend(["--reward-config", str(rcfg_path)])
    if args.rollout_steps is not None:
        cmd.extend(["--rollout-steps", str(int(args.rollout_steps))])
    if args.episode_steps is not None:
        cmd.extend(["--episode-steps", str(int(args.episode_steps))])
    if args.lr is not None:
        cmd.extend(["--lr", str(float(args.lr))])
    if args.seed is not None:
        cmd.extend(["--seed", str(int(args.seed))])

    return cmd, out_dir, policy_id, ref_local


def run_local_training(args: argparse.Namespace) -> int:
    cmd, out_dir, policy_id, ref_local = build_train_command(args)

    if args.dry_run:
        has_cuda, gpu_line = _detect_local_cuda()
        plan = {
            "mode": "dry_run",
            "backend": "local",
            "task": args.task,
            "policy_id": policy_id,
            "output_dir": str(out_dir),
            "cuda_detected": has_cuda,
            "gpu": gpu_line or "none",
            "command": cmd,
            "command_shell": shlex.join(cmd),
            "install_policy": bool(args.install_policy),
        }
        print("[LocalRunner] DRY RUN — skipping execution", flush=True)
        print(f"$ {plan['command_shell']}", flush=True)
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return 0

    python_bin = cmd[0]
    missing = _check_dependencies(python_bin)
    if missing:
        has_cuda, _ = _detect_local_cuda()
        install_hint = (
            "pip install jax[cuda12] mujoco-mjx optax onnx onnxruntime"
            if has_cuda
            else "pip install jax[cuda12] mujoco-mjx optax onnx  # (无 NVIDIA GPU 时使用: pip install jax mujoco-mjx optax onnx)"
        )
        print(
            f"[LocalRunner] ERROR: Missing local RL dependencies: {', '.join(missing)}\n"
            f"[LocalRunner] Please install them in your Python environment and retry:\n"
            f"  {install_hint}",
            file=sys.stderr,
            flush=True,
        )
        return 2

    has_cuda, gpu_line = _detect_local_cuda()
    if has_cuda and gpu_line:
        print(f"[LocalRunner] CUDA GPU detected: {gpu_line}", flush=True)
        print(gpu_line, flush=True)
    else:
        print("[LocalRunner] No NVIDIA CUDA GPU detected; running on local CPU/Apple Silicon backend", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"

    print(f"[LocalRunner] Launching: {shlex.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        print(f"[LocalRunner] Training exited with code {rc}", file=sys.stderr, flush=True)
        return int(rc)

    if args.install_policy:
        onnx_src = out_dir / "policy.onnx"
        meta_src = out_dir / "policy_meta.json"
        if onnx_src.is_file() and meta_src.is_file():
            pol_dir = ROOT_DIR / "policies" / policy_id
            pol_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(onnx_src, pol_dir / "policy.onnx")
            shutil.copy2(meta_src, pol_dir / "policy_meta.json")
            ref_out = out_dir / "ref_motion.npz"
            if ref_out.is_file():
                shutil.copy2(ref_out, pol_dir / "ref_motion.npz")
            elif ref_local is not None and ref_local.is_file():
                shutil.copy2(ref_local, pol_dir / "ref_motion.npz")
            print(f"[Studio] Installed policy bundle into {pol_dir}", flush=True)

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Robotera L7 MJX PPO training locally (CUDA / Apple Silicon / CPU)")
    p.add_argument("--task", type=str, choices=("stand", "walk", "shanshenbu"), default="stand")
    p.add_argument("--output-dir", "--out-dir", dest="output_dir", type=str, default="", help="Local output directory")
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=None)
    p.add_argument("--episode-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--reward-config", type=str, default="")
    p.add_argument(
        "--ref-npz",
        type=str,
        default=str(RL_DIR / "assets" / "shanshenbu_ref.npz"),
        help="Reference motion npz (used when --task shanshenbu)",
    )
    p.add_argument("--xml", type=str, default=str(RL_DIR / "assets" / "l7_mjx.xml"))
    p.add_argument("--python-bin", type=str, default=sys.executable)
    p.add_argument("--policy-id", type=str, default="")
    p.add_argument("--policy-name", type=str, default="")
    p.add_argument("--install-policy", action="store_true", help="Copy exported ONNX+meta into policies/<policy_id>/")
    p.add_argument("--dry-run", action="store_true", help="Print exact planned command and exit 0 without training")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_local_training(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
