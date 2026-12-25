#!/usr/bin/env python3
"""Colab CLI GPU training orchestrator for Robotera L7 RL tasks.

Automates:
  1. Provisioning or reusing a Colab GPU session (``colab new --gpu L4``)
  2. Uploading ``rl_lab/config.py``, trainer scripts (``train_l7_mjx.py`` or ``train_l7_mimic.py``),
     ``rl_lab/assets/l7_mjx.xml``, optional reference trajectories, and ``reward_config.json``
  3. Installing ``mujoco``, ``mujoco-mjx``, ``optax``, ``onnx``, and ``onnxruntime`` once per session
  4. Streaming live PPO training logs and ``[RL_TELEMETRY]`` lines
  5. Downloading ``policy.onnx``, ``policy_meta.json``, and ``metrics_history.json`` to ``rl_lab/outputs/``
     (and optionally installing into ``policies/<policy_id>/``)
  6. Stopping the Colab GPU session on exit unless ``--keep-session`` is passed
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = ROOT_DIR / "rl_lab"
MIMIC_DEFAULT_REFS: dict[str, str] = {
    "shanshenbu": "shanshenbu_ref.npz",
    "athletic_jump": "athletic_jump_ref.npz",
    "kungfu_kick": "kungfu_kick_ref.npz",
}


def _find_colab() -> str:
    exe = shutil.which("colab")
    if exe:
        return exe
    cand = Path.home() / ".local" / "bin" / "colab"
    if cand.is_file():
        return str(cand)
    raise FileNotFoundError("未找到 colab CLI，请确认 ~/.local/bin/colab 已安装")


_TRANSIENT_ERR_MARKERS: tuple[str, ...] = (
    "sslerror",
    "unexpected_eof_while_reading",
    "eof occurred in violation of protocol",
    "connection was lost",
    "connectionreseterror",
    "connection aborted",
    "connection closed",
    "broken pipe",
    "remotedisconnected",
    "websocket",
    "bad gateway",
    "service unavailable",
    "max retries exceeded",
    "timed out",
    "temporarily unavailable",
)

_TELEMETRY_PREFIX = "[RL_TELEMETRY]"


class _LiveStatusWriter:
    """Atomically writes ``live_status.json`` so Studio RL Cockpit mirrors CLI Colab runs."""

    def __init__(
        self,
        out_local: Path,
        *,
        policy_id: str,
        policy_name: str,
        task: str,
        gpu: str,
        session: str,
        iterations: int,
        num_envs: int,
        keep_session: bool,
        log_every: int,
    ) -> None:
        self.out_local = out_local
        self.status_path = out_local / "live_status.json"
        self.policy_id = policy_id
        self.policy_name = policy_name or policy_id
        self.task = task
        self.gpu = gpu
        self.session = session
        self.iterations = int(iterations)
        self.num_envs = int(num_envs)
        self.keep_session = bool(keep_session)
        self.log_every = int(log_every)
        self.started_at = time.time()
        self.status = "starting"
        self.stage = "正在初始化 Colab GPU 训练会话"
        self.error = ""
        self.history: list[dict[str, Any]] = []
        self.latest_metrics: dict[str, Any] = {}
        self.gpu_stats: dict[str, Any] = {}
        self.logs: list[str] = []
        self._last_flush = 0.0

    def _write(self, *, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_flush) < 1.0:
            return
        self._last_flush = now
        cur_iter = int(self.latest_metrics.get("iter", 0) or 0)
        if self.status == "completed":
            progress_pct = 100.0
        elif self.iterations > 0:
            progress_pct = round(min(99.5, max(0.0, 100.0 * cur_iter / self.iterations)), 2)
        else:
            progress_pct = 0.0
        payload = {
            "job_id": f"cli-{self.policy_id}",
            "run_id": self.policy_id,
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "task": self.task,
            "compute_target": "colab",
            "gpu": self.gpu,
            "session": self.session,
            "status": self.status,
            "stage": self.stage,
            "iter": cur_iter,
            "iterations": self.iterations,
            "max_iterations": self.iterations,
            "num_envs": self.num_envs,
            "keep_session": self.keep_session,
            "log_every": self.log_every,
            "out_dir": str(self.out_local),
            "pid": os.getpid(),
            "started_at": self.started_at,
            "elapsed_sec": round(max(0.0, now - self.started_at), 2),
            "progress_pct": progress_pct,
            "gpu_stats": dict(self.gpu_stats),
            "latest_metrics": dict(self.latest_metrics),
            "history": self.history[-5000:],
            "logs": self.logs[-250:],
            "error": self.error,
            "updated_at": now,
        }
        try:
            self.out_local.mkdir(parents=True, exist_ok=True)
            tmp = self.out_local / "live_status.json.tmp"
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.status_path)
        except OSError:
            pass

    def set_stage(self, status: str, stage: str, *, error: str = "") -> None:
        self.status = status
        self.stage = stage
        if error:
            self.error = error
        self._write(force=True)

    def ingest_line(self, line: str) -> None:
        stripped = (line or "").strip()
        if not stripped:
            return
        if stripped.startswith(_TELEMETRY_PREFIX):
            raw_json = stripped[len(_TELEMETRY_PREFIX) :].strip()
            try:
                obj = json.loads(raw_json)
            except Exception:
                return
            if not isinstance(obj, dict):
                return
            gpu = obj.get("gpu")
            if isinstance(gpu, dict):
                self.gpu_stats = {k: v for k, v in gpu.items() if v is not None}
            row = {k: v for k, v in obj.items() if k != "gpu"}
            it = row.get("iter")
            if isinstance(it, int) and self.history:
                last_it = self.history[-1].get("iter")
                if isinstance(last_it, int):
                    if it == last_it:
                        self.history[-1] = {**self.history[-1], **row}
                    elif it < last_it:
                        self.history = [r for r in self.history if isinstance(r.get("iter"), int) and r["iter"] < it]
                        self.history.append(row)
                    else:
                        self.history.append(row)
                else:
                    self.history.append(row)
            else:
                self.history.append(row)
            self.latest_metrics = dict(self.history[-1])
            self.status = "running"
            if isinstance(it, int):
                self.stage = f"PPO 训练中 ({it}/{self.iterations})"
            self._write(force=True)
            return

        self.logs.append(stripped)
        if len(self.logs) > 250:
            self.logs = self.logs[-250:]
        if "[Init]" in stripped:
            self.status = "running"
            self.stage = "初始化 MJX 并行环境"
            self._write(force=True)
        elif "[JIT]" in stripped:
            self.status = "running"
            self.stage = "JIT 编译完成，进入全速训练"
            self._write(force=True)
        elif "[Done]" in stripped:
            self.stage = "训练完成，正在下载产出的 ONNX 策略"
            self._write(force=True)
        else:
            self._write(force=False)


def _is_transient_colab_error(output: str) -> bool:
    low = (output or "").lower()
    return any(m in low for m in _TRANSIENT_ERR_MARKERS)


def _run(
    cmd: list[str],
    *,
    stream: bool = False,
    check: bool = True,
    retries: int = 2,
) -> subprocess.CompletedProcess[str]:
    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(max(0, retries) + 1):
        print(f"$ {' '.join(cmd)}", flush=True)
        if stream:
            proc = subprocess.run(cmd, text=True, check=False)
            combined = ""
        else:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.stdout:
                print(proc.stdout.strip(), flush=True)
            if proc.stderr:
                print(proc.stderr.strip(), file=sys.stderr, flush=True)
            combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        last_proc = proc
        if proc.returncode == 0:
            return proc
        if attempt < retries and _is_transient_colab_error(combined):
            wait_s = 3.0 * (attempt + 1)
            print(
                f"[Colab] Transient network/SSL error on attempt {attempt + 1}/{retries + 1}; retrying in {wait_s:.0f}s...",
                flush=True,
            )
            time.sleep(wait_s)
            continue
        break
    assert last_proc is not None
    if check and last_proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {last_proc.returncode}): {' '.join(cmd)}")
    return last_proc


def _cleanup_remote_trainers(colab_bin: str, session: str) -> None:
    """Safely terminate any lingering remote ``train_l7_*`` GPU process before retrying."""
    cleanup_code = (
        "import subprocess, time\n"
        "try:\n"
        "    res = subprocess.run(['pkill', '-f', 'train_l7_'], check=False)\n"
        "    if res.returncode == 0:\n"
        "        time.sleep(2.0)\n"
        "    print(f'[Colab] Remote trainer cleanup (pkill -f train_l7_) rc={res.returncode}', flush=True)\n"
        "except FileNotFoundError:\n"
        "    print('[Colab] pkill not available; skipping remote cleanup', flush=True)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(cleanup_code)
        cleanup_script = Path(tf.name)
    try:
        proc = subprocess.run(
            [colab_bin, "exec", "-s", session, "--timeout", "45", "-f", str(cleanup_script)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.stdout and proc.stdout.strip():
            print(proc.stdout.strip(), flush=True)
        elif proc.returncode != 0 and proc.stderr and proc.stderr.strip():
            print(f"[Colab] Remote cleanup warning (rc={proc.returncode}): {proc.stderr.strip()}", flush=True)
    except Exception as exc:
        print(f"[Colab] Remote cleanup skipped due to error: {exc}", flush=True)
    finally:
        cleanup_script.unlink(missing_ok=True)


def _run_stream_capture(
    cmd: list[str],
    *,
    on_line: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    """Stream subprocess output line-by-line (flushing [RL_TELEMETRY] immediately) and capture tail."""
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    captured: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if on_line is not None:
            try:
                on_line(line)
            except Exception:
                pass
        captured.append(line)
        if len(captured) > 400:
            captured.pop(0)
    rc = proc.wait()
    return rc, "".join(captured)


def _run_colab_exec_with_retry(
    cmd: list[str],
    *,
    max_retries: int = 2,
    on_line: Callable[[str], None] | None = None,
    on_retry: Callable[[int, float], None] | None = None,
) -> None:
    """Run ``colab exec`` streaming live output, retrying on transient SSL/WebSocket disconnects."""
    for attempt in range(max_retries + 1):
        rc, tail = _run_stream_capture(cmd, on_line=on_line)
        if rc == 0:
            return
        if _is_transient_colab_error(tail) and attempt < max_retries:
            wait_s = 5.0 * (attempt + 1)
            print(
                f"[Colab] Transient connection/SSL failure (attempt {attempt + 1}/{max_retries + 1}); "
                f"retrying in {wait_s:.0f}s...",
                flush=True,
            )
            time.sleep(wait_s)
            if on_retry is not None:
                on_retry(attempt + 1, wait_s)
            continue
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")


def _session_exists(colab_bin: str, session: str) -> bool:
    for attempt in range(3):
        proc = subprocess.run([colab_bin, "sessions"], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return session in (proc.stdout or "")
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        if attempt < 2 and _is_transient_colab_error(combined):
            time.sleep(2.0 * (attempt + 1))
            continue
        break
    return False


def launch_training(args: argparse.Namespace) -> Path:
    colab_bin = _find_colab()
    session = args.session
    created_here = False

    if not _session_exists(colab_bin, session):
        _run([colab_bin, "new", "--gpu", args.gpu, "-s", session])
        created_here = True
    else:
        print(f"[Colab] Reusing active session: {session}", flush=True)

    policy_id = args.policy_id or f"l7_{args.task}_v1"
    out_local = Path(args.out_dir).resolve() if args.out_dir else (RL_DIR / "outputs" / policy_id)
    out_local.mkdir(parents=True, exist_ok=True)
    remote_work = "/content/rl_lab"
    remote_out = f"{remote_work}/out"
    is_mimic = args.task in MIMIC_DEFAULT_REFS
    ref_local: Path | None = None
    if is_mimic:
        ref_local = (
            Path(args.ref_npz).resolve()
            if args.ref_npz
            else (RL_DIR / "assets" / MIMIC_DEFAULT_REFS[args.task]).resolve()
        )
    live_status = _LiveStatusWriter(
        out_local,
        policy_id=policy_id,
        policy_name=args.policy_name or policy_id,
        task=args.task,
        gpu=args.gpu,
        session=session,
        iterations=args.iterations,
        num_envs=args.num_envs,
        keep_session=args.keep_session,
        log_every=args.log_every,
    )
    live_status.set_stage("starting", "正在检查 Colab GPU 环境与依赖")

    try:
        # 1. Create remote dirs & install missing packages once
        setup_code = f"""
import os, subprocess, sys
os.makedirs("{remote_work}/assets", exist_ok=True)
os.makedirs("{remote_out}", exist_ok=True)
print("=== GPU Check ===", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=False)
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
    print("Installing missing packages:", pkgs, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
else:
    print("All RL dependencies already installed!", flush=True)
import jax, mujoco
from mujoco import mjx
print("Ready! JAX:", jax.__version__, "devices:", jax.devices(), "| MuJoCo:", mujoco.__version__, flush=True)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(setup_code)
            setup_script = Path(tf.name)
        try:
            _run_colab_exec_with_retry(
                [colab_bin, "exec", "-s", session, "--timeout", "300", "-f", str(setup_script)],
                max_retries=2,
                on_line=live_status.ingest_line,
            )
        finally:
            setup_script.unlink(missing_ok=True)

        # 2. Upload clean scripts & MJX XML (+ mimic reference pack when mimic)
        live_status.set_stage("starting", "正在上传训练脚本与 MJX 模型资产")
        uploads = [
            (RL_DIR / "config.py", f"{remote_work}/config.py"),
            (RL_DIR / "assets" / "l7_mjx.xml", f"{remote_work}/assets/l7_mjx.xml"),
        ]
        remote_ref_npz = ""
        if is_mimic:
            assert ref_local is not None
            if not ref_local.is_file():
                raise FileNotFoundError(f"Missing DeepMimic reference npz: {ref_local}")
            remote_ref_npz = f"{remote_work}/assets/{ref_local.name}"
            uploads.append((RL_DIR / "train_l7_mimic.py", f"{remote_work}/train_l7_mimic.py"))
            uploads.append((ref_local, remote_ref_npz))
        else:
            uploads.append((RL_DIR / "train_l7_mjx.py", f"{remote_work}/train_l7_mjx.py"))

        remote_reward_cfg = ""
        if args.reward_config:
            rcfg_local = Path(args.reward_config).resolve()
            remote_reward_cfg = f"{remote_work}/reward_config.json"
            uploads.append((rcfg_local, remote_reward_cfg))

        for loc, rem in uploads:
            _run([colab_bin, "upload", "-s", session, str(loc), rem])

        # 3. Execute training with streaming output (+ safe pkill retry on WebSocket drops)
        trainer_script = f"{remote_work}/train_l7_mimic.py" if is_mimic else f"{remote_work}/train_l7_mjx.py"
        train_cmd = [
            "python3",
            "-u",
            trainer_script,
            "--xml",
            f"{remote_work}/assets/l7_mjx.xml",
            "--task",
            args.task,
            "--num-envs",
            str(args.num_envs),
            "--iterations",
            str(args.iterations),
            "--rollout-steps",
            str(args.rollout_steps),
            "--episode-steps",
            str(args.episode_steps),
            "--lr",
            str(args.lr),
            "--seed",
            str(args.seed),
            "--log-every",
            str(args.log_every),
            "--policy-id",
            policy_id,
            "--out-dir",
            remote_out,
        ]
        if is_mimic and remote_ref_npz:
            train_cmd.extend(["--ref-npz", remote_ref_npz])
        if args.policy_name:
            train_cmd.extend(["--policy-name", args.policy_name])
        if remote_reward_cfg:
            train_cmd.extend(["--reward-config", remote_reward_cfg])

        driver_code = f"""
import os, subprocess, sys, time
try:
    _pk = subprocess.run(["pkill", "-f", "train_l7_"], check=False)
    if _pk.returncode == 0:
        print("[Colab] Cleaned stale remote train_l7_* process before launch", flush=True)
        time.sleep(2.0)
except FileNotFoundError:
    pass
cmd = {json.dumps(train_cmd)}
env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
print("Running:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
assert proc.stdout is not None
try:
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
if rc != 0:
    raise RuntimeError(f"Training script exited with code {{rc}}")
"""
        exec_timeout_sec = max(2400, min(5400, int(args.iterations * 10 + 600)))
        live_status.set_stage("running", "正在 Colab GPU 启动 MJX PPO 训练")

        def _on_train_retry(attempt_num: int, _wait_s: float) -> None:
            live_status.set_stage("running", f"连接中断，清理远端残留进程并第 {attempt_num} 次重试")
            _cleanup_remote_trainers(colab_bin, session)

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(driver_code)
            driver_script = Path(tf.name)
        try:
            _run_colab_exec_with_retry(
                [colab_bin, "exec", "-s", session, "--timeout", str(exec_timeout_sec), "-f", str(driver_script)],
                max_retries=2,
                on_line=live_status.ingest_line,
                on_retry=_on_train_retry,
            )
        finally:
            driver_script.unlink(missing_ok=True)

        # 4. Download artifacts locally (with automatic transient SSL/network retry)
        live_status.set_stage("running", "训练完成，正在下载 ONNX 与指标产物")
        for fname in ("policy.onnx", "policy_meta.json", "metrics_history.json"):
            _run([colab_bin, "download", "-s", session, f"{remote_out}/{fname}", str(out_local / fname)], retries=3)

        onnx_local = out_local / "policy.onnx"
        if not onnx_local.is_file() or onnx_local.stat().st_size < 100:
            raise RuntimeError(f"Downloaded policy.onnx is missing or corrupt: {onnx_local}")

        if is_mimic:
            assert ref_local is not None
            local_ref_out = out_local / ref_local.name
            dl_ref = _run(
                [colab_bin, "download", "-s", session, f"{remote_out}/{ref_local.name}", str(local_ref_out)],
                check=False,
            )
            if dl_ref.returncode != 0 or not local_ref_out.is_file():
                dl_legacy = _run(
                    [colab_bin, "download", "-s", session, f"{remote_out}/ref_motion.npz", str(local_ref_out)],
                    check=False,
                )
                if dl_legacy.returncode != 0 or not local_ref_out.is_file():
                    shutil.copy2(ref_local, local_ref_out)

        # Also install into Studio policies/ directory if requested
        if args.install_policy:
            pol_dir = ROOT_DIR / "policies" / policy_id
            pol_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_local / "policy.onnx", pol_dir / "policy.onnx")
            shutil.copy2(out_local / "policy_meta.json", pol_dir / "policy_meta.json")
            if (out_local / "metrics_history.json").is_file():
                shutil.copy2(out_local / "metrics_history.json", pol_dir / "metrics_history.json")
            if is_mimic and ref_local is not None:
                src_ref = out_local / ref_local.name
                if src_ref.is_file():
                    shutil.copy2(src_ref, pol_dir / ref_local.name)
                elif ref_local.is_file():
                    shutil.copy2(ref_local, pol_dir / ref_local.name)
            print(f"[Studio] Installed policy bundle into {pol_dir}", flush=True)

        live_status.set_stage("completed", "训练完成并已保存策略产物")
        return out_local
    except KeyboardInterrupt:
        live_status.set_stage("stopped", "训练已手动停止")
        raise
    except Exception as exc:
        live_status.set_stage("failed", "训练异常失败", error=str(exc))
        raise
    finally:
        if created_here and not args.keep_session:
            print(f"[Colab] Stopping GPU session {session} to save compute units...", flush=True)
            _run([colab_bin, "stop", "-s", session], check=False, retries=3)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch Robotera L7 MJX PPO training on Colab GPU")
    p.add_argument("--gpu", type=str, default="L4", choices=("T4", "L4", "A100", "H100"))
    p.add_argument("--session", type=str, default="l7-rl-lab")
    p.add_argument("--keep-session", action="store_true", help="Keep Colab GPU alive after run for fast follow-up runs")
    p.add_argument(
        "--task",
        type=str,
        choices=("stand", "walk", "shanshenbu", "athletic_jump", "kungfu_kick"),
        default="stand",
    )
    p.add_argument(
        "--ref-npz",
        type=str,
        default="",
        help="Reference motion npz (defaults to rl_lab/assets/<task>_ref.npz for mimic tasks)",
    )
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--rollout-steps", type=int, default=24)
    p.add_argument("--episode-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--reward-config", type=str, default="")
    p.add_argument("--policy-id", type=str, default="")
    p.add_argument("--policy-name", type=str, default="")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--install-policy", action="store_true", help="Copy exported ONNX+meta into policies/<policy_id>/")
    return p.parse_args()


if __name__ == "__main__":
    launch_training(parse_args())
