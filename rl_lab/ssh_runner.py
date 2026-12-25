#!/usr/bin/env python3
"""Remote SSH GPU server RL training runner for Robotera L7 (BYOGPU).

Automates training on any user-owned Linux GPU box (lab RTX 4090/A100/H100,
AutoDL, RunPod, university cluster) using standard OpenSSH + SCP with key-based
authentication (never plaintext passwords, never ``shell=True``):

  1. ``ssh`` create remote run directories (``assets/`` and ``out/``)
  2. ``scp`` upload ``rl_lab/config.py``, trainer script, ``rl_lab/assets/l7_mjx.xml``,
     optional ``reward_config.json``, and optional DeepMimic reference ``.npz``
  3. ``ssh`` execute remote training and stream live ``[RL_TELEMETRY]`` lines
  4. ``scp`` download ``policy.onnx``, ``policy_meta.json``, ``metrics_history.json``
     (and ``ref_motion.npz`` for mimic) back to ``--output-dir``
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = ROOT_DIR / "rl_lab"

_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9])?$")
_SINGLE_CHAR_HOST_RE = re.compile(r"^[A-Za-z0-9]$")
_SSH_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_CONDA_ENV_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SHELL_META_RE = re.compile(r"[;&|$`<>(){}\r\n\x00'\"!\\]")
_WHITESPACE_RE = re.compile(r"\s")


# ---------------------------------------------------------------------------
# Strict standalone validation (guards against option & shell injection)
# ---------------------------------------------------------------------------
def _validate_host(host: str) -> str:
    clean = str(host or "").strip()
    if not clean:
        raise ValueError("Missing required --host")
    if clean.startswith("-"):
        raise ValueError(f"Invalid --host (must not start with '-'): {clean!r}")
    if _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean) or ".." in clean:
        raise ValueError(f"Invalid --host (disallowed characters): {clean!r}")
    ip_cand = clean[1:-1] if (clean.startswith("[") and clean.endswith("]")) else clean
    try:
        ipaddress.ip_address(ip_cand)
        return clean
    except ValueError:
        pass
    if not (_HOSTNAME_RE.match(clean) or _SINGLE_CHAR_HOST_RE.match(clean)):
        raise ValueError(f"Invalid --host hostname/IP: {clean!r}")
    return clean


def _validate_user(user: str) -> str:
    clean = str(user or "").strip()
    if not clean:
        raise ValueError("Missing required --user")
    if clean.startswith("-") or not _SSH_USER_RE.match(clean):
        raise ValueError(f"Invalid --user: {clean!r}")
    return clean


def _validate_port(port: int) -> int:
    if isinstance(port, bool) or not (1 <= int(port) <= 65535):
        raise ValueError(f"Invalid --port (must be 1..65535): {port!r}")
    return int(port)


def _validate_identity_file(path: str) -> str:
    clean = str(path or "").strip()
    if not clean:
        return ""
    if clean.startswith("-") or _SHELL_META_RE.search(clean) or any(ord(c) < 32 for c in clean):
        raise ValueError(f"Invalid --identity-file: {clean!r}")
    return clean


def _validate_remote_workdir(path: str) -> str:
    clean = str(path or "").strip() or "~/mujolab_rl_runs"
    if clean.startswith("-") or _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean):
        raise ValueError(f"Invalid --remote-workdir: {clean!r}")
    if ".." in clean.split("/"):
        raise ValueError(f"Invalid --remote-workdir ('..' forbidden): {clean!r}")
    return clean


def _validate_python_bin(python_bin: str) -> str:
    clean = str(python_bin or "").strip() or "python3"
    if clean.startswith("-") or _WHITESPACE_RE.search(clean) or _SHELL_META_RE.search(clean):
        raise ValueError(f"Invalid --python-bin: {clean!r}")
    return clean


def _validate_conda_env(conda_env: str) -> str:
    clean = str(conda_env or "").strip()
    if not clean:
        return ""
    if clean.startswith("-") or not _CONDA_ENV_RE.match(clean) or ".." in clean.split("/"):
        raise ValueError(f"Invalid --conda-env: {clean!r}")
    return clean


def _validate_policy_id(policy_id: str) -> str:
    clean = str(policy_id or "").strip()
    if not clean or not _SAFE_IDENT_RE.match(clean):
        raise ValueError(f"Invalid --policy-id: {clean!r}")
    return clean


def _parse_extra_env(entries: list[str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in entries or []:
        if "=" not in item:
            raise ValueError(f"Invalid --env entry (expected KEY=VALUE): {item!r}")
        key, val = item.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.match(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")
        if "password" in key.lower():
            raise ValueError(f"Refusing password-like env var: {key!r}")
        if any(ch in val for ch in ("\n", "\r", "\x00")):
            raise ValueError(f"Invalid control character in env var value for {key!r}")
        result[key] = val
    return result


# ---------------------------------------------------------------------------
# SSH / SCP command builders (argv lists only, shlex.quote on remote commands)
# ---------------------------------------------------------------------------
def _ssh_base_args(
    ssh_bin: str,
    *,
    port: int,
    identity_file: str,
    connect_timeout: int,
) -> list[str]:
    cmd = [
        ssh_bin,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-p",
        str(port),
    ]
    if identity_file:
        cmd.extend(["-i", os.path.expanduser(identity_file)])
    return cmd


def _scp_base_args(
    scp_bin: str,
    *,
    port: int,
    identity_file: str,
    connect_timeout: int,
) -> list[str]:
    cmd = [
        scp_bin,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-P",
        str(port),
    ]
    if identity_file:
        cmd.extend(["-i", os.path.expanduser(identity_file)])
    return cmd


def _remote_shell_path_expr(remote_dir: str) -> str:
    """Safely represent a remote directory in POSIX sh while expanding leading ``~/``."""
    clean = remote_dir.rstrip("/") or "/"
    if clean == "~":
        return '"$HOME"'
    if clean.startswith("~/"):
        rel = clean[2:]
        return f'"$HOME"/{shlex.quote(rel)}'
    return shlex.quote(clean)


def _scp_remote_path(remote_dir: str, rel_file: str) -> str:
    """Build remote path portion for ``scp user@host:<path>``."""
    clean = remote_dir.rstrip("/")
    if clean == "~":
        return rel_file
    if clean.startswith("~/"):
        return f"{clean[2:]}/{rel_file}"
    return f"{clean}/{rel_file}"


def build_ssh_plan(args: argparse.Namespace) -> dict[str, Any]:
    host = _validate_host(args.host)
    user = _validate_user(args.user)
    port = _validate_port(args.port)
    identity_file = _validate_identity_file(args.identity_file)
    remote_workdir = _validate_remote_workdir(args.remote_workdir)
    remote_python = _validate_python_bin(args.python_bin)
    conda_env = _validate_conda_env(args.conda_env)
    extra_env = _parse_extra_env(args.env)

    task = str(args.task).strip().lower()
    is_mimic = task == "shanshenbu"
    policy_id = _validate_policy_id(args.policy_id or f"l7_{task}_ssh")
    out_local = Path(args.output_dir).resolve() if args.output_dir else (RL_DIR / "outputs" / policy_id).resolve()

    trainer_name = "train_l7_mimic.py" if is_mimic else "train_l7_mjx.py"
    trainer_local = (RL_DIR / trainer_name).resolve()
    config_local = (RL_DIR / "config.py").resolve()
    xml_local = (RL_DIR / "assets" / "l7_mjx.xml").resolve()
    if not trainer_local.is_file():
        raise FileNotFoundError(f"Missing trainer script: {trainer_local}")
    if not config_local.is_file():
        raise FileNotFoundError(f"Missing rl_lab/config.py: {config_local}")
    if not xml_local.is_file():
        raise FileNotFoundError(f"Missing L7 MJX XML: {xml_local}")

    ref_local: Path | None = None
    if is_mimic:
        ref_local = Path(args.ref_npz or (RL_DIR / "assets" / "shanshenbu_ref.npz")).resolve()
        if not ref_local.is_file():
            raise FileNotFoundError(f"Missing DeepMimic reference npz: {ref_local}")

    reward_cfg_local: Path | None = None
    if args.reward_config:
        reward_cfg_local = Path(args.reward_config).resolve()
        if not args.dry_run and not reward_cfg_local.is_file():
            raise FileNotFoundError(f"Missing reward_config JSON: {reward_cfg_local}")

    ssh_bin = shutil.which("ssh") or "ssh"
    scp_bin = shutil.which("scp") or "scp"
    dest = f"{user}@{host}"
    timeout = max(3, int(args.connect_timeout))
    ssh_base = _ssh_base_args(ssh_bin, port=port, identity_file=identity_file, connect_timeout=timeout)
    scp_base = _scp_base_args(scp_bin, port=port, identity_file=identity_file, connect_timeout=timeout)

    remote_run_dir = f"{remote_workdir.rstrip('/')}/{policy_id}"
    remote_dir_expr = _remote_shell_path_expr(remote_run_dir)

    # Step 1: mkdir remote run dir & resolve absolute path
    mkdir_remote_sh = f"mkdir -p {remote_dir_expr}/assets {remote_dir_expr}/out && cd {remote_dir_expr} && pwd"
    mkdir_cmd = [*ssh_base, "--", dest, mkdir_remote_sh]

    # Step 2: scp upload files
    upload_pairs: list[tuple[Path, str]] = [
        (config_local, "config.py"),
        (trainer_local, trainer_name),
        (xml_local, "assets/l7_mjx.xml"),
    ]
    remote_ref_rel = ""
    if is_mimic and ref_local is not None:
        safe_ref_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", ref_local.name)
        remote_ref_rel = f"assets/{safe_ref_name}"
        upload_pairs.append((ref_local, remote_ref_rel))
    remote_rcfg_rel = ""
    if reward_cfg_local is not None:
        remote_rcfg_rel = "reward_config.json"
        upload_pairs.append((reward_cfg_local, remote_rcfg_rel))

    upload_cmds = [
        [*scp_base, "--", str(local_p), f"{dest}:{_scp_remote_path(remote_run_dir, rel)}"]
        for local_p, rel in upload_pairs
    ]

    # Step 3: remote training command (fully shlex.quote'd)
    remote_trainer_argv: list[str] = [
        remote_python,
        "-u",
        trainer_name,
        "--xml",
        "assets/l7_mjx.xml",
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
        "out",
    ]
    if is_mimic and remote_ref_rel:
        remote_trainer_argv.extend(["--ref-npz", remote_ref_rel])
    if args.policy_name:
        remote_trainer_argv.extend(["--policy-name", str(args.policy_name)])
    if remote_rcfg_rel:
        remote_trainer_argv.extend(["--reward-config", remote_rcfg_rel])
    if args.rollout_steps is not None:
        remote_trainer_argv.extend(["--rollout-steps", str(int(args.rollout_steps))])
    if args.episode_steps is not None:
        remote_trainer_argv.extend(["--episode-steps", str(int(args.episode_steps))])
    if args.lr is not None:
        remote_trainer_argv.extend(["--lr", str(float(args.lr))])
    if args.seed is not None:
        remote_trainer_argv.extend(["--seed", str(int(args.seed))])

    if conda_env:
        cflag = "-p" if conda_env.startswith("/") else "-n"
        remote_exec_argv = ["conda", "run", "--no-capture-output", cflag, conda_env, *remote_trainer_argv]
    else:
        remote_exec_argv = remote_trainer_argv

    env_prefix = ["env", "PYTHONUNBUFFERED=1"]
    for ek, ev in extra_env.items():
        env_prefix.append(f"{ek}={ev}")
    remote_exec_str = shlex.join([*env_prefix, *remote_exec_argv])
    train_remote_sh = f"cd {remote_dir_expr} && {remote_exec_str}"
    train_cmd = [*ssh_base, "--", dest, train_remote_sh]

    # Step 4: scp download exported artifacts
    download_files = ["policy.onnx", "policy_meta.json", "metrics_history.json"]
    if is_mimic:
        download_files.append("ref_motion.npz")
    download_cmds = [
        [*scp_base, "--", f"{dest}:{_scp_remote_path(remote_run_dir, f'out/{fname}')}", str(out_local / fname)]
        for fname in download_files
    ]

    return {
        "dest": dest,
        "host": host,
        "user": user,
        "port": port,
        "task": task,
        "is_mimic": is_mimic,
        "policy_id": policy_id,
        "output_dir": str(out_local),
        "remote_run_dir": remote_run_dir,
        "ref_local": str(ref_local) if ref_local else "",
        "mkdir_cmd": mkdir_cmd,
        "upload_pairs": [(str(p), r) for p, r in upload_pairs],
        "upload_cmds": upload_cmds,
        "train_cmd": train_cmd,
        "download_files": download_files,
        "download_cmds": download_cmds,
        "ssh_base": ssh_base,
        "scp_base": scp_base,
    }


def _run_checked(cmd: list[str], *, label: str) -> subprocess.CompletedProcess[str]:
    print(f"[SSH] {label}: {shlex.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.stdout and proc.stdout.strip():
        print(proc.stdout.strip(), flush=True)
    if proc.stderr and proc.stderr.strip():
        print(proc.stderr.strip(), file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"SSH step failed ({label}, exit={proc.returncode})")
    return proc


def run_ssh_training(args: argparse.Namespace) -> int:
    plan = build_ssh_plan(args)

    if args.dry_run:
        summary = {
            "mode": "dry_run",
            "backend": "ssh",
            "dest": plan["dest"],
            "port": plan["port"],
            "task": plan["task"],
            "policy_id": plan["policy_id"],
            "output_dir": plan["output_dir"],
            "remote_run_dir": plan["remote_run_dir"],
            "steps": {
                "1_mkdir": shlex.join(plan["mkdir_cmd"]),
                "2_upload": [shlex.join(c) for c in plan["upload_cmds"]],
                "3_train": shlex.join(plan["train_cmd"]),
                "4_download": [shlex.join(c) for c in plan["download_cmds"]],
            },
        }
        print("[SSHRunner] DRY RUN — skipping remote execution", flush=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    if not shutil.which("ssh") or not shutil.which("scp"):
        print("[SSHRunner] ERROR: Local 'ssh' and 'scp' binaries are required.", file=sys.stderr, flush=True)
        return 2

    out_local = Path(plan["output_dir"])
    out_local.mkdir(parents=True, exist_ok=True)
    dest = plan["dest"]
    scp_base = plan["scp_base"]

    # Step 1: Create remote directories & get canonical absolute remote path
    mkdir_proc = _run_checked(plan["mkdir_cmd"], label="Creating remote run directory")
    resolved_lines = [ln.strip() for ln in (mkdir_proc.stdout or "").splitlines() if ln.strip()]
    resolved_remote_dir = resolved_lines[-1] if resolved_lines and resolved_lines[-1].startswith("/") else ""

    # Step 2: Upload scripts & assets
    for (local_path, rel_path), default_cmd in zip(plan["upload_pairs"], plan["upload_cmds"]):
        if resolved_remote_dir:
            cmd = [*scp_base, "--", local_path, f"{dest}:{resolved_remote_dir}/{rel_path}"]
        else:
            cmd = default_cmd
        _run_checked(cmd, label=f"Uploading {rel_path}")

    # Step 3: Stream remote training stdout/stderr line by line ([RL_TELEMETRY] live)
    print(f"[SSH] Starting remote training on {dest}:{plan['port']}...", flush=True)
    proc = subprocess.Popen(
        plan["train_cmd"],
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
        print(f"[SSH] Remote training exited with code {rc}", file=sys.stderr, flush=True)
        return int(rc)

    # Step 4: Download exported policy bundle
    print(f"[SSH] Downloading exported artifacts to {out_local}...", flush=True)
    for fname, default_cmd in zip(plan["download_files"], plan["download_cmds"]):
        if resolved_remote_dir:
            cmd = [*scp_base, "--", f"{dest}:{resolved_remote_dir}/out/{fname}", str(out_local / fname)]
        else:
            cmd = default_cmd
        if fname == "ref_motion.npz":
            dl = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if dl.returncode != 0 and plan["ref_local"]:
                shutil.copy2(plan["ref_local"], out_local / "ref_motion.npz")
        else:
            _run_checked(cmd, label=f"Downloading {fname}")

    onnx_local = out_local / "policy.onnx"
    if not onnx_local.is_file() or onnx_local.stat().st_size < 100:
        raise RuntimeError(f"Downloaded policy.onnx is missing or corrupt: {onnx_local}")

    if args.install_policy:
        pol_dir = ROOT_DIR / "policies" / plan["policy_id"]
        pol_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_local / "policy.onnx", pol_dir / "policy.onnx")
        shutil.copy2(out_local / "policy_meta.json", pol_dir / "policy_meta.json")
        if (out_local / "ref_motion.npz").is_file():
            shutil.copy2(out_local / "ref_motion.npz", pol_dir / "ref_motion.npz")
        elif plan["is_mimic"] and plan["ref_local"] and Path(plan["ref_local"]).is_file():
            shutil.copy2(plan["ref_local"], pol_dir / "ref_motion.npz")
        print(f"[Studio] Installed policy bundle into {pol_dir}", flush=True)

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch Robotera L7 MJX PPO training on a remote SSH GPU server")
    p.add_argument("--host", type=str, required=True, help="Remote hostname or IP (no leading '-')")
    p.add_argument("--user", type=str, required=True, help="Remote SSH username")
    p.add_argument("--port", type=int, default=22, help="Remote SSH port (1..65535)")
    p.add_argument("--identity-file", type=str, default="", help="Optional SSH private key path")
    p.add_argument("--remote-workdir", type=str, default="~/mujolab_rl_runs", help="Remote working directory")
    p.add_argument("--python-bin", type=str, default="python3", help="Remote Python binary")
    p.add_argument("--conda-env", type=str, default="", help="Optional remote Conda environment name or path")
    p.add_argument("--env", action="append", default=[], help="Extra remote environment variable (KEY=VALUE)")
    p.add_argument("--connect-timeout", type=int, default=10, help="SSH ConnectTimeout seconds")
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
    p.add_argument("--policy-id", type=str, default="")
    p.add_argument("--policy-name", type=str, default="")
    p.add_argument("--install-policy", action="store_true", help="Copy downloaded ONNX+meta into policies/<policy_id>/")
    p.add_argument("--dry-run", action="store_true", help="Print planned SSH/SCP commands and exit 0")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        return run_ssh_training(parse_args(argv))
    except ValueError as exc:
        print(f"[SSHRunner] Validation error: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
