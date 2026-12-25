"""Thread-safe RL training, Colab GPU telemetry, Sim2Sim eval, and Eureka NL manager."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from studio.core.config import LOG, MOTIONS_DIR, POLICIES_DIR, ROOT_DIR, ensure_dir, safe_float
from studio.rl.compute import (
    DEFAULT_RL_FRAMEWORK,
    VALID_RL_FRAMEWORKS,
    ComputeRegistry,
    ComputeTargetNotFoundError,
    list_rl_frameworks,
    validate_rl_framework,
)

VALID_TASKS = ("stand", "walk", "shanshenbu")
VALID_GPUS = ("T4", "L4", "A100", "H100")
_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
_TELEMETRY_PREFIX = "[RL_TELEMETRY]"
_COLAB_USAGE_BALANCE_RE = re.compile(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_COLAB_USAGE_RATE_RE = re.compile(r"Usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_COLAB_USAGE_ASSIGN_RE = re.compile(r"Active\s+assignments:\s*([0-9]+)", re.IGNORECASE)
_COLAB_SESSION_LINE_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(.+?)\s*$")
_COLAB_HARDWARE_RE = re.compile(r"Hardware:\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)
_GPU_NAME_TOKEN_RE = re.compile(r"\b(H100|A100|L4|V100|T4|A10G|P100|TPU|CPU)\b", re.IGNORECASE)
_NVIDIA_SMI_CSV_RE = re.compile(
    r"^\s*(NVIDIA[^,]+),\s*([0-9]+(?:\.[0-9]+)?)\s*MiB,\s*([0-9]+(?:\.[0-9]+)*)\s*$"
)
_NUMERIC_TOKEN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")

_TASK_SORT_ORDER = {
    "baseline_pd": 0,
    "baseline": 0,
    "stand": 1,
    "walk": 2,
    "shanshenbu": 3,
    "mimic": 3,
}

_TASK_DEFAULT_LABELS = {
    "baseline_pd": "Pure PD 基线",
    "baseline": "Pure PD 基线",
    "stand": "Stand RL",
    "walk": "Walk RL",
    "shanshenbu": "Shanshenbu Mimic RL",
    "kungfu_kick": "Kung-Fu Kick Mimic RL",
    "athletic_jump": "Athletic Jump Mimic RL",
    "mimic": "Mimic RL",
}

_TABLE_HEADER_MAP = {
    "iter": "iter",
    "steps": "env_steps",
    "envsteps": "env_steps",
    "fps": "fps",
    "eplen": "ep_len",
    "epret": "ep_ret",
    "ret": "ep_ret",
    "rew": "step_reward",
    "reward": "step_reward",
    "tilt": "tilt_deg",
    "tiltdeg": "tilt_deg",
    "zm": "pelvis_z",
    "z": "pelvis_z",
    "pelvisz": "pelvis_z",
    "velerr": "vel_err",
    "qerr": "joint_err_rad",
    "jnterr": "joint_err_rad",
    "fterr": "feet_err_m",
    "rfzcm": "rfoot_z_max_cm",
    "poserr": "track_err",
    "mimicerr": "track_err",
    "trackerr": "track_err",
    "footh": "foot_h_max",
    "slip": "slip_mps",
    "taurms": "torque_rms",
    "torque": "torque_rms",
    "kl": "approx_kl",
    "lr": "lr",
}

_DEFAULT_TABLE_COLS_14 = (
    "iter",
    "env_steps",
    "fps",
    "ep_len",
    "step_reward",
    "joint_err_rad",
    "feet_err_m",
    "rfoot_z_max_cm",
    "tilt_deg",
    "vel_err",
    "slip_mps",
    "torque_rms",
    "approx_kl",
    "lr",
)

_DEFAULT_TABLE_COLS_13 = (
    "iter",
    "env_steps",
    "fps",
    "ep_len",
    "step_reward",
    "tilt_deg",
    "pelvis_z",
    "vel_err",
    "foot_h_max",
    "slip_mps",
    "torque_rms",
    "approx_kl",
    "lr",
)

_DEFAULT_TABLE_COLS_12 = (
    "iter",
    "env_steps",
    "fps",
    "ep_len",
    "step_reward",
    "tilt_deg",
    "pelvis_z",
    "vel_err",
    "slip_mps",
    "torque_rms",
    "approx_kl",
    "lr",
)

_GPU_METRIC_KEYS = frozenset(
    {
        "gpu_name",
        "gpu_util",
        "gpu_util_pct",
        "util_gpu_pct",
        "util_pct",
        "utilization_gpu",
        "mem_used_mb",
        "memory_used_mb",
        "vram_used_mb",
        "mem_total_mb",
        "memory_total_mb",
        "vram_total_mb",
        "mem_util_pct",
        "temp_c",
        "temperature_c",
        "power_w",
        "power_draw_w",
        "driver_version",
    }
)


class TrainingConflictError(ValueError):
    """Raised when a training job is requested while another is already active."""


def find_colab_bin() -> str | None:
    """Locate ``colab`` CLI without hardcoding any user home path."""
    exe = shutil.which("colab")
    if exe:
        return exe
    cand = Path.home() / ".local" / "bin" / "colab"
    if cand.is_file():
        return str(cand)
    return None


def parse_colab_usage(text: str) -> dict[str, Any]:
    """Parse ``colab usage`` stdout into balance, usage_rate, active_assignments."""
    balance: float | None = None
    usage_rate: float | None = None
    active_assignments: int | None = None

    m_bal = _COLAB_USAGE_BALANCE_RE.search(text or "")
    if m_bal:
        balance = round(float(m_bal.group(1)), 4)

    m_rate = _COLAB_USAGE_RATE_RE.search(text or "")
    if m_rate:
        usage_rate = round(float(m_rate.group(1)), 4)

    m_assign = _COLAB_USAGE_ASSIGN_RE.search(text or "")
    if m_assign:
        active_assignments = int(m_assign.group(1))

    return {
        "balance": balance,
        "usage_rate": usage_rate,
        "active_assignments": active_assignments,
    }


def parse_colab_sessions(text: str) -> list[dict[str, str]]:
    """Parse ``colab sessions`` stdout while filtering CLI update banners."""
    sessions: list[dict[str, str]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _COLAB_SESSION_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1).strip()
        rest = m.group(2).strip()
        # Skip CLI notice banners like "[colab] A new version of Colab CLI is available..."
        if name.lower() == "colab":
            continue
        if "update check" in rest.lower() or "colab update" in rest.lower():
            continue
        gpu = "UNKNOWN"
        m_hw = _COLAB_HARDWARE_RE.search(rest)
        if m_hw:
            gpu = m_hw.group(1).upper()
        else:
            m_tok = _GPU_NAME_TOKEN_RE.search(rest)
            if m_tok:
                gpu = m_tok.group(1).upper()
        sessions.append({"name": name, "gpu": gpu, "raw": line})
    return sessions


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _infer_task(
    run_id: str,
    policy_id: str,
    meta: dict[str, Any] | None,
    metrics: dict[str, Any] | None,
) -> str:
    meta = meta or {}
    metrics = metrics or {}
    explicit = str(meta.get("train_task") or metrics.get("task") or "").strip().lower()
    if explicit:
        if "shanshenbu" in explicit or "mimic" in explicit:
            return "shanshenbu"
        if "baseline" in explicit or "pure_pd" in explicit:
            return "baseline_pd"
        if explicit in VALID_TASKS:
            return explicit
        return explicit

    haystack = " ".join(
        [
            run_id.lower(),
            policy_id.lower(),
            str(meta.get("name") or "").lower(),
        ]
    )
    if "baseline" in haystack or "pure_pd" in haystack or "纯 pd" in haystack or "无 rl" in haystack:
        return "baseline_pd"
    if "kungfu" in haystack or "kick" in haystack or "踢腿" in haystack or "功夫" in haystack:
        return "kungfu_kick"
    if "jump" in haystack or "squat" in haystack or "纵跳" in haystack or "深蹲" in haystack:
        return "athletic_jump"
    if "shanshenbu" in haystack or "mimic" in haystack or "闪身步" in haystack:
        return "shanshenbu"
    if "walk" in haystack or "行走" in haystack:
        return "walk"
    if "stand" in haystack or "站立" in haystack:
        return "stand"
    return "unknown"


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _row_iter_int(row: dict[str, Any]) -> int | None:
    raw = row.get("iter")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _normalize_foot_height_fields(out: dict[str, Any]) -> None:
    """Keep ``rfoot_z_max`` (m) and ``rfoot_z_max_cm`` (cm) synchronized."""
    raw_m = out.get("rfoot_z_max")
    raw_cm = out.get("rfoot_z_max_cm")
    has_m = isinstance(raw_m, (int, float)) and not isinstance(raw_m, bool) and math.isfinite(float(raw_m))
    has_cm = isinstance(raw_cm, (int, float)) and not isinstance(raw_cm, bool) and math.isfinite(float(raw_cm))
    if has_m and not has_cm:
        out["rfoot_z_max_cm"] = round(float(raw_m) * 100.0, 2)
    elif has_cm and not has_m:
        out["rfoot_z_max"] = round(float(raw_cm) / 100.0, 4)


def _sanitize_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    """Replace warmup fake ``ep_len`` spikes with ``None`` before any rollout can reach max steps."""
    out = dict(row)
    _normalize_foot_height_fields(out)
    raw_iter = out.get("iter")
    raw_ep_len = out.get("ep_len")
    raw_fall = out.get("fall_rate", 0.0)
    raw_steps = out.get("env_steps")
    try:
        it = int(raw_iter) if raw_iter is not None else None
        ep_len = float(raw_ep_len) if raw_ep_len is not None else None
        fall_rate = float(raw_fall) if raw_fall is not None else 0.0
        env_steps = int(raw_steps) if raw_steps is not None else 0
    except (TypeError, ValueError):
        return out

    if it is not None and ep_len is not None and ep_len >= 499.0 and fall_rate == 0.0:
        # Early warmup iterations cannot physically complete 500 control steps yet.
        if (it == 1 and env_steps <= 65536) or (1 <= it <= 3 and 0 < env_steps <= it * 65536):
            out["ep_len"] = None
    return out


def _sanitize_metrics_history(metrics_dict: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a shallow copy of ``metrics_history.json`` with sanitized history rows."""
    if not isinstance(metrics_dict, dict):
        return None
    out = dict(metrics_dict)
    raw_hist = out.get("history")
    if isinstance(raw_hist, list):
        out["history"] = [
            _sanitize_metric_row(r) if isinstance(r, dict) else r
            for r in raw_hist
        ]
    return out


@dataclass
class ActiveJobState:
    """Live state of a background Colab RL training process."""

    job_id: str | None = None
    status: str = "idle"
    stage: str = "空闲"
    task: str = "stand"
    framework: str = DEFAULT_RL_FRAMEWORK
    compute_target: str = "colab"
    gpu: str = "L4"
    session: str = "l7-rl-lab"
    policy_id: str = ""
    policy_name: str = ""
    iterations: int = 120
    num_envs: int = 2048
    keep_session: bool = True
    install_policy: bool = True
    dry_run: bool = False
    log_every: int = 5
    reward_overrides: dict[str, Any] = field(default_factory=dict)
    out_dir: str = ""
    pid: int | None = None
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    error: str = ""
    stop_requested: bool = False
    progress_pct: float = 0.0
    latest_metrics: dict[str, Any] = field(default_factory=dict)
    gpu_stats: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=250))
    table_columns: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        elapsed = 0.0
        if self.started_at is not None:
            end_t = self.finished_at if self.finished_at is not None else time.time()
            elapsed = max(0.0, round(end_t - self.started_at, 2))
        cur_iter = 0
        raw_it = self.latest_metrics.get("iter")
        if raw_it is not None:
            try:
                cur_iter = int(raw_it)
            except (TypeError, ValueError):
                cur_iter = 0
        return {
            "job_id": self.job_id,
            "run_id": self.policy_id or self.job_id or "",
            "status": self.status,
            "stage": self.stage,
            "task": self.task,
            "framework": self.framework,
            "compute_target": self.compute_target,
            "gpu": self.gpu,
            "session": self.session,
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "iter": cur_iter,
            "max_iterations": int(self.iterations),
            "iterations": int(self.iterations),
            "num_envs": int(self.num_envs),
            "keep_session": bool(self.keep_session),
            "log_every": int(self.log_every),
            "reward_overrides": dict(self.reward_overrides),
            "out_dir": self.out_dir,
            "pid": self.pid,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": elapsed,
            "exit_code": self.exit_code,
            "error": self.error,
            "progress_pct": round(safe_float(self.progress_pct, 0.0), 2),
            "latest_metrics": dict(self.latest_metrics),
            "gpu_stats": dict(self.gpu_stats),
            "history": [dict(row) for row in self.history],
            "logs": list(self.logs),
        }


class RLTrainingManager:
    """Thread-safe coordinator for Colab RL training, telemetry, eval, and NL planning."""

    COLAB_CACHE_TTL_SEC: float = 15.0
    COLAB_PROBE_TIMEOUT_SEC: float = 6.0
    MAX_HISTORY_POINTS: int = 5000
    EXTERNAL_LIVE_STATUS_MAX_AGE_SEC: float = 30.0

    def __init__(
        self,
        root_dir: Path | None = None,
        rl_dir: Path | None = None,
        outputs_dir: Path | None = None,
        policies_dir: Path | None = None,
        policy_lister: Callable[[], list[dict[str, Any]]] | None = None,
        compute_config_path: Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._eval_lock = threading.Lock()
        self.root_dir = Path(root_dir) if root_dir else ROOT_DIR
        self.rl_dir = Path(rl_dir) if rl_dir else (self.root_dir / "rl_lab")
        self.outputs_dir = Path(outputs_dir) if outputs_dir else (self.rl_dir / "outputs")
        self.policies_dir = Path(policies_dir) if policies_dir else POLICIES_DIR
        self._policy_lister = policy_lister

        self._colab_cache: dict[str, Any] | None = None
        self._colab_cache_at: float = 0.0

        self.compute_registry = ComputeRegistry(
            config_path=compute_config_path,
            root_dir=self.root_dir,
            rl_dir=self.rl_dir,
            colab_prober=lambda: self.probe_colab(force=False),
        )

        self._job: ActiveJobState = ActiveJobState()
        self._proc: subprocess.Popen[str] | None = None
        self._post_eval_running: bool = False
        self._reader_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Path & identifier validation
    # ------------------------------------------------------------------
    def _validate_run_dir(self, run_id: str, *, must_exist: bool = True) -> tuple[str, Path]:
        clean = str(run_id or "").strip()
        if not clean or clean in (".", ".."):
            raise ValueError("非法 run_id")
        if any(tok in clean for tok in ("/", "\\", "..", "\x00")):
            raise ValueError(f"非法 run_id（禁止路径穿越）: {clean}")
        base = self.outputs_dir.resolve()
        target = (self.outputs_dir / clean).resolve()
        if target.parent != base:
            raise ValueError(f"非法 run_id（超出输出目录）: {clean}")
        if must_exist and not target.is_dir():
            raise FileNotFoundError(f"未找到训练运行目录: {clean}")
        return clean, target

    @staticmethod
    def _validate_ident(value: str, label: str) -> str:
        clean = str(value or "").strip()
        if not clean or not _SAFE_IDENT_RE.match(clean):
            raise ValueError(f"非法 {label}（仅允许字母、数字、下划线和短横线）: {clean!r}")
        return clean

    # ------------------------------------------------------------------
    # Colab CLI probing & session management
    # ------------------------------------------------------------------
    def probe_colab(self, force: bool = False) -> dict[str, Any]:
        """Probe ``colab usage`` and ``colab sessions`` with 15s cache & 6s timeout."""
        now_mono = time.monotonic()
        with self._lock:
            if (
                not force
                and self._colab_cache is not None
                and (now_mono - self._colab_cache_at) < self.COLAB_CACHE_TTL_SEC
            ):
                cached = dict(self._colab_cache)
                cached["sessions"] = [dict(s) for s in cached.get("sessions", [])]
                cached["cached"] = True
                return cached

        colab_bin = find_colab_bin()
        checked_at = time.time()
        if not colab_bin:
            result: dict[str, Any] = {
                "installed": False,
                "available": False,
                "cli_path": "",
                "balance": None,
                "usage_rate": None,
                "active_assignments": 0,
                "sessions": [],
                "checked_at": checked_at,
                "cached": False,
                "error": "未找到 colab CLI（请确认 ~/.local/bin/colab 已安装）",
            }
            with self._lock:
                self._colab_cache = dict(result)
                self._colab_cache_at = time.monotonic()
            return result

        errors: list[str] = []
        usage_info: dict[str, Any] = {"balance": None, "usage_rate": None, "active_assignments": None}
        sessions: list[dict[str, str]] = []
        any_ok = False

        try:
            u_proc = subprocess.run(
                [colab_bin, "usage"],
                capture_output=True,
                text=True,
                timeout=self.COLAB_PROBE_TIMEOUT_SEC,
                check=False,
            )
            combined_u = "\n".join(filter(None, [u_proc.stdout, u_proc.stderr]))
            usage_info = parse_colab_usage(combined_u)
            if u_proc.returncode == 0 or usage_info["balance"] is not None:
                any_ok = True
            else:
                errors.append(f"colab usage 退出码 {u_proc.returncode}")
        except subprocess.TimeoutExpired:
            errors.append("colab usage 超时（离线或网络不可达）")
        except OSError as exc:
            errors.append(f"colab usage 执行失败: {exc}")

        try:
            s_proc = subprocess.run(
                [colab_bin, "sessions"],
                capture_output=True,
                text=True,
                timeout=self.COLAB_PROBE_TIMEOUT_SEC,
                check=False,
            )
            combined_s = "\n".join(filter(None, [s_proc.stdout, s_proc.stderr]))
            sessions = parse_colab_sessions(combined_s)
            if s_proc.returncode == 0:
                any_ok = True
            else:
                errors.append(f"colab sessions 退出码 {s_proc.returncode}")
        except subprocess.TimeoutExpired:
            errors.append("colab sessions 超时（离线或网络不可达）")
        except OSError as exc:
            errors.append(f"colab sessions 执行失败: {exc}")

        active_assignments = usage_info["active_assignments"]
        if active_assignments is None:
            active_assignments = len(sessions)

        result = {
            "installed": True,
            "available": any_ok,
            "cli_path": colab_bin,
            "balance": usage_info["balance"],
            "usage_rate": usage_info["usage_rate"],
            "active_assignments": int(active_assignments),
            "sessions": sessions,
            "checked_at": checked_at,
            "cached": False,
            "error": "; ".join(errors),
        }
        with self._lock:
            self._colab_cache = dict(result)
            self._colab_cache["sessions"] = [dict(s) for s in sessions]
            self._colab_cache_at = time.monotonic()
        return result

    def invalidate_colab_cache(self) -> None:
        with self._lock:
            self._colab_cache = None
            self._colab_cache_at = 0.0

    def stop_colab_session(self, session_name: str) -> dict[str, Any]:
        """Safely execute ``colab stop -s <session_name>`` and invalidate probe cache."""
        clean_session = self._validate_ident(session_name, "session")
        colab_bin = find_colab_bin()
        if not colab_bin:
            raise FileNotFoundError("未找到 colab CLI，无法停止会话")

        try:
            proc = subprocess.run(
                [colab_bin, "stop", "-s", clean_session],
                capture_output=True,
                text=True,
                timeout=20.0,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            self.invalidate_colab_cache()
            raise RuntimeError(f"停止 Colab 会话超时: {clean_session}") from exc

        self.invalidate_colab_cache()
        return {
            "ok": proc.returncode == 0,
            "session": clean_session,
            "returncode": int(proc.returncode),
            "stdout": (proc.stdout or "").strip(),
            "stderr": (proc.stderr or "").strip(),
        }

    # ------------------------------------------------------------------
    # Local runs discovery & ablation builder
    # ------------------------------------------------------------------
    def _installed_policy_ids(self) -> set[str]:
        ids: set[str] = set()
        if not self.policies_dir.is_dir():
            return ids
        for entry in self.policies_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith(("_", ".")):
                continue
            if not any(entry.glob("*.onnx")):
                continue
            ids.add(entry.name)
            meta = _read_json_safe(entry / "policy_meta.json") or _read_json_safe(entry / "meta.json")
            if isinstance(meta, dict) and meta.get("policy_id"):
                ids.add(str(meta["policy_id"]))
        return ids

    def _list_studio_policies(self) -> list[dict[str, Any]]:
        if self._policy_lister is not None:
            try:
                return list(self._policy_lister())
            except Exception as exc:  # pragma: no cover - defensive fallback
                LOG.warning("policy_lister 失败，回退至 PolicyRunner: %s", exc)
        from studio.policy.runner import PolicyRunner

        runner = PolicyRunner(policies_dir=self.policies_dir)
        return runner.list_policies()

    def list_runs(self) -> list[dict[str, Any]]:
        """Scan ``rl_lab/outputs/*`` sorted newest first."""
        if not self.outputs_dir.is_dir():
            return []

        installed_ids = self._installed_policy_ids()
        runs: list[dict[str, Any]] = []

        for entry in self.outputs_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith(("_", ".")):
                continue

            meta = _read_json_safe(entry / "policy_meta.json")
            metrics = _read_json_safe(entry / "metrics_history.json")
            sim2sim_eval = _read_json_safe(entry / "sim2sim_eval.json")
            stress_test = _read_json_safe(entry / "stress_test.json")
            meta_dict = meta if isinstance(meta, dict) else {}
            metrics_dict = _sanitize_metrics_history(metrics) or {}
            eval_dict = sim2sim_eval if isinstance(sim2sim_eval, dict) else None
            stress_dict = stress_test if isinstance(stress_test, dict) else None

            onnx_files = sorted(entry.glob("*.onnx"))
            has_onnx = bool(onnx_files)
            # Skip actively training CLI dirs that only have live_status.json (surfaced via active_job instead)
            if not has_onnx and not meta_dict and not metrics_dict and eval_dict is None and stress_dict is None:
                live_st = _read_json_safe(entry / "live_status.json")
                if isinstance(live_st, dict) and str(live_st.get("status") or "").lower() in ("starting", "running"):
                    continue
            policy_id = str(
                meta_dict.get("policy_id")
                or (eval_dict.get("policy_id") if eval_dict else "")
                or entry.name
            )
            task = _infer_task(entry.name, policy_id, meta_dict, metrics_dict)
            history_list = metrics_dict.get("history") if isinstance(metrics_dict.get("history"), list) else []

            final_metrics = meta_dict.get("final_metrics")
            if isinstance(final_metrics, dict):
                final_metrics = _sanitize_metric_row(final_metrics)
            else:
                final_metrics = history_list[-1] if history_list and isinstance(history_list[-1], dict) else {}

            reward_config = meta_dict.get("reward_config")
            if not isinstance(reward_config, dict):
                rc = metrics_dict.get("reward_config")
                reward_config = rc if isinstance(rc, dict) else {}

            train_steps = meta_dict.get("train_total_steps")
            if train_steps is None and final_metrics.get("env_steps") is not None:
                train_steps = final_metrics.get("env_steps")
            if train_steps is None and task in ("baseline_pd", "baseline"):
                train_steps = 0

            elapsed_sec = meta_dict.get("train_elapsed_sec")
            if elapsed_sec is None:
                elapsed_sec = metrics_dict.get("elapsed_sec")
            if elapsed_sec is None and task in ("baseline_pd", "baseline"):
                elapsed_sec = 0.0

            train_iterations = meta_dict.get("train_iterations")
            if train_iterations is None and history_list:
                train_iterations = len(history_list)

            mtimes = [entry.stat().st_mtime]
            for fname in ("policy_meta.json", "metrics_history.json", "sim2sim_eval.json", "stress_test.json", "policy.onnx"):
                fp = entry / fname
                if fp.exists():
                    try:
                        mtimes.append(fp.stat().st_mtime)
                    except OSError:
                        pass
            updated_at = max(mtimes)

            installed = (policy_id in installed_ids) or (entry.name in installed_ids)
            from studio.policy.runner import _dir_size_bytes, parse_policy_family

            family, ver = parse_policy_family(policy_id)
            disk_bytes = _dir_size_bytes(entry)
            runs.append(
                {
                    "run_id": entry.name,
                    "policy_id": policy_id,
                    "family": family,
                    "version": ver,
                    "is_legacy": False,
                    "disk_bytes": disk_bytes,
                    "name": str(meta_dict.get("name") or _TASK_DEFAULT_LABELS.get(task, entry.name)),
                    "model_id": str(
                        meta_dict.get("model_id")
                        or (eval_dict.get("model_id") if eval_dict else "")
                        or "robotera_l7"
                    ),
                    "task": task,
                    "has_onnx": has_onnx,
                    "has_meta": bool(meta_dict),
                    "has_metrics": bool(metrics_dict),
                    "has_eval": eval_dict is not None,
                    "has_stress_test": stress_dict is not None,
                    "installed_in_studio": installed,
                    "updated_at": round(updated_at, 3),
                    "train_iterations": int(train_iterations) if train_iterations is not None else None,
                    "train_num_envs": (
                        int(meta_dict["train_num_envs"])
                        if meta_dict.get("train_num_envs") is not None
                        else None
                    ),
                    "train_steps": int(train_steps) if train_steps is not None else None,
                    "train_total_steps": int(train_steps) if train_steps is not None else None,
                    "elapsed_sec": round(float(elapsed_sec), 2) if elapsed_sec is not None else None,
                    "onnx_verify_max_diff": meta_dict.get("onnx_verify_max_diff"),
                    "history_count": len(history_list),
                    "final_metrics": final_metrics,
                    "reward_config": reward_config,
                    "sim2sim_eval": eval_dict,
                    "stress_test": stress_dict,
                }
            )

        max_ver_by_family: dict[str, int] = {}
        for r in runs:
            v = r.get("version")
            fam = str(r.get("family") or "")
            if isinstance(v, int) and fam:
                if v > max_ver_by_family.get(fam, -1):
                    max_ver_by_family[fam] = v
        for r in runs:
            v = r.get("version")
            fam = str(r.get("family") or "")
            if isinstance(v, int) and fam and v < max_ver_by_family.get(fam, v):
                r["is_legacy"] = True

        runs.sort(key=lambda r: (-float(r["updated_at"]), str(r["run_id"])))
        return runs

    def delete_run(self, run_id: str, *, delete_installed_policy: bool = True) -> dict[str, Any]:
        """Delete a local training run in ``rl_lab/outputs`` (and optionally its installed ``policies/`` copy)."""
        clean_id, run_dir = self._validate_run_dir(run_id, must_exist=True)
        active = self.get_active_job(include_idle=False)
        if active and active.get("status") in ("starting", "running"):
            active_ids = {str(active.get("run_id") or ""), str(active.get("policy_id") or "")}
            if clean_id in active_ids:
                raise TrainingConflictError(f"训练任务 {clean_id} 正在运行，请先停止后再删除")

        from studio.policy.runner import PolicyRunner

        runner = PolicyRunner(policies_dir=self.policies_dir)
        return runner.delete_policy(
            clean_id,
            include_training_output=True,
            outputs_dir=self.outputs_dir,
        ) if delete_installed_policy else self._delete_output_dir_only(clean_id, run_dir)

    def _delete_output_dir_only(self, clean_id: str, run_dir: Path) -> dict[str, Any]:
        from studio.policy.runner import _dir_size_bytes

        freed = _dir_size_bytes(run_dir)
        shutil.rmtree(run_dir)
        return {
            "ok": True,
            "run_id": clean_id,
            "policy_id": clean_id,
            "removed_paths": [str(run_dir)],
            "freed_bytes": freed,
            "freed_mb": round(freed / (1024 * 1024), 2),
        }

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        """Return full ``policy_meta.json``, ``metrics_history.json``, ``sim2sim_eval.json``, and ``stress_test.json``."""
        clean_id, run_dir = self._validate_run_dir(run_id, must_exist=True)
        installed_ids = self._installed_policy_ids()

        meta = _read_json_safe(run_dir / "policy_meta.json")
        metrics = _read_json_safe(run_dir / "metrics_history.json")
        sim2sim_eval = _read_json_safe(run_dir / "sim2sim_eval.json")
        stress_test = _read_json_safe(run_dir / "stress_test.json")
        meta_dict = dict(meta) if isinstance(meta, dict) else None
        if meta_dict is not None and isinstance(meta_dict.get("final_metrics"), dict):
            meta_dict["final_metrics"] = _sanitize_metric_row(meta_dict["final_metrics"])
        metrics_dict = _sanitize_metrics_history(metrics)
        eval_dict = sim2sim_eval if isinstance(sim2sim_eval, dict) else None
        stress_dict = stress_test if isinstance(stress_test, dict) else None

        policy_id = str(
            (meta_dict.get("policy_id") if meta_dict else "")
            or (eval_dict.get("policy_id") if eval_dict else "")
            or clean_id
        )
        task = _infer_task(clean_id, policy_id, meta_dict, metrics_dict)
        has_onnx = any(run_dir.glob("*.onnx"))
        installed = (policy_id in installed_ids) or (clean_id in installed_ids)

        return {
            "ok": True,
            "run_id": clean_id,
            "policy_id": policy_id,
            "name": str((meta_dict.get("name") if meta_dict else "") or clean_id),
            "task": task,
            "has_onnx": has_onnx,
            "has_stress_test": stress_dict is not None,
            "installed_in_studio": installed,
            "policy_meta": meta_dict,
            "metrics_history": metrics_dict,
            "sim2sim_eval": eval_dict,
            "stress_test": stress_dict,
            "updated_at": round(run_dir.stat().st_mtime, 3),
        }

    def build_ablation_rows(self, runs: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Build a clean sorted ablation comparison table across discovered runs."""
        items = runs if runs is not None else self.list_runs()
        rows: list[dict[str, Any]] = []
        for run in items:
            task = str(run.get("task") or "unknown")
            eval_data = run.get("sim2sim_eval") if isinstance(run.get("sim2sim_eval"), dict) else {}
            unp = eval_data.get("unperturbed") if isinstance(eval_data.get("unperturbed"), dict) else {}
            fidelity = eval_data.get("motion_fidelity") if isinstance(eval_data.get("motion_fidelity"), dict) else {}
            stress_data = run.get("stress_test") if isinstance(run.get("stress_test"), dict) else {}

            train_steps = run.get("train_steps")
            elapsed_sec = run.get("elapsed_sec")
            if task in ("baseline_pd", "baseline"):
                if train_steps is None:
                    train_steps = 0
                if elapsed_sec is None:
                    elapsed_sec = 0.0

            rows.append(
                {
                    "run_id": run.get("run_id"),
                    "policy_id": run.get("policy_id") or run.get("run_id"),
                    "label": run.get("name") or _TASK_DEFAULT_LABELS.get(task, str(run.get("run_id") or "")),
                    "task": task,
                    "survived_sec": unp.get("survived_sec"),
                    "survived_full": unp.get("survived_full"),
                    "mean_tilt_deg": unp.get("mean_tilt_deg"),
                    "max_tilt_deg": unp.get("max_tilt_deg"),
                    "mean_base_z": unp.get("mean_base_z"),
                    "mean_vel_err_mps": unp.get("mean_vel_err_mps"),
                    "mean_torque_rms_nm": unp.get("mean_torque_rms_nm"),
                    "max_survived_push_n": eval_data.get("max_survived_push_n"),
                    "motion_fidelity_verdict": fidelity.get("pass_verdict"),
                    "lower_span_ratio_pct": fidelity.get("lower_span_ratio_pct"),
                    "foot_lift_ratio_pct": fidelity.get("foot_lift_ratio_pct"),
                    "lat_travel_ratio_pct": fidelity.get("lat_travel_ratio_pct"),
                    "stress_score": stress_data.get("readiness_score"),
                    "stress_verdict": stress_data.get("verdict"),
                    "stress_passed_count": stress_data.get("passed_count"),
                    "stress_total_count": stress_data.get("total_count"),
                    "train_steps": train_steps,
                    "elapsed_sec": elapsed_sec,
                    "has_eval": bool(run.get("has_eval")),
                    "has_stress_test": bool(stress_data),
                    "has_onnx": bool(run.get("has_onnx")),
                    "installed_in_studio": bool(run.get("installed_in_studio")),
                }
            )

        rows.sort(
            key=lambda r: (
                _TASK_SORT_ORDER.get(str(r.get("task") or ""), 99),
                -(float(r["max_survived_push_n"]) if r.get("max_survived_push_n") is not None else -1.0),
                -(float(r["survived_sec"]) if r.get("survived_sec") is not None else -1.0),
                str(r.get("policy_id") or ""),
            )
        )
        return rows

    # ------------------------------------------------------------------
    # Live telemetry & log parser
    # ------------------------------------------------------------------
    def _ensure_job_for_ingest(self) -> ActiveJobState:
        if self._job.status == "idle":
            self._job = ActiveJobState(
                job_id=f"live-{uuid.uuid4().hex[:8]}",
                status="running",
                stage="训练中",
                started_at=time.time(),
            )
        return self._job

    def _upsert_metric_row(
        self,
        job: ActiveJobState,
        row: dict[str, Any],
        total_iters_hint: int | None = None,
        explicit_progress: float | None = None,
    ) -> None:
        cleaned = {k: _normalize_scalar(v) for k, v in row.items()}
        if "iteration" in cleaned and "iter" not in cleaned:
            cleaned["iter"] = cleaned["iteration"]
        if "steps" in cleaned and "env_steps" not in cleaned:
            cleaned["env_steps"] = cleaned["steps"]
        if "rew" in cleaned and "step_reward" not in cleaned:
            cleaned["step_reward"] = cleaned["rew"]
        if "joint_err_rad" in cleaned and "joint_err" not in cleaned:
            cleaned["joint_err"] = cleaned["joint_err_rad"]
        elif "joint_err" in cleaned and "joint_err_rad" not in cleaned:
            cleaned["joint_err_rad"] = cleaned["joint_err"]
        _normalize_foot_height_fields(cleaned)
        cleaned = _sanitize_metric_row(cleaned)

        if total_iters_hint is not None and total_iters_hint > 0:
            job.iterations = int(total_iters_hint)

        it_val = cleaned.get("iter")
        it_num = _row_iter_int(cleaned)
        if it_num is not None and job.history:
            last_it = _row_iter_int(job.history[-1])
            if last_it is not None and it_num == last_it:
                merged = dict(job.history[-1])
                merged.update({k: v for k, v in cleaned.items() if v is not None})
                merged = _sanitize_metric_row(merged)
                job.history[-1] = merged
                job.latest_metrics = dict(merged)
            elif last_it is not None and it_num < last_it:
                # Colab retry restart or rewind: drop stale rows at/after it_num so history stays monotonic
                kept = [
                    r for r in job.history
                    if (prev_it := _row_iter_int(r)) is not None and prev_it < it_num
                ]
                kept.append(dict(cleaned))
                job.history = kept
                job.latest_metrics = dict(cleaned)
            else:
                existing_idx = next(
                    (idx for idx in range(len(job.history) - 1, -1, -1) if _row_iter_int(job.history[idx]) == it_num),
                    None,
                )
                if existing_idx is not None:
                    merged = dict(job.history[existing_idx])
                    merged.update({k: v for k, v in cleaned.items() if v is not None})
                    merged = _sanitize_metric_row(merged)
                    job.history[existing_idx] = merged
                    job.latest_metrics = dict(merged)
                else:
                    job.latest_metrics = dict(cleaned)
                    job.history.append(dict(cleaned))
                    if len(job.history) > self.MAX_HISTORY_POINTS:
                        job.history = job.history[-self.MAX_HISTORY_POINTS :]
        else:
            job.latest_metrics = dict(cleaned)
            job.history.append(dict(cleaned))
            if len(job.history) > self.MAX_HISTORY_POINTS:
                job.history = job.history[-self.MAX_HISTORY_POINTS :]

        if explicit_progress is not None and math.isfinite(explicit_progress):
            pct = explicit_progress * 100.0 if 0.0 < explicit_progress <= 1.0 else explicit_progress
            job.progress_pct = round(max(0.0, min(100.0, pct)), 2)
        elif it_val is not None:
            try:
                it_num = float(it_val)
                denom = max(1, int(job.iterations))
                job.progress_pct = round(max(0.0, min(100.0, (it_num / denom) * 100.0)), 2)
            except (TypeError, ValueError):
                pass

        if job.status == "starting":
            job.status = "running"
        if not job.stage or job.stage in ("启动中", "初始化", "空闲"):
            job.stage = "PPO 训练中"

    def _merge_gpu_stats(self, job: ActiveJobState, payload: dict[str, Any]) -> None:
        for key, val in payload.items():
            if val is not None:
                job.gpu_stats[key] = _normalize_scalar(val)

    def _parse_telemetry_json(self, job: ActiveJobState, raw_json: str) -> bool:
        try:
            obj = json.loads(raw_json)
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False

        event_type = str(obj.get("type") or obj.get("event") or obj.get("kind") or "").strip().lower()

        if obj.get("stage"):
            job.stage = str(obj["stage"])
        elif obj.get("phase"):
            job.stage = str(obj["phase"])
        elif event_type == "stage" and obj.get("message"):
            job.stage = str(obj["message"])

        # GPU telemetry (nested or flat)
        if isinstance(obj.get("gpu_stats"), dict):
            self._merge_gpu_stats(job, obj["gpu_stats"])
        if isinstance(obj.get("gpu"), dict):
            self._merge_gpu_stats(job, obj["gpu"])

        flat_gpu = {k: v for k, v in obj.items() if k in _GPU_METRIC_KEYS}
        if event_type in ("gpu", "gpu_stats", "nvidia_smi"):
            if "name" in obj and "gpu_name" not in flat_gpu:
                flat_gpu["name"] = obj["name"]
            for k, v in obj.items():
                if k not in ("type", "event", "kind", "ts", "timestamp") and not isinstance(v, (dict, list)):
                    flat_gpu[k] = v
        if flat_gpu:
            self._merge_gpu_stats(job, flat_gpu)

        # Iteration / scalar metrics
        total_hint: int | None = None
        for tk in ("total_iters", "iterations", "max_iterations", "total_iterations"):
            if obj.get(tk) is not None:
                try:
                    total_hint = int(obj[tk])
                    break
                except (TypeError, ValueError):
                    pass

        explicit_progress: float | None = None
        if obj.get("progress_pct") is not None:
            try:
                explicit_progress = float(obj["progress_pct"])
            except (TypeError, ValueError):
                pass

        metrics_dict: dict[str, Any] | None = None
        if isinstance(obj.get("metrics"), dict):
            metrics_dict = dict(obj["metrics"])
            for carry in ("iter", "iteration", "env_steps", "steps"):
                if carry in obj and carry not in metrics_dict:
                    metrics_dict[carry] = obj[carry]
        elif isinstance(obj.get("data"), dict) and event_type in ("iter", "iteration", "metrics", "telemetry", "train", ""):
            metrics_dict = dict(obj["data"])
        elif event_type not in ("gpu", "gpu_stats", "nvidia_smi", "stage", "status", "error"):
            has_metric_signal = any(
                k in obj for k in ("iter", "iteration", "env_steps", "steps", "step_reward", "ep_ret", "ep_len", "fps")
            )
            if has_metric_signal:
                skip = {
                    "type",
                    "event",
                    "kind",
                    "stage",
                    "phase",
                    "message",
                    "gpu",
                    "gpu_stats",
                    "total_iters",
                    "iterations",
                    "max_iterations",
                    "total_iterations",
                    "progress_pct",
                } | _GPU_METRIC_KEYS
                metrics_dict = {
                    k: v for k, v in obj.items() if k not in skip and not isinstance(v, (dict, list))
                }
                if isinstance(obj.get("reward_terms"), dict):
                    metrics_dict["reward_terms"] = {
                        str(rk): _normalize_scalar(rv) for rk, rv in obj["reward_terms"].items()
                    }

        if metrics_dict:
            self._upsert_metric_row(
                job,
                metrics_dict,
                total_iters_hint=total_hint,
                explicit_progress=explicit_progress,
            )
        elif explicit_progress is not None and math.isfinite(explicit_progress):
            pct = explicit_progress * 100.0 if 0.0 < explicit_progress <= 1.0 else explicit_progress
            job.progress_pct = round(max(0.0, min(100.0, pct)), 2)

        if event_type in ("done", "completed", "complete"):
            job.progress_pct = 100.0
            if not obj.get("stage"):
                job.stage = "训练完成，正在导出模型"
        elif event_type == "error" and obj.get("error"):
            job.error = str(obj["error"])

        if job.status == "starting" and event_type not in ("error",):
            job.status = "running"
        return True

    def _parse_table_line(self, job: ActiveJobState, line: str) -> bool:
        if "|" not in line:
            return False
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5:
            return False

        # Header line detection: e.g. "Iter | Steps | FPS | EpLen | Rew | ..."
        first_norm = re.sub(r"[^a-z0-9]", "", parts[0].lower())
        if first_norm == "iter":
            cols: list[str] = []
            for idx, col in enumerate(parts):
                key = re.sub(r"[^a-z0-9]", "", col.lower())
                cols.append(_TABLE_HEADER_MAP.get(key, key or f"col_{idx}"))
            job.table_columns = cols
            return True

        # Numeric table row detection
        if not all(_NUMERIC_TOKEN_RE.match(p) for p in parts):
            return False

        if job.table_columns and len(job.table_columns) == len(parts):
            col_names = job.table_columns
        elif len(parts) == 14:
            col_names = list(_DEFAULT_TABLE_COLS_14)
        elif len(parts) == 13:
            col_names = list(_DEFAULT_TABLE_COLS_13)
        elif len(parts) == 12:
            col_names = list(_DEFAULT_TABLE_COLS_12)
        else:
            base = list(_DEFAULT_TABLE_COLS_14 if len(parts) > 13 else _DEFAULT_TABLE_COLS_13)
            col_names = [base[i] if i < len(base) else f"col_{i}" for i in range(len(parts))]

        row: dict[str, Any] = {}
        for name, raw_val in zip(col_names, parts):
            if name in ("iter", "env_steps"):
                try:
                    row[name] = int(float(raw_val))
                except ValueError:
                    continue
            else:
                try:
                    row[name] = float(raw_val)
                except ValueError:
                    continue

        if "iter" not in row:
            return False

        self._upsert_metric_row(job, row)
        return True

    def ingest_log_line(self, raw_line: str) -> dict[str, Any]:
        """Parse one stdout line (``[RL_TELEMETRY]`` JSON or fallback table) into active job state."""
        line = raw_line.rstrip("\r\n")
        with self._lock:
            job = self._ensure_job_for_ingest()
            stripped = line.strip()
            if not stripped:
                return job.as_dict()

            if stripped.startswith(_TELEMETRY_PREFIX):
                payload_str = stripped[len(_TELEMETRY_PREFIX) :].strip()
                self._parse_telemetry_json(job, payload_str)
                return job.as_dict()

            job.logs.append(line)

            if self._parse_table_line(job, stripped):
                return job.as_dict()

            m_smi = _NVIDIA_SMI_CSV_RE.match(stripped)
            if m_smi:
                job.gpu_stats["name"] = m_smi.group(1).strip()
                job.gpu_stats["mem_total_mb"] = float(m_smi.group(2))
                job.gpu_stats["driver_version"] = m_smi.group(3).strip()
                return job.as_dict()

            # Helpful stage hints for non-JSON launcher lines
            if (
                "[Colab]" in stripped
                or "[SSH]" in stripped
                or "[LocalRunner]" in stripped
                or "[SSHRunner]" in stripped
                or "[MjlabRunner]" in stripped
            ):
                job.stage = stripped
            elif "Installing missing packages" in stripped:
                job.stage = "安装 Colab 依赖包"
            elif "[Init]" in stripped:
                job.stage = "初始化 MJX 并行环境"
                if job.status == "starting":
                    job.status = "running"
            elif "[JIT]" in stripped:
                job.stage = "JIT 编译完成，进入全速训练"
                if job.status == "starting":
                    job.status = "running"
            elif "[Done]" in stripped:
                job.stage = "训练完成，正在下载产出的 ONNX 策略"
            elif "[Studio]" in stripped:
                job.stage = "已自动安装策略到 Studio"

            return job.as_dict()

    def _discover_external_live_job(self) -> dict[str, Any] | None:
        """Read fresh ``outputs/*/live_status.json`` from CLI-launched runs when in-process job is idle."""
        if not self.outputs_dir.is_dir():
            return None

        now = time.time()
        best_candidate: tuple[float, Path, dict[str, Any]] | None = None
        for entry in self.outputs_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith(("_", ".")):
                continue
            status_path = entry / "live_status.json"
            if not status_path.is_file():
                continue
            try:
                mtime = status_path.stat().st_mtime
            except OSError:
                continue
            if (now - mtime) > self.EXTERNAL_LIVE_STATUS_MAX_AGE_SEC:
                continue
            raw = _read_json_safe(status_path)
            if not isinstance(raw, dict):
                continue
            status = str(raw.get("status") or "").strip().lower()
            if status not in ("running", "starting"):
                continue
            if best_candidate is None or mtime > best_candidate[0]:
                best_candidate = (mtime, entry, raw)

        if best_candidate is None:
            return None

        _, entry, raw = best_candidate
        run_id = str(raw.get("run_id") or raw.get("policy_id") or entry.name)
        policy_id = str(raw.get("policy_id") or run_id)
        task = _infer_task(entry.name, policy_id, raw, raw)

        raw_hist = raw.get("history") if isinstance(raw.get("history"), list) else []
        by_iter: dict[int, dict[str, Any]] = {}
        extra_rows: list[dict[str, Any]] = []
        for item in raw_hist:
            if not isinstance(item, dict):
                continue
            s_row = _sanitize_metric_row({k: _normalize_scalar(v) for k, v in item.items()})
            it_n = _row_iter_int(s_row)
            if it_n is not None:
                by_iter[it_n] = s_row
            else:
                extra_rows.append(s_row)
        history = [by_iter[k] for k in sorted(by_iter)] + extra_rows
        if len(history) > self.MAX_HISTORY_POINTS:
            history = history[-self.MAX_HISTORY_POINTS :]

        raw_latest = raw.get("latest_metrics")
        if isinstance(raw_latest, dict):
            latest_metrics = _sanitize_metric_row({k: _normalize_scalar(v) for k, v in raw_latest.items()})
        elif history:
            latest_metrics = dict(history[-1])
        else:
            latest_metrics = {}

        cur_iter = _row_iter_int(raw)
        if cur_iter is None:
            cur_iter = _row_iter_int(latest_metrics) or 0

        max_iters = 0
        for tk in ("max_iterations", "iterations", "total_iters", "total_iterations"):
            if raw.get(tk) is not None:
                try:
                    max_iters = int(raw[tk])
                    break
                except (TypeError, ValueError):
                    pass
        if max_iters <= 0 and latest_metrics.get("max_iterations") is not None:
            try:
                max_iters = int(latest_metrics["max_iterations"])
            except (TypeError, ValueError):
                max_iters = 0

        raw_pct = raw.get("progress_pct")
        if isinstance(raw_pct, (int, float)) and not isinstance(raw_pct, bool) and math.isfinite(float(raw_pct)):
            progress_pct = round(max(0.0, min(100.0, float(raw_pct))), 2)
        elif max_iters > 0:
            progress_pct = round(max(0.0, min(100.0, (cur_iter / max_iters) * 100.0)), 2)
        else:
            progress_pct = 0.0

        gpu_raw = raw.get("gpu_stats") if isinstance(raw.get("gpu_stats"), dict) else (
            raw.get("gpu") if isinstance(raw.get("gpu"), dict) else {}
        )
        gpu_stats = {str(k): _normalize_scalar(v) for k, v in gpu_raw.items() if v is not None}

        reward_overrides = raw.get("reward_overrides")
        if not isinstance(reward_overrides, dict):
            reward_overrides = raw.get("reward_config") if isinstance(raw.get("reward_config"), dict) else {}
        if not reward_overrides:
            disk_rc = _read_json_safe(entry / "reward_config.json")
            if isinstance(disk_rc, dict):
                reward_overrides = disk_rc

        raw_logs = raw.get("logs") if isinstance(raw.get("logs"), list) else []
        logs = [
            str(ln).rstrip("\r\n")
            for ln in raw_logs
            if isinstance(ln, str) and ln.strip() and not ln.strip().startswith(_TELEMETRY_PREFIX)
        ][-250:]

        started_at = raw.get("started_at")
        if raw.get("elapsed_sec") is not None:
            elapsed_sec = round(max(0.0, safe_float(raw.get("elapsed_sec"), 0.0)), 2)
        elif isinstance(started_at, (int, float)) and math.isfinite(float(started_at)):
            elapsed_sec = round(max(0.0, now - float(started_at)), 2)
        else:
            elapsed_sec = 0.0

        return {
            "job_id": str(raw.get("job_id") or f"cli-{entry.name}"),
            "run_id": run_id,
            "status": str(raw.get("status") or "running").strip().lower(),
            "stage": str(raw.get("stage") or "PPO 训练中"),
            "task": task,
            "framework": str(raw.get("framework") or DEFAULT_RL_FRAMEWORK),
            "compute_target": str(raw.get("compute_target") or "colab"),
            "gpu": str(raw.get("gpu") or gpu_stats.get("name") or gpu_stats.get("gpu_name") or "L4"),
            "session": str(raw.get("session") or "l7-rl-lab"),
            "policy_id": policy_id,
            "policy_name": str(raw.get("policy_name") or raw.get("name") or _TASK_DEFAULT_LABELS.get(task, policy_id)),
            "iter": int(cur_iter),
            "max_iterations": int(max_iters),
            "iterations": int(max_iters),
            "num_envs": int(raw.get("num_envs") or 2048),
            "keep_session": bool(raw.get("keep_session", True)),
            "log_every": int(raw.get("log_every") or 5),
            "reward_overrides": dict(reward_overrides),
            "out_dir": str(raw.get("out_dir") or entry),
            "pid": raw.get("pid"),
            "started_at": started_at,
            "finished_at": None,
            "elapsed_sec": elapsed_sec,
            "exit_code": None,
            "error": str(raw.get("error") or ""),
            "progress_pct": progress_pct,
            "latest_metrics": latest_metrics,
            "gpu_stats": gpu_stats,
            "history": history,
            "logs": logs,
        }

    def get_active_job(self, *, include_idle: bool = True) -> dict[str, Any] | None:
        with self._lock:
            if self._job.status in ("starting", "running"):
                return self._job.as_dict()
        external = self._discover_external_live_job()
        if external is not None:
            return external
        with self._lock:
            if not include_idle and self._job.status == "idle":
                return None
            return self._job.as_dict()

    # ------------------------------------------------------------------
    # Training lifecycle (start / stop)
    # ------------------------------------------------------------------
    def _is_job_active_locked(self) -> bool:
        if self._post_eval_running:
            return True
        return self._proc is not None and self._proc.poll() is None

    def start_training(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Launch RL training on the selected compute target (colab/local/ssh/custom) with live streaming."""
        data = dict(payload or {})
        task = str(data.get("task") or "stand").strip().lower()
        if task not in VALID_TASKS:
            raise ValueError(f"不支持的 task: {task!r}，可选: {', '.join(VALID_TASKS)}")

        framework = validate_rl_framework(data.get("framework", DEFAULT_RL_FRAMEWORK))
        compute_target = str(data.get("compute_target") or "colab").strip()
        dry_run = bool(data.get("dry_run", False))
        try:
            target_cfg = self.compute_registry.get_target(compute_target)
        except ComputeTargetNotFoundError as exc:
            raise FileNotFoundError(str(exc)) from exc
        if not target_cfg.enabled:
            raise ValueError(f"算力目标已禁用: {target_cfg.id}")

        if target_cfg.kind == "colab":
            gpu = str(data.get("gpu") or "L4").strip().upper()
            if gpu not in VALID_GPUS:
                raise ValueError(f"不支持的 gpu: {gpu!r}，可选: {', '.join(VALID_GPUS)}")
        else:
            gpu = str(data.get("gpu") or target_cfg.gpu_hint or target_cfg.kind.upper()).strip()

        default_iters = 120 if task == "stand" else 300
        try:
            iterations = int(data.get("iterations") if data.get("iterations") is not None else default_iters)
            num_envs = int(data.get("num_envs") if data.get("num_envs") is not None else 2048)
            log_every = int(data.get("log_every") if data.get("log_every") is not None else 5)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"训练超参数必须为整数: {exc}") from exc

        if not (1 <= iterations <= 10000):
            raise ValueError("iterations 必须在 1..10000 之间")
        if not (2 <= num_envs <= 65536):
            raise ValueError("num_envs 必须在 2..65536 之间")
        if not (1 <= log_every <= 500):
            raise ValueError("log_every 必须在 1..500 之间")

        session = self._validate_ident(str(data.get("session") or "l7-rl-lab"), "session")
        raw_policy_id = str(data.get("policy_id") or "").strip()
        if not raw_policy_id:
            raw_policy_id = f"l7_{task}_{time.strftime('%Y%m%d_%H%M%S')}"
        policy_id = self._validate_ident(raw_policy_id, "policy_id")
        policy_name = str(data.get("policy_name") or "").strip()
        keep_session = bool(data.get("keep_session", True))
        install_policy = bool(data.get("install_policy", True))

        reward_overrides_raw = data.get("reward_overrides")
        reward_overrides: dict[str, Any] = {}
        if reward_overrides_raw is not None:
            if not isinstance(reward_overrides_raw, dict):
                raise ValueError("reward_overrides 必须是 JSON 对象")
            reward_overrides = dict(reward_overrides_raw)

        ref_cand: Path | None = None
        ref_npz_raw = str(data.get("ref_npz") or "").strip()
        if ref_npz_raw and task == "shanshenbu":
            assets_root = (self.rl_dir / "assets").resolve()
            ref_cand = (self.root_dir / ref_npz_raw).resolve()
            if not ref_cand.is_relative_to(assets_root) or not ref_cand.is_file():
                raise ValueError(f"无效的参考轨迹文件 ref_npz: {ref_npz_raw}")

        _, out_dir = self._validate_run_dir(policy_id, must_exist=False)

        with self._lock:
            if self._is_job_active_locked():
                raise TrainingConflictError(
                    f"已有训练任务正在运行中 (job_id={self._job.job_id}, policy_id={self._job.policy_id})"
                )

            reward_cfg_path: Path | None = None
            if not dry_run:
                ensure_dir(out_dir)
                if reward_overrides:
                    reward_cfg_path = out_dir / "reward_config.json"
                    reward_cfg_path.write_text(
                        json.dumps(reward_overrides, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
            elif reward_overrides:
                # Dry-run must never overwrite an existing run's reward_config.json
                tmp_cfg_dir = ensure_dir(self.outputs_dir / "_dry_run_tmp")
                reward_cfg_path = tmp_cfg_dir / f"{policy_id}_reward_config.json"
                reward_cfg_path.write_text(
                    json.dumps(reward_overrides, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            job_spec: dict[str, Any] = {
                "task": task,
                "framework": framework,
                "gpu": gpu,
                "session": session,
                "keep_session": keep_session,
                "iterations": iterations,
                "num_envs": num_envs,
                "log_every": log_every,
                "policy_id": policy_id,
                "policy_name": policy_name,
                "out_dir": str(out_dir),
                "output_dir": str(out_dir),
                "reward_config": str(reward_cfg_path) if reward_cfg_path is not None else "",
                "install_policy": install_policy,
                "ref_npz": str(ref_cand) if ref_cand is not None else "",
                "lr": data.get("lr"),
                "seed": data.get("seed"),
                "rollout_steps": data.get("rollout_steps"),
                "episode_steps": data.get("episode_steps"),
                "device": data.get("device"),
                "export_script": bool(data.get("export_script", False)),
                "dry_run": dry_run,
                "python_executable": sys.executable,
                "root_dir": str(self.root_dir),
                "rl_dir": str(self.rl_dir),
            }
            cmd = self.compute_registry.resolve_train_command(target_cfg.id, job_spec)

            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            if target_cfg.kind != "ssh" and target_cfg.extra_env:
                env.update(target_cfg.extra_env)

            proc = subprocess.Popen(
                cmd,
                cwd=str(self.root_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )

            if dry_run:
                init_stage = f"Dry-Run 预检 ({target_cfg.name})"
            elif target_cfg.kind == "colab":
                init_stage = "正在启动 Colab GPU 训练会话"
            elif target_cfg.kind == "local":
                init_stage = "正在启动本机算力训练"
            elif target_cfg.kind == "ssh":
                init_stage = f"正在连接远程 SSH 算力 ({target_cfg.name})"
            else:
                init_stage = f"正在启动自定义算力 ({target_cfg.name})"

            job = ActiveJobState(
                job_id=f"rl-{uuid.uuid4().hex[:10]}",
                status="starting",
                stage=init_stage,
                task=task,
                framework=framework,
                compute_target=target_cfg.id,
                gpu=gpu,
                session=session,
                policy_id=policy_id,
                policy_name=policy_name or _TASK_DEFAULT_LABELS.get(task, policy_id),
                iterations=iterations,
                num_envs=num_envs,
                keep_session=keep_session,
                install_policy=install_policy,
                dry_run=dry_run,
                log_every=log_every,
                reward_overrides=reward_overrides,
                out_dir=str(out_dir),
                pid=proc.pid,
                started_at=time.time(),
            )
            self._job = job
            self._proc = proc
            self._reader_thread = threading.Thread(
                target=self._stream_process_output,
                args=(proc, job.job_id),
                name=f"rl-train-{job.job_id}",
                daemon=True,
            )
            self._reader_thread.start()
            return {"ok": True, "active_job": job.as_dict(), "cmd": cmd}

    def _stream_process_output(self, proc: subprocess.Popen[str], job_id: str) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self.ingest_log_line(line)
        except Exception as exc:  # pragma: no cover - stream read error
            with self._lock:
                if self._job.job_id == job_id:
                    self._job.error = f"日志读取异常: {exc}"
        finally:
            rc = proc.wait()
            should_auto_eval = False
            should_install_fallback = False
            eval_run_id = ""
            eval_task = ""
            with self._lock:
                if self._job.job_id == job_id:
                    self._job.exit_code = int(rc)
                    if self._job.stop_requested:
                        self._job.finished_at = time.time()
                        self._job.status = "stopped"
                        self._job.stage = "已手动停止"
                    elif rc == 0:
                        out_path = Path(self._job.out_dir) if self._job.out_dir else None
                        onnx_ready = bool(
                            out_path
                            and (out_path / "policy.onnx").is_file()
                            and (out_path / "policy.onnx").stat().st_size >= 100
                            and (out_path / "policy_meta.json").is_file()
                        )
                        if (not self._job.dry_run) and onnx_ready and self._job.policy_id:
                            should_auto_eval = True
                            self._post_eval_running = True
                            eval_run_id = self._job.policy_id
                            eval_task = self._job.task
                            if self._job.install_policy and not (self.policies_dir / eval_run_id / "policy.onnx").is_file():
                                should_install_fallback = True
                            self._job.progress_pct = 98.0
                            self._job.stage = "训练完成，正在执行真重力 Sim2Sim 仿真评估..."
                        else:
                            self._job.finished_at = time.time()
                            self._job.status = "completed"
                            self._job.progress_pct = 100.0
                            self._job.stage = "Dry-Run 预检通过" if self._job.dry_run else "训练完成"
                    else:
                        self._job.finished_at = time.time()
                        self._job.status = "failed"
                        if not self._job.error:
                            self._job.error = f"训练进程异常退出 (exit={rc})"
                        self._job.stage = "训练失败"
                if self._proc is proc:
                    self._proc = None
                self._colab_cache_at = 0.0

            if should_install_fallback and eval_run_id:
                try:
                    self.install_run_policy(eval_run_id)
                except Exception as exc:
                    LOG.warning("训练后自动安装策略回退失败 (%s): %s", eval_run_id, exc)

            if should_auto_eval and eval_run_id:
                eval_ok = False
                try:
                    self.run_sim2sim_eval(
                        eval_run_id,
                        vx=0.5 if eval_task == "walk" else 0.0,
                        duration_sec=7.16 if eval_task == "shanshenbu" else 5.0,
                        export_mp4=False,
                    )
                    eval_ok = True
                except Exception as exc:
                    LOG.warning("训练后自动 Sim2Sim 评测失败 (%s): %s", eval_run_id, exc)
                finally:
                    with self._lock:
                        self._post_eval_running = False
                        if self._job.job_id == job_id:
                            self._job.finished_at = time.time()
                            self._job.status = "completed"
                            self._job.progress_pct = 100.0
                            self._job.stage = "训练与 Sim2Sim 仿真验证完成" if eval_ok else "训练完成（可手动重新运行仿真评估）"

    def stop_training(self, stop_session: bool = False) -> dict[str, Any]:
        """Terminate active training subprocess cleanly; optionally stop its Colab GPU session."""
        proc: subprocess.Popen[str] | None = None
        session_name = ""
        stopped_proc = False

        with self._lock:
            proc = self._proc
            session_name = self._job.session or ""
            compute_target = self._job.compute_target or "colab"
            if proc is not None and proc.poll() is None:
                self._job.stop_requested = True
                stopped_proc = True

        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

        with self._lock:
            if stopped_proc and self._job.status in ("starting", "running"):
                self._job.status = "stopped"
                self._job.stage = "已手动停止"
                self._job.finished_at = time.time()
            if self._proc is proc:
                self._proc = None
            job_snapshot = self._job.as_dict()

        session_result: dict[str, Any] | None = None
        if stop_session and session_name and compute_target == "colab":
            try:
                session_result = self.stop_colab_session(session_name)
            except Exception as exc:
                session_result = {"ok": False, "session": session_name, "error": str(exc)}

        return {
            "ok": True,
            "stopped": stopped_proc,
            "active_job": job_snapshot,
            "session_stop": session_result,
        }

    # ------------------------------------------------------------------
    # System-2 NL planning & Eureka diagnosis
    # ------------------------------------------------------------------
    def _load_latest_run_context(self, run_id: str | None = None) -> dict[str, Any] | None:
        if run_id:
            detail = self.get_run_detail(run_id)
            meta = detail.get("policy_meta") or {}
            metrics = detail.get("metrics_history") or {}
            history = metrics.get("history") if isinstance(metrics.get("history"), list) else []
            final_metrics = meta.get("final_metrics") or (history[-1] if history else {})
            reward_config = meta.get("reward_config") or metrics.get("reward_config") or {}
            stress_test = detail.get("stress_test") if isinstance(detail.get("stress_test"), dict) else None
            return {
                **detail,
                "history": history,
                "final_metrics": final_metrics,
                "reward_config": reward_config,
                "stress_test": stress_test,
            }

        runs = self.list_runs()
        if not runs:
            return None
        # Prefer the newest RL run that has eval, stress_test, or metrics; fall back to newest overall
        preferred = next(
            (
                r
                for r in runs
                if r.get("task") not in ("baseline_pd", "baseline")
                and (r.get("has_eval") or r.get("has_stress_test") or r.get("has_metrics"))
            ),
            runs[0],
        )
        return self._load_latest_run_context(str(preferred["run_id"]))

    def nl_plan(self, instruction: str, run_id: str | None = None) -> dict[str, Any]:
        """Plan an RL training run or Eureka reward iteration from natural language."""
        text = str(instruction or "").strip()
        if not text:
            raise ValueError("请输入自然语言训练或调参指令")

        latest_run = self._load_latest_run_context(run_id)
        # If user explicitly asks about a different task (e.g. "优化闪身步" while viewing stand),
        # ground the planner on the newest run of that requested task instead of the mismatched run.
        low = text.lower()
        requested_task = ""
        if any(kw in low for kw in ("闪身", "shanshen", "mimic", "模仿", "29")):
            requested_task = "shanshenbu"
        elif any(kw in low for kw in ("行走", "走路", "步态", "全向", "walk")):
            requested_task = "walk"
        elif any(kw in low for kw in ("站立", "抗推", "stand")):
            requested_task = "stand"
        if requested_task and (not isinstance(latest_run, dict) or str(latest_run.get("task") or "") != requested_task):
            all_runs = self.list_runs()
            matched = next(
                (
                    r
                    for r in all_runs
                    if str(r.get("task") or "") == requested_task and (r.get("has_eval") or r.get("has_metrics"))
                ),
                None,
            ) or next((r for r in all_runs if str(r.get("task") or "") == requested_task), None)
            if matched is not None:
                latest_run = self._load_latest_run_context(str(matched["run_id"]))

        based_on_run_id = latest_run.get("run_id") if isinstance(latest_run, dict) else None

        # Dynamic integration with rl_lab.eureka_coach.plan_from_nl
        try:
            if "rl_lab.eureka_coach" not in sys.modules:
                importlib.invalidate_caches()
            coach_mod = importlib.import_module("rl_lab.eureka_coach")
            plan_fn = getattr(coach_mod, "plan_from_nl", None)
            if callable(plan_fn):
                raw_plan = plan_fn(text, latest_run)
                if isinstance(raw_plan, dict):
                    return self._normalize_plan_response(
                        raw_plan,
                        instruction=text,
                        source="eureka_coach",
                        based_on_run_id=based_on_run_id,
                    )
        except (ImportError, ModuleNotFoundError):
            pass
        except Exception as exc:
            LOG.warning("rl_lab.eureka_coach.plan_from_nl 调用异常，回退内置规划器: %s", exc)

        fallback = self._builtin_nl_plan(text, latest_run)
        return self._normalize_plan_response(
            fallback,
            instruction=text,
            source="builtin_fallback",
            based_on_run_id=based_on_run_id,
        )

    @staticmethod
    def _normalize_plan_response(
        plan: dict[str, Any],
        *,
        instruction: str,
        source: str,
        based_on_run_id: str | None,
    ) -> dict[str, Any]:
        out = dict(plan)
        train_cfg = dict(out.get("train_config") or {})

        task = str(train_cfg.get("task") or out.get("task") or "stand").strip().lower()
        if task not in VALID_TASKS:
            task = "shanshenbu" if "mimic" in task else "stand"

        gpu = str(train_cfg.get("gpu") or out.get("gpu") or "L4").strip().upper()
        if gpu not in VALID_GPUS:
            gpu = "L4"

        default_iters = 120 if task == "stand" else 300
        iterations = int(train_cfg.get("iterations") or out.get("iterations") or default_iters)
        num_envs = int(train_cfg.get("num_envs") or out.get("num_envs") or 2048)
        reward_overrides = dict(
            train_cfg.get("reward_overrides")
            or out.get("reward_overrides")
            or {}
        )
        policy_id = str(
            train_cfg.get("policy_id")
            or out.get("policy_id")
            or f"l7_{task}_plan"
        ).strip()
        if not _SAFE_IDENT_RE.match(policy_id):
            policy_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", policy_id).strip("_") or f"l7_{task}_plan"
        policy_name = str(
            train_cfg.get("policy_name")
            or out.get("policy_name")
            or _TASK_DEFAULT_LABELS.get(task, policy_id)
        ).strip()

        normalized_cfg = {
            "task": task,
            "gpu": gpu,
            "iterations": iterations,
            "num_envs": num_envs,
            "policy_id": policy_id,
            "policy_name": policy_name,
            "reward_overrides": reward_overrides,
            "keep_session": bool(train_cfg.get("keep_session", False)),
            "session": str(train_cfg.get("session") or "l7-rl-lab"),
            "log_every": int(train_cfg.get("log_every") or 5),
        }

        raw_mode = str(out.get("mode") or ("eureka_refine" if reward_overrides else "train")).strip().lower()
        if raw_mode in ("eureka_refine", "eureka_diagnose", "eureka", "diagnose"):
            norm_mode = "eureka_diagnose"
        elif raw_mode == "eval":
            norm_mode = "eval"
        else:
            norm_mode = "train"

        # Cost estimates (always finite floats for UI display)
        est_min = out.get("estimated_minutes")
        est_cu = out.get("estimated_compute_units")
        if not isinstance(est_min, (int, float)) or not math.isfinite(float(est_min)):
            sec_per_iter = {"T4": 7.5, "L4": 3.5, "A100": 1.6, "H100": 1.0}.get(gpu, 3.5)
            mult = 1.35 if task == "shanshenbu" else (1.05 if task == "walk" else 1.0)
            est_sec = 80.0 + iterations * sec_per_iter * mult * max(0.4, (num_envs / 2048.0) ** 0.72)
            est_min = round(est_sec / 60.0, 1)
        else:
            est_min = round(float(est_min), 1)
        if not isinstance(est_cu, (int, float)) or not math.isfinite(float(est_cu)):
            cu_hr = {"T4": 1.9, "L4": 4.8, "A100": 11.8, "H100": 18.0}.get(gpu, 4.8)
            est_cu = round((float(est_min) / 60.0) * cu_hr, 2)
        else:
            est_cu = round(float(est_cu), 2)

        explanation_zh = str(
            out.get("explanation_zh")
            or out.get("rationale")
            or out.get("summary")
            or f"已为任务 {task} 生成训练配置。"
        ).strip()

        # Normalize diagnosis into a consistent dictionary schema
        raw_diag = out.get("diagnosis")
        norm_diag: dict[str, Any] | None = None
        if isinstance(raw_diag, dict):
            raw_issues = raw_diag.get("issues") if isinstance(raw_diag.get("issues"), list) else []
            issue_strings: list[str] = []
            issue_details: list[dict[str, Any]] = []
            for item in raw_issues:
                if isinstance(item, dict):
                    issue_details.append(item)
                    title = str(item.get("title") or item.get("code") or "诊断项").strip()
                    detail = str(item.get("detail") or "").strip()
                    issue_strings.append(f"{title}：{detail}" if detail else title)
                elif item is not None and str(item).strip():
                    issue_strings.append(str(item).strip())

            raw_sugg = raw_diag.get("suggestions") if isinstance(raw_diag.get("suggestions"), list) else []
            suggestions = [str(s).strip() for s in raw_sugg if s is not None and str(s).strip()]

            status_label = str(raw_diag.get("status") or "")
            ms = raw_diag.get("metrics_summary") if isinstance(raw_diag.get("metrics_summary"), dict) else {}
            summary_zh = str(raw_diag.get("summary_zh") or "").strip()
            if not summary_zh:
                if ms:
                    stress_suffix = ""
                    if ms.get("stress_verdict") or ms.get("stress_score") is not None:
                        stress_suffix = (
                            f", 压测={ms.get('stress_passed_count', '-')}/{ms.get('stress_total_count', '-')}"
                            f" ({ms.get('stress_verdict', '-')}, {ms.get('stress_score', '-')})"
                        )
                    summary_zh = (
                        f"状态：{status_label or 'ok'} · 策略 {ms.get('policy_id', based_on_run_id or '')}"
                        f"（ep_len={ms.get('ep_len', '-')}, tilt={ms.get('tilt_deg', '-')}°, "
                        f"slip={ms.get('slip_mps', '-')} m/s, torque={ms.get('torque_rms', '-')} Nm{stress_suffix}）"
                    )
                else:
                    summary_zh = explanation_zh

            norm_diag = {
                "status": status_label,
                "summary_zh": summary_zh,
                "issues": issue_strings,
                "suggestions": suggestions,
                "metrics_summary": ms,
                "issue_details": issue_details,
            }
        elif isinstance(raw_diag, list) and raw_diag:
            norm_diag = {
                "status": "needs_tuning",
                "summary_zh": explanation_zh,
                "issues": [str(x) for x in raw_diag if x is not None],
                "suggestions": [],
                "metrics_summary": {},
                "issue_details": [],
            }

        planner_source = str(out.get("planner_source") or "rule_fallback").strip() or "rule_fallback"
        planner_model = str(out.get("planner_model") or "").strip()
        raw_reward_notes = out.get("reward_notes")
        reward_notes = raw_reward_notes if isinstance(raw_reward_notes, (list, dict)) else []

        out["ok"] = True
        out["source"] = source
        out["planner_source"] = planner_source
        out["planner_model"] = planner_model
        out["instruction"] = instruction
        out["mode"] = norm_mode
        out["coach_mode"] = raw_mode
        out["task"] = task
        out["gpu"] = gpu
        out["iterations"] = iterations
        out["num_envs"] = num_envs
        out["policy_id"] = policy_id
        out["policy_name"] = policy_name
        out["based_on_run_id"] = out.get("based_on_run_id") or based_on_run_id
        out["reward_overrides"] = reward_overrides
        out["reward_notes"] = reward_notes
        out["estimated_minutes"] = est_min
        out["estimated_compute_units"] = est_cu
        out["explanation_zh"] = explanation_zh
        out["rationale"] = explanation_zh
        out["summary"] = explanation_zh
        out["diagnosis"] = norm_diag
        out["train_config"] = normalized_cfg
        return out

    @staticmethod
    def _builtin_nl_plan(instruction: str, latest_run: dict[str, Any] | None) -> dict[str, Any]:
        low = instruction.lower()

        # Detect explicit GPU & iterations overrides in prompt
        gpu = "L4"
        for cand in ("H100", "A100", "L4", "T4"):
            if cand.lower() in low:
                gpu = cand
                break

        iter_override: int | None = None
        m_it = re.search(r"(\d{2,4})\s*(?:轮|次|iter|iters|iterations|步迭代)", low)
        if m_it:
            iter_override = max(20, min(5000, int(m_it.group(1))))

        # Detect intent
        is_shanshenbu = any(
            k in low for k in ("闪身步", "侧闪", "闪避", "shanshenbu", "mimic", "模仿", "太极", "sidestep", "dodge")
        )
        is_walk = any(
            k in low for k in ("行走", "走路", "步态", "迈步", "全向", "前进", "walk", "locomotion", "gait", "trot")
        )
        is_stand = any(
            k in low for k in ("站立", "站稳", "原地", "立正", "stand", "balance")
        )
        is_eureka = any(
            k in low
            for k in (
                "eureka",
                "诊断",
                "调参",
                "优化",
                "改进",
                "迭代",
                "复盘",
                "分析",
                "太歪",
                "倾斜",
                "打滑",
                "滑步",
                "力矩",
                "能耗",
                "摔倒",
                "不稳",
                "更稳",
                "抗推",
                "抬脚",
                "更快",
                "reward",
                "奖励",
                "压测",
                "stress",
                "短板",
                "sim2real",
                "低摩擦",
                "延迟",
                "负重",
            )
        )

        prev_task = ""
        if isinstance(latest_run, dict):
            pt = str(latest_run.get("task") or "")
            if pt in VALID_TASKS:
                prev_task = pt

        if is_shanshenbu:
            task = "shanshenbu"
        elif is_walk:
            task = "walk"
        elif is_stand:
            task = "stand"
        elif is_eureka and prev_task:
            task = prev_task
        else:
            task = "stand"

        iterations = iter_override if iter_override is not None else (120 if task == "stand" else 300)
        num_envs = 2048
        if gpu in ("A100", "H100"):
            num_envs = 4096

        reward_overrides: dict[str, Any] = {}
        diagnosis: list[str] = []
        rationale_parts: list[str] = []

        # Base task explanation
        if task == "shanshenbu":
            policy_id = "l7_shanshenbu_v1"
            policy_name = "RobotEra L7 闪身步参考轨迹模仿 (System-0)"
            rationale_parts.append("识别为闪身步参考轨迹模仿（Mimic RL）任务，使用 300 轮 MJX PPO 训练。")
        elif task == "walk":
            policy_id = "l7_walk_v1"
            policy_name = "RobotEra L7 全向行走 (System-0)"
            rationale_parts.append("识别为全向双足行走（Walk RL）任务，强化速度追踪与步态相位奖励。")
        else:
            policy_id = "l7_stand_v2" if is_eureka else "l7_stand_v1"
            policy_name = "RobotEra L7 真重力抗推站立 (System-0)"
            rationale_parts.append("识别为真重力抗推站立（Stand RL）任务，重点优化直立姿态与外推恢复。")

        # Eureka diagnostics based on latest_run metrics & eval
        base_rc: dict[str, Any] = {}
        if isinstance(latest_run, dict):
            rc = latest_run.get("reward_config")
            if isinstance(rc, dict):
                base_rc = rc
            ev = latest_run.get("sim2sim_eval") if isinstance(latest_run.get("sim2sim_eval"), dict) else {}
            unp = ev.get("unperturbed") if isinstance(ev.get("unperturbed"), dict) else {}
            fm = latest_run.get("final_metrics") if isinstance(latest_run.get("final_metrics"), dict) else {}

            mean_tilt = unp.get("mean_tilt_deg", fm.get("tilt_deg"))
            max_tilt = unp.get("max_tilt_deg")
            vel_err = unp.get("mean_vel_err_mps", fm.get("vel_err"))
            slip = fm.get("slip_mps")
            torque = unp.get("mean_torque_rms_nm", fm.get("torque_rms"))
            push_n = ev.get("max_survived_push_n")
            survived_full = unp.get("survived_full")

            if is_eureka:
                if survived_full is False:
                    diagnosis.append(
                        f"上一轮 Sim2Sim 未完整存活（survived_sec={unp.get('survived_sec')}s），需提高存活与直立权重。"
                    )
                    reward_overrides["w_alive"] = round(float(base_rc.get("w_alive", 1.5)) * 1.25, 3)
                    reward_overrides["w_upright"] = round(float(base_rc.get("w_upright", 3.0)) * 1.3, 3)
                    reward_overrides["w_termination"] = round(float(base_rc.get("w_termination", -8.0)) * 1.25, 3)
                if mean_tilt is not None and float(mean_tilt) > 4.0:
                    diagnosis.append(f"躯干平均倾角偏大（{mean_tilt}°），提高 w_upright 并收紧角速度惩罚。")
                    reward_overrides["w_upright"] = round(float(base_rc.get("w_upright", 3.0)) * 1.35, 3)
                    reward_overrides["w_ang_vel_xy"] = round(float(base_rc.get("w_ang_vel_xy", -0.15)) * 1.35, 3)
                if max_tilt is not None and float(max_tilt) > 10.0:
                    diagnosis.append(f"峰值倾角达到 {max_tilt}°，收紧动作变化率以抑制晃动。")
                    reward_overrides["w_action_rate"] = round(float(base_rc.get("w_action_rate", -0.04)) * 1.3, 4)
                if slip is not None and float(slip) > 0.12:
                    diagnosis.append(f"支撑脚滑移速率偏高（{slip} m/s），加大 w_foot_slip 惩罚。")
                    reward_overrides["w_foot_slip"] = round(float(base_rc.get("w_foot_slip", -0.8)) * 1.35, 3)
                if vel_err is not None and float(vel_err) > 0.2:
                    diagnosis.append(f"速度跟踪误差偏大（{vel_err} m/s），提高 w_lin_vel 奖励权重。")
                    reward_overrides["w_lin_vel"] = round(float(base_rc.get("w_lin_vel", 2.0)) * 1.3, 3)
                if torque is not None and float(torque) > 55.0:
                    diagnosis.append(f"关节力矩 RMS 偏高（{torque} Nm），增强能耗与平滑正则。")
                    reward_overrides["w_torque"] = round(float(base_rc.get("w_torque", -0.05)) * 1.4, 4)
                if push_n is not None and float(push_n) < 160.0 and ("抗推" in low or "push" in low or "更稳" in low):
                    diagnosis.append(f"当前最大抗推力 {push_n}N，拉高训练扰动上限至 160N 以强化抗冲击能力。")
                    reward_overrides["push_force_max_n"] = 160.0
                    reward_overrides["w_upright"] = max(
                        float(reward_overrides.get("w_upright", 0.0)),
                        round(float(base_rc.get("w_upright", 3.0)) * 1.25, 3),
                    )

        # Prompt-driven reward shaping cues
        if any(k in low for k in ("抗推", "抗冲击", "push", "防摔", "更稳")):
            reward_overrides.setdefault("push_force_max_n", 150.0)
            reward_overrides.setdefault("w_upright", round(float(base_rc.get("w_upright", 3.0)) * 1.25, 3))
            rationale_parts.append("根据抗推/稳态要求提高外推扰动上限与直立权重。")
        if any(k in low for k in ("打滑", "滑步", "抓地", "slip")):
            reward_overrides["w_foot_slip"] = round(float(base_rc.get("w_foot_slip", -0.8)) * 1.5, 3)
            rationale_parts.append("针对滑步现象加强足端滑移惩罚 w_foot_slip。")
        if any(k in low for k in ("抬脚", "高抬腿", "步高", "clearance")):
            reward_overrides["w_foot_clearance"] = max(2.0, round(float(base_rc.get("w_foot_clearance", 1.5)) * 1.35, 3))
            reward_overrides["target_foot_height"] = 0.11
            rationale_parts.append("提高摆动腿抬脚高度目标与步态清晰度权重。")
        if any(k in low for k in ("更快", "高速", "提速", "fast", "speed")):
            reward_overrides["cmd_vx_max"] = 1.0
            reward_overrides["w_lin_vel"] = max(5.0, round(float(base_rc.get("w_lin_vel", 4.5)) * 1.2, 3))
            rationale_parts.append("扩大前进速度指令范围并提升速度跟踪权重。")
        if any(k in low for k in ("省力", "低力矩", "柔顺", "平滑", "smooth", "torque")):
            reward_overrides["w_torque"] = round(float(base_rc.get("w_torque", -0.05)) * 1.5, 4)
            reward_overrides["w_action_rate"] = round(float(base_rc.get("w_action_rate", -0.04)) * 1.5, 4)
            rationale_parts.append("加强关节力矩与动作变化率正则以获得更柔顺动作。")

        if is_eureka and not diagnosis:
            diagnosis.append("当前基线指标健康，已结合指令生成保守增益的下一代 Eureka 奖励微调方案。")
        if is_eureka and not reward_overrides:
            reward_overrides = {
                "w_upright": round(float(base_rc.get("w_upright", 3.0)) * 1.15, 3),
                "w_foot_slip": round(float(base_rc.get("w_foot_slip", -0.8)) * 1.2, 3),
                "push_force_max_n": max(140.0, float(base_rc.get("push_force_max_n", 110.0)) + 20.0),
            }

        mode = "eureka" if is_eureka else "new_task"
        summary = " ".join(rationale_parts)
        return {
            "mode": mode,
            "task": task,
            "summary": summary,
            "rationale": summary,
            "diagnosis": diagnosis,
            "reward_overrides": reward_overrides,
            "train_config": {
                "task": task,
                "gpu": gpu,
                "iterations": iterations,
                "num_envs": num_envs,
                "policy_id": policy_id,
                "policy_name": policy_name,
                "reward_overrides": reward_overrides,
                "keep_session": True,
                "session": "l7-rl-lab",
                "log_every": 5,
            },
        }

    # ------------------------------------------------------------------
    # Local Sim2Sim evaluation & policy installation
    # ------------------------------------------------------------------
    def run_sim2sim_eval(
        self,
        run_id: str,
        *,
        vx: float = 0.0,
        vy: float = 0.0,
        yaw_rate: float = 0.0,
        duration_sec: float = 5.0,
        export_mp4: bool = False,
    ) -> dict[str, Any]:
        """Run local CPU Sim2Sim eval (``eval_local.py`` or ``eval_shanshenbu.py``) and save ``sim2sim_eval.json``."""
        try:
            clean_id, run_dir = self._validate_run_dir(run_id, must_exist=True)
        except FileNotFoundError:
            clean_id = self._validate_ident(run_id, "run_id")
            pol_base = self.policies_dir.resolve()
            pol_cand = (pol_base / clean_id).resolve()
            if pol_cand.parent == pol_base and pol_cand.is_dir():
                run_dir = pol_cand
            else:
                raise
        onnx_files = sorted(run_dir.glob("*.onnx"))
        meta_file = run_dir / "policy_meta.json"
        if not onnx_files or not meta_file.is_file():
            raise FileNotFoundError(f"运行目录缺少 policy.onnx 或 policy_meta.json: {clean_id}")

        meta = _read_json_safe(meta_file)
        meta_dict = meta if isinstance(meta, dict) else {}
        metrics = _read_json_safe(run_dir / "metrics_history.json")
        metrics_dict = metrics if isinstance(metrics, dict) else {}
        policy_id = str(meta_dict.get("policy_id") or clean_id)
        inferred_task = _infer_task(clean_id, policy_id, meta_dict, metrics_dict)
        is_shanshenbu = (
            inferred_task == "shanshenbu"
            or str(meta_dict.get("train_task") or "").strip().lower() == "shanshenbu"
            or meta_dict.get("action_dim") == 29
        )

        if is_shanshenbu:
            eval_script = self.rl_dir / "eval_shanshenbu.py"
            if not eval_script.is_file():
                raise FileNotFoundError(f"未找到本地评测脚本: {eval_script}")
            cmd = [sys.executable, str(eval_script), str(run_dir)]
            if not export_mp4:
                cmd.append("--no-mp4")
        else:
            eval_script = self.rl_dir / "eval_local.py"
            if not eval_script.is_file():
                raise FileNotFoundError(f"未找到本地评测脚本: {eval_script}")
            cmd = [
                sys.executable,
                str(eval_script),
                str(run_dir),
                "--vx",
                str(float(vx)),
                "--vy",
                str(float(vy)),
                "--yaw-rate",
                str(float(yaw_rate)),
                "--duration",
                str(float(duration_sec)),
            ]
            if export_mp4:
                cmd.append("--export-mp4")

        with self._eval_lock:
            proc = subprocess.run(
                cmd,
                cwd=str(self.root_dir),
                capture_output=True,
                text=True,
                timeout=300.0,
                check=False,
            )

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise RuntimeError(f"Sim2Sim 评测失败 (exit={proc.returncode}): {err_tail}")

        report_path = run_dir / "sim2sim_eval.json"
        report = _read_json_safe(report_path)
        if not isinstance(report, dict):
            try:
                report = json.loads(proc.stdout)
            except Exception as exc:
                raise RuntimeError(f"无法解析评测报告 sim2sim_eval.json: {exc}") from exc
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "ok": True,
            "run_id": clean_id,
            "sim2sim_eval": report,
            **report,
        }

    def install_run_policy(self, run_id: str, policy_id: str | None = None) -> dict[str, Any]:
        """Copy ``policy.onnx`` & ``policy_meta.json`` from ``rl_lab/outputs/<run_id>`` into ``policies/<policy_id>``."""
        clean_id, run_dir = self._validate_run_dir(run_id, must_exist=True)
        onnx_files = sorted(run_dir.glob("*.onnx"))
        meta_path = run_dir / "policy_meta.json"
        if not onnx_files or not meta_path.is_file():
            raise FileNotFoundError(f"运行目录缺少 policy.onnx 或 policy_meta.json: {clean_id}")

        meta = _read_json_safe(meta_path)
        if not isinstance(meta, dict):
            raise ValueError(f"policy_meta.json 格式无效: {clean_id}")

        target_pid = self._validate_ident(
            str(policy_id or meta.get("policy_id") or clean_id),
            "policy_id",
        )
        base_policies = ensure_dir(self.policies_dir).resolve()
        target_dir = (self.policies_dir / target_pid).resolve()
        if target_dir.parent != base_policies:
            raise ValueError(f"非法安装路径: {target_pid}")

        ensure_dir(target_dir)
        shutil.copy2(onnx_files[0], target_dir / "policy.onnx")
        if meta.get("policy_id") != target_pid:
            patched = dict(meta)
            patched["policy_id"] = target_pid
            (target_dir / "policy_meta.json").write_text(
                json.dumps(patched, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            shutil.copy2(meta_path, target_dir / "policy_meta.json")

        ref_name = str(meta.get("ref_motion_file") or "ref_motion.npz").strip()
        if ref_name and "/" not in ref_name and "\\" not in ref_name and ".." not in ref_name:
            ref_src = run_dir / ref_name
            if ref_src.is_file():
                shutil.copy2(ref_src, target_dir / ref_name)

        return {
            "ok": True,
            "run_id": clean_id,
            "policy_id": target_pid,
            "installed_dir": str(target_dir),
            "policies": self._list_studio_policies(),
        }

    def prepare_motion_for_rl(
        self,
        motion_id: str,
        motions_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Compile a retargeted motion library entry into a 50 Hz BeyondMimic reference npz."""
        import numpy as np
        from rl_lab.prepare_mimic_ref import prepare_reference
        from studio.sim.motion_library import load_metadata, motion_dir

        clean_mid = str(motion_id or "").strip()
        if not clean_mid:
            raise ValueError("请提供 motion_id")
        mroot = Path(motions_dir) if motions_dir else MOTIONS_DIR
        mdir = motion_dir(clean_mid, mroot)
        traj_path = mdir / "trajectory.npz"
        if not traj_path.is_file():
            raise FileNotFoundError(f"动作目录缺少 trajectory.npz: {clean_mid}")

        meta = load_metadata(mdir) if (mdir / "metadata.json").is_file() else {}
        model_id = str(meta.get("model_id") or "robotera_l7")
        motion_name = str(meta.get("name") or clean_mid)

        raw = np.load(traj_path, allow_pickle=True)
        qpos_raw = np.asarray(raw["qpos"])
        if qpos_raw.ndim != 2 or qpos_raw.shape[0] < 4:
            raise ValueError(f"动作轨迹帧数不足或格式异常: shape={qpos_raw.shape}")
        if qpos_raw.shape[1] != 36:
            raise ValueError(
                f"当前 DeepMimic RL 仅支持 Robotera L7 (36 维广义坐标)，"
                f"该动作属于 {model_id} (nq={qpos_raw.shape[1]})；请在「视频动作迁移」将目标切换为 Robotera L7 后重试"
            )

        ascii_slug = re.sub(r"[^a-zA-Z0-9]+", "_", clean_mid).strip("_").lower()
        short_hash = hashlib.sha1(clean_mid.encode("utf-8")).hexdigest()[:6]
        safe_slug = f"{ascii_slug[:24]}_{short_hash}" if ascii_slug else f"motion_{short_hash}"
        out_dir = ensure_dir(self.rl_dir / "assets" / "custom_refs")
        out_npz = out_dir / f"{safe_slug}_ref.npz"
        xml_path = self.rl_dir / "assets" / "l7_mjx.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"缺少 L7 MJX 模型文件: {xml_path}")

        prepare_reference(traj_path, xml_path, out_npz, target_hz=50.0)
        compiled = np.load(out_npz)
        frames = int(compiled["qpos"].shape[0])
        duration_s = float(compiled["duration"][0]) if "duration" in compiled else round((frames - 1) / 50.0, 2)
        v_heading = np.asarray(compiled["v_heading"], dtype=np.float32)
        v_lat_max = float(np.max(np.abs(v_heading[:, 1]))) if v_heading.size else 0.0
        v_fwd_max = float(np.max(np.abs(v_heading[:, 0]))) if v_heading.size else 0.0
        rel_ref = str(out_npz.relative_to(self.root_dir)).replace("\\", "/")

        return {
            "ok": True,
            "motion_id": clean_mid,
            "motion_name": motion_name,
            "model_id": model_id,
            "ref_npz": rel_ref,
            "frames": frames,
            "duration_s": round(duration_s, 2),
            "v_fwd_max": round(v_fwd_max, 2),
            "v_lat_max": round(v_lat_max, 2),
            "suggested_policy_id": f"l7_mimic_{safe_slug[:28]}",
            "suggested_prompt": (
                f"基于参考动作「{motion_name}」({duration_s:.1f}s, {frames} 帧) 训练 29-DoF BeyondMimic "
                f"全身残差模仿策略，要求足底低打滑并完整复现动态幅值。"
            ),
        }

    def export_deploy_bundle(self, run_id: str, target_sdk: str = "generic_onnx") -> tuple[str, bytes]:
        """Package a verified Sim2Real ONNX deployment zip routed through ``sim2real.export_sim2real_bundle``."""
        from studio.rl.sim2real import export_sim2real_bundle

        clean_id = self._validate_ident(run_id, "run_id")
        run_dir = (self.outputs_dir / clean_id).resolve()
        pol_dir = (self.policies_dir / clean_id).resolve()
        src_dir: Path | None = None
        if run_dir.is_dir() and list(run_dir.glob("*.onnx")):
            src_dir = run_dir
        elif pol_dir.is_dir() and list(pol_dir.glob("*.onnx")):
            src_dir = pol_dir
        if src_dir is None:
            raise FileNotFoundError(f"未找到可导出的 ONNX 策略目录: {clean_id}")

        meta_path = src_dir / "policy_meta.json"
        if not meta_path.is_file():
            alt_meta = src_dir / "meta.json"
            meta_path = alt_meta if alt_meta.is_file() else meta_path
        if not meta_path.is_file():
            raise FileNotFoundError(f"目录缺少 policy_meta.json: {clean_id}")

        meta = _read_json_safe(meta_path)
        if not isinstance(meta, dict):
            raise ValueError(f"policy_meta.json 无效: {clean_id}")

        with tempfile.TemporaryDirectory(prefix="sim2real_bundle_") as tmp_dir:
            bundle_res = export_sim2real_bundle(
                clean_id,
                target_sdk=target_sdk,
                exports_dir=Path(tmp_dir),
                rl_outputs_dir=self.outputs_dir,
                policies_dir=self.policies_dir,
            )
            base_zip_path = Path(bundle_res["path"])
            readiness = bundle_res.get("readiness") or {}
            policy_name = str(meta.get("name") or readiness.get("policy_name") or clean_id)
            obs_dim = int(meta.get("obs_dim") or readiness.get("obs_dim") or 0)
            act_dim = int(meta.get("action_dim") or readiness.get("action_dim") or 0)
            ctrl_hz = float(meta.get("control_hz") or readiness.get("control_hz") or 50.0)
            act_mode = str(meta.get("action_mode") or "default_offset")
            obs_adapter = str(meta.get("obs_adapter") or "unitree_rl_gym")
            verdict = str(readiness.get("verdict") or "unknown")
            score = readiness.get("score")
            grade = readiness.get("grade")

            deploy_wrapper = f'''#!/usr/bin/env python3
"""Unified Sim2Real Runner Entrypoint for {clean_id}.

Delegates directly to the verified ``sim2real_runner.py`` (full observation
frame-stacking, ONNX SHA-256 checksum verification, and SafetyGuard watchdog).

Usage:
    python deploy_example.py --self-test
    python sim2real_runner.py --self-test --steps 20
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import sim2real_runner  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        args = ["--self-test"]
    return int(sim2real_runner.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
'''

            readme = (
                f"# {policy_name} (`{clean_id}`)\n\n"
                f"Verified Sim2Real ONNX deployment bundle exported from MujoLab.\n\n"
                f"## Readiness Gate Summary\n"
                f"- **Verdict**: `{verdict}` (Score: `{score}/100`, Grade: `{grade}`)\n"
                f"- **Model**: `{meta.get('model_id', 'robotera_l7')}`\n"
                f"- **Observation dim**: `{obs_dim}` (`obs_adapter={obs_adapter}`)\n"
                f"- **Action dim**: `{act_dim}` (`action_mode={act_mode}`, `action_scale={meta.get('action_scale', 0.25)}`)\n"
                f"- **Control rate**: `{ctrl_hz:.0f} Hz`\n\n"
                f"## Included Artifacts\n"
                f"- `policy.onnx` — Exported actor policy (SHA-256 verified in `deploy_manifest.json`)\n"
                f"- `deploy_manifest.json` — Full control contract, PD gains, safety envelope & MuJoCo physics fingerprint\n"
                f"- `joint_mapping.yaml` — Joint index, default pose, PD gains & per-joint torque caps\n"
                f"- `sim2real_runner.py` — Standalone controller with frame-stacking & `SafetyGuard` watchdog\n"
                f"- `VERIFICATION_REPORT.md` — 7-gate Sim2Real verification report & gantry checklist\n"
                f"- `deploy_example.py` — Convenience wrapper forwarding to `sim2real_runner.py`\n\n"
                f"## Quick Verification (No Hardware Needed)\n"
                f"```bash\n"
                f"pip install onnxruntime numpy\n"
                f"python sim2real_runner.py --self-test\n"
                f"```\n"
            )

            buf = io.BytesIO()
            with zipfile.ZipFile(base_zip_path, "r") as src_zf, zipfile.ZipFile(
                buf, "w", compression=zipfile.ZIP_DEFLATED
            ) as dst_zf:
                copied: set[str] = set()
                for info in src_zf.infolist():
                    dst_zf.writestr(info.filename, src_zf.read(info.filename))
                    copied.add(info.filename)

                if "policy_meta.json" not in copied:
                    dst_zf.write(meta_path, arcname="policy_meta.json")
                    copied.add("policy_meta.json")

                ref_name = str(meta.get("ref_motion_file") or "ref_motion.npz").strip()
                if (
                    ref_name
                    and ref_name not in copied
                    and "/" not in ref_name
                    and "\\" not in ref_name
                    and ".." not in ref_name
                ):
                    cands = [src_dir / ref_name, pol_dir / ref_name, run_dir / ref_name]
                    if int(meta.get("action_dim") or 0) == 29 or "shanshen" in clean_id.lower():
                        cands.append(self.rl_dir / "assets" / "shanshenbu_ref.npz")
                    for cand in cands:
                        if cand.is_file():
                            dst_zf.write(cand, arcname=ref_name)
                            copied.add(ref_name)
                            break

                for opt_name in ("sim2sim_eval.json", "stress_test.json", "metrics_history.json"):
                    if opt_name in copied:
                        continue
                    for cand in (run_dir / opt_name, src_dir / opt_name):
                        if cand.is_file():
                            dst_zf.write(cand, arcname=opt_name)
                            copied.add(opt_name)
                            break

                dst_zf.writestr("deploy_example.py", deploy_wrapper)
                dst_zf.writestr("README.md", readme)

        return f"{clean_id}_deploy_bundle.zip", buf.getvalue()

    export_deployment_bundle = export_deploy_bundle

    def compare_runs(self, run_ids: list[str]) -> dict[str, Any]:
        """Compare 2–4 RL runs side-by-side: RewardConfig diffs + training / Sim2Sim / stress / Sim2Real metrics."""
        from studio.rl.sim2real import evaluate_sim2real_readiness, locate_policy_run

        if not isinstance(run_ids, (list, tuple)):
            raise ValueError("run_ids 必须是包含 2~4 个运行 ID 的列表")

        clean_ids: list[str] = []
        for raw in run_ids:
            cid = self._validate_ident(str(raw), "run_id")
            if cid not in clean_ids:
                clean_ids.append(cid)
        if len(clean_ids) < 2 or len(clean_ids) > 4:
            raise ValueError(f"run_ids 需要 2~4 个不重复的运行 ID（当前 {len(clean_ids)} 个）")

        entries: list[dict[str, Any]] = []
        for cid in clean_ids:
            _, primary_dir, artifacts = locate_policy_run(
                cid,
                rl_outputs_dir=self.outputs_dir,
                policies_dir=self.policies_dir,
            )
            meta = _read_json_safe(artifacts["meta"]) if artifacts["meta"] else None
            meta_dict = dict(meta) if isinstance(meta, dict) else {}
            metrics_hist = _sanitize_metrics_history(_read_json_safe(artifacts["metrics_history"])) if artifacts["metrics_history"] else None
            eval_data = _read_json_safe(artifacts["sim2sim_eval"]) if artifacts["sim2sim_eval"] else None
            eval_dict = eval_data if isinstance(eval_data, dict) else {}
            stress_data = _read_json_safe(artifacts["stress_test"]) if artifacts["stress_test"] else None
            stress_dict = stress_data if isinstance(stress_data, dict) else {}

            # Merge reward_config from reward_config.json + policy_meta.json + metrics_history.json
            reward_cfg: dict[str, Any] = {}
            if isinstance(metrics_hist, dict) and isinstance(metrics_hist.get("reward_config"), dict):
                reward_cfg.update(metrics_hist["reward_config"])
            if isinstance(meta_dict.get("reward_config"), dict):
                reward_cfg.update(meta_dict["reward_config"])
            rc_file = primary_dir / "reward_config.json"
            if rc_file.is_file():
                rc_disk = _read_json_safe(rc_file)
                if isinstance(rc_disk, dict):
                    reward_cfg.update(rc_disk)

            history_list = metrics_hist.get("history") if isinstance(metrics_hist, dict) and isinstance(metrics_hist.get("history"), list) else []
            final_m = meta_dict.get("final_metrics")
            if isinstance(final_m, dict):
                final_m = _sanitize_metric_row(final_m)
            elif history_list and isinstance(history_list[-1], dict):
                final_m = history_list[-1]
            else:
                final_m = {}

            readiness = evaluate_sim2real_readiness(
                cid,
                rl_outputs_dir=self.outputs_dir,
                policies_dir=self.policies_dir,
            )
            unp = eval_dict.get("unperturbed") if isinstance(eval_dict.get("unperturbed"), dict) else {}
            fidelity = eval_dict.get("motion_fidelity") if isinstance(eval_dict.get("motion_fidelity"), dict) else {}
            policy_id = str(meta_dict.get("policy_id") or eval_dict.get("policy_id") or cid)
            task = _infer_task(cid, policy_id, meta_dict, metrics_hist)

            failed_stress = [
                str(sc.get("id") or sc.get("label") or "unknown")
                for sc in (stress_dict.get("scenarios") or [])
                if isinstance(sc, dict) and not bool(sc.get("passed", False))
            ]

            entries.append(
                {
                    "run_id": cid,
                    "policy_id": policy_id,
                    "name": str(meta_dict.get("name") or _TASK_DEFAULT_LABELS.get(task, cid)),
                    "model_id": str(meta_dict.get("model_id") or eval_dict.get("model_id") or "robotera_l7"),
                    "task": task,
                    "training": {
                        "iterations": meta_dict.get("train_iterations") or (len(history_list) if history_list else None),
                        "total_steps": meta_dict.get("train_total_steps") or final_m.get("env_steps"),
                        "elapsed_sec": meta_dict.get("train_elapsed_sec"),
                        "final_step_reward": final_m.get("step_reward"),
                        "final_ep_len": final_m.get("ep_len"),
                        "final_tilt_deg": final_m.get("tilt_deg"),
                        "final_vel_err": final_m.get("vel_err"),
                        "final_torque_rms": final_m.get("torque_rms"),
                        "final_slip_mps": final_m.get("slip_mps"),
                    },
                    "sim2sim": {
                        "present": bool(eval_dict),
                        "survived_sec": unp.get("survived_sec"),
                        "target_sec": unp.get("target_sec"),
                        "survived_full": unp.get("survived_full"),
                        "fell": unp.get("fell"),
                        "mean_tilt_deg": unp.get("mean_tilt_deg"),
                        "max_tilt_deg": unp.get("max_tilt_deg"),
                        "mean_vel_err_mps": unp.get("mean_vel_err_mps"),
                        "mean_torque_rms_nm": unp.get("mean_torque_rms_nm"),
                        "max_survived_push_n": eval_dict.get("max_survived_push_n"),
                        "motion_fidelity_verdict": fidelity.get("pass_verdict"),
                        "lower_span_ratio_pct": fidelity.get("lower_span_ratio_pct"),
                        "foot_lift_ratio_pct": fidelity.get("foot_lift_ratio_pct"),
                    },
                    "stress": {
                        "present": bool(stress_dict),
                        "passed_count": stress_dict.get("passed_count"),
                        "total_count": stress_dict.get("total_count"),
                        "readiness_score": stress_dict.get("readiness_score"),
                        "verdict": stress_dict.get("verdict"),
                        "failed_scenarios": failed_stress,
                    },
                    "sim2real": {
                        "score": readiness["score"],
                        "grade": readiness["grade"],
                        "verdict": readiness["verdict"],
                        "ready": readiness["ready"],
                        "pass_count": readiness["summary"]["pass_count"],
                        "warn_count": readiness["summary"]["warn_count"],
                        "fail_count": readiness["summary"]["fail_count"],
                    },
                    "reward_config": reward_cfg,
                }
            )

        # Compute RewardConfig diffs (changed_weights)
        all_rc_keys = sorted({k for e in entries for k in (e["reward_config"] or {}).keys()})
        changed_weights: list[dict[str, Any]] = []
        for key in all_rc_keys:
            vals_by_run = {e["run_id"]: e["reward_config"].get(key) for e in entries}
            vals = list(vals_by_run.values())
            first = vals[0]
            all_equal = True
            for v in vals[1:]:
                if (
                    isinstance(first, (int, float))
                    and isinstance(v, (int, float))
                    and not isinstance(first, bool)
                    and not isinstance(v, bool)
                ):
                    if abs(float(first) - float(v)) > 1e-9:
                        all_equal = False
                        break
                elif first != v:
                    all_equal = False
                    break
            if not all_equal:
                last = vals[-1]
                delta = (
                    round(float(last) - float(first), 6)
                    if (
                        isinstance(first, (int, float))
                        and isinstance(last, (int, float))
                        and not isinstance(first, bool)
                        and not isinstance(last, bool)
                    )
                    else None
                )
                changed_weights.append(
                    {
                        "key": key,
                        "values": vals_by_run,
                        "delta_last_vs_first": delta,
                    }
                )

        metric_comparison = {
            "sim2real_score": {e["run_id"]: e["sim2real"]["score"] for e in entries},
            "sim2real_verdict": {e["run_id"]: e["sim2real"]["verdict"] for e in entries},
            "sim2real_ready": {e["run_id"]: e["sim2real"]["ready"] for e in entries},
            "survived_sec": {e["run_id"]: e["sim2sim"]["survived_sec"] for e in entries},
            "max_tilt_deg": {e["run_id"]: e["sim2sim"]["max_tilt_deg"] for e in entries},
            "mean_vel_err_mps": {e["run_id"]: e["sim2sim"]["mean_vel_err_mps"] for e in entries},
            "mean_torque_rms_nm": {e["run_id"]: e["sim2sim"]["mean_torque_rms_nm"] for e in entries},
            "max_survived_push_n": {e["run_id"]: e["sim2sim"]["max_survived_push_n"] for e in entries},
            "stress_passed": {
                e["run_id"]: (
                    f"{e['stress']['passed_count']}/{e['stress']['total_count']}"
                    if e["stress"]["present"]
                    else None
                )
                for e in entries
            },
            "train_steps": {e["run_id"]: e["training"]["total_steps"] for e in entries},
            "final_step_reward": {e["run_id"]: e["training"]["final_step_reward"] for e in entries},
        }

        best_entry = max(
            entries,
            key=lambda e: (
                int(bool(e["sim2real"]["ready"])),
                float(e["sim2real"]["score"]),
                float(e["sim2sim"]["max_survived_push_n"] or 0.0),
            ),
        )

        return {
            "ok": True,
            "run_ids": clean_ids,
            "count": len(entries),
            "runs": entries,
            "changed_weights": changed_weights,
            "changed_weight_keys": [w["key"] for w in changed_weights],
            "metric_comparison": metric_comparison,
            "best_run_id": best_entry["run_id"],
        }

    # ------------------------------------------------------------------
    # Open-source integration contract & aggregated overview
    # ------------------------------------------------------------------
    def get_contract_info(self) -> dict[str, Any]:
        """Return the open-source ONNX policy, RL training, and CLI integration specification."""
        from rl_lab.config import (
            ACTION_DIM,
            ACTION_SCALE,
            ANG_VEL_SCALE,
            CLIP_ACTIONS,
            CLIP_OBS,
            CMD_SCALE,
            CONTROL_HZ,
            CYCLE_TIME,
            DECIMATION,
            DOF_POS_SCALE,
            DOF_VEL_SCALE,
            FRAME_STACK,
            L7_DEFAULT_DOF_POS,
            L7_KDS,
            L7_KPS,
            L7_LOWER_JOINTS,
            OBS_DIM,
            SIM_DT,
            SINGLE_OBS_DIM,
            TAU_LIMIT,
        )

        minimal_policy_meta = {
            "policy_id": "my_custom_l7_policy",
            "name": "Custom L7 Locomotion Policy",
            "model_id": "robotera_l7",
            "obs_adapter": "unitree_rl_gym",
            "obs_dim": OBS_DIM,
            "single_obs_dim": SINGLE_OBS_DIM,
            "frame_stack": FRAME_STACK,
            "action_dim": ACTION_DIM,
            "control_hz": CONTROL_HZ,
            "sim_dt": SIM_DT,
            "decimation": DECIMATION,
            "cycle_time": CYCLE_TIME,
            "action_scale": ACTION_SCALE,
            "ang_vel_scale": ANG_VEL_SCALE,
            "dof_pos_scale": DOF_POS_SCALE,
            "dof_vel_scale": DOF_VEL_SCALE,
            "cmd_scale": list(CMD_SCALE),
            "clip_obs": CLIP_OBS,
            "clip_actions": CLIP_ACTIONS,
            "tau_limit": TAU_LIMIT,
            "joint_names": list(L7_LOWER_JOINTS),
            "default_dof_pos": list(L7_DEFAULT_DOF_POS),
            "kps": list(L7_KPS),
            "kds": list(L7_KDS),
            "cmd_default": [0.4, 0.0, 0.0],
            "base_body": "pelvis",
            "left_foot_body": "left_ankle_roll_link",
            "right_foot_body": "right_ankle_roll_link",
        }

        return {
            "ok": True,
            "version": "1.0",
            "supported_tasks": list(VALID_TASKS),
            "supported_frameworks": list(VALID_RL_FRAMEWORKS),
            "supported_gpus": list(VALID_GPUS),
            "onnx_io": {
                "input_name": "obs",
                "input_shape": ["batch", "obs_dim"],
                "input_dtype": "float32",
                "output_name": "action",
                "output_shape": ["batch", "action_dim"],
                "output_dtype": "float32",
                "optional_recurrent_inputs": ["h_in", "c_in"],
                "normalization": "Bake observation RunningMeanStd directly into the ONNX graph.",
                "pd_control_law": "tau = clip((action * action_scale + default_dof_pos - q) * kps - dq * kds, -tau_limit, tau_limit)",
            },
            "obs_adapters": {
                "unitree_rl_gym": {
                    "description": "Default layout for rl_lab MJX PPO, unitree_rl_gym, and legged_gym policies.",
                    "single_obs_formula": "11 + 3 * action_dim (47 for 12-DoF lower body; 98 for 29-DoF whole body)",
                    "layout": [
                        {"field": "base_ang_vel", "dim": 3, "scale": "ang_vel_scale (0.25)"},
                        {"field": "projected_gravity", "dim": 3, "scale": "1.0"},
                        {"field": "cmd_vel [vx, vy, yaw_rate]", "dim": 3, "scale": "cmd_scale ([2.0, 2.0, 1.0])"},
                        {"field": "q - default_dof_pos", "dim": "action_dim", "scale": "dof_pos_scale (1.0)"},
                        {"field": "dq", "dim": "action_dim", "scale": "dof_vel_scale (0.05)"},
                        {"field": "last_action", "dim": "action_dim", "scale": "1.0"},
                        {"field": "phase [sin(2*pi*t/T), cos(2*pi*t/T)]", "dim": 2, "scale": "1.0"},
                    ],
                },
                "mimic_tracking": {
                    "description": "BeyondMimic goal-conditioned whole-body motion tracking layout (29-DoF L7).",
                    "action_mode": "residual_ref (target_q = ref_q[k+1] + action * action_scale) or default_offset",
                    "single_obs_formula": "18 + 5 * action_dim (163 for 29-DoF whole body, frame_stack=1)",
                    "layout": [
                        {"field": "base_ang_vel", "dim": 3, "scale": "ang_vel_scale (0.25)"},
                        {"field": "projected_gravity", "dim": 3, "scale": "1.0"},
                        {"field": "q - default_dof_pos", "dim": "action_dim", "scale": "dof_pos_scale (1.0)"},
                        {"field": "dq", "dim": "action_dim", "scale": "dof_vel_scale (0.05)"},
                        {"field": "last_action", "dim": "action_dim", "scale": "1.0"},
                        {"field": "ref_q[k] - q (current tracking error)", "dim": "action_dim", "scale": "1.0"},
                        {"field": "ref_q[k + lookahead] - q (5-step lookahead)", "dim": "action_dim", "scale": "1.0"},
                        {"field": "ref_v_heading [vf, vl, vz]", "dim": 3, "scale": "1.0"},
                        {"field": "ref_pelvis_z[k] - pelvis_z", "dim": 1, "scale": "1.0"},
                        {"field": "ref_lfoot_rel[k] / ref_rfoot_rel[k]", "dim": 6, "scale": "1.0"},
                        {"field": "phase [sin(2*pi*t/T), cos(2*pi*t/T)]", "dim": 2, "scale": "1.0"},
                    ],
                },
                "humanoid_gym": {
                    "description": "Layout compatible with RobotEra humanoid-gym (e.g. XBot-L).",
                    "single_obs_formula": "11 + 3 * action_dim (47 for 12-DoF, stacked across frame_stack steps)",
                    "layout": [
                        {"field": "phase [sin(2*pi*t/T), cos(2*pi*t/T)]", "dim": 2, "scale": "1.0"},
                        {"field": "cmd_vel [vx, vy, yaw_rate]", "dim": 3, "scale": "cmd_scale ([2.0, 2.0, 1.0])"},
                        {"field": "q - default_dof_pos", "dim": "action_dim", "scale": "dof_pos_scale (1.0)"},
                        {"field": "dq", "dim": "action_dim", "scale": "dof_vel_scale (0.05)"},
                        {"field": "last_action", "dim": "action_dim", "scale": "1.0"},
                        {"field": "base_ang_vel", "dim": 3, "scale": "ang_vel_scale (1.0)"},
                        {"field": "base_euler_rpy", "dim": 3, "scale": "1.0"},
                    ],
                },
            },
            "minimal_policy_meta": minimal_policy_meta,
            "api_examples": {
                "upload_policy": {
                    "method": "POST",
                    "endpoint": "/api/policy/upload",
                    "content_type": "multipart/form-data",
                    "fields": {
                        "onnx_file": "Trained actor ONNX file (.onnx)",
                        "meta_file": "Optional policy_meta.json (persists to policies/<policy_id>/ by default)",
                        "persist": "Optional boolean form field (defaults to true when meta_file is provided)",
                    },
                    "curl": (
                        "curl -X POST http://127.0.0.1:8765/api/policy/upload "
                        "-F 'onnx_file=@policy.onnx' "
                        "-F 'meta_file=@policy_meta.json'"
                    ),
                },
                "start_training": {
                    "method": "POST",
                    "endpoint": "/api/rl/train/start",
                    "content_type": "application/json",
                    "payload": {
                        "task": "stand",
                        "gpu": "L4",
                        "iterations": 120,
                        "num_envs": 2048,
                        "policy_id": "l7_stand_custom",
                        "keep_session": True,
                        "install_policy": True,
                        "reward_overrides": {"w_upright": 3.5, "push_force_max_n": 130.0},
                    },
                    "curl": (
                        "curl -X POST http://127.0.0.1:8765/api/rl/train/start "
                        "-H 'Content-Type: application/json' "
                        "-d '{\"task\":\"stand\",\"gpu\":\"L4\",\"iterations\":120,\"policy_id\":\"l7_stand_custom\"}'"
                    ),
                },
                "eval_run": {
                    "method": "POST",
                    "endpoint": "/api/rl/eval/{run_id}",
                    "payload": {"vx": 0.0, "vy": 0.0, "yaw_rate": 0.0, "duration_sec": 5.0, "export_mp4": False},
                },
                "install_run": {
                    "method": "POST",
                    "endpoint": "/api/rl/install/{run_id}",
                    "payload": {"policy_id": "l7_stand_v1"},
                },
            },
            "cli_commands": {
                "build_mjx_xml": "./.venv/bin/python rl_lab/build_l7_mjx_xml.py",
                "train_colab_stand": "./.venv/bin/python rl_lab/colab_launcher.py --gpu L4 --task stand --iterations 120 --install-policy",
                "train_colab_walk": "./.venv/bin/python rl_lab/colab_launcher.py --gpu L4 --task walk --iterations 300 --install-policy",
                "train_colab_shanshenbu": "./.venv/bin/python rl_lab/colab_launcher.py --gpu L4 --task shanshenbu --iterations 240 --install-policy",
                "eval_locomotion": "./.venv/bin/python rl_lab/eval_local.py rl_lab/outputs/l7_stand_v1 --duration 5.0",
                "eval_shanshenbu": "./.venv/bin/python rl_lab/eval_shanshenbu.py rl_lab/outputs/l7_shanshenbu_v1 --no-mp4",
                "nl_plan": "./.venv/bin/python rl_lab/eureka_coach.py '训练一个抗推更稳的站立策略'",
            },
        }

    def _probe_colab_nonblocking(self) -> dict[str, Any]:
        """Return cached Colab status immediately and refresh stale cache in a background thread."""
        now_mono = time.monotonic()
        with self._lock:
            cached = self._colab_cache
            fresh = cached is not None and (now_mono - self._colab_cache_at) < self.COLAB_CACHE_TTL_SEC
            probing = getattr(self, "_colab_probing", False)
            if fresh and cached is not None:
                out = dict(cached)
                out["sessions"] = [dict(s) for s in out.get("sessions", [])]
                out["cached"] = True
                return out
            if not probing:
                self._colab_probing = True

                def _bg() -> None:
                    try:
                        self.probe_colab(force=True)
                    finally:
                        with self._lock:
                            self._colab_probing = False

                threading.Thread(target=_bg, name="rl-colab-probe", daemon=True).start()
            if cached is not None:
                out = dict(cached)
                out["sessions"] = [dict(s) for s in out.get("sessions", [])]
                out["cached"] = True
                return out

        colab_bin = find_colab_bin()
        return {
            "installed": bool(colab_bin),
            "available": bool(colab_bin),
            "cli_path": colab_bin or "",
            "balance": None,
            "usage_rate": None,
            "active_assignments": 0,
            "sessions": [],
            "checked_at": time.time(),
            "cached": False,
            "error": "" if colab_bin else "未找到 colab CLI（请确认 ~/.local/bin/colab 已安装）",
        }

    def overview(self, force_colab: bool = False) -> dict[str, Any]:
        """Aggregate Colab status, active training job, local runs, ablation table, and Studio policies."""
        colab = self.probe_colab(force=True) if force_colab else self._probe_colab_nonblocking()
        runs = self.list_runs()
        active_job = self.get_active_job(include_idle=False)
        if active_job and active_job.get("status") in ("starting", "running"):
            active_run_id = str(active_job.get("run_id") or active_job.get("policy_id") or "")
            if active_run_id:
                runs = [r for r in runs if str(r.get("run_id") or "") != active_run_id]
        ablation_rows = self.build_ablation_rows(runs)
        policies = self._list_studio_policies()
        from studio.policy.runner import PolicyRunner

        legacy_preview = PolicyRunner(policies_dir=self.policies_dir).prune_legacy_policies(
            dry_run=True,
            include_training_output=True,
            outputs_dir=self.outputs_dir,
        )
        return {
            "ok": True,
            "colab": colab,
            "active_job": active_job,
            "runs": runs,
            "ablation_rows": ablation_rows,
            "policies": policies,
            "legacy_summary": {
                "legacy_count": int(legacy_preview.get("legacy_count", 0)),
                "reclaimable_bytes": int(legacy_preview.get("reclaimable_bytes", 0)),
                "reclaimable_mb": float(legacy_preview.get("reclaimable_mb", 0.0)),
                "candidates": legacy_preview.get("candidates", []),
            },
            "compute_targets": self.compute_registry.list_targets(),
            "compute_providers": self.compute_registry.list_providers(),
            "rl_frameworks": list_rl_frameworks(),
        }
