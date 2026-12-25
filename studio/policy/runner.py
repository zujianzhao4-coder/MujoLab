"""L2 true-physics Sim2Sim ONNX closed-loop policy runner (gravity = -9.81)."""

from __future__ import annotations

import base64
import json
import math
import re
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from studio.core.config import EXPORTS_DIR, LOG, POLICIES_DIR, ROOT_DIR, ensure_dir
from studio.core.registry import MODEL_BY_ID, get_model_spec
from studio.core.render import OffscreenRenderer, encode_jpeg_b64, resolve_aspect_size
from studio.core.scene_export import export_scene_manifest, export_scene_meshes_bin, extract_3d_frame
from studio.core.studio_look import StudioLookConfig, apply_model_look, compute_studio_camera
from studio.core.video_export import VideoExporter, reveal_in_finder
from studio.policy.contract import (
    PolicyContractSpec,
    build_declarative_obs,
    extract_onnx_custom_metadata,
    preset_contract_templates,
)
from studio.policy.rewind import PolicyRewindBuffer

POLICY_GRAVITY_PRESETS: dict[str, float] = {
    "earth": -9.81,
    "mars": -3.72,
    "moon": -1.62,
    "heavy": -12.0,
    "jupiter": -24.79,
}

POLICY_SURFACE_PRESETS: dict[str, float] = {
    "asphalt": 0.90,
    "rubber": 1.40,
    "wet_tile": 0.30,
    "ice": 0.08,
}

_FOOT_SOLE_LOCAL = np.array([0.0394, 0.0, -0.0680], dtype=np.float64)


def _quat_wxyz_to_euler(quat: np.ndarray) -> np.ndarray:
    """Convert MuJoCo wxyz quaternion -> [roll, pitch, yaw] in radians."""
    w, x, y, z = (float(v) for v in quat)
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(t0, t1)
    t2 = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(t2)
    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(t3, t4)
    return np.array([roll, pitch, yaw], dtype=np.float32)


def _projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Gravity unit vector [0, 0, -1] expressed in the body frame."""
    qw, qx, qy, qz = (float(v) for v in quat_wxyz)
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


def _find_meta_file(entry: Path) -> Path | None:
    for name in ("policy_meta.json", "meta.json"):
        cand = entry / name
        if cand.is_file():
            return cand
    return None


_POLICY_VERSION_RE = re.compile(r"^(.+?)[_-]v(\d+)$", re.IGNORECASE)


def parse_policy_family(policy_id: str) -> tuple[str, int | None]:
    """Parse ``l7_shanshenbu_v5`` -> ``('l7_shanshenbu', 5)``; unversioned returns ``(id, None)``."""
    raw = str(policy_id or "").strip()
    m = _POLICY_VERSION_RE.match(raw)
    if not m:
        return raw.lower(), None
    return m.group(1).lower(), int(m.group(2))


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return int(path.stat().st_size)
        except OSError:
            return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += int(f.stat().st_size)
            except OSError:
                pass
    return total


def _validate_safe_policy_id(policy_id: str) -> str:
    clean = str(policy_id or "").strip()
    if (
        not clean
        or clean.startswith(("_", "."))
        or any(tok in clean for tok in ("/", "\\", "..", "\x00"))
    ):
        raise ValueError(f"非法 policy_id: {policy_id!r}")
    return clean


@dataclass
class PolicySpec:
    policy_id: str
    name: str
    model_id: str
    onnx_path: Path
    source_repo: str = ""
    license: str = ""
    obs_dim: int = 0
    action_dim: int = 0
    control_hz: float = 50.0
    family: str = ""
    version: int | None = None
    is_legacy: bool = False
    disk_bytes: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "name": self.name,
            "model_id": self.model_id,
            "source_repo": self.source_repo,
            "license": self.license,
            "obs_dim": int(self.obs_dim),
            "action_dim": int(self.action_dim),
            "control_hz": float(self.control_hz),
            "family": self.family,
            "version": self.version,
            "is_legacy": bool(self.is_legacy),
            "disk_bytes": int(self.disk_bytes),
        }


@dataclass
class PolicyState:
    running: bool = False
    paused: bool = False
    policy_id: str | None = None
    model_id: str = "robotera_xbot_l"
    cmd_vel: dict[str, float] = field(
        default_factory=lambda: {"vx": 0.0, "vy": 0.0, "yaw_rate": 0.0}
    )
    step_count: int = 0
    sim_time: float = 0.0
    base_z: float = 0.0
    base_rpy: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    fell: bool = False
    finite: bool = True
    foot_contacts: list[bool] = field(default_factory=lambda: [False, False])
    last_push: dict[str, Any] | None = None
    v_fwd: float = 0.0
    v_lat: float = 0.0
    yaw_rate: float = 0.0
    torque_rms_nm: float = 0.0
    peak_torque_nm: float = 0.0
    torque_sat_pct: float = 0.0
    left_grf_n: float = 0.0
    right_grf_n: float = 0.0
    slip_mm_s: float = 0.0
    phase_pct: float = 0.0
    cycle_time: float = 0.7
    environment: dict[str, Any] = field(
        default_factory=lambda: {
            "gravity_preset": "earth",
            "gravity_z": -9.81,
            "surface_preset": "asphalt",
            "friction_mu": 0.9,
            "payload_kg": 0.0,
            "wind_n": 0.0,
            "wind_dir_deg": 90.0,
            "kp_scale": 1.0,
            "action_delay_steps": 0,
            "obs_noise_scale": 0.0,
        }
    )
    camera: dict[str, Any] = field(
        default_factory=lambda: {
            "mode": "tracking",
            "azimuth": 135.0,
            "elevation": -14.0,
            "distance_scale": 2.05,
            "pan": [0.0, 0.0],
        }
    )
    history: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "t": [],
            "base_z": [],
            "pitch": [],
            "roll": [],
            "tilt_deg": [],
            "v_fwd": [],
            "torque_rms": [],
            "grf_total": [],
            "left_contact": [],
            "right_contact": [],
        }
    )
    recording: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "running": self.running,
            "paused": self.paused,
            "policy_id": self.policy_id,
            "model_id": self.model_id,
            "cmd_vel": dict(self.cmd_vel),
            "step_count": int(self.step_count),
            "sim_time": round(float(self.sim_time), 4),
            "base_z": round(float(self.base_z), 4),
            "base_rpy": [round(float(v), 4) for v in self.base_rpy],
            "fell": bool(self.fell),
            "finite": bool(self.finite),
            "foot_contacts": list(self.foot_contacts),
            "last_push": self.last_push,
            "v_fwd": round(float(self.v_fwd), 3),
            "v_lat": round(float(self.v_lat), 3),
            "yaw_rate": round(float(self.yaw_rate), 3),
            "torque_rms_nm": round(float(self.torque_rms_nm), 2),
            "peak_torque_nm": round(float(self.peak_torque_nm), 2),
            "torque_sat_pct": round(float(self.torque_sat_pct), 1),
            "left_grf_n": round(float(self.left_grf_n), 1),
            "right_grf_n": round(float(self.right_grf_n), 1),
            "slip_mm_s": round(float(self.slip_mm_s), 1),
            "phase_pct": round(float(self.phase_pct), 1),
            "cycle_time": round(float(self.cycle_time), 3),
            "environment": dict(self.environment),
            "camera": {
                "mode": str(self.camera.get("mode", "tracking")),
                "azimuth": round(float(self.camera.get("azimuth", 135.0)), 2),
                "elevation": round(float(self.camera.get("elevation", -14.0)), 2),
                "distance_scale": round(float(self.camera.get("distance_scale", 2.05)), 3),
                "pan": [round(float(v), 3) for v in (self.camera.get("pan") or [0.0, 0.0])[:2]],
            },
            "history": {k: list(v) for k, v in self.history.items()},
            "recording": bool(self.recording),
        }


class PolicyRunner:
    """True-gravity (``-9.81``) Sim2Sim ONNX closed-loop policy runner."""

    MAX_HISTORY = 300

    def __init__(
        self,
        policies_dir: Path | None = None,
        look: StudioLookConfig | None = None,
    ) -> None:
        self.lock = threading.RLock()
        self._export_lock = threading.Lock()
        self.policies_dir = Path(policies_dir) if policies_dir else POLICIES_DIR
        self.look = look if look is not None else StudioLookConfig()
        self._state = PolicyState()
        self._meta: dict[str, Any] = {}
        self._session: Any = None
        self._model: Any = None
        self._data: Any = None
        self._base_body_id: int = 1
        self._payload_body_id: int = 1
        self._base_payload_mass: float = 0.0
        self._floor_geom_ids: list[int] = []
        self._left_foot_bid: int = -1
        self._right_foot_bid: int = -1
        self._prev_lfoot_xy: np.ndarray | None = None
        self._prev_rfoot_xy: np.ndarray | None = None
        self._left_foot_bodies: set[int] = set()
        self._right_foot_bodies: set[int] = set()
        self._action_queue: deque[np.ndarray] = deque()
        self._rng = np.random.default_rng(42)
        self._env: dict[str, Any] = {
            "gravity_preset": "earth",
            "gravity_z": -9.81,
            "surface_preset": "asphalt",
            "friction_mu": 0.90,
            "payload_kg": 0.0,
            "wind_n": 0.0,
            "wind_dir_deg": 90.0,
            "kp_scale": 1.0,
            "action_delay_steps": 0,
            "obs_noise_scale": 0.0,
        }
        self._cam: dict[str, Any] = {
            "mode": "tracking",
            "azimuth": 135.0,
            "elevation": -14.0,
            "distance_scale": 2.05,
            "pan": [0.0, 0.0],
        }
        self._qpos_idx: np.ndarray = np.zeros(0, dtype=int)
        self._dof_idx: np.ndarray = np.zeros(0, dtype=int)
        self._act_idx: np.ndarray = np.zeros(0, dtype=int)
        self._upper_act_idx: np.ndarray = np.zeros(0, dtype=int)
        self._upper_qpos_idx: np.ndarray = np.zeros(0, dtype=int)
        self._upper_dof_idx: np.ndarray = np.zeros(0, dtype=int)
        self._upper_default: np.ndarray = np.zeros(0, dtype=np.float64)
        self._upper_act_position_mode: np.ndarray = np.zeros(0, dtype=bool)
        self._act_position_mode: np.ndarray = np.zeros(0, dtype=bool)
        self._default_dof: np.ndarray = np.zeros(0, dtype=np.float64)
        self._kps: np.ndarray = np.zeros(0, dtype=np.float64)
        self._kds: np.ndarray = np.zeros(0, dtype=np.float64)
        self._tau_limit: float = 200.0
        self._action: np.ndarray = np.zeros(0, dtype=np.float32)
        self._target_q: np.ndarray = np.zeros(0, dtype=np.float64)
        self._hist_obs: list[np.ndarray] = []
        self._ref_motion: dict[str, np.ndarray] | None = None
        self._lstm_h: np.ndarray | None = None
        self._lstm_c: np.ndarray | None = None
        self._push_vec: np.ndarray = np.zeros(3, dtype=np.float64)
        self._push_remaining: float = 0.0
        self._substep_count: int = 0
        self._decimation: int = 10
        self._scene_epoch: int = 1
        self._ghost_data: Any = None
        self._spawn_yaw0: float = 0.0
        self._spawn_xy0: np.ndarray = np.zeros(2, dtype=np.float64)
        self._ori_sensor_id: int = -1
        self._gyro_sensor_id: int = -1
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._gl_pool: ThreadPoolExecutor | None = None
        self._gl_renderer: OffscreenRenderer | None = None
        self._gl_model_key: int | None = None
        self._tracking_lookat: np.ndarray | None = None
        self._onnx_path: Path | None = None
        self._contract_spec: PolicyContractSpec | None = None
        self._last_obs: np.ndarray = np.zeros(0, dtype=np.float32)
        self._last_obs_labels: list[str] = []
        self._rewind = PolicyRewindBuffer(max_steps=600)
        self._last_frame_b64: str = ""

    # ------------------------------------------------------------------
    # policy discovery & loading
    # ------------------------------------------------------------------
    def list_policies(self) -> list[dict[str, Any]]:
        root = self.policies_dir
        if not root.exists():
            return []
        specs: list[PolicySpec] = []
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            meta_file = _find_meta_file(entry)
            onnx_files = sorted(entry.glob("*.onnx"))
            if meta_file is None or not onnx_files:
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            pid = str(meta.get("policy_id") or entry.name)
            family, ver = parse_policy_family(pid)
            specs.append(
                PolicySpec(
                    policy_id=pid,
                    name=str(meta.get("name") or entry.name),
                    model_id=str(meta.get("model_id") or "robotera_xbot_l"),
                    onnx_path=onnx_files[0],
                    source_repo=str(meta.get("source_repo") or ""),
                    license=str(meta.get("license") or ""),
                    obs_dim=int(meta.get("obs_dim") or 0),
                    action_dim=int(meta.get("action_dim") or 0),
                    control_hz=float(meta.get("control_hz") or 50.0),
                    family=family,
                    version=ver,
                    disk_bytes=_dir_size_bytes(entry),
                )
            )
        max_ver_by_family: dict[str, int] = {}
        for s in specs:
            if s.version is not None:
                prev = max_ver_by_family.get(s.family, -1)
                if s.version > prev:
                    max_ver_by_family[s.family] = s.version
        for s in specs:
            if s.version is not None and s.version < max_ver_by_family.get(s.family, s.version):
                s.is_legacy = True
        return [s.as_dict() for s in specs]

    def _resolve_outputs_dir(self, outputs_dir: Path | None = None) -> Path | None:
        if outputs_dir is not None:
            return Path(outputs_dir)
        if self.policies_dir.resolve() == POLICIES_DIR.resolve():
            return ROOT_DIR / "rl_lab" / "outputs"
        return None

    def unload(self) -> None:
        with self.lock:
            self._state.running = False
            self._state.paused = False
        self._stop_loop()
        with self.lock:
            self._session = None
            self._meta = {}
            self._ref_motion = None
            self._state.policy_id = None
            self._state.running = False
            self._state.paused = False

    def delete_policy(
        self,
        policy_id: str,
        *,
        include_training_output: bool = True,
        outputs_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Safely delete a local policy (and optionally its ``rl_lab/outputs`` run directory)."""
        clean_id = _validate_safe_policy_id(policy_id)
        with self.lock:
            is_loaded = self._state.policy_id == clean_id
        if is_loaded:
            self.unload()

        targets: list[Path] = []
        pol_base = self.policies_dir.resolve()
        pol_dir = (self.policies_dir / clean_id).resolve()
        if pol_dir.parent != pol_base:
            raise ValueError(f"非法路径: {clean_id}")
        if pol_dir.is_dir():
            targets.append(pol_dir)

        out_root = self._resolve_outputs_dir(outputs_dir) if include_training_output else None
        if out_root is not None and out_root.is_dir():
            out_base = out_root.resolve()
            out_dir = (out_root / clean_id).resolve()
            if out_dir.parent == out_base and out_dir.is_dir():
                targets.append(out_dir)

        if not targets:
            raise FileNotFoundError(f"未找到可删除的策略或训练目录: {clean_id}")

        freed_bytes = 0
        removed_paths: list[str] = []
        for path in targets:
            freed_bytes += _dir_size_bytes(path)
            shutil.rmtree(path)
            try:
                removed_paths.append(str(path.relative_to(ROOT_DIR)))
            except ValueError:
                removed_paths.append(str(path))

        remaining = self.list_policies()
        return {
            "ok": True,
            "policy_id": clean_id,
            "unloaded_active": is_loaded,
            "removed_paths": removed_paths,
            "freed_bytes": freed_bytes,
            "freed_mb": round(freed_bytes / (1024 * 1024), 2),
            "remaining_count": len(remaining),
            "policies": remaining,
        }

    def prune_legacy_policies(
        self,
        *,
        dry_run: bool = False,
        include_training_output: bool = True,
        outputs_dir: Path | None = None,
        keep_per_family: int = 1,
        protected_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Identify or remove superseded ``*_vN`` policy versions across ``policies/`` and ``rl_lab/outputs/``."""
        keep_n = max(1, int(keep_per_family))
        protected = {str(p).strip() for p in (protected_ids or set()) if str(p).strip()}
        protected.add("baseline_pure_pd")

        out_root = self._resolve_outputs_dir(outputs_dir) if include_training_output else None
        # Collect all versioned IDs and their directories
        entries_by_id: dict[str, list[Path]] = {}
        active_training_ids: set[str] = set()

        if self.policies_dir.is_dir():
            for entry in sorted(self.policies_dir.iterdir()):
                if not entry.is_dir() or entry.name.startswith(("_", ".")):
                    continue
                if any(entry.glob("*.onnx")) or _find_meta_file(entry) is not None:
                    entries_by_id.setdefault(entry.name, []).append(entry)

        if out_root is not None and out_root.is_dir():
            for entry in sorted(out_root.iterdir()):
                if not entry.is_dir() or entry.name.startswith(("_", ".")):
                    continue
                live_file = entry / "live_status.json"
                if live_file.is_file():
                    try:
                        live_obj = json.loads(live_file.read_text(encoding="utf-8"))
                        if str(live_obj.get("status") or "").lower() in ("starting", "running"):
                            active_training_ids.add(entry.name)
                            continue
                    except Exception:
                        pass
                entries_by_id.setdefault(entry.name, []).append(entry)

        protected |= active_training_ids

        families: dict[str, list[tuple[int, str]]] = {}
        kept_ids: set[str] = set()
        for pid in sorted(entries_by_id):
            family, ver = parse_policy_family(pid)
            if ver is None or pid in protected:
                kept_ids.add(pid)
                continue
            families.setdefault(family, []).append((ver, pid))

        candidates: list[dict[str, Any]] = []
        for family, items in sorted(families.items()):
            items.sort(key=lambda t: (-t[0], t[1]))
            latest_ver = items[0][0]
            for idx, (ver, pid) in enumerate(items):
                if idx < keep_n:
                    kept_ids.add(pid)
                    continue
                paths = entries_by_id.get(pid, [])
                sz = sum(_dir_size_bytes(p) for p in paths)
                rel_paths: list[str] = []
                for p in paths:
                    try:
                        rel_paths.append(str(p.relative_to(ROOT_DIR)))
                    except ValueError:
                        rel_paths.append(str(p))
                candidates.append(
                    {
                        "policy_id": pid,
                        "family": family,
                        "version": ver,
                        "latest_version": latest_ver,
                        "paths": rel_paths,
                        "disk_bytes": sz,
                        "disk_mb": round(sz / (1024 * 1024), 2),
                    }
                )

        total_bytes = sum(int(c["disk_bytes"]) for c in candidates)
        removed: list[dict[str, Any]] = []
        if not dry_run:
            for c in candidates:
                pid = str(c["policy_id"])
                try:
                    self.delete_policy(
                        pid,
                        include_training_output=include_training_output,
                        outputs_dir=out_root,
                    )
                    removed.append(c)
                except FileNotFoundError:
                    pass

        return {
            "ok": True,
            "dry_run": bool(dry_run),
            "keep_per_family": keep_n,
            "legacy_count": len(candidates),
            "candidates": candidates,
            "removed_count": len(removed),
            "removed": removed,
            "reclaimable_bytes": total_bytes,
            "reclaimable_mb": round(total_bytes / (1024 * 1024), 2),
            "freed_bytes": sum(int(c["disk_bytes"]) for c in removed) if not dry_run else 0,
            "freed_mb": round(sum(int(c["disk_bytes"]) for c in removed) / (1024 * 1024), 2) if not dry_run else 0.0,
            "kept_policies": sorted(kept_ids),
            "policies": self.list_policies(),
        }

    def load(self, policy_id: str) -> dict[str, Any]:
        # Release self.lock while stopping background loop to avoid lock-order deadlock
        with self.lock:
            self._state.running = False
            self._state.paused = False
        self._stop_loop()
        with self.lock:
            roots = [self.policies_dir]
            if self.policies_dir.resolve() == POLICIES_DIR.resolve():
                roots.append(ROOT_DIR / "rl_lab" / "outputs")
            target_entry: Path | None = None
            meta: dict[str, Any] = {}
            onnx_path: Path | None = None
            for root in roots:
                if not root.exists():
                    continue
                for entry in sorted(root.iterdir()):
                    if not entry.is_dir() or entry.name.startswith("_"):
                        continue
                    mf = _find_meta_file(entry)
                    of = sorted(entry.glob("*.onnx"))
                    if mf is None or not of:
                        continue
                    try:
                        m = json.loads(mf.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    pid = str(m.get("policy_id") or entry.name)
                    if pid == policy_id or entry.name == policy_id:
                        target_entry = entry
                        meta = m
                        onnx_path = of[0]
                        break
                if target_entry is not None:
                    break
            if target_entry is None or onnx_path is None:
                raise FileNotFoundError(f"未找到策略: {policy_id}")
            return self._init_session_and_sim(onnx_path, meta, policy_id=policy_id)

    def load_uploaded(self, onnx_path: Path, meta_path: Path | None = None) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if meta_path is not None and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        policy_id = str(meta.get("policy_id") or onnx_path.stem)
        with self.lock:
            self._state.running = False
            self._state.paused = False
        self._stop_loop()
        with self.lock:
            return self._init_session_and_sim(onnx_path, meta, policy_id=policy_id)

    def _init_session_and_sim(
        self,
        onnx_path: Path,
        meta: dict[str, Any],
        policy_id: str,
    ) -> dict[str, Any]:
        import mujoco
        import onnxruntime as ort

        model_id = str(meta.get("model_id") or "robotera_xbot_l")
        spec = get_model_spec(model_id)
        if spec is None:
            raise KeyError(f"未知模型: {model_id}")
        if not spec.path.exists():
            raise FileNotFoundError(f"模型文件缺失: {spec.rel_path}")

        self._onnx_path = Path(onnx_path)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_shapes = {inp.name: inp.shape for inp in sess.get_inputs()}
        out_shapes = {out.name: out.shape for out in sess.get_outputs()}
        first_in = sess.get_inputs()[0]
        first_out = sess.get_outputs()[0]
        obs_dim = int(meta.get("obs_dim") or (first_in.shape[-1] if isinstance(first_in.shape[-1], int) else 47))
        action_dim = int(meta.get("action_dim") or (first_out.shape[-1] if isinstance(first_out.shape[-1], int) else 12))

        model = mujoco.MjModel.from_xml_path(str(spec.path))
        model.opt.gravity[:] = (0.0, 0.0, -9.81)
        sim_dt = float(meta.get("sim_dt") or model.opt.timestep or 0.001)
        model.opt.timestep = sim_dt
        apply_model_look(model, self.look, renderer=None)
        self._tracking_lookat = None

        self._meta = dict(meta)
        raw_contract = self._meta.get("declarative_contract")
        if isinstance(raw_contract, dict):
            self._contract_spec = PolicyContractSpec.from_dict(raw_contract)
        else:
            self._contract_spec = None
        self._meta.setdefault("obs_dim", obs_dim)
        self._meta.setdefault("action_dim", action_dim)
        self._meta.setdefault("sim_dt", sim_dt)
        self._meta.setdefault("decimation", int(round(1.0 / (float(meta.get("control_hz") or 50.0) * sim_dt))))
        self._decimation = max(1, int(self._meta.get("decimation") or 10))
        self._meta.setdefault("control_hz", 1.0 / (sim_dt * self._decimation))
        self._session = sess
        self._model = model
        self._data = mujoco.MjData(model)
        self._ghost_data = None
        self._scene_epoch += 1
        self._in_shapes = in_shapes
        self._out_shapes = out_shapes

        self._ref_motion = None
        if str(meta.get("obs_adapter") or "") == "mimic_tracking":
            ref_name = str(meta.get("ref_motion_file") or meta.get("ref_motion") or "ref_motion.npz").strip()
            if not ref_name:
                ref_name = "ref_motion.npz"
            ref_candidates = [
                onnx_path.parent / ref_name,
                POLICIES_DIR.parent / "rl_lab" / "assets" / ref_name,
                POLICIES_DIR.parent / ref_name,
                POLICIES_DIR.parent / "rl_lab" / "assets" / "shanshenbu_ref.npz",
            ]
            ref_found = next((cand for cand in ref_candidates if cand.is_file()), None)
            if ref_found is None:
                raise FileNotFoundError(f"mimic_tracking 策略缺少参考轨迹文件: {ref_name}")
            with np.load(ref_found) as ref_npz:
                ref_dict: dict[str, np.ndarray] = {
                    key: np.asarray(ref_npz[key], dtype=np.float32)
                    for key in ("q_joints", "v_heading", "pelvis_z", "lfoot_rel", "rfoot_rel")
                }
                if "qpos" in ref_npz:
                    ref_dict["qpos"] = np.asarray(ref_npz["qpos"], dtype=np.float64)
                self._ref_motion = ref_dict

        self._bind_model_indices(action_dim)
        self._reset_sim_state(policy_id=policy_id, model_id=model_id)
        return self.state()

    def _bind_model_indices(self, action_dim: int) -> None:
        import mujoco

        m = self._model
        meta = self._meta

        base_name = str(meta.get("base_body") or "")
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, base_name) if base_name else -1
        if bid < 0:
            for cand in ("base_link", "pelvis", "torso_link"):
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand)
                if bid >= 0:
                    break
        self._base_body_id = bid if bid >= 0 else (1 if m.nbody > 1 else 0)

        # Foot bodies for ground contact tracking
        self._left_foot_bodies = self._collect_foot_bodies(str(meta.get("left_foot_body") or ""), "left")
        self._right_foot_bodies = self._collect_foot_bodies(str(meta.get("right_foot_body") or ""), "right")
        l_hint = str(meta.get("left_foot_body") or "left_ankle_roll_link")
        r_hint = str(meta.get("right_foot_body") or "right_ankle_roll_link")
        self._left_foot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l_hint)
        if self._left_foot_bid < 0 and self._left_foot_bodies:
            self._left_foot_bid = sorted(self._left_foot_bodies)[0]
        self._right_foot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, r_hint)
        if self._right_foot_bid < 0 and self._right_foot_bodies:
            self._right_foot_bid = sorted(self._right_foot_bodies)[0]

        # Payload body (prefer torso/chest if present, otherwise base pelvis) and floor geoms for friction control
        pbid = -1
        for cand in ("torso_link", "waist_pitch_link", "pelvis", "base_link"):
            idx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand)
            if idx > 0:
                pbid = idx
                break
        self._payload_body_id = pbid if pbid > 0 else self._base_body_id
        self._base_payload_mass = float(m.body_mass[self._payload_body_id]) if self._payload_body_id < m.nbody else 0.0
        self._floor_geom_ids = [
            g for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) == 0 and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
        ]
        if not self._floor_geom_ids:
            self._floor_geom_ids = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0][:1]

        # Sensors (optional)
        self._ori_sensor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "orientation")
        self._gyro_sensor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "angular-velocity")

        # Map joint names -> qpos/dof/actuator indices
        joint_names = meta.get("joint_names") or []
        qpos_idx: list[int] = []
        dof_idx: list[int] = []
        act_idx: list[int] = []
        act_by_joint: dict[int, int] = {}
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                jid = int(m.actuator_trnid[a, 0])
                if jid >= 0 and jid not in act_by_joint:
                    act_by_joint[jid] = a

        if joint_names:
            for jname in joint_names:
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, str(jname))
                if jid < 0:
                    raise KeyError(f"模型 {self._state.model_id} 缺少关节: {jname}")
                qpos_idx.append(int(m.jnt_qposadr[jid]))
                dof_idx.append(int(m.jnt_dofadr[jid]))
                act_idx.append(act_by_joint.get(jid, -1))
        else:
            # Auto-collect first `action_dim` hinge/slide joints
            for j in range(m.njnt):
                if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    qpos_idx.append(int(m.jnt_qposadr[j]))
                    dof_idx.append(int(m.jnt_dofadr[j]))
                    act_idx.append(act_by_joint.get(j, -1))
                    if len(qpos_idx) >= action_dim:
                        break

        self._qpos_idx = np.asarray(qpos_idx, dtype=int)
        self._dof_idx = np.asarray(dof_idx, dtype=int)
        self._act_idx = np.asarray(act_idx, dtype=int)

        controlled_acts = set(int(a) for a in self._act_idx if a >= 0)
        upper_acts, upper_q, upper_d = [], [], []
        for a in range(m.nu):
            if a in controlled_acts:
                continue
            if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                jid = int(m.actuator_trnid[a, 0])
                if jid >= 0:
                    upper_acts.append(a)
                    upper_q.append(int(m.jnt_qposadr[jid]))
                    upper_d.append(int(m.jnt_dofadr[jid]))
        self._upper_act_idx = np.asarray(upper_acts, dtype=int)
        self._upper_qpos_idx = np.asarray(upper_q, dtype=int)
        self._upper_dof_idx = np.asarray(upper_d, dtype=int)
        self._upper_act_position_mode = np.asarray(
            [
                int(m.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
                and int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                for a in upper_acts
            ],
            dtype=bool,
        )

        pos_mode = []
        for a in self._act_idx:
            if a >= 0:
                gain_fixed = int(m.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
                bias_affine = int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                pos_mode.append(gain_fixed and bias_affine)
            else:
                pos_mode.append(False)
        self._act_position_mode = np.asarray(pos_mode, dtype=bool)

        n_act = len(self._qpos_idx)
        default_dof = meta.get("default_dof_pos") or [0.0] * n_act
        kps = meta.get("kps") or [150.0] * n_act
        kds = meta.get("kds") or [5.0] * n_act
        self._default_dof = np.asarray(default_dof[:n_act], dtype=np.float64)
        self._kps = np.asarray(kps[:n_act], dtype=np.float64)
        self._kds = np.asarray(kds[:n_act], dtype=np.float64)
        self._tau_limit = float(meta.get("tau_limit") or 200.0)

    def _collect_foot_bodies(self, hint: str, side: str) -> set[int]:
        import mujoco

        m = self._model
        out: set[int] = set()
        if hint:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hint)
            if bid >= 0:
                out.add(bid)
        for b in range(m.nbody):
            name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
            if side in name and ("ankle" in name or "foot" in name):
                out.add(b)
        return out

    def _reset_sim_state(self, policy_id: str, model_id: str) -> None:
        import mujoco

        m, d = self._model, self._data
        if m.nkey > 0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        else:
            mujoco.mj_resetData(m, d)
        if self._qpos_idx.size:
            d.qpos[self._qpos_idx] = self._default_dof
        d.qvel[:] = 0.0
        d.xfrc_applied[:, :] = 0.0
        mujoco.mj_forward(m, d)
        self._upper_default = d.qpos[self._upper_qpos_idx].copy() if self._upper_qpos_idx.size else np.zeros(0)

        n_act = int(self._meta.get("action_dim") or len(self._qpos_idx))
        single_obs = int(self._meta.get("single_obs_dim") or self._meta.get("obs_dim") or 47)
        frame_stack = int(self._meta.get("frame_stack") or 1)
        self._action = np.zeros(n_act, dtype=np.float32)
        self._target_q = self._default_dof.copy()
        self._hist_obs = [np.zeros(single_obs, dtype=np.float32) for _ in range(max(1, frame_stack))]
        self._lstm_h = None
        self._lstm_c = None
        if "h_in" in self._in_shapes and "c_in" in self._in_shapes:
            h_shape = tuple(int(x) if isinstance(x, int) else 1 for x in self._in_shapes["h_in"])
            c_shape = tuple(int(x) if isinstance(x, int) else 1 for x in self._in_shapes["c_in"])
            self._lstm_h = np.zeros(h_shape, dtype=np.float32)
            self._lstm_c = np.zeros(c_shape, dtype=np.float32)
        self._push_vec = np.zeros(3, dtype=np.float64)
        self._push_remaining = 0.0
        self._substep_count = 0
        self._action_queue = deque()
        self._rewind.clear()
        self._last_obs = np.zeros(single_obs, dtype=np.float32)
        self._last_obs_labels = []
        self._prev_lfoot_xy = None
        self._prev_rfoot_xy = None
        self._apply_environment_locked()
        if m.nq >= 2:
            self._spawn_xy0 = np.asarray(d.qpos[:2], dtype=np.float64).copy()
        else:
            self._spawn_xy0 = np.zeros(2, dtype=np.float64)
        if m.nq >= 7 and float(np.linalg.norm(d.qpos[3:7])) > 1e-6:
            self._spawn_yaw0 = float(_quat_wxyz_to_euler(d.qpos[3:7])[2])
        else:
            self._spawn_yaw0 = 0.0
        if self._left_foot_bid >= 0:
            lp = d.xpos[self._left_foot_bid] + d.xmat[self._left_foot_bid].reshape(3, 3) @ _FOOT_SOLE_LOCAL
            self._prev_lfoot_xy = lp[:2].copy()
        if self._right_foot_bid >= 0:
            rp = d.xpos[self._right_foot_bid] + d.xmat[self._right_foot_bid].reshape(3, 3) @ _FOOT_SOLE_LOCAL
            self._prev_rfoot_xy = rp[:2].copy()

        cmd_def = self._meta.get("cmd_default") or [0.4, 0.0, 0.0]
        base_z = float(d.xpos[self._base_body_id, 2])
        rpy = _quat_wxyz_to_euler(self._read_quat()).tolist()
        self._state = PolicyState(
            running=False,
            paused=False,
            policy_id=policy_id,
            model_id=model_id,
            cmd_vel={
                "vx": float(cmd_def[0]),
                "vy": float(cmd_def[1]),
                "yaw_rate": float(cmd_def[2]),
            },
            step_count=0,
            sim_time=0.0,
            base_z=base_z,
            base_rpy=rpy,
            fell=False,
            finite=True,
            foot_contacts=self._detect_foot_contacts(),
            last_push=None,
            cycle_time=float(self._meta.get("cycle_time") or 0.7),
            environment=dict(self._env),
            camera=dict(self._cam),
        )

    # ------------------------------------------------------------------
    # observation & control loop
    # ------------------------------------------------------------------
    def _read_quat(self) -> np.ndarray:
        d = self._data
        if self._ori_sensor_id >= 0:
            adr = int(self._model.sensor_adr[self._ori_sensor_id])
            return np.asarray(d.sensordata[adr:adr + 4], dtype=np.float32)
        return np.asarray(d.qpos[3:7], dtype=np.float32)

    def _read_gyro(self) -> np.ndarray:
        d = self._data
        if self._gyro_sensor_id >= 0:
            adr = int(self._model.sensor_adr[self._gyro_sensor_id])
            return np.asarray(d.sensordata[adr:adr + 3], dtype=np.float32)
        return np.asarray(d.qvel[3:6], dtype=np.float32)

    def _detect_foot_contacts(self) -> list[bool]:
        m, d = self._model, self._data
        left = False
        right = False
        for i in range(d.ncon):
            con = d.contact[i]
            b1 = int(m.geom_bodyid[int(con.geom1)])
            b2 = int(m.geom_bodyid[int(con.geom2)])
            if b1 in self._left_foot_bodies or b2 in self._left_foot_bodies:
                if b1 == 0 or b2 == 0:
                    left = True
            if b1 in self._right_foot_bodies or b2 in self._right_foot_bodies:
                if b1 == 0 or b2 == 0:
                    right = True
        return [left, right]

    def _build_single_obs(self) -> np.ndarray:
        meta = self._meta
        adapter = str(meta.get("obs_adapter") or "humanoid_gym")
        single_dim = int(meta.get("single_obs_dim") or meta.get("obs_dim") or 47)
        obs = np.zeros(single_dim, dtype=np.float32)

        q = self._data.qpos[self._qpos_idx].astype(np.float32)
        dq = self._data.qvel[self._dof_idx].astype(np.float32)
        quat_wxyz = self._read_quat()
        omega_raw = self._read_gyro()
        noise_scale = float(self._env.get("obs_noise_scale", 0.0))
        if noise_scale > 1e-6:
            q = q + (noise_scale * 0.01 * self._rng.standard_normal(q.shape)).astype(np.float32)
            dq = dq + (noise_scale * 0.15 * self._rng.standard_normal(dq.shape)).astype(np.float32)
            omega_raw = omega_raw + (noise_scale * 0.05 * self._rng.standard_normal(3)).astype(np.float32)

        q_rel = (q - self._default_dof.astype(np.float32)) * float(meta.get("dof_pos_scale") or 1.0)
        dq_scaled = dq * float(meta.get("dof_vel_scale") or 0.05)

        omega = omega_raw * float(meta.get("ang_vel_scale") or 1.0)
        rpy = _quat_wxyz_to_euler(quat_wxyz)

        cmd = np.array(
            [
                self._state.cmd_vel["vx"],
                self._state.cmd_vel["vy"],
                self._state.cmd_vel["yaw_rate"],
            ],
            dtype=np.float32,
        )
        cmd_scale = np.asarray(meta.get("cmd_scale") or [2.0, 2.0, 1.0], dtype=np.float32)
        cmd_scaled = cmd * cmd_scale

        cycle_time = max(float(meta.get("cycle_time") or 0.64), 1e-4)
        phase = (self._substep_count * float(self._model.opt.timestep)) / cycle_time
        sin_p = math.sin(2.0 * math.pi * phase)
        cos_p = math.cos(2.0 * math.pi * phase)

        n_act = len(self._action)
        obs_labels: list[str] = []
        if adapter == "declarative" and self._contract_spec is not None:
            lin_vel = np.asarray(self._data.qvel[:3], dtype=np.float32) if self._data.qvel.size >= 3 else np.zeros(3, dtype=np.float32)
            jnames = list(self._meta.get("joint_names") or [f"j{i}" for i in range(n_act)])
            decl_obs, obs_labels = build_declarative_obs(
                self._contract_spec,
                q=q,
                dq=dq,
                default_dof=self._default_dof,
                last_action=self._action[:n_act],
                quat_wxyz=quat_wxyz,
                omega=omega_raw,
                base_lin_vel=lin_vel,
                cmd_vel=cmd,
                phase=phase,
                joint_names=jnames,
            )
            copy_n = min(len(decl_obs), single_dim)
            obs[:copy_n] = decl_obs[:copy_n]
            self._last_obs = obs.copy()
            self._last_obs_labels = obs_labels[:single_dim]
            return obs
        elif adapter == "humanoid_gym" and single_dim >= 11 + 3 * n_act:
            obs[0] = sin_p
            obs[1] = cos_p
            obs[2:5] = cmd_scaled
            obs[5:5 + n_act] = q_rel
            obs[5 + n_act:5 + 2 * n_act] = dq_scaled
            obs[5 + 2 * n_act:5 + 3 * n_act] = self._action
            obs[5 + 3 * n_act:8 + 3 * n_act] = omega
            obs[8 + 3 * n_act:11 + 3 * n_act] = rpy
            jnames = list(self._meta.get("joint_names") or [f"j{i}" for i in range(n_act)])
            obs_labels = (
                ["phase.sin", "phase.cos", "cmd.vx", "cmd.vy", "cmd.yaw"]
                + [f"q_rel.{jn}" for jn in jnames]
                + [f"dq.{jn}" for jn in jnames]
                + [f"act.{jn}" for jn in jnames]
                + ["ang_vel.x", "ang_vel.y", "ang_vel.z", "rpy.roll", "rpy.pitch", "rpy.yaw"]
            )
        elif adapter == "mimic_tracking" and self._ref_motion is not None:
            proj_g = _projected_gravity(quat_wxyz)
            ref_q = self._ref_motion["q_joints"]
            ref_vh = self._ref_motion["v_heading"]
            ref_pz = self._ref_motion["pelvis_z"]
            ref_lf = self._ref_motion["lfoot_rel"]
            ref_rf = self._ref_motion["rfoot_rel"]

            dec = max(1, int(meta.get("decimation") or 10))
            t_cyc = max(1, len(ref_q) - 1)
            ctrl_step = self._substep_count // dec
            k = ctrl_step % t_cyc
            lookahead = int(meta.get("lookahead_steps") or 5)
            k_fut = (ctrl_step + lookahead) % t_cyc

            err_now = ref_q[k, :n_act] - q
            err_fut = ref_q[k_fut, :n_act] - q
            base_z = float(self._data.xpos[self._base_body_id, 2])
            dz_ref = np.array([float(ref_pz[k]) - base_z], dtype=np.float32)

            vec = np.concatenate(
                [
                    omega.astype(np.float32, copy=False),
                    proj_g.astype(np.float32, copy=False),
                    q_rel.astype(np.float32, copy=False),
                    dq_scaled.astype(np.float32, copy=False),
                    self._action[:n_act].astype(np.float32, copy=False),
                    err_now.astype(np.float32, copy=False),
                    err_fut.astype(np.float32, copy=False),
                    ref_vh[k].astype(np.float32, copy=False),
                    dz_ref,
                    ref_lf[k].astype(np.float32, copy=False),
                    ref_rf[k].astype(np.float32, copy=False),
                    np.array([sin_p, cos_p], dtype=np.float32),
                ]
            )
            copy_n = min(len(vec), single_dim)
            obs[:copy_n] = vec[:copy_n]
        else:
            # unitree_rl_gym / generic legged_gym layout
            proj_g = _projected_gravity(quat_wxyz)
            idx = 0
            obs[idx:idx + 3] = omega
            idx += 3
            obs[idx:idx + 3] = proj_g
            idx += 3
            obs[idx:idx + 3] = cmd_scaled
            idx += 3
            end_q = min(idx + n_act, single_dim)
            obs[idx:end_q] = q_rel[: end_q - idx]
            idx = end_q
            end_dq = min(idx + n_act, single_dim)
            obs[idx:end_dq] = dq_scaled[: end_dq - idx]
            idx = end_dq
            end_a = min(idx + n_act, single_dim)
            obs[idx:end_a] = self._action[: end_a - idx]
            idx = end_a
            if idx + 2 <= single_dim:
                obs[idx] = sin_p
                obs[idx + 1] = cos_p

        clip_obs = float(meta.get("clip_obs") or 18.0)
        clipped = np.clip(obs, -clip_obs, clip_obs)
        self._last_obs = clipped.copy()
        if not obs_labels:
            jnames = list(self._meta.get("joint_names") or [f"j{i}" for i in range(n_act)])
            if adapter == "mimic_tracking":
                obs_labels = (
                    ["ang_vel.x", "ang_vel.y", "ang_vel.z", "proj_g.x", "proj_g.y", "proj_g.z"]
                    + [f"q_rel.{jn}" for jn in jnames]
                    + [f"dq.{jn}" for jn in jnames]
                    + [f"act.{jn}" for jn in jnames]
                    + [f"err_now.{jn}" for jn in jnames]
                    + [f"err_fut.{jn}" for jn in jnames]
                )
            else:
                obs_labels = (
                    ["ang_vel.x", "ang_vel.y", "ang_vel.z", "proj_g.x", "proj_g.y", "proj_g.z", "cmd.vx", "cmd.vy", "cmd.yaw"]
                    + [f"q_rel.{jn}" for jn in jnames]
                    + [f"dq.{jn}" for jn in jnames]
                    + [f"act.{jn}" for jn in jnames]
                    + ["phase.sin", "phase.cos"]
                )
        self._last_obs_labels = obs_labels[:single_dim]
        return clipped

    def _infer_action(self) -> None:
        obs = self._build_single_obs()
        self._hist_obs.pop(0)
        self._hist_obs.append(obs)
        frame_stack = int(self._meta.get("frame_stack") or 1)
        if frame_stack > 1:
            policy_in = np.concatenate(self._hist_obs)[None, :].astype(np.float32)
        else:
            policy_in = obs[None, :].astype(np.float32)

        in_name = self._session.get_inputs()[0].name
        expected_dim = self._session.get_inputs()[0].shape[-1]
        if isinstance(expected_dim, int) and policy_in.shape[-1] != expected_dim:
            # Safe pad/truncate only if user uploaded an arbitrary ONNX
            fixed = np.zeros((1, expected_dim), dtype=np.float32)
            copy_n = min(expected_dim, policy_in.shape[-1])
            fixed[0, :copy_n] = policy_in[0, :copy_n]
            policy_in = fixed

        feeds: dict[str, Any] = {in_name: policy_in}
        if self._lstm_h is not None and self._lstm_c is not None:
            feeds["h_in"] = self._lstm_h
            feeds["c_in"] = self._lstm_c
            out_act, self._lstm_h, self._lstm_c = self._session.run(None, feeds)
        else:
            out_act = self._session.run(None, feeds)[0]

        clip_act = float(self._meta.get("clip_actions") or 18.0)
        raw_act = np.asarray(out_act, dtype=np.float32).reshape(-1)
        n_act = min(len(raw_act), len(self._qpos_idx))
        clipped_act = np.zeros_like(self._action)
        clipped_act[:n_act] = np.clip(raw_act[:n_act], -clip_act, clip_act)

        delay_steps = max(0, min(3, int(self._env.get("action_delay_steps", 0))))
        if delay_steps > 0:
            self._action_queue.append(clipped_act.copy())
            if len(self._action_queue) > delay_steps:
                applied_act = self._action_queue.popleft()
            else:
                applied_act = np.zeros_like(clipped_act)
        else:
            self._action_queue.clear()
            applied_act = clipped_act

        self._action[:n_act] = applied_act[:n_act]
        raw_scale = self._meta.get("action_scale")
        if isinstance(raw_scale, (list, tuple)) and len(raw_scale) >= len(self._qpos_idx):
            action_scale_vec = np.asarray(raw_scale[: len(self._qpos_idx)], dtype=np.float64)
        else:
            action_scale_vec = np.full(len(self._qpos_idx), float(raw_scale if raw_scale is not None else 0.25), dtype=np.float64)

        sign_ov = self._meta.get("joint_sign_override") or {}
        if isinstance(sign_ov, dict) and sign_ov:
            jnames = list(self._meta.get("joint_names") or [])
            for idx_j, jn in enumerate(jnames[: len(action_scale_vec)]):
                if jn in sign_ov:
                    action_scale_vec[idx_j] *= -1.0 if float(sign_ov[jn]) < 0 else 1.0

        action_mode = str(self._meta.get("action_mode") or "default_offset")
        control_type = str(self._meta.get("control_type") or "pd_position_delta")
        if action_mode == "residual_ref" and self._ref_motion is not None:
            ref_q = self._ref_motion["q_joints"]
            dec = max(1, int(self._meta.get("decimation") or 10))
            t_cyc = max(1, len(ref_q) - 1)
            k_target = ((self._substep_count // dec) + 1) % t_cyc
            self._target_q = (
                ref_q[k_target, : len(self._qpos_idx)].astype(np.float64)
                + self._action[: len(self._qpos_idx)].astype(np.float64) * action_scale_vec
            )
        elif control_type == "pd_position_abs":
            self._target_q = self._action[: len(self._qpos_idx)].astype(np.float64) * action_scale_vec
        else:
            self._target_q = self._action[: len(self._qpos_idx)].astype(np.float64) * action_scale_vec + self._default_dof

    def step(self, n_control_steps: int = 1) -> dict[str, Any]:
        """Advance ``n_control_steps`` closed-loop policy control steps."""
        import mujoco

        with self.lock:
            if self._session is None or self._model is None or self._data is None:
                raise RuntimeError("请先加载策略")
            m, d = self._model, self._data
            decimation = max(1, int(self._meta.get("decimation") or 10))
            sim_dt = float(m.opt.timestep)

            wind_n = float(self._env.get("wind_n", 0.0))
            wind_rad = math.radians(float(self._env.get("wind_dir_deg", 90.0)))
            wind_vec = np.array([wind_n * math.cos(wind_rad), wind_n * math.sin(wind_rad), 0.0], dtype=np.float64)
            kp_scale = float(self._env.get("kp_scale", 1.0))
            eff_kps = self._kps * kp_scale

            for _ in range(max(1, int(n_control_steps))):
                self._infer_action()
                for _sub in range(decimation):
                    d.xfrc_applied[:, :] = 0.0
                    ext_f = wind_vec.copy()
                    if self._push_remaining > 0.0:
                        ext_f += self._push_vec
                        self._push_remaining = max(0.0, self._push_remaining - sim_dt)
                    if np.any(ext_f != 0.0):
                        d.xfrc_applied[self._base_body_id, :3] = ext_f

                    q = d.qpos[self._qpos_idx]
                    dq = d.qvel[self._dof_idx]
                    tau = (self._target_q - q) * eff_kps - dq * self._kds
                    for i, act_id in enumerate(self._act_idx):
                        if act_id < 0:
                            continue
                        if self._act_position_mode[i]:
                            cmd_val = float(self._target_q[i])
                        else:
                            cmd_val = float(np.clip(tau[i], -self._tau_limit, self._tau_limit))
                        if bool(m.actuator_ctrllimited[act_id]):
                            lo, hi = float(m.actuator_ctrlrange[act_id, 0]), float(m.actuator_ctrlrange[act_id, 1])
                            cmd_val = max(lo, min(hi, cmd_val))
                        d.ctrl[act_id] = cmd_val

                    if self._upper_act_idx.size:
                        uq = d.qpos[self._upper_qpos_idx]
                        udq = d.qvel[self._upper_dof_idx]
                        for i, act_id in enumerate(self._upper_act_idx):
                            if self._upper_act_position_mode[i]:
                                val = float(self._upper_default[i])
                            else:
                                val = (self._upper_default[i] - uq[i]) * 80.0 - udq[i] * 4.0
                            if bool(m.actuator_ctrllimited[act_id]):
                                lo, hi = float(m.actuator_ctrlrange[act_id, 0]), float(m.actuator_ctrlrange[act_id, 1])
                                val = max(lo, min(hi, val))
                            d.ctrl[act_id] = val

                    mujoco.mj_step(m, d)
                    self._substep_count += 1

                # Refresh sensordata (orientation, gyro) & xpos after integration for <1e-6 train/eval parity
                mujoco.mj_forward(m, d)
                self._record_telemetry()
                torques = np.array(
                    [float(d.actuator_force[a]) if a >= 0 and a < d.actuator_force.size else 0.0 for a in self._act_idx],
                    dtype=np.float32,
                )
                _, bp_hit = self._rewind.record(
                    m,
                    d,
                    step_index=self._state.step_count,
                    sim_time=self._state.sim_time,
                    substep_count=self._substep_count,
                    obs=self._last_obs,
                    obs_labels=self._last_obs_labels,
                    action=self._action,
                    target_q=self._target_q,
                    torques=torques,
                    hist_obs=self._hist_obs,
                    lstm_h=self._lstm_h,
                    lstm_c=self._lstm_c,
                    base_z=self._state.base_z,
                    tilt_deg=float(math.degrees(max(abs(self._state.base_rpy[0]), abs(self._state.base_rpy[1])))),
                    torque_sat_pct=self._state.torque_sat_pct,
                    fell=self._state.fell,
                    clip_obs=float(self._meta.get("clip_obs") or 18.0),
                    clip_act=float(self._meta.get("clip_actions") or 10.0),
                )
                if bp_hit is not None and self._state.running:
                    self._state.paused = True
                    break
            return self.state()

    # ------------------------------------------------------------------
    # Universal Contract & Time-Travel Debugging API
    # ------------------------------------------------------------------
    def get_active_contract(self) -> dict[str, Any]:
        with self.lock:
            if self._contract_spec is not None:
                spec = self._contract_spec
            else:
                # Synthesize declarative contract view from current loaded meta
                spec = PolicyContractSpec.from_dict(
                    {
                        "policy_id": self._state.policy_id or "none",
                        "source_framework": str(self._meta.get("source_framework") or self._meta.get("obs_adapter") or "unitree_rl_gym"),
                        "model_id": self._state.model_id,
                        "sim_dt": float(self._meta.get("sim_dt") or 0.002),
                        "decimation": int(self._meta.get("decimation") or 10),
                        "frame_stack": int(self._meta.get("frame_stack") or 1),
                        "quat_order": str(self._meta.get("quat_order") or "wxyz"),
                        "gravity_sign": float(self._meta.get("gravity_sign") or -1.0),
                        "source_joint_names": list(self._meta.get("joint_names") or []),
                        "joint_sign_override": dict(self._meta.get("joint_sign_override") or {}),
                        "default_dof_pos": self._default_dof.tolist() if self._default_dof.size else [],
                        "kp": self._kps.tolist() if self._kps.size else [],
                        "kd": self._kds.tolist() if self._kds.size else [],
                        "action_scale": self._meta.get("action_scale", 0.25),
                        "action_clip": float(self._meta.get("clip_actions") or 10.0),
                        "clip_obs": float(self._meta.get("clip_obs") or 18.0),
                        "tau_limit": float(self._tau_limit),
                        "cycle_time": float(self._meta.get("cycle_time") or 0.70),
                        "control_type": str(self._meta.get("control_type") or "pd_position_delta"),
                    }
                )
            onnx_meta = extract_onnx_custom_metadata(self._onnx_path) if self._onnx_path and self._onnx_path.is_file() else {}
            mjcf_joints: list[str] = []
            if self._model is not None:
                import mujoco

                for j in range(int(self._model.njnt)):
                    if int(self._model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                        jn = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, j)
                        if jn:
                            mjcf_joints.append(jn)
            return {
                "ok": True,
                "loaded": self._session is not None,
                "obs_adapter": str(self._meta.get("obs_adapter") or "unitree_rl_gym"),
                "contract": spec.to_dict(),
                "contract_yaml": spec.to_yaml(),
                "mjcf_joints": mjcf_joints,
                "onnx_info": onnx_meta,
                "templates": preset_contract_templates(),
            }

    def apply_contract_override(self, contract_dict: dict[str, Any]) -> dict[str, Any]:
        """Hot-apply declarative contract changes (quat_order, joint order, sign flip, gains, obs terms)."""
        with self.lock:
            if self._onnx_path is None or not self._onnx_path.is_file():
                raise RuntimeError("请先加载 ONNX 策略再应用契约")
            spec = PolicyContractSpec.from_dict(contract_dict)
            new_meta = spec.to_policy_meta(self._meta)
            pid = self._state.policy_id or spec.policy_id
            self._state.running = False
            self._state.paused = False
        self._stop_loop()
        with self.lock:
            state = self._init_session_and_sim(self._onnx_path, new_meta, policy_id=pid)
            return {"ok": True, "state": state, "contract": spec.to_dict(), "contract_yaml": spec.to_yaml()}

    def rewind_status(self) -> dict[str, Any]:
        with self.lock:
            return {"ok": True, **self._rewind.status()}

    def rewind_scrub(self, buffer_index: int) -> dict[str, Any]:
        with self.lock:
            if self._model is None or self._data is None:
                raise RuntimeError("请先加载策略")
            self._state.paused = True
            snap = self._rewind.restore(self._model, self._data, buffer_index)
            self._substep_count = snap.substep_count
            self._action = snap.action.copy()
            self._target_q = snap.target_q.copy()
            self._hist_obs = [h.copy() for h in snap.hist_obs]
            self._lstm_h = snap.lstm_h.copy() if snap.lstm_h is not None else None
            self._lstm_c = snap.lstm_c.copy() if snap.lstm_c is not None else None
            self._last_obs = snap.obs.copy()
            self._last_obs_labels = list(snap.obs_labels)
            self._state.step_count = snap.step_index
            self._state.sim_time = snap.sim_time
            self._state.base_z = snap.base_z
            self._state.fell = snap.fell
            self._state.torque_sat_pct = snap.torque_sat_pct
            return {
                "ok": True,
                "rewind": self._rewind.status(),
                "state": self.state(),
                "channels": self._rewind.channel_debug(self._rewind.cursor),
            }

    def rewind_step(self, delta: int = 1) -> dict[str, Any]:
        with self.lock:
            if self._model is None or self._data is None or self._session is None:
                raise RuntimeError("请先加载策略")
            self._state.paused = True
            d = int(delta)
            if d < 0:
                target_idx = max(0, self._rewind.cursor + d)
                return self.rewind_scrub(target_idx)
            # Forward step: if within already-recorded history, scrub forward; otherwise advance physics!
            if 0 <= self._rewind.cursor < self._rewind.status()["count"] - 1:
                target_idx = min(self._rewind.status()["count"] - 1, self._rewind.cursor + d)
                return self.rewind_scrub(target_idx)
            self.step(max(1, min(d, 20)))
            return {
                "ok": True,
                "rewind": self._rewind.status(),
                "state": self.state(),
                "channels": self._rewind.channel_debug(self._rewind.cursor),
            }

    def set_breakpoints(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for k in ("on_fall", "on_nan", "on_torque_sat", "on_obs_clip"):
                if k in patch:
                    self._rewind.breakpoints[k] = bool(patch[k])
            return {"ok": True, "breakpoints": dict(self._rewind.breakpoints)}

    def debug_channels(self, buffer_index: int | None = None) -> dict[str, Any]:
        with self.lock:
            return self._rewind.channel_debug(buffer_index)

    def _compute_foot_grf(self) -> tuple[float, float]:
        import mujoco

        m, d = self._model, self._data
        left_n = 0.0
        right_n = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for i in range(d.ncon):
            con = d.contact[i]
            b1 = int(m.geom_bodyid[int(con.geom1)])
            b2 = int(m.geom_bodyid[int(con.geom2)])
            if b1 != 0 and b2 != 0:
                continue
            is_l = (b1 in self._left_foot_bodies) or (b2 in self._left_foot_bodies)
            is_r = (b1 in self._right_foot_bodies) or (b2 in self._right_foot_bodies)
            if not (is_l or is_r):
                continue
            mujoco.mj_contactForce(m, d, i, cf)
            fn = float(max(0.0, cf[0]))
            if is_l:
                left_n += fn
            if is_r:
                right_n += fn
        return left_n, right_n

    def _record_telemetry(self) -> None:
        m, d = self._model, self._data
        finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
        base_z = float(d.xpos[self._base_body_id, 2]) if finite else 0.0
        rpy = _quat_wxyz_to_euler(self._read_quat()) if finite else np.zeros(3, dtype=np.float32)
        contacts = self._detect_foot_contacts() if finite else [False, False]
        fall_min_z = float(self._meta.get("fall_min_z") if self._meta.get("fall_min_z") is not None else 0.45)
        fell = (not finite) or (base_z < fall_min_z) or (abs(float(rpy[0])) > 1.2) or (abs(float(rpy[1])) > 1.2)

        v_fwd, v_lat, yaw_rate = 0.0, 0.0, 0.0
        torque_rms, peak_torque, sat_pct = 0.0, 0.0, 0.0
        left_grf, right_grf, slip_mm_s = 0.0, 0.0, 0.0
        if finite:
            R = d.xmat[self._base_body_id].reshape(3, 3)
            fwd = R[:2, 0]
            fn = float(np.linalg.norm(fwd))
            fwd = fwd / fn if fn > 1e-6 else np.array([1.0, 0.0])
            left_ax = np.array([-fwd[1], fwd[0]])
            if d.qvel.size >= 6:
                v_fwd = float(np.dot(d.qvel[:2], fwd))
                v_lat = float(np.dot(d.qvel[:2], left_ax))
                yaw_rate = float(d.qvel[5])

            act_ids = [int(a) for a in self._act_idx if a >= 0]
            if act_ids:
                forces = np.array(
                    [float(d.actuator_force[a]) if a < d.actuator_force.size else float(d.ctrl[a]) for a in act_ids],
                    dtype=np.float64,
                )
                torque_rms = float(np.sqrt(np.mean(np.square(forces))))
                peak_torque = float(np.max(np.abs(forces)))
                sat = 0
                for a, fval in zip(act_ids, forces):
                    if bool(m.actuator_ctrllimited[a]):
                        lim = max(abs(float(m.actuator_ctrlrange[a, 0])), abs(float(m.actuator_ctrlrange[a, 1])), 1.0)
                    else:
                        lim = max(self._tau_limit, 1.0)
                    if abs(fval) >= 0.90 * lim:
                        sat += 1
                sat_pct = 100.0 * sat / len(act_ids)

            left_grf, right_grf = self._compute_foot_grf()

            ctrl_dt = max(1.0 / max(10.0, float(self._meta.get("control_hz") or 50.0)), 1e-4)
            slips: list[float] = []
            if self._left_foot_bid >= 0:
                lp = d.xpos[self._left_foot_bid] + d.xmat[self._left_foot_bid].reshape(3, 3) @ _FOOT_SOLE_LOCAL
                if self._prev_lfoot_xy is not None and (contacts[0] or lp[2] < 0.025):
                    slips.append(float(np.linalg.norm((lp[:2] - self._prev_lfoot_xy) / ctrl_dt)) * 1000.0)
                self._prev_lfoot_xy = lp[:2].copy()
            if self._right_foot_bid >= 0:
                rp = d.xpos[self._right_foot_bid] + d.xmat[self._right_foot_bid].reshape(3, 3) @ _FOOT_SOLE_LOCAL
                if self._prev_rfoot_xy is not None and (contacts[1] or rp[2] < 0.025):
                    slips.append(float(np.linalg.norm((rp[:2] - self._prev_rfoot_xy) / ctrl_dt)) * 1000.0)
                self._prev_rfoot_xy = rp[:2].copy()
            if slips:
                slip_mm_s = float(np.mean(slips))

        cycle_t = max(float(self._meta.get("cycle_time") or 0.7), 1e-3)
        phase_pct = ((float(d.time) % cycle_t) / cycle_t) * 100.0
        tilt_deg = math.degrees(math.hypot(float(rpy[0]), float(rpy[1])))

        st = self._state
        st.step_count += 1
        st.sim_time = float(d.time)
        st.base_z = base_z
        st.base_rpy = [float(rpy[0]), float(rpy[1]), float(rpy[2])]
        st.finite = finite
        st.fell = fell
        st.foot_contacts = contacts
        st.v_fwd = v_fwd
        st.v_lat = v_lat
        st.yaw_rate = yaw_rate
        st.torque_rms_nm = torque_rms
        st.peak_torque_nm = peak_torque
        st.torque_sat_pct = sat_pct
        st.left_grf_n = left_grf
        st.right_grf_n = right_grf
        st.slip_mm_s = slip_mm_s
        st.phase_pct = phase_pct
        st.cycle_time = cycle_t
        st.environment = dict(self._env)
        st.camera = dict(self._cam)

        hist = st.history
        hist["t"].append(round(st.sim_time, 4))
        hist["base_z"].append(round(base_z, 4))
        hist["pitch"].append(round(float(rpy[1]), 4))
        hist["roll"].append(round(float(rpy[0]), 4))
        hist["tilt_deg"].append(round(tilt_deg, 2))
        hist["v_fwd"].append(round(v_fwd, 3))
        hist["torque_rms"].append(round(torque_rms, 2))
        hist["grf_total"].append(round(left_grf + right_grf, 1))
        hist["left_contact"].append(bool(contacts[0]))
        hist["right_contact"].append(bool(contacts[1]))
        if len(hist["t"]) > self.MAX_HISTORY:
            for key in hist:
                del hist[key][: len(hist[key]) - self.MAX_HISTORY]

    # ------------------------------------------------------------------
    # lifecycle controls
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        hz = max(10.0, float(self._meta.get("control_hz") or 50.0))
        period = 1.0 / hz
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            with self.lock:
                if not self._state.running:
                    return
                paused = self._state.paused
            if not paused:
                try:
                    self.step(1)
                except Exception as exc:  # pragma: no cover
                    LOG.warning("PolicyRunner 步进失败: %s", exc)
                    with self.lock:
                        self._state.running = False
                    return
            elapsed = time.perf_counter() - t0
            wait = max(0.002, period - elapsed)
            self._stop_evt.wait(wait)

    def _stop_loop(self) -> None:
        self._stop_evt.set()
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)

    def start(self) -> dict[str, Any]:
        with self.lock:
            if not self._state.policy_id or self._session is None:
                raise RuntimeError("请先加载策略")
            self._state.running = True
            self._state.paused = False
            if self._thread is None or not self._thread.is_alive():
                self._stop_evt.clear()
                self._thread = threading.Thread(target=self._loop, name="policy-sim2sim", daemon=True)
                self._thread.start()
            return self.state()

    def pause(self) -> dict[str, Any]:
        with self.lock:
            self._state.paused = True
            return self.state()

    def reset(self) -> dict[str, Any]:
        with self.lock:
            if self._model is not None and self._state.policy_id:
                was_running = self._state.running
                self._reset_sim_state(policy_id=self._state.policy_id, model_id=self._state.model_id)
                self._state.running = was_running
            else:
                pid = self._state.policy_id
                mid = self._state.model_id
                self._state = PolicyState(policy_id=pid, model_id=mid)
            return self.state()

    def stop(self) -> dict[str, Any]:
        with self.lock:
            self._state.running = False
            self._state.paused = False
        self._stop_loop()
        with self.lock:
            return self.state()

    def set_command(self, vx: float = 0.0, vy: float = 0.0, yaw_rate: float = 0.0) -> dict[str, Any]:
        with self.lock:
            self._state.cmd_vel = {
                "vx": float(np.clip(vx, -1.5, 1.5)),
                "vy": float(np.clip(vy, -1.0, 1.0)),
                "yaw_rate": float(np.clip(yaw_rate, -1.5, 1.5)),
            }
            return self.state()

    def apply_push(
        self,
        force_n: float = 80.0,
        direction_deg: float = 0.0,
        duration_s: float = 0.15,
    ) -> dict[str, Any]:
        with self.lock:
            rad = math.radians(float(direction_deg))
            fn = float(force_n)
            dur = max(0.01, float(duration_s))
            self._push_vec = np.array([fn * math.cos(rad), fn * math.sin(rad), 0.0], dtype=np.float64)
            self._push_remaining = dur
            self._state.last_push = {
                "force_n": round(fn, 2),
                "angle_deg": round(float(direction_deg), 2),
                "duration_s": round(dur, 4),
                "t": round(float(self._state.sim_time), 4),
            }
            return self.state()

    def _apply_environment_locked(self) -> None:
        """Apply live physics environment (gravity, friction, payload mass) to the active MuJoCo model."""
        if self._model is None or self._data is None:
            return
        import mujoco

        m, d = self._model, self._data
        m.opt.gravity[:] = (0.0, 0.0, float(self._env["gravity_z"]))
        mu = float(self._env["friction_mu"])
        for gid in self._floor_geom_ids:
            if 0 <= gid < m.ngeom:
                m.geom_friction[gid, 0] = mu
                m.geom_priority[gid] = 2
        if 0 < self._payload_body_id < m.nbody and self._base_payload_mass > 0.0:
            new_mass = self._base_payload_mass + float(self._env["payload_kg"])
            if abs(float(m.body_mass[self._payload_body_id]) - new_mass) > 1e-9:
                m.body_mass[self._payload_body_id] = new_mass
                qpos_bak = d.qpos.copy()
                qvel_bak = d.qvel.copy()
                mujoco.mj_setConst(m, d)
                d.qpos[:] = qpos_bak
                d.qvel[:] = qvel_bak
                mujoco.mj_forward(m, d)
        mujoco.mj_collision(m, d)

    def set_environment(
        self,
        *,
        gravity_preset: str | None = None,
        gravity_z: float | None = None,
        surface_preset: str | None = None,
        friction_mu: float | None = None,
        payload_kg: float | None = None,
        wind_n: float | None = None,
        wind_dir_deg: float | None = None,
        kp_scale: float | None = None,
        action_delay_steps: int | None = None,
        obs_noise_scale: float | None = None,
        reset_defaults: bool = False,
    ) -> dict[str, Any]:
        with self.lock:
            if reset_defaults:
                self._env = {
                    "gravity_preset": "earth",
                    "gravity_z": -9.81,
                    "surface_preset": "asphalt",
                    "friction_mu": 0.90,
                    "payload_kg": 0.0,
                    "wind_n": 0.0,
                    "wind_dir_deg": 90.0,
                    "kp_scale": 1.0,
                    "action_delay_steps": 0,
                    "obs_noise_scale": 0.0,
                }
            if gravity_preset is not None:
                gp = str(gravity_preset).strip().lower()
                if gp in POLICY_GRAVITY_PRESETS:
                    self._env["gravity_preset"] = gp
                    self._env["gravity_z"] = POLICY_GRAVITY_PRESETS[gp]
            if gravity_z is not None:
                gz = float(np.clip(gravity_z, -30.0, 0.0))
                self._env["gravity_z"] = round(gz, 2)
                self._env["gravity_preset"] = next(
                    (k for k, v in POLICY_GRAVITY_PRESETS.items() if abs(v - gz) < 0.05),
                    "custom",
                )
            if surface_preset is not None:
                sp = str(surface_preset).strip().lower()
                if sp in POLICY_SURFACE_PRESETS:
                    self._env["surface_preset"] = sp
                    self._env["friction_mu"] = POLICY_SURFACE_PRESETS[sp]
            if friction_mu is not None:
                mu = float(np.clip(friction_mu, 0.03, 2.0))
                self._env["friction_mu"] = round(mu, 3)
                self._env["surface_preset"] = next(
                    (k for k, v in POLICY_SURFACE_PRESETS.items() if abs(v - mu) < 0.02),
                    "custom",
                )
            if payload_kg is not None:
                self._env["payload_kg"] = round(float(np.clip(payload_kg, 0.0, 25.0)), 2)
            if wind_n is not None:
                self._env["wind_n"] = round(float(np.clip(wind_n, 0.0, 100.0)), 1)
            if wind_dir_deg is not None:
                self._env["wind_dir_deg"] = round(float(wind_dir_deg) % 360.0, 1)
            if kp_scale is not None:
                self._env["kp_scale"] = round(float(np.clip(kp_scale, 0.4, 1.8)), 2)
            if action_delay_steps is not None:
                self._env["action_delay_steps"] = max(0, min(3, int(action_delay_steps)))
                if self._env["action_delay_steps"] == 0:
                    self._action_queue.clear()
            if obs_noise_scale is not None:
                self._env["obs_noise_scale"] = round(float(np.clip(obs_noise_scale, 0.0, 2.5)), 2)

            self._apply_environment_locked()
            self._state.environment = dict(self._env)
            return self.state()

    def set_camera(
        self,
        *,
        preset: str | None = None,
        azimuth: float | None = None,
        elevation: float | None = None,
        distance_scale: float | None = None,
        d_azimuth: float | None = None,
        d_elevation: float | None = None,
        d_zoom: float | None = None,
        pan: list[float] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if preset:
                p = str(preset).strip().lower()
                if p in ("tracking", "reset", "hero"):
                    self._cam = {"mode": "tracking", "preset": "tracking", "azimuth": 135.0, "elevation": -14.0, "distance_scale": 2.05, "pan": [0.0, 0.0]}
                elif p == "front":
                    self._cam = {"mode": "tracking", "preset": "front", "azimuth": 90.0, "elevation": -10.0, "distance_scale": 1.95, "pan": [0.0, 0.0]}
                elif p == "side":
                    self._cam = {"mode": "tracking", "preset": "side", "azimuth": 0.0, "elevation": -10.0, "distance_scale": 2.05, "pan": [0.0, 0.0]}
                elif p == "top":
                    self._cam = {"mode": "tracking", "preset": "top", "azimuth": 135.0, "elevation": -66.0, "distance_scale": 2.35, "pan": [0.0, 0.0]}
            if azimuth is not None:
                self._cam["azimuth"] = float(azimuth) % 360.0
            if d_azimuth is not None:
                self._cam["azimuth"] = (float(self._cam["azimuth"]) + float(d_azimuth)) % 360.0
            if elevation is not None:
                self._cam["elevation"] = float(np.clip(elevation, -82.0, 20.0))
            if d_elevation is not None:
                self._cam["elevation"] = float(np.clip(float(self._cam["elevation"]) + float(d_elevation), -82.0, 20.0))
            if distance_scale is not None:
                self._cam["distance_scale"] = float(np.clip(distance_scale, 0.85, 4.5))
            if d_zoom is not None:
                self._cam["distance_scale"] = float(np.clip(float(self._cam["distance_scale"]) * float(d_zoom), 0.85, 4.5))
            if pan is not None and len(pan) >= 2:
                self._cam["pan"] = [float(np.clip(pan[0], -2.0, 2.0)), float(np.clip(pan[1], -2.0, 2.0))]
            self._state.camera = dict(self._cam)
            return self.state()

    def run_stress_suite(self, policy_id: str | None = None) -> dict[str, Any]:
        """Run an isolated 5-scenario industrial Sim2Real QA acceptance matrix on a policy."""
        target_pid = str(policy_id or self._state.policy_id or "").strip()
        if not target_pid:
            raise ValueError("请先加载或指定 policy_id")

        iso = PolicyRunner(policies_dir=self.policies_dir, look=self.look)
        try:
            init_st = iso.load(target_pid)
            hz = max(10.0, float(iso._meta.get("control_hz") or 50.0))
            task_hint = str(iso._meta.get("train_task") or target_pid).lower()
            is_mimic = ("shanshen" in task_hint) or ("mimic" in task_hint) or int(iso._meta.get("action_dim") or 12) == 29
            is_walk = ("walk" in task_hint) and not is_mimic
            cmd_vx = 0.5 if is_walk else 0.0
            dur_s = 4.0 if is_mimic else 3.5
            n_steps = max(10, int(round(dur_s * hz)))
            push_step = int(round(1.2 * hz))

            scenarios_spec = [
                {
                    "id": "nominal",
                    "label": "标称稳态 (1G · 柏油)",
                    "env": {"reset_defaults": True},
                    "push_n": 0.0,
                },
                {
                    "id": "lateral_push",
                    "label": "强侧推抗扰 (100N · 90°)",
                    "env": {"reset_defaults": True},
                    "push_n": 100.0,
                },
                {
                    "id": "low_friction",
                    "label": "湿滑低摩擦 (μ = 0.25)",
                    "env": {"reset_defaults": True, "friction_mu": 0.25},
                    "push_n": 0.0,
                },
                {
                    "id": "payload_8kg",
                    "label": "躯干负重搬运 (+8 kg)",
                    "env": {"reset_defaults": True, "payload_kg": 8.0},
                    "push_n": 0.0,
                },
                {
                    "id": "latency_20ms",
                    "label": "真机通信延迟 (+20ms · 噪声)",
                    "env": {"reset_defaults": True, "action_delay_steps": 1, "obs_noise_scale": 0.5},
                    "push_n": 0.0,
                },
            ]

            results: list[dict[str, Any]] = []
            bottlenecks: list[str] = []
            for spec in scenarios_spec:
                iso.set_environment(**spec["env"])
                iso.reset()
                iso.set_command(vx=cmd_vx, vy=0.0, yaw_rate=0.0)
                tilts: list[float] = []
                torques: list[float] = []
                peak_torques: list[float] = []
                sats: list[float] = []
                slips: list[float] = []
                vfs: list[float] = []
                survived_steps = 0
                fell = False
                for k in range(n_steps):
                    if spec["push_n"] > 0.0 and k == push_step:
                        iso.apply_push(force_n=spec["push_n"], direction_deg=90.0, duration_s=0.16)
                    st = iso.step(1)
                    tilts.append(math.degrees(math.hypot(float(st["base_rpy"][0]), float(st["base_rpy"][1]))))
                    torques.append(float(st["torque_rms_nm"]))
                    peak_torques.append(float(st.get("peak_torque_nm", 0.0)))
                    sats.append(float(st["torque_sat_pct"]))
                    slips.append(float(st["slip_mm_s"]))
                    vfs.append(float(st["v_fwd"]))
                    if st["fell"] or not st["finite"]:
                        fell = True
                        break
                    survived_steps += 1

                surv_s = round(survived_steps / hz, 2)
                max_tilt = round(max(tilts) if tilts else 90.0, 1)
                mean_tau = round(float(np.mean(torques)) if torques else 0.0, 1)
                peak_tau = round(max(peak_torques) if peak_torques else 0.0, 1)
                mean_sat = round(float(np.mean(sats)) if sats else 0.0, 1)
                mean_slip = round(float(np.mean(slips)) if slips else 0.0, 1)
                mean_vf = round(float(np.mean(vfs)) if vfs else 0.0, 3)

                passed = (not fell) and (survived_steps == n_steps) and (max_tilt < 35.0)
                note = "全程稳态通过"
                if fell:
                    note = f"在 {surv_s:.2f}s 失衡倒地（峰值倾角 {max_tilt:.1f}°）"
                    bottlenecks.append(f"{spec['label']} 失稳倒地（t={surv_s:.2f}s）")
                elif max_tilt >= 35.0:
                    note = f"虽未倒地但峰值倾角达 {max_tilt:.1f}° 超安全红线"
                    bottlenecks.append(f"{spec['label']} 姿态晃动超限（{max_tilt:.1f}°）")
                elif mean_sat > 20.0:
                    note = f"通过，但力矩饱和率偏高 ({mean_sat:.1f}%)"
                    bottlenecks.append(f"{spec['label']} 执行器力矩饱和偏高（{mean_sat:.1f}%）")
                elif mean_slip > 150.0:
                    note = f"通过，但足底滑移偏大 ({mean_slip:.0f} mm/s)"
                    bottlenecks.append(f"{spec['label']} 足底打滑偏高（{mean_slip:.0f} mm/s）")
                elif mean_slip > 100.0:
                    note = f"通过，轻微足底滑移 ({mean_slip:.0f} mm/s)"

                results.append(
                    {
                        "id": spec["id"],
                        "label": spec["label"],
                        "passed": passed,
                        "fell": fell,
                        "survived_s": surv_s,
                        "target_s": round(dur_s, 2),
                        "max_tilt_deg": max_tilt,
                        "torque_rms_nm": mean_tau,
                        "peak_torque_nm": peak_tau,
                        "torque_sat_pct": mean_sat,
                        "mean_slip_mm_s": mean_slip,
                        "v_fwd_mean": mean_vf,
                        "note": note,
                    }
                )

            passed_n = sum(1 for r in results if r["passed"])
            avg_surv_ratio = sum(r["survived_s"] / max(r["target_s"], 0.1) for r in results) / len(results)
            avg_tilt = sum(r["max_tilt_deg"] for r in results) / len(results)
            avg_slip = sum(r["mean_slip_mm_s"] for r in results) / len(results)
            avg_sat = sum(r["torque_sat_pct"] for r in results) / len(results)
            tilt_pen = min(15.0, max(0.0, avg_tilt - 3.0) * 0.65)
            slip_pen = min(20.0, max(0.0, avg_slip - 60.0) * 0.08)
            sat_pen = min(15.0, avg_sat * 0.5)
            vel_pen = 0.0
            if is_walk and results:
                nom_vf = float(results[0]["v_fwd_mean"])
                if abs(nom_vf) < 0.20:
                    vel_pen = min(22.0, max(0.0, 0.40 - abs(nom_vf)) * 55.0)
                    bottlenecks.append(
                        f"标称行走指令 ({cmd_vx:.1f} m/s) 实测仅 {nom_vf:.2f} m/s，存在原地站立滞后"
                    )
            readiness_score = round(
                max(0.0, min(100.0, passed_n * 16.0 + avg_surv_ratio * 20.0 - tilt_pen - slip_pen - sat_pen - vel_pen)),
                1,
            )
            if passed_n == len(results) and readiness_score >= 82.0:
                verdict = "READY"
            elif passed_n >= 3 and readiness_score >= 55.0:
                verdict = "CONDITIONAL"
            else:
                verdict = "NOT_READY"

            report = {
                "ok": True,
                "policy_id": target_pid,
                "model_id": init_st.get("model_id", "robotera_l7"),
                "tested_at": time.time(),
                "passed_count": passed_n,
                "total_count": len(results),
                "readiness_score": readiness_score,
                "verdict": verdict,
                "scenarios": results,
                "bottlenecks": bottlenecks,
            }
            # Persist stress_test.json to active policy directory (and rl_lab/outputs only when using default workspace policies_dir)
            persist_dirs: list[Path] = []
            pol_dir = (self.policies_dir / target_pid).resolve()
            if pol_dir.parent == self.policies_dir.resolve() and pol_dir.is_dir():
                persist_dirs.append(pol_dir)
            if self.policies_dir.resolve() == POLICIES_DIR.resolve():
                out_run = (ROOT_DIR / "rl_lab" / "outputs" / target_pid).resolve()
                if out_run.parent == (ROOT_DIR / "rl_lab" / "outputs").resolve() and out_run.is_dir():
                    persist_dirs.append(out_run)
            serialized = json.dumps(report, ensure_ascii=False, indent=2)
            for pdir in persist_dirs:
                try:
                    (pdir / "stress_test.json").write_text(serialized, encoding="utf-8")
                except OSError:
                    pass
            return report
        finally:
            iso.close()

    def state(self) -> dict[str, Any]:
        with self.lock:
            return self._state.as_dict()

    # ------------------------------------------------------------------
    # offscreen rendering & MP4 export (dedicated single-thread GL pool)
    # ------------------------------------------------------------------
    def _ensure_gl_pool(self) -> ThreadPoolExecutor:
        if self._gl_pool is None:
            self._gl_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-gl")
        return self._gl_pool

    def _render_rgb_on_gl(
        self,
        qpos: np.ndarray,
        focus: np.ndarray,
        model: Any,
        width: int = 768,
        height: int = 432,
        aspect_ratio: str | None = None,
        look_override: StudioLookConfig | None = None,
        elapsed_sec: float = 0.0,
        cam_override: dict[str, Any] | None = None,
    ) -> np.ndarray:
        import mujoco

        active_look = look_override if look_override is not None else self.look
        if (
            self._gl_renderer is None
            or self._gl_renderer.model is not model
            or self._gl_renderer.width != int(width)
            or self._gl_renderer.height != int(height)
        ):
            if self._gl_renderer is not None:
                self._gl_renderer.close()
            self._gl_renderer = OffscreenRenderer(model, height=int(height), width=int(width), look=active_look)
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        center = np.array([float(focus[0]), float(focus[1]), 0.90], dtype=float)
        cam_cfg = cam_override if cam_override is not None else self._cam
        base_cam = {
            "azimuth": float(cam_cfg.get("azimuth", 135.0)),
            "elevation": float(cam_cfg.get("elevation", -14.0)),
            "distance_scale": float(cam_cfg.get("distance_scale", 2.05)),
            "pan": list(cam_cfg.get("pan") or [0.0, 0.0]),
        }
        cam_mode = str(
            (look_override.camera_mode if look_override is not None and look_override.camera_mode else None)
            or cam_cfg.get("mode")
            or active_look.camera_mode
            or "tracking"
        )
        lookat, az, el, dist_scale, smooth = compute_studio_camera(
            cam_mode,
            base_cam,
            center,
            1.28,
            elapsed_sec,
            model=model,
            data=data,
            aspect_ratio=aspect_ratio,
            prev_lookat=self._tracking_lookat,
        )
        self._tracking_lookat = smooth
        return self._gl_renderer.render(
            data,
            center=lookat,
            radius=1.28,
            azimuth=az,
            elevation=el,
            distance_scale=dist_scale,
            look=active_look,
        )

    def render_rgb(
        self,
        *,
        width: int = 768,
        height: int = 432,
        aspect_ratio: str | None = None,
        look_override: StudioLookConfig | None = None,
        elapsed_sec: float | None = None,
    ) -> np.ndarray:
        with self.lock:
            if self._model is None or self._data is None:
                return np.full((int(height), int(width), 3), 24, dtype=np.uint8)
            qpos = self._data.qpos.copy()
            focus = self._data.xpos[self._base_body_id].copy()
            model = self._model
            t_cam = self._state.sim_time if elapsed_sec is None else float(elapsed_sec)
            cam_snap = dict(self._cam)
        return self._ensure_gl_pool().submit(
            self._render_rgb_on_gl,
            qpos,
            focus,
            model,
            width,
            height,
            aspect_ratio,
            look_override,
            t_cam,
            cam_snap,
        ).result(timeout=8.0)

    def render_frame(self) -> dict[str, Any]:
        with self.lock:
            has_sim = self._model is not None and self._data is not None
            st_dict = self._state.as_dict()
            if self._state.recording and self._last_frame_b64:
                return {
                    "type": "policy_frame",
                    "t": time.time(),
                    "frame_jpeg": self._last_frame_b64,
                    "state": st_dict,
                }
        frame_b64 = encode_jpeg_b64(self.render_rgb(), quality=76) if has_sim else ""
        with self.lock:
            if frame_b64:
                self._last_frame_b64 = frame_b64
        return {
            "type": "policy_frame",
            "t": time.time(),
            "frame_jpeg": frame_b64,
            "state": st_dict,
        }

    # ------------------------------------------------------------------
    # native Three.js WebGL scene export & CPU-only 60FPS ghost streaming
    # ------------------------------------------------------------------
    def _pick_default_policy_id(self) -> str | None:
        items = self.list_policies()
        if not items:
            return None
        ids = [str(p.get("policy_id") or "") for p in items if p.get("policy_id")]
        if not ids:
            return None

        def _ver_key(pid: str) -> tuple[int, str]:
            m = re.search(r"[_-]v(\d+)$", pid.lower())
            return (int(m.group(1)) if m else 1, pid)

        for kw in ("l7_shanshenbu", "shanshenbu", "l7_stand", "l7_walk"):
            cands = [i for i in ids if kw in i.lower()]
            if cands:
                return max(cands, key=_ver_key)
        return ids[0]

    def _ensure_model_loaded(self) -> None:
        with self.lock:
            need_load = self._model is None or self._data is None
        if need_load:
            default_pid = self._pick_default_policy_id()
            if not default_pid:
                raise RuntimeError("尚未加载策略")
            self.load(default_pid)

    def get_scene_manifest(self) -> dict[str, Any]:
        """Export the Three.js scene manifest matching ``StageViewport`` / ``MuJoCoViewport``."""
        self._ensure_model_loaded()
        with self.lock:
            if self._model is None or self._data is None:
                raise RuntimeError("尚未加载策略")
            manifest = export_scene_manifest(
                self._model,
                self._state.model_id,
                look_cfg=self.look,
                data=self._data,
                scene_epoch=self._scene_epoch,
            )
            mb = manifest.get("mesh_buffer")
            if isinstance(mb, dict):
                mb["url"] = f"/api/policy/meshes.bin?e={self._scene_epoch}"
            return {"ok": True, **manifest}

    def get_scene_meshes_bin(self) -> tuple[bytes, bool]:
        """Return ``(mesh_bytes, is_gzip)`` for the loaded policy's MuJoCo model."""
        self._ensure_model_loaded()
        with self.lock:
            if self._model is None:
                raise RuntimeError("尚未加载策略")
            gz = export_scene_meshes_bin(self._model, self._state.model_id)
            return gz, True

    def _compute_ghost_pose_b64_locked(self) -> tuple[str, str] | None:
        """Compute CPU-only ``mj_kinematics`` ghost geom poses aligned to spawn XY & yaw."""
        if self._model is None or self._data is None or self._ref_motion is None:
            return None
        import mujoco

        m = self._model
        if self._ghost_data is None:
            self._ghost_data = mujoco.MjData(m)
        gd = self._ghost_data
        gd.qpos[:] = m.qpos0

        ref_qpos = self._ref_motion.get("qpos")
        ref_q_joints = self._ref_motion.get("q_joints")
        dec = max(1, int(self._decimation or self._meta.get("decimation") or 10))

        if ref_qpos is not None and len(ref_qpos) >= 1:
            t_cyc = max(1, len(ref_qpos) - 1)
            cycle_idx, k = divmod(self._substep_count // dec, t_cyc)
            nq_copy = min(int(m.nq), int(ref_qpos.shape[1]))
            q_k = np.asarray(ref_qpos[k, :nq_copy], dtype=np.float64).copy()
            if nq_copy >= 7:
                ref0_xy = np.asarray(ref_qpos[0, :2], dtype=np.float64)
                ref_end_xy = np.asarray(ref_qpos[-1, :2], dtype=np.float64)
                ref0_q = np.asarray(ref_qpos[0, 3:7], dtype=np.float64)
                ref0_yaw = float(_quat_wxyz_to_euler(ref0_q)[2]) if float(np.linalg.norm(ref0_q)) > 1e-6 else 0.0
                dyaw = self._spawn_yaw0 - ref0_yaw
                cos_y = math.cos(dyaw)
                sin_y = math.sin(dyaw)

                # Accumulate net cycle displacement so multi-cycle playback doesn't snap backwards every loop
                rel_xy = (q_k[:2] - ref0_xy) + float(cycle_idx) * (ref_end_xy - ref0_xy)
                q_k[0] = float(self._spawn_xy0[0]) + cos_y * float(rel_xy[0]) - sin_y * float(rel_xy[1])
                q_k[1] = float(self._spawn_xy0[1]) + sin_y * float(rel_xy[0]) + cos_y * float(rel_xy[1])

                q_z = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)], dtype=np.float64)
                q_rot = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_rot, q_z, q_k[3:7])
                q_norm = float(np.linalg.norm(q_rot))
                if q_norm > 1e-8:
                    q_rot /= q_norm
                else:
                    q_rot[:] = (1.0, 0.0, 0.0, 0.0)
                q_k[3:7] = q_rot
            gd.qpos[:nq_copy] = q_k
        elif ref_q_joints is not None and len(ref_q_joints) >= 1:
            t_cyc = max(1, len(ref_q_joints) - 1)
            k = (self._substep_count // dec) % t_cyc
            gd.qpos[:] = self._data.qpos
            n_j = min(len(self._qpos_idx), int(ref_q_joints.shape[1]))
            if n_j > 0:
                gd.qpos[self._qpos_idx[:n_j]] = np.asarray(ref_q_joints[k, :n_j], dtype=np.float64)
            ref_pz = self._ref_motion.get("pelvis_z")
            if ref_pz is not None and len(ref_pz) > k and m.nq >= 3:
                gd.qpos[2] = float(ref_pz[k])
        else:
            return None

        mujoco.mj_kinematics(m, gd)
        xpos_safe = np.nan_to_num(
            np.asarray(gd.geom_xpos, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        xmat_safe = np.nan_to_num(
            np.asarray(gd.geom_xmat, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        xpos_b64 = base64.b64encode(
            np.ascontiguousarray(xpos_safe, dtype="<f4").tobytes()
        ).decode("ascii")
        xmat_b64 = base64.b64encode(
            np.ascontiguousarray(xmat_safe, dtype="<f4").tobytes()
        ).decode("ascii")
        return xpos_b64, xmat_b64

    def render_webgl_frame(self) -> dict[str, Any]:
        """Pure-CPU (~0.4 ms, zero OpenGL) 3D pose, contact GRF, push/wind vector, and ghost frame."""
        with self.lock:
            st_dict = self._state.as_dict()
            if self._model is None or self._data is None:
                return {
                    "type": "policy_webgl_frame",
                    "t": time.time(),
                    "model_id": self._state.model_id,
                    "scene_epoch": self._scene_epoch,
                    "state": st_dict,
                    "environment": dict(self._env),
                    "ngeom": 0,
                    "geom_xpos_b64": "",
                    "geom_xmat_b64": "",
                    "com_xyz": None,
                    "com_vel_xyz": None,
                    "cop_xyz": None,
                    "contacts": [],
                    "joint_states": [],
                    "perturb": {"active": False, "pos": [0.0, 0.0, 0.0], "force": [0.0, 0.0, 0.0]},
                }

            wind_n = float(self._env.get("wind_n", 0.0))
            wind_rad = math.radians(float(self._env.get("wind_dir_deg", 90.0)))
            ext_f = np.array(
                [wind_n * math.cos(wind_rad), wind_n * math.sin(wind_rad), 0.0],
                dtype=np.float64,
            )
            if self._push_remaining > 0.0:
                ext_f += self._push_vec
            ext_mag = float(np.linalg.norm(ext_f))
            perturb_state: dict[str, Any] | None = None
            if ext_mag > 1e-3:
                perturb_state = {
                    "remaining_s": max(float(self._push_remaining), 0.1 if wind_n > 1e-3 else 0.0),
                    "body_id": int(self._base_body_id),
                    "force": [float(ext_f[0]), float(ext_f[1]), float(ext_f[2])],
                }

            rpy = self._state.base_rpy
            tilt_deg = round(math.degrees(math.hypot(float(rpy[0]), float(rpy[1]))), 2) if len(rpy) >= 2 else 0.0
            tel_summary = {
                "fell": bool(self._state.fell),
                "tilt_deg": tilt_deg,
                "base_z": round(float(self._state.base_z), 4),
                "left_grf_n": round(float(self._state.left_grf_n), 1),
                "right_grf_n": round(float(self._state.right_grf_n), 1),
                "total_grf_n": round(float(self._state.left_grf_n + self._state.right_grf_n), 1),
                "peak_torque_nm": round(float(self._state.peak_torque_nm), 2),
            }
            adapter = SimpleNamespace(
                lock=self.lock,
                model=self._model,
                data=self._data,
                model_id=self._state.model_id,
                _scene_epoch=self._scene_epoch,
                _wbc_root_bid=self._base_body_id,
                _prop_body_ids=set(),
                _perturb_state=perturb_state,
                telemetry=lambda: tel_summary,
            )
            frame3d = extract_3d_frame(adapter)

            payload: dict[str, Any] = {
                **frame3d,
                "type": "policy_webgl_frame",
                "t": time.time(),
                "model_id": self._state.model_id,
                "scene_epoch": self._scene_epoch,
                "environment": dict(self._env),
                "state": st_dict,
            }
            ghost = self._compute_ghost_pose_b64_locked()
            if ghost is not None:
                payload["ghost_geom_xpos_b64"] = ghost[0]
                payload["ghost_geom_xmat_b64"] = ghost[1]
            return payload

    def export_mp4(
        self,
        duration_sec: float = 5.0,
        fps: float = 24.0,
        exports_dir: Path | None = None,
        reveal_finder: bool = False,
        aspect_ratio: str = "16:9",
        camera_mode: str = "tracking",
        visual_preset: str | None = None,
        color_scheme: str | None = None,
        material_override: bool | None = None,
    ) -> dict[str, Any]:
        w, h = resolve_aspect_size(aspect_ratio)
        with self._export_lock:
            with self.lock:
                if self._session is None or self._model is None:
                    raise RuntimeError("请先加载策略")
                self._state.recording = True
                was_running = self._state.running
                was_paused = self._state.paused
                self._state.paused = True
                control_hz = float(self._meta.get("control_hz") or 50.0)
                exp_look = self.look.copy().update(
                    visual_preset=visual_preset,
                    color_scheme=color_scheme,
                    material_override=material_override,
                    camera_mode=camera_mode or "tracking",
                )
                apply_model_look(self._model, exp_look, renderer=None)
                self._tracking_lookat = None
            try:
                fps_val = max(5.0, min(float(fps), 60.0))
                dur = max(0.5, min(float(duration_sec), 30.0))
                n_frames = max(2, int(round(dur * fps_val)))
                steps_per_frame = max(1, int(round(control_hz / fps_val)))
                dt = 1.0 / fps_val
                exporter = VideoExporter(
                    prefix="policy",
                    fps=fps_val,
                    exports_dir=exports_dir or EXPORTS_DIR,
                )
                for idx in range(n_frames):
                    self.step(steps_per_frame)
                    rgb = self.render_rgb(
                        width=w,
                        height=h,
                        aspect_ratio=aspect_ratio,
                        look_override=exp_look,
                        elapsed_sec=idx * dt,
                    )
                    exporter.write_frame(rgb)
                res = exporter.close()
                if reveal_finder:
                    reveal_in_finder(exporter.path)
                out = res.as_dict()
                out.update({"aspect_ratio": aspect_ratio, **exp_look.as_dict()})
                return out
            finally:
                with self.lock:
                    self._state.recording = False
                    self._state.paused = was_paused if was_running else False
                    if self._model is not None:
                        apply_model_look(self._model, self.look, renderer=None)

    def close(self) -> None:
        self.stop()
        if self._gl_pool is not None:
            pool, self._gl_pool = self._gl_pool, None
            if self._gl_renderer is not None:
                r, self._gl_renderer = self._gl_renderer, None
                try:
                    pool.submit(r.close).result(timeout=2.0)
                except Exception:
                    pass
            pool.shutdown(wait=False)
