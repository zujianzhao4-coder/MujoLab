"""L2 true-physics Sim2Sim ONNX closed-loop policy runner (gravity = -9.81)."""

from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import EXPORTS_DIR, LOG, POLICIES_DIR, ensure_dir
from studio.core.registry import MODEL_BY_ID
from studio.core.render import OffscreenRenderer, encode_jpeg_b64, resolve_aspect_size
from studio.core.studio_look import StudioLookConfig, apply_model_look, compute_studio_camera
from studio.core.video_export import VideoExporter, reveal_in_finder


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
    history: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "t": [],
            "base_z": [],
            "pitch": [],
            "roll": [],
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
        self._left_foot_bodies: set[int] = set()
        self._right_foot_bodies: set[int] = set()
        self._qpos_idx: np.ndarray = np.zeros(0, dtype=int)
        self._dof_idx: np.ndarray = np.zeros(0, dtype=int)
        self._act_idx: np.ndarray = np.zeros(0, dtype=int)
        self._upper_act_idx: np.ndarray = np.zeros(0, dtype=int)
        self._upper_qpos_idx: np.ndarray = np.zeros(0, dtype=int)
        self._upper_dof_idx: np.ndarray = np.zeros(0, dtype=int)
        self._upper_default: np.ndarray = np.zeros(0, dtype=np.float64)
        self._act_position_mode: np.ndarray = np.zeros(0, dtype=bool)
        self._default_dof: np.ndarray = np.zeros(0, dtype=np.float64)
        self._kps: np.ndarray = np.zeros(0, dtype=np.float64)
        self._kds: np.ndarray = np.zeros(0, dtype=np.float64)
        self._tau_limit: float = 200.0
        self._action: np.ndarray = np.zeros(0, dtype=np.float32)
        self._target_q: np.ndarray = np.zeros(0, dtype=np.float64)
        self._hist_obs: list[np.ndarray] = []
        self._lstm_h: np.ndarray | None = None
        self._lstm_c: np.ndarray | None = None
        self._push_vec: np.ndarray = np.zeros(3, dtype=np.float64)
        self._push_remaining: float = 0.0
        self._substep_count: int = 0
        self._ori_sensor_id: int = -1
        self._gyro_sensor_id: int = -1
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._gl_pool: ThreadPoolExecutor | None = None
        self._gl_renderer: OffscreenRenderer | None = None
        self._gl_model_key: int | None = None
        self._tracking_lookat: np.ndarray | None = None
        self._last_frame_b64: str = ""

    # ------------------------------------------------------------------
    # policy discovery & loading
    # ------------------------------------------------------------------
    def list_policies(self) -> list[dict[str, Any]]:
        root = self.policies_dir
        if not root.exists():
            return []
        items: list[dict[str, Any]] = []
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
            spec = PolicySpec(
                policy_id=str(meta.get("policy_id") or entry.name),
                name=str(meta.get("name") or entry.name),
                model_id=str(meta.get("model_id") or "robotera_xbot_l"),
                onnx_path=onnx_files[0],
                source_repo=str(meta.get("source_repo") or ""),
                license=str(meta.get("license") or ""),
                obs_dim=int(meta.get("obs_dim") or 0),
                action_dim=int(meta.get("action_dim") or 0),
                control_hz=float(meta.get("control_hz") or 50.0),
            )
            items.append(spec.as_dict())
        return items

    def load(self, policy_id: str) -> dict[str, Any]:
        with self.lock:
            self._stop_loop()
            root = self.policies_dir
            target_entry: Path | None = None
            meta: dict[str, Any] = {}
            onnx_path: Path | None = None
            if root.exists():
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
                    if pid == policy_id:
                        target_entry = entry
                        meta = m
                        onnx_path = of[0]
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
            self._stop_loop()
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
        if model_id not in MODEL_BY_ID:
            raise KeyError(f"未知模型: {model_id}")
        spec = MODEL_BY_ID[model_id]
        if not spec.path.exists():
            raise FileNotFoundError(f"模型文件缺失: {spec.rel_path}")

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
        self._meta.setdefault("obs_dim", obs_dim)
        self._meta.setdefault("action_dim", action_dim)
        self._meta.setdefault("sim_dt", sim_dt)
        self._meta.setdefault("decimation", int(round(1.0 / (float(meta.get("control_hz") or 50.0) * sim_dt))))
        self._meta.setdefault("control_hz", 1.0 / (sim_dt * max(1, int(self._meta["decimation"]))))
        self._session = sess
        self._model = model
        self._data = mujoco.MjData(model)
        self._in_shapes = in_shapes
        self._out_shapes = out_shapes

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
        q_rel = (q - self._default_dof.astype(np.float32)) * float(meta.get("dof_pos_scale") or 1.0)
        dq_scaled = dq * float(meta.get("dof_vel_scale") or 0.05)

        quat_wxyz = self._read_quat()
        omega = self._read_gyro() * float(meta.get("ang_vel_scale") or 1.0)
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
        if adapter == "humanoid_gym" and single_dim >= 11 + 3 * n_act:
            obs[0] = sin_p
            obs[1] = cos_p
            obs[2:5] = cmd_scaled
            obs[5:5 + n_act] = q_rel
            obs[5 + n_act:5 + 2 * n_act] = dq_scaled
            obs[5 + 2 * n_act:5 + 3 * n_act] = self._action
            obs[5 + 3 * n_act:8 + 3 * n_act] = omega
            obs[8 + 3 * n_act:11 + 3 * n_act] = rpy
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
        return np.clip(obs, -clip_obs, clip_obs)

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
        self._action[:n_act] = np.clip(raw_act[:n_act], -clip_act, clip_act)
        action_scale = float(self._meta.get("action_scale") or 0.25)
        self._target_q = self._action[: len(self._qpos_idx)].astype(np.float64) * action_scale + self._default_dof

    def step(self, n_control_steps: int = 1) -> dict[str, Any]:
        """Advance ``n_control_steps`` closed-loop policy control steps."""
        import mujoco

        with self.lock:
            if self._session is None or self._model is None or self._data is None:
                raise RuntimeError("请先加载策略")
            m, d = self._model, self._data
            decimation = max(1, int(self._meta.get("decimation") or 10))
            sim_dt = float(m.opt.timestep)

            for _ in range(max(1, int(n_control_steps))):
                self._infer_action()
                for _sub in range(decimation):
                    d.xfrc_applied[:, :] = 0.0
                    if self._push_remaining > 0.0:
                        d.xfrc_applied[self._base_body_id, :3] = self._push_vec
                        self._push_remaining = max(0.0, self._push_remaining - sim_dt)

                    q = d.qpos[self._qpos_idx]
                    dq = d.qvel[self._dof_idx]
                    tau = (self._target_q - q) * self._kps - dq * self._kds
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
                            val = (self._upper_default[i] - uq[i]) * 80.0 - udq[i] * 4.0
                            if bool(m.actuator_ctrllimited[act_id]):
                                lo, hi = float(m.actuator_ctrlrange[act_id, 0]), float(m.actuator_ctrlrange[act_id, 1])
                                val = max(lo, min(hi, val))
                            d.ctrl[act_id] = val

                    mujoco.mj_step(m, d)
                    self._substep_count += 1

                self._record_telemetry()
            return self.state()

    def _record_telemetry(self) -> None:
        d = self._data
        finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
        base_z = float(d.xpos[self._base_body_id, 2]) if finite else 0.0
        rpy = _quat_wxyz_to_euler(self._read_quat()) if finite else np.zeros(3, dtype=np.float32)
        contacts = self._detect_foot_contacts() if finite else [False, False]
        fell = (not finite) or (base_z < 0.45) or (abs(float(rpy[0])) > 1.2) or (abs(float(rpy[1])) > 1.2)

        st = self._state
        st.step_count += 1
        st.sim_time = float(d.time)
        st.base_z = base_z
        st.base_rpy = [float(rpy[0]), float(rpy[1]), float(rpy[2])]
        st.finite = finite
        st.fell = fell
        st.foot_contacts = contacts

        hist = st.history
        hist["t"].append(round(st.sim_time, 4))
        hist["base_z"].append(round(base_z, 4))
        hist["pitch"].append(round(float(rpy[1]), 4))
        hist["roll"].append(round(float(rpy[0]), 4))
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
        width: int = 640,
        height: int = 480,
        aspect_ratio: str | None = None,
        look_override: StudioLookConfig | None = None,
        elapsed_sec: float = 0.0,
    ) -> np.ndarray:
        import mujoco

        active_look = look_override if look_override is not None else self.look
        key = id(model)
        if (
            self._gl_renderer is None
            or self._gl_model_key != key
            or self._gl_renderer.width != int(width)
            or self._gl_renderer.height != int(height)
        ):
            if self._gl_renderer is not None:
                self._gl_renderer.close()
            self._gl_renderer = OffscreenRenderer(model, height=int(height), width=int(width), look=active_look)
            self._gl_model_key = key
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        center = np.array([float(focus[0]), float(focus[1]), 0.85], dtype=float)
        base_cam = {"azimuth": 135.0, "elevation": -15.0, "distance_scale": 2.2, "pan": [0.0, 0.0]}
        lookat, az, el, dist_scale, smooth = compute_studio_camera(
            active_look.camera_mode,
            base_cam,
            center,
            1.15,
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
            radius=1.15,
            azimuth=az,
            elevation=el,
            distance_scale=dist_scale,
            look=active_look,
        )

    def render_rgb(
        self,
        *,
        width: int = 640,
        height: int = 480,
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
