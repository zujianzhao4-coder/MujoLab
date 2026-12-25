"""Universal real-robot rollout log loader (.csv, .npz, LeRobot .parquet, .mcap) + demo log generator."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.registry import get_model_spec


@dataclass
class RealRobotLog:
    log_id: str
    model_id: str
    source_name: str
    timestamps: np.ndarray  # (T,) seconds
    qpos_real: np.ndarray  # (T, n_j) joint positions (rad)
    ctrl_cmd: np.ndarray  # (T, n_u) actuator commands
    joint_names: list[str]
    actuator_names: list[str]
    qvel_real: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def dt(self) -> float:
        if self.n_frames < 2:
            return 0.02
        diffs = np.diff(self.timestamps)
        pos = diffs[diffs > 1e-6]
        return float(np.median(pos)) if pos.size else 0.02

    @property
    def duration_s(self) -> float:
        return float(self.timestamps[-1] - self.timestamps[0]) if self.n_frames > 1 else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "model_id": self.model_id,
            "source_name": self.source_name,
            "frames": self.n_frames,
            "dt": round(self.dt, 5),
            "hz": round(1.0 / max(self.dt, 1e-6), 2),
            "duration_s": round(self.duration_s, 3),
            "n_joints": len(self.joint_names),
            "n_actuators": len(self.actuator_names),
            "joint_names": list(self.joint_names),
            "actuator_names": list(self.actuator_names),
            "metadata": dict(self.metadata),
        }


def _model_joint_and_actuator_names(model_id: str) -> tuple[list[str], list[str], Any]:
    import mujoco

    spec = get_model_spec(model_id)
    if spec is None or not spec.path.is_file():
        raise FileNotFoundError(f"模型不存在或文件缺失: {model_id}")
    m = mujoco.MjModel.from_xml_path(str(spec.path))
    hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    jnames: list[str] = []
    for j in range(int(m.njnt)):
        if int(m.jnt_type[j]) in hinge_slide:
            jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
            jnames.append(jn)
    anames: list[str] = []
    for a in range(int(m.nu)):
        an = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"act_{a}"
        anames.append(an)
    return jnames, anames, m


def load_real_log_bytes(
    *,
    filename: str,
    file_bytes: bytes,
    model_id: str,
    log_id: str = "real_log",
) -> RealRobotLog:
    """Parse uploaded .csv, .npz, .parquet, or .mcap real-robot trajectory log."""
    ext = Path(filename).suffix.lower()
    model_jnames, model_anames, _ = _model_joint_and_actuator_names(model_id)

    if ext == ".npz":
        with np.load(io.BytesIO(file_bytes), allow_pickle=False) as npz:
            keys = set(npz.files)
            t_key = next((k for k in ("timestamps", "t", "time") if k in keys), None)
            q_key = next((k for k in ("qpos_real", "qpos", "q", "joint_pos", "observation.state") if k in keys), None)
            u_key = next((k for k in ("ctrl_cmd", "ctrl", "cmd", "action", "actions") if k in keys), None)
            if q_key is None:
                raise ValueError(f"NPZ 缺少关节位置数组（支持 qpos_real / qpos / q），当前键: {sorted(keys)}")
            q_arr = np.asarray(npz[q_key], dtype=np.float64)
            if q_arr.ndim == 1:
                q_arr = q_arr[:, None]
            n_t = q_arr.shape[0]
            ts = np.asarray(npz[t_key], dtype=np.float64).reshape(-1) if t_key else np.arange(n_t, dtype=np.float64) * 0.02
            u_arr = np.asarray(npz[u_key], dtype=np.float64) if u_key else np.zeros((n_t, len(model_anames)), dtype=np.float64)
            if u_arr.ndim == 1:
                u_arr = u_arr[:, None]
            qv_arr = np.asarray(npz["qvel"], dtype=np.float64) if "qvel" in keys else None
            jnames = [str(x) for x in npz["joint_names"].tolist()] if "joint_names" in keys else model_jnames[: q_arr.shape[1]]
            anames = [str(x) for x in npz["actuator_names"].tolist()] if "actuator_names" in keys else model_anames[: u_arr.shape[1]]
            return RealRobotLog(
                log_id=log_id,
                model_id=model_id,
                source_name=Path(filename).name,
                timestamps=ts - ts[0],
                qpos_real=q_arr,
                ctrl_cmd=u_arr,
                joint_names=jnames,
                actuator_names=anames,
                qvel_real=qv_arr,
                metadata={"format": "npz"},
            )

    if ext == ".csv":
        text = file_bytes.decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        if not rows or not reader.fieldnames:
            raise ValueError("CSV 日志为空或缺少表头")
        cols = [c.strip() for c in reader.fieldnames if c]
        t_col = next((c for c in cols if c.lower() in ("t", "time", "timestamp", "time_s")), None)
        q_cols = [c for c in cols if c.lower().startswith(("q_", "qpos_", "pos_", "joint_")) and not c.lower().startswith("qvel_")]
        u_cols = [c for c in cols if c.lower().startswith(("u_", "ctrl_", "cmd_", "act_", "action_"))]
        if not q_cols:
            # Match exact model joint names in CSV headers
            q_cols = [c for c in cols if c in model_jnames]
        if not q_cols:
            raise ValueError("CSV 未识别到关节位置列（请使用 q_<name> / qpos_<name> 或精确 MJCF 关节名作为表头）")

        n_t = len(rows)
        ts = np.array([float(r[t_col]) for r in rows], dtype=np.float64) if t_col else np.arange(n_t, dtype=np.float64) * 0.02
        q_arr = np.array([[float(r.get(c, 0.0) or 0.0) for c in q_cols] for r in rows], dtype=np.float64)
        u_arr = (
            np.array([[float(r.get(c, 0.0) or 0.0) for c in u_cols] for r in rows], dtype=np.float64)
            if u_cols
            else np.zeros((n_t, min(len(model_anames), q_arr.shape[1])), dtype=np.float64)
        )
        jnames = [c.split("_", 1)[1] if c.lower().startswith(("q_", "qpos_", "pos_")) else c for c in q_cols]
        anames = [c.split("_", 1)[1] if c.lower().startswith(("u_", "ctrl_", "cmd_", "act_", "action_")) else c for c in u_cols] or model_anames[: u_arr.shape[1]]
        return RealRobotLog(
            log_id=log_id,
            model_id=model_id,
            source_name=Path(filename).name,
            timestamps=ts - ts[0],
            qpos_real=q_arr,
            ctrl_cmd=u_arr,
            joint_names=jnames,
            actuator_names=anames,
            metadata={"format": "csv", "columns": cols},
        )

    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("读取 LeRobot .parquet 需要安装 pyarrow（pip install -e '.[lerobot]'）") from exc
        tbl = pq.read_table(io.BytesIO(file_bytes))
        cols = set(tbl.column_names)
        if "observation.state" not in cols:
            raise ValueError("Parquet 缺少 observation.state 列")
        q_arr = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)
        u_arr = np.asarray(tbl["action"].to_pylist(), dtype=np.float64) if "action" in cols else np.zeros((q_arr.shape[0], len(model_anames)))
        ts = np.asarray(tbl["timestamp"].to_pylist(), dtype=np.float64).reshape(-1) if "timestamp" in cols else np.arange(q_arr.shape[0]) * 0.0333
        return RealRobotLog(
            log_id=log_id,
            model_id=model_id,
            source_name=Path(filename).name,
            timestamps=ts - ts[0],
            qpos_real=q_arr,
            ctrl_cmd=u_arr,
            joint_names=model_jnames[: q_arr.shape[1]],
            actuator_names=model_anames[: u_arr.shape[1]],
            metadata={"format": "lerobot_parquet"},
        )

    if ext == ".mcap":
        try:
            from mcap.reader import make_reader
        except ImportError as exc:
            raise ValueError("读取 .mcap 日志需要安装可选依赖 mcap（pip install -e '.[interop]'）") from exc
        # Parse JSON-encoded joint_state messages inside MCAP
        import json

        ts_list: list[float] = []
        q_list: list[list[float]] = []
        u_list: list[list[float]] = []
        reader = make_reader(io.BytesIO(file_bytes))
        for _schema, _channel, message in reader.iter_messages():
            try:
                obj = json.loads(message.data.decode("utf-8"))
            except Exception:
                continue
            if isinstance(obj, dict) and ("position" in obj or "qpos" in obj):
                ts_list.append(float(message.log_time) * 1e-9)
                q_list.append([float(x) for x in (obj.get("position") or obj.get("qpos"))])
                if "ctrl" in obj or "effort" in obj or "action" in obj:
                    u_list.append([float(x) for x in (obj.get("ctrl") or obj.get("action") or obj.get("effort"))])
        if not q_list:
            raise ValueError("MCAP 文件中未找到包含 position/qpos 的 JSON 关节状态消息")
        q_arr = np.asarray(q_list, dtype=np.float64)
        u_arr = np.asarray(u_list, dtype=np.float64) if len(u_list) == len(q_list) else np.zeros((q_arr.shape[0], len(model_anames)))
        ts = np.asarray(ts_list, dtype=np.float64)
        return RealRobotLog(
            log_id=log_id,
            model_id=model_id,
            source_name=Path(filename).name,
            timestamps=ts - ts[0],
            qpos_real=q_arr,
            ctrl_cmd=u_arr,
            joint_names=model_jnames[: q_arr.shape[1]],
            actuator_names=model_anames[: u_arr.shape[1]],
            metadata={"format": "mcap"},
        )

    raise ValueError(f"不支持的日志格式: {ext}（支持 .csv, .npz, .parquet, .mcap）")


def generate_demo_real_log(
    model_id: str,
    *,
    duration_s: float = 2.0,
    control_hz: float = 50.0,
    true_damping_scale: float = 1.65,
    true_armature_scale: float = 1.80,
    true_frictionloss: float = 0.60,
    true_delay_steps: int = 1,
    noise_std: float = 0.002,
    seed: int = 7,
) -> RealRobotLog:
    """Generate a physically authentic perturbed 'pseudo-real' log on a fixed-base or upright-held robot.

    Useful for instant Real2Sim SysID validation & interactive user demos before plugging in hardware.
    """
    import mujoco

    jnames, anames, m_true = _model_joint_and_actuator_names(model_id)
    if int(m_true.nu) == 0:
        raise ValueError(f"模型 {model_id} 没有关节执行器，无法生成激励日志（请先在资产台一键补充执行器）")

    # Perturb the 'true physical hardware' dynamics away from the nominal MJCF
    hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    j_qadr: list[int] = []
    j_dadr: list[int] = []
    for j in range(int(m_true.njnt)):
        if int(m_true.jnt_type[j]) in hinge_slide:
            j_qadr.append(int(m_true.jnt_qposadr[j]))
            dadr = int(m_true.jnt_dofadr[j])
            j_dadr.append(dadr)
            base_damp = float(m_true.dof_damping[dadr])
            base_arm = float(m_true.dof_armature[dadr])
            m_true.dof_damping[dadr] = max(0.05, base_damp) * float(true_damping_scale)
            m_true.dof_armature[dadr] = max(0.005, base_arm) * float(true_armature_scale)
            m_true.dof_frictionloss[dadr] = float(m_true.dof_frictionloss[dadr]) + float(true_frictionloss)

    d = mujoco.MjData(m_true)
    if int(m_true.nkey) > 0:
        mujoco.mj_resetDataKeyframe(m_true, d, 0)
    else:
        mujoco.mj_resetData(m_true, d)
    mujoco.mj_forward(m_true, d)

    has_free = int(m_true.njnt) > 0 and int(m_true.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    free_qpos0 = d.qpos[:7].copy() if has_free else None

    sim_dt = float(m_true.opt.timestep)
    ctrl_dt = 1.0 / max(10.0, float(control_hz))
    decim = max(1, int(round(ctrl_dt / max(sim_dt, 1e-5))))
    n_steps = max(25, int(round(float(duration_s) / ctrl_dt)))
    nu = int(m_true.nu)

    # Chirp / multi-sine excitation rich enough to identify damping, armature, frictionloss & delay
    rng = np.random.default_rng(seed)
    ts = np.arange(n_steps, dtype=np.float64) * (decim * sim_dt)
    ctrl_seq = np.zeros((n_steps, nu), dtype=np.float64)
    for a in range(nu):
        is_pos = (
            int(m_true.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
            and int(m_true.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
        )
        amp = 0.35 if is_pos else 12.0
        if bool(m_true.actuator_ctrllimited[a]):
            lo, hi = float(m_true.actuator_ctrlrange[a, 0]), float(m_true.actuator_ctrlrange[a, 1])
            span = 0.5 * (hi - lo)
            amp = min(amp, max(0.05, span * 0.4))
        freq1 = 0.6 + 0.13 * (a % 5)
        freq2 = 1.45 + 0.19 * (a % 3)
        phase = 0.4 * a
        sig = amp * (0.65 * np.sin(2.0 * math.pi * freq1 * ts + phase) + 0.35 * np.sin(2.0 * math.pi * freq2 * ts))
        if bool(m_true.actuator_ctrllimited[a]):
            sig = np.clip(sig, float(m_true.actuator_ctrlrange[a, 0]), float(m_true.actuator_ctrlrange[a, 1]))
        ctrl_seq[:, a] = sig

    delay = max(0, min(4, int(true_delay_steps)))
    q_rec = np.zeros((n_steps, len(j_qadr)), dtype=np.float64)
    qv_rec = np.zeros((n_steps, len(j_dadr)), dtype=np.float64)
    for k in range(n_steps):
        u_idx = max(0, k - delay)
        u = ctrl_seq[u_idx]
        for _ in range(decim):
            if has_free and free_qpos0 is not None:
                # Suspended bench-test fixture (classic hardware SysID rig)
                d.qpos[:7] = free_qpos0
                d.qvel[:6] = 0.0
            d.ctrl[:] = u
            mujoco.mj_step(m_true, d)
        q_rec[k] = d.qpos[j_qadr] + rng.normal(0.0, noise_std, size=len(j_qadr))
        qv_rec[k] = d.qvel[j_dadr]

    return RealRobotLog(
        log_id=f"demo_real_{model_id}",
        model_id=model_id,
        source_name=f"synthetic_bench_{model_id}.npz",
        timestamps=ts,
        qpos_real=q_rec,
        ctrl_cmd=ctrl_seq,
        joint_names=jnames,
        actuator_names=anames,
        qvel_real=qv_rec,
        metadata={
            "format": "synthetic_bench_demo",
            "bench_fixed_base": has_free,
            "ground_truth": {
                "damping_scale": true_damping_scale,
                "armature_scale": true_armature_scale,
                "frictionloss": true_frictionloss,
                "delay_steps": delay,
            },
        },
    )
