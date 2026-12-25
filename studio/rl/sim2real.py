"""Sim2Real Readiness Gate & Hardware Deployment Bundle Exporter.

Provides:
- ``SIM2REAL_TARGETS``: Hardware deployment adapter templates (Generic ONNX,
  Robotera SDK, Unitree SDK2 DDS, ROS 2 Control).
- ``evaluate_sim2real_readiness``: 7-gate quantitative readiness evaluation
  covering ONNX integrity + dummy forward-pass finiteness, contract alignment,
  upright stability, velocity tracking, torque margin, disturbance robustness,
  and safety envelope validation.
- ``export_sim2real_bundle``: Exports a verified, self-contained ``.zip`` archive
  containing ``policy.onnx``, ``deploy_manifest.json``, ``joint_mapping.yaml``,
  a runnable standalone ``sim2real_runner.py`` (with ``SafetyGuard``,
  ``HardwareBridge``, ``DryRunMockBridge``, target adapter stub, and
  ``--self-test``), and ``VERIFICATION_REPORT.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import EXPORTS_DIR, POLICIES_DIR, ROOT_DIR, ensure_dir

DEFAULT_RL_OUTPUTS_DIR: Path = ROOT_DIR / "rl_lab" / "outputs"
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")

SIM2REAL_TARGETS: dict[str, dict[str, Any]] = {
    "generic_onnx": {
        "id": "generic_onnx",
        "name": "通用 ONNX / Python",
        "label": "通用 Python / ONNX Runtime (50Hz 标准控制环)",
        "adapter_class": "GenericOnnxBridge",
        "transport": "Python Callback / Shared Memory",
        "language": "python",
        "requirements": ["numpy", "onnxruntime"],
        "description": "标准 50Hz ONNX Runtime 控制环与 SafetyGuard，适合自定义上位机或仿真桥接。",
    },
    "robotera_sdk": {
        "id": "robotera_sdk",
        "name": "Robotera SDK",
        "label": "星动纪元 Robotera L7/XBot SDK 适配模板",
        "adapter_class": "RoboteraSDKBridge",
        "transport": "Robotera Low-Level EtherCAT / UDP SDK",
        "language": "python",
        "requirements": ["numpy", "onnxruntime", "robotera_sdk (on robot host)"],
        "description": "面向星动纪元 L7 / XBot 人形机器人的低层关节状态读取与力矩/PD 控制适配模板。",
    },
    "unitree_sdk2": {
        "id": "unitree_sdk2",
        "name": "Unitree SDK2",
        "label": "Unitree SDK2 DDS 适配模板",
        "adapter_class": "UnitreeSDK2DDSBridge",
        "transport": "CycloneDDS (rt/lowstate, rt/lowcmd)",
        "language": "python",
        "requirements": ["numpy", "onnxruntime", "unitree_sdk2py"],
        "description": "基于 Unitree SDK2 DDS 话题 (rt/lowstate / rt/lowcmd) 的低层控制适配模板。",
    },
    "ros2_control": {
        "id": "ros2_control",
        "name": "ROS 2 Control",
        "label": "ROS 2 Control / rclpy 节点适配模板",
        "adapter_class": "ROS2ControlBridge",
        "transport": "ROS 2 Topics (/joint_states, /imu/data, /effort_controllers/commands)",
        "language": "python",
        "requirements": ["numpy", "onnxruntime", "rclpy", "sensor_msgs", "std_msgs"],
        "description": "ROS 2 rclpy 控制节点模板，对接 ros2_control 关节状态、IMU 与力矩/位置指令接口。",
    },
}

_GATE_WEIGHTS: dict[str, float] = {
    "onnx_integrity": 20.0,
    "contract_alignment": 15.0,
    "upright_stability": 20.0,
    "velocity_tracking": 10.0,
    "torque_margin": 15.0,
    "disturbance_robustness": 10.0,
    "safety_envelope": 10.0,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_json_optional(path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if path is None or not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, f"{path.name} 根节点不是 JSON 对象"
        return data, None
    except Exception as exc:
        return None, f"{path.name} 解析失败: {type(exc).__name__}: {exc}"


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _format_bytes_human(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024.0 * 1024.0):.2f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024.0:.1f} KB"
    return f"{int(size_bytes)} B"


def _get_physics_fingerprint(contract: dict[str, Any]) -> dict[str, Any]:
    """Capture runtime physics & inference versions to detect silent MuJoCo drift."""
    try:
        import mujoco  # noqa: PLC0415

        mj_ver = str(getattr(mujoco, "__version__", "unknown"))
    except Exception:
        mj_ver = "unavailable"
    try:
        import onnxruntime as ort  # noqa: PLC0415

        ort_ver = str(getattr(ort, "__version__", "unknown"))
    except Exception:
        ort_ver = "unavailable"
    return {
        "mujoco_version": mj_ver,
        "onnxruntime_version": ort_ver,
        "numpy_version": str(np.__version__),
        "sim_dt": contract.get("sim_dt"),
        "decimation": contract.get("decimation"),
        "control_hz": contract.get("control_hz"),
    }


def _detect_stress_falls(stress: dict[str, Any]) -> list[dict[str, Any]]:
    """Identify stress-test scenarios where the robot fell or lost upright stability."""
    falls: list[dict[str, Any]] = []
    for sc in stress.get("scenarios") or []:
        if not isinstance(sc, dict):
            continue
        passed = bool(sc.get("passed", False))
        explicit_fell = sc.get("fell") is True
        surv_s = _as_finite_float(sc.get("survived_s"))
        target_s = _as_finite_float(sc.get("target_s"))
        tilt = _as_finite_float(sc.get("max_tilt_deg"))
        note = str(sc.get("note") or "")
        note_l = note.lower()

        early_term = (not passed) and surv_s is not None and target_s is not None and surv_s < (target_s - 0.05)
        severe_tilt = (tilt is not None and tilt >= 45.0)
        note_fell = any(tok in note_l for tok in ("倒地", "跌倒", "倾倒", "失衡", "fell"))

        if explicit_fell or early_term or severe_tilt or (not passed and note_fell):
            falls.append(
                {
                    "id": str(sc.get("id") or "unknown"),
                    "label": str(sc.get("label") or sc.get("id") or "未知工况"),
                    "survived_s": surv_s,
                    "target_s": target_s,
                    "max_tilt_deg": tilt,
                }
            )
    return falls


def _as_float_list(val: Any) -> list[float] | None:
    if not isinstance(val, (list, tuple)):
        return None
    out: list[float] = []
    for item in val:
        f = _as_finite_float(item)
        if f is None:
            return None
        out.append(f)
    return out


def validate_run_id(run_id: str) -> str:
    """Validate ``run_id`` strictly against path traversal and unsafe characters."""
    raw = str(run_id or "").strip()
    if not raw:
        raise ValueError("run_id 不能为空")
    if "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"非法 run_id（禁止路径遍历或目录分隔符）: {run_id!r}")
    if Path(raw).is_absolute():
        raise ValueError(f"非法 run_id（禁止绝对路径）: {run_id!r}")
    if not _SAFE_RUN_ID_RE.match(raw):
        raise ValueError(f"非法 run_id 格式（仅允许字母、数字、点、下划线与连字符）: {run_id!r}")
    return raw


def _safe_child_dir(base_dir: Path, clean_id: str) -> Path:
    base_resolved = base_dir.resolve()
    cand = (base_resolved / clean_id).resolve()
    if not cand.is_relative_to(base_resolved) or cand == base_resolved:
        raise ValueError(f"路径越界被拒绝: {clean_id!r}")
    return cand


def locate_policy_run(
    run_id: str,
    *,
    rl_outputs_dir: Path | None = None,
    policies_dir: Path | None = None,
) -> tuple[str, Path, dict[str, Path | None]]:
    """Safely locate a policy/run directory in ``rl_lab/outputs`` or ``policies``.

    Raises ``ValueError`` for traversal/absolute paths and ``FileNotFoundError``
    when the run directory does not exist in either search root.
    """
    clean_id = validate_run_id(run_id)
    outputs_root = Path(rl_outputs_dir) if rl_outputs_dir is not None else DEFAULT_RL_OUTPUTS_DIR
    pols_root = Path(policies_dir) if policies_dir is not None else POLICIES_DIR

    run_dir = _safe_child_dir(outputs_root, clean_id)
    pol_dir = _safe_child_dir(pols_root, clean_id)

    search_dirs: list[Path] = []
    if run_dir.is_dir():
        search_dirs.append(run_dir)
    if pol_dir.is_dir() and pol_dir not in search_dirs:
        search_dirs.append(pol_dir)

    if not search_dirs:
        raise FileNotFoundError(
            f"未找到策略或训练运行目录 '{clean_id}'（已检索 {outputs_root} 与 {pols_root}）"
        )

    primary_dir = search_dirs[0]

    def _find_first(names: tuple[str, ...]) -> Path | None:
        for d in search_dirs:
            for name in names:
                cand = d / name
                if cand.is_file():
                    return cand
        return None

    onnx_path: Path | None = None
    for d in search_dirs:
        preferred = d / "policy.onnx"
        if preferred.is_file():
            onnx_path = preferred
            break
        others = sorted(d.glob("*.onnx"))
        if others:
            onnx_path = others[0]
            break

    artifacts: dict[str, Path | None] = {
        "onnx": onnx_path,
        "meta": _find_first(("policy_meta.json", "meta.json")),
        "sim2sim_eval": _find_first(("sim2sim_eval.json",)),
        "stress_test": _find_first(("stress_test.json",)),
        "metrics_history": _find_first(("metrics_history.json",)),
    }
    return clean_id, primary_dir, artifacts


def _probe_onnx_model(onnx_path: Path | None, expected_obs_dim: int | None) -> dict[str, Any]:
    """Load ONNX model via onnxruntime and verify dummy forward pass finiteness."""
    info: dict[str, Any] = {
        "exists": False,
        "size_bytes": 0,
        "sha256": "",
        "loaded": False,
        "finite_output": False,
        "input_name": "",
        "output_name": "",
        "input_shape": None,
        "output_shape": None,
        "inferred_obs_dim": None,
        "inferred_action_dim": None,
        "forward_latency_ms": None,
        "error": "",
    }
    if onnx_path is None or not onnx_path.is_file():
        info["error"] = "缺少 policy.onnx 文件"
        return info

    info["exists"] = True
    try:
        info["size_bytes"] = int(onnx_path.stat().st_size)
        if info["size_bytes"] <= 0:
            info["error"] = "policy.onnx 文件大小为 0 字节"
            return info
        info["sha256"] = _sha256_file(onnx_path)
    except OSError as exc:
        info["error"] = f"读取 ONNX 文件失败: {exc}"
        return info

    try:
        import onnxruntime as ort  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        info["error"] = f"onnxruntime 未安装: {exc}"
        return info

    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inputs = sess.get_inputs()
        outputs = sess.get_outputs()
        if not inputs or not outputs:
            info["error"] = "ONNX 模型缺少输入或输出张量"
            return info

        in0, out0 = inputs[0], outputs[0]
        info["input_name"] = str(in0.name)
        info["output_name"] = str(out0.name)
        info["input_shape"] = [s if isinstance(s, int) else str(s) for s in (in0.shape or [])]
        info["output_shape"] = [s if isinstance(s, int) else str(s) for s in (out0.shape or [])]

        in_dim: int | None = None
        if in0.shape and isinstance(in0.shape[-1], int) and in0.shape[-1] > 0:
            in_dim = int(in0.shape[-1])
        elif expected_obs_dim and expected_obs_dim > 0:
            in_dim = int(expected_obs_dim)
        info["inferred_obs_dim"] = in_dim

        out_dim: int | None = None
        if out0.shape and isinstance(out0.shape[-1], int) and out0.shape[-1] > 0:
            out_dim = int(out0.shape[-1])
        info["inferred_action_dim"] = out_dim

        if in_dim is None:
            info["error"] = "无法推断 ONNX 输入维度"
            return info

        dummy_shape = (1, in_dim) if len(in0.shape or []) >= 2 else (in_dim,)
        dummy_obs = np.zeros(dummy_shape, dtype=np.float32)
        feed: dict[str, np.ndarray] = {in0.name: dummy_obs}
        for extra_in in inputs[1:]:
            ex_shape = tuple(int(s) if isinstance(s, int) and s > 0 else 1 for s in (extra_in.shape or [1]))
            feed[str(extra_in.name)] = np.zeros(ex_shape, dtype=np.float32)

        t0 = time.perf_counter()
        raw_out = sess.run([out0.name], feed)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        arr = np.asarray(raw_out, dtype=np.float32)

        info["loaded"] = True
        info["forward_latency_ms"] = round(float(latency_ms), 3)
        if arr.size > 0 and info["inferred_action_dim"] is None:
            info["inferred_action_dim"] = int(arr.shape[-1])
        info["finite_output"] = bool(arr.size > 0 and np.all(np.isfinite(arr)))
        if not info["finite_output"]:
            info["error"] = "零观测前向推理输出包含 NaN/Inf 或为空"
    except Exception as exc:
        info["error"] = f"ONNX 加载或前向推理失败: {type(exc).__name__}: {exc}"

    return info


def _extract_contract(meta: dict[str, Any] | None, onnx_info: dict[str, Any]) -> dict[str, Any]:
    m = meta or {}
    obs_dim = int(m.get("obs_dim") or onnx_info.get("inferred_obs_dim") or 0)
    action_dim = int(m.get("action_dim") or onnx_info.get("inferred_action_dim") or 0)
    frame_stack = int(m.get("frame_stack") or 1)
    single_obs_dim = int(m.get("single_obs_dim") or (obs_dim // frame_stack if frame_stack > 0 and obs_dim else 0))

    sim_dt = _as_finite_float(m.get("sim_dt"))
    decimation_raw = m.get("decimation")
    decimation = int(decimation_raw) if isinstance(decimation_raw, (int, float)) and not isinstance(decimation_raw, bool) and int(decimation_raw) > 0 else None
    control_hz = _as_finite_float(m.get("control_hz"))
    if control_hz is None and sim_dt and decimation:
        control_hz = round(1.0 / (sim_dt * decimation), 3)
    if sim_dt is None and control_hz and decimation:
        sim_dt = round(1.0 / (control_hz * decimation), 6)

    raw_joints = m.get("joint_names")
    joint_names = [str(j) for j in raw_joints] if isinstance(raw_joints, list) else []
    if not joint_names and action_dim > 0:
        joint_names = [f"joint_{i}" for i in range(action_dim)]

    kps = _as_float_list(m.get("kps") if m.get("kps") is not None else m.get("kp"))
    kds = _as_float_list(m.get("kds") if m.get("kds") is not None else m.get("kd"))
    default_dof_pos = _as_float_list(
        m.get("default_dof_pos") if m.get("default_dof_pos") is not None else m.get("default_joint_pos")
    )

    raw_action_scale = m.get("action_scale")
    if isinstance(raw_action_scale, list):
        action_scale: float | list[float] | None = _as_float_list(raw_action_scale)
    else:
        action_scale = _as_finite_float(raw_action_scale)
    clip_actions = _as_finite_float(m.get("clip_actions"))
    clip_obs = _as_finite_float(m.get("clip_obs"))
    tau_limit = _as_finite_float(m.get("tau_limit"))
    cmd_scale = _as_float_list(m.get("cmd_scale")) or [2.0, 2.0, 1.0]
    cmd_default = _as_float_list(m.get("cmd_default")) or [0.0, 0.0, 0.0]

    action_mode = str(m.get("action_mode") or ("residual_ref" if str(m.get("obs_adapter") or "") == "mimic_tracking" else "default_offset"))
    ref_motion_file = str(m.get("ref_motion_file") or m.get("ref_motion") or "").strip()
    lookahead_raw = m.get("lookahead_steps")
    lookahead_steps = int(lookahead_raw) if isinstance(lookahead_raw, (int, float)) and not isinstance(lookahead_raw, bool) and int(lookahead_raw) > 0 else 5

    # Resolve per-joint hardware torque limits from MJCF XML (never blindly clip wrist/ankle at 350 Nm)
    default_tau = float(tau_limit) if (tau_limit and tau_limit > 0) else 350.0
    per_joint_tau: list[float] = []
    xml_tau_map: dict[str, float] = {}
    try:
        from studio.core.registry import MODEL_BY_ID  # noqa: PLC0415

        spec = MODEL_BY_ID.get(str(m.get("model_id") or "robotera_l7"))
        if spec is not None and spec.path.exists():
            import mujoco  # noqa: PLC0415

            mj_m = mujoco.MjModel.from_xml_path(str(spec.path))
            for a in range(int(mj_m.nu)):
                if int(mj_m.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                    continue
                jid = int(mj_m.actuator_trnid[a, 0])
                jname = mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_JOINT, jid)
                if not jname:
                    continue
                lim = 0.0
                if bool(mj_m.actuator_forcelimited[a]):
                    lim = max(abs(float(mj_m.actuator_forcerange[a, 0])), abs(float(mj_m.actuator_forcerange[a, 1])))
                elif bool(mj_m.actuator_ctrllimited[a]):
                    gear = abs(float(mj_m.actuator_gear[a, 0])) or 1.0
                    lim = max(abs(float(mj_m.actuator_ctrlrange[a, 0])), abs(float(mj_m.actuator_ctrlrange[a, 1]))) * gear
                if lim > 0.0:
                    xml_tau_map[jname] = round(min(lim, default_tau), 2)
    except Exception:
        xml_tau_map = {}

    for jn in joint_names:
        if jn in xml_tau_map:
            per_joint_tau.append(xml_tau_map[jn])
        else:
            low_jn = jn.lower()
            if "wrist" in low_jn or "elbow_yaw" in low_jn:
                per_joint_tau.append(min(35.0, default_tau))
            elif "ankle" in low_jn:
                per_joint_tau.append(min(50.0, default_tau))
            elif "shoulder" in low_jn or "elbow" in low_jn:
                per_joint_tau.append(min(95.0, default_tau))
            elif "hip_yaw" in low_jn:
                per_joint_tau.append(min(100.0, default_tau))
            else:
                per_joint_tau.append(round(default_tau, 2))

    return {
        "policy_id": str(m.get("policy_id") or ""),
        "name": str(m.get("name") or ""),
        "model_id": str(m.get("model_id") or "robotera_l7"),
        "obs_adapter": str(m.get("obs_adapter") or "unitree_rl_gym"),
        "action_mode": action_mode,
        "ref_motion_file": ref_motion_file,
        "lookahead_steps": lookahead_steps,
        "obs_dim": obs_dim,
        "single_obs_dim": single_obs_dim,
        "frame_stack": frame_stack,
        "action_dim": action_dim,
        "control_hz": control_hz,
        "sim_dt": sim_dt,
        "decimation": decimation,
        "cycle_time": _as_finite_float(m.get("cycle_time")) or 0.70,
        "action_scale": action_scale,
        "ang_vel_scale": _as_finite_float(m.get("ang_vel_scale")) or 0.25,
        "lin_vel_scale": _as_finite_float(m.get("lin_vel_scale")) or 2.0,
        "dof_pos_scale": _as_finite_float(m.get("dof_pos_scale")) or 1.0,
        "dof_vel_scale": _as_finite_float(m.get("dof_vel_scale")) or 0.05,
        "cmd_scale": cmd_scale,
        "cmd_default": cmd_default,
        "clip_obs": clip_obs,
        "clip_actions": clip_actions,
        "tau_limit": tau_limit,
        "per_joint_torque_limits": per_joint_tau,
        "joint_names": joint_names,
        "default_dof_pos": default_dof_pos,
        "kps": kps,
        "kds": kds,
        "base_body": str(m.get("base_body") or "pelvis"),
        "left_foot_body": str(m.get("left_foot_body") or "left_ankle_roll_link"),
        "right_foot_body": str(m.get("right_foot_body") or "right_ankle_roll_link"),
        "has_meta": meta is not None,
    }


def evaluate_sim2real_readiness(
    run_id: str,
    *,
    rl_outputs_dir: Path | None = None,
    policies_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the 7-gate Sim2Real Readiness assessment for a trained run or installed policy."""
    clean_id, primary_dir, artifacts = locate_policy_run(
        run_id,
        rl_outputs_dir=rl_outputs_dir,
        policies_dir=policies_dir,
    )

    meta, meta_err = _read_json_optional(artifacts["meta"])
    sim2sim, _ = _read_json_optional(artifacts["sim2sim_eval"])
    stress, _ = _read_json_optional(artifacts["stress_test"])

    expected_obs_dim = int(meta["obs_dim"]) if isinstance(meta, dict) and isinstance(meta.get("obs_dim"), int) else None
    onnx_info = _probe_onnx_model(artifacts["onnx"], expected_obs_dim)
    contract = _extract_contract(meta, onnx_info)

    gates: list[dict[str, Any]] = []
    recommendations: list[str] = []

    # ------------------------------------------------------------------
    # Gate 1: onnx_integrity
    # ------------------------------------------------------------------
    if onnx_info["loaded"] and onnx_info["finite_output"]:
        lat_ms = onnx_info["forward_latency_ms"]
        lat_txt = f"{lat_ms:.2f} ms" if isinstance(lat_ms, (int, float)) else "正常"
        gates.append(
            {
                "id": "onnx_integrity",
                "name": "ONNX 完整性与前向推理校验",
                "status": "pass",
                "measured": {
                    "size_bytes": onnx_info["size_bytes"],
                    "sha256_prefix": onnx_info["sha256"][:16],
                    "forward_latency_ms": onnx_info["forward_latency_ms"],
                    "finite_output": True,
                },
                "measured_display": f"{_format_bytes_human(onnx_info['size_bytes'])} · 前向 {lat_txt} · 输出全有限",
                "threshold": "文件存在、ONNX Runtime 可加载且零观测前向输出全有限",
                "threshold_display": "ONNX 可加载且前向输出全有限",
                "detail": (
                    f"policy.onnx ({onnx_info['size_bytes']} B, sha256:{onnx_info['sha256'][:12]}…) "
                    f"加载成功，前向推理耗时 {onnx_info['forward_latency_ms']} ms，输出全有限。"
                ),
                "fix_action": None,
            }
        )
    else:
        gates.append(
            {
                "id": "onnx_integrity",
                "name": "ONNX 完整性与前向推理校验",
                "status": "fail",
                "measured": {
                    "exists": onnx_info["exists"],
                    "size_bytes": onnx_info["size_bytes"],
                    "loaded": onnx_info["loaded"],
                    "finite_output": onnx_info["finite_output"],
                },
                "measured_display": "缺少 ONNX 文件" if not onnx_info["exists"] else "ONNX 加载或前向推理失败",
                "threshold": "文件存在、ONNX Runtime 可加载且零观测前向输出全有限",
                "threshold_display": "ONNX 可加载且前向输出全有限",
                "detail": onnx_info["error"] or "ONNX 校验失败",
                "fix_action": None,
            }
        )
        recommendations.append("重新导出或修复 policy.onnx，确保可在 ONNX Runtime CPU 上完成有限值前向推理。")

    # ------------------------------------------------------------------
    # Gate 2: contract_alignment
    # ------------------------------------------------------------------
    contract_issues: list[str] = []
    contract_warns: list[str] = []
    if meta is None:
        contract_issues.append(meta_err or "缺少 policy_meta.json")
    else:
        if contract["obs_dim"] <= 0 or contract["action_dim"] <= 0:
            contract_issues.append("policy_meta.json 缺少有效的 obs_dim 或 action_dim")
        if onnx_info["loaded"]:
            if onnx_info["inferred_obs_dim"] is not None and onnx_info["inferred_obs_dim"] != contract["obs_dim"]:
                contract_issues.append(
                    f"ONNX 输入维度 ({onnx_info['inferred_obs_dim']}) 与 meta.obs_dim ({contract['obs_dim']}) 不一致"
                )
            if onnx_info["inferred_action_dim"] is not None and onnx_info["inferred_action_dim"] != contract["action_dim"]:
                contract_issues.append(
                    f"ONNX 输出维度 ({onnx_info['inferred_action_dim']}) 与 meta.action_dim ({contract['action_dim']}) 不一致"
                )
        if contract["control_hz"] is None or contract["control_hz"] <= 0:
            contract_issues.append("缺少有效的 control_hz")
        if contract["sim_dt"] is not None and contract["decimation"] is not None and contract["control_hz"]:
            expected_hz = 1.0 / (contract["sim_dt"] * contract["decimation"])
            if abs(expected_hz - contract["control_hz"]) > max(0.05, 0.01 * contract["control_hz"]):
                contract_issues.append(
                    f"控制频率不一致: control_hz={contract['control_hz']}Hz, 1/(sim_dt*decimation)={expected_hz:.2f}Hz"
                )
        else:
            contract_warns.append("sim_dt 或 decimation 未在 policy_meta.json 中显式声明")

        if contract["single_obs_dim"] > 0 and contract["frame_stack"] > 0:
            if contract["single_obs_dim"] * contract["frame_stack"] != contract["obs_dim"]:
                contract_issues.append(
                    f"帧堆叠维度不一致: {contract['single_obs_dim']}×{contract['frame_stack']} != {contract['obs_dim']}"
                )

        if contract["action_dim"] > 0:
            for field_name, seq in (
                ("joint_names", contract["joint_names"]),
                ("kps", contract["kps"]),
                ("kds", contract["kds"]),
                ("default_dof_pos", contract["default_dof_pos"]),
            ):
                if seq is not None and len(seq) != contract["action_dim"]:
                    contract_issues.append(
                        f"{field_name} 长度 ({len(seq)}) 与 action_dim ({contract['action_dim']}) 不一致"
                    )

    hz_disp = f"{contract['control_hz']:.0f} Hz" if contract["control_hz"] else "频率未定义"
    if contract_issues:
        c_status = "fail"
        c_detail = "；".join(contract_issues)
        c_measured_disp = (
            "缺少策略元信息"
            if meta is None
            else f"观测 {contract['obs_dim']} 维 · 动作 {contract['action_dim']} 维 · {hz_disp}（存在冲突）"
        )
        recommendations.append(f"修复观测/动作/控制周期契约冲突：{c_detail}。")
    elif contract_warns:
        c_status = "warn"
        c_detail = "；".join(contract_warns)
        c_measured_disp = f"观测 {contract['obs_dim']} 维 · 动作 {contract['action_dim']} 维 · {hz_disp}（缺少步长声明）"
        recommendations.append("在 policy_meta.json 中补全 sim_dt 与 decimation 字段以确保真机时序严格一致。")
    else:
        c_status = "pass"
        c_detail = (
            f"obs_dim={contract['obs_dim']} ({contract['single_obs_dim']}×{contract['frame_stack']}), "
            f"action_dim={contract['action_dim']}, control_hz={contract['control_hz']}Hz "
            f"(sim_dt={contract['sim_dt']}s × decimation={contract['decimation']}) 全部对齐。"
        )
        c_measured_disp = f"观测 {contract['obs_dim']} 维 · 动作 {contract['action_dim']} 维 · {hz_disp}"
    gates.append(
        {
            "id": "contract_alignment",
            "name": "观测/动作/控制周期契约对齐",
            "status": c_status,
            "measured": {
                "obs_dim": contract["obs_dim"],
                "action_dim": contract["action_dim"],
                "control_hz": contract["control_hz"],
                "sim_dt": contract["sim_dt"],
                "decimation": contract["decimation"],
            },
            "measured_display": c_measured_disp,
            "threshold": "ONNX I/O 维度、joint 映射与 control_hz = 1/(sim_dt·decimation) 严格匹配",
            "threshold_display": "ONNX 维度、关节映射与控制周期一致",
            "detail": c_detail,
            "fix_action": None,
        }
    )

    # ------------------------------------------------------------------
    # Gate 3: upright_stability
    # ------------------------------------------------------------------
    unperturbed = sim2sim.get("unperturbed") if isinstance(sim2sim, dict) and isinstance(sim2sim.get("unperturbed"), dict) else {}
    fell_val = unperturbed.get("fell")
    max_tilt = _as_finite_float(unperturbed.get("max_tilt_deg"))
    mean_tilt = _as_finite_float(unperturbed.get("mean_tilt_deg"))
    survived_full = unperturbed.get("survived_full")
    survived_sec = _as_finite_float(unperturbed.get("survived_sec"))
    target_sec = _as_finite_float(unperturbed.get("target_sec"))

    # Fallback to stress_test nominal scenario if sim2sim_eval is missing
    if fell_val is None and max_tilt is None and isinstance(stress, dict):
        for sc in stress.get("scenarios") or []:
            if isinstance(sc, dict) and sc.get("id") == "nominal":
                fell_val = not bool(sc.get("passed", False))
                max_tilt = _as_finite_float(sc.get("max_tilt_deg"))
                survived_sec = _as_finite_float(sc.get("survived_s"))
                target_sec = _as_finite_float(sc.get("target_s"))
                survived_full = bool(sc.get("passed", False))
                break

    if fell_val is None and max_tilt is None:
        gates.append(
            {
                "id": "upright_stability",
                "name": "直立稳定性与躯干倾角",
                "status": "warn",
                "measured": None,
                "measured_display": "尚未运行 Sim2Sim 评测",
                "threshold": "fell == False 且 max_tilt_deg < 25°",
                "threshold_display": "无跌倒且峰值倾角 < 25°",
                "detail": "尚未找到 sim2sim_eval.json 稳定性评测记录，建议先运行 Sim2Sim 闭环验证。",
                "fix_action": "run_eval",
            }
        )
        recommendations.append("部署前请先执行 run_sim2sim_evaluation 验证无扰动直立稳定性与躯干倾角。")
    else:
        fell_bool = bool(fell_val)
        tilt_disp = f"{max_tilt:.1f}°" if max_tilt is not None else "未知"
        surv_disp = (
            f" · 存活 {survived_sec:.1f}/{target_sec:.1f} s"
            if (survived_sec is not None and target_sec is not None)
            else (f" · 存活 {survived_sec:.1f} s" if survived_sec is not None else "")
        )
        u_measured_disp = f"{'发生跌倒' if fell_bool else '未跌倒'} · 最大倾角 {tilt_disp}{surv_disp}"
        if fell_bool or (max_tilt is not None and max_tilt >= 25.0):
            u_status = "fail"
            u_detail = (
                f"闭环仿真出现跌倒或超限倾角 (fell={fell_bool}, max_tilt={max_tilt}°, "
                f"survived={survived_sec}/{target_sec}s)。"
            )
            recommendations.append("禁止上机部署：先修复策略摔倒/倾角超限问题（检查 w_upright、默认关节位与 PD 阻尼）。")
        elif survived_full is False:
            u_status = "warn"
            u_detail = f"未完成目标仿真时长 (survived={survived_sec}/{target_sec}s, max_tilt={max_tilt}°)。"
            recommendations.append("延长 Sim2Sim 验证周期并确认全程无跌倒后再导出硬件部署包。")
        else:
            u_status = "pass"
            u_detail = (
                f"无跌倒 (fell=False)，最大躯干倾角 {max_tilt}° (< 25°)"
                + (f"，平均倾角 {mean_tilt}°" if mean_tilt is not None else "")
                + (f"，稳定运行 {survived_sec}s。" if survived_sec is not None else "。")
            )
        gates.append(
            {
                "id": "upright_stability",
                "name": "直立稳定性与躯干倾角",
                "status": u_status,
                "measured": {
                    "fell": fell_bool,
                    "max_tilt_deg": max_tilt,
                    "mean_tilt_deg": mean_tilt,
                    "survived_sec": survived_sec,
                    "target_sec": target_sec,
                },
                "measured_display": u_measured_disp,
                "threshold": "fell == False 且 max_tilt_deg < 25°",
                "threshold_display": "无跌倒且峰值倾角 < 25°",
                "detail": u_detail,
                "fix_action": "run_eval" if sim2sim is None else None,
            }
        )

    # ------------------------------------------------------------------
    # Gate 4: velocity_tracking (or mimic motion fidelity when obs_adapter == mimic_tracking)
    # ------------------------------------------------------------------
    vel_err = _as_finite_float(unperturbed.get("mean_vel_err_mps"))
    if vel_err is None and isinstance(meta, dict) and isinstance(meta.get("final_metrics"), dict):
        vel_err = _as_finite_float(meta["final_metrics"].get("vel_err"))
    cmd_vel = sim2sim.get("cmd_vel") if isinstance(sim2sim, dict) and isinstance(sim2sim.get("cmd_vel"), dict) else {}
    cmd_vx = _as_finite_float(cmd_vel.get("vx"))
    cmd_vy = _as_finite_float(cmd_vel.get("vy"))
    cmd_speed = math.hypot(cmd_vx or 0.0, cmd_vy or 0.0) if (cmd_vx is not None or cmd_vy is not None) else None
    motion_fidelity = sim2sim.get("motion_fidelity") if isinstance(sim2sim, dict) and isinstance(sim2sim.get("motion_fidelity"), dict) else None
    mimic_verdict = str((motion_fidelity or {}).get("pass_verdict") or (sim2sim or {}).get("pass_verdict") or "").strip().upper()

    if motion_fidelity is not None and mimic_verdict in ("UNDER_AMPLITUDE", "FELL", "FAILED", "POOR"):
        lat_pct = _as_finite_float(
            motion_fidelity.get("lat_travel_ratio_pct")
            if motion_fidelity.get("lat_travel_ratio_pct") is not None
            else motion_fidelity.get("lateral_travel_pct")
        )
        foot_pct = _as_finite_float(
            motion_fidelity.get("foot_lift_ratio_pct")
            if motion_fidelity.get("foot_lift_ratio_pct") is not None
            else motion_fidelity.get("right_foot_lift_pct")
        )
        lower_pct = _as_finite_float(
            motion_fidelity.get("lower_span_ratio_pct")
            if motion_fidelity.get("lower_span_ratio_pct") is not None
            else motion_fidelity.get("lower_span_pct")
        )
        detail_parts = [f"动作保真度判定为 {mimic_verdict}"]
        if foot_pct is not None:
            detail_parts.append(f"抬脚幅值 {foot_pct:.1f}%")
        if lat_pct is not None:
            detail_parts.append(f"横向位移 {lat_pct:.1f}%")
        if lower_pct is not None:
            detail_parts.append(f"下肢关节幅值 {lower_pct:.1f}%")
        v_detail = "，".join(detail_parts) + "（存在原地站桩或动作幅值严重不足）。"
        recommendations.append(f"动作追踪未达标（{mimic_verdict}）：请提高足端抬高与轨迹跟踪奖励权重并重新训练。")
        gates.append(
            {
                "id": "velocity_tracking",
                "name": "速度指令 / 动作轨迹追踪精度",
                "status": "fail",
                "measured": {
                    "pass_verdict": mimic_verdict,
                    "right_foot_lift_pct": foot_pct,
                    "lateral_travel_pct": lat_pct,
                    "lower_span_pct": lower_pct,
                    "mean_vel_err_mps": round(vel_err, 4) if vel_err is not None else None,
                },
                "measured_display": f"动作保真度 {mimic_verdict}" + (f" · 抬脚 {foot_pct:.1f}%" if foot_pct is not None else ""),
                "threshold": "动作保真度达标（非 UNDER_AMPLITUDE / FELL）且速度误差 ≤ 0.25 m/s",
                "threshold_display": "动作保真度达标且无原地站桩",
                "detail": v_detail,
                "fix_action": "run_eval",
            }
        )
    elif vel_err is None:
        gates.append(
            {
                "id": "velocity_tracking",
                "name": "速度指令追踪精度",
                "status": "warn",
                "measured": None,
                "measured_display": "未采集速度误差",
                "threshold": "mean_vel_err <= 0.25 m/s (pass), <= 0.60 m/s (warn)",
                "threshold_display": "速度误差 ≤ 0.25 m/s（警戒 ≤ 0.60 m/s）",
                "detail": "缺少速度追踪误差记录（mean_vel_err_mps）。",
                "fix_action": "run_eval",
            }
        )
        recommendations.append("运行带速度指令的 Sim2Sim 评测以量化速度追踪误差。")
    else:
        if vel_err <= 0.25:
            v_status = "pass"
            v_detail = f"速度追踪误差 {vel_err:.4f} m/s（<= 0.25 m/s，追踪精度良好）。"
        elif vel_err <= 0.60:
            v_status = "warn"
            v_detail = (
                f"速度追踪误差 {vel_err:.4f} m/s（介于 0.25~0.60 m/s"
                + (f"，指令速度 {cmd_speed:.2f} m/s" if cmd_speed is not None else "")
                + "，存在一定追踪滞后）。"
            )
            recommendations.append(
                f"速度追踪误差偏高 ({vel_err:.3f} m/s)：建议通过 Eureka 提升 w_lin_vel / w_vel_progress 或微调步态相位奖励。"
            )
        else:
            v_status = "fail"
            v_detail = f"速度追踪误差过大 ({vel_err:.4f} m/s > 0.60 m/s)，策略未有效响应速度指令。"
            recommendations.append("速度追踪严重偏差（> 0.60 m/s），建议重新训练并检查速度指令缩放 cmd_scale。")
        cmd_disp = f" · 指令 {cmd_speed:.2f} m/s" if cmd_speed is not None else ""
        gates.append(
            {
                "id": "velocity_tracking",
                "name": "速度指令追踪精度",
                "status": v_status,
                "measured": {
                    "mean_vel_err_mps": round(vel_err, 4),
                    "cmd_speed_mps": round(cmd_speed, 3) if cmd_speed is not None else None,
                },
                "measured_display": f"误差 {vel_err:.3f} m/s{cmd_disp}",
                "threshold": "mean_vel_err <= 0.25 m/s (pass), <= 0.60 m/s (warn)",
                "threshold_display": "速度误差 ≤ 0.25 m/s（警戒 ≤ 0.60 m/s）",
                "detail": v_detail,
                "fix_action": "run_eval" if sim2sim is None else None,
            }
        )

    # ------------------------------------------------------------------
    # Gate 5: torque_margin
    # ------------------------------------------------------------------
    tau_limit = contract["tau_limit"] if (contract["tau_limit"] and contract["tau_limit"] > 0) else 350.0
    torque_rms_vals: list[float] = []
    torque_sat_vals: list[float] = []
    peak_torque_nm = _as_finite_float(unperturbed.get("peak_torque_nm"))

    u_rms = _as_finite_float(unperturbed.get("mean_torque_rms_nm"))
    if u_rms is not None:
        torque_rms_vals.append(u_rms)
    u_sat = _as_finite_float(unperturbed.get("torque_sat_pct"))
    if u_sat is not None:
        torque_sat_vals.append(u_sat)

    if isinstance(stress, dict):
        for sc in stress.get("scenarios") or []:
            if not isinstance(sc, dict):
                continue
            sc_rms = _as_finite_float(sc.get("torque_rms_nm"))
            sc_sat = _as_finite_float(sc.get("torque_sat_pct"))
            sc_peak = _as_finite_float(sc.get("peak_torque_nm"))
            if sc_rms is not None:
                torque_rms_vals.append(sc_rms)
            if sc_sat is not None:
                torque_sat_vals.append(sc_sat)
            if sc_peak is not None:
                peak_torque_nm = max(peak_torque_nm or 0.0, sc_peak)

    if not torque_rms_vals and not torque_sat_vals and peak_torque_nm is None:
        gates.append(
            {
                "id": "torque_margin",
                "name": "关节力矩余量与饱和率",
                "status": "warn",
                "measured": {"tau_limit_nm": tau_limit},
                "measured_display": f"未采集力矩（上限 {tau_limit:.0f} N·m）",
                "threshold": "< 85% tau_limit (pass), 85~95% (warn), > 95% (fail)",
                "threshold_display": "力矩利用率 < 85%（警戒 85~95%）",
                "detail": "缺少力矩遥测数据，无法核验峰值力矩裕度。",
                "fix_action": "run_eval" if sim2sim is None else ("run_stress" if stress is None else None),
            }
        )
        recommendations.append("先运行 Sim2Sim/压力测试以获取关节力矩 RMS 与饱和率。")
    else:
        max_rms = max(torque_rms_vals) if torque_rms_vals else 0.0
        max_sat_pct = max(torque_sat_vals) if torque_sat_vals else 0.0
        # Use measured peak torque when available; otherwise estimate conservative peak (2.5x RMS)
        est_peak_nm = peak_torque_nm if peak_torque_nm is not None else round(max_rms * 2.5, 2)
        util_pct = round(max((est_peak_nm / tau_limit) * 100.0, max_sat_pct), 2)

        if util_pct < 85.0:
            t_status = "pass"
            t_detail = (
                f"力矩利用率 {util_pct:.1f}% (< 85% of {tau_limit:.0f} N·m)，"
                f"最大 RMS={max_rms:.2f} N·m，估算/实测峰值={est_peak_nm:.1f} N·m，饱和率={max_sat_pct:.1f}%。"
            )
        elif util_pct <= 95.0:
            t_status = "warn"
            t_detail = (
                f"力矩利用率偏高 ({util_pct:.1f}%，处于 85~95% 警戒区间)，"
                f"峰值={est_peak_nm:.1f} / {tau_limit:.0f} N·m，饱和率={max_sat_pct:.1f}%。"
            )
            recommendations.append("降低 Kp 或提高 w_torque 正则权重，为实机执行器留出至少 15% 力矩安全余量。")
        else:
            t_status = "fail"
            t_detail = (
                f"力矩余量不足 ({util_pct:.1f}% > 95% of {tau_limit:.0f} N·m)，存在执行器饱和与过流风险。"
            )
            recommendations.append("禁止上机：执行器力矩超出 95% 上限，请降低 action_scale / Kp 并重训。")

        gates.append(
            {
                "id": "torque_margin",
                "name": "关节力矩余量与饱和率",
                "status": t_status,
                "measured": {
                    "utilization_pct": util_pct,
                    "max_torque_rms_nm": round(max_rms, 2),
                    "peak_or_est_torque_nm": round(est_peak_nm, 2),
                    "max_torque_sat_pct": round(max_sat_pct, 2),
                    "tau_limit_nm": round(tau_limit, 2),
                },
                "measured_display": f"利用率 {util_pct:.1f}% · 峰值 {est_peak_nm:.1f}/{tau_limit:.0f} N·m · RMS {max_rms:.1f} N·m",
                "threshold": "< 85% tau_limit (pass), 85~95% (warn), > 95% (fail)",
                "threshold_display": "力矩利用率 < 85%（警戒 85~95%）",
                "detail": t_detail,
                "fix_action": None,
            }
        )

    # ------------------------------------------------------------------
    # Gate 6: disturbance_robustness
    # ------------------------------------------------------------------
    max_push_n = _as_finite_float(sim2sim.get("max_survived_push_n")) if isinstance(sim2sim, dict) else None
    if isinstance(stress, dict):
        passed_cnt = int(stress.get("passed_count") or 0)
        total_cnt = int(stress.get("total_count") or len(stress.get("scenarios") or []))
        pass_ratio = (passed_cnt / total_cnt) if total_cnt > 0 else 0.0
        stress_verdict = str(stress.get("verdict") or "").strip().upper()
        fallen_scenarios = _detect_stress_falls(stress)

        push_scenario_ok = True
        for sc in stress.get("scenarios") or []:
            if isinstance(sc, dict) and "push" in str(sc.get("id") or "").lower():
                push_scenario_ok = bool(sc.get("passed", False))
                break

        if stress_verdict == "NOT_READY" or len(fallen_scenarios) > 0:
            d_status = "fail"
            if fallen_scenarios:
                fall_descs = []
                for fs in fallen_scenarios:
                    t_part = f"在 {fs['survived_s']:.2f}s " if fs["survived_s"] is not None else ""
                    tilt_part = f"（峰值倾角 {fs['max_tilt_deg']:.1f}°）" if fs["max_tilt_deg"] is not None else ""
                    fall_descs.append(f"{fs['label']}{t_part}失衡倒地{tilt_part}")
                d_detail = (
                    f"压力测试未通过（通过 {passed_cnt}/{total_cnt}，结论 {stress_verdict or 'FAILED'}）："
                    + "；".join(fall_descs)
                    + "。"
                )
                first_f = fallen_scenarios[0]
                t_tag = f" ({first_f['survived_s']:.2f}s)" if first_f["survived_s"] is not None else ""
                d_measured_disp = f"压测 {passed_cnt}/{total_cnt} · {first_f['label']} 倒地{t_tag}"
            else:
                d_detail = f"压力测试结论为 NOT_READY（通过 {passed_cnt}/{total_cnt}，侧推通过={push_scenario_ok}），禁止直接上机。"
                d_measured_disp = f"压测 {passed_cnt}/{total_cnt} 通过 · 结论未就绪"
            recommendations.append("禁止上机：压力测试存在跌倒或 NOT_READY 结论，请针对失败工况（延迟/负重/低摩擦/推击）加强域随机化并重测。")
        elif total_cnt > 0 and pass_ratio >= 0.8 and push_scenario_ok:
            d_status = "pass"
            d_detail = (
                f"5 维压力测试通过 {passed_cnt}/{total_cnt} 项（含强侧推抗扰且全程无跌倒）"
                + (f"，最大抗推冲量 {max_push_n:.0f} N。" if max_push_n is not None else "。")
            )
            push_disp = f" · 抗推 {max_push_n:.0f} N" if max_push_n is not None else ""
            d_measured_disp = f"压测 {passed_cnt}/{total_cnt} 全程直立通过{push_disp}"
        elif total_cnt > 0 and pass_ratio >= 0.5:
            d_status = "warn"
            d_detail = f"压力测试部分通过 ({passed_cnt}/{total_cnt}，全程无跌倒，存在轻微性能退化)。"
            d_measured_disp = f"压测 {passed_cnt}/{total_cnt} 通过（无跌倒·有降级）"
            recommendations.append("针对未满分通过的压力测试工况加强域随机化后再实机测试。")
        else:
            d_status = "fail"
            d_detail = f"压力测试未达标 ({passed_cnt}/{total_cnt}，侧推通过={push_scenario_ok})。"
            d_measured_disp = f"压测仅 {passed_cnt}/{total_cnt} 通过"
            recommendations.append("策略抗扰能力不足，需增大训练域随机化与外力推击幅度。")

        # Surface any bottlenecks recorded in stress_test.json
        for b in stress.get("bottlenecks") or []:
            b_str = str(b).strip()
            if b_str and b_str not in recommendations:
                recommendations.append(f"压力测试提示：{b_str}")

        gates.append(
            {
                "id": "disturbance_robustness",
                "name": "外力抗扰与域随机化鲁棒性",
                "status": d_status,
                "measured": {
                    "stress_test_present": True,
                    "passed_count": passed_cnt,
                    "total_count": total_cnt,
                    "verdict": stress.get("verdict"),
                    "fallen_scenarios": fallen_scenarios,
                    "max_survived_push_n": max_push_n,
                },
                "measured_display": d_measured_disp,
                "threshold": "stress_test.json 全部无跌倒、结论非 NOT_READY 且多工况通过率 >= 80%",
                "threshold_display": "5 维压测无跌倒且通过率 ≥ 80%",
                "detail": d_detail,
                "fix_action": "run_stress" if d_status == "fail" else None,
            }
        )
    else:
        if max_push_n is not None and max_push_n <= 0.0:
            d_status = "fail"
            d_detail = "未运行 stress_test.json，且 Sim2Sim 推击扫描最大抗推力为 0 N。"
            d_measured_disp = "未运行 5 维压测 · 抗推扫描 0 N"
            recommendations.append("策略无法承受最小推击扰动（0 N），需先恢复基本平衡控制并完成压力测试。")
        else:
            d_status = "warn"
            d_detail = (
                "尚未运行 stress_test.json 综合抗扰压力测试"
                + (f"（Sim2Sim 推击扫描已记录 max_survived_push_n={max_push_n:.0f} N）。" if max_push_n is not None else "。")
            )
            d_measured_disp = (
                f"未运行 5 维压测 · 抗推扫描 {max_push_n:.0f} N"
                if max_push_n is not None
                else "尚未运行 5 维压力测试"
            )
            recommendations.append("建议运行 5 维压力测试（侧推/低摩擦/负重/20ms 延迟）并生成 stress_test.json。")
        gates.append(
            {
                "id": "disturbance_robustness",
                "name": "外力抗扰与域随机化鲁棒性",
                "status": d_status,
                "measured": {
                    "stress_test_present": False,
                    "max_survived_push_n": max_push_n,
                },
                "measured_display": d_measured_disp,
                "threshold": "stress_test.json 全部无跌倒、结论非 NOT_READY 且多工况通过率 >= 80%",
                "threshold_display": "5 维压测无跌倒且通过率 ≥ 80%",
                "detail": d_detail,
                "fix_action": "run_stress",
            }
        )

    # ------------------------------------------------------------------
    # Gate 7: safety_envelope
    # ------------------------------------------------------------------
    kps = contract["kps"]
    kds = contract["kds"]
    action_scale = contract["action_scale"]
    clip_actions = contract["clip_actions"]
    ctrl_hz = contract["control_hz"] or 50.0

    env_fail_reasons: list[str] = []
    env_warn_reasons: list[str] = []

    if not kps or any(v <= 0.0 for v in kps):
        env_fail_reasons.append("kps 缺失或存在非正刚度值")
    if not kds or any(v <= 0.0 for v in kds):
        env_fail_reasons.append("kds 缺失或存在非正阻尼值")
    if isinstance(action_scale, list):
        as_dim = int(contract["action_dim"] or 0)
        as_valid = (
            len(action_scale) > 0
            and (as_dim <= 0 or len(action_scale) == as_dim)
            and all(0.0 < float(v) <= 2.0 for v in action_scale)
        )
        as_envelope: float | list[float] = [round(float(v), 4) for v in action_scale] if as_valid else 0.25
        as_detail_str = f"[{min(action_scale):.3f}..{max(action_scale):.3f}] ({len(action_scale)} DoF)" if as_valid else str(action_scale)
    else:
        as_valid = action_scale is not None and (0.0 < float(action_scale) <= 2.0)
        as_envelope = round(float(action_scale), 4) if as_valid else 0.25
        as_detail_str = f"{action_scale}"
    if not as_valid:
        env_fail_reasons.append(f"action_scale 无效 ({action_scale})")
    if clip_actions is None or not (0.0 < clip_actions <= 25.0):
        env_warn_reasons.append(f"clip_actions 未定义或偏大 ({clip_actions})，已应用安全默认 10.0")
    if contract["tau_limit"] is None or contract["tau_limit"] <= 0.0:
        env_warn_reasons.append("tau_limit 未显式定义，已应用安全默认 350.0 N·m")

    safe_kds = kds if (kds and all(v > 0.0 for v in kds)) else [8.0] * max(1, contract["action_dim"] or 12)
    emergency_damping_kd = round(max(4.0, float(np.median(safe_kds))), 2)
    watchdog_timeout_ms = int(max(60, round((1000.0 / max(ctrl_hz, 1.0)) * 5.0)))

    safety_envelope: dict[str, Any] = {
        "max_torque_nm": round(float(tau_limit), 2),
        "per_joint_torque_limits_nm": list(contract.get("per_joint_torque_limits") or []),
        "torque_soft_limit_nm": round(float(tau_limit) * 0.85, 2),
        "max_action_clip": round(float(clip_actions if clip_actions and clip_actions > 0 else 10.0), 3),
        "action_scale": as_envelope,
        "soft_joint_margin_rad": 0.08,
        "emergency_damping_kd": emergency_damping_kd,
        "emergency_damping_kds": [round(max(3.0, float(v)), 2) for v in safe_kds],
        "watchdog_timeout_ms": watchdog_timeout_ms,
        "control_hz": round(float(ctrl_hz), 2),
    }

    if env_fail_reasons:
        s_status = "fail"
        s_detail = "；".join(env_fail_reasons)
        s_measured_disp = f"PD/缩放参数缺失 · 看门狗 {watchdog_timeout_ms} ms"
        recommendations.append(f"补齐合法的 PD 增益与动作缩放参数：{s_detail}。")
    elif env_warn_reasons:
        s_status = "warn"
        s_detail = "；".join(env_warn_reasons)
        s_measured_disp = f"采用默认限幅 {safety_envelope['max_torque_nm']:.0f} N·m · 看门狗 {watchdog_timeout_ms} ms"
    else:
        s_status = "pass"
        s_detail = (
            f"PD 增益 ({len(kps or [])} DoF)、action_scale={as_detail_str}、clip_actions={clip_actions}、"
            f"tau_limit={tau_limit:.0f} N·m 及看门狗急停阻尼 (Kd={emergency_damping_kd}, "
            f"watchdog={watchdog_timeout_ms}ms) 全部就绪。"
        )
        s_measured_disp = (
            f"限幅 {safety_envelope['max_torque_nm']:.0f} N·m · 急停阻尼 {emergency_damping_kd:.1f} · "
            f"看门狗 {watchdog_timeout_ms} ms"
        )
    gates.append(
        {
            "id": "safety_envelope",
            "name": "安全限幅与急停阻尼配置",
            "status": s_status,
            "measured": safety_envelope,
            "measured_display": s_measured_disp,
            "threshold": "正定 Kp/Kd、合法 action_scale/clip_actions 与急停阻尼看门狗定义完整",
            "threshold_display": "正定 PD 增益、合法缩放与看门狗急停完整",
            "detail": s_detail,
            "fix_action": None,
        }
    )

    # ------------------------------------------------------------------
    # Aggregate score, grade, honest 4-state verdict, and readiness
    # ------------------------------------------------------------------
    total_score = 0.0
    for g in gates:
        w = _GATE_WEIGHTS.get(g["id"], 0.0)
        if g["status"] == "pass":
            total_score += w
        elif g["status"] == "warn":
            total_score += w * 0.55
    score = round(min(max(total_score, 0.0), 100.0), 1)

    pass_count = sum(1 for g in gates if g["status"] == "pass")
    warn_count = sum(1 for g in gates if g["status"] == "warn")
    fail_count = sum(1 for g in gates if g["status"] == "fail")

    has_sim2sim_eval = isinstance(sim2sim, dict)
    has_stress_test = isinstance(stress, dict)
    if fail_count > 0:
        verdict = "blocked"
    elif not has_sim2sim_eval or not has_stress_test:
        verdict = "incomplete"
    elif warn_count > 0:
        verdict = "conditional"
    else:
        verdict = "ready"

    if verdict == "blocked":
        # Never present a blocked policy as Grade A or B
        grade = "C" if score >= 55.0 else "F"
    elif score >= 85.0:
        grade = "A"
    elif score >= 70.0:
        grade = "B"
    elif score >= 55.0:
        grade = "C"
    else:
        grade = "F"

    ready = verdict in ("ready", "conditional")
    physics_fingerprint = _get_physics_fingerprint(contract)

    if verdict == "ready" and not recommendations:
        recommendations.append("全部关键检查项已通过：首次真机上电请在龙门架保护下以 30% 力矩上限逐步提高负载验证。")
    elif verdict == "incomplete" and not recommendations:
        recommendations.append("请先完成 Sim2Sim 评测与 5 项压力测试，再进行真机部署评估。")

    return {
        "ok": True,
        "run_id": clean_id,
        "policy_id": contract["policy_id"] or clean_id,
        "policy_name": contract["name"] or clean_id,
        "model_id": contract["model_id"],
        "target_robot": contract["model_id"],
        "control_hz": contract["control_hz"],
        "obs_dim": contract["obs_dim"],
        "action_dim": contract["action_dim"],
        "source_dir": str(primary_dir),
        "onnx_path": str(artifacts["onnx"]) if artifacts["onnx"] else None,
        "onnx_size_bytes": onnx_info["size_bytes"],
        "onnx_sha256": onnx_info["sha256"],
        "onnx_io": {
            "input_name": onnx_info["input_name"],
            "output_name": onnx_info["output_name"],
            "input_shape": onnx_info["input_shape"],
            "output_shape": onnx_info["output_shape"],
            "forward_latency_ms": onnx_info["forward_latency_ms"],
        },
        "physics_fingerprint": physics_fingerprint,
        "contract": {
            "obs_adapter": contract["obs_adapter"],
            "action_mode": contract["action_mode"],
            "ref_motion_file": contract["ref_motion_file"],
            "lookahead_steps": contract["lookahead_steps"],
            "obs_dim": contract["obs_dim"],
            "single_obs_dim": contract["single_obs_dim"],
            "frame_stack": contract["frame_stack"],
            "action_dim": contract["action_dim"],
            "control_hz": contract["control_hz"],
            "sim_dt": contract["sim_dt"],
            "decimation": contract["decimation"],
            "cycle_time": contract["cycle_time"],
            "action_scale": contract["action_scale"],
            "ang_vel_scale": contract["ang_vel_scale"],
            "lin_vel_scale": contract["lin_vel_scale"],
            "dof_pos_scale": contract["dof_pos_scale"],
            "dof_vel_scale": contract["dof_vel_scale"],
            "cmd_scale": contract["cmd_scale"],
            "cmd_default": contract["cmd_default"],
            "clip_obs": contract["clip_obs"],
            "clip_actions": contract["clip_actions"],
            "tau_limit": tau_limit,
            "per_joint_torque_limits": contract["per_joint_torque_limits"],
            "joint_names": contract["joint_names"],
            "default_dof_pos": contract["default_dof_pos"] or [0.0] * len(contract["joint_names"]),
            "kps": contract["kps"] or [200.0] * len(contract["joint_names"]),
            "kds": contract["kds"] or [10.0] * len(contract["joint_names"]),
            "base_body": contract["base_body"],
            "left_foot_body": contract["left_foot_body"],
            "right_foot_body": contract["right_foot_body"],
        },
        "gates": gates,
        "checks": gates,
        "summary": {
            "pass_count": pass_count,
            "warn_count": warn_count,
            "fail_count": fail_count,
            "total_gates": len(gates),
            "verdict": verdict,
            "has_sim2sim_eval": has_sim2sim_eval,
            "has_stress_test": has_stress_test,
        },
        "score": score,
        "grade": grade,
        "verdict": verdict,
        "ready": ready,
        "safety_envelope": safety_envelope,
        "recommendations": recommendations,
        "evaluated_at": _utc_now_iso(),
    }


def _render_joint_mapping_yaml(
    *,
    policy_id: str,
    model_id: str,
    target_sdk: str,
    contract: dict[str, Any],
    safety_envelope: dict[str, Any],
) -> str:
    """Render clean, dependency-free YAML for joint mapping and PD gains."""
    names = list(contract.get("joint_names") or [])
    n = len(names)
    default_pos = list(contract.get("default_dof_pos") or [0.0] * n)
    kps = list(contract.get("kps") or [200.0] * n)
    kds = list(contract.get("kds") or [10.0] * n)
    tau_limit = float(contract.get("tau_limit") or safety_envelope.get("max_torque_nm") or 350.0)
    soft_margin = float(safety_envelope.get("soft_joint_margin_rad", 0.08))
    raw_as = contract.get("action_scale")
    if raw_as is None:
        raw_as = safety_envelope.get("action_scale")
    if isinstance(raw_as, list) and len(raw_as) > 0:
        as_vec = [float(v) for v in raw_as]
        as_header = "[" + ", ".join(f"{v:.4f}" for v in as_vec) + "]"
    else:
        as_scalar = float(raw_as if raw_as is not None else 0.25)
        as_vec = [as_scalar] * n
        as_header = f"{as_scalar:.4f}"
    control_hz = float(contract.get("control_hz") or safety_envelope.get("control_hz") or 50.0)

    lines = [
        "# Auto-generated by MujoLab Sim2Real Exporter",
        'schema_version: "1.0"',
        f'policy_id: "{policy_id}"',
        f'model_id: "{model_id}"',
        f'target_sdk: "{target_sdk}"',
        f"control_hz: {control_hz:.2f}",
        f"action_scale: {as_header}",
        f"global_torque_limit_nm: {tau_limit:.2f}",
        f"soft_joint_margin_rad: {soft_margin:.4f}",
        "joints:",
    ]
    per_joint_limits = list(contract.get("per_joint_torque_limits") or [])
    for i, name in enumerate(names):
        q0 = float(default_pos[i]) if i < len(default_pos) else 0.0
        kp = float(kps[i]) if i < len(kps) else 200.0
        kd = float(kds[i]) if i < len(kds) else 10.0
        if i < len(per_joint_limits) and per_joint_limits[i] > 0:
            joint_tau = float(per_joint_limits[i])
        else:
            low_nm = name.lower()
            joint_tau = 35.0 if ("wrist" in low_nm or "elbow_yaw" in low_nm) else (50.0 if "ankle" in low_nm else tau_limit)
        lines.extend(
            [
                f"  - index: {i}",
                f'    name: "{name}"',
                f"    default_pos_rad: {q0:.6f}",
                f"    kp: {kp:.3f}",
                f"    kd: {kd:.3f}",
                f"    torque_limit_nm: {min(joint_tau, tau_limit):.2f}",
                f"    action_scale: {as_vec[i] if i < len(as_vec) else as_vec[0]:.4f}",
            ]
        )
    return "\n".join(lines) + "\n"


def _render_target_adapter_code(target_sdk: str) -> tuple[str, str]:
    """Return ``(adapter_class_name, python_source)`` for the selected hardware SDK."""
    if target_sdk == "robotera_sdk":
        return (
            "RoboteraSDKBridge",
            '''class RoboteraSDKBridge(HardwareBridge):
    """星动纪元 Robotera L7/XBot 低层 UDP / EtherCAT 实时硬件桥接器。

    支持：
    - 真实 Robotera 控制主机 UDP/JSON 遥测与控制帧通信（默认 192.168.10.2:10000）；
    - 本机无硬件回环测试（连接 127.0.0.1 本地虚拟硬件守护进程验证 50Hz 链路与看门狗）。
    """

    def __init__(self, manifest: dict[str, Any], host: str = "192.168.10.2", port: int = 10000, timeout_s: float = 0.2) -> None:
        import socket as _socket

        self.manifest = manifest
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.joint_names: list[str] = list(manifest["pd_gains"]["joint_names"])
        self._sock: _socket.socket | None = None
        self._connected = False
        self._last_state: RobotState | None = None

    def connect(self) -> None:
        import socket as _socket

        self._sock = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
        self._sock.settimeout(self.timeout_s)
        self._sock.connect((self.host, self.port))
        self._connected = True

    def read_state(self) -> RobotState:
        if not self._connected or self._sock is None:
            raise RuntimeError("RoboteraSDKBridge 尚未调用 connect()")
        self._sock.sendall(b'{"op":"read_state"}')
        raw = self._sock.recv(65535)
        pkt = json.loads(raw.decode("utf-8"))
        st = RobotState(
            q=np.asarray(pkt["q"], dtype=np.float32),
            dq=np.asarray(pkt["dq"], dtype=np.float32),
            gyro=np.asarray(pkt.get("omega_body", pkt.get("gyro", [0.0, 0.0, 0.0])), dtype=np.float32),
            projected_gravity=_quat_wxyz_to_projected_gravity(
                np.asarray(pkt.get("quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
            ),
            timestamp_s=time.monotonic(),
        )
        self._last_state = st
        return st

    def send_command(self, q_target: np.ndarray, tau_ff: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        if not self._connected or self._sock is None:
            raise RuntimeError("RoboteraSDKBridge 尚未调用 connect()")
        payload = json.dumps(
            {
                "op": "low_cmd",
                "q_target": np.asarray(q_target, dtype=np.float64).tolist(),
                "tau_ff": np.asarray(tau_ff, dtype=np.float64).tolist(),
                "kp": np.asarray(kp, dtype=np.float64).tolist(),
                "kd": np.asarray(kd, dtype=np.float64).tolist(),
                "timestamp": time.time(),
            }
        ).encode("utf-8")
        self._sock.sendall(payload)

    def emergency_stop(self, kd: np.ndarray) -> None:
        n = len(self.joint_names)
        if self._connected and self._sock is not None:
            try:
                self.send_command(np.zeros(n), np.zeros(n), np.zeros(n), np.asarray(kd, dtype=np.float64))
            except Exception:
                pass
        self._connected = False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self._connected = False
''',
        )

    if target_sdk == "unitree_sdk2":
        return (
            "UnitreeSDK2DDSBridge",
            '''class UnitreeSDK2DDSBridge(HardwareBridge):
    """Unitree SDK2 CycloneDDS (rt/lowstate & rt/lowcmd + CRC32) 实时硬件桥接器。

    自动导入 ``unitree_sdk2py`` 初始化 CycloneDDS 通道，订阅 ``rt/lowstate`` 并向
    ``rt/lowcmd`` 发布带官方 CRC32 校验的低层控制报文。离线验证请使用 ``--self-test``。
    """

    def __init__(self, manifest: dict[str, Any], network_interface: str = "eth0", domain_id: int = 0) -> None:
        self.manifest = manifest
        self.network_interface = network_interface
        self.domain_id = int(domain_id)
        self.joint_names: list[str] = list(manifest["pd_gains"]["joint_names"])
        self._latest_msg: Any = None
        self._pub: Any = None
        self._sub: Any = None
        self._crc: Any = None
        self._cmd_factory: Any = None

    def connect(self) -> None:
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
        except ImportError as exc:
            raise RuntimeError(
                "未检测到 unitree_sdk2py：请在真机控制主机安装 Unitree SDK2 Python 绑定，"
                "或运行 --self-test 执行无硬件回环校验。"
            ) from exc

        ChannelFactoryInitialize(self.domain_id, self.network_interface)
        self._crc = CRC()
        self._cmd_factory = unitree_hg_msg_dds__LowCmd_
        self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._pub.Init()
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_low_state, 10)

    def _on_low_state(self, msg: Any) -> None:
        self._latest_msg = msg

    def read_state(self) -> RobotState:
        msg = self._latest_msg
        n = len(self.joint_names)
        if msg is None:
            return RobotState(
                q=np.zeros(n, dtype=np.float32),
                dq=np.zeros(n, dtype=np.float32),
                gyro=np.zeros(3, dtype=np.float32),
                projected_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
                timestamp_s=time.monotonic(),
            )
        q = np.array([float(msg.motor_state[i].q) for i in range(n)], dtype=np.float32)
        dq = np.array([float(msg.motor_state[i].dq) for i in range(n)], dtype=np.float32)
        quat = np.asarray(msg.imu_state.quaternion, dtype=np.float64)
        gyro = np.asarray(msg.imu_state.gyroscope, dtype=np.float32)
        return RobotState(
            q=q,
            dq=dq,
            gyro=gyro,
            projected_gravity=_quat_wxyz_to_projected_gravity(quat),
            timestamp_s=time.monotonic(),
        )

    def send_command(self, q_target: np.ndarray, tau_ff: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        if self._pub is None or self._cmd_factory is None:
            raise RuntimeError("UnitreeSDK2DDSBridge 尚未调用 connect()")
        cmd = self._cmd_factory()
        for i in range(len(self.joint_names)):
            cmd.motor_cmd[i].mode = 1
            cmd.motor_cmd[i].q = float(q_target[i])
            cmd.motor_cmd[i].dq = 0.0
            cmd.motor_cmd[i].kp = float(kp[i])
            cmd.motor_cmd[i].kd = float(kd[i])
            cmd.motor_cmd[i].tau = float(tau_ff[i])
        cmd.crc = self._crc.Crc(cmd)
        self._pub.Write(cmd)

    def emergency_stop(self, kd: np.ndarray) -> None:
        n = len(self.joint_names)
        if self._pub is not None:
            try:
                self.send_command(np.zeros(n), np.zeros(n), np.zeros(n), np.asarray(kd, dtype=np.float64))
            except Exception:
                pass

    def close(self) -> None:
        self._pub = None
        self._sub = None
''',
        )

    if target_sdk == "ros2_control":
        return (
            "ROS2ControlBridge",
            '''class ROS2ControlBridge(HardwareBridge):
    """ROS 2 Control / rclpy 实时控制节点桥接器。

    订阅 ``/joint_states`` (JointState) 与 ``/imu/data`` (Imu)，向 ``cmd_topic`` 发布力矩/位置指令。
    """

    def __init__(
        self,
        manifest: dict[str, Any],
        node_name: str = "mujolab_sim2real_policy_node",
        cmd_topic: str = "/effort_controllers/commands",
    ) -> None:
        self.manifest = manifest
        self.node_name = node_name
        self.cmd_topic = cmd_topic
        self.joint_names: list[str] = list(manifest["pd_gains"]["joint_names"])
        self._node: Any = None
        self._pub: Any = None
        self._q = np.zeros(len(self.joint_names), dtype=np.float64)
        self._dq = np.zeros(len(self.joint_names), dtype=np.float64)
        self._quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._omega = np.zeros(3, dtype=np.float64)

    def connect(self) -> None:
        try:
            import rclpy
            from sensor_msgs.msg import Imu, JointState
            from std_msgs.msg import Float64MultiArray
        except ImportError as exc:
            raise RuntimeError(
                "未检测到 ROS 2 rclpy：请在已 source ROS 2 环境下运行，或使用 --self-test 进行离线校验。"
            ) from exc

        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(self.node_name)
        self._pub = self._node.create_publisher(Float64MultiArray, self.cmd_topic, 10)
        self._node.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)
        self._node.create_subscription(Imu, "/imu/data", self._on_imu, 10)

    def _on_joint_state(self, msg: Any) -> None:
        name_to_idx = {n: i for i, n in enumerate(msg.name)}
        for i, jn in enumerate(self.joint_names):
            src_i = name_to_idx.get(jn)
            if src_i is not None:
                if src_i < len(msg.position):
                    self._q[i] = float(msg.position[src_i])
                if src_i < len(msg.velocity):
                    self._dq[i] = float(msg.velocity[src_i])

    def _on_imu(self, msg: Any) -> None:
        o = msg.orientation
        w = msg.angular_velocity
        self._quat = np.array([float(o.w), float(o.x), float(o.y), float(o.z)], dtype=np.float64)
        self._omega = np.array([float(w.x), float(w.y), float(w.z)], dtype=np.float64)

    def read_state(self) -> RobotState:
        if self._node is not None:
            import rclpy

            rclpy.spin_once(self._node, timeout_sec=0.002)
        return RobotState(
            q=self._q.astype(np.float32).copy(),
            dq=self._dq.astype(np.float32).copy(),
            gyro=self._omega.astype(np.float32).copy(),
            projected_gravity=_quat_wxyz_to_projected_gravity(self._quat),
            timestamp_s=time.monotonic(),
        )

    def send_command(self, q_target: np.ndarray, tau_ff: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        if self._pub is None:
            raise RuntimeError("ROS2ControlBridge 尚未调用 connect()")
        from std_msgs.msg import Float64MultiArray

        tau = kp * (q_target - self._q) - kd * self._dq + tau_ff
        msg = Float64MultiArray()
        msg.data = [float(v) for v in tau]
        self._pub.publish(msg)

    def emergency_stop(self, kd: np.ndarray) -> None:
        n = len(self.joint_names)
        if self._pub is not None:
            try:
                self.send_command(np.zeros(n), np.zeros(n), np.zeros(n), np.asarray(kd, dtype=np.float64))
            except Exception:
                pass

    def close(self) -> None:
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
''',
        )

    return (
        "GenericOnnxBridge",
        '''class GenericOnnxBridge(HardwareBridge):
    """通用 Python / ONNX Runtime (50Hz 标准控制环) 实时桥接器（支持自定义回调或内置回环）。"""

    def __init__(
        self,
        manifest: dict[str, Any],
        read_cb: Any = None,
        write_cb: Any = None,
    ) -> None:
        self.manifest = manifest
        self.read_cb = read_cb
        self.write_cb = write_cb
        self._fallback = DryRunMockBridge(manifest)

    def connect(self) -> None:
        if self.read_cb is None or self.write_cb is None:
            self._fallback.connect()

    def read_state(self) -> RobotState:
        return self.read_cb() if self.read_cb is not None else self._fallback.read_state()

    def send_command(self, q_target: np.ndarray, tau_ff: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        if self.write_cb is not None:
            self.write_cb(q_target, tau_ff, kp, kd)
        else:
            self._fallback.send_command(q_target, tau_ff, kp, kd)

    def emergency_stop(self, kd: np.ndarray) -> None:
        self._fallback.emergency_stop(kd)

    def close(self) -> None:
        self._fallback.close()
''',
    )


def _render_sim2real_runner_script(target_sdk: str, policy_id: str) -> str:
    adapter_name, adapter_code = _render_target_adapter_code(target_sdk)
    target_label = SIM2REAL_TARGETS[target_sdk]["label"]

    template = '''#!/usr/bin/env python3
"""Standalone Sim2Real ONNX Policy Runner (__POLICY_ID__ · __TARGET_SDK__).

Adapter target: __TARGET_LABEL__
Dependencies:   numpy, onnxruntime (Python 3.10+ stdlib)

Quick self-test (no hardware required):
    python sim2real_runner.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

TARGET_SDK = __TARGET_SDK_REPR__
TARGET_ADAPTER_CLASS = __TARGET_ADAPTER_CLASS_REPR__


def _quat_wxyz_to_projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Gravity unit vector [0, 0, -1] expressed in the body frame."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)
    qw, qx, qy, qz = (float(v) / norm for v in q)
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


@dataclass
class RobotState:
    """Instantaneous proprioceptive snapshot from the robot or mock bridge."""

    q: np.ndarray
    dq: np.ndarray
    gyro: np.ndarray
    projected_gravity: np.ndarray
    timestamp_s: float


@dataclass
class SafeCommand:
    """Safety-filtered actuator command ready for low-level dispatch."""

    action: np.ndarray
    q_target: np.ndarray
    torque_nm: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    emergency_damping: bool
    reason: str = ""


class SafetyGuard:
    """Enforces action clipping, torque saturation caps, NaN guards, and watchdog damping."""

    def __init__(self, manifest: dict[str, Any]) -> None:
        gains = manifest["pd_gains"]
        env = manifest["safety_envelope"]
        self.action_dim = int(manifest["contract"]["action_dim"])
        self.default_dof_pos = np.asarray(gains["default_dof_pos"], dtype=np.float32)
        self.kp = np.asarray(gains["kps"], dtype=np.float32)
        self.kd = np.asarray(gains["kds"], dtype=np.float32)
        raw_as = env.get("action_scale", manifest["contract"].get("action_scale", 0.25))
        if isinstance(raw_as, list) and len(raw_as) == self.action_dim:
            self.action_scale: Any = np.asarray(raw_as, dtype=np.float32)
        else:
            self.action_scale = float(raw_as if raw_as is not None else 0.25)
        self.max_action_clip = float(env.get("max_action_clip", 10.0))
        self.max_torque_nm = float(env.get("max_torque_nm", 350.0))
        pj_limits = env.get("per_joint_torque_limits_nm") or gains.get("per_joint_torque_limits")
        if isinstance(pj_limits, list) and len(pj_limits) == self.action_dim:
            self.torque_limits_nm = np.minimum(
                np.asarray(pj_limits, dtype=np.float32),
                np.float32(self.max_torque_nm),
            )
        else:
            self.torque_limits_nm = np.full(self.action_dim, self.max_torque_nm, dtype=np.float32)
        self.watchdog_timeout_ms = float(env.get("watchdog_timeout_ms", 100.0))
        damping_kds = env.get("emergency_damping_kds")
        if isinstance(damping_kds, list) and len(damping_kds) == self.action_dim:
            self.emergency_kd = np.asarray(damping_kds, dtype=np.float32)
        else:
            scalar_kd = float(env.get("emergency_damping_kd", 8.0))
            self.emergency_kd = np.full(self.action_dim, scalar_kd, dtype=np.float32)

    def emergency_command(self, state: RobotState, reason: str) -> SafeCommand:
        dq_safe = np.nan_to_num(state.dq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        q_safe = np.nan_to_num(state.q, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        tau = np.clip(-self.emergency_kd * dq_safe, -self.torque_limits_nm, self.torque_limits_nm).astype(np.float32)
        return SafeCommand(
            action=np.zeros(self.action_dim, dtype=np.float32),
            q_target=q_safe,
            torque_nm=tau,
            kp=np.zeros(self.action_dim, dtype=np.float32),
            kd=self.emergency_kd.copy(),
            emergency_damping=True,
            reason=reason,
        )

    def filter(
        self,
        raw_action: np.ndarray,
        state: RobotState,
        now_s: float,
        *,
        q_anchor: np.ndarray | None = None,
    ) -> SafeCommand:
        age_ms = (now_s - float(state.timestamp_s)) * 1000.0
        if age_ms > self.watchdog_timeout_ms:
            return self.emergency_command(
                state,
                f"watchdog_timeout ({age_ms:.1f}ms > {self.watchdog_timeout_ms:.1f}ms)",
            )

        if not (
            np.all(np.isfinite(raw_action))
            and np.all(np.isfinite(state.q))
            and np.all(np.isfinite(state.dq))
            and np.all(np.isfinite(state.gyro))
            and np.all(np.isfinite(state.projected_gravity))
        ):
            return self.emergency_command(state, "non_finite_state_or_action")

        clipped_act = np.clip(
            np.asarray(raw_action, dtype=np.float32).reshape(self.action_dim),
            -self.max_action_clip,
            self.max_action_clip,
        )
        base_q = self.default_dof_pos if q_anchor is None else np.asarray(q_anchor, dtype=np.float32).reshape(self.action_dim)
        q_target = base_q + clipped_act * self.action_scale
        raw_tau = self.kp * (q_target - state.q) - self.kd * state.dq
        clipped_tau = np.clip(raw_tau, -self.torque_limits_nm, self.torque_limits_nm).astype(np.float32)

        return SafeCommand(
            action=clipped_act,
            q_target=q_target.astype(np.float32),
            torque_nm=clipped_tau,
            kp=self.kp.copy(),
            kd=self.kd.copy(),
            emergency_damping=False,
        )


class HardwareBridge(ABC):
    """Abstract transport boundary between the ONNX policy loop and robot hardware."""

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def read_state(self) -> RobotState:
        ...

    @abstractmethod
    def send_command(self, q_target: np.ndarray, tau_ff: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        ...

    @abstractmethod
    def emergency_stop(self, kd: np.ndarray) -> None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...


class DryRunMockBridge(HardwareBridge):
    """Deterministic zero-hardware bridge for --self-test and bench verification."""

    def __init__(self, manifest: dict[str, Any]) -> None:
        self.action_dim = int(manifest["contract"]["action_dim"])
        self.control_dt = 1.0 / max(float(manifest["contract"].get("control_hz") or 50.0), 1.0)
        self.q = np.asarray(manifest["pd_gains"]["default_dof_pos"], dtype=np.float32).copy()
        self.dq = np.zeros(self.action_dim, dtype=np.float32)
        self.last_command: dict[str, np.ndarray] | None = None
        self.step_index = 0

    def connect(self) -> None:
        self.step_index = 0

    def read_state(self) -> RobotState:
        return RobotState(
            q=self.q.copy(),
            dq=self.dq.copy(),
            gyro=np.zeros(3, dtype=np.float32),
            projected_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            timestamp_s=time.monotonic(),
        )

    def send_command(self, q_target: np.ndarray, tau_ff: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        # Lightweight first-order actuator response for self-test continuity
        q_next = self.q + 0.15 * (q_target - self.q)
        self.dq = ((q_next - self.q) / self.control_dt).astype(np.float32)
        self.q = q_next.astype(np.float32)
        self.last_command = {
            "q_target": q_target.copy(),
            "tau_ff": tau_ff.copy(),
            "kp": kp.copy(),
            "kd": kd.copy(),
        }
        self.step_index += 1

    def emergency_stop(self, kd: np.ndarray) -> None:
        self.dq[:] = 0.0

    def close(self) -> None:
        pass


__ADAPTER_CODE__


def verify_onnx_sha256(onnx_path: Path, expected_sha256: str) -> str:
    h = hashlib.sha256()
    with onnx_path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest()
    if expected_sha256 and actual != expected_sha256:
        raise RuntimeError(
            f"ONNX SHA-256 mismatch: expected={expected_sha256}, actual={actual}"
        )
    return actual


class Sim2RealController:
    """Fixed-rate ONNX inference controller with observation stacking and SafetyGuard."""

    def __init__(self, bundle_dir: Path, *, verify_sha: bool = True) -> None:
        self.bundle_dir = bundle_dir
        self.manifest = json.loads((bundle_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
        self.onnx_path = bundle_dir / str(self.manifest.get("onnx_file") or "policy.onnx")
        if verify_sha:
            verify_onnx_sha256(self.onnx_path, str(self.manifest.get("onnx_sha256") or ""))

        self.contract = self.manifest["contract"]
        self.obs_adapter = str(self.contract.get("obs_adapter") or "unitree_rl_gym")
        self.action_mode = str(self.contract.get("action_mode") or "default_offset")
        self.lookahead_steps = max(1, int(self.contract.get("lookahead_steps") or 5))
        self.obs_dim = int(self.contract["obs_dim"])
        self.action_dim = int(self.contract["action_dim"])
        self.frame_stack = max(1, int(self.contract.get("frame_stack") or 1))
        self.single_obs_dim = int(self.contract.get("single_obs_dim") or (self.obs_dim // self.frame_stack))
        self.control_hz = float(self.contract.get("control_hz") or 50.0)
        self.control_dt = 1.0 / max(self.control_hz, 1.0)
        self.cycle_time = float(self.contract.get("cycle_time") or 0.70)
        self.ang_vel_scale = float(self.contract.get("ang_vel_scale") or 0.25)
        self.dof_pos_scale = float(self.contract.get("dof_pos_scale") or 1.0)
        self.dof_vel_scale = float(self.contract.get("dof_vel_scale") or 0.05)
        self.cmd_scale = np.asarray(self.contract.get("cmd_scale") or [2.0, 2.0, 1.0], dtype=np.float32)
        self.clip_obs = float(self.contract.get("clip_obs") or 18.0)

        self.ref_motion: dict[str, np.ndarray] | None = None
        ref_rel = str(self.contract.get("ref_motion_file") or "").strip()
        if ref_rel and (bundle_dir / ref_rel).is_file():
            with np.load(bundle_dir / ref_rel) as rnpz:
                self.ref_motion = {
                    k: np.asarray(rnpz[k], dtype=np.float32)
                    for k in ("q_joints", "v_heading", "pelvis_z", "lfoot_rel", "rfoot_rel")
                    if k in rnpz
                }

        self.guard = SafetyGuard(self.manifest)
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.inputs = self.session.get_inputs()
        self.outputs = self.session.get_outputs()
        self.input_name = self.inputs[0].name
        self.output_name = self.outputs[0].name
        self.hidden_state: dict[str, np.ndarray] = {}
        for extra_in in self.inputs[1:]:
            ex_shape = tuple(int(s) if isinstance(s, int) and s > 0 else 1 for s in (extra_in.shape or [1]))
            self.hidden_state[str(extra_in.name)] = np.zeros(ex_shape, dtype=np.float32)

        self.obs_history: deque[np.ndarray] = deque(
            [np.zeros(self.single_obs_dim, dtype=np.float32) for _ in range(self.frame_stack)],
            maxlen=self.frame_stack,
        )
        self.last_action = np.zeros(self.action_dim, dtype=np.float32)
        self.step_count = 0

    def _ref_indices(self) -> tuple[int, int, int]:
        if self.ref_motion is None or "q_joints" not in self.ref_motion:
            return 0, 0, 0
        n_ref = int(self.ref_motion["q_joints"].shape[0])
        if n_ref <= 1:
            return 0, 0, 0
        k_now = self.step_count % n_ref
        k_next = (k_now + 1) % n_ref
        k_fut = (k_now + self.lookahead_steps) % n_ref
        return k_now, k_next, k_fut

    @staticmethod
    def _proj_gravity_to_euler_rpy(pg: np.ndarray) -> np.ndarray:
        gx, gy, gz = float(pg[0]), float(pg[1]), float(pg[2])
        roll = math.atan2(-gy, -gz if abs(gz) > 1e-6 else -1.0)
        pitch = math.atan2(gx, math.hypot(gy, gz))
        return np.array([roll, pitch, 0.0], dtype=np.float32)

    def build_observation(self, state: RobotState, cmd_vel: np.ndarray) -> np.ndarray:
        q_rel = (state.q.astype(np.float32) - self.guard.default_dof_pos) * self.dof_pos_scale
        dq_s = state.dq.astype(np.float32) * self.dof_vel_scale
        gyro_s = state.gyro.astype(np.float32) * self.ang_vel_scale
        pg = state.projected_gravity.astype(np.float32)

        if self.obs_adapter == "mimic_tracking":
            k_now, _k_next, k_fut = self._ref_indices()
            if self.ref_motion is not None and "q_joints" in self.ref_motion:
                ref_q_now = self.ref_motion["q_joints"][k_now][: self.action_dim]
                ref_q_fut = self.ref_motion["q_joints"][k_fut][: self.action_dim]
                ref_vh = self.ref_motion["v_heading"][k_now] if "v_heading" in self.ref_motion else np.zeros(3, dtype=np.float32)
                ref_pz = float(self.ref_motion["pelvis_z"][k_now]) if "pelvis_z" in self.ref_motion else 0.94
                ref_lf = self.ref_motion["lfoot_rel"][k_now] if "lfoot_rel" in self.ref_motion else np.zeros(3, dtype=np.float32)
                ref_rf = self.ref_motion["rfoot_rel"][k_now] if "rfoot_rel" in self.ref_motion else np.zeros(3, dtype=np.float32)
                n_ref = max(1, int(self.ref_motion["q_joints"].shape[0]))
                phase = 2.0 * math.pi * (k_now / float(n_ref))
            else:
                ref_q_now = self.guard.default_dof_pos
                ref_q_fut = self.guard.default_dof_pos
                ref_vh = np.zeros(3, dtype=np.float32)
                ref_pz = 0.94
                ref_lf = np.zeros(3, dtype=np.float32)
                ref_rf = np.zeros(3, dtype=np.float32)
                phase = 2.0 * math.pi * ((self.step_count * self.control_dt) / max(self.cycle_time, 1e-3))
            err_now = (ref_q_now - state.q.astype(np.float32)) * self.dof_pos_scale
            err_fut = (ref_q_fut - state.q.astype(np.float32)) * self.dof_pos_scale
            dz_ref = np.array([ref_pz - 0.94], dtype=np.float32)
            phase_vec = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            raw_frame = np.concatenate(
                [gyro_s, pg, q_rel, dq_s, self.last_action.astype(np.float32), err_now, err_fut, ref_vh, dz_ref, ref_lf, ref_rf, phase_vec]
            )
        elif self.obs_adapter == "humanoid_gym":
            phase = 2.0 * math.pi * ((self.step_count * self.control_dt) / max(self.cycle_time, 1e-3))
            phase_vec = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            euler_rpy = self._proj_gravity_to_euler_rpy(pg)
            raw_frame = np.concatenate(
                [phase_vec, cmd_vel.astype(np.float32) * self.cmd_scale, q_rel, dq_s, self.last_action.astype(np.float32), gyro_s, euler_rpy]
            )
        else:
            phase = 2.0 * math.pi * ((self.step_count * self.control_dt) / max(self.cycle_time, 1e-3))
            phase_vec = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            raw_frame = np.concatenate(
                [gyro_s, pg, cmd_vel.astype(np.float32) * self.cmd_scale, q_rel, dq_s, self.last_action.astype(np.float32), phase_vec]
            )

        frame = np.zeros(self.single_obs_dim, dtype=np.float32)
        copy_n = min(raw_frame.size, self.single_obs_dim)
        frame[:copy_n] = raw_frame[:copy_n]
        self.obs_history.append(frame)

        stacked = np.concatenate(list(self.obs_history)).astype(np.float32)
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[: min(stacked.size, self.obs_dim)] = stacked[: self.obs_dim]
        return np.clip(obs, -self.clip_obs, self.clip_obs).astype(np.float32)

    def step(self, bridge: HardwareBridge, cmd_vel: np.ndarray) -> tuple[SafeCommand, float]:
        t0 = time.perf_counter()
        state = bridge.read_state()
        obs = self.build_observation(state, cmd_vel)
        feed: dict[str, np.ndarray] = {self.input_name: obs[None, :], **self.hidden_state}
        out_names = [o.name for o in self.outputs]
        outs = self.session.run(out_names, feed)
        raw_action = outs[0][0]
        if len(outs) > 1 and len(self.inputs) > 1:
            for extra_in, extra_out in zip(self.inputs[1:], outs[1:]):
                self.hidden_state[str(extra_in.name)] = np.asarray(extra_out, dtype=np.float32)

        q_anchor: np.ndarray | None = None
        if self.action_mode == "residual_ref" and self.ref_motion is not None and "q_joints" in self.ref_motion:
            _k_now, k_next, _k_fut = self._ref_indices()
            q_anchor = self.ref_motion["q_joints"][k_next][: self.action_dim]

        cmd = self.guard.filter(raw_action, state, now_s=time.monotonic(), q_anchor=q_anchor)
        if cmd.emergency_damping:
            bridge.emergency_stop(cmd.kd)
        else:
            bridge.send_command(cmd.q_target, cmd.torque_nm, cmd.kp, cmd.kd)
            self.last_action = cmd.action.copy()
        self.step_count += 1
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return cmd, infer_ms


def run_self_test(bundle_dir: Path, steps: int = 10, cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict[str, Any]:
    controller = Sim2RealController(bundle_dir, verify_sha=True)
    bridge = DryRunMockBridge(controller.manifest)
    bridge.connect()
    cmd_arr = np.asarray(cmd_vel, dtype=np.float32)

    latencies_ms: list[float] = []
    max_torque_seen = 0.0
    max_action_seen = 0.0
    all_finite = True

    per_joint_ok = True
    try:
        for _ in range(steps):
            cmd, dt_ms = controller.step(bridge, cmd_arr)
            latencies_ms.append(dt_ms)
            if not (np.all(np.isfinite(cmd.action)) and np.all(np.isfinite(cmd.torque_nm))):
                all_finite = False
            if not np.all(np.abs(cmd.torque_nm) <= controller.guard.torque_limits_nm + 1e-4):
                per_joint_ok = False
            max_torque_seen = max(max_torque_seen, float(np.max(np.abs(cmd.torque_nm))))
            max_action_seen = max(max_action_seen, float(np.max(np.abs(cmd.action))))

        # Verify watchdog emergency damping trips on stale sensor timestamp
        stale_state = RobotState(
            q=bridge.q.copy(),
            dq=np.ones(controller.action_dim, dtype=np.float32) * 0.5,
            gyro=np.zeros(3, dtype=np.float32),
            projected_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            timestamp_s=time.monotonic() - (controller.guard.watchdog_timeout_ms / 1000.0 + 0.5),
        )
        wd_cmd = controller.guard.filter(
            np.zeros(controller.action_dim, dtype=np.float32),
            stale_state,
            now_s=time.monotonic(),
        )
        watchdog_verified = bool(wd_cmd.emergency_damping and float(np.max(np.abs(wd_cmd.kp))) == 0.0)
    finally:
        bridge.close()

    within_torque_limit = bool(per_joint_ok and max_torque_seen <= controller.guard.max_torque_nm + 1e-4)
    ok = bool(all_finite and within_torque_limit and watchdog_verified and len(latencies_ms) == steps)
    return {
        "ok": ok,
        "policy_id": controller.manifest.get("policy_id"),
        "target_sdk": TARGET_SDK,
        "adapter_class": TARGET_ADAPTER_CLASS,
        "steps": steps,
        "all_finite": all_finite,
        "within_torque_limit": within_torque_limit,
        "watchdog_verified": watchdog_verified,
        "max_action_abs": round(max_action_seen, 4),
        "max_torque_nm": round(max_torque_seen, 3),
        "torque_limit_nm": round(controller.guard.max_torque_nm, 2),
        "mean_step_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
        "max_step_ms": round(float(np.max(latencies_ms)), 3) if latencies_ms else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Sim2Real ONNX Runner ({TARGET_SDK})")
    parser.add_argument("--self-test", action="store_true", help="运行 10 步零硬件 ONNX + SafetyGuard 自检")
    parser.add_argument("--steps", type=int, default=10, help="自检或干跑步数 (默认 10)")
    parser.add_argument("--vx", type=float, default=0.0, help="前向速度指令 (m/s)")
    parser.add_argument("--vy", type=float, default=0.0, help="侧向速度指令 (m/s)")
    parser.add_argument("--yaw-rate", type=float, default=0.0, help="偏航角速度指令 (rad/s)")
    args = parser.parse_args(argv)

    bundle_dir = Path(__file__).resolve().parent
    if args.self_test:
        report = run_self_test(bundle_dir, steps=max(1, int(args.steps)), cmd_vel=(args.vx, args.vy, args.yaw_rate))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1

    print(
        f"[sim2real_runner] 请使用 --self-test 运行离线校验，或在子类 {TARGET_ADAPTER_CLASS} 中绑定真机 SDK 回调。",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
'''

    return (
        template.replace("__POLICY_ID__", policy_id)
        .replace("__TARGET_SDK__", target_sdk)
        .replace("__TARGET_LABEL__", target_label)
        .replace("__TARGET_SDK_REPR__", repr(target_sdk))
        .replace("__TARGET_ADAPTER_CLASS_REPR__", repr(adapter_name))
        .replace("__ADAPTER_CODE__", adapter_code.rstrip())
    )


def _render_verification_report_md(
    *,
    readiness: dict[str, Any],
    target_sdk: str,
    exported_at: str,
) -> str:
    target_info = SIM2REAL_TARGETS[target_sdk]
    contract = readiness["contract"]
    env = readiness["safety_envelope"]
    verdict_labels = {
        "ready": "READY FOR STAGED HARDWARE DEPLOYMENT",
        "conditional": "CONDITIONAL — REVIEW WARNINGS BEFORE HARDWARE TEST",
        "incomplete": "INCOMPLETE — RUN SIM2SIM EVAL & STRESS TEST FIRST",
        "blocked": "BLOCKED — RESOLVE FAILED GATES FIRST",
    }
    verdict_key = str(readiness.get("verdict") or ("ready" if readiness["ready"] else "blocked"))
    verdict_text = verdict_labels.get(verdict_key, verdict_labels["blocked"])
    fp = readiness.get("physics_fingerprint") or {}

    gate_rows = []
    for g in readiness["gates"]:
        status_badge = g["status"].upper()
        measured_str = str(g.get("measured_display") or g.get("measured") or "")
        threshold_str = str(g.get("threshold_display") or g.get("threshold") or "")
        gate_rows.append(
            f"| `{g['id']}` | **{status_badge}** | {measured_str} | {threshold_str} | {g['detail']} |"
        )

    recs = "\n".join(f"- {r}" for r in readiness["recommendations"])

    return f"""# Sim2Real Verification Report — `{readiness['run_id']}`

- **Policy ID**: `{readiness['policy_id']}` ({readiness['policy_name']})
- **Robot Model**: `{readiness['model_id']}`
- **Target Adapter**: `{target_sdk}` — {target_info['label']}
- **ONNX SHA-256**: `{readiness['onnx_sha256']}`
- **ONNX Size**: `{readiness['onnx_size_bytes']}` bytes
- **MuJoCo Version**: `{fp.get('mujoco_version', 'unknown')}`
- **Readiness Verdict**: **{verdict_text}** (Verdict: `{verdict_key}`, Score: **{readiness['score']}/100**, Grade: **{readiness['grade']}**)
- **Exported At (UTC)**: `{exported_at}`

## 1. Control & Observation Contract

| Parameter | Value |
| :--- | :--- |
| Observation Adapter | `{contract['obs_adapter']}` |
| Observation Dim | `{contract['obs_dim']}` (`{contract['single_obs_dim']}` × `{contract['frame_stack']}` frames) |
| Action Dim | `{contract['action_dim']}` |
| Control Rate | `{contract['control_hz']}` Hz (`sim_dt={contract['sim_dt']}s`, `decimation={contract['decimation']}`) |
| Action Scale / Clip | `action_scale={contract['action_scale']}`, `clip_actions={contract['clip_actions']}` |
| Torque Limit | `{env['max_torque_nm']}` N·m (soft limit `{env['torque_soft_limit_nm']}` N·m) |
| Watchdog / E-Damping | `watchdog_timeout_ms={env['watchdog_timeout_ms']} ms`, `emergency_damping_kd={env['emergency_damping_kd']}` |

## 2. Readiness Gate Results (7 Engineering Checks)

| Gate | Status | Measured | Threshold | Detail |
| :--- | :--- | :--- | :--- | :--- |
{chr(10).join(gate_rows)}

## 3. Recommendations

{recs}

## 4. Pre-Hardware Deployment Checklist

1. **Checksum & Dry-Run**: Run `python sim2real_runner.py --self-test` on the target robot compute unit and confirm `ok: true` and zero SHA-256 mismatch.
2. **Joint Order Audit**: Verify every joint index in `joint_mapping.yaml` matches the robot firmware actuator ID order and sign convention.
3. **E-Stop & Watchdog Test**: Confirm physical emergency stop and software watchdog damping (`Kd={env['emergency_damping_kd']}`) engage cleanly when telemetry pauses > `{env['watchdog_timeout_ms']} ms`.
4. **Gantry Tether & Torque Ramp**: Suspend the robot on an overhead gantry, start at 30% torque cap with zero velocity command `(0, 0, 0)`, confirm zero oscillation, then step up gradually.
5. **Control Loop Timing**: Confirm 99th-percentile loop jitter stays below 20% of the `{1000.0 / max(float(env['control_hz']), 1.0):.1f} ms` control period.
"""


def export_sim2real_bundle(
    run_id: str,
    *,
    target_sdk: str = "generic_onnx",
    exports_dir: Path | None = None,
    rl_outputs_dir: Path | None = None,
    policies_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a verified, self-contained Sim2Real deployment ``.zip`` bundle."""
    target_key = str(target_sdk or "generic_onnx").strip()
    if target_key not in SIM2REAL_TARGETS:
        raise ValueError(
            f"不支持的 target_sdk: {target_sdk!r}，可选: {', '.join(SIM2REAL_TARGETS.keys())}"
        )

    clean_id, _, artifacts = locate_policy_run(
        run_id,
        rl_outputs_dir=rl_outputs_dir,
        policies_dir=policies_dir,
    )
    onnx_path = artifacts["onnx"]
    if onnx_path is None or not onnx_path.is_file():
        raise FileNotFoundError(f"策略目录 '{clean_id}' 缺少 policy.onnx，无法导出部署包")

    readiness = evaluate_sim2real_readiness(
        clean_id,
        rl_outputs_dir=rl_outputs_dir,
        policies_dir=policies_dir,
    )

    exported_at = _utc_now_iso()
    contract = readiness["contract"]
    safety_envelope = readiness["safety_envelope"]

    ref_bundle_src: Path | None = None
    ref_bundle_name = ""
    if contract.get("obs_adapter") == "mimic_tracking" or contract.get("ref_motion_file"):
        ref_rel = str(contract.get("ref_motion_file") or "ref_motion.npz").strip() or "ref_motion.npz"
        for cand in (
            onnx_path.parent / ref_rel,
            onnx_path.parent / "ref_motion.npz",
            ROOT_DIR / "rl_lab" / "assets" / ref_rel,
            ROOT_DIR / ref_rel,
            ROOT_DIR / "rl_lab" / "assets" / "shanshenbu_ref.npz",
        ):
            if cand.is_file():
                ref_bundle_src = cand
                ref_bundle_name = "ref_motion.npz"
                break

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "generator": "mujolab/sim2real",
        "exported_at": exported_at,
        "run_id": clean_id,
        "policy_id": readiness["policy_id"],
        "policy_name": readiness["policy_name"],
        "model_id": readiness["model_id"],
        "target_sdk": target_key,
        "target_sdk_label": SIM2REAL_TARGETS[target_key]["label"],
        "onnx_file": "policy.onnx",
        "onnx_sha256": readiness["onnx_sha256"],
        "onnx_size_bytes": readiness["onnx_size_bytes"],
        "onnx_io": readiness["onnx_io"],
        "physics_fingerprint": readiness.get("physics_fingerprint") or _get_physics_fingerprint(contract),
        "contract": {
            "obs_adapter": contract["obs_adapter"],
            "action_mode": contract.get("action_mode", "default_offset"),
            "ref_motion_file": ref_bundle_name,
            "lookahead_steps": contract.get("lookahead_steps", 5),
            "obs_dim": contract["obs_dim"],
            "single_obs_dim": contract["single_obs_dim"],
            "frame_stack": contract["frame_stack"],
            "action_dim": contract["action_dim"],
            "control_hz": contract["control_hz"],
            "sim_dt": contract["sim_dt"],
            "decimation": contract["decimation"],
            "cycle_time": contract["cycle_time"],
            "action_scale": contract["action_scale"],
            "ang_vel_scale": contract["ang_vel_scale"],
            "lin_vel_scale": contract["lin_vel_scale"],
            "dof_pos_scale": contract["dof_pos_scale"],
            "dof_vel_scale": contract["dof_vel_scale"],
            "cmd_scale": contract["cmd_scale"],
            "cmd_default": contract["cmd_default"],
            "clip_obs": contract["clip_obs"],
            "clip_actions": contract["clip_actions"],
            "base_body": contract["base_body"],
            "left_foot_body": contract["left_foot_body"],
            "right_foot_body": contract["right_foot_body"],
        },
        "pd_gains": {
            "joint_names": contract["joint_names"],
            "default_dof_pos": contract["default_dof_pos"],
            "kps": contract["kps"],
            "kds": contract["kds"],
            "tau_limit": contract["tau_limit"],
            "per_joint_torque_limits": contract.get("per_joint_torque_limits") or [],
        },
        "safety_envelope": safety_envelope,
        "readiness_gate": {
            "score": readiness["score"],
            "grade": readiness["grade"],
            "verdict": readiness["verdict"],
            "ready": readiness["ready"],
            "summary": readiness["summary"],
            "gates": readiness["gates"],
            "recommendations": readiness["recommendations"],
        },
    }

    joint_yaml = _render_joint_mapping_yaml(
        policy_id=readiness["policy_id"],
        model_id=readiness["model_id"],
        target_sdk=target_key,
        contract=contract,
        safety_envelope=safety_envelope,
    )
    runner_py = _render_sim2real_runner_script(target_key, readiness["policy_id"])
    report_md = _render_verification_report_md(
        readiness=readiness,
        target_sdk=target_key,
        exported_at=exported_at,
    )

    out_root = ensure_dir(Path(exports_dir) if exports_dir is not None else EXPORTS_DIR)
    safe_run = re.sub(r"[^A-Za-z0-9_-]+", "_", clean_id).strip("_") or "policy"
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"sim2real_{safe_run}_{target_key}_{ts}.zip"
    zip_path = (out_root / filename).resolve()
    if zip_path.exists():
        suffix = f"{int((time.time() % 1.0) * 1000):03d}"
        filename = f"sim2real_{safe_run}_{target_key}_{ts}_{suffix}.zip"
        zip_path = (out_root / filename).resolve()
    if not zip_path.is_relative_to(out_root.resolve()):
        raise ValueError("非法导出路径")

    bundle_files = [
        "policy.onnx",
        "deploy_manifest.json",
        "joint_mapping.yaml",
        "sim2real_runner.py",
        "VERIFICATION_REPORT.md",
    ]
    if ref_bundle_src is not None and ref_bundle_name:
        bundle_files.append(ref_bundle_name)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(onnx_path, arcname="policy.onnx")
        if ref_bundle_src is not None and ref_bundle_name:
            zf.write(ref_bundle_src, arcname=ref_bundle_name)
        zf.writestr("deploy_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        zf.writestr("joint_mapping.yaml", joint_yaml)
        zf.writestr("sim2real_runner.py", runner_py)
        zf.writestr("VERIFICATION_REPORT.md", report_md)

    size_bytes = int(zip_path.stat().st_size)
    zip_sha256 = _sha256_file(zip_path)

    return {
        "ok": True,
        "run_id": clean_id,
        "target_sdk": target_key,
        "target_label": SIM2REAL_TARGETS[target_key]["label"],
        "filename": filename,
        "path": str(zip_path),
        "download_url": f"/api/exports/{filename}",
        "size_bytes": size_bytes,
        "sha256": zip_sha256,
        "onnx_sha256": readiness["onnx_sha256"],
        "readiness": readiness,
        "files": bundle_files,
    }
