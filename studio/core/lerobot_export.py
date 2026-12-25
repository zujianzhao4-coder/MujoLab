"""LeRobot v2.1 / v3.0 dataset exporter and automated trajectory quality checks.

Exports saved retargeted motions or isolated ``SimStudio`` rollouts as
self-contained ``.zip`` archives conforming to the LeRobot dataset directory
layout (``meta/info.json``, ``meta/episodes.jsonl``, ``meta/tasks.jsonl``,
``meta/stats.json``, ``meta/episodes_stats.jsonl``, ``quality_report.json``,
``README.md``, and ``data/chunk-000/episode_000000.{parquet|jsonl+npz}``).

When ``pyarrow`` is installed, episodes are written directly as Apache Parquet.
When ``pyarrow`` is absent, episodes degrade cleanly to strict JSONL + NPZ while
preserving full LeRobot metadata and feature statistics.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import EXPORTS_DIR, MOTIONS_DIR, ensure_dir, finite_float, safe_float
from studio.core.registry import MODEL_BY_ID
from studio.sim.motion_library import motion_dir

LEROBOT_FORMAT_VERSIONS: tuple[str, ...] = ("v2.1", "v3.0")
DEFAULT_LEROBOT_VERSION: str = "v2.1"

_SAFE_DATASET_NAME_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff_-]+")
_MODEL_JOINT_CACHE: dict[tuple[str, int], tuple[list[tuple[float, float]] | None, list[str], list[str]]] = {}


def pyarrow_available() -> bool:
    """Return True if ``pyarrow`` and ``pyarrow.parquet`` can be imported."""
    try:
        import pyarrow  # noqa: F401, PLC0415
        import pyarrow.parquet  # noqa: F401, PLC0415

        return True
    except Exception:
        return False


def _sanitize_dataset_name(raw: str | None, fallback: str = "dataset") -> str:
    text = str(raw or "").replace("\x00", "").strip()
    cleaned = _SAFE_DATASET_NAME_RE.sub("_", text).strip("_-")
    if len(cleaned) > 64:
        cleaned = cleaned[:64].strip("_-")
    return cleaned or fallback


def _extract_model_joint_info(
    model: Any,
    nq: int,
) -> tuple[list[tuple[float, float]] | None, list[str], list[str]]:
    """Extract per-qpos joint limits, state coordinate names, and actuator names."""
    import mujoco

    limits: list[tuple[float, float]] = [(-math.inf, math.inf)] * nq
    state_names: list[str] = [f"state_{i}" for i in range(nq)]
    has_any_limit = False

    free_t = int(mujoco.mjtJoint.mjJNT_FREE)
    ball_t = int(mujoco.mjtJoint.mjJNT_BALL)
    hinge_t = int(mujoco.mjtJoint.mjJNT_HINGE)
    slide_t = int(mujoco.mjtJoint.mjJNT_SLIDE)

    for j in range(int(model.njnt)):
        adr = int(model.jnt_qposadr[j])
        if adr >= nq:
            continue
        jtype = int(model.jnt_type[j])
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
        if jtype == free_t:
            suffixes = ("x", "y", "z", "qw", "qx", "qy", "qz")
            for offset, suf in enumerate(suffixes):
                if adr + offset < nq:
                    state_names[adr + offset] = f"{jname}.{suf}"
        elif jtype == ball_t:
            suffixes = ("qw", "qx", "qy", "qz")
            for offset, suf in enumerate(suffixes):
                if adr + offset < nq:
                    state_names[adr + offset] = f"{jname}.{suf}"
        elif jtype in (hinge_t, slide_t):
            state_names[adr] = jname
            if bool(model.jnt_limited[j]):
                lo = float(model.jnt_range[j, 0])
                hi = float(model.jnt_range[j, 1])
                if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                    limits[adr] = (lo, hi)
                    has_any_limit = True

    actuator_names: list[str] = []
    for a in range(int(model.nu)):
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"actuator_{a}"
        actuator_names.append(aname)

    return (limits if has_any_limit else None), state_names, actuator_names


def _load_model_joint_info(
    model_id: str,
    nq: int,
) -> tuple[list[tuple[float, float]] | None, list[str], list[str]]:
    cache_key = (str(model_id or ""), int(nq))
    if cache_key in _MODEL_JOINT_CACHE:
        cached_limits, cached_state, cached_act = _MODEL_JOINT_CACHE[cache_key]
        return (
            list(cached_limits) if cached_limits is not None else None,
            list(cached_state),
            list(cached_act),
        )

    spec = MODEL_BY_ID.get(model_id)
    if spec is None or not spec.path.is_file():
        return None, [f"state_{i}" for i in range(nq)], []

    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(spec.path))
        limits, state_names, act_names = _extract_model_joint_info(model, nq)
        _MODEL_JOINT_CACHE[cache_key] = (
            list(limits) if limits is not None else None,
            list(state_names),
            list(act_names),
        )
        return limits, state_names, act_names
    except Exception:
        return None, [f"state_{i}" for i in range(nq)], []


def _to_2d_float64(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out.reshape(-1, 1)
    if out.ndim != 2:
        raise ValueError(f"{name} 必须为 1D 或 2D 数值数组，收到维度 {out.ndim}")
    return out


def check_trajectory_quality(
    qpos: np.ndarray,
    *,
    qvel: np.ndarray | None = None,
    ctrl: np.ndarray | None = None,
    fps: float = 30.0,
    joint_limits: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Run automated NumPy trajectory quality diagnostics for imitation/RL datasets.

    Checks:
    1. Finite / NaN / Inf integrity across ``qpos`` (and optional ``qvel`` / ``ctrl``).
    2. Smoothness / 3rd-order jerk RMS and IQR outlier ratio.
    3. Joint-limit saturation and out-of-bounds ratio (when ``joint_limits`` provided).
    4. Static / idle frame ratio (max frame-to-frame delta ``< 1e-4 rad``).
    5. Duration and minimum frame-count checks.
    """
    qpos_arr = _to_2d_float64(qpos, "qpos")
    fps_val = finite_float(fps, "fps", lo=1.0, hi=2000.0)
    n_frames, n_dof = int(qpos_arr.shape[0]), int(qpos_arr.shape[1])

    if n_frames == 0 or n_dof == 0:
        return {
            "ok": True,
            "passed": False,
            "score": 0.0,
            "grade": "F",
            "metrics": {
                "all_finite": True,
                "frame_count": n_frames,
                "dof": n_dof,
                "fps": round(fps_val, 4),
                "duration_sec": 0.0,
                "mean_jerk_rms": 0.0,
                "max_jerk_rms": 0.0,
                "p95_jerk_rms": 0.0,
                "jerk_outlier_count": 0,
                "jerk_outlier_ratio": 0.0,
                "limit_saturation_pct": None,
                "limit_oob_pct": None,
                "idle_frame_ratio": 1.0,
                "mean_step_delta": 0.0,
            },
            "flagged_frames": [],
            "issues": ["轨迹为空，未检测到有效采样帧。"],
            "summary": "轨迹质量未通过评估（0.0 分，F 级），轨迹为空，无法导出用于训练。",
        }

    # 1. Finite / NaN / Inf check
    nonfinite_frames: set[int] = set(int(i) for i in np.flatnonzero(~np.all(np.isfinite(qpos_arr), axis=1)))
    qvel_finite = True
    ctrl_finite = True
    qvel_max_abs: float | None = None
    ctrl_max_abs: float | None = None

    if qvel is not None:
        qvel_arr = _to_2d_float64(qvel, "qvel")
        qvel_finite = bool(np.all(np.isfinite(qvel_arr)))
        if not qvel_finite and qvel_arr.shape[0] == n_frames:
            nonfinite_frames.update(int(i) for i in np.flatnonzero(~np.all(np.isfinite(qvel_arr), axis=1)))
        if qvel_arr.size > 0:
            clean_v = np.nan_to_num(qvel_arr, nan=0.0, posinf=0.0, neginf=0.0)
            qvel_max_abs = float(np.max(np.abs(clean_v)))

    if ctrl is not None:
        ctrl_arr = _to_2d_float64(ctrl, "ctrl")
        ctrl_finite = bool(np.all(np.isfinite(ctrl_arr)))
        if not ctrl_finite and ctrl_arr.shape[0] == n_frames:
            nonfinite_frames.update(int(i) for i in np.flatnonzero(~np.all(np.isfinite(ctrl_arr), axis=1)))
        if ctrl_arr.size > 0:
            clean_c = np.nan_to_num(ctrl_arr, nan=0.0, posinf=0.0, neginf=0.0)
            ctrl_max_abs = float(np.max(np.abs(clean_c)))

    all_finite = bool(len(nonfinite_frames) == 0 and qvel_finite and ctrl_finite)
    qpos_clean = np.nan_to_num(qpos_arr, nan=0.0, posinf=0.0, neginf=0.0)

    # 2. Smoothness / 3rd finite-difference jerk analysis
    mean_jerk_rms = 0.0
    max_jerk_rms = 0.0
    p95_jerk_rms = 0.0
    jerk_outlier_ratio = 0.0
    jerk_outlier_frames: list[int] = []
    top_jerk_frames: list[int] = []

    if n_frames >= 4:
        jerk = np.diff(qpos_clean, n=3, axis=0) * (fps_val**3)
        frame_jerk_rms = np.sqrt(np.mean(jerk**2, axis=1))
        mean_jerk_rms = float(np.mean(frame_jerk_rms))
        max_jerk_rms = float(np.max(frame_jerk_rms))
        p95_jerk_rms = float(np.percentile(frame_jerk_rms, 95.0))

        q1, q3 = np.percentile(frame_jerk_rms, [25.0, 75.0])
        iqr = float(q3 - q1)
        if iqr > 1e-9:
            threshold = max(float(q3 + 1.5 * iqr), 1e-3)
        else:
            threshold = max(float(q3) * 2.0, 50.0)

        outlier_idx = np.flatnonzero(frame_jerk_rms > threshold)
        jerk_outlier_frames = [min(n_frames - 1, int(k) + 2) for k in outlier_idx]
        jerk_outlier_ratio = float(len(outlier_idx) / max(len(frame_jerk_rms), 1))

        order = np.argsort(frame_jerk_rms)[::-1][:10]
        top_jerk_frames = [min(n_frames - 1, int(k) + 2) for k in order if float(frame_jerk_rms[k]) > 100.0]

    # 3. Joint-limit saturation %
    limit_saturation_pct: float | None = None
    limit_oob_pct: float | None = None
    saturated_frames: list[int] = []

    if joint_limits:
        valid_limits: list[tuple[int, float, float]] = []
        for idx, pair in enumerate(joint_limits):
            if idx >= n_dof or pair is None or len(pair) != 2:
                continue
            lo_raw, hi_raw = pair[0], pair[1]
            if lo_raw is None or hi_raw is None:
                continue
            lo, hi = float(lo_raw), float(hi_raw)
            if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                valid_limits.append((idx, lo, hi))

        if valid_limits:
            sat_mask = np.zeros((n_frames, len(valid_limits)), dtype=bool)
            oob_mask = np.zeros((n_frames, len(valid_limits)), dtype=bool)
            for k, (col, lo, hi) in enumerate(valid_limits):
                vals = qpos_clean[:, col]
                margin = max(0.01 * (hi - lo), 1e-4)
                sat_mask[:, k] = (vals <= lo + margin) | (vals >= hi - margin)
                oob_mask[:, k] = (vals < lo - 1e-4) | (vals > hi + 1e-4)

            limit_saturation_pct = float(np.mean(sat_mask) * 100.0)
            limit_oob_pct = float(np.mean(oob_mask) * 100.0)
            frame_sat_ratio = np.mean(sat_mask, axis=1)
            sat_idx = np.flatnonzero(np.any(oob_mask, axis=1) | (frame_sat_ratio >= 0.25))
            saturated_frames = [int(i) for i in sat_idx]

    # 4. Static / idle frame ratio
    if n_frames >= 2:
        frame_delta = np.max(np.abs(np.diff(qpos_clean, axis=0)), axis=1)
        idle_frame_ratio = float(np.mean(frame_delta < 1e-4))
        mean_step_delta = float(np.mean(frame_delta))
    else:
        idle_frame_ratio = 1.0
        mean_step_delta = 0.0

    # 5. Duration & frame count
    duration_sec = float((n_frames - 1) / fps_val) if n_frames > 1 else 0.0

    # Aggregate score, issues, and flagged frames
    score = 100.0
    hard_fail = False
    issues: list[str] = []
    flagged_priority: list[int] = []

    if not all_finite:
        hard_fail = True
        score -= 65.0
        issues.append("轨迹包含 NaN 或 Inf 数值，无法直接用于策略训练。")
        flagged_priority.extend(sorted(nonfinite_frames))

    if n_frames < 4:
        hard_fail = True
        score -= 50.0
        issues.append(f"有效帧数过少（仅 {n_frames} 帧），至少需要 4 帧以评估运动平滑度。")
    elif duration_sec < 0.2:
        score -= 20.0
        issues.append(f"轨迹时长偏短（{duration_sec:.2f}s），建议采集不少于 0.2s 的完整片段。")

    if jerk_outlier_ratio > 0.05 and max_jerk_rms > 100.0:
        score -= min(35.0, 12.0 + jerk_outlier_ratio * 180.0)
        issues.append(
            f"检测到 {len(jerk_outlier_frames)} 帧加加速度突变（占比 {jerk_outlier_ratio * 100:.1f}%），建议启用轨迹平滑滤波。"
        )
        flagged_priority.extend(jerk_outlier_frames)
    elif jerk_outlier_ratio > 0.02 and max_jerk_rms > 500.0:
        score -= min(15.0, jerk_outlier_ratio * 120.0)
        issues.append(f"存在少量加加速度尖峰帧（占比 {jerk_outlier_ratio * 100:.1f}%）。")
        flagged_priority.extend(jerk_outlier_frames)

    if mean_jerk_rms > 3000.0:
        score -= min(35.0, 15.0 + 20.0 * min((mean_jerk_rms - 3000.0) / 10000.0, 1.0))
        issues.append(f"轨迹整体加加速度偏高（均值 RMS {mean_jerk_rms:.1f} rad/s³），存在明显抖动。")
        flagged_priority.extend(jerk_outlier_frames or top_jerk_frames)
    elif mean_jerk_rms > 1200.0:
        score -= min(10.0, (mean_jerk_rms - 1200.0) / 180.0)

    if limit_oob_pct is not None and limit_oob_pct > 0.5:
        score -= min(45.0, 20.0 + limit_oob_pct * 0.8)
        issues.append(f"存在超出机械限位的采样点（越界占比 {limit_oob_pct:.1f}%），请检查映射或限位裁剪。")
        flagged_priority.extend(saturated_frames)

    if limit_saturation_pct is not None:
        if limit_saturation_pct > 20.0:
            score -= min(45.0, 15.0 + (limit_saturation_pct - 20.0) * 0.75)
            issues.append(f"关节限位饱和比例偏高（{limit_saturation_pct:.1f}%），部分关节长期贴近机械极限。")
            flagged_priority.extend(saturated_frames)
        elif limit_saturation_pct > 5.0:
            score -= (limit_saturation_pct - 5.0) * 0.6
            issues.append(f"部分采样帧接近关节限位（饱和占比 {limit_saturation_pct:.1f}%）。")
            flagged_priority.extend(saturated_frames)

    if idle_frame_ratio > 0.5:
        score -= min(45.0, 15.0 + (idle_frame_ratio - 0.5) * 60.0)
        issues.append(f"静止帧占比过高（{idle_frame_ratio * 100:.1f}%），建议裁剪首尾静止段以提升有效样本密度。")
    elif idle_frame_ratio > 0.25:
        score -= (idle_frame_ratio - 0.25) * 25.0
        issues.append(f"包含较多静止帧（占比 {idle_frame_ratio * 100:.1f}%），可适当裁剪冗余静止段。")

    score = round(float(np.clip(score, 0.0, 100.0)), 1)
    if hard_fail:
        score = min(score, 35.0)

    if score >= 85.0:
        grade = "A"
    elif score >= 70.0:
        grade = "B"
    elif score >= 60.0:
        grade = "C"
    else:
        grade = "F"

    passed = bool(all_finite and not hard_fail and score >= 60.0)

    # Deduplicate flagged frames preserving priority, then sort the capped 50 indices
    seen_frames: set[int] = set()
    capped: list[int] = []
    for fidx in flagged_priority:
        if 0 <= fidx < n_frames and fidx not in seen_frames:
            seen_frames.add(fidx)
            capped.append(int(fidx))
            if len(capped) >= 50:
                break
    flagged_frames = sorted(capped)

    if grade == "A":
        summary = f"轨迹质量优秀（{score:.1f} 分，A 级，共 {n_frames} 帧 / {duration_sec:.2f}s），可直接用于策略训练。"
    elif grade == "B":
        summary = f"轨迹质量良好（{score:.1f} 分，B 级，共 {n_frames} 帧 / {duration_sec:.2f}s），存在少量可优化项，可直接用于训练。"
    elif grade == "C":
        summary = f"轨迹质量基本可用（{score:.1f} 分，C 级），检测到 {len(issues)} 项提示，建议平滑或裁剪后再训练。"
    else:
        summary = f"轨迹质量未通过评估（{score:.1f} 分，F 级），存在 {len(issues)} 项异常，请修正后再用于训练。"

    metrics: dict[str, Any] = {
        "all_finite": all_finite,
        "frame_count": n_frames,
        "dof": n_dof,
        "fps": round(fps_val, 4),
        "duration_sec": round(duration_sec, 4),
        "mean_jerk_rms": round(safe_float(mean_jerk_rms, 0.0), 4),
        "max_jerk_rms": round(safe_float(max_jerk_rms, 0.0), 4),
        "p95_jerk_rms": round(safe_float(p95_jerk_rms, 0.0), 4),
        "jerk_outlier_count": int(len(jerk_outlier_frames)),
        "jerk_outlier_ratio": round(safe_float(jerk_outlier_ratio, 0.0), 4),
        "limit_saturation_pct": (
            round(safe_float(limit_saturation_pct, 0.0), 2) if limit_saturation_pct is not None else None
        ),
        "limit_oob_pct": (
            round(safe_float(limit_oob_pct, 0.0), 2) if limit_oob_pct is not None else None
        ),
        "idle_frame_ratio": round(safe_float(idle_frame_ratio, 0.0), 4),
        "mean_step_delta": round(safe_float(mean_step_delta, 0.0), 6),
    }
    if qvel_max_abs is not None:
        metrics["qvel_max_abs"] = round(safe_float(qvel_max_abs, 0.0), 4)
    if ctrl_max_abs is not None:
        metrics["ctrl_max_abs"] = round(safe_float(ctrl_max_abs, 0.0), 4)

    return {
        "ok": True,
        "passed": passed,
        "score": score,
        "grade": grade,
        "metrics": metrics,
        "flagged_frames": flagged_frames,
        "issues": issues,
        "summary": summary,
    }


def load_motion_arrays(motion_id: str, motions_dir: Path) -> dict[str, Any]:
    """Safely load trajectory arrays, metadata, and MuJoCo joint limits for ``motion_id``."""
    target = motion_dir(motion_id, motions_dir)
    traj_path = target / "trajectory.npz"
    meta_path = target / "metadata.json"

    if not target.is_dir() or not traj_path.is_file():
        raise FileNotFoundError(f"未找到动作轨迹文件: {motion_id}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"动作缺少 metadata.json: {motion_id}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(traj_path, allow_pickle=True) as npz:
        if "qpos" not in npz.files:
            raise ValueError(f"trajectory.npz 缺少 qpos 字段: {motion_id}")
        qpos = _to_2d_float64(npz["qpos"], "qpos")
        n_frames = int(qpos.shape[0])

        # Resolve fps
        fps_val: float | None = None
        if "fps" in npz.files:
            raw_fps = npz["fps"]
            cand = float(raw_fps[0]) if np.ndim(raw_fps) else float(raw_fps)
            if math.isfinite(cand) and cand > 0.0:
                fps_val = cand

        timestamps: np.ndarray | None = None
        if "timestamps" in npz.files:
            raw_ts = np.asarray(npz["timestamps"], dtype=np.float64).reshape(-1)
            if raw_ts.shape[0] == n_frames and np.all(np.isfinite(raw_ts)):
                timestamps = raw_ts - raw_ts[0] if n_frames > 0 else raw_ts
                if fps_val is None and n_frames >= 2:
                    dt_med = float(np.median(np.diff(timestamps)))
                    if dt_med > 1e-6:
                        fps_val = 1.0 / dt_med

        if fps_val is None:
            meta_fps = meta.get("target_fps") or meta.get("source_fps") or 30.0
            fps_val = finite_float(meta_fps, "fps", lo=1.0, hi=2000.0)
        else:
            fps_val = finite_float(fps_val, "fps", lo=1.0, hi=2000.0)

        if timestamps is None:
            timestamps = np.arange(n_frames, dtype=np.float64) / fps_val

        # Resolve qvel (stored or finite-diff)
        qvel: np.ndarray | None = None
        if "qvel" in npz.files:
            cand_v = _to_2d_float64(npz["qvel"], "qvel")
            if cand_v.shape[0] == n_frames and cand_v.shape[1] > 0:
                qvel = cand_v
        if qvel is None:
            if n_frames >= 2:
                qvel = np.gradient(qpos, 1.0 / fps_val, axis=0)
            else:
                qvel = np.zeros_like(qpos)

        # Resolve ctrl (stored or qpos action target fallback)
        ctrl: np.ndarray | None = None
        if "ctrl" in npz.files:
            raw_c = np.asarray(npz["ctrl"], dtype=np.float64)
            if raw_c.ndim == 1 and raw_c.shape[0] == n_frames:
                raw_c = raw_c.reshape(-1, 1)
            if raw_c.ndim == 2 and raw_c.shape[0] == n_frames and raw_c.shape[1] > 0:
                ctrl = raw_c
        if ctrl is None:
            ctrl = qpos.copy()

        npz_joint_names = (
            [str(n) for n in npz["joint_names"].tolist()]
            if "joint_names" in npz.files
            else []
        )

    model_id = str(meta.get("model_id") or "unknown")
    name = str(meta.get("name") or motion_id)
    meta_joint_names = [str(n) for n in (meta.get("joint_names") or npz_joint_names)]

    joint_limits, model_state_names, model_actuator_names = _load_model_joint_info(model_id, int(qpos.shape[1]))

    if len(model_state_names) == qpos.shape[1]:
        state_names = model_state_names
    elif len(meta_joint_names) == qpos.shape[1]:
        state_names = meta_joint_names
    else:
        state_names = [f"state_{i}" for i in range(qpos.shape[1])]

    if len(model_actuator_names) == ctrl.shape[1]:
        action_names = model_actuator_names
    elif len(meta_joint_names) == ctrl.shape[1]:
        action_names = meta_joint_names
    elif len(state_names) == ctrl.shape[1]:
        action_names = list(state_names)
    else:
        action_names = [f"action_{i}" for i in range(ctrl.shape[1])]

    return {
        "motion_id": str(meta.get("motion_id") or target.name),
        "name": name,
        "model_id": model_id,
        "fps": fps_val,
        "timestamps": timestamps,
        "qpos": qpos,
        "qvel": qvel,
        "ctrl": ctrl,
        "joint_limits": joint_limits,
        "joint_names": meta_joint_names,
        "state_names": state_names,
        "action_names": action_names,
        "metadata": meta,
    }


def _collect_studio_rollout(
    studio: Any,
    *,
    action_id: str | None = None,
    duration_sec: float = 2.5,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Run an isolated rollout on an ephemeral SimStudio copy so the live viewport never freezes."""
    import mujoco

    from studio.sim.curriculum import apply_environment_to_studio
    from studio.sim.engine import SimStudio

    dur = finite_float(duration_sec, "duration_sec", lo=0.2, hi=30.0)
    rate = finite_float(fps, "fps", lo=5.0, hi=120.0)
    n_frames = max(2, int(round(dur * rate)))
    step_dt = 1.0 / rate

    # Brief <1ms snapshot of live studio configuration & state under lock
    with studio.lock:
        model_id = str(studio.model_id)
        robot_nq = int(getattr(studio, "_robot_nq", studio.model.nq))
        robot_nv = int(getattr(studio, "_robot_nv", studio.model.nv))
        saved_qpos = np.asarray(studio.data.qpos[:robot_nq], dtype=np.float64).copy()
        saved_qvel = np.asarray(studio.data.qvel[:robot_nv], dtype=np.float64).copy()
        saved_mode = str(getattr(studio, "control_mode", "standing_hold"))
        params = dict(studio.params()) if hasattr(studio, "params") else {}
        env_cfg = dict(studio.get_environment()) if hasattr(studio, "get_environment") else {}
        motions_dir = getattr(studio, "motions_dir", None)
        live_action = getattr(studio, "action", None)
        live_action_kind = getattr(live_action, "kind", None) if live_action is not None else None
        live_action_id = getattr(live_action, "action_id", None) if live_action is not None else None

    iso = SimStudio(
        model_id=model_id,
        control_mode="standing_hold" if saved_mode == "paused" else saved_mode,
        motions_dir=motions_dir,
        enable_props=False,
    )
    qpos_list: list[np.ndarray] = []
    qvel_list: list[np.ndarray] = []
    ctrl_list: list[np.ndarray] = []
    target_list: list[np.ndarray] = []
    ts_list: list[float] = []
    try:
        std_params = {
            k: params[k]
            for k in ("gravity_preset", "gravity_z", "speed", "kp", "kd")
            if params.get(k) is not None
        }
        if std_params:
            iso.set_params(**std_params)
        if env_cfg:
            apply_environment_to_studio(iso, env_cfg)

        iso_nq = int(getattr(iso, "_robot_nq", iso.model.nq))
        iso_nv = int(getattr(iso, "_robot_nv", iso.model.nv))
        if saved_qpos.size <= iso_nq:
            iso.data.qpos[: saved_qpos.size] = saved_qpos
        if saved_qvel.size <= iso_nv:
            iso.data.qvel[: saved_qvel.size] = saved_qvel
        mujoco.mj_forward(iso.model, iso.data)

        if action_id:
            iso.play_action(action_id)
        elif live_action_kind == "preset" and live_action_id:
            try:
                iso.play_action(str(live_action_id), loop=True)
            except Exception:
                pass

        qposadr_map: dict[str, int] = dict(getattr(iso, "_qposadr", {}))
        joint_names = list(qposadr_map.keys())
        joint_limits, state_names, actuator_names = _extract_model_joint_info(iso.model, iso_nq)

        active_label = (
            str(iso.action.label)
            if getattr(iso, "action", None) is not None
            else (action_id or "rollout")
        )
        active_id = (
            str(iso.action.action_id)
            if getattr(iso, "action", None) is not None
            else (action_id or "rollout")
        )

        for i in range(n_frames):
            if i > 0:
                iso.advance(step_dt)
            cur_qpos = np.asarray(iso.data.qpos[:iso_nq], dtype=np.float64).copy()
            cur_qvel = np.asarray(iso.data.qvel[:iso_nv], dtype=np.float64).copy()
            qpos_list.append(cur_qpos)
            qvel_list.append(cur_qvel)
            if iso.model.nu > 0:
                ctrl_list.append(np.asarray(iso.data.ctrl, dtype=np.float64).copy())
            if qposadr_map:
                cur_targets = [
                    float(iso._target.get(name, cur_qpos[adr] if adr < iso_nq else 0.0))
                    for name, adr in qposadr_map.items()
                ]
                target_list.append(np.asarray(cur_targets, dtype=np.float64))
            ts_list.append(round(i * step_dt, 6))
    finally:
        iso.close()

    qpos_arr = np.stack(qpos_list, axis=0)
    qvel_arr = np.stack(qvel_list, axis=0)
    timestamps = np.asarray(ts_list, dtype=np.float64)

    # Kinematic standing_hold keeps data.qvel == 0; compute finite-diff velocity when zero
    if qvel_arr.size == 0 or float(np.max(np.abs(qvel_arr))) < 1e-12:
        qvel_arr = np.gradient(qpos_arr, step_dt, axis=0) if n_frames >= 2 else np.zeros_like(qpos_arr)

    # Prefer active actuator ctrl when non-zero; fall back to kinematic joint targets or qpos
    ctrl_arr: np.ndarray
    action_names: list[str]
    if ctrl_list:
        raw_ctrl = np.stack(ctrl_list, axis=0)
        if float(np.max(np.abs(raw_ctrl))) > 1e-12:
            ctrl_arr = raw_ctrl
            action_names = actuator_names if len(actuator_names) == ctrl_arr.shape[1] else [
                f"action_{i}" for i in range(ctrl_arr.shape[1])
            ]
        elif target_list:
            ctrl_arr = np.stack(target_list, axis=0)
            action_names = joint_names if len(joint_names) == ctrl_arr.shape[1] else [
                f"action_{i}" for i in range(ctrl_arr.shape[1])
            ]
        else:
            ctrl_arr = qpos_arr.copy()
            action_names = list(state_names)
    elif target_list:
        ctrl_arr = np.stack(target_list, axis=0)
        action_names = joint_names if len(joint_names) == ctrl_arr.shape[1] else [
            f"action_{i}" for i in range(ctrl_arr.shape[1])
        ]
    else:
        ctrl_arr = qpos_arr.copy()
        action_names = list(state_names)

    return {
        "motion_id": None,
        "name": active_label,
        "action_id": active_id,
        "model_id": model_id,
        "fps": rate,
        "timestamps": timestamps,
        "qpos": qpos_arr,
        "qvel": qvel_arr,
        "ctrl": ctrl_arr,
        "joint_limits": joint_limits,
        "joint_names": joint_names,
        "state_names": state_names,
        "action_names": action_names,
    }


def _compute_feature_stats(arr: np.ndarray) -> dict[str, Any]:
    """Compute LeRobot-compatible per-channel statistics (min, max, mean, std, count)."""
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    n_rows, n_cols = int(mat.shape[0]), int(mat.shape[1])
    if n_rows == 0 or n_cols == 0:
        zeros = [0.0] * max(n_cols, 1)
        return {"min": zeros, "max": zeros, "mean": zeros, "std": zeros, "count": [n_rows]}

    finite_mat = np.where(np.isfinite(mat), mat, np.nan)
    mins: list[float] = []
    maxs: list[float] = []
    means: list[float] = []
    stds: list[float] = []
    for c in range(n_cols):
        col = finite_mat[:, c]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            mins.append(0.0)
            maxs.append(0.0)
            means.append(0.0)
            stds.append(0.0)
        else:
            mins.append(safe_float(float(np.min(valid)), 0.0, 6))
            maxs.append(safe_float(float(np.max(valid)), 0.0, 6))
            means.append(safe_float(float(np.mean(valid)), 0.0, 6))
            stds.append(safe_float(float(np.std(valid)), 0.0, 6))
    return {
        "min": mins,
        "max": maxs,
        "mean": means,
        "std": stds,
        "count": [n_rows],
    }


def _build_parquet_bytes(
    obs_state: np.ndarray,
    obs_vel: np.ndarray,
    action: np.ndarray,
    timestamps: np.ndarray,
    frame_index: np.ndarray,
    episode_index: np.ndarray,
    global_index: np.ndarray,
    task_index: np.ndarray,
) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "observation.state": pa.array(obs_state.astype(np.float32).tolist(), type=pa.list_(pa.float32())),
            "observation.velocity": pa.array(obs_vel.astype(np.float32).tolist(), type=pa.list_(pa.float32())),
            "action": pa.array(action.astype(np.float32).tolist(), type=pa.list_(pa.float32())),
            "timestamp": pa.array(timestamps.astype(np.float32), type=pa.float32()),
            "frame_index": pa.array(frame_index.astype(np.int64), type=pa.int64()),
            "episode_index": pa.array(episode_index.astype(np.int64), type=pa.int64()),
            "index": pa.array(global_index.astype(np.int64), type=pa.int64()),
            "task_index": pa.array(task_index.astype(np.int64), type=pa.int64()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    return buf.getvalue()


def _build_jsonl_bytes(
    obs_state: np.ndarray,
    obs_vel: np.ndarray,
    action: np.ndarray,
    timestamps: np.ndarray,
    frame_index: np.ndarray,
    episode_index: np.ndarray,
    global_index: np.ndarray,
    task_index: np.ndarray,
) -> bytes:
    clean_state = np.nan_to_num(obs_state, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    clean_vel = np.nan_to_num(obs_vel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    clean_act = np.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    clean_ts = np.nan_to_num(timestamps, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lines: list[str] = []
    for i in range(int(clean_state.shape[0])):
        rec = {
            "observation.state": [round(float(x), 6) for x in clean_state[i]],
            "observation.velocity": [round(float(x), 6) for x in clean_vel[i]],
            "action": [round(float(x), 6) for x in clean_act[i]],
            "timestamp": round(float(clean_ts[i]), 6),
            "frame_index": int(frame_index[i]),
            "episode_index": int(episode_index[i]),
            "index": int(global_index[i]),
            "task_index": int(task_index[i]),
        }
        lines.append(json.dumps(rec, ensure_ascii=False, allow_nan=False))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _build_npz_bytes(
    obs_state: np.ndarray,
    obs_vel: np.ndarray,
    action: np.ndarray,
    timestamps: np.ndarray,
    frame_index: np.ndarray,
    episode_index: np.ndarray,
    global_index: np.ndarray,
    task_index: np.ndarray,
    fps: float,
) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        observation_state=obs_state.astype(np.float32),
        observation_velocity=obs_vel.astype(np.float32),
        action=action.astype(np.float32),
        timestamp=timestamps.astype(np.float32),
        frame_index=frame_index.astype(np.int64),
        episode_index=episode_index.astype(np.int64),
        index=global_index.astype(np.int64),
        task_index=task_index.astype(np.int64),
        qpos=obs_state.astype(np.float64),
        qvel=obs_vel.astype(np.float64),
        ctrl=action.astype(np.float64),
        fps=np.array([float(fps)], dtype=np.float64),
    )
    return buf.getvalue()


def _build_dataset_readme(
    *,
    dataset_name: str,
    format_version: str,
    data_format: str,
    model_id: str,
    task_description: str,
    frames: int,
    fps: float,
    duration_sec: float,
    state_dim: int,
    action_dim: int,
    quality: dict[str, Any],
) -> str:
    data_file = (
        "data/chunk-000/episode_000000.parquet"
        if data_format == "parquet"
        else "data/chunk-000/episode_000000.jsonl (及 .npz)"
    )
    load_snippet = (
        """```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(repo_id="local/dataset", root="./unpacked_dataset")
print(len(dataset), dataset[0]["observation.state"].shape, dataset[0]["action"].shape)
```"""
        if data_format == "parquet"
        else """```python
import json, numpy as np

# 方式 1：读取压缩 NumPy 数组（训练与离线分析最快）
ep = np.load("data/chunk-000/episode_000000.npz")
state, action = ep["observation_state"], ep["action"]

# 方式 2：逐行读取 JSONL
with open("data/chunk-000/episode_000000.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]
```"""
    )
    return (
        f"# {dataset_name}\n\n"
        f"- **数据格式**：LeRobot `{format_version}`（数据编码：`{data_format}`）\n"
        f"- **机器人型号**：`{model_id}`\n"
        f"- **任务描述**：{task_description}\n"
        f"- **轨迹规格**：{frames} 帧 @ {fps:.2f} Hz（时长 {duration_sec:.2f}s）\n"
        f"- **观测 / 动作维度**：`observation.state` = {state_dim}，`action` = {action_dim}\n"
        f"- **质量评估**：{quality['score']:.1f} 分（{quality['grade']} 级 · {'通过' if quality['passed'] else '待修复'}）— {quality['summary']}\n\n"
        f"## 目录结构\n\n"
        f"- `meta/info.json`：数据集元信息与特征 Schema\n"
        f"- `meta/episodes.jsonl`：回合索引与帧长清单\n"
        f"- `meta/tasks.jsonl`：任务文本映射表\n"
        f"- `meta/stats.json` / `meta/episodes_stats.jsonl`：逐维特征统计量（min/max/mean/std/count）\n"
        f"- `quality_report.json`：轨迹质量检测报告\n"
        f"- `{data_file}`：轨迹时间序列主数据\n\n"
        f"## Python 加载示例\n\n"
        f"解压该 `.zip` 归档后，可直接按如下方式读取：\n\n"
        f"{load_snippet}\n"
    )


def export_lerobot_dataset(
    *,
    motion_id: str | None = None,
    studio: Any = None,
    action_id: str | None = None,
    duration_sec: float = 2.5,
    fps: float = 30.0,
    dataset_name: str | None = None,
    format_version: str = "v2.1",
    task_description: str | None = None,
    motions_dir: Path | None = None,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Export a saved motion or live ``SimStudio`` rollout as a LeRobot v2.1 / v3.0 ``.zip``."""
    ver = str(format_version or DEFAULT_LEROBOT_VERSION).strip()
    if ver not in LEROBOT_FORMAT_VERSIONS:
        raise ValueError(
            f"不支持的 LeRobot 格式版本: {format_version}（仅支持 {', '.join(LEROBOT_FORMAT_VERSIONS)}）"
        )

    if motion_id:
        loaded = load_motion_arrays(motion_id, Path(motions_dir) if motions_dir else MOTIONS_DIR)
        default_name = loaded["motion_id"]
        default_task = f"{loaded['name']} ({loaded['model_id']}) 动作轨迹"
    else:
        if studio is None:
            raise ValueError("未指定 motion_id 时必须提供可用的 SimStudio 实例")
        loaded = _collect_studio_rollout(
            studio,
            action_id=action_id,
            duration_sec=duration_sec,
            fps=fps,
        )
        default_name = f"{loaded['model_id']}_{loaded['action_id']}"
        default_task = f"{loaded['name']} ({loaded['model_id']}) 仿真采样轨迹"

    qpos: np.ndarray = loaded["qpos"]
    qvel: np.ndarray = loaded["qvel"]
    ctrl: np.ndarray = loaded["ctrl"]
    timestamps: np.ndarray = loaded["timestamps"]
    fps_val: float = float(loaded["fps"])
    model_id: str = str(loaded["model_id"])
    joint_limits = loaded.get("joint_limits")
    state_names: list[str] = list(loaded.get("state_names") or [f"state_{i}" for i in range(qpos.shape[1])])
    action_names: list[str] = list(loaded.get("action_names") or [f"action_{i}" for i in range(ctrl.shape[1])])
    vel_names: list[str] = [f"vel_{i}" for i in range(qvel.shape[1])]

    n_frames = int(qpos.shape[0])
    actual_duration = float(timestamps[-1] - timestamps[0]) if n_frames > 1 else 0.0

    quality = check_trajectory_quality(
        qpos,
        qvel=qvel,
        ctrl=ctrl,
        fps=fps_val,
        joint_limits=joint_limits,
    )

    frame_index = np.arange(n_frames, dtype=np.int64)
    episode_index = np.zeros(n_frames, dtype=np.int64)
    global_index = np.arange(n_frames, dtype=np.int64)
    task_index = np.zeros(n_frames, dtype=np.int64)

    stats: dict[str, Any] = {
        "observation.state": _compute_feature_stats(qpos),
        "observation.velocity": _compute_feature_stats(qvel),
        "action": _compute_feature_stats(ctrl),
        "timestamp": _compute_feature_stats(timestamps),
        "frame_index": _compute_feature_stats(frame_index),
        "episode_index": _compute_feature_stats(episode_index),
        "index": _compute_feature_stats(global_index),
        "task_index": _compute_feature_stats(task_index),
    }

    has_pa = pyarrow_available()
    data_format = "parquet" if has_pa else "jsonl+npz"
    fps_meta: int | float = int(round(fps_val)) if abs(fps_val - round(fps_val)) < 1e-6 else round(fps_val, 4)

    task_text = str(task_description or default_task).strip() or default_task
    ds_name = str(dataset_name or default_name).strip() or default_name
    safe_name = _sanitize_dataset_name(ds_name, fallback="dataset")

    data_ext = "parquet" if has_pa else "jsonl"
    data_path_template = f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{data_ext}"

    features: dict[str, Any] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [int(qpos.shape[1])],
            "names": state_names,
        },
        "observation.velocity": {
            "dtype": "float32",
            "shape": [int(qvel.shape[1])],
            "names": vel_names,
        },
        "action": {
            "dtype": "float32",
            "shape": [int(ctrl.shape[1])],
            "names": action_names,
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }

    info_payload: dict[str, Any] = {
        "codebase_version": ver,
        "robot_type": model_id,
        "fps": fps_meta,
        "total_episodes": 1,
        "total_frames": n_frames,
        "total_tasks": 1,
        "total_chunks": 1,
        "chunks_size": 1000,
        "splits": {"train": "0:1"},
        "data_format": data_format,
        "data_path": data_path_template,
        "features": features,
        "generator": "MujoLab",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    if ver == "v3.0":
        info_payload["data_files_size_in_mb"] = 100
        info_payload["video_files_size_in_mb"] = 500
        info_payload["stats_path"] = "meta/stats.json"
    if not has_pa:
        info_payload["fallback_npz_path"] = "data/chunk-000/episode_000000.npz"

    episodes_jsonl = (
        json.dumps(
            {
                "episode_index": 0,
                "tasks": [task_text],
                "length": n_frames,
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    tasks_jsonl = (
        json.dumps(
            {
                "task_index": 0,
                "task": task_text,
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    episodes_stats_jsonl = (
        json.dumps(
            {
                "episode_index": 0,
                "stats": stats,
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    quality_doc = {
        "dataset_name": ds_name,
        "format_version": ver,
        "data_format": data_format,
        "model_id": model_id,
        "motion_id": motion_id,
        "generated_at": info_payload["created_at"],
        **quality,
    }
    readme_md = _build_dataset_readme(
        dataset_name=ds_name,
        format_version=ver,
        data_format=data_format,
        model_id=model_id,
        task_description=task_text,
        frames=n_frames,
        fps=fps_val,
        duration_sec=actual_duration,
        state_dim=int(qpos.shape[1]),
        action_dim=int(ctrl.shape[1]),
        quality=quality,
    )

    archive_entries: dict[str, bytes] = {
        "meta/info.json": json.dumps(info_payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
        "meta/episodes.jsonl": episodes_jsonl.encode("utf-8"),
        "meta/tasks.jsonl": tasks_jsonl.encode("utf-8"),
        "meta/stats.json": json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
        "meta/episodes_stats.jsonl": episodes_stats_jsonl.encode("utf-8"),
        "quality_report.json": json.dumps(quality_doc, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
        "README.md": readme_md.encode("utf-8"),
    }

    if has_pa:
        archive_entries["data/chunk-000/episode_000000.parquet"] = _build_parquet_bytes(
            qpos, qvel, ctrl, timestamps, frame_index, episode_index, global_index, task_index
        )
    else:
        archive_entries["data/chunk-000/episode_000000.jsonl"] = _build_jsonl_bytes(
            qpos, qvel, ctrl, timestamps, frame_index, episode_index, global_index, task_index
        )
        archive_entries["data/chunk-000/episode_000000.npz"] = _build_npz_bytes(
            qpos, qvel, ctrl, timestamps, frame_index, episode_index, global_index, task_index, fps_val
        )

    out_root = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"lerobot_{safe_name}_{ver}_{stamp}.zip"
    out_path = out_root / filename
    if out_path.exists():
        filename = f"lerobot_{safe_name}_{ver}_{stamp}_{uuid.uuid4().hex[:4]}.zip"
        out_path = out_root / filename

    tmp_path = out_root / f".{filename}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for member_name in sorted(archive_entries.keys()):
                zf.writestr(member_name, archive_entries[member_name])
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    raw_bytes = out_path.read_bytes()
    size_bytes = len(raw_bytes)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    return {
        "ok": True,
        "dataset_name": ds_name,
        "format_version": ver,
        "data_format": data_format,
        "model_id": model_id,
        "filename": filename,
        "path": str(out_path),
        "download_url": f"/api/exports/{filename}",
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
        "frames": n_frames,
        "fps": round(fps_val, 4),
        "duration_sec": round(actual_duration, 4),
        "quality": quality,
        "files": sorted(archive_entries.keys()),
    }


__all__ = [
    "DEFAULT_LEROBOT_VERSION",
    "LEROBOT_FORMAT_VERSIONS",
    "check_trajectory_quality",
    "export_lerobot_dataset",
    "load_motion_arrays",
    "pyarrow_available",
]
