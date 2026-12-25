#!/usr/bin/env python3
"""System-2 Natural-Language RL Planner & LLM-Eureka Diagnostic Coach for Robotera L7.

Converts Chinese / bilingual natural language instructions into an executable MJX RL
training or Eureka reward-refinement plan grounded in real training telemetry AND
true-gravity Sim2Sim evaluation (including per-joint ``motion_fidelity``).

LLM endpoint resolution order:
  1. Studio runtime config via ``studio.nl.controller.NLController.load_config()``
  2. Environment variables (``DEEPSEEK_API_KEY`` / ``OPENAI_API_KEY``)
  3. Live local DeepSeek gateway auto-probe (``http://127.0.0.1:3425/v1/models``)
  4. Deterministic physics-grounded offline rule engine (explicitly tagged
     ``planner_source="rule_fallback"`` so the UI never disguises rules as LLM output)
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

LOG = logging.getLogger(__name__)
THIS_DIR = Path(__file__).resolve().parent

try:
    from rl_lab.config import RewardConfig
except ImportError:
    from config import RewardConfig  # type: ignore[no-redef]

try:
    from rl_lab.train_l7_mimic import MimicRewardConfig
except ImportError:
    from train_l7_mimic import MimicRewardConfig  # type: ignore[no-redef]

VALID_MODES = ("train", "eureka_refine", "diagnose")
VALID_TASKS = ("stand", "walk", "shanshenbu")
VALID_GPUS = ("T4", "L4", "A100", "H100")

LOCAL_GATEWAY_URL = "http://127.0.0.1:3425/v1"
LOCAL_GATEWAY_SENTINEL = "local-gateway"

# Approximate Colab compute-unit burn rates (CU / hour)
GPU_CU_PER_HOUR: dict[str, float] = {
    "T4": 1.9,
    "L4": 4.8,
    "A100": 11.8,
    "H100": 18.0,
}

# Approximate wall-clock seconds per PPO iteration at 2048 envs (excl. JIT compile)
GPU_SEC_PER_ITER_2048: dict[str, float] = {
    "T4": 7.5,
    "L4": 3.5,
    "A100": 1.6,
    "H100": 1.0,
}

TASK_COMPLEXITY_MULT: dict[str, float] = {
    "stand": 1.0,
    "walk": 1.05,
    "shanshenbu": 1.35,  # 29-DoF action/obs + larger [512, 256, 128] MLP
}

TASK_DEFAULT_NAMES: dict[str, str] = {
    "stand": "RobotEra L7 真重力抗推站立",
    "walk": "RobotEra L7 真重力全向行走",
    "shanshenbu": "RobotEra L7 全身 29-DoF 闪身步 BeyondMimic",
}

# Safe numeric bounds for LLM-generated reward/hyperparameter overrides
_POSITIVE_ONLY_PREFIXES = (
    "sigma_",
    "max_",
    "min_",
    "target_",
    "cmd_",
    "init_",
    "obs_noise",
    "push_",
    "friction_",
    "ext_down_",
)
_NEGATIVE_ONLY_KEYS = frozenset(
    {
        "w_foot_slip",
        "w_action_rate",
        "w_torque",
        "w_termination",
        "w_ang_vel_xy",
        "w_lin_vel_z",
        "w_default_pos",
        "w_standstill",
        "w_hip_roll_yaw",
        "w_dof_vel",
    }
)

# Sim2Real Domain Randomization & anti-standstill keys always whitelisted in Eureka recipes
_SIM2REAL_DR_DEFAULTS: dict[str, float] = {
    "action_delay_prob": 0.0,
    "kp_rand_range": 0.0,
    "kd_rand_range": 0.0,
    "ext_down_force_max_n": 0.0,
    "friction_min": 0.4,
    "friction_max": 1.2,
    "slip_contact_z": 0.025,
    "w_standstill": 0.0,
}

_EUREKA_INTENT_KEYWORDS: tuple[str, ...] = (
    "eureka",
    "分析",
    "诊断",
    "日志",
    "优化",
    "调参",
    "权重",
    "改进",
    "打滑",
    "摔倒",
    "抖动",
    "幅度",
    "抬脚",
    "为什么",
    "缩水",
    "reward hacking",
    "奖励黑客",
    "复盘",
    "压测",
    "stress",
    "短板",
    "sim2real",
    "低摩擦",
    "延迟",
    "负重",
    "瓶颈",
    "下一代",
)


def _wants_eureka_intent(text_l: str) -> bool:
    return any(kw in text_l for kw in _EUREKA_INTENT_KEYWORDS)


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _infer_task_from_text(text_l: str) -> str:
    if any(kw in text_l for kw in ("闪身", "shanshen", "mimic", "模仿", "全身", "29", "武术", "动作跟踪", "tracking")):
        return "shanshenbu"
    if any(kw in text_l for kw in ("行走", "走路", "步态", "全向", "walk", "locomotion", "迈步")):
        return "walk"
    if any(kw in text_l for kw in ("站立", "抗推", "平衡", "站稳", "stand", "balance")):
        return "stand"
    return ""


def load_latest_run(
    outputs_dir: Path | None = None,
    prefer_task: str = "",
) -> dict[str, Any] | None:
    """Load the most recently modified run (metrics + sim2sim_eval + stress_test + policy_meta) under ``rl_lab/outputs/``."""
    root = outputs_dir or (THIS_DIR / "outputs")
    if not root.is_dir():
        return None

    def _candidate_mtime(metrics_path: Path) -> float:
        mt = metrics_path.stat().st_mtime
        st_path = metrics_path.parent / "stress_test.json"
        if st_path.is_file():
            try:
                mt = max(mt, st_path.stat().st_mtime)
            except OSError:
                pass
        return mt

    candidates = sorted(
        root.glob("*/metrics_history.json"),
        key=_candidate_mtime,
        reverse=True,
    )
    loaded: list[dict[str, Any]] = []
    for path in candidates:
        data = _read_json_safe(path)
        if not data:
            continue
        run_dir = path.parent
        meta = _read_json_safe(run_dir / "policy_meta.json")
        sim2sim = _read_json_safe(run_dir / "sim2sim_eval.json")
        stress_test = _read_json_safe(run_dir / "stress_test.json")
        bundle = dict(data)
        bundle.setdefault("run_id", run_dir.name)
        if meta:
            bundle["policy_meta"] = meta
            if "reward_config" not in bundle and isinstance(meta.get("reward_config"), dict):
                bundle["reward_config"] = meta["reward_config"]
        if sim2sim:
            bundle["sim2sim_eval"] = sim2sim
        if stress_test:
            bundle["stress_test"] = stress_test
        loaded.append(bundle)

    if not loaded:
        return None
    if prefer_task in VALID_TASKS:
        for item in loaded:
            _, _, t = _extract_run_series(item)
            if t == prefer_task:
                return item
    return loaded[0]


def estimate_cost(task: str, gpu: str, iterations: int, num_envs: int) -> tuple[float, float]:
    """Estimate Colab wall-clock minutes and compute units."""
    gpu_k = gpu if gpu in GPU_CU_PER_HOUR else "L4"
    task_k = task if task in TASK_COMPLEXITY_MULT else "stand"
    jit_sec = 95.0 if task_k == "shanshenbu" else 75.0
    env_scale = max(0.4, num_envs / 2048.0) ** 0.72
    sec_per_iter = GPU_SEC_PER_ITER_2048[gpu_k] * TASK_COMPLEXITY_MULT[task_k] * env_scale
    total_sec = jit_sec + iterations * sec_per_iter
    est_min = round(total_sec / 60.0, 1)
    est_cu = round((total_sec / 3600.0) * GPU_CU_PER_HOUR[gpu_k], 2)
    return est_min, est_cu


def _base_reward_dict(task: str) -> dict[str, Any]:
    if task == "shanshenbu":
        base = MimicRewardConfig().to_dict()
    else:
        base = RewardConfig.for_task(task).to_dict()
    for k, v in _SIM2REAL_DR_DEFAULTS.items():
        base.setdefault(k, v)
    return base


def _numeric_reward_keys(task: str) -> list[str]:
    return sorted(k for k, v in _base_reward_dict(task).items() if isinstance(v, (int, float)) and not isinstance(v, bool))


def _summarize_stress_test(stress_test: dict[str, Any] | None) -> dict[str, Any] | None:
    """Build a compact, high-signal Sim2Real Stress QA summary for diagnosis and LLM prompts."""
    if not isinstance(stress_test, dict) or not stress_test:
        return None
    raw_scenarios = stress_test.get("scenarios")
    scenarios: list[dict[str, Any]] = []
    if isinstance(raw_scenarios, list):
        for sc in raw_scenarios:
            if not isinstance(sc, dict):
                continue
            compact_sc: dict[str, Any] = {
                "id": str(sc.get("id") or "unknown"),
                "label": str(sc.get("label") or sc.get("id") or ""),
                "passed": bool(sc.get("passed", False)),
            }
            for k in (
                "survived_s",
                "target_s",
                "max_tilt_deg",
                "mean_slip_mm_s",
                "torque_rms_nm",
                "torque_sat_pct",
                "v_fwd_mean",
            ):
                if sc.get(k) is not None:
                    compact_sc[k] = sc[k]
            if sc.get("note"):
                compact_sc["note"] = str(sc["note"])
            scenarios.append(compact_sc)
    raw_bn = stress_test.get("bottlenecks")
    bottlenecks = [str(b).strip() for b in raw_bn if isinstance(b, str) and b.strip()] if isinstance(raw_bn, list) else []
    passed_count = stress_test.get("passed_count")
    total_count = stress_test.get("total_count")
    if total_count is None and scenarios:
        total_count = len(scenarios)
    if passed_count is None and scenarios:
        passed_count = sum(1 for sc in scenarios if sc.get("passed"))
    return {
        "readiness_score": stress_test.get("readiness_score"),
        "verdict": stress_test.get("verdict"),
        "passed_count": passed_count,
        "total_count": total_count,
        "passed_ratio": f"{passed_count}/{total_count}" if passed_count is not None and total_count is not None else None,
        "scenarios": scenarios,
        "bottlenecks": bottlenecks,
    }


def _extract_run_series(latest_run: dict[str, Any] | None) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Normalize arbitrary latest_run shapes into (history, reward_config, inferred_task)."""
    if not latest_run or not isinstance(latest_run, dict):
        return [], {}, ""
    meta = latest_run.get("policy_meta") if isinstance(latest_run.get("policy_meta"), dict) else {}
    task = str(
        latest_run.get("task")
        or latest_run.get("train_task")
        or meta.get("train_task")
        or ""
    ).strip().lower()
    if task not in VALID_TASKS:
        pid = str(latest_run.get("policy_id") or latest_run.get("run_id") or "").lower()
        if "shanshen" in pid or "mimic" in pid:
            task = "shanshenbu"
        elif "walk" in pid:
            task = "walk"
        elif "stand" in pid:
            task = "stand"
        else:
            task = ""

    rcfg = latest_run.get("reward_config")
    if not isinstance(rcfg, dict):
        rcfg = meta.get("reward_config")
    rcfg_dict = dict(rcfg) if isinstance(rcfg, dict) else {}

    hist = latest_run.get("history")
    if not isinstance(hist, list):
        mh = latest_run.get("metrics_history")
        if isinstance(mh, dict) and isinstance(mh.get("history"), list):
            hist = mh["history"]
    if isinstance(hist, list) and hist and isinstance(hist[0], dict):
        return hist, rcfg_dict, task
    final_m = latest_run.get("final_metrics") or meta.get("final_metrics")
    if isinstance(final_m, dict) and final_m:
        return [final_m], rcfg_dict, task
    if any(k in latest_run for k in ("ep_len", "step_reward", "tilt_deg", "fall_rate")):
        return [latest_run], rcfg_dict, task
    return [], rcfg_dict, task


def _mean_metric(rows: list[dict[str, Any]], key: str, default: float = 0.0) -> float:
    vals: list[float] = []
    for r in rows:
        v = r.get(key)
        if isinstance(v, (int, float)):
            vals.append(float(v))
    return sum(vals) / len(vals) if vals else default


def _build_default_reward_notes(overrides: dict[str, float], task: str) -> list[dict[str, Any]]:
    """Build concise, physics-grounded Chinese explanations for each parameter override."""
    hints: dict[str, str] = {
        "sigma_q_lower": "收紧下肢关节均值 MSE 高斯核（0.018），彻底打破站桩高分平台",
        "sigma_q_upper": "收紧上肢与腰部高斯核（0.035），激活双臂挥摆与转腰",
        "sigma_feet_pos": "收紧足端目标位姿带宽，强化摆动脚高抬与落点精度",
        "sigma_root_vel": "收紧根部朝向系速度带宽，驱动侧向闪身爆发",
        "sigma_root_z": "收紧骨盆高度带宽，明确奖励蹲身蓄力与重心起伏",
        "max_lower_mse": "收紧下肢偏离早停阈值至 0.08（低于站桩峰值 0.106），原地不动即终止",
        "max_feet_err2": "新增足端偏差早停阈值 0.16（低于站桩峰值 0.323），强制跟上跨步与抬脚",
        "dynamic_rsi_boost": "对 4 段高动态爆发帧做 3× RSI 重点采样，加速侧闪与高抬脚收敛",
        "w_q_lower": "提高下肢 12 自由度关节轨迹跟踪权重，主导迈步与重心切换",
        "w_q_upper": "提高腰部与双臂 17 自由度协同摆动权重，还原完整武术身法",
        "w_root_vel": "强化根部横向/前向爆发速度奖励，拉升侧移距离",
        "w_feet_pos": "强化左右脚掌三维目标位置跟踪，直接驱动抬脚净空",
        "w_root_z": "强化骨盆下蹲高度跟踪奖励",
        "w_alive": "适度下调纯存活奖励占比，防止策略靠原地不动刷高分",
        "w_foot_slip": "调整支撑脚滑移惩罚强度，在防溜冰与允许发力抬脚之间取得平衡",
        "w_action_rate": "控制动作变化率正则，兼顾平滑性与动态响应速度",
        "w_torque": "约束电机力矩能耗，防止高频抖动",
        "w_termination": "加重摔倒早停惩罚，阻止短视刷分",
        "w_upright": "强化躯干直立稳定性奖励",
        "w_root_ori": "强化参考姿态朝向对齐奖励",
        "w_lin_vel": "提高水平速度指令跟踪权重，打破原地站立陷阱",
        "w_gait_phase": "强化左右交替步态相位塑造",
        "push_force_max_n": "调整外推扰动课程上限以提升抗冲击鲁棒性",
        "rsi_prob": "提高参考状态初始化 (RSI) 比例，让策略高密度学习高动态爆发帧",
        "friction_min": "下调地面摩擦系数随机化下限，覆盖湿滑低摩擦路面 (μ≈0.22~0.25)",
        "friction_max": "拓宽地面摩擦系数随机化上限，提升多材质地面抓地泛化能力",
        "action_delay_prob": "注入随机 1 步动作通信延迟概率，攻克真机 +20ms 链路抖动失稳",
        "obs_noise_scale": "校准传感器观测噪声域随机化强度，提升真机延迟与噪声下的稳态表现",
        "ext_down_force_max_n": "加入躯干竖直下压外力课程，模拟真机 +8kg 负重搬运工况",
        "kp_rand_range": "开启关节刚度 Kp 域随机化，缓解真机电机/负载参数失配",
        "kd_rand_range": "开启关节阻尼 Kd 域随机化，抑制真机执行器阻尼漂移振荡",
        "slip_contact_z": "调整支撑脚触地滑移检测高度阈值，更精准约束足底打滑",
        "w_standstill": "加强原地滞留惩罚，防止行走策略在扰动下退化为原地站立",
    }
    notes: list[dict[str, Any]] = []
    for k, v in overrides.items():
        reason = hints.get(k)
        if not reason:
            reason = f"针对 {task} 物理指标微调 {k}"
        notes.append({"key": k, "value": v, "reason": reason})
    return notes


def diagnose_run(
    latest_run: dict[str, Any] | None,
    task: str,
    instruction: str = "",
) -> tuple[dict[str, Any], dict[str, float], list[str], list[dict[str, Any]]]:
    """Diagnose RL training logs AND Sim2Sim motion fidelity.

    Returns ``(diagnosis_dict, reward_overrides, rationale_bullets_zh, reward_notes)``.
    """
    history, prev_rcfg, _ = _extract_run_series(latest_run)
    base_rcfg = _base_reward_dict(task)
    cur_rcfg = {**base_rcfg, **{k: v for k, v in prev_rcfg.items() if k in base_rcfg}}

    sim2sim = (
        latest_run.get("sim2sim_eval")
        if isinstance(latest_run, dict) and isinstance(latest_run.get("sim2sim_eval"), dict)
        else {}
    )
    stress_test = (
        latest_run.get("stress_test")
        if isinstance(latest_run, dict) and isinstance(latest_run.get("stress_test"), dict)
        else {}
    )
    unp = sim2sim.get("unperturbed") if isinstance(sim2sim.get("unperturbed"), dict) else {}
    fidelity = sim2sim.get("motion_fidelity") if isinstance(sim2sim.get("motion_fidelity"), dict) else {}
    meta = latest_run.get("policy_meta") if isinstance(latest_run, dict) and isinstance(latest_run.get("policy_meta"), dict) else {}
    prev_obs_adapter = str(meta.get("obs_adapter") or "")

    overrides: dict[str, float] = {}
    note_reasons: dict[str, str] = {}
    issues: list[dict[str, Any]] = []
    suggestions: list[str] = []
    rationale: list[str] = []

    is_mimic = task == "shanshenbu"
    text_l = instruction.lower()

    def set_override(key: str, val: float, reason: str) -> None:
        overrides[key] = val
        note_reasons[key] = reason

    under_amplitude = False
    if is_mimic and fidelity:
        verdict = str(fidelity.get("pass_verdict") or "")
        lat_pct = float(fidelity.get("lat_travel_ratio_pct") or 0.0)
        lift_pct = float(fidelity.get("foot_lift_ratio_pct") or 0.0)
        crouch_pct = float(fidelity.get("crouch_ratio_pct") or 0.0)
        lower_pct = float(fidelity.get("lower_span_ratio_pct") or 0.0)
        upper_pct = float(fidelity.get("upper_span_ratio_pct") or 0.0)
        if verdict == "UNDER_AMPLITUDE" or (verdict != "PASS" and (lower_pct < 60.0 or lift_pct < 55.0 or lat_pct < 55.0)):
            under_amplitude = True
            worst = fidelity.get("worst_joints") or []
            worst_txt = "、".join(
                f"{w.get('joint')}({w.get('ratio_pct')}%)" for w in worst[:3] if isinstance(w, dict)
            )
            rf_cm = float(fidelity.get("right_foot_max_lift_m") or 0.0) * 100.0
            ref_rf_cm = float(fidelity.get("ref_right_foot_max_lift_m") or 0.0) * 100.0
            lat_m = float(fidelity.get("pelvis_lat_travel_m") or 0.0)
            ref_lat_m = float(fidelity.get("ref_pelvis_lat_travel_m") or 0.0)
            issues.append(
                {
                    "code": "under_amplitude_mimic",
                    "severity": "high",
                    "title": "动作幅度严重缩水（站桩保守解 / Under-Amplitude）",
                    "detail": (
                        f"真重力实测横向跨步仅 {lat_m:.2f}/{ref_lat_m:.2f}m ({lat_pct:.1f}%)，"
                        f"右脚最高仅抬 {rf_cm:.1f}/{ref_rf_cm:.1f}cm ({lift_pct:.1f}%)，"
                        f"骨盆下蹲达标 {crouch_pct:.1f}%，下肢/上肢摆幅 {lower_pct:.1f}%/{upper_pct:.1f}%。"
                        + (f" 最弱关节：{worst_txt}。" if worst_txt else "")
                    ),
                }
            )
            if prev_obs_adapter != "mimic_tracking":
                issues.append(
                    {
                        "code": "blind_phase_observation",
                        "severity": "high",
                        "title": "旧版观测缺少目标关节误差（仅 0.14Hz 相位盲推）",
                        "detail": "上一版未输入当前/前瞻参考关节误差，导致策略塌缩为 7.16s 时间平均站姿；新版已升级为 163 维 BeyondMimic 目标条件观测。",
                    }
                )
            # Apply mathematically calibrated BeyondMimic v2 sigmas & weights
            # (frozen statue peaks at lower_mse=0.106, feet_err2=0.323)
            set_override("sigma_q_lower", 0.018, f"下肢摆幅仅 {lower_pct:.1f}%，将均值 MSE 高斯核收紧至 0.018 打破站桩平台")
            set_override("sigma_q_upper", 0.035, f"上肢摆幅仅 {upper_pct:.1f}%，收紧上肢带宽激活挥臂与转腰")
            set_override("sigma_feet_pos", 0.012, f"右脚抬高仅 {rf_cm:.1f}/{ref_rf_cm:.1f}cm，收紧足端位置核驱动高抬脚")
            set_override("sigma_root_vel", 0.18, f"横向位移仅 {lat_m:.2f}/{ref_lat_m:.2f}m，收紧速度核拉升侧闪爆发")
            set_override("max_lower_mse", 0.08, "站桩峰值 MSE=0.106，早停阈值收紧至 0.08 立即淘汰原地不动")
            set_override("max_feet_err2", 0.16, "站桩峰值足端误差²=0.323，早停阈值 0.16 强迫双脚完成跨步抬脚")
            set_override("w_feet_pos", 4.0, "重奖左右脚三维目标位姿，直接拉升抬脚净空")
            set_override("w_root_vel", 3.8, "重奖朝向系横向爆发速度，突破原地摆动")
            set_override("w_alive", 0.4, "下调纯存活偏置，让跟踪项主导总收益")
            set_override("w_foot_slip", -0.15, "保持温和防滑惩罚，避免过强惩罚锁死蹬地抬脚")
            suggestions.append("启用 163 维 BeyondMimic 目标条件观测 + 残差动作模式 (residual_ref) + 动态帧 3× RSI 重点采样。")
            suggestions.append("将早停阈值收紧至 max_lower_mse=0.08、max_feet_err2=0.16，先以 push_force_max_n=0 把动作幅度冲到 PASS。")
            rationale.append("根治站桩缩水：启用 residual_ref 残差动作，收紧 sigma_* 与早停阈值至站桩峰值以下")

    if not history and not unp and not stress_test:
        metrics_summary: dict[str, Any] = {}
        status = "no_history"
    else:
        tail = history[-min(8, len(history)) :] if history else []
        early = history[: max(1, min(8, len(history) // 4 or 1))] if history else []
        ep_len = _mean_metric(tail, "ep_len", 0.0)
        tilt_deg = float(unp.get("mean_tilt_deg")) if isinstance(unp.get("mean_tilt_deg"), (int, float)) else _mean_metric(tail, "tilt_deg", 0.0)
        vel_err = float(unp.get("mean_vel_err_mps")) if isinstance(unp.get("mean_vel_err_mps"), (int, float)) else _mean_metric(tail, "vel_err", 0.0)
        # Prefer real Sim2Sim skating speed when available (MJX training slip_mps is inflated by RSI resets)
        if isinstance(unp.get("mean_foot_skating_mm_s"), (int, float)):
            slip_mps = float(unp["mean_foot_skating_mm_s"]) / 1000.0
        else:
            slip_mps = _mean_metric(tail, "slip_mps", 0.0)
        torque_rms = float(unp.get("mean_torque_rms_nm")) if isinstance(unp.get("mean_torque_rms_nm"), (int, float)) else _mean_metric(tail, "torque_rms", 0.0)
        fall_rate = _mean_metric(tail, "fall_rate", 0.0)
        r_reg = _mean_metric(tail, "r_reg", 0.0)
        step_rew = _mean_metric(tail, "step_reward", 0.0)
        early_rew = _mean_metric(early, "step_reward", step_rew)
        joint_err = float(unp.get("lower_joint_rmse_rad")) if isinstance(unp.get("lower_joint_rmse_rad"), (int, float)) else _mean_metric(tail, "joint_err_rad", 0.0)
        approx_kl = _mean_metric(tail, "approx_kl", 0.01)
        v_fwd = _mean_metric(tail, "v_fwd", 0.0)

        metrics_summary = {
            "policy_id": str((latest_run or {}).get("policy_id") or (latest_run or {}).get("run_id") or "unknown"),
            "obs_adapter": prev_obs_adapter or "unknown",
            "iterations_logged": len(history),
            "ep_len": round(ep_len, 1),
            "step_reward": round(step_rew, 3),
            "tilt_deg": round(tilt_deg, 2),
            "vel_err": round(vel_err, 3),
            "joint_err_rad": round(joint_err, 4),
            "slip_mps": round(slip_mps, 3),
            "torque_rms": round(torque_rms, 2),
            "fall_rate": round(fall_rate, 4),
            "r_reg": round(r_reg, 3),
            "approx_kl": round(approx_kl, 5),
        }
        if fidelity:
            metrics_summary["motion_fidelity_verdict"] = fidelity.get("pass_verdict")
            metrics_summary["lat_travel_ratio_pct"] = fidelity.get("lat_travel_ratio_pct")
            metrics_summary["foot_lift_ratio_pct"] = fidelity.get("foot_lift_ratio_pct")
            metrics_summary["lower_span_ratio_pct"] = fidelity.get("lower_span_ratio_pct")
        if stress_test:
            metrics_summary["stress_score"] = stress_test.get("readiness_score")
            metrics_summary["stress_verdict"] = stress_test.get("verdict")
            metrics_summary["stress_passed_count"] = stress_test.get("passed_count")
            metrics_summary["stress_total_count"] = stress_test.get("total_count")
            bn_preview = [
                str(b).strip()
                for b in (stress_test.get("bottlenecks") or [])
                if isinstance(b, str) and b.strip()
            ]
            if bn_preview:
                metrics_summary["stress_bottlenecks"] = bn_preview[:5]

        # 1) Reward Hacking checks
        if history and step_rew > 4.5 and ep_len < 120.0 and fall_rate > 0.015:
            issues.append(
                {
                    "code": "reward_hacking_short_horizon",
                    "severity": "high",
                    "title": "疑似短视 Reward Hacking（高单步奖励但过早摔倒）",
                    "detail": f"单步奖励 {step_rew:.2f} 偏高，但平均存活仅 {ep_len:.1f} 步、摔倒率 {fall_rate:.3f}。",
                }
            )
            set_override("w_termination", round(min(float(cur_rcfg.get("w_termination", -8.0)) * 1.4, -12.0), 3), "加重早停惩罚，阻断短视刷分")
            if not under_amplitude:
                set_override("w_alive", round(float(cur_rcfg.get("w_alive", 1.0)) * 1.35, 3), "适度提升存活权重延长有效回合")
            suggestions.append("加大摔倒终止惩罚，阻断短视刷分。")
            rationale.append("抑制短视刷分：加重 w_termination 惩罚")

        if task == "walk" and ep_len > 300.0 and vel_err > 0.45 and abs(v_fwd) < 0.08:
            issues.append(
                {
                    "code": "reward_hacking_standstill",
                    "severity": "high",
                    "title": "行走陷入原地站立局部最优（Stand-Still Reward Hacking）",
                    "detail": f"存活 {ep_len:.0f} 步但前向速度仅 {v_fwd:.2f} m/s，速度误差高达 {vel_err:.2f} m/s。",
                }
            )
            set_override("w_lin_vel", round(float(cur_rcfg["w_lin_vel"]) * 1.35, 3), "提高速度跟踪主权重，打破原地站立")
            set_override("w_gait_phase", round(max(float(cur_rcfg["w_gait_phase"]) * 1.3, 2.2), 3), "强化交替迈步相位奖励")
            set_override("w_alive", round(max(float(cur_rcfg["w_alive"]) * 0.7, 0.15), 3), "降低纯存活权重占比")
            suggestions.append("提高速度追踪与步态相位权重、适度降低纯存活奖励，打破原地不动陷阱。")
            rationale.append("打破原地站立陷阱：拉升 w_lin_vel 与 w_gait_phase，下调 w_alive")

        # 2) Falling / Survival / Push Instability (skip moderate_instability if Sim2Sim survived full and issue is under-amplitude)
        sim2sim_fell = unp.get("survived_full") is False
        if sim2sim_fell or (history and (fall_rate > 0.015 or ep_len < 140.0)):
            issues.append(
                {
                    "code": "high_fall_rate",
                    "severity": "high",
                    "title": "摔倒率偏高 / 抗扰稳定性不足",
                    "detail": f"平均存活 {ep_len:.1f} 步，摔倒率 {fall_rate:.4f}。",
                }
            )
            if is_mimic:
                set_override("w_root_ori", round(float(cur_rcfg["w_root_ori"]) * 1.3, 3), "强化躯干姿态对齐，先保住平衡")
                set_override("w_termination", round(min(float(cur_rcfg["w_termination"]) * 1.25, -8.0), 3), "加重失衡终止惩罚")
            else:
                set_override("w_upright", round(float(cur_rcfg["w_upright"]) * 1.25, 3), "强化直立稳定性奖励")
                set_override("w_alive", round(float(cur_rcfg["w_alive"]) * 1.25, 3), "提高存活收益以稳定重心")
                set_override("w_termination", round(min(float(cur_rcfg["w_termination"]) * 1.3, -10.5), 3), "加重摔倒早停惩罚")
            suggestions.append("强化直立姿态权重与终止惩罚，先稳住重心再提升动态幅度。")
            rationale.append("降低摔倒率：提升直立奖励并强化终止惩罚")
        elif history and not under_amplitude and (fall_rate > 0.002 or ep_len < 360.0):
            issues.append(
                {
                    "code": "moderate_instability",
                    "severity": "medium",
                    "title": "中后期受外力/动态扰动仍有偶发失衡",
                    "detail": f"平均存活 {ep_len:.1f} 步（未满 500 步），摔倒率 {fall_rate:.4f}，倾角 {tilt_deg:.1f}°。",
                }
            )
            if is_mimic:
                set_override("w_root_ori", round(float(cur_rcfg["w_root_ori"]) * 1.15, 3), "微调姿态对齐权重减少动态失衡")
            else:
                set_override("w_upright", round(float(cur_rcfg["w_upright"]) * 1.2, 3), "提高直立稳定权重")
                set_override("w_alive", round(float(cur_rcfg["w_alive"]) * 1.2, 3), "增强持续站稳激励")
                set_override("w_termination", round(min(float(cur_rcfg["w_termination"]) * 1.25, -10.0), 3), "强化终止惩罚")
            suggestions.append("适度提高直立稳定权重，消除强动态扰动偶发失衡。")
            rationale.append("提升满回合存活率：强化直立与终止惩罚权重")

        # 3) Posture tilt
        if tilt_deg > 9.0:
            issues.append(
                {
                    "code": "excessive_tilt",
                    "severity": "high" if tilt_deg > 14.0 else "medium",
                    "title": "躯干倾角偏大",
                    "detail": f"近期平均躯干倾角 {tilt_deg:.2f}°，存在俯仰/横滚漂移。",
                }
            )
            ori_key = "w_root_ori" if is_mimic else "w_upright"
            set_override(ori_key, round(max(overrides.get(ori_key, 0.0), float(cur_rcfg[ori_key]) * 1.3), 3), f"平均倾角 {tilt_deg:.1f}° 偏大，提升姿态约束")
            if not is_mimic:
                set_override("w_ang_vel_xy", round(float(cur_rcfg["w_ang_vel_xy"]) * 1.4, 4), "抑制俯仰/横滚角速度振荡")
            suggestions.append("增强躯干姿态对齐奖励，抑制俯仰/侧倾振荡。")
            rationale.append("抑制躯干晃动：提高姿态直立奖励权重")

        # 4) Foot slipping (never penalize slip harder when the policy is already under-amplitude!)
        if slip_mps > 0.22 and not under_amplitude:
            issues.append(
                {
                    "code": "foot_slip",
                    "severity": "high" if slip_mps > 0.35 else "medium",
                    "title": "足底滑移偏大（溜冰现象）",
                    "detail": f"支撑相足底滑移速度 {slip_mps:.3f} m/s，易导致 Sim2Sim 失稳。",
                }
            )
            mult = 1.6 if slip_mps > 0.35 else 1.35
            set_override("w_foot_slip", round(float(cur_rcfg["w_foot_slip"]) * mult, 3), f"支撑脚滑移 {slip_mps:.2f} m/s 偏高，加重防滑惩罚")
            if is_mimic:
                set_override("w_feet_pos", round(float(cur_rcfg["w_feet_pos"]) * 1.2, 3), "同步强化足端落点约束")
            suggestions.append("加大足底滑移惩罚 w_foot_slip，迫使支撑脚踩实地面。")
            rationale.append("消除足底打滑：加大 w_foot_slip 负惩罚")

        # 5) Velocity / Joint tracking error
        if is_mimic and not under_amplitude:
            if joint_err > 0.20:
                issues.append(
                    {
                        "code": "joint_tracking_drift",
                        "severity": "high" if joint_err > 0.32 else "medium",
                        "title": "全身关节动作跟踪误差偏高",
                        "detail": f"29-DoF 平均关节误差 {joint_err:.3f} rad。",
                    }
                )
                set_override("w_q_lower", round(max(overrides.get("w_q_lower", 0.0), float(cur_rcfg["w_q_lower"]) * 1.25), 3), "提高下肢关节跟踪精度")
                set_override("w_q_upper", round(float(cur_rcfg["w_q_upper"]) * 1.25, 3), "提高上肢关节跟踪精度")
                suggestions.append("提高上下半身关节跟踪权重 w_q_lower / w_q_upper。")
                rationale.append("收紧闪身步动作还原度：提高 w_q_lower 与 w_q_upper")
            if vel_err > 0.22:
                issues.append(
                    {
                        "code": "root_vel_error",
                        "severity": "medium",
                        "title": "根部横向/前向速度跟踪滞后",
                        "detail": f"朝向系速度误差 {vel_err:.3f} m/s。",
                    }
                )
                set_override("w_root_vel", round(float(cur_rcfg["w_root_vel"]) * 1.3, 3), f"朝向系速度误差 {vel_err:.2f} m/s，提高速度跟踪权重")
                set_override("w_feet_pos", round(max(overrides.get("w_feet_pos", 0.0), float(cur_rcfg["w_feet_pos"]) * 1.2), 3), "协同拉升足端轨迹跟踪")
                suggestions.append("提高 w_root_vel 与 w_feet_pos，加强侧向闪身步位移爆发。")
                rationale.append("强化侧闪速度跟踪：提高 w_root_vel 与 w_feet_pos")
        elif not is_mimic:
            vel_thresh = 0.22 if task == "stand" else 0.30
            if vel_err > vel_thresh:
                issues.append(
                    {
                        "code": "vel_tracking_error",
                        "severity": "medium",
                        "title": "推力后速度漂移 / 速度跟踪误差偏大" if task == "stand" else "速度指令跟踪误差偏大",
                        "detail": f"近期平均速度误差 {vel_err:.3f} m/s。",
                    }
                )
                set_override("w_lin_vel", round(max(overrides.get("w_lin_vel", 0.0), float(cur_rcfg["w_lin_vel"]) * 1.25), 3), f"速度误差 {vel_err:.2f} m/s，提高速度跟踪权重")
                if task == "stand":
                    set_override("w_foot_slip", round(min(overrides.get("w_foot_slip", float(cur_rcfg["w_foot_slip"])), float(cur_rcfg["w_foot_slip"]) * 1.25), 3), "收紧防滑惩罚减少受推漂移")
                suggestions.append("提高速度追踪权重 w_lin_vel 并收紧防滑惩罚，减少受推后漂移。")
                rationale.append("收紧速度稳态：提高 w_lin_vel 权重")

        # 6) High torque / Jitter OR over-regularization
        if torque_rms > 65.0:
            issues.append(
                {
                    "code": "high_torque_jitter",
                    "severity": "medium",
                    "title": "电机力矩 RMS 偏高 / 高频抖动风险",
                    "detail": f"平均力矩 RMS 达 {torque_rms:.1f} Nm，可能影响真机/Sim2Sim 平滑性。",
                }
            )
            set_override("w_torque", round(float(cur_rcfg["w_torque"]) * 1.5, 4), f"力矩 RMS 达 {torque_rms:.1f} Nm，加强力矩正则")
            set_override("w_action_rate", round(float(cur_rcfg["w_action_rate"]) * 1.4, 4), "降低动作高频抖动")
            suggestions.append("加强力矩与动作变化率正则，平滑控制指令。")
            rationale.append("降低高频抖动：加强 w_torque 与 w_action_rate 惩罚")
        elif history and r_reg < -1.5 and torque_rms < 45.0:
            issues.append(
                {
                    "code": "over_regularization",
                    "severity": "medium",
                    "title": "正则惩罚过重，压制了动作幅度",
                    "detail": f"正则项合计 {r_reg:.2f}，但实际力矩仅 {torque_rms:.1f} Nm。",
                }
            )
            set_override("w_action_rate", round(float(cur_rcfg["w_action_rate"]) * 0.7, 4), "放宽动作变化率惩罚，释放动态响应")
            if not is_mimic:
                set_override("w_default_pos", round(float(cur_rcfg["w_default_pos"]) * 0.75, 3), "放宽默认位姿回拉约束")
            suggestions.append("适度放松动作变化率/默认位姿惩罚，释放策略表达能力。")
            rationale.append("避免过度正则：放宽 w_action_rate 约束")

        # 7) Slow convergence check
        if len(history) >= 20 and (step_rew - early_rew) < max(0.3, abs(early_rew) * 0.05) and ep_len < 320.0:
            issues.append(
                {
                    "code": "slow_convergence",
                    "severity": "medium",
                    "title": "训练收敛偏慢 / 奖励平台期",
                    "detail": f"从初期单步奖励 {early_rew:.2f} 到末期 {step_rew:.2f} 增益有限（KL={approx_kl:.4f}）。",
                }
            )
            suggestions.append("建议增加训练轮次或提升并行环境数，并加大核心任务奖励占比。")
            rationale.append("突破收敛平台：增加训练轮次并突出核心奖励项")

        # 8) Sim2Real 5-scenario Stress QA closed-loop diagnosis
        if stress_test:
            scenarios_by_id: dict[str, dict[str, Any]] = {}
            raw_scenarios = stress_test.get("scenarios")
            if isinstance(raw_scenarios, list):
                for sc in raw_scenarios:
                    if isinstance(sc, dict) and sc.get("id"):
                        scenarios_by_id[str(sc["id"]).strip()] = sc

            # 8a) Low-friction wet surface (μ=0.25) failure or high slip (> 250 mm/s)
            lf = scenarios_by_id.get("low_friction")
            if lf is not None:
                lf_passed = bool(lf.get("passed", True))
                lf_surv = float(lf.get("survived_s") or 0.0)
                lf_target = float(lf.get("target_s") or 0.0)
                lf_slip = float(lf.get("mean_slip_mm_s") or 0.0)
                lf_tilt = float(lf.get("max_tilt_deg") or 0.0)
                if (not lf_passed) or lf_slip > 250.0:
                    if not lf_passed:
                        lf_title = "Sim2Real 湿滑低摩擦压测失败（μ=0.25 失稳打滑）"
                        lf_detail = (
                            f"低摩擦工况 (μ=0.25) 仅存活 {lf_surv:.2f}/{lf_target:.1f}s 即失衡倒地"
                            f"（峰值倾角 {lf_tilt:.1f}°，足底平均滑移高达 {lf_slip:.1f} mm/s）。"
                        )
                    else:
                        lf_title = "Sim2Real 湿滑低摩擦压测足底滑移超标（> 250 mm/s）"
                        lf_detail = (
                            f"低摩擦工况 (μ=0.25) 虽存活 {lf_surv:.2f}/{lf_target:.1f}s，"
                            f"但足底平均滑移达 {lf_slip:.1f} mm/s（超过 250 mm/s 警戒线），湿滑路面易打滑失稳。"
                        )
                    issues.append(
                        {
                            "code": "stress_low_friction",
                            "severity": "high",
                            "title": lf_title,
                            "detail": lf_detail,
                        }
                    )
                    set_override(
                        "friction_min",
                        0.22,
                        f"低摩擦压测存活 {lf_surv:.2f}s / 滑移 {lf_slip:.1f} mm/s，将训练地面摩擦下限降至 0.22",
                    )
                    set_override(
                        "friction_max",
                        1.20,
                        "配合摩擦域随机化上限 1.20，覆盖湿滑瓷砖至干燥柏油路面",
                    )
                    if not under_amplitude:
                        base_slip_w = float(cur_rcfg.get("w_foot_slip", -0.35))
                        cur_slip_w = float(overrides.get("w_foot_slip", base_slip_w))
                        if is_mimic:
                            stronger_slip = round(min(cur_slip_w, min(base_slip_w * 2.0, -0.18)), 3)
                        else:
                            stronger_slip = round(min(cur_slip_w, min(base_slip_w * 1.5, -0.55)), 3)
                        set_override(
                            "w_foot_slip",
                            stronger_slip,
                            f"低摩擦压测滑移 {lf_slip:.1f} mm/s，强化支撑脚滑移惩罚至 {stronger_slip}",
                        )
                    suggestions.append(
                        f"针对低摩擦压测短板（存活 {lf_surv:.2f}s，滑移 {lf_slip:.1f} mm/s），"
                        "开启地面摩擦域随机化 friction_min=0.22 / friction_max=1.20 并加重 w_foot_slip。"
                    )
                    rationale.append("攻克湿滑低摩擦短板：加入 friction_min=0.22、friction_max=1.20 并强化 w_foot_slip")

            # 8b) +20ms communication latency & sensor noise failure
            lat = scenarios_by_id.get("latency_20ms")
            if lat is not None and not bool(lat.get("passed", True)):
                lat_surv = float(lat.get("survived_s") or 0.0)
                lat_target = float(lat.get("target_s") or 0.0)
                lat_tilt = float(lat.get("max_tilt_deg") or 0.0)
                lat_slip = float(lat.get("mean_slip_mm_s") or 0.0)
                issues.append(
                    {
                        "code": "stress_latency_20ms",
                        "severity": "high",
                        "title": "Sim2Real 真机 20ms 通信延迟压测失败",
                        "detail": (
                            f"真机通信延迟工况 (+20ms · 噪声) 仅存活 {lat_surv:.2f}/{lat_target:.1f}s 即失稳"
                            f"（峰值倾角 {lat_tilt:.1f}°，足底滑移 {lat_slip:.1f} mm/s）。"
                        ),
                    }
                )
                set_override(
                    "action_delay_prob",
                    0.5,
                    f"20ms 延迟压测仅存活 {lat_surv:.2f}s（倾角 {lat_tilt:.1f}°），以 50% 概率注入 1 步动作延迟",
                )
                set_override(
                    "obs_noise_scale",
                    0.55,
                    "匹配真机传感器噪声，将 obs_noise_scale 设为 0.55 提升延迟鲁棒性",
                )
                set_override(
                    "w_action_rate",
                    -0.02,
                    f"延迟下峰值倾角 {lat_tilt:.1f}°，收紧动作变化率正则至 -0.02 抑制高频振荡",
                )
                suggestions.append(
                    f"针对 +20ms 延迟压测失败（存活 {lat_surv:.2f}s，峰值倾角 {lat_tilt:.1f}°），"
                    "开启 action_delay_prob=0.5、obs_noise_scale=0.55 并收紧 w_action_rate=-0.02。"
                )
                rationale.append("攻克 +20ms 真机通信延迟短板：注入 action_delay_prob=0.5、obs_noise_scale=0.55 与 w_action_rate=-0.02")

            # 8c) +8 kg torso payload failure
            pl = scenarios_by_id.get("payload_8kg")
            if pl is not None and not bool(pl.get("passed", True)):
                pl_surv = float(pl.get("survived_s") or 0.0)
                pl_target = float(pl.get("target_s") or 0.0)
                pl_tilt = float(pl.get("max_tilt_deg") or 0.0)
                issues.append(
                    {
                        "code": "stress_payload_8kg",
                        "severity": "high",
                        "title": "Sim2Real 躯干负重压测失败（+8 kg 失衡）",
                        "detail": (
                            f"躯干 +8 kg 负重工况仅存活 {pl_surv:.2f}/{pl_target:.1f}s 即失衡倒地"
                            f"（峰值倾角 {pl_tilt:.1f}°），抗下压与刚度裕度不足。"
                        ),
                    }
                )
                set_override(
                    "ext_down_force_max_n",
                    90.0,
                    f"+8 kg 负重压测仅存活 {pl_surv:.2f}s，加入最高 90N 躯干下压外力课程模拟负重",
                )
                set_override(
                    "kp_rand_range",
                    0.12,
                    "开启 ±12% 关节刚度 Kp 域随机化，提升负载与执行器失配鲁棒性",
                )
                suggestions.append(
                    f"针对 +8 kg 负重压测失败（存活 {pl_surv:.2f}s），加入 ext_down_force_max_n=90.0 与 kp_rand_range=0.12。"
                )
                rationale.append("攻克 +8 kg 负重短板：加入 ext_down_force_max_n=90.0 与 kp_rand_range=0.12")

            # 8d) 100N lateral push disturbance failure
            lp = scenarios_by_id.get("lateral_push")
            if lp is not None and not bool(lp.get("passed", True)):
                lp_surv = float(lp.get("survived_s") or 0.0)
                lp_target = float(lp.get("target_s") or 0.0)
                lp_tilt = float(lp.get("max_tilt_deg") or 0.0)
                issues.append(
                    {
                        "code": "stress_lateral_push",
                        "severity": "high",
                        "title": "Sim2Real 强侧推抗扰压测失败（100N · 90°）",
                        "detail": (
                            f"100N 侧向推击工况仅存活 {lp_surv:.2f}/{lp_target:.1f}s 即失稳"
                            f"（峰值倾角 {lp_tilt:.1f}°），抗外力冲击能力不足。"
                        ),
                    }
                )
                set_override(
                    "push_force_max_n",
                    110.0,
                    f"100N 侧推压测仅存活 {lp_surv:.2f}s，将外推扰动课程上限提升至 110N",
                )
                suggestions.append(
                    f"针对 100N 侧推压测失败（存活 {lp_surv:.2f}s），将 push_force_max_n 提升至 110.0。"
                )
                rationale.append("攻克 100N 强侧推短板：将 push_force_max_n 提升至 110.0")

            # 8e) Bottlenecks inspection (standstill lag or uncovered non-READY bottlenecks)
            raw_bn = stress_test.get("bottlenecks")
            bottlenecks = [
                str(b).strip()
                for b in (raw_bn if isinstance(raw_bn, list) else [])
                if isinstance(b, str) and b.strip()
            ]
            if bottlenecks:
                if task == "walk" and any("原地站立" in b or "滞后" in b for b in bottlenecks):
                    if not any(iss.get("code") == "reward_hacking_standstill" for iss in issues):
                        bn_match = next(b for b in bottlenecks if "原地站立" in b or "滞后" in b)
                        issues.append(
                            {
                                "code": "stress_standstill_lag",
                                "severity": "high",
                                "title": "Sim2Real 压测检出行走速度滞后 / 原地站立",
                                "detail": bn_match,
                            }
                        )
                        set_override("w_standstill", -2.0, f"压测瓶颈：{bn_match}，加重原地滞留惩罚")
                        set_override(
                            "w_lin_vel",
                            round(max(overrides.get("w_lin_vel", 0.0), float(cur_rcfg.get("w_lin_vel", 6.5)) * 1.25), 3),
                            "提高前向速度跟踪奖励以消除原地站立滞后",
                        )
                        suggestions.append("针对压测检出的行走速度滞后，加重 w_standstill=-2.0 并拉升 w_lin_vel。")
                        rationale.append("消除压测原地滞后：加重 w_standstill 并提高 w_lin_vel")
                has_stress_issue = any(str(iss.get("code") or "").startswith("stress_") for iss in issues)
                if not has_stress_issue and str(stress_test.get("verdict") or "").upper() != "READY":
                    issues.append(
                        {
                            "code": "stress_bottlenecks",
                            "severity": "medium",
                            "title": (
                                f"Sim2Real 5 项压测存在短板（{stress_test.get('passed_count', '-')}/"
                                f"{stress_test.get('total_count', '-')} · {stress_test.get('verdict', 'CONDITIONAL')}）"
                            ),
                            "detail": "；".join(bottlenecks[:3]),
                        }
                    )
                    suggestions.append("针对压测瓶颈逐项补齐域随机化与奖励约束：" + "；".join(bottlenecks[:2]))

        if not issues:
            status = "healthy"
            suggestions.append("当前策略各项物理指标健康，可进入更高推力课程或切换到行走/闪身步任务。")
            if task == "stand":
                set_override("push_force_max_n", round(min(float(cur_rcfg.get("push_force_max_n", 110.0)) + 30.0, 160.0), 1), "基线收敛良好，抬高抗推训练上限")
                set_override("w_upright", round(float(cur_rcfg["w_upright"]) * 1.1, 3), "配合更高推力适度强化直立姿态")
                rationale.append("基线收敛良好：启动进阶抗推课程（提升 push_force_max_n）")
        else:
            severities = {item["severity"] for item in issues}
            status = "critical" if "high" in severities else "needs_tuning"

    # Explicit natural-language preference overrides from user prompt
    if any(k in text_l for k in ("打滑", "溜冰", "防滑", "slip")):
        set_override(
            "w_foot_slip",
            round(min(overrides.get("w_foot_slip", float(cur_rcfg["w_foot_slip"])), float(cur_rcfg["w_foot_slip"]) * 1.5), 3),
            "响应用户防滑要求，强化足底滑移惩罚",
        )
        rationale.append("响应用户防滑要求：强化 w_foot_slip")
    if any(k in text_l for k in ("防摔", "更稳", "抗推", "推力", "稳一点", "push")):
        if is_mimic:
            set_override("w_root_ori", round(max(overrides.get("w_root_ori", 0.0), float(cur_rcfg["w_root_ori"]) * 1.25), 3), "响应稳定性要求，强化躯干姿态对齐")
            set_override("push_force_max_n", max(float(cur_rcfg.get("push_force_max_n", 0.0)), 40.0), "加入轻量推力扰动增强动态鲁棒性")
        else:
            set_override("w_upright", round(max(overrides.get("w_upright", 0.0), float(cur_rcfg["w_upright"]) * 1.2), 3), "强化抗推直立稳定性")
            if "强" in instruction or "高" in instruction or "150" in instruction:
                set_override("push_force_max_n", 140.0, "拉高抗推扰动训练上限至 140N")
        rationale.append("响应用户稳定性/抗推要求：强化姿态与推力鲁棒性")
    if any(k in text_l for k in ("平滑", "抖动", "节能", "力矩", "smooth", "jitter")):
        set_override(
            "w_action_rate",
            round(min(overrides.get("w_action_rate", float(cur_rcfg["w_action_rate"])), float(cur_rcfg["w_action_rate"]) * 1.5), 4),
            "加强动作平滑性约束",
        )
        set_override(
            "w_torque",
            round(min(overrides.get("w_torque", float(cur_rcfg["w_torque"])), float(cur_rcfg["w_torque"]) * 1.4), 4),
            "降低电机力矩峰值",
        )
        rationale.append("响应用户平滑节能要求：加强动作变化率与力矩正则")
    if is_mimic and any(k in text_l for k in ("更像", "精准", "高精度", "完整", "还原", "细节", "抬脚", "幅度", "爆发")):
        set_override("sigma_q_lower", min(overrides.get("sigma_q_lower", 0.025), 0.025), "收紧下肢关节高斯带宽以还原完整跨步幅度")
        set_override("sigma_feet_pos", min(overrides.get("sigma_feet_pos", 0.012), 0.012), "收紧足端位置带宽，拉高摆动脚抬脚高度")
        set_override("w_q_lower", round(max(overrides.get("w_q_lower", 0.0), 4.5), 3), "提升下肢关节轨迹跟踪权重")
        set_override("w_q_upper", round(max(overrides.get("w_q_upper", 0.0), 2.5), 3), "提升上肢挥臂与转腰跟踪权重")
        set_override("w_feet_pos", round(max(overrides.get("w_feet_pos", 0.0), 3.5), 3), "强化足端三维位姿与高抬脚奖励")
        set_override("w_root_vel", round(max(overrides.get("w_root_vel", 0.0), 3.5), 3), "强化横向闪身爆发速度跟踪")
        rationale.append("提升全身闪身步动作幅度与还原度：收紧跟踪 sigma 并提高足端与速度权重")

    reward_notes = [
        {"key": k, "value": v, "reason": note_reasons.get(k) or _build_default_reward_notes({k: v}, task)[0]["reason"]}
        for k, v in overrides.items()
    ]

    diagnosis = {
        "status": status,
        "issues": issues,
        "metrics_summary": metrics_summary,
        "suggestions": suggestions,
    }
    return diagnosis, overrides, rationale, reward_notes


def _deterministic_plan(instruction: str, latest_run: dict[str, Any] | None = None) -> dict[str, Any]:
    text = (instruction or "").strip()
    text_l = text.lower()

    wants_eureka = _wants_eureka_intent(text_l)
    diagnose_only = any(kw in text_l for kw in ("仅分析", "只分析", "不要训练", "不训练", "仅诊断", "只看报告"))

    inferred_text_task = _infer_task_from_text(text_l)
    effective_run = latest_run
    if effective_run is None and wants_eureka:
        effective_run = load_latest_run(prefer_task=inferred_text_task)

    _, _, run_task = _extract_run_series(effective_run)

    # 1) Task inference
    if inferred_text_task:
        task = inferred_text_task
    elif run_task in VALID_TASKS:
        task = run_task
    else:
        task = "stand"

    # 2) Mode
    if diagnose_only:
        mode = "diagnose"
    elif wants_eureka:
        mode = "eureka_refine"
    else:
        mode = "train"

    # 3) GPU selection
    gpu = ""
    for cand in ("H100", "A100", "L4", "T4"):
        if cand.lower() in text_l:
            gpu = cand
            break
    is_full = any(kw in text_l for kw in ("完整", "精训", "高质量", "深度", "正式", "full", "production"))
    is_quick = any(kw in text_l for kw in ("快速", "冒烟", "试跑", "测试", "验证", "demo", "quick", "fast"))

    if not gpu:
        if task == "shanshenbu" and is_full and not is_quick:
            gpu = "A100"
        else:
            gpu = "L4"

    # 4) Iterations & num_envs
    iter_match = re.search(r"(\d{2,4})\s*(?:轮|次|iter|iters|iterations)", text_l)
    env_match = re.search(r"(\d{3,4})\s*(?:个?环境|并行|envs?)", text_l)

    if iter_match:
        iterations = max(20, min(2000, int(iter_match.group(1))))
    elif is_quick:
        iterations = 60
    elif task == "shanshenbu":
        iterations = 320 if (is_full or mode == "eureka_refine") else 260
    elif task == "walk":
        iterations = 240 if is_full else 180
    else:
        iterations = 160 if (is_full or mode == "eureka_refine") else 120

    if env_match:
        num_envs = max(256, min(8192, int(env_match.group(1))))
    elif gpu in ("A100", "H100") and not is_quick:
        num_envs = 4096
    else:
        num_envs = 2048

    # 5) Diagnose & build reward overrides
    diagnosis, reward_overrides, rationale, reward_notes = diagnose_run(effective_run, task, instruction=text)

    if not iter_match and any(iss.get("code") == "slow_convergence" for iss in diagnosis["issues"]):
        iterations = min(450, iterations + 60)

    # 6) Policy ID & Name
    src_pid = str(diagnosis["metrics_summary"].get("policy_id") or "")
    if mode == "eureka_refine":
        ver_match = re.search(r"_v(\d+)$", src_pid)
        next_ver = int(ver_match.group(1)) + 1 if ver_match else 2
        suffix = f"v{next_ver}"
    else:
        suffix = "full_v1" if is_full else "v1"
    policy_id = f"l7_{task}_{suffix}"
    base_title = TASK_DEFAULT_NAMES[task]
    if mode == "eureka_refine":
        policy_name = f"{base_title} ({suffix} 进化版)"
    elif is_full:
        policy_name = f"{base_title} (完整精训)"
    else:
        policy_name = base_title

    est_min, est_cu = estimate_cost(task, gpu, iterations, num_envs)

    # 7) Concise Chinese explanation
    parts: list[str] = []
    if mode == "eureka_refine":
        ms = diagnosis["metrics_summary"]
        src_label = src_pid or "历史训练"
        if ms.get("stress_passed_count") is not None and ms.get("stress_total_count") is not None:
            parts.append(
                f"已基于 {src_label} 的实测遥测、Sim2Sim 体检与 5 项 Sim2Real 压测"
                f"（{ms['stress_passed_count']}/{ms['stress_total_count']} 通过，"
                f"就绪度 {ms.get('stress_score', '-')} · {ms.get('stress_verdict', '-')}）生成 `{task}` 进化方案。"
            )
        else:
            parts.append(f"已基于 {src_label} 的实测遥测与 Sim2Sim 动作体检生成 `{task}` 进化方案。")
        if diagnosis["issues"]:
            issue_titles = "；".join(i["title"] for i in diagnosis["issues"][:3])
            parts.append(f"核心诊断：{issue_titles}。")
        else:
            parts.append("各项核心物理指标表现健康，建议进入进阶课程进一步拉高鲁棒性。")
    elif mode == "diagnose":
        parts.append(f"已完成 `{task}` 策略日志与动作体检诊断（未自动发起训练）。")
    else:
        task_desc = {
            "stand": "12-DoF 真重力抗推站立策略（含周期随机水平推力课程）",
            "walk": "12-DoF 全向速度指令行走策略（含步态相位与抬脚净空塑造）",
            "shanshenbu": "29-DoF 全身 BeyondMimic 闪身步模仿策略（163 维目标条件观测 + 85% RSI + 紧高斯核）",
        }[task]
        parts.append(f"规划启动 {task_desc}。")

    if rationale:
        parts.append("调优要点：" + "；".join(dict.fromkeys(rationale)) + "。")

    return {
        "mode": mode,
        "task": task,
        "gpu": gpu,
        "iterations": int(iterations),
        "num_envs": int(num_envs),
        "policy_id": policy_id,
        "policy_name": policy_name,
        "reward_overrides": reward_overrides,
        "reward_notes": reward_notes,
        "estimated_minutes": est_min,
        "estimated_compute_units": est_cu,
        "explanation_zh": "".join(parts),
        "diagnosis": diagnosis,
        "planner_source": "rule_fallback",
        "planner_model": "",
    }


def _probe_local_gateway_models(timeout: float = 0.6) -> tuple[str, str] | None:
    """Fast probe of local OpenAI-compatible DeepSeek gateway at 127.0.0.1:3425."""
    if os.environ.get("RL_DISABLE_LOCAL_GATEWAY", "").strip().lower() in ("1", "true", "yes"):
        return None
    req = urllib.request.Request(
        f"{LOCAL_GATEWAY_URL}/models",
        method="GET",
        headers={"Accept": "application/json", "Authorization": f"Bearer {LOCAL_GATEWAY_SENTINEL}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None
    items = body.get("data") if isinstance(body, dict) else []
    models = [str(m.get("id")) for m in (items if isinstance(items, list) else []) if isinstance(m, dict) and m.get("id")]
    if not models:
        return None
    if "auto/deepseek-v4.1-flash" in models:
        chosen = "auto/deepseek-v4.1-flash"
    else:
        chosen = next((m for m in models if "deepseek" in m.lower()), models[0])
    return LOCAL_GATEWAY_URL, chosen


def _resolve_llm_endpoint() -> tuple[str, str, str] | None:
    """Resolve active LLM endpoint as ``(base_url, api_key, model)`` or ``None``."""
    # 1. Reuse Studio's own saved LLM config if available
    try:
        from studio.nl.controller import NLController

        cfg = NLController(None).load_config()
        if isinstance(cfg, dict) and cfg.get("use_llm", True):
            provider = str(cfg.get("provider") or "deepseek")
            base_url = str(cfg.get("base_url") or "").strip().rstrip("/")
            model = str(cfg.get("model") or "").strip()
            api_key = str(cfg.get("api_key") or "").strip()
            if api_key and base_url and model:
                return base_url, api_key, model
            if provider == "local_deepseek":
                probed = _probe_local_gateway_models()
                if probed:
                    return base_url or probed[0], LOCAL_GATEWAY_SENTINEL, model or probed[1]
    except Exception:
        pass

    # 2. Explicit environment variables
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if ds_key:
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip().rstrip("/")
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"
        return base_url, ds_key, model

    oa_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if oa_key:
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        return base_url, oa_key, model

    # 3. Auto-discover live local DeepSeek gateway (127.0.0.1:3425)
    probed = _probe_local_gateway_models()
    if probed:
        return probed[0], LOCAL_GATEWAY_SENTINEL, probed[1]

    return None


def _sanitize_override_value(key: str, raw_val: float, base_val: float) -> float | None:
    """Keep LLM-proposed reward/sigma/DR overrides inside physically sensible numeric bounds."""
    if not (isinstance(raw_val, (int, float)) and raw_val == raw_val and abs(raw_val) < 1e4):
        return None
    val = float(raw_val)
    if key == "w_standstill":
        if val > 0:
            val = -val
        return round(max(-50.0, min(0.0, val)), 4)
    if key in _NEGATIVE_ONLY_KEYS:
        if val > 0:
            val = -val
        return round(max(-50.0, min(-1e-4, val)), 4)
    if key.startswith("sigma_"):
        return round(max(0.001, min(5.0, abs(val))), 4)
    if key == "max_lower_mse":
        return round(max(0.04, min(1.5, abs(val))), 4)
    if key == "max_feet_err2":
        return round(max(0.06, min(2.0, abs(val))), 4)
    if key == "dynamic_rsi_boost":
        return round(max(0.0, min(10.0, val)), 2)
    if key == "rsi_prob":
        return round(max(0.0, min(0.98, val)), 3)
    if key == "action_delay_prob":
        return round(max(0.0, min(1.0, val)), 3)
    if key in ("kp_rand_range", "kd_rand_range"):
        return round(max(0.0, min(0.5, val)), 3)
    if key == "ext_down_force_max_n":
        return round(max(0.0, min(250.0, val)), 1)
    if key == "friction_min":
        return round(max(0.05, min(2.0, val)), 3)
    if key == "friction_max":
        return round(max(0.1, min(3.0, val)), 3)
    if key == "slip_contact_z":
        return round(max(0.005, min(0.15, val)), 4)
    if key == "obs_noise_scale":
        return round(max(0.0, min(5.0, val)), 3)
    if key.startswith(_POSITIVE_ONLY_PREFIXES) and base_val >= 0:
        return round(max(0.0, min(500.0, val)), 4)
    return round(val, 4)


def _extract_json_object(content: str) -> dict[str, Any] | None:
    """Strip markdown fences, trailing commas, or stray prose and parse the top-level JSON object."""
    s = (content or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s).strip()
    candidates = [s]
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        sub = s[start : end + 1]
        candidates.append(sub)
        # Tolerate trailing commas before } or ] occasionally emitted by LLMs
        candidates.append(re.sub(r",\s*([}\]])", r"\1", sub))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


_PLANNER_AGENT_CTX: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "eureka_planner_agent_id",
    default=None,
)


@contextlib.contextmanager
def planner_agent_context(planner_agent_id: str | None) -> Iterator[None]:
    """Temporarily bind a CLI/ACP planner_agent_id for nested ``plan_from_nl`` calls."""
    token = _PLANNER_AGENT_CTX.set(planner_agent_id)
    try:
        yield
    finally:
        _PLANNER_AGENT_CTX.reset(token)


def _build_planner_prompts(
    instruction: str,
    fallback_plan: dict[str, Any],
    latest_run: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    history, prev_rcfg, _ = _extract_run_series(latest_run)
    sim2sim = (
        latest_run.get("sim2sim_eval")
        if isinstance(latest_run, dict) and isinstance(latest_run.get("sim2sim_eval"), dict)
        else {}
    )
    stress_test = (
        latest_run.get("stress_test")
        if isinstance(latest_run, dict) and isinstance(latest_run.get("stress_test"), dict)
        else {}
    )
    stress_summary = _summarize_stress_test(stress_test)
    meta = (
        latest_run.get("policy_meta")
        if isinstance(latest_run, dict) and isinstance(latest_run.get("policy_meta"), dict)
        else {}
    )

    # Compact, high-signal physical evidence payload (keeps thinking-model latency ~6-10s)
    def _compact_row(r: dict[str, Any]) -> dict[str, Any]:
        keys = ("iter", "ep_len", "step_reward", "tilt_deg", "joint_err_rad", "vel_err", "slip_mps", "torque_rms", "fall_rate")
        return {k: r[k] for k in keys if k in r}

    target_task = fallback_plan["task"]
    context_payload: dict[str, Any] = {
        "user_instruction": instruction,
        "inferred_task": target_task,
        "previous_run": {
            "policy_id": (latest_run or {}).get("policy_id") or (latest_run or {}).get("run_id") or "none",
            "obs_adapter": meta.get("obs_adapter") or "unknown",
            "obs_dim": meta.get("obs_dim"),
            "reward_config": prev_rcfg,
            "train_first_last": [_compact_row(history[0]), _compact_row(history[-1])] if history else [],
            "sim2sim_unperturbed": sim2sim.get("unperturbed"),
            "sim2sim_max_push_n": sim2sim.get("max_survived_push_n"),
            "sim2sim_motion_fidelity": sim2sim.get("motion_fidelity"),
        },
        "stress_test_summary": stress_summary,
        "mjx_scale_anchors": {
            "gpu_choices": list(VALID_GPUS),
            "iterations_range": "stand: 120~200, walk: 180~300, shanshenbu: 260~360 (L4 2048 envs 或 A100 4096 envs)",
            "sim2real_dr_anchors": (
                "Sim2Real 5 项压测短板 -> 对应域随机化与奖励配方（所有键均已放行）："
                "(1) low_friction 失败或 mean_slip_mm_s > 250 -> 必设 friction_min=0.22, friction_max=1.20 并强化 w_foot_slip；"
                "(2) latency_20ms 失败 -> 必设 action_delay_prob=0.5, obs_noise_scale=0.55, w_action_rate=-0.02；"
                "(3) payload_8kg 失败 -> 必设 ext_down_force_max_n=90.0, kp_rand_range=0.12；"
                "(4) lateral_push 失败 -> 必设 push_force_max_n=110.0；"
                "其余可用 DR 键：kd_rand_range, slip_contact_z, w_standstill。"
            ),
            "shanshenbu_v2_upgrade": (
                "新版已升级: (1) 163 维 BeyondMimic 目标条件观测(mimic_tracking, 含当前+5步前瞻误差); "
                "(2) 残差动作模式 action_mode='residual_ref' (target_q = ref_q[k+1] + action*0.35), 消除大摆幅探索障碍; "
                "(3) 动态帧加权 RSI (dynamic_rsi_boost=3.0) 聚焦 4 段爆发帧; "
                "(4) 实测站桩不动峰值 lower_mse=0.106, feet_err2=0.323。默认校准基线: "
                "sigma_q_lower=0.018(0.012~0.03), sigma_q_upper=0.035(0.02~0.05), sigma_feet_pos=0.012, "
                "sigma_root_vel=0.18, sigma_root_z=0.004, max_lower_mse=0.08, max_feet_err2=0.16, "
                "w_q_lower=5.0, w_q_upper=3.0, w_feet_pos=4.0, w_root_vel=3.8, w_alive=0.4, w_foot_slip=-0.15, push_force_max_n=0。"
            ),
        },
        "allowed_override_keys": _numeric_reward_keys(target_task),
    }

    system_prompt = (
        "你是 Robotera L7 人形机器人（29-DoF，64.6kg）的强化学习架构师与 LLM-Eureka 教练。"
        "严格基于输入中的真实训练遥测、sim2sim_motion_fidelity 与 stress_test_summary（5 项 Sim2Real 压测）实测数据分析，"
        "必须引用真实数字（readiness_score、passed_ratio、各工况 survived_s / mean_slip_mm_s / max_tilt_deg 与 bottlenecks），绝不编造。"
        "关键工程原则："
        "(1) 若 pass_verdict=='UNDER_AMPLITUDE'，切勿加大 w_foot_slip 锁死抬脚，且先保持 push_force_max_n=0 专注把动作幅度冲到 PASS；"
        "(2) 若 stress_test_summary 存在失败工况或 low_friction 高打滑（>250 mm/s），必须在 reward_overrides 中精准对症下药："
        "low_friction -> friction_min=0.22, friction_max=1.20 及更强 w_foot_slip；"
        "latency_20ms -> action_delay_prob=0.5, obs_noise_scale=0.55, w_action_rate=-0.02；"
        "payload_8kg -> ext_down_force_max_n=90.0, kp_rand_range=0.12；"
        "lateral_push -> push_force_max_n=110.0；"
        "(3) reward_overrides 精选最关键的 4~10 个参数（避免冗余刷屏），每个 reward_notes 的 reason 精炼在 30 字以内并引用真实数字。\n"
        "只输出一个紧凑合法 JSON 对象（不要 markdown 代码块，不要长篇思考）：\n"
        '{"mode":"train|eureka_refine|diagnose","task":"stand|walk|shanshenbu","gpu":"T4|L4|A100|H100",'
        '"iterations":320,"num_envs":2048,"policy_id":"l7_shanshenbu_v3","policy_name":"中文名",'
        '"reward_overrides":{"参数名":数值},'
        '"reward_notes":[{"key":"参数名","value":数值,"reason":"30字内含真实数字的依据"}],'
        '"explanation_zh":"2~3句含真实数字的精炼方案摘要",'
        '"diagnosis_summary_zh":"一句话诊断结论",'
        '"diagnosis_issues":[{"title":"短标题","detail":"含真实数字","severity":"high|medium|low"}],'
        '"diagnosis_suggestions":["可执行建议1","可执行建议2"]}'
    )
    return system_prompt, context_payload


def _finalize_llm_plan(
    parsed: dict[str, Any],
    fallback_plan: dict[str, Any],
    *,
    planner_source: str,
    planner_model: str,
) -> dict[str, Any]:
    """Validate and sanitize a raw LLM/ACP planner JSON object into a complete plan dict."""
    mode = str(parsed.get("mode") or fallback_plan["mode"]).strip().lower()
    if mode not in VALID_MODES:
        mode = fallback_plan["mode"]

    task = str(parsed.get("task") or fallback_plan["task"]).strip().lower()
    if task not in VALID_TASKS:
        task = fallback_plan["task"]

    gpu = str(parsed.get("gpu") or fallback_plan["gpu"]).strip().upper()
    if gpu not in VALID_GPUS:
        gpu = fallback_plan["gpu"]

    try:
        iterations = max(20, min(2000, int(parsed.get("iterations", fallback_plan["iterations"]))))
    except Exception:
        iterations = fallback_plan["iterations"]

    try:
        num_envs = max(256, min(8192, int(parsed.get("num_envs", fallback_plan["num_envs"]))))
    except Exception:
        num_envs = fallback_plan["num_envs"]

    base_dict = _base_reward_dict(task)
    allowed_keys = set(_numeric_reward_keys(task))
    raw_overrides = parsed.get("reward_overrides")
    clean_overrides: dict[str, float] = {}
    if isinstance(raw_overrides, dict):
        for k, v in raw_overrides.items():
            if k in allowed_keys and isinstance(v, (int, float)) and not isinstance(v, bool):
                sanitized = _sanitize_override_value(k, float(v), float(base_dict[k]))
                if sanitized is not None:
                    clean_overrides[k] = sanitized
    if "friction_min" in clean_overrides and "friction_max" in clean_overrides:
        if clean_overrides["friction_min"] > clean_overrides["friction_max"]:
            clean_overrides["friction_max"] = clean_overrides["friction_min"]
    if not clean_overrides and fallback_plan["reward_overrides"] and task == fallback_plan["task"]:
        clean_overrides = dict(fallback_plan["reward_overrides"])

    raw_notes = parsed.get("reward_notes")
    clean_notes: list[dict[str, Any]] = []
    noted_keys: set[str] = set()
    if isinstance(raw_notes, list):
        for item in raw_notes:
            if not isinstance(item, dict):
                continue
            k = str(item.get("key") or "").strip()
            reason = str(item.get("reason") or "").strip()
            if not k or not reason or k not in allowed_keys:
                continue
            val = clean_overrides.get(k)
            if val is None and isinstance(item.get("value"), (int, float)) and not isinstance(item.get("value"), bool):
                val = _sanitize_override_value(k, float(item["value"]), float(base_dict[k]))
                if val is not None:
                    clean_overrides[k] = val
            clean_notes.append({"key": k, "value": val, "reason": reason})
            noted_keys.add(k)
    elif isinstance(raw_notes, dict):
        for k, reason in raw_notes.items():
            if k in allowed_keys and isinstance(reason, str) and reason.strip():
                clean_notes.append({"key": k, "value": clean_overrides.get(k), "reason": reason.strip()})
                noted_keys.add(k)

    for k, v in clean_overrides.items():
        if k not in noted_keys:
            clean_notes.append(_build_default_reward_notes({k: v}, task)[0])

    diag = dict(fallback_plan["diagnosis"])
    llm_summary = str(parsed.get("diagnosis_summary_zh") or "").strip()
    if llm_summary:
        diag["summary_zh"] = llm_summary
    llm_issues = parsed.get("diagnosis_issues")
    if isinstance(llm_issues, list) and llm_issues:
        clean_issues: list[dict[str, Any]] = []
        for idx, iss in enumerate(llm_issues[:6]):
            if isinstance(iss, dict) and (iss.get("title") or iss.get("detail")):
                sev = str(iss.get("severity") or "medium").lower()
                if sev not in ("high", "medium", "low"):
                    sev = "medium"
                clean_issues.append(
                    {
                        "code": str(iss.get("code") or f"llm_issue_{idx + 1}"),
                        "severity": sev,
                        "title": str(iss.get("title") or "关键问题").strip(),
                        "detail": str(iss.get("detail") or "").strip(),
                    }
                )
            elif isinstance(iss, str) and iss.strip():
                clean_issues.append({"code": f"llm_issue_{idx + 1}", "severity": "medium", "title": iss.strip(), "detail": ""})
        if clean_issues:
            diag["issues"] = clean_issues
            sevs = {i["severity"] for i in clean_issues}
            diag["status"] = "critical" if "high" in sevs else "needs_tuning"
    llm_sugg = parsed.get("diagnosis_suggestions")
    if isinstance(llm_sugg, list) and llm_sugg:
        clean_sugg = [str(s).strip() for s in llm_sugg if isinstance(s, str) and s.strip()][:6]
        if clean_sugg:
            diag["suggestions"] = clean_sugg

    policy_id_raw = str(parsed.get("policy_id") or fallback_plan["policy_id"])
    policy_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", policy_id_raw).strip("_").lower() or fallback_plan["policy_id"]
    policy_name = str(parsed.get("policy_name") or fallback_plan["policy_name"]).strip() or fallback_plan["policy_name"]
    explanation_zh = str(parsed.get("explanation_zh") or fallback_plan["explanation_zh"]).strip() or fallback_plan["explanation_zh"]

    est_min, est_cu = estimate_cost(task, gpu, iterations, num_envs)
    return {
        "mode": mode,
        "task": task,
        "gpu": gpu,
        "iterations": iterations,
        "num_envs": num_envs,
        "policy_id": policy_id,
        "policy_name": policy_name,
        "reward_overrides": clean_overrides,
        "reward_notes": clean_notes,
        "estimated_minutes": est_min,
        "estimated_compute_units": est_cu,
        "explanation_zh": explanation_zh,
        "diagnosis": diag,
        "planner_source": planner_source,
        "planner_model": planner_model,
    }


def _call_deepseek_planner(
    instruction: str,
    fallback_plan: dict[str, Any],
    latest_run: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Live System-2 DeepSeek/OpenAI planner grounded in real training & Sim2Sim motion_fidelity."""
    endpoint = _resolve_llm_endpoint()
    if endpoint is None:
        return None
    base_url, api_key, model = endpoint
    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

    system_prompt, context_payload = _build_planner_prompts(instruction, fallback_plan, latest_run)

    payload_dict: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(context_payload, ensure_ascii=False)},
        ],
    }
    # Avoid response_format on thinking/local-gateway models; never cap max_tokens tightly
    # because reasoning_content shares the token budget on thinking models.
    if base_url != LOCAL_GATEWAY_URL and "reasoner" not in model.lower() and "flash" not in model.lower():
        payload_dict["response_format"] = {"type": "json_object"}

    body = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    parsed: dict[str, Any] | None = None
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                raw = json.loads(resp.read().decode("utf-8", "replace"))
            content = raw["choices"][0]["message"].get("content") or ""
            parsed = _extract_json_object(content)
            if isinstance(parsed, dict):
                break
            last_err = ValueError(f"LLM returned unparseable JSON (len={len(content)})")
        except Exception as exc:
            last_err = exc
        if attempt == 0:
            import time as _time

            LOG.warning("DeepSeek RL coach attempt 1 failed (%s); retrying once...", last_err)
            _time.sleep(1.0)
    if not isinstance(parsed, dict):
        if last_err is not None:
            raise last_err
        return None

    return _finalize_llm_plan(
        parsed,
        fallback_plan,
        planner_source="llm",
        planner_model=model,
    )


def _call_cli_acp_planner(
    instruction: str,
    fallback_plan: dict[str, Any],
    latest_run: dict[str, Any] | None,
    agent_id: str,
) -> dict[str, Any] | None:
    """Invoke a local ACP or CLI agent for single-turn structured JSON RL Eureka planning."""
    req_id = str(agent_id or "").strip().lower()
    if not req_id:
        return None

    from studio.agent.acp_client import ACP_MANAGER
    from studio.agent.cli_bridge import CLI_AGENT_REGISTRY

    acp_agents = {str(a["id"]).lower(): a for a in ACP_MANAGER.list_agents()}
    cli_agents = {str(p["id"]).lower(): p for p in CLI_AGENT_REGISTRY.detect_all()}

    resolved_id = req_id
    use_acp = False
    if req_id == "auto":
        acp_hit = next((aid for aid, info in acp_agents.items() if info.get("installed")), None)
        if acp_hit:
            resolved_id = acp_hit
            use_acp = True
        else:
            cli_hit = next((cid for cid, info in cli_agents.items() if info.get("installed")), None)
            if cli_hit:
                resolved_id = cli_hit
                use_acp = False
            else:
                return None
    else:
        custom_key = req_id if req_id.startswith("custom:") else f"custom:{req_id}"
        if req_id in acp_agents and acp_agents[req_id].get("installed"):
            resolved_id = req_id
            use_acp = True
        elif custom_key in acp_agents and acp_agents[custom_key].get("installed"):
            resolved_id = custom_key
            use_acp = True
        elif req_id in cli_agents and cli_agents[req_id].get("installed"):
            resolved_id = req_id
            use_acp = False
        else:
            raise RuntimeError(f"指定的本地 ACP/CLI Agent 不可用或未安装: {agent_id}")

    system_prompt, context_payload = _build_planner_prompts(instruction, fallback_plan, latest_run)
    single_turn_prompt = (
        f"{system_prompt}\n\n"
        "严格要求：不要调用任何外部工具或修改文件，直接基于下方实测 JSON 输出唯一合法 JSON 对象：\n"
        f"{json.dumps(context_payload, ensure_ascii=False)}"
    )

    collected_chunks: list[str] = []
    if use_acp:
        snap = ACP_MANAGER.create_session(
            resolved_id,
            auto_approve=True,
            attach_mcp=False,
        )
        sid = str(snap["session_id"])
        try:
            for ev_name, ev_data in ACP_MANAGER.stream_prompt(sid, single_turn_prompt, timeout_s=90.0):
                if ev_name == "delta" and isinstance(ev_data, dict):
                    txt = str(ev_data.get("text") or "")
                    if txt:
                        collected_chunks.append(txt)
                elif ev_name == "error" and isinstance(ev_data, dict):
                    raise RuntimeError(str(ev_data.get("error") or "ACP planner error"))
        finally:
            ACP_MANAGER.close_session(sid)
    else:
        for ev_name, ev_data in CLI_AGENT_REGISTRY.stream_chat(
            resolved_id,
            single_turn_prompt,
            timeout_s=90.0,
        ):
            if ev_name == "delta" and isinstance(ev_data, dict):
                txt = str(ev_data.get("text") or "")
                if txt:
                    collected_chunks.append(txt)
            elif ev_name == "error" and isinstance(ev_data, dict):
                raise RuntimeError(str(ev_data.get("error") or "CLI planner error"))

    raw_text = "".join(collected_chunks).strip()
    parsed = _extract_json_object(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"ACP/CLI planner ({resolved_id}) returned unparseable JSON (len={len(raw_text)})")

    return _finalize_llm_plan(
        parsed,
        fallback_plan,
        planner_source="acp_cli",
        planner_model=resolved_id,
    )


def plan_from_nl(
    instruction: str,
    latest_run: dict[str, Any] | None = None,
    planner_agent_id: str | None = None,
) -> dict[str, Any]:
    """Parse Chinese natural language RL instruction into a structured System-2 training / Eureka plan.

    Always returns a validated dict with keys:
      ``mode``, ``task``, ``gpu``, ``iterations``, ``num_envs``, ``policy_id``,
      ``policy_name``, ``reward_overrides``, ``reward_notes``, ``estimated_minutes``,
      ``estimated_compute_units``, ``explanation_zh``, ``diagnosis``,
      ``planner_source`` (``"llm"``, ``"acp_cli"``, or ``"rule_fallback"``), ``planner_model``.
    """
    effective_run = latest_run
    if effective_run is None:
        text_l = (instruction or "").lower()
        inferred = _infer_task_from_text(text_l)
        if inferred:
            effective_run = load_latest_run(prefer_task=inferred)
        elif _wants_eureka_intent(text_l):
            effective_run = load_latest_run()

    fallback = _deterministic_plan(instruction, latest_run=effective_run)

    raw_agent = planner_agent_id if planner_agent_id is not None else _PLANNER_AGENT_CTX.get()
    eff_agent = str(raw_agent).strip().lower() if raw_agent is not None and str(raw_agent).strip() else None

    if eff_agent and eff_agent not in ("auto", "http", "deepseek", "llm"):
        try:
            acp_plan = _call_cli_acp_planner(instruction, fallback, effective_run, eff_agent)
            if acp_plan is not None:
                return acp_plan
        except Exception as exc:
            LOG.warning("ACP/CLI RL coach (%s) fallback triggered (%s): %s", eff_agent, type(exc).__name__, exc)
            fallback["planner_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        return fallback

    try:
        llm_plan = _call_deepseek_planner(instruction, fallback, effective_run)
        if llm_plan is not None:
            return llm_plan
    except Exception as exc:
        LOG.warning("DeepSeek RL coach fallback triggered (%s): %s", type(exc).__name__, exc)
        fallback["planner_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:120]}"

    if eff_agent == "auto":
        try:
            acp_plan = _call_cli_acp_planner(instruction, fallback, effective_run, "auto")
            if acp_plan is not None:
                return acp_plan
        except Exception as exc:
            LOG.warning("Auto ACP/CLI RL coach fallback triggered (%s): %s", type(exc).__name__, exc)
            fallback["planner_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    return fallback


if __name__ == "__main__":
    import sys

    prompt = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "优化闪身步"
    print(json.dumps(plan_from_nl(prompt), ensure_ascii=False, indent=2))
