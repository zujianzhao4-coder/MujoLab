#!/usr/bin/env python3
"""Dedicated Sim2Sim verifier for 29-DoF L7 Shanshenbu BeyondMimic/DeepMimic ONNX policies.

Evaluates the trained ONNX policy on the full STL L7 XML
(``models/robotera/l7/l7_29dof_neck_fixed.xml``) under ``-9.81 m/s^2`` gravity via
``studio.policy.runner.PolicyRunner`` against the 50 Hz reference trajectory
(``rl_lab/assets/shanshenbu_ref.npz`` or the policy's bundled ``ref_motion.npz``).

Measures:
  - Full 7.16 s choreography survival and completion ratio
  - Lower-body 12-DoF and upper-body 17-DoF joint tracking RMSE (rad and deg)
  - Honest per-joint and whole-body ``motion_fidelity`` audit (lateral travel,
    pelvis crouch, right-foot max lift, lower/upper joint span ratios, top-5
    weakest joints, and ``pass_verdict``: ``PASS`` / ``UNDER_AMPLITUDE`` / ``FELL``)
  - Pelvis tilt, height, and lateral sidestep velocity range
  - Grounded foot skating speed (mm/s) and torque RMS
  - Progressive push survival (40N -> 120N) during motion execution
  - Optional 2x3 keyframe visual contact sheet (``--contact-sheet`` or auto-saved
    with ``--save-report``) at ``t = 0.0, 1.3, 2.7, 4.2, 5.8, 6.4 s``
  - Optional 1080p studio MP4 export (``--export-mp4`` / ``--no-mp4``)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rl_lab.train_l7_mimic import L7_ALL_JOINTS
from studio.policy.runner import PolicyRunner

SOLE_LOCAL = np.array([0.0394, 0.0, -0.0680], dtype=np.float64)
CONTACT_SHEET_TIMES: tuple[float, ...] = (0.0, 1.3, 2.7, 4.2, 5.8, 6.4)
TASK_DEFAULT_REFS: dict[str, str] = {
    "shanshenbu": "shanshenbu_ref.npz",
    "athletic_jump": "athletic_jump_ref.npz",
    "kungfu_kick": "kungfu_kick_ref.npz",
}
TASK_CONTACT_TIMES: dict[str, tuple[float, ...]] = {
    "shanshenbu": (0.0, 1.3, 2.7, 4.2, 5.8, 6.4),
    "athletic_jump": (0.0, 1.0, 1.7, 2.05, 2.5, 3.8),
    "kungfu_kick": (0.0, 1.0, 1.94, 2.8, 3.8, 4.54),
}
CONTACT_TILE_SIZE: tuple[int, int] = (640, 420)
CONTACT_CAM_AZIMUTH = 240.0
CONTACT_CAM_ELEVATION = -12.0
CONTACT_CAM_DISTANCE_SCALE = 1.90


def _load_pil_font(size: int) -> Any:
    """Load a crisp sans/mono TrueType font with safe Pillow fallback."""
    from PIL import ImageFont

    candidates = (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10
        return ImageFont.load_default()


def _compose_contact_sheet(
    captures: list[dict[str, Any]],
    out_path: Path,
    *,
    policy_id: str,
    fidelity: dict[str, Any] | None = None,
    tile_size: tuple[int, int] = CONTACT_TILE_SIZE,
    sheet_times: tuple[float, ...] = CONTACT_SHEET_TIMES,
) -> Path:
    """Render a crisp 2x3 keyframe contact sheet with telemetry overlays via Pillow."""
    from PIL import Image, ImageDraw

    tile_w, tile_h = int(tile_size[0]), int(tile_size[1])
    cols, rows = 3, 2
    pad = 8
    header_h = 44
    canvas_w = pad + cols * tile_w + (cols - 1) * pad + pad
    canvas_h = header_h + pad + rows * tile_h + (rows - 1) * pad + pad

    canvas = Image.new("RGBA", (canvas_w, canvas_h), (18, 22, 30, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_pil_font(17)
    badge_font = _load_pil_font(15)
    label_font = _load_pil_font(15)

    # Top header bar with policy ID and motion fidelity summary
    draw.rectangle([0, 0, canvas_w, header_h], fill=(12, 16, 24, 255))
    draw.line([(0, header_h - 1), (canvas_w, header_h - 1)], fill=(45, 55, 72, 255), width=1)
    header_left = f"{policy_id}  |  Sim2Sim Keyframes (l7_29dof_neck_fixed.xml)"
    draw.text((14, 12), header_left, fill=(241, 245, 249, 255), font=title_font)

    if isinstance(fidelity, dict):
        verdict = str(fidelity.get("pass_verdict") or "UNKNOWN")
        verdict_colors = {
            "PASS": (22, 163, 74, 255),
            "UNDER_AMPLITUDE": (217, 119, 6, 255),
            "FELL": (220, 38, 38, 255),
        }
        v_col = verdict_colors.get(verdict, (71, 85, 105, 255))
        summary_txt = (
            f"Lower {fidelity.get('lower_span_ratio_pct', 0.0):.1f}%  "
            f"Upper {fidelity.get('upper_span_ratio_pct', 0.0):.1f}%  "
            f"Lat {fidelity.get('lat_travel_ratio_pct', 0.0):.1f}%  "
            f"Crouch {fidelity.get('crouch_ratio_pct', 0.0):.1f}%  "
            f"Lift {fidelity.get('foot_lift_ratio_pct', 0.0):.1f}%"
        )
        v_box = draw.textbbox((0, 0), verdict, font=badge_font)
        v_w = (v_box[2] - v_box[0]) + 18
        v_h = 26
        s_box = draw.textbbox((0, 0), summary_txt, font=badge_font)
        s_w = s_box[2] - s_box[0]

        v_x1 = canvas_w - 14
        v_x0 = v_x1 - v_w
        v_y0 = (header_h - v_h) // 2
        draw.rounded_rectangle([v_x0, v_y0, v_x1, v_y0 + v_h], radius=5, fill=v_col)
        draw.text((v_x0 + 9, v_y0 + 4), verdict, fill=(255, 255, 255, 255), font=badge_font)
        draw.text((v_x0 - s_w - 16, 13), summary_txt, fill=(203, 213, 225, 255), font=badge_font)

    for idx_tile in range(cols * rows):
        r_idx = idx_tile // cols
        c_idx = idx_tile % cols
        x0 = pad + c_idx * (tile_w + pad)
        y0 = header_h + pad + r_idx * (tile_h + pad)

        item = captures[idx_tile] if idx_tile < len(captures) else {
            "t_sec": sheet_times[idx_tile],
            "rgb": None,
            "z_m": 0.0,
            "rfz_cm": 0.0,
            "v_lat_mps": 0.0,
            "status": "not_reached",
            "fell_time_sec": None,
        }
        rgb = item.get("rgb")
        status = str(item.get("status") or "ok")

        if rgb is not None:
            tile_img = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").convert("RGBA")
            if tile_img.size != (tile_w, tile_h):
                tile_img = tile_img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            if status == "fell":
                dim = Image.new("RGBA", (tile_w, tile_h), (28, 12, 16, 145))
                tile_img = Image.alpha_composite(tile_img, dim)
        else:
            tile_img = Image.new("RGBA", (tile_w, tile_h), (24, 30, 42, 255))

        t_sec = float(item.get("t_sec", 0.0))
        z_m = float(item.get("z_m", 0.0))
        rfz_cm = float(item.get("rfz_cm", 0.0))
        v_lat = float(item.get("v_lat_mps", 0.0))
        if abs(v_lat) < 0.005:
            v_lat = 0.0

        if status == "ok":
            label = f"t={t_sec:.1f}s | z={z_m:.2f}m | rfZ={rfz_cm:.1f}cm | vLat={v_lat:+.2f}m/s"
            text_color = (248, 250, 252, 255)
            border_color = (255, 255, 255, 60)
        elif status == "fell":
            fell_t = item.get("fell_time_sec")
            fell_str = f"{float(fell_t):.2f}s" if fell_t is not None else "?"
            label = f"t={t_sec:.1f}s | FELL @ {fell_str} | z={z_m:.2f}m"
            text_color = (254, 202, 202, 255)
            border_color = (248, 113, 113, 140)
        else:
            label = f"t={t_sec:.1f}s | NOT REACHED"
            text_color = (203, 213, 225, 255)
            border_color = (148, 163, 184, 90)

        overlay = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        tb = odraw.textbbox((0, 0), label, font=label_font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        bx0, by0 = 10, 10
        bx1 = min(tile_w - 10, bx0 + tw + 18)
        by1 = by0 + th + 12
        odraw.rounded_rectangle(
            [bx0, by0, bx1, by1],
            radius=6,
            fill=(10, 14, 22, 205),
            outline=border_color,
            width=1,
        )
        odraw.text((bx0 + 9 - tb[0], by0 + 6 - tb[1]), label, fill=text_color, font=label_font)
        tile_img = Image.alpha_composite(tile_img, overlay)

        canvas.paste(tile_img, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=(51, 65, 85, 255), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)
    return out_path


def _heading_axes_from_quat_wxyz(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute horizontal unit forward and left vectors from a wxyz quaternion."""
    w, x, y, z = (float(v) for v in quat)
    # First column of rotation matrix (body +X in world XY)
    fwd = np.array([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)], dtype=np.float64)
    norm = float(np.linalg.norm(fwd))
    if norm > 1e-6:
        fwd /= norm
    else:
        fwd = np.array([1.0, 0.0], dtype=np.float64)
    left = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    return fwd, left


def _compute_motion_fidelity(
    *,
    survived_full: bool,
    q_hist: list[np.ndarray],
    pelvis_lat_hist: list[float],
    pelvis_z_hist: list[float],
    rfoot_z_hist: list[float],
    ref_q: np.ndarray,
    ref_qpos: np.ndarray,
    ref_pz: np.ndarray,
    ref_rf: np.ndarray,
    joint_names: list[str],
    hz: float,
    lfoot_z_hist: list[float] | None = None,
    ref_lf: np.ndarray | None = None,
    task: str = "shanshenbu",
) -> dict[str, Any]:
    """Audit real physical motion fidelity against the 50 Hz reference trajectory.

    Excludes the first 0.4 s spawn-settling transient from crouch/lift/span peaks
    so the initial 6.25 cm spawn drop in ``l7_29dof_neck_fixed.xml`` is never
    miscounted as voluntary motion amplitude.
    """
    n = len(q_hist)
    n_ref = len(ref_q)
    skip = min(int(round(0.4 * hz)), max(0, n // 4))
    ref_skip = min(int(round(0.4 * hz)), max(0, n_ref // 4))

    # Reference peak metrics over full choreography
    _, ref_left0 = _heading_axes_from_quat_wxyz(ref_qpos[0, 3:7])
    ref_p0 = ref_qpos[0, :2]
    ref_lat_series = (ref_qpos[:, :2] - ref_p0) @ ref_left0
    ref_lat_travel = float(np.max(ref_lat_series) - np.min(ref_lat_series))
    ref_crouch = float(np.max(ref_pz[ref_skip:]) - np.min(ref_pz[ref_skip:])) if n_ref > ref_skip else 0.0
    ref_rf_lift = float(np.max(ref_rf[ref_skip:, 2])) if n_ref > ref_skip else 0.0

    if n <= skip + 2:
        return {
            "pelvis_lat_travel_m": 0.0,
            "ref_pelvis_lat_travel_m": round(ref_lat_travel, 4),
            "lat_travel_ratio_pct": 0.0,
            "pelvis_crouch_m": 0.0,
            "ref_pelvis_crouch_m": round(ref_crouch, 4),
            "crouch_ratio_pct": 0.0,
            "right_foot_max_lift_m": 0.0,
            "ref_right_foot_max_lift_m": round(ref_rf_lift, 4),
            "foot_lift_ratio_pct": 0.0,
            "lower_span_ratio_pct": 0.0,
            "upper_span_ratio_pct": 0.0,
            "worst_joints": [],
            "pass_verdict": "FELL",
        }

    lat_arr = np.asarray(pelvis_lat_hist[skip:], dtype=np.float64)
    z_arr = np.asarray(pelvis_z_hist[skip:], dtype=np.float64)
    rf_arr = np.asarray(rfoot_z_hist[skip:], dtype=np.float64)
    q_arr = np.asarray(q_hist[skip:], dtype=np.float64)  # (M, 29)

    actual_lat_travel = float(np.max(lat_arr) - np.min(lat_arr))
    actual_crouch = float(np.max(z_arr) - np.min(z_arr))
    actual_rf_lift = float(max(0.0, np.max(rf_arr)))
    ref_lf_lift = (
        float(np.max(ref_lf[ref_skip:, 2]))
        if (ref_lf is not None and n_ref > ref_skip)
        else 0.0
    )
    actual_lf_lift = (
        float(max(0.0, np.max(np.asarray(lfoot_z_hist[skip:], dtype=np.float64))))
        if (lfoot_z_hist is not None and len(lfoot_z_hist) > skip)
        else 0.0
    )
    lf_lift_ratio = (100.0 * actual_lf_lift / max(ref_lf_lift, 1e-4)) if ref_lf_lift > 1e-4 else 0.0
    both_air_max = 0.0
    ref_both_air_max = 0.0
    if lfoot_z_hist is not None and len(lfoot_z_hist) > skip:
        lf_arr = np.asarray(lfoot_z_hist[skip:], dtype=np.float64)
        both_air_max = float(max(0.0, np.max(np.minimum(lf_arr, rf_arr))))
    if ref_lf is not None and n_ref > ref_skip:
        ref_both_air_max = float(max(0.0, np.max(np.minimum(ref_lf[ref_skip:, 2], ref_rf[ref_skip:, 2]))))

    lat_ratio = (100.0 * actual_lat_travel / ref_lat_travel) if ref_lat_travel >= 0.02 else 0.0
    crouch_ratio = (100.0 * actual_crouch / ref_crouch) if ref_crouch >= 0.01 else 0.0
    lift_ratio = (100.0 * actual_rf_lift / ref_rf_lift) if ref_rf_lift >= 0.01 else 0.0

    # Per-joint span audit against the full reference span after settle
    ref_slice = ref_q[ref_skip:, : q_arr.shape[1]]
    lower_ratios: list[float] = []
    upper_ratios: list[float] = []
    joint_rows: list[dict[str, Any]] = []

    for j in range(q_arr.shape[1]):
        r_span = float(np.max(ref_slice[:, j]) - np.min(ref_slice[:, j]))
        a_span = float(np.max(q_arr[:, j]) - np.min(q_arr[:, j]))
        if r_span < 0.08:
            # Ignore nearly static joints (< 4.6 deg reference motion)
            continue
        raw_ratio = 100.0 * a_span / r_span
        capped_ratio = min(raw_ratio, 100.0)
        if j < 12:
            lower_ratios.append(capped_ratio)
        else:
            upper_ratios.append(capped_ratio)
        jname = joint_names[j] if j < len(joint_names) else f"joint_{j}"
        joint_rows.append(
            {
                "joint": jname,
                "ref_span_rad": round(r_span, 3),
                "actual_span_rad": round(a_span, 3),
                "ratio_pct": round(raw_ratio, 1),
            }
        )

    lower_span_pct = float(np.mean(lower_ratios)) if lower_ratios else 0.0
    upper_span_pct = float(np.mean(upper_ratios)) if upper_ratios else 0.0
    joint_rows.sort(key=lambda item: item["ratio_pct"])
    worst_joints = joint_rows[:5]

    if not survived_full:
        verdict = "FELL"
    elif task == "kungfu_kick":
        kick_ok = (
            lower_span_pct >= 55.0
            and upper_span_pct >= 50.0
            and actual_rf_lift >= 0.35
            and actual_lf_lift >= 0.35
            and lift_ratio >= 55.0
            and lf_lift_ratio >= 55.0
        )
        verdict = "PASS" if kick_ok else "UNDER_AMPLITUDE"
    elif task == "athletic_jump":
        jump_ok = (
            lower_span_pct >= 55.0
            and upper_span_pct >= 50.0
            and crouch_ratio >= 50.0
            and both_air_max >= 0.08
        )
        verdict = "PASS" if jump_ok else "UNDER_AMPLITUDE"
    elif (
        lower_span_pct >= 60.0
        and upper_span_pct >= 55.0
        and lift_ratio >= 55.0
        and lat_ratio >= 55.0
        and crouch_ratio >= 50.0
    ):
        verdict = "PASS"
    else:
        verdict = "UNDER_AMPLITUDE"

    out = {
        "pelvis_lat_travel_m": round(actual_lat_travel, 4),
        "ref_pelvis_lat_travel_m": round(ref_lat_travel, 4),
        "lat_travel_ratio_pct": round(lat_ratio, 1),
        "pelvis_crouch_m": round(actual_crouch, 4),
        "ref_pelvis_crouch_m": round(ref_crouch, 4),
        "crouch_ratio_pct": round(crouch_ratio, 1),
        "right_foot_max_lift_m": round(actual_rf_lift, 4),
        "ref_right_foot_max_lift_m": round(ref_rf_lift, 4),
        "foot_lift_ratio_pct": round(lift_ratio, 1),
        "lower_span_ratio_pct": round(lower_span_pct, 1),
        "upper_span_ratio_pct": round(upper_span_pct, 1),
        "worst_joints": worst_joints,
        "pass_verdict": verdict,
    }
    if lfoot_z_hist is not None and ref_lf is not None:
        out["left_foot_max_lift_m"] = round(actual_lf_lift, 4)
        out["ref_left_foot_max_lift_m"] = round(ref_lf_lift, 4)
        out["left_foot_lift_ratio_pct"] = round(lf_lift_ratio, 1)
        out["both_feet_max_air_m"] = round(both_air_max, 4)
        out["ref_both_feet_max_air_m"] = round(ref_both_air_max, 4)
    return out


def evaluate_shanshenbu(
    policy_dir: Path,
    ref_npz: Path | None = None,
    duration_sec: float | None = None,
    export_mp4: bool = True,
    *,
    task: str | None = None,
    save_report: bool = True,
    contact_sheet: Path | None = None,
) -> dict[str, Any]:
    onnx_files = sorted(policy_dir.glob("*.onnx"))
    meta_file = policy_dir / "policy_meta.json"
    if not onnx_files or not meta_file.is_file():
        raise FileNotFoundError(f"Missing policy.onnx or policy_meta.json in {policy_dir}")

    meta_raw = json.loads(meta_file.read_text(encoding="utf-8"))
    resolved_task = (task or str(meta_raw.get("train_task") or "shanshenbu")).strip().lower()
    if ref_npz is None:
        ref_candidates = []
        meta_ref = str(meta_raw.get("ref_motion_file") or meta_raw.get("ref_motion") or "").strip()
        if meta_ref:
            ref_candidates.append(policy_dir / meta_ref)
            ref_candidates.append(ROOT_DIR / "rl_lab" / "assets" / meta_ref)
        ref_candidates.append(policy_dir / "ref_motion.npz")
        if resolved_task in TASK_DEFAULT_REFS:
            ref_candidates.append(ROOT_DIR / "rl_lab" / "assets" / TASK_DEFAULT_REFS[resolved_task])
        ref_candidates.append(ROOT_DIR / "rl_lab" / "assets" / "shanshenbu_ref.npz")
        ref_npz = next((c for c in ref_candidates if c.is_file()), ref_candidates[-1])

    ref = np.load(ref_npz)
    ref_q = np.asarray(ref["q_joints"], dtype=np.float64)      # (T, 29)
    ref_qpos = np.asarray(ref["qpos"], dtype=np.float64)       # (T, 36)
    ref_vh = np.asarray(ref["v_heading"], dtype=np.float64)    # (T, 3)
    ref_pz = np.asarray(ref["pelvis_z"], dtype=np.float64)     # (T,)
    ref_lf = np.asarray(ref["lfoot_rel"], dtype=np.float64)    # (T, 3)
    ref_rf = np.asarray(ref["rfoot_rel"], dtype=np.float64)    # (T, 3)
    T_ref = len(ref_q)
    t_cyc = max(1, T_ref - 1)
    if duration_sec is None:
        ref_dur = float(ref["duration"][0]) if "duration" in ref else (t_cyc * 0.02)
        duration_sec = 7.16 if resolved_task == "shanshenbu" else ref_dur
    sheet_times = TASK_CONTACT_TIMES.get(
        resolved_task,
        tuple(round(duration_sec * f, 2) for f in (0.0, 0.18, 0.36, 0.54, 0.72, 0.90)),
    )

    runner = PolicyRunner()
    contact_captures: list[dict[str, Any]] = []
    contact_sheet_saved: Path | None = None
    try:
        init_st = runner.load_uploaded(onnx_files[0], meta_file)
        hz = float(runner._meta.get("control_hz") or 50.0)
        dt = 1.0 / hz
        total_steps = max(1, int(round(duration_sec * hz)))
        joint_names = list(runner._meta.get("joint_names") or L7_ALL_JOINTS)

        import mujoco

        m = runner._model
        lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        def _capture_tile(t_sec: float, z_m: float, rfz_cm: float, v_lat_mps: float) -> dict[str, Any]:
            # Use a front-3/4 studio angle and reset smooth-tracking memory so each
            # discrete keyframe clearly shows torso, arms, and right-foot lift.
            prev_cam = dict(runner._cam)
            runner.set_camera(
                azimuth=CONTACT_CAM_AZIMUTH,
                elevation=CONTACT_CAM_ELEVATION,
                distance_scale=CONTACT_CAM_DISTANCE_SCALE,
            )
            runner._tracking_lookat = None
            try:
                rgb = runner.render_rgb(
                    width=CONTACT_TILE_SIZE[0],
                    height=CONTACT_TILE_SIZE[1],
                    elapsed_sec=t_sec,
                )
            finally:
                runner._cam = prev_cam
            return {
                "t_sec": t_sec,
                "rgb": rgb,
                "z_m": z_m,
                "rfz_cm": max(0.0, rfz_cm),
                "v_lat_mps": v_lat_mps,
                "status": "ok",
                "fell_time_sec": None,
            }

        def run_rollout(
            push_force_n: float = 0.0,
            push_dir_deg: float = 90.0,
            collect_fidelity: bool = False,
            capture_keyframes: bool = False,
        ) -> tuple[dict[str, Any], dict[str, Any] | None]:
            runner.reset()
            runner.set_command(vx=0.0, vy=0.0, yaw_rate=0.0)
            d = runner._data
            prev_lp = d.xpos[lb] + d.xmat[lb].reshape(3, 3) @ SOLE_LOCAL
            prev_rp = d.xpos[rb] + d.xmat[rb].reshape(3, 3) @ SOLE_LOCAL

            p0_xy = d.xpos[runner._base_body_id, :2].copy()
            R0 = d.xmat[runner._base_body_id].reshape(3, 3)
            fwd0 = R0[:2, 0]
            fn0 = float(np.linalg.norm(fwd0))
            fwd0 = fwd0 / fn0 if fn0 > 1e-6 else np.array([1.0, 0.0])
            left0 = np.array([-fwd0[1], fwd0[0]], dtype=np.float64)

            target_step_map: dict[int, list[float]] = {}
            captured_by_t: dict[float, dict[str, Any]] = {}
            last_fall_snap: dict[str, Any] | None = None
            if capture_keyframes:
                for t_mark in sheet_times:
                    step_mark = int(round(t_mark * hz))
                    target_step_map.setdefault(step_mark, []).append(t_mark)
                if 0 in target_step_map:
                    z0 = float(d.xpos[runner._base_body_id, 2])
                    vl0 = float(np.dot(d.qvel[:2], left0))
                    snap0 = _capture_tile(0.0, z0, float(prev_rp[2]) * 100.0, vl0)
                    for t_mark in target_step_map[0]:
                        captured_by_t[t_mark] = dict(snap0, t_sec=t_mark)

            tilts, zs, lower_sq, upper_sq, vel_errs, v_lats, slip_mm_s, torques = [], [], [], [], [], [], [], []
            q_hist: list[np.ndarray] = []
            lat_hist: list[float] = []
            lf_z_hist: list[float] = []
            rf_z_hist: list[float] = []
            survived = 0
            fell = False
            push_step = int(round(2.0 * hz))

            for k in range(total_steps):
                if push_force_n > 0.0 and k == push_step:
                    runner.apply_push(force_n=push_force_n, direction_deg=push_dir_deg, duration_s=0.16)
                st = runner.step(1)
                d = runner._data
                # Match PolicyRunner._infer_action: k_target = ((substep // dec) + 1) % (T_ref - 1)
                idx = (k + 1) % t_cyc
                q_now = d.qpos[7:36].copy()
                lower_sq.append(float(np.mean((q_now[:12] - ref_q[idx, :12]) ** 2)))
                upper_sq.append(float(np.mean((q_now[12:] - ref_q[idx, 12:]) ** 2)))

                roll, pitch = float(st["base_rpy"][0]), float(st["base_rpy"][1])
                tilts.append(math.degrees(math.hypot(roll, pitch)))
                zs.append(float(st["base_z"]))

                R = d.xmat[runner._base_body_id].reshape(3, 3)
                fwd = R[:2, 0]
                fn = float(np.linalg.norm(fwd))
                fwd = fwd / fn if fn > 1e-6 else np.array([1.0, 0.0])
                left = np.array([-fwd[1], fwd[0]])
                vf = float(np.dot(d.qvel[:2], fwd))
                vl = float(np.dot(d.qvel[:2], left))
                v_lats.append(vl)
                vel_errs.append(math.hypot(vf - ref_vh[idx, 0], vl - ref_vh[idx, 1]))

                lp = d.xpos[lb] + d.xmat[lb].reshape(3, 3) @ SOLE_LOCAL
                rp = d.xpos[rb] + d.xmat[rb].reshape(3, 3) @ SOLE_LOCAL
                if lp[2] < 0.025:
                    slip_mm_s.append(float(np.linalg.norm((lp[:2] - prev_lp[:2]) / dt)) * 1000.0)
                if rp[2] < 0.025:
                    slip_mm_s.append(float(np.linalg.norm((rp[:2] - prev_rp[:2]) / dt)) * 1000.0)
                prev_lp, prev_rp = lp.copy(), rp.copy()
                torques.append(float(np.sqrt(np.mean(np.square(d.ctrl[:29])))))

                if collect_fidelity:
                    q_hist.append(q_now)
                    lat_hist.append(float(np.dot(d.xpos[runner._base_body_id, :2] - p0_xy, left0)))
                    lf_z_hist.append(float(lp[2]))
                    rf_z_hist.append(float(rp[2]))

                step_num = k + 1
                if capture_keyframes and step_num in target_step_map:
                    snap = _capture_tile(step_num / hz, float(st["base_z"]), float(rp[2]) * 100.0, vl)
                    for t_mark in target_step_map[step_num]:
                        captured_by_t[t_mark] = dict(snap, t_sec=t_mark)

                if st["fell"] or not st["finite"]:
                    fell = True
                    if capture_keyframes:
                        last_fall_snap = _capture_tile(step_num / hz, float(st["base_z"]), float(rp[2]) * 100.0, vl)
                    break
                survived += 1

            if capture_keyframes:
                fell_t = round(survived / hz, 2)
                contact_captures.clear()
                for t_mark in sheet_times:
                    if t_mark in captured_by_t:
                        contact_captures.append(captured_by_t[t_mark])
                    elif fell and last_fall_snap is not None:
                        contact_captures.append(
                            {
                                "t_sec": t_mark,
                                "rgb": last_fall_snap["rgb"],
                                "z_m": last_fall_snap["z_m"],
                                "rfz_cm": last_fall_snap["rfz_cm"],
                                "v_lat_mps": last_fall_snap["v_lat_mps"],
                                "status": "fell",
                                "fell_time_sec": fell_t,
                            }
                        )
                    else:
                        contact_captures.append(
                            {
                                "t_sec": t_mark,
                                "rgb": None,
                                "z_m": 0.0,
                                "rfz_cm": 0.0,
                                "v_lat_mps": 0.0,
                                "status": "not_reached",
                                "fell_time_sec": None,
                            }
                        )

            survived_full = (not fell) and (survived == total_steps)
            summary = {
                "survived_sec": round(survived / hz, 2),
                "target_sec": round(duration_sec, 2),
                "completion_pct": round(100.0 * survived / total_steps, 1),
                "survived_full": survived_full,
                "fell": fell,
                "lower_joint_rmse_rad": round(math.sqrt(float(np.mean(lower_sq))) if lower_sq else 9.9, 4),
                "lower_joint_rmse_deg": round(math.degrees(math.sqrt(float(np.mean(lower_sq)))) if lower_sq else 99.0, 2),
                "upper_joint_rmse_rad": round(math.sqrt(float(np.mean(upper_sq))) if upper_sq else 9.9, 4),
                "upper_joint_rmse_deg": round(math.degrees(math.sqrt(float(np.mean(upper_sq)))) if upper_sq else 99.0, 2),
                "mean_tilt_deg": round(float(np.mean(tilts)) if tilts else 90.0, 2),
                "max_tilt_deg": round(float(np.max(tilts)) if tilts else 90.0, 2),
                "mean_base_z": round(float(np.mean(zs)) if zs else 0.0, 4),
                "mean_vel_err_mps": round(float(np.mean(vel_errs)) if vel_errs else 9.9, 4),
                "v_lat_range_mps": [round(min(v_lats), 3), round(max(v_lats), 3)] if v_lats else [0.0, 0.0],
                "mean_foot_skating_mm_s": round(float(np.mean(slip_mm_s)) if slip_mm_s else 0.0, 2),
                "mean_torque_rms_nm": round(float(np.mean(torques)) if torques else 0.0, 2),
            }
            fidelity = (
                _compute_motion_fidelity(
                    survived_full=survived_full,
                    q_hist=q_hist,
                    pelvis_lat_hist=lat_hist,
                    pelvis_z_hist=zs,
                    rfoot_z_hist=rf_z_hist,
                    lfoot_z_hist=lf_z_hist,
                    ref_q=ref_q,
                    ref_qpos=ref_qpos,
                    ref_pz=ref_pz,
                    ref_lf=ref_lf,
                    ref_rf=ref_rf,
                    joint_names=joint_names,
                    hz=hz,
                    task=resolved_task,
                )
                if collect_fidelity
                else None
            )
            return summary, fidelity

        unperturbed, motion_fidelity = run_rollout(
            push_force_n=0.0,
            collect_fidelity=True,
            capture_keyframes=(contact_sheet is not None),
        )
        if contact_sheet is not None and contact_captures:
            contact_sheet_saved = _compose_contact_sheet(
                contact_captures,
                Path(contact_sheet),
                policy_id=str(init_st.get("policy_id") or policy_dir.name),
                fidelity=motion_fidelity,
                sheet_times=sheet_times,
            )

        push_sweep = []
        max_push = 0.0
        for f_n in (40.0, 60.0, 80.0, 100.0, 120.0):
            r_fwd, _ = run_rollout(push_force_n=f_n, push_dir_deg=0.0)
            r_lat, _ = run_rollout(push_force_n=f_n, push_dir_deg=90.0)
            both = r_fwd["survived_full"] and r_lat["survived_full"]
            push_sweep.append({"force_n": f_n, "forward_ok": r_fwd["survived_full"], "lateral_ok": r_lat["survived_full"], "both_ok": both})
            if both:
                max_push = f_n

        mp4_info = None
        if export_mp4:
            runner.reset()
            runner.set_command(vx=0.0, vy=0.0, yaw_rate=0.0)
            mp4_info = runner.export_mp4(duration_sec=duration_sec, fps=24.0, aspect_ratio="16:9", camera_mode="tracking")
    finally:
        runner.close()

    report: dict[str, Any] = {
        "policy_id": init_st.get("policy_id"),
        "model_id": init_st.get("model_id"),
        "task": resolved_task,
        "ref_motion": ref_npz.name,
        "cmd_vel": {"vx": 0.0, "vy": 0.0, "yaw_rate": 0.0},
        "unperturbed": unperturbed,
        "motion_fidelity": motion_fidelity,
        "max_survived_push_n": max_push,
        "push_sweep": push_sweep,
        "mp4": mp4_info,
    }
    if contact_sheet_saved is not None:
        report["contact_sheet"] = str(contact_sheet_saved)
    if save_report:
        (policy_dir / "sim2sim_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _resolve_policy_dir(
    *,
    policy_dir_pos: Path | None,
    policy_dir_opt: Path | None,
    policy_id: str | None,
) -> Path:
    if policy_dir_opt is not None:
        return policy_dir_opt
    if policy_dir_pos is not None:
        return policy_dir_pos
    if policy_id:
        clean_id = policy_id.strip()
        cand_out = ROOT_DIR / "rl_lab" / "outputs" / clean_id
        if cand_out.is_dir():
            return cand_out
        cand_pol = ROOT_DIR / "policies" / clean_id
        if cand_pol.is_dir():
            return cand_pol
        return cand_out
    return ROOT_DIR / "rl_lab" / "outputs" / "l7_shanshenbu_v1"


def main() -> None:
    p = argparse.ArgumentParser(description="Sim2Sim evaluator for 29-DoF L7 Shanshenbu ONNX policies")
    p.add_argument(
        "policy_dir_pos",
        metavar="policy_dir",
        type=Path,
        default=None,
        nargs="?",
        help="Policy output directory containing policy.onnx and policy_meta.json",
    )
    p.add_argument("--policy-id", type=str, default=None, help="Policy ID under rl_lab/outputs/<id> or policies/<id>")
    p.add_argument("--policy-dir", type=Path, default=None, help="Explicit path to policy output directory")
    p.add_argument(
        "--task",
        type=str,
        choices=("shanshenbu", "athletic_jump", "kungfu_kick"),
        default=None,
        help="Skill task (auto-detected from policy_meta.json train_task if omitted)",
    )
    p.add_argument("--ref-npz", type=Path, default=None, help="Optional explicit reference trajectory npz path")
    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Evaluation rollout duration in seconds (default: 7.16 for shanshenbu, else reference duration)",
    )
    p.add_argument(
        "--save-report",
        action="store_true",
        help="Write sim2sim_eval.json and auto-save contact_sheet.png into the policy directory",
    )
    p.add_argument(
        "--contact-sheet",
        type=Path,
        default=None,
        help="Optional output PNG path for the 2x3 keyframe visual contact sheet",
    )
    p.add_argument("--export-mp4", action="store_true", help="Export 1080p studio MP4 rollout video")
    p.add_argument("--no-mp4", action="store_true", help="Disable MP4 video export")
    args = p.parse_args()

    policy_dir = _resolve_policy_dir(
        policy_dir_pos=args.policy_dir_pos,
        policy_dir_opt=args.policy_dir,
        policy_id=args.policy_id,
    )
    flag_selector = bool(args.policy_id or args.policy_dir is not None)
    if args.no_mp4:
        export_mp4 = False
    elif args.export_mp4:
        export_mp4 = True
    else:
        # Backward-compatible with studio/rl/manager.py positional invocation (export unless --no-mp4)
        export_mp4 = not flag_selector

    save_report = True if (args.save_report or not flag_selector) else False
    contact_sheet_path = args.contact_sheet
    if contact_sheet_path is None and args.save_report:
        contact_sheet_path = policy_dir / "contact_sheet.png"

    rep = evaluate_shanshenbu(
        policy_dir,
        ref_npz=args.ref_npz,
        duration_sec=args.duration,
        export_mp4=export_mp4,
        task=args.task,
        save_report=save_report,
        contact_sheet=contact_sheet_path,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
