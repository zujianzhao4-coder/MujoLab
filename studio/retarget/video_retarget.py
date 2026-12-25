"""Video -> MediaPipe Pose -> humanoid joint trajectories.

Pipeline (each stage is independently testable):

1. :func:`extract_pose_from_video` - ``cv2.VideoCapture`` reads ``.mp4/.mov``
   frame by frame, MediaPipe Pose returns 33 landmarks: ``pose_world_landmarks``
   (metres, hip-centred) for angles and ``pose_landmarks`` (normalised image) for
   the root trajectory (lateral / forward / vertical translation).
2. :class:`PoseTrack` - cleans the track: linear interpolation over
   low-visibility frames, resampling to the target rate (30 Hz default),
   Savitzky-Golay smoothing, optional IIR low-pass.
3. :class:`HumanoidRetargeter` - converts the cleaned track into joint angles
   for each of the five core humanoids (``robotera_l7``, ``robotera_star1``,
   ``unitree_g1``, ``unitree_h1``, ``agibot_x2``) by looking up each model's
   real ``jnt_names`` / ``jnt_range``, and into a free-joint root pose whose
   quaternion comes from the torso orientation and whose ``z`` is aligned to the
   ground via ``mj_forward`` foot height.
4. :class:`TrajectoryRecorder` - samples ``qpos`` / ``qvel`` / ``ctrl`` and the
   timestamps at the model's own timestep, so the bundled motion is physically
   consistent for both replay modes.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from studio.core.config import (
    ROOT_DIR,
    VideoRetargetSettings,
    clamp,
    lowpass_curve,
    smooth_curve,
)
from studio.core.filters import OneEuroFilter
from studio.core.registry import MODEL_BY_ID

# ---- MediaPipe Pose landmark indices --------------------------------------
NOSE, L_SHOULDER, R_SHOULDER = 0, 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32
POSE_LANDMARK_COUNT = 33

CORE_HUMANOIDS = ("robotera_l7", "robotera_star1", "unitree_g1", "unitree_h1", "agibot_x2")


# --------------------------------------------------------------------------
# 1. video -> pose frames
# --------------------------------------------------------------------------
@dataclass
class PoseFrame:
    t: float
    world: np.ndarray            # (33, 3) metres, hip-centred
    image: np.ndarray            # (33, 3) normalised image coords
    visibility: np.ndarray       # (33,)
    present: bool = True


@dataclass
class VideoExtraction:
    frames: list[PoseFrame]
    source_fps: float
    frame_count: int
    width: int
    height: int
    duration: float
    detected_frames: int
    detection_rate: float
    video_name: str
    pose_backend: str = "mediapipe_heavy"
    backend_note: str = ""
    skeleton_strip: np.ndarray | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "video_name": self.video_name,
            "source_fps": round(self.source_fps, 3),
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "duration": round(self.duration, 3),
            "detected_frames": self.detected_frames,
            "detection_rate": round(self.detection_rate, 4),
            "pose_backend": self.pose_backend,
            "backend_note": self.backend_note,
            "has_skeleton": self.skeleton_strip is not None and self.skeleton_strip.size > 0,
        }


def _pose_module() -> Any:
    from studio.core.config import require_solutions

    return require_solutions("pose")


def extract_pose_from_video(
    video_path: Path | str,
    model_complexity: int | None = None,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    max_frames: int | None = None,
    progress: Any = None,
    pose_backend: str = "mediapipe_heavy",
    capture_strip: bool = True,
) -> VideoExtraction:
    """Run 3D human pose estimation over every frame of a local video file.

    Supports ``mediapipe_heavy`` (default, ``model_complexity=2``),
    ``rtmw3d`` (OpenMMLab ``rtmlib`` 133-pt ONNX 3D WholeBody, with graceful
    fallback to ``mediapipe_heavy``), and ``mediapipe_fast`` (``model_complexity=1``).
    Also captures an annotated 6-frame ``skeleton_strip`` RGB image for visual QA.
    """
    import cv2

    from studio.retarget.pose_backends import (
        build_skeleton_strip,
        draw_pose_overlay,
        extract_rtmw3d_frames,
    )

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"视频不存在: {path}")

    requested = str(pose_backend or "mediapipe_heavy").strip().lower()
    active_backend = requested
    backend_note = ""

    # Optional SOTA RTMW3D ONNX 133-pt whole-body backend
    if requested == "rtmw3d":
        try:
            rows, fps, width, height, annotated = extract_rtmw3d_frames(
                path, max_frames=max_frames, progress=progress
            )
            if rows:
                frames = [
                    PoseFrame(r["t"], r["world"], r["image"], r["vis"], bool(r["present"]))
                    for r in rows
                ]
                detected = sum(1 for f in frames if f.present)
                strip = build_skeleton_strip(annotated) if capture_strip else None
                idx = len(frames)
                return VideoExtraction(
                    frames=frames,
                    source_fps=fps,
                    frame_count=idx,
                    width=width,
                    height=height,
                    duration=(idx / fps) if fps else 0.0,
                    detected_frames=detected,
                    detection_rate=detected / max(idx, 1),
                    video_name=path.name,
                    pose_backend="rtmw3d",
                    backend_note="RTMW3D-133 ONNX 3D 全身提姿",
                    skeleton_strip=strip,
                )
        except Exception as exc:
            active_backend = "mediapipe_heavy"
            backend_note = f"RTMW3D 不可用（{type(exc).__name__}），已自动回退 MediaPipe Heavy"

    if model_complexity is None:
        complexity = 1 if active_backend == "mediapipe_fast" else 2
    else:
        complexity = int(model_complexity)
        if active_backend == "mediapipe_heavy" and complexity == 1:
            active_backend = "mediapipe_fast"

    def _run_mediapipe(comp: int) -> tuple[list[PoseFrame], int, float, int, int, list[np.ndarray]]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频（编解码器不支持？）: {path}")
        fps_l = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        total_l = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width_l = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height_l = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        limit_l = min(total_l, max_frames) if (total_l and max_frames) else (max_frames or total_l)
        sample_set = (
            set(np.linspace(0, max(limit_l - 1, 0), min(6, max(limit_l, 1))).round().astype(int).tolist())
            if limit_l
            else {0}
        )
        pose_mod = _pose_module()
        out_frames: list[PoseFrame] = []
        out_annotated: list[np.ndarray] = []
        det_count = 0
        f_idx = 0
        tag = "MediaPipe Heavy" if comp >= 2 else "MediaPipe Fast"
        try:
            with pose_mod.Pose(
                static_image_mode=False,
                model_complexity=comp,
                smooth_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            ) as pose:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t = f_idx / fps_l
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    result = pose.process(rgb)
                    if result.pose_landmarks and result.pose_world_landmarks:
                        world = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_world_landmarks.landmark], dtype=float)
                        image = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_landmarks.landmark], dtype=float)
                        vis = np.array([lm.visibility for lm in result.pose_landmarks.landmark], dtype=float)
                        finite_lm = np.isfinite(world).all(axis=1) & np.isfinite(image[:, :2]).all(axis=1)
                        vis = np.where(finite_lm, np.clip(np.nan_to_num(vis, nan=0.0), 0.0, 1.0), 0.0)
                        out_frames.append(PoseFrame(t, world, image, vis, True))
                        det_count += 1
                    else:
                        world = np.full((33, 3), np.nan)
                        image = np.full((33, 3), np.nan)
                        vis = np.zeros(33)
                        out_frames.append(PoseFrame(t, world, image, vis, False))
                    if capture_strip and f_idx in sample_set and len(out_annotated) < 6:
                        out_annotated.append(
                            draw_pose_overlay(frame, image, vis, frame_idx=f_idx, timestamp=t, backend_label=tag)
                        )
                    f_idx += 1
                    if progress is not None and total_l:
                        progress(min(f_idx / total_l, 0.99), f"{tag} 提姿 {f_idx}/{total_l}")
                    if max_frames and f_idx >= max_frames:
                        break
        finally:
            cap.release()
        return out_frames, det_count, fps_l, width_l, height_l, out_annotated

    try:
        frames, detected, fps, width, height, annotated = _run_mediapipe(complexity)
    except Exception as exc:
        if complexity >= 2:
            active_backend = "mediapipe_fast"
            backend_note = f"MediaPipe Heavy 不可用（{type(exc).__name__}），已回退 Full"
            frames, detected, fps, width, height, annotated = _run_mediapipe(1)
        else:
            raise

    if not frames:
        raise RuntimeError("视频没有任何帧")
    idx = len(frames)
    duration = (idx / fps) if fps else 0.0
    strip = build_skeleton_strip(annotated) if capture_strip else None
    return VideoExtraction(
        frames=frames,
        source_fps=fps,
        frame_count=idx,
        width=width,
        height=height,
        duration=duration,
        detected_frames=detected,
        detection_rate=detected / max(idx, 1),
        video_name=path.name,
        pose_backend=active_backend,
        backend_note=backend_note,
        skeleton_strip=strip,
    )


def synth_pose_frame(t: float, knee_left: float = 0.0, knee_right: float = 0.0,
                     arm_swing: float = 0.0, hip_shift: float = 0.0, facing: float = 0.0,
                     height: float = 1.75) -> PoseFrame:
    """Build a plausible 33-landmark Pose frame (tests / fallback)."""
    world = np.zeros((33, 3))
    hip_center = np.array([0.0, 0.0, height * 0.52])
    sh_y = hip_center[2] + 0.48
    world[NOSE] = [0.0, 0.0, sh_y + 0.18]
    world[L_SHOULDER] = [0.19, 0.0, sh_y]
    world[R_SHOULDER] = [-0.19, 0.0, sh_y]
    for side, sh_i, hip_i, knee_i, ankle_i, elbow_i, wrist_i in (
        (1, L_SHOULDER, L_HIP, L_KNEE, L_ANKLE, L_ELBOW, L_WRIST),
        (-1, R_SHOULDER, R_HIP, R_KNEE, R_ANKLE, R_ELBOW, R_WRIST),
    ):
        swing = arm_swing * side
        hip_x = side * 0.09 + hip_shift
        world[hip_i] = [hip_x, 0.0, hip_center[2]]
        knee_flex = knee_left if side > 0 else knee_right
        world[knee_i] = [hip_x, 0.06 * math.sin(knee_flex), hip_center[2] - 0.42 * math.cos(knee_flex)]
        world[ankle_i] = [hip_x, 0.10, 0.06]
        world[elbow_i] = [side * (0.19 - 0.02 * swing), -0.12 * swing, sh_y - 0.28]
        world[wrist_i] = [side * (0.19 - 0.02 * swing), -0.22 * swing, sh_y - 0.52]
        world[heel_i] = [hip_x, 0.0, 0.0] if (heel_i := (L_HEEL if side > 0 else R_HEEL)) else None
        world[(L_FOOT if side > 0 else R_FOOT)] = [hip_x, 0.16, 0.02]
    # rotate around vertical for a facing offset
    if facing:
        c, s = math.cos(facing), math.sin(facing)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        world = world @ rot.T
    image = world.copy()
    image[:, :2] = image[:, :2] * 1.4 + np.array([0.5, 0.45])
    return PoseFrame(t, world, image, np.ones(33), True)


# --------------------------------------------------------------------------
# 2. clean + resample + smooth
# --------------------------------------------------------------------------
@dataclass
class PoseTrack:
    t: np.ndarray               # (N,)
    world: np.ndarray           # (N, 33, 3)
    image: np.ndarray           # (N, 33, 3)
    source_fps: float
    fps: float
    settings: VideoRetargetSettings = field(default_factory=VideoRetargetSettings)
    resampled: bool = False
    interpolated: int = 0
    smooth_window: int = 0
    aspect: float = 1.0
    visibility: np.ndarray | None = None    # (N, 33) per-landmark confidence in [0, 1]
    raw_image_xy: np.ndarray | None = None  # (N, 33, 2) pre-smooth image coordinates

    @property
    def n_frames(self) -> int:
        return int(self.t.shape[0])

    def as_dict(self) -> dict[str, Any]:
        return {
            "frames": self.n_frames,
            "source_fps": round(self.source_fps, 3),
            "fps": round(self.fps, 3),
            "duration": round(float(self.t[-1] - self.t[0]) if self.n_frames else 0.0, 3),
            "resampled": self.resampled,
            "interpolated_frames": self.interpolated,
            "smooth_window": self.smooth_window,
            "aspect": round(self.aspect, 4),
        }


def _pchip_interp_1d(vals: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Monotone C1 PCHIP repair of interior gaps with constant edge hold."""
    n = vals.shape[0]
    out = np.asarray(vals, dtype=float).copy()
    good = np.where(valid_mask & np.isfinite(out))[0]
    if good.size == 0:
        return np.zeros(n, dtype=float)
    if good.size == 1:
        return np.full(n, float(out[good[0]]), dtype=float)
    if good.size == n:
        return out
    idx = np.arange(n, dtype=float)
    first_i, last_i = int(good[0]), int(good[-1])
    filled = np.empty(n, dtype=float)
    filled[: first_i + 1] = float(out[first_i])
    filled[last_i:] = float(out[last_i])
    if last_i > first_i:
        try:
            from scipy.interpolate import PchipInterpolator

            pchip = PchipInterpolator(good.astype(float), out[good], extrapolate=False)
            mid = pchip(idx[first_i : last_i + 1])
            bad_mid = ~np.isfinite(mid)
            if np.any(bad_mid):
                lin = np.interp(idx[first_i : last_i + 1], good.astype(float), out[good])
                mid = np.where(bad_mid, lin, mid)
            filled[first_i : last_i + 1] = mid
        except Exception:
            filled = np.interp(idx, good.astype(float), out[good])
    return filled


def _repair_landmarks_pchip(
    world: np.ndarray,
    image: np.ndarray,
    lm_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Repair masked/NaN per-landmark gaps using monotone PCHIP + edge hold."""
    w_out = world.copy()
    i_out = image.copy()
    for lm in range(POSE_LANDMARK_COUNT):
        mask = lm_valid[:, lm]
        if np.all(mask) and np.isfinite(w_out[:, lm]).all() and np.isfinite(i_out[:, lm]).all():
            continue
        for c in range(3):
            w_out[:, lm, c] = _pchip_interp_1d(w_out[:, lm, c], mask)
            i_out[:, lm, c] = _pchip_interp_1d(i_out[:, lm, c], mask)
    return w_out, i_out


def _guard_limb_spikes_and_leg_swaps(
    world: np.ndarray,
    image: np.ndarray,
    vis: np.ndarray,
    lm_valid: np.ndarray,
    *,
    spike_thresh_m: float = 0.38,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reject single-frame limb teleport spikes and sudden L/R leg label swaps.

    Uses frame-to-frame ankle continuity relative to hip continuity so legitimate
    continuous 180-degree turns are preserved while instantaneous L/R crossover
    flips and >0.38 m/frame limb teleports are cleanly repaired.
    """
    n = world.shape[0]
    if n < 3:
        return world, image, vis, lm_valid

    w = world.copy()
    img = image.copy()
    v = vis.copy()
    valid = lm_valid.copy()

    # 1. Sudden L/R ankle crossover label swap guard
    prev_i: int | None = None
    for i in range(n):
        hips_ok = bool(valid[i, L_HIP] and valid[i, R_HIP])
        ankles_ok = bool(valid[i, L_ANKLE] and valid[i, R_ANKLE])
        if not (hips_ok and ankles_ok):
            continue
        if prev_i is not None and (i - prev_i) <= 3:
            dhip = float(
                np.linalg.norm(w[i, L_HIP] - w[prev_i, L_HIP])
                + np.linalg.norm(w[i, R_HIP] - w[prev_i, R_HIP])
            )
            dl_stay = float(np.linalg.norm(w[i, L_ANKLE] - w[prev_i, L_ANKLE]))
            dr_stay = float(np.linalg.norm(w[i, R_ANKLE] - w[prev_i, R_ANKLE]))
            dl_swap = float(np.linalg.norm(w[i, L_ANKLE] - w[prev_i, R_ANKLE]))
            dr_swap = float(np.linalg.norm(w[i, R_ANKLE] - w[prev_i, L_ANKLE]))
            stay_sum = dl_stay + dr_stay
            swap_sum = dl_swap + dr_swap
            if dhip < 0.30 and stay_sum > 0.45 and swap_sum < 0.55 * stay_sum:
                knees_ok = bool(valid[i, L_KNEE] and valid[i, R_KNEE] and valid[prev_i, L_KNEE] and valid[prev_i, R_KNEE])
                knee_swapped = False
                if knees_ok:
                    dk_stay = float(
                        np.linalg.norm(w[i, L_KNEE] - w[prev_i, L_KNEE])
                        + np.linalg.norm(w[i, R_KNEE] - w[prev_i, R_KNEE])
                    )
                    dk_swap = float(
                        np.linalg.norm(w[i, L_KNEE] - w[prev_i, R_KNEE])
                        + np.linalg.norm(w[i, R_KNEE] - w[prev_i, L_KNEE])
                    )
                    knee_swapped = dk_swap < 0.65 * dk_stay
                if knee_swapped:
                    for l_idx, r_idx in ((L_KNEE, R_KNEE), (L_ANKLE, R_ANKLE), (L_HEEL, R_HEEL), (L_FOOT, R_FOOT)):
                        w[i, l_idx], w[i, r_idx] = w[i, r_idx].copy(), w[i, l_idx].copy()
                        img[i, l_idx], img[i, r_idx] = img[i, r_idx].copy(), img[i, l_idx].copy()
                        v[i, l_idx], v[i, r_idx] = float(v[i, r_idx]), float(v[i, l_idx])
                        valid[i, l_idx], valid[i, r_idx] = bool(valid[i, r_idx]), bool(valid[i, l_idx])
                    prev_i = i
                    continue
                # Ambiguous brief crossover: mask lower-leg markers so PCHIP interpolates smoothly
                for idx_m in (L_ANKLE, R_ANKLE, L_HEEL, R_HEEL, L_FOOT, R_FOOT):
                    valid[i, idx_m] = False
                continue
        prev_i = i

    # 2. Per-limb temporal teleport spike rejection (> 0.38 m/frame vs local neighborhood)
    limb_landmarks = (
        L_ANKLE, R_ANKLE, L_KNEE, R_KNEE,
        L_HEEL, R_HEEL, L_FOOT, R_FOOT,
        L_WRIST, R_WRIST, L_ELBOW, R_ELBOW,
    )
    for lm in limb_landmarks:
        good = np.where(valid[:, lm])[0]
        if good.size < 5:
            continue
        flagged: list[int] = []
        for k in range(good.size):
            fi = int(good[k])
            lo = max(0, k - 2)
            hi = min(good.size, k + 3)
            nb_idx = [int(good[m]) for m in range(lo, hi) if m != k]
            if len(nb_idx) < 2:
                continue
            nb_med = np.median(w[nb_idx, lm, :], axis=0)
            dev = float(np.linalg.norm(w[fi, lm] - nb_med))
            step_prev = float(np.linalg.norm(w[fi, lm] - w[int(good[k - 1]), lm])) if k > 0 else dev
            step_next = float(np.linalg.norm(w[fi, lm] - w[int(good[k + 1]), lm])) if k + 1 < good.size else dev
            if dev > spike_thresh_m and (step_prev > spike_thresh_m or step_next > spike_thresh_m):
                flagged.append(fi)
        if flagged and len(flagged) <= int(0.35 * good.size):
            for fi in flagged:
                valid[fi, lm] = False

    return w, img, v, valid


def _one_euro_zero_phase(
    arr: np.ndarray,
    dt: float,
    min_cutoffs: np.ndarray,
    betas: np.ndarray,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    """Apply ``OneEuroFilter`` forward + backward for zero-phase adaptive smoothing."""
    n = arr.shape[0]
    if n < 4:
        return arr.copy()
    out = arr.copy()
    n_lm = arr.shape[1]
    n_ch = arr.shape[2]
    for lm in range(n_lm):
        mc = float(min_cutoffs[lm])
        bt = float(betas[lm])
        for c in range(n_ch):
            sig = arr[:, lm, c]
            f_fwd = OneEuroFilter(min_cutoff=mc, beta=bt, d_cutoff=d_cutoff)
            fwd = np.empty(n, dtype=float)
            for i in range(n):
                fwd[i] = f_fwd.filter(float(sig[i]), dt=dt)
            f_bwd = OneEuroFilter(min_cutoff=mc, beta=bt, d_cutoff=d_cutoff)
            bwd = np.empty(n, dtype=float)
            for i in range(n - 1, -1, -1):
                bwd[i] = f_bwd.filter(float(fwd[i]), dt=dt)
            out[:, lm, c] = bwd
    return out


def _butter_zero_phase(arr: np.ndarray, fps: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter (``butter(..., output='sos')`` + ``sosfiltfilt``)."""
    n = arr.shape[0]
    if n < 16 or fps <= 2.0:
        return arr.copy()
    nyq = 0.5 * float(fps)
    fc = clamp(float(cutoff_hz), 0.5, 0.85 * nyq)
    if fc >= 0.90 * nyq:
        return arr.copy()
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(int(order), fc, btype="low", fs=float(fps), output="sos")
        padlen = min(3 * (2 * len(sos) + 1), n - 1)
        return np.asarray(sosfiltfilt(sos, arr, axis=0, padlen=padlen), dtype=float)
    except Exception:
        return arr.copy()


def _interp_missing(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill invalid rows by linear interpolation between valid neighbours.

    Frames outside the valid span (clip head/tail with no detection) are held at
    the nearest valid value; ``np.interp`` already does exactly that, and
    extrapolating a detector warm-up slope instead produced absurd poses.
    """
    out = values.copy()
    n = values.shape[0]
    good = np.where(valid)[0]
    if good.size == 0:
        return out, 0
    missing = np.where(~valid)[0]
    if missing.size == 0:
        return out, 0
    idx = np.arange(n)
    flat = out.reshape(n, -1)
    flat_good = flat[good]
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(idx, good, flat_good[:, col])
    # edges are held at the nearest valid value: extrapolating a warm-up slope
    # produced nonsensical poses far outside the feasible range
    return flat.reshape(values.shape), int(missing.size)


def _reject_outliers(image: np.ndarray, valid: np.ndarray, max_angle_deg: float = 55.0,
                     max_dev: float = 0.75) -> np.ndarray:
    """Flag frames whose core vertical torso axis disagrees wildly with the clip's median.

    MediaPipe's first frames can occasionally be a warm-up guess (~90 deg rotated
    or collapsed skeleton). Checking only the vertical torso segments (shoulder-to-hip
    spine and torso sides) catches warm-up flips without falsely dropping legitimate
    180-degree turns (where horizontal hip/shoulder widths foreshorten and flip sign).
    """
    n = image.shape[0]
    ang = np.full((n, 3), np.nan)
    ln = np.full((n, 3), np.nan)
    for i in range(n):
        if not valid[i]:
            continue
        sh_mid = 0.5 * (image[i, L_SHOULDER, :2] + image[i, R_SHOULDER, :2])
        hip_mid = 0.5 * (image[i, L_HIP, :2] + image[i, R_HIP, :2])
        vecs = (
            hip_mid - sh_mid,
            image[i, L_HIP, :2] - image[i, L_SHOULDER, :2],
            image[i, R_HIP, :2] - image[i, R_SHOULDER, :2],
        )
        for k, v in enumerate(vecs):
            if np.all(np.isfinite(v)):
                ang[i, k] = math.atan2(float(v[1]), float(v[0]))
                ln[i, k] = float(np.linalg.norm(v))
    if not np.any(np.isfinite(ln[valid])):
        return valid
    med_ang = np.nanmedian(ang[valid], axis=0)
    med_len = np.maximum(np.nanmedian(ln[valid], axis=0), 1e-6)
    ok = valid.copy()
    for i in range(n):
        if not valid[i]:
            continue
        d_ang = np.abs(np.degrees(np.arctan2(np.sin(ang[i] - med_ang), np.cos(ang[i] - med_ang))))
        d_len = np.abs(ln[i] / med_len - 1.0)
        if np.nanmax(d_ang) > max_angle_deg or np.nanmax(d_len) > max_dev:
            ok[i] = False
    # a rejected frame surrounded by rejects stays rejected; keep enough samples
    if ok.sum() < max(3, int(0.2 * n)):
        return valid
    return ok


def build_pose_track(extraction: VideoExtraction | list[PoseFrame],
                     settings: VideoRetargetSettings | None = None) -> PoseTrack:
    """Gate landmarks per-keypoint, repair gaps via PCHIP, resample, and zero-phase filter."""
    settings = settings or VideoRetargetSettings()
    frames = extraction.frames if isinstance(extraction, VideoExtraction) else extraction
    source_fps = extraction.source_fps if isinstance(extraction, VideoExtraction) else 30.0
    n = len(frames)
    times = np.array([f.t for f in frames], dtype=float)
    world = np.full((n, POSE_LANDMARK_COUNT, 3), np.nan, dtype=float)
    image = np.full((n, POSE_LANDMARK_COUNT, 3), np.nan, dtype=float)
    vis = np.zeros((n, POSE_LANDMARK_COUNT), dtype=float)
    for i, f in enumerate(frames):
        if f.present:
            world[i] = f.world
            image[i] = f.image
            v_row = np.asarray(f.visibility, dtype=float)
            vis[i] = np.clip(np.nan_to_num(v_row, nan=0.0), 0.0, 1.0)

    # Frame-level presence + core torso outlier rejection
    key_idx = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]
    valid = np.array(
        [
            bool(f.present)
            and float(np.mean(vis[i, key_idx])) >= settings.min_visibility * 0.5
            and bool(np.isfinite(world[i, L_HIP]).all() and np.isfinite(world[i, R_HIP]).all())
            for i, f in enumerate(frames)
        ],
        dtype=bool,
    )
    if not valid.any():
        raise RuntimeError("视频中未检测到可用的 Pose 关键点，请使用更清晰的全身视频")
    valid = _reject_outliers(image, valid)

    # Per-landmark confidence gating (default threshold 0.30)
    landmark_min_vis = float(getattr(settings, "landmark_min_vis", 0.30))
    finite_both = np.isfinite(world).all(axis=2) & np.isfinite(image[:, :, :2]).all(axis=2)
    lm_valid = valid[:, None] & finite_both & (vis >= landmark_min_vis)
    for lm in range(POSE_LANDMARK_COUNT):
        if int(lm_valid[:, lm].sum()) < 2:
            fallback = valid & finite_both[:, lm]
            if fallback.any():
                lm_valid[:, lm] = fallback

    # Per-limb temporal spike rejection (>0.38 m/frame) & L/R leg swap guard
    world, image, vis, lm_valid = _guard_limb_spikes_and_leg_swaps(
        world, image, vis, lm_valid, spike_thresh_m=0.38
    )

    # Mask occluded/gated/spiked landmarks and repair via monotone PCHIP + edge hold
    repaired_mask = ~lm_valid
    world = np.where(lm_valid[:, :, None], world, np.nan)
    image = np.where(lm_valid[:, :, None], image, np.nan)
    world, image = _repair_landmarks_pchip(world, image, lm_valid)
    # Attenuate visibility on imputed frames so IK trusts them softly
    vis = np.where(lm_valid, np.clip(vis, 0.0, 1.0), np.minimum(np.clip(vis, 0.0, 1.0), 0.25))
    interp = int(np.sum((~valid) | np.any(repaired_mask[:, key_idx], axis=1)))

    # Resample to target rate
    target_fps = float(settings.target_fps)
    resampled = abs(target_fps - source_fps) > 1e-3
    if resampled and n > 1:
        duration = float(times[-1])
        new_t = np.arange(0.0, duration + 1e-9, 1.0 / target_fps)
        if new_t.size < 2:
            new_t = np.array([0.0, duration if duration > 0 else 1.0 / target_fps])
        src_t = times
        w_new = np.empty((new_t.size, POSE_LANDMARK_COUNT, 3), dtype=float)
        i_new = np.empty_like(w_new)
        v_new = np.empty((new_t.size, POSE_LANDMARK_COUNT), dtype=float)
        use_pchip = n >= 4 and bool(np.all(np.diff(src_t) > 1e-9))
        if use_pchip:
            try:
                from scipy.interpolate import PchipInterpolator

                t_clamped = np.clip(new_t, src_t[0], src_t[-1])
                w_new = PchipInterpolator(src_t, world, axis=0)(t_clamped)
                i_new = PchipInterpolator(src_t, image, axis=0)(t_clamped)
                v_new = np.clip(PchipInterpolator(src_t, vis, axis=0)(t_clamped), 0.0, 1.0)
            except Exception:
                use_pchip = False
        if not use_pchip:
            for lm in range(POSE_LANDMARK_COUNT):
                v_new[:, lm] = np.clip(np.interp(new_t, src_t, vis[:, lm]), 0.0, 1.0)
                for k in range(3):
                    w_new[:, lm, k] = np.interp(new_t, src_t, world[:, lm, k])
                    i_new[:, lm, k] = np.interp(new_t, src_t, image[:, lm, k])
        times, world, image, vis = new_t, w_new, i_new, v_new
    fps = target_fps if resampled else source_fps
    raw_image_xy = image[:, :, :2].copy()

    # Adaptive zero-phase One-Euro + zero-phase 4th-order Butterworth smoothing
    win = int(settings.smooth_window)
    if win > 0 and world.shape[0] >= 5:
        dt_track = 1.0 / max(float(fps), 1.0)
        mc_w = np.full(POSE_LANDMARK_COUNT, 2.2, dtype=float)
        bt_w = np.full(POSE_LANDMARK_COUNT, 2.2, dtype=float)
        mc_i = np.full(POSE_LANDMARK_COUNT, 2.2, dtype=float)
        bt_i = np.full(POSE_LANDMARK_COUNT, 2.8, dtype=float)
        # Stronger low-velocity stabilization on stance feet, responsive on fast swings
        for lm in (L_ANKLE, R_ANKLE, L_HEEL, R_HEEL, L_FOOT, R_FOOT):
            mc_w[lm], bt_w[lm] = 1.3, 1.8
            mc_i[lm], bt_i[lm] = 1.3, 2.4
        for lm in (L_HIP, R_HIP, L_SHOULDER, R_SHOULDER):
            mc_w[lm], bt_w[lm] = 1.8, 1.6
            mc_i[lm], bt_i[lm] = 1.8, 2.2
        world = _one_euro_zero_phase(world, dt_track, mc_w, bt_w)
        image = _one_euro_zero_phase(image, dt_track, mc_i, bt_i)
        if world.shape[0] >= 16:
            cutoff_hz = clamp(7.5 * (9.0 / max(float(win), 3.0)), 3.5, 10.5)
            world = _butter_zero_phase(world, fps, cutoff_hz=cutoff_hz, order=4)
            image = _butter_zero_phase(image, fps, cutoff_hz=cutoff_hz, order=4)
        else:
            world = smooth_curve(world, window=win, poly=min(settings.smooth_poly, 3))
            image = smooth_curve(image, window=win, poly=min(settings.smooth_poly, 3))
    if settings.lowpass_alpha < 1.0:
        world = lowpass_curve(world, settings.lowpass_alpha)
        image = lowpass_curve(image, settings.lowpass_alpha)
    aspect = (
        float(extraction.width) / float(extraction.height)
        if isinstance(extraction, VideoExtraction) and extraction.width > 0 and extraction.height > 0
        else 1.0
    )
    track = PoseTrack(
        t=times,
        world=world,
        image=image,
        source_fps=source_fps,
        fps=fps,
        settings=settings,
        resampled=resampled,
        interpolated=interp,
        smooth_window=win if world.shape[0] >= 5 else 0,
        aspect=aspect,
        visibility=vis,
        raw_image_xy=raw_image_xy,
    )
    return track


# --------------------------------------------------------------------------
# 3. pose track -> humanoid joints
# --------------------------------------------------------------------------
@dataclass
class HumanoidLayout:
    """Joint names / ranges / qpos addresses of one humanoid, from MjModel."""

    model_id: str
    path: Path
    model: Any
    names: dict[str, int] = field(default_factory=dict)        # joint name -> id
    names_lower: dict[str, int] = field(default_factory=dict)
    qpos_adr: dict[int, int] = field(default_factory=dict)
    dof_adr: dict[int, int] = field(default_factory=dict)
    ranges: dict[int, tuple[float, float]] = field(default_factory=dict)
    free_qpos_adr: int | None = None
    actuator_joint: dict[str, int] = field(default_factory=dict)  # joint name -> actuator id
    body_names: dict[str, int] = field(default_factory=dict)
    trunk_body: int | None = None
    foot_geoms: list[int] = field(default_factory=list)
    foot_contact_geoms: list[int] = field(default_factory=list)
    foot_low_geoms: list[int] = field(default_factory=list)
    raw: list[str] = field(default_factory=list)

    @property
    def nq(self) -> int:
        return int(self.model.nq)

    def ground_geoms(self) -> list[int]:
        """Geoms whose lowest point defines the floor.

        Prefer collision-enabled soles. Models whose feet are visual-only
        (STAR1 exports collide nothing) fall back to the *lowest-z* foot geoms
        only, so decorative parts such as an arch mesh cannot lift the robot.
        """
        if self.foot_contact_geoms:
            return self.foot_contact_geoms
        return self.foot_low_geoms or self.foot_geoms

    def joint_of(self, *candidates: str) -> int | None:
        for cand in candidates:
            if cand in self.names:
                return self.names[cand]
            if cand.lower() in self.names_lower:
                return self.names_lower[cand.lower()]
        return None

    def clip(self, joint_id: int, value: float) -> float:
        lo, hi = self.ranges.get(joint_id, (-math.pi, math.pi))
        return clamp(value, lo, hi)


TRUNK_CANDIDATES = ("torso_link", "waist_roll_link", "waist_yaw_link", "waist_pitch_link",
                    "chest_link", "pelvis", "base_link")
FOOT_NAME_HINTS = ("foot", "ankle_roll", "ankle")


def load_humanoid_layout(model_id: str) -> HumanoidLayout:
    import mujoco

    spec = MODEL_BY_ID.get(model_id)
    if spec is None:
        raise KeyError(f"未知模型: {model_id}")
    model = mujoco.MjModel.from_xml_path(str(spec.path))
    layout = HumanoidLayout(model_id=model_id, path=spec.path, model=model)
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"jnt_{j}"
        layout.raw.append(name)
        layout.names[name] = j
        layout.names_lower[name.lower()] = j
        layout.qpos_adr[j] = int(model.jnt_qposadr[j])
        layout.dof_adr[j] = int(model.jnt_dofadr[j])
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            layout.free_qpos_adr = int(model.jnt_qposadr[j])
            layout.ranges[j] = (-math.inf, math.inf)
            continue
        lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
        if int(model.jnt_limited[j]) != 1 or hi <= lo:
            lo, hi = -math.pi, math.pi
        layout.ranges[j] = (lo, hi)
    for a in range(model.nu):
        trn = int(model.actuator_trnid[a, 0])
        if trn < 0 or trn >= model.njnt:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, trn)
        if name and name not in layout.actuator_joint:
            layout.actuator_joint[name] = a
    for b in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if name:
            layout.body_names[name] = b
    for cand in TRUNK_CANDIDATES:
        if cand in layout.body_names:
            layout.trunk_body = layout.body_names[cand]
            break
    if layout.trunk_body is None:
        layout.trunk_body = layout.body_names.get("pelvis", 1 if model.nbody > 1 else 0)
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        body_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or "").lower()
        if any(h in body_name for h in FOOT_NAME_HINTS):
            layout.foot_geoms.append(g)
            if int(model.geom_contype[g]) or int(model.geom_conaffinity[g]):
                layout.foot_contact_geoms.append(g)
    if not layout.foot_geoms:
        # fall back to the lowest geoms at qpos0
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        order = np.argsort(data.geom_xpos[:, 2])
        layout.foot_geoms = [int(g) for g in order[: max(1, min(10, model.ngeom))]]
        layout.foot_contact_geoms = [
            g for g in layout.foot_geoms if int(model.geom_contype[g]) or int(model.geom_conaffinity[g])
        ] or list(layout.foot_geoms)
    # keep only the lowest foot geoms when nothing collides (visual-only feet)
    if not layout.foot_contact_geoms and layout.foot_geoms:
        data = mujoco.MjData(model)
        data.qpos[:] = model.qpos0
        mujoco.mj_forward(model, data)
        zs = {g: float(data.geom_xpos[g, 2]) for g in layout.foot_geoms}
        floor = min(zs.values())
        layout.foot_low_geoms = [g for g, z in zs.items() if z - floor < 0.02]
    return layout


# --- geometry helpers -----------------------------------------------------
def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Flexion-free included angle at b (radians)."""
    v1 = a - b
    v2 = c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.arccos(clamp(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0)))


def _flex(angle: float) -> float:
    """3D included angle (rad) -> flexion (rad), straight limb = 0.

    A standing leg (hip -> knee -> ankle) is a *straight* chain, so its included
    angle is ~180 deg and its flexion is ~0; a bent elbow has a smaller included
    angle and a larger flexion. Without this the neutral pose would read as a
    90 deg hip flexion and every humanoid would fold onto the floor.
    """
    return max(0.0, math.pi - angle)


def _signed_lateral(world: np.ndarray, joint_pt: np.ndarray, child_pt: np.ndarray,
                    side: str) -> float:
    """Signed excursion of a limb from vertical in the frontal plane."""
    v = child_pt - joint_pt
    lateral = v[0]
    sign = -1.0 if side == "left" else 1.0
    return sign * math.atan2(lateral, -v[2] if abs(v[2]) > 1e-6 else 1e-6)


def _yaw_from_image(image_frame: np.ndarray) -> float:
    """Torso yaw from the shoulder line seen in the image plane."""
    ls = image_frame[L_SHOULDER]
    rs = image_frame[R_SHOULDER]
    dx = float(ls[0] - rs[0])
    dz = float(ls[2] - rs[2]) if np.isfinite(ls[2]) else 0.0
    return math.atan2(dz, dx) if abs(dx) > 1e-6 else 0.0


def _torso_roll_pitch(world: np.ndarray, image: np.ndarray | None = None,
                      model_forward_y: bool = True) -> tuple[float, float, np.ndarray]:
    """Roll / pitch of the torso and its orthonormal frame.

    The world landmarks are hip-centred and a monocular clip has little depth,
    so a shoulder->hip bone is nearly zero-length in 3D and its direction is
    dominated by noise (it made the robot flip upside down). The torso attitude
    is therefore taken from the *image plane*: the shoulder line gives roll, the
    shoulder->hip line in the image gives pitch, and yaw stays 0 (a frontal
    motion cannot tell it). Depth (y) is then completed analytically so the
    frame is right-handed.
    """
    sh = (world[L_SHOULDER] + world[R_SHOULDER]) / 2.0
    hip = (world[L_HIP] + world[R_HIP]) / 2.0
    up = sh - hip
    if image is not None:
        sh_i = (image[L_SHOULDER] + image[R_SHOULDER]) / 2.0
        hip_i = (image[L_HIP] + image[R_HIP]) / 2.0
        ls_i = image[L_SHOULDER] - image[R_SHOULDER]
        roll = math.atan2(float(ls_i[1]), max(abs(float(ls_i[0])), 1e-9))
        # torso axis in the image: hips below shoulders, so dy_img > 0;
        # a sideways lean of that axis is the (small) pitch
        dy_img = float(hip_i[1] - sh_i[1])
        dx_img = float(hip_i[0] - sh_i[0])
        if abs(dy_img) < 1e-6:
            pitch = 0.0
        else:
            pitch = -0.5 * math.atan2(dx_img, abs(dy_img))
    else:
        up_n = up / (np.linalg.norm(up) + 1e-9)
        roll = math.atan2(float(up_n[0]), float(up_n[2]))
        pitch = math.atan2(float(-up_n[1]), float(up_n[2]))
    # orthonormal torso frame: x = right, y = forward, z = up
    z_axis = np.array([math.sin(roll) * math.cos(pitch),
                       -math.sin(pitch),
                       math.cos(roll) * math.cos(pitch)])
    x_axis = np.array([math.cos(roll), 0.0, -math.sin(roll)])
    y_axis = np.cross(z_axis, x_axis)
    if np.linalg.norm(y_axis) < 1e-6:
        y_axis = np.array([0.0, 1.0, 0.0])
    y_axis = y_axis / np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    mat = np.column_stack([x_axis, y_axis, z_axis])
    return roll, pitch, mat


def _mp_to_world(vec: np.ndarray) -> np.ndarray:
    """MediaPipe world axes (x right, y **down**, z towards the camera) -> x right,
    y up, z forward. Keeping one conversion point means every 3D formula below
    reads like robot kinematics instead of screen coordinates.
    """
    return np.array([float(vec[0]), -float(vec[1]), -float(vec[2])], dtype=float)


def _torso_frame_3d(world: np.ndarray, image: np.ndarray | None = None
                    ) -> tuple[float, float, float, np.ndarray]:
    """Roll / pitch / yaw of the torso from the **3D** landmarks.

    The orthonormal body frame is built from two real bones -- hip midpoint to
    shoulder midpoint (up) and left shoulder to right shoulder (lateral) -- so
    it carries the torso's true yaw, which a frontal image cannot recover.
    Columns are ``[right, up, forward]`` which is the convention
    :func:`_mat_to_quat` and the rest of the pipeline expect.

    Monocular depth is noisy, so a degenerate 3D torso (a flat subject) falls
    back to the image-plane estimate of :func:`_torso_roll_pitch`.
    """
    shoulders = (world[L_SHOULDER] + world[R_SHOULDER]) / 2.0
    hips = (world[L_HIP] + world[R_HIP]) / 2.0
    up = _mp_to_world(shoulders - hips)
    lateral = _mp_to_world(world[L_SHOULDER] - world[R_SHOULDER])
    up_norm = float(np.linalg.norm(up))
    lat_norm = float(np.linalg.norm(lateral))
    if up_norm < 1e-5 or lat_norm < 1e-5:
        roll, pitch, mat = _torso_roll_pitch(world, image)
        return roll, pitch, 0.0, mat
    up /= up_norm
    lateral -= float(np.dot(lateral, up)) * up
    if float(np.linalg.norm(lateral)) < 1e-6:
        roll, pitch, mat = _torso_roll_pitch(world, image)
        return roll, pitch, 0.0, mat
    lateral /= float(np.linalg.norm(lateral))
    roll = math.atan2(float(up[0]), float(up[1]) + 1e-9)
    pitch = math.atan2(float(up[2]), float(up[1]) + 1e-9)
    # Yaw from the 3D shoulder line, but only while its depth component is a
    # believable fraction of the bone: a monocular estimate of a flat subject
    # flips that component's sign frame to frame, and an unbounded atan2 then
    # spins the whole robot. A sidestep never revolves, so it is bounded too.
    span_x = abs(float(lateral[0]))
    span_z = abs(float(lateral[2]))
    if span_x > 1e-6 and span_z <= 0.15 * span_x:
        yaw = math.atan2(-float(lateral[2]), float(lateral[0]))
        yaw = max(-0.30, min(0.30, yaw))
    else:
        yaw = 0.0
    # rebuild the lateral / forward axes from the *stabilised* yaw so the root
    # quaternion cannot spin either
    lateral = np.array([math.cos(yaw), 0.0, -math.sin(yaw)], dtype=float)
    lateral -= float(np.dot(lateral, up)) * up
    lat_n = float(np.linalg.norm(lateral))
    lateral = lateral / lat_n if lat_n > 1e-6 else np.array([1.0, 0.0, 0.0])
    forward = np.cross(lateral, up)
    fn = float(np.linalg.norm(forward))
    forward = forward / fn if fn > 1e-6 else np.array([0.0, 0.0, 1.0])
    mat = np.column_stack([lateral, up, forward])
    return roll, pitch, yaw, mat


# Sign of each pitch family, *measured* on the real models: set the joint to
# +0.6 rad and project the child joint's displacement onto the pelvis-forward
# axis. All five core humanoids came out positive (hip +, shoulder +): a
# positive pitch swings the limb forward. Kept as a table because a future model
# with a mirrored chain only needs one line here.
PITCH_SIGN = {
    "robotera_l7": 1.0,
    "robotera_star1": 1.0,
    "unitree_g1": 1.0,
    "unitree_h1": 1.0,
    "agibot_x2": 1.0,
    "default": 1.0,
}


def _pitch_angle(vec: np.ndarray, sign: float = 1.0) -> float:
    """Sagittal (Y-Z) angle of a bone, 0 = vertical."""
    return sign * math.atan2(float(vec[1]), abs(float(vec[2])) + 1e-9)


def _roll_angle(vec: np.ndarray) -> float:
    """Frontal (X-Z) angle of a bone, 0 = vertical, positive towards +x."""
    return math.atan2(float(vec[0]), abs(float(vec[2])) + 1e-9)


def _yaw_angle(vec: np.ndarray) -> float:
    """Transverse (X-Y) angle of a bone, 0 = pointing along +y."""
    return math.atan2(float(vec[0]), max(abs(float(vec[1])), 1e-9))


def _mat_to_quat(mat: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=float).reshape(9).copy())
    return q


def _quat_to_yaw(q: np.ndarray) -> float:
    """Yaw (rad) of a wxyz quaternion."""
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions, normalised."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    out = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])


@dataclass
class RetargetResult:
    """Per-frame joint targets for one humanoid."""

    model_id: str
    joint_names: list[str]
    angles: np.ndarray           # (N, J) in radians, canonical order
    root_xyz: np.ndarray         # (N, 3) root translation (metres, ground-aligned z)
    root_quat: np.ndarray        # (N, 4) wxyz
    used: dict[str, str]         # canonical channel -> model joint name
    warnings: list[str] = field(default_factory=list)
    ik_backend: str = ""
    mean_joint_err: float = 0.0
    foot_skating_mm_s: float = 0.0
    limit_hit_rate: float = 0.0
    pose_backend: str = ""
    self_collision_rate: float = 0.0
    foot_contact: np.ndarray | None = None      # (N, 2) uint8 [left_stance, right_stance]
    frame_err_m: np.ndarray | None = None       # (N,) float per-frame IK error (m)
    self_collisions: np.ndarray | None = None   # (N,) int32 per-frame self-collision count

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "joints": self.joint_names,
            "frames": int(self.angles.shape[0]),
            "mapping": self.used,
            "warnings": self.warnings,
            "ik_backend": self.ik_backend,
            "mean_joint_err": round(float(self.mean_joint_err), 5),
            "foot_skating_mm_s": round(float(self.foot_skating_mm_s), 2),
            "limit_hit_rate": round(float(self.limit_hit_rate), 4),
            "pose_backend": self.pose_backend,
            "self_collision_rate": round(float(self.self_collision_rate), 4),
        }


class HumanoidRetargeter:
    """Map a :class:`PoseTrack` onto one concrete humanoid model."""

    def __init__(self, model_id: str, layout: HumanoidLayout | None = None,
                 settings: VideoRetargetSettings | None = None) -> None:
        self.model_id = model_id
        self.layout = layout or load_humanoid_layout(model_id)
        self.settings = settings or VideoRetargetSettings()
        self.warnings: list[str] = []
        self.mapping = self._resolve_mapping()
        adr = self.layout.free_qpos_adr
        self.neutral_root_quat = (
            np.array(self.layout.model.qpos0[adr + 3:adr + 7], dtype=float)
            if adr is not None else np.array([1.0, 0.0, 0.0, 0.0])
        )
        if self.layout.free_qpos_adr is None:
            self.warnings.append(
                "该模型没有 freejoint（固定基座）：根节点位移已禁用，只回放关节角"
            )

    # -- joint name resolution --------------------------------------------
    def _resolve_mapping(self) -> dict[str, str]:
        """canonical channel -> actual joint name, using broad name variants."""
        mapping: dict[str, str] = {}

        def find(*cands: str) -> str | None:
            j = self.layout.joint_of(*cands)
            if j is None:
                return None
            return self.layout.raw[j]

        def bind(channel: str, *cands: str) -> None:
            name = find(*cands)
            if name:
                mapping[channel] = name
            else:
                self.warnings.append(f"模型 {self.model_id} 缺少关节 {channel}（候选 {cands}）")

        for side, S in (("left", "left"), ("right", "right")):
            S_ = S + "_"
            bind(f"{side}_hip_pitch", f"{S_}hip_pitch_joint", f"{S_}hip_pitch")
            bind(f"{side}_hip_roll", f"{S_}hip_roll_joint", f"{S_}hip_roll")
            bind(f"{side}_hip_yaw", f"{S_}hip_yaw_joint", f"{S_}hip_yaw")
            bind(f"{side}_knee", f"{S_}knee_joint", f"{S_}knee_pitch_joint", f"{S_}knee", f"{S_}knee_pitch")
            bind(f"{side}_ankle_pitch", f"{S_}ankle_pitch_joint", f"{S_}ankle", f"{S_}ankle_pitch")
            bind(f"{side}_ankle_roll", f"{S_}ankle_roll_joint", f"{S_}ankle_roll")
            bind(f"{side}_shoulder_pitch", f"{S_}shoulder_pitch_joint", f"{S_}shoulder_pitch")
            bind(f"{side}_shoulder_roll", f"{S_}shoulder_roll_joint", f"{S_}shoulder_roll")
            bind(f"{side}_shoulder_yaw", f"{S_}shoulder_yaw_joint", f"{S_}shoulder_yaw",
                 f"{S_}arm_yaw_joint", f"{S_}arm_yaw")
            bind(f"{side}_elbow", f"{S_}elbow_joint", f"{S_}elbow_pitch_joint", f"{S_}elbow",
                 f"{S_}elbow_pitch")
            bind(f"{side}_wrist_pitch", f"{S_}wrist_pitch_joint", f"{S_}wrist_pitch")
            bind(f"{side}_wrist_roll", f"{S_}wrist_roll_joint", f"{S_}wrist_roll")
            bind(f"{side}_wrist_yaw", f"{S_}wrist_yaw_joint", f"{S_}wrist_yaw")
        bind("waist_yaw", "waist_yaw_joint", "waist_yaw", "torso")
        bind("waist_pitch", "waist_pitch_joint", "waist_pitch")
        bind("waist_roll", "waist_roll_joint", "waist_roll")
        bind("neck_yaw", "neck_yaw_joint", "neck_yaw", "head_yaw_joint")
        bind("neck_pitch", "neck_pitch_joint", "neck_pitch", "head_pitch_joint")
        return mapping

    # -- per-frame channels ------------------------------------------------
    def _flex_sign(self, channel: str) -> float:
        """+1/-1 so a *positive* flexion drives the joint the anatomically long
        way. Derived from each joint's own ``jnt_range``: the side with more
        travel is the flexion side (L7's right elbow is -2.36..0.7, so flexion
        must be negative there, while its knee -1.0..1.05 flexes positively).
        """
        name = self.mapping.get(channel)
        if not name:
            return 1.0
        lo, hi = self.layout.ranges[self.layout.names[name]]
        return 1.0 if abs(hi) >= abs(lo) else -1.0

    def _channels_for_frame(self, world: np.ndarray, image: np.ndarray) -> dict[str, float]:
        """Joint angles for one pose frame, from the **3D world landmarks**.

        Every angle below is a real 3D angle: limb flexion from the included
        bone angle (``_flex(_angle(a, b, c))``), and every abduction / pitch /
        yaw from a bone vector resolved in the torso's orthonormal 3D frame
        (``right``/``up``/``forward``). Bone *directions* are scale invariant,
        which is what makes the mapping robust to a subject that is twice as far
        from the camera -- the previous version measured normalised screen
        lengths, which silently changed with distance.
        """
        ch: dict[str, float] = {}
        pitch_sign = PITCH_SIGN.get(self.model_id, PITCH_SIGN["default"])
        roll, pitch, yaw, mat = _torso_frame_3d(world, image)
        ch["_torso_mat"] = mat  # type: ignore[assignment]
        ch["waist_roll"] = roll
        ch["waist_pitch"] = self._flex_sign("waist_pitch") * pitch
        ch["waist_yaw"] = yaw

        def local(vec: np.ndarray) -> np.ndarray:
            """Bone vector -> torso frame components (right, up, forward)."""
            return mat.T @ _mp_to_world(vec)

        # --- head / neck ---------------------------------------------------
        head = local(world[NOSE] - (world[L_SHOULDER] + world[R_SHOULDER]) / 2.0)
        ch["neck_pitch"] = 0.5 * math.atan2(float(head[2]), -float(head[1]) + 1e-9)
        ch["neck_yaw"] = 0.5 * math.atan2(-float(head[0]), -float(head[1]) + 1e-9)

        for side, S, E, W, HIP, K, A, HEEL, TOE in (
            ("left", L_SHOULDER, L_ELBOW, L_WRIST, L_HIP, L_KNEE, L_ANKLE, L_HEEL, L_FOOT),
            ("right", R_SHOULDER, R_ELBOW, R_WRIST, R_HIP, R_KNEE, R_ANKLE, R_HEEL, R_FOOT),
        ):
            # --- arm --------------------------------------------------------
            upper = local(world[E] - world[S])
            fore = local(world[W] - world[E])
            ch[f"{side}_shoulder_roll"] = math.atan2(float(upper[0]), -float(upper[1]) + 1e-9)
            ch[f"{side}_shoulder_pitch"] = pitch_sign * math.atan2(
                float(upper[2]), -float(upper[1]) + 1e-9)
            ch[f"{side}_shoulder_yaw"] = 0.2 * math.atan2(
                float(fore[0]), -float(fore[1]) + 1e-9)
            elbow_flex = _flex(_angle(world[S], world[E], world[W]))
            ch[f"{side}_elbow"] = self._flex_sign(f"{side}_elbow") * elbow_flex
            ch[f"{side}_wrist_pitch"] = 0.25 * math.atan2(
                float(fore[2]), -float(fore[1]) + 1e-9)
            ch[f"{side}_wrist_roll"] = 0.4 * math.atan2(
                float(fore[0]), -float(fore[1]) + 1e-9)
            ch[f"{side}_wrist_yaw"] = ch[f"{side}_shoulder_yaw"] * 0.5
            # --- leg --------------------------------------------------------
            thigh = local(world[K] - world[HIP])
            shin = local(world[A] - world[K])
            knee_flex = _flex(_angle(world[HIP], world[K], world[A]))
            ch[f"{side}_knee"] = self._flex_sign(f"{side}_knee") * knee_flex
            ch[f"{side}_hip_roll"] = math.atan2(float(thigh[0]), -float(thigh[1]) + 1e-9)
            ch[f"{side}_hip_pitch"] = pitch_sign * math.atan2(
                float(thigh[2]), -float(thigh[1]) + 1e-9)
            ch[f"{side}_hip_yaw"] = 0.25 * math.atan2(
                float(shin[0]), -float(shin[1]) + 1e-9)
            # the sole turns with the shin: ankle pitch follows the knee travel
            ch[f"{side}_ankle_pitch"] = self._flex_sign(f"{side}_ankle_pitch") * knee_flex * 0.45
            foot = local(world[TOE] - world[HEEL]) if np.all(np.isfinite(world[TOE])) else shin
            ch[f"{side}_ankle_roll"] = 0.4 * math.atan2(
                float(foot[0]), -float(foot[1]) + 1e-9)
        return ch

    def _stabilise(self, chans: list[dict[str, Any]]) -> None:
        """Express every channel as a *delta from the clip's neutral pose*.

        A monocular depth estimate carries a static bias: for a flat, drawn
        subject MediaPipe puts the shoulders a couple of decimetres in front of
        the hips, which reads as a permanent 20 deg forward lean and a permanent
        torso yaw. Subtracting the per-clip median makes the recording a delta
        (exactly like the joint angles, which are deltas from 0) and keeps the
        amplitude -- ptp is unchanged by a constant offset.
        """
        if not chans:
            return
        mats = [ch["_torso_mat"] for ch in chans if isinstance(ch.get("_torso_mat"), np.ndarray)]
        base: np.ndarray | None = None
        if mats:
            up = np.stack([m[:, 1] for m in mats]).mean(axis=0)
            lat = np.stack([m[:, 0] for m in mats]).mean(axis=0)
            nu = float(np.linalg.norm(up))
            up = up / nu if nu > 1e-6 else np.array([0.0, 1.0, 0.0])
            lat -= float(np.dot(lat, up)) * up
            nl = float(np.linalg.norm(lat))
            lat = lat / nl if nl > 1e-6 else np.array([1.0, 0.0, 0.0])
            fwd = np.cross(lat, up)
            nf = float(np.linalg.norm(fwd))
            fwd = fwd / nf if nf > 1e-6 else np.array([0.0, 0.0, 1.0])
            base = np.column_stack([lat, up, fwd])
        keys = [k for k in chans[0] if not k.startswith("_")]
        medians = {k: float(np.median([float(ch.get(k, 0.0)) for ch in chans])) for k in keys}
        for ch in chans:
            for key in keys:
                ch[key] = float(ch.get(key, 0.0)) - medians[key]
            mat = ch.get("_torso_mat")
            if base is not None and isinstance(mat, np.ndarray):
                ch["_torso_mat"] = base.T @ mat

    def retarget(self, track: PoseTrack) -> RetargetResult:
        if self.settings.use_ik and track.n_frames >= 1:
            try:
                return self._retarget_ik(track)
            except Exception as exc:
                self.warnings.append(f"微分 IK 回退解析重定向: {exc}")
        return self._retarget_analytical(track)

    def _retarget_analytical(self, track: PoseTrack) -> RetargetResult:
        names = list(self.mapping.values())
        idx = np.array([self.layout.names[n] for n in names], dtype=int)
        chans = [self._channels_for_frame(track.world[i], track.image[i]) for i in range(track.n_frames)]
        self._stabilise(chans)
        angles = np.zeros((track.n_frames, len(names)))
        for c, channel in enumerate(self.mapping):
            col = np.array([float(ch.get(channel, 0.0)) for ch in chans])
            lo = np.array([self.layout.ranges[j][0] for j in idx])
            hi = np.array([self.layout.ranges[j][1] for j in idx])
            angles[:, c] = np.clip(col, lo[c], hi[c])
        root_xyz, root_quat = self._root_trajectory(track, chans)
        if not np.all(np.isfinite(angles)):
            angles = np.nan_to_num(angles, nan=0.0, posinf=0.0, neginf=0.0)
            self.warnings.append("检测到 NaN 关节角，已置零")
        return RetargetResult(
            model_id=self.model_id,
            joint_names=names,
            angles=angles,
            root_xyz=root_xyz,
            root_quat=root_quat,
            used=dict(self.mapping),
            warnings=list(dict.fromkeys(self.warnings)),
        )

    @staticmethod
    def _detect_foot_contacts(
        l_foot_raw: np.ndarray,
        r_foot_raw: np.ndarray,
        l_sole_z: np.ndarray,
        r_sole_z: np.ndarray,
        track_image: np.ndarray,
        *,
        scale_m: float,
        aspect: float,
        fps: float,
        use_image_vel: bool = True,
    ) -> np.ndarray:
        """Two-stage foot contact detector using heel+ankle+toe height & speed with Schmitt hysteresis."""
        n = l_foot_raw.shape[0]
        if n == 0:
            return np.zeros((0, 2), dtype=np.uint8)
        if n == 1:
            return np.ones((1, 2), dtype=np.uint8)

        dt = 1.0 / max(float(fps), 1.0)

        def _central_speed_xy(pts: np.ndarray) -> np.ndarray:
            v = np.zeros(n, dtype=float)
            if n == 2:
                s = float(np.linalg.norm(pts[1, :2] - pts[0, :2])) / dt
                return np.array([s, s], dtype=float)
            diff = np.empty((n, 2), dtype=float)
            diff[0] = (pts[1, :2] - pts[0, :2]) / dt
            diff[-1] = (pts[-1, :2] - pts[-2, :2]) / dt
            diff[1:-1] = (pts[2:, :2] - pts[:-2, :2]) / (2.0 * dt)
            v[:] = np.linalg.norm(diff, axis=1)
            return v

        v_l = _central_speed_xy(l_foot_raw)
        v_r = _central_speed_xy(r_foot_raw)

        # Blend image-plane foot speed (immune to monocular depth noise) when valid
        if use_image_vel and track_image is not None and track_image.shape[0] == n:
            l_img = np.nanmean(track_image[:, [L_ANKLE, L_HEEL, L_FOOT], :2], axis=1)
            r_img = np.nanmean(track_image[:, [R_ANKLE, R_HEEL, R_FOOT], :2], axis=1)
            if np.all(np.isfinite(l_img)) and np.all(np.isfinite(r_img)):
                l_img_m = np.column_stack([l_img[:, 0] * scale_m * aspect, l_img[:, 1] * scale_m])
                r_img_m = np.column_stack([r_img[:, 0] * scale_m * aspect, r_img[:, 1] * scale_m])
                v_l = 0.65 * _central_speed_xy(l_img_m) + 0.35 * v_l
                v_r = 0.65 * _central_speed_xy(r_img_m) + 0.35 * v_r

        z_floor_est = float(np.percentile(np.minimum(l_sole_z, r_sole_z), 10))
        h_l = l_sole_z - z_floor_est
        h_r = r_sole_z - z_floor_est

        def _schmitt_clean(h: np.ndarray, v: np.ndarray) -> np.ndarray:
            state = np.zeros(n, dtype=np.uint8)
            h_enter, h_exit = 0.050, 0.095
            v_enter, v_exit = 0.32, 0.58
            in_stance = bool(h[0] <= 0.070 and v[0] <= 0.42)
            state[0] = 1 if in_stance else 0
            for i in range(1, n):
                if in_stance:
                    if h[i] > h_exit or v[i] > v_exit:
                        in_stance = False
                else:
                    if (h[i] <= h_enter and v[i] <= v_enter) or (h[i] <= 0.025 and v[i] <= 0.45):
                        in_stance = True
                state[i] = 1 if in_stance else 0
            # Morphological 3-frame median cleanup
            if n >= 3:
                cleaned = state.copy()
                for i in range(1, n - 1):
                    s = int(state[i - 1]) + int(state[i]) + int(state[i + 1])
                    cleaned[i] = 1 if s >= 2 else 0
                state = cleaned
            # Bridge 1-2 frame low-height holes and remove 1-frame flickers
            for i in range(1, n - 1):
                if state[i] == 0 and state[i - 1] == 1 and state[i + 1] == 1 and h[i] <= h_exit:
                    state[i] = 1
                elif state[i] == 1 and state[i - 1] == 0 and state[i + 1] == 0:
                    state[i] = 0
            return state

        c_l = _schmitt_clean(h_l, v_l)
        c_r = _schmitt_clean(h_r, v_r)
        return np.column_stack([c_l, c_r]).astype(np.uint8)

    @staticmethod
    def _stance_segments(mask: np.ndarray) -> list[tuple[int, int]]:
        """Return inclusive ``[(t0, t1), ...]`` contiguous stance segments."""
        segs: list[tuple[int, int]] = []
        n = int(mask.shape[0])
        i = 0
        while i < n:
            if mask[i]:
                start = i
                while i + 1 < n and mask[i + 1]:
                    i += 1
                segs.append((start, i))
            i += 1
        return segs

    def _retarget_ik(self, track: PoseTrack) -> RetargetResult:
        """GMR-style anatomical bone-scaled whole-body Mink/DLS IK with in-IK foot pinning."""
        import mujoco

        from studio.retarget.ik_solver import (
            DifferentialIKSolver,
            IKConfig,
            clip_qpos_to_limits,
            lowest_vertex_z,
        )
        from studio.retarget.smplx_importer import _robot_heading_matrix

        model = self.layout.model
        has_free = self.layout.free_qpos_adr is not None
        foot_lock_enabled = bool(getattr(self.settings, "foot_lock", True) and has_free)
        solver = DifferentialIKSolver(
            model,
            IKConfig(
                backend=self.settings.ik_backend,
                dt=1.0 / max(float(track.fps), 1.0),
                ground_align=False,
                max_iters=max(6, int(self.settings.ik_max_iters)),
                posture_cost=0.04,
                max_joint_vel=10.0,
            ),
        )
        if not solver._body_ids:
            return self._retarget_analytical(track)

        R_head, parts0 = _robot_heading_matrix(model, solver)
        left_ax = R_head[:, 1]
        up_ax = R_head[:, 2]

        pelvis0_r = parts0.get("pelvis", np.array([0.0, 0.0, 0.85]))
        lhip_r = parts0.get("left_hip", pelvis0_r + left_ax * 0.10)
        rhip_r = parts0.get("right_hip", pelvis0_r - left_ax * 0.10)
        lknee_r = parts0.get("left_knee", lhip_r - up_ax * 0.38)
        rknee_r = parts0.get("right_knee", rhip_r - up_ax * 0.38)
        lfoot_r = parts0.get("left_foot", lknee_r - up_ax * 0.38)
        rfoot_r = parts0.get("right_foot", rknee_r - up_ax * 0.38)
        torso_r = parts0.get("torso", pelvis0_r + up_ax * 0.32)
        lsh_r = parts0.get("left_shoulder", torso_r + left_ax * 0.18 + up_ax * 0.10)
        rsh_r = parts0.get("right_shoulder", torso_r - left_ax * 0.18 + up_ax * 0.10)
        lelbow_r = parts0.get("left_elbow", lsh_r - up_ax * 0.26)
        relbow_r = parts0.get("right_elbow", rsh_r - up_ax * 0.26)
        lwrist_r = parts0.get("left_wrist", lelbow_r - up_ax * 0.24)
        rwrist_r = parts0.get("right_wrist", relbow_r - up_ax * 0.24)
        head_r = parts0.get("head", 0.5 * (lsh_r + rsh_r) + up_ax * 0.16)

        # Auto-detect coordinate convention: MediaPipe Y-down vs synthetic Z-up
        raw_hip = 0.5 * (track.world[:, L_HIP, :] + track.world[:, R_HIP, :])
        raw_sh = 0.5 * (track.world[:, L_SHOULDER, :] + track.world[:, R_SHOULDER, :])
        dy_sh = float(np.median(raw_sh[:, 1] - raw_hip[:, 1]))
        dz_sh = float(np.median(raw_sh[:, 2] - raw_hip[:, 2]))
        if dz_sh > 0.15 and abs(dy_sh) < 0.15:
            # Synthetic Z-up input (x_left, y_back, z_up) -> MuJoCo (x_fwd, y_left, z_up)
            m_to_mj = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        else:
            # Standard MediaPipe world (x_left, y_down, z_away) -> MuJoCo (x_fwd, y_left, z_up)
            m_to_mj = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)

        pts_mj = track.world @ m_to_mj.T
        hip_mj = 0.5 * (pts_mj[:, L_HIP, :] + pts_mj[:, R_HIP, :])
        pts_rel = pts_mj - hip_mj[:, None, :]
        sh_rel_all = 0.5 * (pts_rel[:, L_SHOULDER, :] + pts_rel[:, R_SHOULDER, :])

        # Measure robot rest anatomical segment lengths directly from qpos0
        hip_mid_r0 = 0.5 * (lhip_r + rhip_r)
        sh_mid_r0 = 0.5 * (lsh_r + rsh_r)
        r_hip_offset = hip_mid_r0 - pelvis0_r
        r_pelvis_half_w = max(0.5 * float(np.linalg.norm(lhip_r - rhip_r)), 0.05)
        r_thigh = max(
            0.5 * (float(np.linalg.norm(lknee_r - lhip_r)) + float(np.linalg.norm(rknee_r - rhip_r))),
            0.15,
        )
        r_shin = max(
            0.5 * (float(np.linalg.norm(lfoot_r - lknee_r)) + float(np.linalg.norm(rfoot_r - rknee_r))),
            0.15,
        )
        r_torso = max(float(np.linalg.norm(torso_r - pelvis0_r)), 0.12)
        r_pelvis_to_sh = max(float(np.linalg.norm(sh_mid_r0 - pelvis0_r)), r_torso)
        r_sh_half_w = max(0.5 * float(np.linalg.norm(lsh_r - rsh_r)), 0.08)
        r_upper_arm = max(
            0.5 * (float(np.linalg.norm(lelbow_r - lsh_r)) + float(np.linalg.norm(relbow_r - rsh_r))),
            0.12,
        )
        r_forearm = max(
            0.5 * (float(np.linalg.norm(lwrist_r - lelbow_r)) + float(np.linalg.norm(rwrist_r - relbow_r))),
            0.10,
        )
        r_neck_head = max(float(np.linalg.norm(head_r - sh_mid_r0)), 0.08)

        # Aspect-corrected lateral & vertical root translation from image hip midpoint
        hip_image = 0.5 * (track.image[:, L_HIP, :] + track.image[:, R_HIP, :])
        scale_m = self._metres_per_unit(track)
        aspect = float(getattr(track, "aspect", 1.0) or 1.0)
        sway = (hip_image[:, 0] - hip_image[0, 0]) * scale_m * aspect
        bob = (hip_image[0, 1] - hip_image[:, 1]) * scale_m
        if track.n_frames >= 5:
            win = min(int(self.settings.smooth_window or 7), 9)
            sway = smooth_curve(sway[:, None], window=win, poly=min(self.settings.smooth_poly, 3)).reshape(-1)
            bob = smooth_curve(bob[:, None], window=win, poly=min(self.settings.smooth_poly, 3)).reshape(-1)
        sway = np.clip(sway, -1.8, 1.8)
        bob = np.clip(bob, -0.45, 0.45)
        if not self.settings.keep_translation or not has_free:
            sway = sway * 0.0
            bob = bob * 0.0

        d0 = solver._data
        d0.qpos[:] = model.qpos0
        mujoco.mj_forward(model, d0)
        foot_geoms = self.layout.ground_geoms()
        neutral_foot_zmin = lowest_vertex_z(model, d0, geom_ids=foot_geoms) if foot_geoms else 0.0
        lfoot_floor_z = float(lfoot_r[2] - neutral_foot_zmin)
        rfoot_floor_z = float(rfoot_r[2] - neutral_foot_zmin)
        pelvis_bid = solver._body_ids.get("pelvis")
        pelvis_rot0 = d0.xmat[pelvis_bid].reshape(3, 3).copy() if pelvis_bid is not None else np.eye(3)
        torso_bid = solver._body_ids.get("torso")
        torso_rot0 = d0.xmat[torso_bid].reshape(3, 3).copy() if torso_bid is not None else pelvis_rot0.copy()
        lfoot_bid = solver._body_ids.get("left_foot")
        rfoot_bid = solver._body_ids.get("right_foot")
        lfoot_rot0 = d0.xmat[lfoot_bid].reshape(3, 3).copy() if lfoot_bid is not None else np.eye(3)
        rfoot_rot0 = d0.xmat[rfoot_bid].reshape(3, 3).copy() if rfoot_bid is not None else np.eye(3)

        def _unit(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
            nrm = float(np.linalg.norm(vec))
            return vec / nrm if nrm > 1e-4 else fallback

        def _frame_from_up_lat(up_v: np.ndarray, lat_v: np.ndarray, max_yaw: float = 1.1) -> np.ndarray:
            u = _unit(up_v, np.array([0.0, 0.0, 1.0]))
            lat_p = lat_v - float(np.dot(lat_v, u)) * u
            lat_p = _unit(lat_p, np.array([0.0, 1.0, 0.0]))
            yaw = clamp(math.atan2(-float(lat_p[0]), max(abs(float(lat_p[1])), 1e-6)), -max_yaw, max_yaw)
            lat_b = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=float)
            lat_b -= float(np.dot(lat_b, u)) * u
            lat_p = _unit(lat_b, np.array([0.0, 1.0, 0.0]))
            fwd = _unit(np.cross(lat_p, u), np.array([1.0, 0.0, 0.0]))
            return np.column_stack([fwd, lat_p, u])

        # Compute per-frame pelvis and upper-torso canonical rotations
        hip_lats = pts_rel[:, L_HIP, :] - pts_rel[:, R_HIP, :]
        sh_lats = pts_rel[:, L_SHOULDER, :] - pts_rel[:, R_SHOULDER, :]
        if track.n_frames >= 5:
            hip_lats = smooth_curve(hip_lats, window=5, poly=2)
            sh_lats = smooth_curve(sh_lats, window=5, poly=2)

        # Mild static camera tilt baseline removal on pelvis pitch while keeping absolute yaw & limb pose
        n_f = track.n_frames
        med_spine = _unit(np.median(sh_rel_all, axis=0), np.array([0.0, 0.0, 1.0]))
        tilt_pitch = clamp(math.atan2(float(med_spine[0]), max(float(med_spine[2]), 0.2)), -0.22, 0.22)
        cp, sp = math.cos(-tilt_pitch), math.sin(-tilt_pitch)
        r_cam_level = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)

        # Pass 1: build unpinned anatomical skeleton targets for all frames
        pelvis_raw = np.zeros((n_f, 3), dtype=float)
        pelvis_yaws = np.zeros(n_f, dtype=float)
        r_pelvis_list: list[np.ndarray] = []
        r_torso_list: list[np.ndarray] = []
        l_hip_rel = np.zeros((n_f, 3), dtype=float)
        r_hip_rel = np.zeros((n_f, 3), dtype=float)
        l_knee_rel = np.zeros((n_f, 3), dtype=float)
        r_knee_rel = np.zeros((n_f, 3), dtype=float)
        l_foot_rel = np.zeros((n_f, 3), dtype=float)
        r_foot_rel = np.zeros((n_f, 3), dtype=float)
        l_foot_raw = np.zeros((n_f, 3), dtype=float)
        r_foot_raw = np.zeros((n_f, 3), dtype=float)
        l_sole_z = np.zeros(n_f, dtype=float)
        r_sole_z = np.zeros(n_f, dtype=float)
        p_rel_all = np.zeros_like(pts_rel)
        spine_all = np.zeros((n_f, 3), dtype=float)

        for ti in range(n_f):
            p_rel = pts_rel[ti] @ r_cam_level.T
            spine_vec = sh_rel_all[ti] @ r_cam_level.T
            p_rel_all[ti] = p_rel
            spine_all[ti] = spine_vec

            p_pos = pelvis0_r + sway[ti] * left_ax + bob[ti] * up_ax if has_free else pelvis0_r.copy()
            r_pel = _frame_from_up_lat(spine_vec, hip_lats[ti] @ r_cam_level.T, max_yaw=1.05)
            r_tor = _frame_from_up_lat(spine_vec, sh_lats[ti] @ r_cam_level.T, max_yaw=1.15)
            pelvis_raw[ti] = p_pos
            pelvis_yaws[ti] = math.atan2(float(r_pel[1, 0]), float(r_pel[0, 0]))
            r_pelvis_list.append(r_pel)
            r_torso_list.append(r_tor)

            hip_mid_off = R_head @ (r_pel @ (R_head.T @ r_hip_offset))
            hip_lat_dir = _unit(p_rel[L_HIP] - p_rel[R_HIP], np.array([0.0, 1.0, 0.0]))
            lh_o = hip_mid_off + (R_head @ hip_lat_dir) * r_pelvis_half_w
            rh_o = hip_mid_off - (R_head @ hip_lat_dir) * r_pelvis_half_w

            l_thigh_dir = _unit(p_rel[L_KNEE] - p_rel[L_HIP], np.array([0.0, 0.0, -1.0]))
            r_thigh_dir = _unit(p_rel[R_KNEE] - p_rel[R_HIP], np.array([0.0, 0.0, -1.0]))
            lk_o = lh_o + (R_head @ l_thigh_dir) * r_thigh
            rk_o = rh_o + (R_head @ r_thigh_dir) * r_thigh

            l_shin_dir = _unit(p_rel[L_ANKLE] - p_rel[L_KNEE], np.array([0.0, 0.0, -1.0]))
            r_shin_dir = _unit(p_rel[R_ANKLE] - p_rel[R_KNEE], np.array([0.0, 0.0, -1.0]))
            lf_o = lk_o + (R_head @ l_shin_dir) * r_shin
            rf_o = rk_o + (R_head @ r_shin_dir) * r_shin

            l_hip_rel[ti], r_hip_rel[ti] = lh_o, rh_o
            l_knee_rel[ti], r_knee_rel[ti] = lk_o, rk_o
            l_foot_rel[ti], r_foot_rel[ti] = lf_o, rf_o
            l_foot_raw[ti] = p_pos + lf_o
            r_foot_raw[ti] = p_pos + rf_o

            # Account for heel & toe height relative to ankle for accurate sole height
            l_ht_off = min(
                0.0,
                float(p_rel[L_HEEL, 2] - p_rel[L_ANKLE, 2]),
                float(p_rel[L_FOOT, 2] - p_rel[L_ANKLE, 2]),
            )
            r_ht_off = min(
                0.0,
                float(p_rel[R_HEEL, 2] - p_rel[R_ANKLE, 2]),
                float(p_rel[R_FOOT, 2] - p_rel[R_ANKLE, 2]),
            )
            l_sole_z[ti] = float(l_foot_raw[ti, 2]) + clamp(l_ht_off, -0.15, 0.0)
            r_sole_z[ti] = float(r_foot_raw[ti, 2]) + clamp(r_ht_off, -0.15, 0.0)

        # Stage 1: Two-stage Schmitt-hysteresis foot contact detection
        foot_contact = self._detect_foot_contacts(
            l_foot_raw,
            r_foot_raw,
            l_sole_z,
            r_sole_z,
            track.image,
            scale_m=scale_m,
            aspect=aspect,
            fps=float(track.fps),
            use_image_vel=bool(self.settings.keep_translation and has_free),
        )

        # Stage 2: Stance-foot odometry + contiguous stance segment XY/Z/yaw pinning
        pelvis_pos_arr = pelvis_raw.copy()
        l_foot_pos_arr = l_foot_raw.copy()
        r_foot_pos_arr = r_foot_raw.copy()
        l_foot_yaw_arr = pelvis_yaws.copy()
        r_foot_yaw_arr = pelvis_yaws.copy()

        if foot_lock_enabled and n_f >= 2:
            max_leg_reach = 0.96 * (r_thigh + r_shin)
            max_stance_w = 1.55 * (r_thigh + r_shin)
            l_anchor: np.ndarray | None = l_foot_raw[0, :2].copy() if foot_contact[0, 0] else None
            r_anchor: np.ndarray | None = r_foot_raw[0, :2].copy() if foot_contact[0, 1] else None
            l_yaw_anc = float(pelvis_yaws[0])
            r_yaw_anc = float(pelvis_yaws[0])

            # Forward odometry pass: anchor pelvis XY via stance feet + touch-down anchors
            l_anchors_t = np.full((n_f, 2), np.nan, dtype=float)
            r_anchors_t = np.full((n_f, 2), np.nan, dtype=float)
            if l_anchor is not None:
                l_anchors_t[0] = l_anchor
            if r_anchor is not None:
                r_anchors_t[0] = r_anchor

            for ti in range(1, n_f):
                l_on = bool(foot_contact[ti, 0])
                r_on = bool(foot_contact[ti, 1])
                l_prev = bool(foot_contact[ti - 1, 0])
                r_prev = bool(foot_contact[ti - 1, 1])

                # New touchdown anchors computed in the odometry-consistent frame
                if l_on and not l_prev:
                    cand = pelvis_pos_arr[ti - 1, :2] + l_foot_rel[ti, :2]
                    if r_on and r_anchor is not None:
                        sep = cand - r_anchor
                        d_sep = float(np.linalg.norm(sep))
                        if d_sep > max_stance_w:
                            cand = r_anchor + sep * (max_stance_w / d_sep)
                    l_anchor = cand
                    l_yaw_anc = float(pelvis_yaws[ti])
                elif not l_on:
                    l_anchor = None

                if r_on and not r_prev:
                    cand = pelvis_pos_arr[ti - 1, :2] + r_foot_rel[ti, :2]
                    if l_on and l_anchor is not None:
                        sep = cand - l_anchor
                        d_sep = float(np.linalg.norm(sep))
                        if d_sep > max_stance_w:
                            cand = l_anchor + sep * (max_stance_w / d_sep)
                    r_anchor = cand
                    r_yaw_anc = float(pelvis_yaws[ti])
                elif not r_on:
                    r_anchor = None

                delta_sway = pelvis_raw[ti, :2] - pelvis_raw[ti - 1, :2]
                p_sway_step = pelvis_pos_arr[ti - 1, :2] + delta_sway
                if l_on and r_on and l_anchor is not None and r_anchor is not None:
                    p_l = l_anchor - l_foot_rel[ti, :2]
                    p_r = r_anchor - r_foot_rel[ti, :2]
                    p_odom = 0.5 * (p_l + p_r)
                    p_xy = 0.88 * p_odom + 0.12 * p_sway_step
                elif l_on and l_anchor is not None:
                    p_odom = l_anchor - l_foot_rel[ti, :2]
                    p_xy = 0.88 * p_odom + 0.12 * p_sway_step
                elif r_on and r_anchor is not None:
                    p_odom = r_anchor - r_foot_rel[ti, :2]
                    p_xy = 0.88 * p_odom + 0.12 * p_sway_step
                else:
                    p_xy = p_sway_step

                # Keep pelvis gently bounded toward raw trajectory & within stance leg reach
                p_xy = 0.96 * p_xy + 0.04 * pelvis_raw[ti, :2]
                for anc, hip_o in ((l_anchor, l_hip_rel[ti]), (r_anchor, r_hip_rel[ti])):
                    if anc is not None:
                        hip_xy = p_xy + hip_o[:2]
                        d_xy = hip_xy - anc
                        dist = float(np.linalg.norm(d_xy))
                        max_h = max(0.25, math.sqrt(max(max_leg_reach**2 - (0.55 * (r_thigh + r_shin)) ** 2, 0.04)))
                        if dist > max_h:
                            p_xy = p_xy - d_xy * ((dist - max_h) / max(dist, 1e-6))

                pelvis_pos_arr[ti, :2] = p_xy
                if l_anchor is not None:
                    l_anchors_t[ti] = l_anchor
                    l_foot_yaw_arr[ti] = l_yaw_anc
                if r_anchor is not None:
                    r_anchors_t[ti] = r_anchor
                    r_foot_yaw_arr[ti] = r_yaw_anc

            # Light smoothing on pelvis XY while keeping stance foot anchors exact
            if n_f >= 5:
                pelvis_pos_arr[:, :2] = smooth_curve(pelvis_pos_arr[:, :2], window=5, poly=2)

            # Recompute default swing foot positions from odometry-anchored pelvis
            for ti in range(n_f):
                l_foot_pos_arr[ti] = pelvis_pos_arr[ti] + l_foot_rel[ti]
                r_foot_pos_arr[ti] = pelvis_pos_arr[ti] + r_foot_rel[ti]
                l_foot_pos_arr[ti, 2] = max(lfoot_floor_z, float(l_foot_pos_arr[ti, 2]))
                r_foot_pos_arr[ti, 2] = max(rfoot_floor_z, float(r_foot_pos_arr[ti, 2]))

            # Pin stance segments strictly to touchdown XY + floor Z, with 2-frame cosine blends on swing edges
            for side_idx, foot_arr, anchors_t, floor_z, yaw_arr in (
                (0, l_foot_pos_arr, l_anchors_t, lfoot_floor_z, l_foot_yaw_arr),
                (1, r_foot_pos_arr, r_anchors_t, rfoot_floor_z, r_foot_yaw_arr),
            ):
                segs = self._stance_segments(foot_contact[:, side_idx])
                for t0, t1 in segs:
                    anc_xy = anchors_t[t0] if np.all(np.isfinite(anchors_t[t0])) else foot_arr[t0, :2].copy()
                    anc_yaw = float(yaw_arr[t0])
                    foot_arr[t0 : t1 + 1, :2] = anc_xy[None, :]
                    foot_arr[t0 : t1 + 1, 2] = floor_z
                    yaw_arr[t0 : t1 + 1] = anc_yaw
                    # 2-frame smooth blend entering stance (swing -> pin)
                    for k_b, w_b in ((1, 0.55), (2, 0.25)):
                        ti_b = t0 - k_b
                        if ti_b >= 0 and not foot_contact[ti_b, side_idx]:
                            foot_arr[ti_b, :2] = (1.0 - w_b) * foot_arr[ti_b, :2] + w_b * anc_xy
                            yaw_arr[ti_b] = (1.0 - w_b) * yaw_arr[ti_b] + w_b * anc_yaw
                    # 2-frame smooth blend exiting stance (pin -> swing)
                    for k_b, w_b in ((1, 0.55), (2, 0.25)):
                        ti_b = t1 + k_b
                        if ti_b < n_f and not foot_contact[ti_b, side_idx]:
                            foot_arr[ti_b, :2] = (1.0 - w_b) * foot_arr[ti_b, :2] + w_b * anc_xy
                            yaw_arr[ti_b] = (1.0 - w_b) * yaw_arr[ti_b] + w_b * anc_yaw

            # Adjust pelvis Z on stance frames so hip-to-pinned-foot distance stays naturally reachable
            for ti in range(n_f):
                l_on = bool(foot_contact[ti, 0])
                r_on = bool(foot_contact[ti, 1])
                if not (l_on or r_on):
                    continue
                des_z_list: list[float] = []
                if l_on:
                    des_z_list.append(lfoot_floor_z - float(l_foot_rel[ti, 2]))
                if r_on:
                    des_z_list.append(rfoot_floor_z - float(r_foot_rel[ti, 2]))
                if des_z_list:
                    pelvis_pos_arr[ti, 2] = float(np.mean(des_z_list))
            if n_f >= 5:
                pelvis_pos_arr[:, 2] = smooth_curve(pelvis_pos_arr[:, 2:3], window=5, poly=2).reshape(-1)

        # Build per-frame SE(3) targets & per-frame confidence + stance weight overrides
        vis_arr = track.visibility if (track.visibility is not None and track.visibility.shape == (n_f, POSE_LANDMARK_COUNT)) else np.ones((n_f, POSE_LANDMARK_COUNT), dtype=float)

        def _conf_scale(ti: int, lm_idx: int, floor_w: float = 0.20) -> float:
            c = float(vis_arr[ti, lm_idx])
            return clamp((c - 0.15) / 0.55, floor_w, 1.0)

        frame_targets: list[dict[str, np.ndarray]] = []
        frame_weights: list[dict[str, float | tuple[float, float]]] = []
        for ti in range(n_f):
            targets: dict[str, np.ndarray] = {}
            weights: dict[str, float | tuple[float, float]] = {}
            p_rel = p_rel_all[ti]
            spine_vec = spine_all[ti]
            pelvis_pos = pelvis_pos_arr[ti]
            r_pelvis_hum = r_pelvis_list[ti]
            r_torso_hum = r_torso_list[ti]

            pelvis_rot_t = R_head @ r_pelvis_hum @ R_head.T @ pelvis_rot0
            torso_rot_t = R_head @ r_torso_hum @ R_head.T @ torso_rot0

            se3_p = np.eye(4, dtype=float)
            se3_p[:3, :3] = pelvis_rot_t
            se3_p[:3, 3] = pelvis_pos
            targets["pelvis"] = se3_p

            # Leg targets: keep knees geometrically consistent with pinned stance feet
            l_foot_t = l_foot_pos_arr[ti]
            r_foot_t = r_foot_pos_arr[ti]
            l_foot_unpinned = pelvis_pos + l_foot_rel[ti]
            r_foot_unpinned = pelvis_pos + r_foot_rel[ti]
            l_knee_t = pelvis_pos + l_knee_rel[ti] + 0.5 * (l_foot_t - l_foot_unpinned)
            r_knee_t = pelvis_pos + r_knee_rel[ti] + 0.5 * (r_foot_t - r_foot_unpinned)

            # Upper-body targets
            spine_dir = _unit(spine_vec, np.array([0.0, 0.0, 1.0]))
            torso_pos_t = pelvis_pos + (R_head @ spine_dir) * r_torso
            sh_mid_t = pelvis_pos + (R_head @ spine_dir) * r_pelvis_to_sh

            sh_lat_dir = _unit(p_rel[L_SHOULDER] - p_rel[R_SHOULDER], np.array([0.0, 1.0, 0.0]))
            l_sh_t = sh_mid_t + (R_head @ sh_lat_dir) * r_sh_half_w
            r_sh_t = sh_mid_t - (R_head @ sh_lat_dir) * r_sh_half_w

            l_ua_dir = _unit(p_rel[L_ELBOW] - p_rel[L_SHOULDER], np.array([0.0, 0.0, -1.0]))
            r_ua_dir = _unit(p_rel[R_ELBOW] - p_rel[R_SHOULDER], np.array([0.0, 0.0, -1.0]))
            l_elbow_t = l_sh_t + (R_head @ l_ua_dir) * r_upper_arm
            r_elbow_t = r_sh_t + (R_head @ r_ua_dir) * r_upper_arm

            l_fa_dir = _unit(p_rel[L_WRIST] - p_rel[L_ELBOW], np.array([0.0, 0.0, -1.0]))
            r_fa_dir = _unit(p_rel[R_WRIST] - p_rel[R_ELBOW], np.array([0.0, 0.0, -1.0]))
            l_wrist_t = l_elbow_t + (R_head @ l_fa_dir) * r_forearm
            r_wrist_t = r_elbow_t + (R_head @ r_fa_dir) * r_forearm

            head_dir = _unit(p_rel[NOSE] - spine_vec, np.array([0.0, 0.0, 1.0]))
            head_t = sh_mid_t + (R_head @ head_dir) * r_neck_head

            # Foot soles stay level with the ground, locking yaw on stance segments
            cy_l, sy_l = math.cos(float(l_foot_yaw_arr[ti])), math.sin(float(l_foot_yaw_arr[ti]))
            r_yaw_l = np.array([[cy_l, -sy_l, 0.0], [sy_l, cy_l, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            lfoot_se3 = np.eye(4, dtype=float)
            lfoot_se3[:3, :3] = R_head @ r_yaw_l @ R_head.T @ lfoot_rot0
            lfoot_se3[:3, 3] = l_foot_t

            cy_r, sy_r = math.cos(float(r_foot_yaw_arr[ti])), math.sin(float(r_foot_yaw_arr[ti]))
            r_yaw_r = np.array([[cy_r, -sy_r, 0.0], [sy_r, cy_r, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            rfoot_se3 = np.eye(4, dtype=float)
            rfoot_se3[:3, :3] = R_head @ r_yaw_r @ R_head.T @ rfoot_rot0
            rfoot_se3[:3, 3] = r_foot_t

            torso_se3 = np.eye(4, dtype=float)
            torso_se3[:3, :3] = torso_rot_t
            torso_se3[:3, 3] = torso_pos_t

            cand_targets: dict[str, np.ndarray] = {
                "torso": torso_se3,
                "head": head_t,
                "left_knee": l_knee_t,
                "right_knee": r_knee_t,
                "left_foot": lfoot_se3,
                "right_foot": rfoot_se3,
                "left_shoulder": l_sh_t,
                "right_shoulder": r_sh_t,
                "left_elbow": l_elbow_t,
                "right_elbow": r_elbow_t,
                "left_wrist": l_wrist_t,
                "right_wrist": r_wrist_t,
            }
            for k, val in cand_targets.items():
                if k in solver._body_ids:
                    targets[k] = val

            # Per-frame confidence weighting + stance foot IK pinning weight boost
            weights["head"] = _conf_scale(ti, NOSE, 0.25)
            weights["left_shoulder"] = _conf_scale(ti, L_SHOULDER, 0.35)
            weights["right_shoulder"] = _conf_scale(ti, R_SHOULDER, 0.35)
            weights["left_elbow"] = _conf_scale(ti, L_ELBOW, 0.20)
            weights["right_elbow"] = _conf_scale(ti, R_ELBOW, 0.20)
            weights["left_wrist"] = _conf_scale(ti, L_WRIST, 0.15)
            weights["right_wrist"] = _conf_scale(ti, R_WRIST, 0.15)
            weights["left_knee"] = _conf_scale(ti, L_KNEE, 0.30)
            weights["right_knee"] = _conf_scale(ti, R_KNEE, 0.30)

            l_stance = bool(foot_lock_enabled and foot_contact[ti, 0])
            r_stance = bool(foot_lock_enabled and foot_contact[ti, 1])
            if l_stance:
                weights["left_foot"] = (32.0, 6.0)
            else:
                weights["left_foot"] = _conf_scale(ti, L_ANKLE, 0.25)
            if r_stance:
                weights["right_foot"] = (32.0, 6.0)
            else:
                weights["right_foot"] = _conf_scale(ti, R_ANKLE, 0.25)
            if l_stance and r_stance:
                weights["pelvis"] = (5.0, 4.5)
            elif l_stance or r_stance:
                weights["pelvis"] = (6.0, 4.8)

            frame_targets.append(targets)
            frame_weights.append(weights)

        ik_res = solver.solve_track(model.qpos0, frame_targets, frame_weights=frame_weights)
        qpos_ik = ik_res.qpos.copy()

        # Light temporal smoothing on upper-body joints only so pinned stance legs stay crisp
        if n_f >= 5:
            leg_tokens = ("hip", "knee", "ankle", "foot")
            for name in self.layout.raw:
                j = self.layout.names[name]
                if int(model.jnt_type[j]) in (
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE),
                ):
                    if foot_lock_enabled and any(tok in name.lower() for tok in leg_tokens):
                        continue
                    qadr = self.layout.qpos_adr[j]
                    qpos_ik[:, qadr : qadr + 1] = smooth_curve(
                        qpos_ik[:, qadr : qadr + 1], window=5, poly=2
                    )

        for ti in range(n_f):
            qpos_ik[ti] = clip_qpos_to_limits(model, qpos_ik[ti])

        # Foot-only ground calibration: calibrate z_floor from stance foot geoms only,
        # clamping penetration without pulling airborne/jump frames down to the floor.
        if has_free and foot_geoms:
            adr = self.layout.free_qpos_adr
            foot_min_z = np.empty(n_f, dtype=float)
            for ti in range(n_f):
                solver._data.qpos[:] = qpos_ik[ti]
                mujoco.mj_forward(model, solver._data)
                foot_min_z[ti] = lowest_vertex_z(model, solver._data, geom_ids=foot_geoms)
            any_stance = (foot_contact[:, 0] == 1) | (foot_contact[:, 1] == 1)
            z_floor = (
                float(np.median(foot_min_z[any_stance]))
                if np.any(any_stance)
                else float(np.percentile(foot_min_z, 10))
            )
            qpos_ik[:, adr + 2] -= z_floor
            pen = foot_min_z - z_floor
            penetrating = pen < 0.0
            if np.any(penetrating):
                qpos_ik[penetrating, adr + 2] += -pen[penetrating]

        # Residual stance-foot anchor polish + honest foot-skating measurement (mm/s)
        foot_skating_mm_s = self._apply_foot_contact_lock(
            qpos_ik,
            solver=solver,
            fps=float(track.fps),
            enabled=foot_lock_enabled,
            foot_contact=foot_contact,
        )

        # Re-evaluate final per-frame self-collisions after ground calibration & contact lock
        self_cols = np.zeros(n_f, dtype=np.int32)
        for ti in range(n_f):
            qpos_ik[ti] = clip_qpos_to_limits(model, qpos_ik[ti])
            self_cols[ti] = int(solver.count_self_collisions(qpos_ik[ti]))
        self_collision_rate = float(np.mean(self_cols > 0)) if n_f else 0.0

        if has_free:
            adr = self.layout.free_qpos_adr
            for ti in range(1, n_f):
                if float(np.dot(qpos_ik[ti, adr + 3 : adr + 7], qpos_ik[ti - 1, adr + 3 : adr + 7])) < 0:
                    qpos_ik[ti, adr + 3 : adr + 7] *= -1.0
            root_xyz = qpos_ik[:, adr : adr + 3].copy()
            root_quat = qpos_ik[:, adr + 3 : adr + 7].copy()
        else:
            root_xyz = np.zeros((n_f, 3), dtype=float)
            root_quat = np.tile(self.neutral_root_quat, (n_f, 1))

        joint_names = [
            n
            for n in self.layout.raw
            if int(model.jnt_type[self.layout.names[n]])
            in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        ]
        angles = np.zeros((n_f, len(joint_names)), dtype=float)
        limit_hits = 0
        limit_total = 0
        for c, name in enumerate(joint_names):
            j = self.layout.names[name]
            col = qpos_ik[:, self.layout.qpos_adr[j]]
            angles[:, c] = col
            if int(model.jnt_limited[j]) == 1:
                lo, hi = self.layout.ranges[j]
                span = max(hi - lo, 1e-6)
                margin = 0.02 * span
                limit_hits += int(np.sum((col <= lo + margin) | (col >= hi - margin)))
                limit_total += int(col.size)
        limit_hit_rate = float(limit_hits / max(limit_total, 1))
        if not np.all(np.isfinite(angles)):
            angles = np.nan_to_num(angles, nan=0.0, posinf=0.0, neginf=0.0)
            self.warnings.append("检测到 NaN 关节角，已置零")
        frame_err_m = (
            ik_res.frame_errs.copy()
            if ik_res.frame_errs is not None
            else np.full(n_f, float(ik_res.mean_joint_err), dtype=float)
        )
        return RetargetResult(
            model_id=self.model_id,
            joint_names=joint_names,
            angles=angles,
            root_xyz=root_xyz,
            root_quat=root_quat,
            used=dict(self.mapping),
            warnings=list(dict.fromkeys(self.warnings)),
            ik_backend=ik_res.backend,
            mean_joint_err=float(ik_res.mean_joint_err),
            foot_skating_mm_s=foot_skating_mm_s,
            limit_hit_rate=limit_hit_rate,
            pose_backend=str(getattr(self.settings, "pose_backend", "mediapipe_heavy")),
            self_collision_rate=self_collision_rate,
            foot_contact=foot_contact,
            frame_err_m=frame_err_m,
            self_collisions=self_cols,
        )

    def _apply_foot_contact_lock(
        self,
        qpos_ik: np.ndarray,
        *,
        solver: Any,
        fps: float,
        enabled: bool = True,
        foot_contact: np.ndarray | None = None,
    ) -> float:
        """Remove tiny residual stance-foot XY drift and return honest residual skating (mm/s)."""
        import mujoco

        n = qpos_ik.shape[0]
        lbid = solver._body_ids.get("left_foot")
        rbid = solver._body_ids.get("right_foot")
        if n < 3 or (lbid is None and rbid is None):
            return 0.0
        model = self.layout.model
        d = getattr(solver, "_data", None) or mujoco.MjData(model)
        dt = 1.0 / max(fps, 1.0)

        def _measure_feet() -> tuple[np.ndarray, np.ndarray]:
            lp = np.zeros((n, 3), dtype=float)
            rp = np.zeros((n, 3), dtype=float)
            for i in range(n):
                d.qpos[:] = qpos_ik[i]
                mujoco.mj_forward(model, d)
                if lbid is not None:
                    lp[i] = d.xpos[lbid]
                if rbid is not None:
                    rp[i] = d.xpos[rbid]
            return lp, rp

        lp, rp = _measure_feet()
        if enabled and self.layout.free_qpos_adr is not None:
            adr = self.layout.free_qpos_adr
            z_base_l = float(np.percentile(lp[:, 2], 10)) if lbid is not None else 999.0
            z_base_r = float(np.percentile(rp[:, 2], 10)) if rbid is not None else 999.0
            corr_xy = np.zeros((n, 2), dtype=float)
            cum_shift = np.zeros(2, dtype=float)
            has_fc = foot_contact is not None and foot_contact.shape == (n, 2)
            for i in range(1, n):
                if has_fc:
                    l_planted = bool(lbid is not None and foot_contact[i, 0] and foot_contact[i - 1, 0])
                    r_planted = bool(rbid is not None and foot_contact[i, 1] and foot_contact[i - 1, 1])
                else:
                    lv = (lp[i, :2] - lp[i - 1, :2]) / dt if lbid is not None else np.zeros(2)
                    rv = (rp[i, :2] - rp[i - 1, :2]) / dt if rbid is not None else np.zeros(2)
                    l_planted = bool(lbid is not None and lp[i, 2] <= z_base_l + 0.035 and float(np.linalg.norm(lv)) < 0.25)
                    r_planted = bool(rbid is not None and rp[i, 2] <= z_base_r + 0.035 and float(np.linalg.norm(rv)) < 0.25)
                if l_planted and r_planted:
                    drift = 0.5 * ((lp[i, :2] - lp[i - 1, :2]) + (rp[i, :2] - rp[i - 1, :2]))
                    cum_shift -= 0.90 * drift
                elif l_planted:
                    cum_shift -= 0.95 * (lp[i, :2] - lp[i - 1, :2])
                elif r_planted:
                    cum_shift -= 0.95 * (rp[i, :2] - rp[i - 1, :2])
                else:
                    cum_shift *= 0.96
                cum_shift = np.clip(cum_shift, -0.45, 0.45)
                corr_xy[i] = cum_shift
            qpos_ik[:, adr : adr + 2] += corr_xy
            lp, rp = _measure_feet()

        # Measure residual skating speed (mm/s) of the planted (floor-level) foot
        speeds: list[float] = []
        z_floor_l = float(np.percentile(lp[:, 2], 15)) + 0.03 if lbid is not None else -1.0
        z_floor_r = float(np.percentile(rp[:, 2], 15)) + 0.03 if rbid is not None else -1.0
        for i in range(1, n):
            if lbid is not None and lp[i, 2] <= z_floor_l and lp[i - 1, 2] <= z_floor_l:
                speeds.append(float(np.linalg.norm(lp[i, :2] - lp[i - 1, :2])) / dt * 1000.0)
            if rbid is not None and rp[i, 2] <= z_floor_r and rp[i - 1, 2] <= z_floor_r:
                speeds.append(float(np.linalg.norm(rp[i, :2] - rp[i - 1, :2])) / dt * 1000.0)
        return float(np.median(speeds)) if speeds else 0.0

    # -- root trajectory ---------------------------------------------------
    def _metres_per_unit(self, track: PoseTrack) -> float:
        """Metres per normalised image unit, measured from the body itself.

        ``pose_world_landmarks`` are metric while the image landmarks are
        normalised, so the ratio of the *same* torso bone in both spaces is a
        real per-frame scale. Its median is stable for a monocular clip and lets
        the screen-space sway be converted to metres instead of pixels.
        """
        shoulder_w = (track.world[:, L_SHOULDER, :] + track.world[:, R_SHOULDER, :]) / 2.0
        hip_w = (track.world[:, L_HIP, :] + track.world[:, R_HIP, :]) / 2.0
        torso_m = np.linalg.norm(shoulder_w - hip_w, axis=1)
        shoulder_i = (track.image[:, L_SHOULDER, :2] + track.image[:, R_SHOULDER, :2]) / 2.0
        hip_i = (track.image[:, L_HIP, :2] + track.image[:, R_HIP, :2]) / 2.0
        torso_i = np.linalg.norm(shoulder_i - hip_i, axis=1)
        valid_i = np.isfinite(torso_i) & (torso_i > 1e-3) & np.isfinite(torso_m) & (torso_m > 1e-3)
        if not np.any(valid_i):
            return 2.0
        ratio = torso_m[valid_i] / torso_i[valid_i]
        ratio = ratio[np.isfinite(ratio) & (ratio > 0.1) & (ratio < 20.0)]
        return float(np.median(ratio)) if ratio.size else 2.0

    def _root_trajectory(self, track: PoseTrack, chans: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        import mujoco

        n = track.n_frames
        # Lateral / vertical motion: MediaPipe *world* landmarks are hip-centred,
        # so their hip midpoint is ~identically zero by construction and can
        # never carry translation. The image plane keeps the subject's real
        # screen motion; it is converted from normalised units to **metres**
        # with the body's own 3D scale (see _metres_per_unit).
        hip_image = (track.image[:, L_HIP, :] + track.image[:, R_HIP, :]) / 2.0
        scale_m = self._metres_per_unit(track)
        aspect = float(getattr(track, "aspect", 1.0) or 1.0)
        sway = hip_image[:, 0] - hip_image[0, 0]
        bob = hip_image[0, 1] - hip_image[:, 1]
        lateral = sway * scale_m * aspect
        vertical = bob * scale_m
        if n >= 3:
            lateral = smooth_curve(lateral[:, None], window=9).reshape(-1)
            vertical = smooth_curve(vertical[:, None], window=9).reshape(-1)
        lateral = np.clip(lateral, -1.5, 1.5)
        forward = np.zeros(n)
        if not self.settings.keep_translation:
            lateral = lateral * 0.0
            vertical = vertical * 0.0
        quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
        neutral = self.neutral_root_quat
        for i, ch in enumerate(chans):
            mat = ch.get("_torso_mat")
            if isinstance(mat, np.ndarray):
                # the model's qpos0 already carries a static orientation (several
                # URDFs face +y, i.e. a 90 deg yaw); the motion is a *delta* from
                # the neutral frame, so the recorded pose composes with it. The
                # frame carries the torso's 3D yaw, so turning hips stay turned.
                quats[i] = _quat_mul(neutral, _mat_to_quat(mat))
        xyz = np.zeros((n, 3))
        if self.layout.free_qpos_adr is not None:
            # Lateral displacement moves along the model's true left-right axis
            # (x for L7 facing +y; y for G1/X2 facing +x).
            yaw = _quat_to_yaw(self.neutral_root_quat)
            left_x = -math.sin(yaw)
            left_y = math.cos(yaw)
            fwd_x = math.cos(yaw)
            fwd_y = math.sin(yaw)
            xyz[:, 0] = lateral * left_x + forward * fwd_x
            xyz[:, 1] = lateral * left_y + forward * fwd_y
        if self.layout.free_qpos_adr is None:
            return xyz * 0.0, np.tile(neutral, (n, 1))
        # ground alignment: apply joints + root, then lift so the lowest foot
        # point sits exactly on z = 0 at every frame. The vertical bob is
        # applied *before* the alignment, so it only survives where the feet
        # actually leave the floor instead of punching through it.
        data = mujoco.MjData(self.layout.model)
        foot_ids = self.layout.ground_geoms()
        hip_height0 = self._default_root_z()
        self.neutral_zmin = self._neutral_zmin(foot_ids)
        for i in range(n):
            data.qpos[:] = self.layout.model.qpos0
            adr = self.layout.free_qpos_adr
            data.qpos[adr:adr + 3] = [xyz[i, 0], xyz[i, 1],
                                     hip_height0 + float(vertical[i])]
            data.qpos[adr + 3:adr + 7] = quats[i]
            for c, name in enumerate(self.mapping.values()):
                j = self.layout.names[name]
                data.qpos[self.layout.qpos_adr[j]] = self._frame_angle(i, c, chans[i])
            mujoco.mj_forward(self.layout.model, data)
            # ground alignment: lift by however far the lowest sole dips below
            # the floor *relative to the neutral pose*. Models whose neutral root
            # already rests on z = 0 stay put; STAR1 (neutral sole at -1.0 m)
            # gets lifted once, by exactly that amount.
            zmin = float(min(data.geom_xpos[g, 2] for g in foot_ids)) if foot_ids else 0.0
            xyz[i, 2] = hip_height0 + float(vertical[i]) + (self.neutral_zmin - zmin)
        return xyz, quats

    def _frame_angle(self, i: int, c: int, ch: dict[str, Any]) -> float:
        channel = list(self.mapping)[c]
        j = self.layout.names[self.mapping[channel]]
        lo, hi = self.layout.ranges[j]
        return clamp(float(ch.get(channel, 0.0)), lo, hi)

    def _neutral_zmin(self, foot_ids: list[int]) -> float:
        """Lowest sole point of the model's own neutral pose (may be < 0)."""
        import mujoco

        if not foot_ids:
            return 0.0
        data = mujoco.MjData(self.layout.model)
        data.qpos[:] = self.layout.model.qpos0
        mujoco.mj_forward(self.layout.model, data)
        return float(min(data.geom_xpos[g, 2] for g in foot_ids))

    def _default_root_z(self) -> float:
        """Hip height of the model's neutral pose (keeps feet on the ground)."""
        import mujoco

        data = mujoco.MjData(self.layout.model)
        data.qpos[:] = self.layout.model.qpos0
        mujoco.mj_forward(self.layout.model, data)
        if self.layout.ground_geoms():
            zmin = float(min(data.geom_xpos[g, 2] for g in self.layout.ground_geoms()))
            return float(self.layout.model.qpos0[2]) - zmin if self.layout.free_qpos_adr is not None else 0.0
        return 0.0

    # -- qpos construction ------------------------------------------------
    def build_qpos_frames(self, result: RetargetResult) -> np.ndarray:
        """Full ``qpos`` per frame: root pose + retargeted joints, clipped."""
        import mujoco

        model = self.layout.model
        out = np.tile(model.qpos0, (result.angles.shape[0], 1))
        for i in range(out.shape[0]):
            if self.layout.free_qpos_adr is not None:
                adr = self.layout.free_qpos_adr
                out[i, adr:adr + 3] = result.root_xyz[i]
                q = result.root_quat[i] / (np.linalg.norm(result.root_quat[i]) or 1.0)
                out[i, adr + 3:adr + 7] = q
            for c, name in enumerate(result.joint_names):
                j = self.layout.names[name]
                adr = self.layout.qpos_adr[j]
                lo, hi = self.layout.ranges[j]
                out[i, adr] = clamp(float(result.angles[i, c]), lo, hi)
        return out


# --------------------------------------------------------------------------
# 4. sample a physical trajectory (qpos / qvel / ctrl)
# --------------------------------------------------------------------------
@dataclass
class TrajectoryData:
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    timestamps: np.ndarray
    fps: float
    joint_names: list[str]
    joint_positions: dict[str, np.ndarray]
    root_positions: np.ndarray
    ground_clearance: np.ndarray

    @property
    def n_frames(self) -> int:
        return int(self.qpos.shape[0])

    @property
    def duration(self) -> float:
        return float(self.timestamps[-1]) if self.timestamps.size else 0.0


def compute_qvel(model: Any, qpos: np.ndarray, timestep: float) -> np.ndarray:
    """Compute exact generalized velocities of shape ``(n_steps, model.nv)`` via ``mj_differentiatePos``."""
    import mujoco

    n_steps = int(qpos.shape[0])
    nv = int(model.nv)
    qvel = np.zeros((n_steps, nv), dtype=np.float64)
    if n_steps < 2 or nv == 0:
        return qvel
    dt = max(float(timestep), 1e-6)
    dq = np.zeros(nv, dtype=np.float64)
    for k in range(n_steps - 1):
        mujoco.mj_differentiatePos(model, dq, dt, qpos[k], qpos[k + 1])
        qvel[k] = dq
    qvel[-1] = qvel[-2]
    np.nan_to_num(qvel, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return qvel


def build_trajectory(model_id: str, result: RetargetResult, layout: HumanoidLayout | None = None,
                     fps: float = 30.0) -> TrajectoryData:
    """Sample qpos at the model timestep and derive exact ``(n_steps, nv)`` qvel + ctrl."""
    import mujoco

    from studio.retarget.ik_solver import clip_qpos_to_limits, lowest_vertex_z

    layout = layout or load_humanoid_layout(model_id)
    retargeter = HumanoidRetargeter(model_id, layout)
    qpos_frames = retargeter.build_qpos_frames(result)
    model = layout.model
    timestep = float(model.opt.timestep)
    duration = float(result.angles.shape[0] - 1) / max(fps, 1e-6)
    if duration <= 0:
        duration = 1.0 / max(fps, 1e-6)
    n_steps = max(2, int(round(duration / timestep)) + 1)
    step_times = np.arange(n_steps) * timestep
    src_times = np.arange(qpos_frames.shape[0]) / max(fps, 1e-6)
    qpos = np.empty((n_steps, model.nq))
    for k in range(model.nq):
        qpos[:, k] = np.interp(step_times, src_times, qpos_frames[:, k])
    # free-joint quaternion must not be linearly interpolated: renormalise and
    # fix sign flips so the body does not tumble
    foot_geoms = layout.ground_geoms()
    probe_data = mujoco.MjData(model)
    probe_idx = np.unique(np.linspace(0, n_steps - 1, min(n_steps, 120)).round().astype(int))
    if layout.free_qpos_adr is not None:
        adr = layout.free_qpos_adr
        for k in range(1, n_steps):
            if float(np.dot(qpos[k, adr + 3:adr + 7], qpos[k - 1, adr + 3:adr + 7])) < 0:
                qpos[k, adr + 3:adr + 7] *= -1.0
        norms = np.linalg.norm(qpos[:, adr + 3:adr + 7], axis=1, keepdims=True)
        bad_q = (~np.isfinite(norms[:, 0])) | (norms[:, 0] <= 1e-9)
        if np.any(bad_q):
            qpos[bad_q, adr + 3:adr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            norms = np.linalg.norm(qpos[:, adr + 3:adr + 7], axis=1, keepdims=True)
        qpos[:, adr + 3:adr + 7] /= np.where(norms > 1e-9, norms, 1.0)
        # Foot-only ground calibration: calibrate static floor bias from stance foot geoms
        # and clamp penetration (foot_min_z >= 0) without pulling airborne/jump frames down.
        probe_foot_z = np.empty(len(probe_idx), dtype=float)
        for pi, k in enumerate(probe_idx):
            probe_data.qpos[:] = qpos[k]
            mujoco.mj_forward(model, probe_data)
            probe_foot_z[pi] = lowest_vertex_z(model, probe_data, geom_ids=foot_geoms or None)
        fc = getattr(result, "foot_contact", None)
        if fc is not None and len(fc) == qpos_frames.shape[0] and len(src_times) > 0:
            src_idx_probe = np.clip(np.searchsorted(src_times, step_times[probe_idx], side="right") - 1, 0, len(fc) - 1)
            stance_probe = (fc[src_idx_probe, 0] > 0) | (fc[src_idx_probe, 1] > 0)
            z_bias = (
                float(np.median(probe_foot_z[stance_probe]))
                if np.any(stance_probe)
                else float(np.percentile(probe_foot_z, 10))
            )
        else:
            z_bias = float(np.percentile(probe_foot_z, 10))
        if abs(z_bias) > 1e-4:
            qpos[:, adr + 2] -= z_bias
            probe_foot_z -= z_bias
        pen_dz = np.maximum(0.0, -probe_foot_z)
        if np.any(pen_dz > 0.0):
            qpos[:, adr + 2] += np.interp(np.arange(n_steps), probe_idx, pen_dz)
    for k in range(n_steps):
        qpos[k] = clip_qpos_to_limits(model, qpos[k])
    np.nan_to_num(qpos, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    qvel = compute_qvel(model, qpos, timestep)
    ctrl = np.zeros((n_steps, model.nu))
    for name, act in layout.actuator_joint.items():
        j = layout.names.get(name)
        if j is None:
            continue
        adr = layout.qpos_adr[j]
        lo_c = float(model.actuator_ctrlrange[act, 0])
        hi_c = float(model.actuator_ctrlrange[act, 1])
        ctrl[:, act] = np.clip(qpos[:, adr], lo_c, hi_c)
    # Foot-only ground clearance probe
    probe_clr = np.empty(len(probe_idx), dtype=float)
    for pi, k in enumerate(probe_idx):
        probe_data.qpos[:] = qpos[k]
        mujoco.mj_forward(model, probe_data)
        probe_clr[pi] = lowest_vertex_z(model, probe_data, geom_ids=foot_geoms or None)
    clearance = np.interp(np.arange(n_steps), probe_idx, probe_clr)
    joint_positions = {}
    for name in result.joint_names:
        j = layout.names[name]
        joint_positions[name] = qpos[:, layout.qpos_adr[j]].copy()
    root_positions = qpos[:, :3].copy() if layout.free_qpos_adr is not None else np.zeros((n_steps, 3))
    return TrajectoryData(qpos=qpos, qvel=qvel, ctrl=ctrl, timestamps=step_times, fps=1.0 / timestep,
                          joint_names=list(result.joint_names), joint_positions=joint_positions,
                          root_positions=root_positions, ground_clearance=clearance)


def retarget_video(
    video_path: Path | str,
    model_id: str = "robotera_l7",
    settings: VideoRetargetSettings | None = None,
    progress: Any = None,
) -> tuple[VideoExtraction, PoseTrack, RetargetResult, TrajectoryData]:
    """End-to-end helper: video -> extraction -> track -> joints -> trajectory."""
    settings = settings or VideoRetargetSettings()
    extraction = extract_pose_from_video(
        video_path,
        pose_backend=getattr(settings, "pose_backend", "mediapipe_heavy"),
        progress=(lambda f, msg: progress(0.08 + 0.52 * f, msg)) if progress else None,
    )
    if progress:
        progress(0.62, "清洗关键点并重采样")
    track = build_pose_track(extraction, settings)
    if progress:
        progress(0.70, f"重定向到 {model_id}")
    layout = load_humanoid_layout(model_id)
    retargeter = HumanoidRetargeter(model_id, layout=layout, settings=settings)
    result = retargeter.retarget(track)
    if progress:
        progress(0.82, "采样物理轨迹")
    traj = build_trajectory(model_id, result, layout=layout, fps=track.fps)
    return extraction, track, result, traj
