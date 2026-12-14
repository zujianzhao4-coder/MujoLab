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
        }


def _pose_module() -> Any:
    from studio.core.config import require_solutions

    return require_solutions("pose")


def extract_pose_from_video(
    video_path: Path | str,
    model_complexity: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    max_frames: int | None = None,
    progress: Any = None,
) -> VideoExtraction:
    """Run MediaPipe Pose over every frame of a local video file."""
    import cv2

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"视频不存在: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频（编解码器不支持？）: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    pose_mod = _pose_module()
    frames: list[PoseFrame] = []
    detected = 0
    idx = 0
    try:
        with pose_mod.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        ) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                t = (idx - 1) / fps
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = pose.process(rgb)
                if result.pose_landmarks and result.pose_world_landmarks:
                    world = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_world_landmarks.landmark])
                    image = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_landmarks.landmark])
                    vis = np.array([lm.visibility for lm in result.pose_landmarks.landmark])
                    frames.append(PoseFrame(t, world, image, vis, True))
                    detected += 1
                else:
                    frames.append(PoseFrame(t, np.full((33, 3), np.nan), np.full((33, 3), np.nan),
                                            np.zeros(33), False))
                if progress is not None and total:
                    progress(min(idx / total, 0.99), f"Pose 抽帧 {idx}/{total}")
                if max_frames and idx >= max_frames:
                    break
    finally:
        cap.release()
    if not frames:
        raise RuntimeError("视频没有任何帧")
    duration = (idx / fps) if fps else 0.0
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
    """Flag frames whose core torso *shape* disagrees wildly with the clip's median.

    MediaPipe's first frames can occasionally be a warm-up guess (~90 deg rotated
    skeleton). Comparing only core torso segments (hips, shoulders, left/right
    torso sides) catches warm-up flips without falsely dropping real wide-stance
    lunges or high arm swings whose limb angles legitimately exceed 25-40 deg.
    """
    segments = (
        (L_HIP, R_HIP),
        (L_SHOULDER, R_SHOULDER),
        (L_SHOULDER, L_HIP),
        (R_SHOULDER, R_HIP),
    )
    n = image.shape[0]
    ang = np.full((n, len(segments)), np.nan)
    ln = np.full((n, len(segments)), np.nan)
    for i in range(n):
        if not valid[i]:
            continue
        for k, (a, b) in enumerate(segments):
            v = image[i, b] - image[i, a]
            ang[i, k] = math.atan2(float(v[1]), float(v[0]))
            ln[i, k] = float(np.linalg.norm(v))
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
    """Interpolate, resample to ``settings.target_fps`` and smooth the track."""
    settings = settings or VideoRetargetSettings()
    frames = extraction.frames if isinstance(extraction, VideoExtraction) else extraction
    source_fps = extraction.source_fps if isinstance(extraction, VideoExtraction) else 30.0
    n = len(frames)
    times = np.array([f.t for f in frames], dtype=float)
    world = np.full((n, POSE_LANDMARK_COUNT, 3), np.nan)
    image = np.full((n, POSE_LANDMARK_COUNT, 3), np.nan)
    vis = np.zeros((n, POSE_LANDMARK_COUNT))
    for i, f in enumerate(frames):
        world[i] = f.world if f.present else np.nan
        image[i] = f.image if f.present else np.nan
        vis[i] = f.visibility if f.present else 0.0
    # validity: present frame AND enough confident landmarks (hips + shoulders)
    key_idx = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]
    valid = np.array([f.present and np.mean(vis[i, key_idx]) >= settings.min_visibility * 0.5
                      and np.isfinite(world[i, L_HIP]).all() for i, f in enumerate(frames)])
    if not valid.any():
        raise RuntimeError("视频中未检测到可用的 Pose 关键点，请使用更清晰的全身视频")
    # outlier rejection: the first frames of a clip often come back with a wildly
    # wrong skeleton (detector warm-up). Drop frames whose torso / limb lengths
    # deviate strongly from the clip median, then interpolate them like misses.
    valid = _reject_outliers(image, valid)
    world, miss_w = _interp_missing(world, valid)
    image, miss_i = _interp_missing(image, valid)
    interp = max(miss_w, miss_i)

    # resample to the target rate
    target_fps = float(settings.target_fps)
    resampled = abs(target_fps - source_fps) > 1e-3
    if resampled and n > 1:
        duration = float(times[-1])
        new_t = np.arange(0.0, duration + 1e-9, 1.0 / target_fps)
        if new_t.size < 2:
            new_t = np.array([0.0, duration if duration > 0 else 1.0 / target_fps])
        src_t = times
        w_new = np.empty((new_t.size, POSE_LANDMARK_COUNT, 3))
        i_new = np.empty_like(w_new)
        for k in range(3):
            for lm in range(POSE_LANDMARK_COUNT):
                w_new[:, lm, k] = np.interp(new_t, src_t, world[:, lm, k])
                i_new[:, lm, k] = np.interp(new_t, src_t, image[:, lm, k])
        times, world, image = new_t, w_new, i_new
    fps = target_fps if resampled else source_fps

    # smoothing: SG on angle-driving landmarks, second light pass on the root
    win = int(settings.smooth_window)
    if win and world.shape[0] >= 5:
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
    track = PoseTrack(t=times, world=world, image=image, source_fps=source_fps, fps=fps,
                      settings=settings, resampled=resampled, interpolated=interp,
                      smooth_window=win if world.shape[0] >= 5 else 0, aspect=aspect)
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "joints": self.joint_names,
            "frames": int(self.angles.shape[0]),
            "mapping": self.used,
            "warnings": self.warnings,
            "ik_backend": self.ik_backend,
            "mean_joint_err": round(float(self.mean_joint_err), 5),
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

    def _retarget_ik(self, track: PoseTrack) -> RetargetResult:
        import mujoco

        from studio.retarget.ik_solver import (
            DifferentialIKSolver,
            IKConfig,
            clip_qpos_to_limits,
            ground_align_qpos,
        )
        from studio.retarget.smplx_importer import _robot_heading_matrix

        model = self.layout.model
        has_free = self.layout.free_qpos_adr is not None
        solver = DifferentialIKSolver(
            model,
            IKConfig(
                backend=self.settings.ik_backend,
                dt=1.0 / max(float(track.fps), 1.0),
                ground_align=has_free,
                max_iters=max(4, int(self.settings.ik_max_iters)),
                posture_cost=0.05,
            ),
        )
        if not solver._body_ids:
            return self._retarget_analytical(track)

        R_head, parts0 = _robot_heading_matrix(model, solver)
        left_ax = R_head[:, 1]
        up_ax = R_head[:, 2]
        pelvis0_r = parts0.get("pelvis", np.array([0.0, 0.0, 0.85]))
        lhip_r = parts0.get("left_hip", pelvis0_r)
        rhip_r = parts0.get("right_hip", pelvis0_r)
        lfoot_r = parts0.get("left_foot", np.array([0.0, 0.1, 0.05]))
        rfoot_r = parts0.get("right_foot", np.array([0.0, -0.1, 0.05]))
        torso_r = parts0.get("torso", pelvis0_r + np.array([0.0, 0.0, 0.35]))

        # MediaPipe world (x_left, y_down, z_back) -> MuJoCo canonical (x_fwd, y_left, z_up)
        m_mp_to_mj = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
        pts_mj = track.world @ m_mp_to_mj.T
        hip_mj = (pts_mj[:, L_HIP, :] + pts_mj[:, R_HIP, :]) / 2.0
        pts_rel = pts_mj - hip_mj[:, None, :]
        sh_rel_all = 0.5 * (pts_rel[:, L_SHOULDER, :] + pts_rel[:, R_SHOULDER, :])

        # Segment-wise anatomical scaling so robot limbs track proportional human excursions
        r_leg = 0.5 * (
            float(np.linalg.norm(lhip_r - lfoot_r)) + float(np.linalg.norm(rhip_r - rfoot_r))
        )
        h_leg = 0.5 * (
            float(np.linalg.norm(pts_rel[0, L_HIP] - pts_rel[0, L_ANKLE]))
            + float(np.linalg.norm(pts_rel[0, R_HIP] - pts_rel[0, R_ANKLE]))
        )
        leg_scale = clamp(r_leg / max(h_leg, 0.3), 0.45, 1.5)

        r_torso = float(np.linalg.norm(torso_r - pelvis0_r))
        h_torso = float(np.linalg.norm(sh_rel_all[0]))
        torso_scale = clamp(r_torso / max(h_torso, 0.2), 0.45, 1.5)

        lelbow_r = parts0.get("left_elbow")
        relbow_r = parts0.get("right_elbow")
        lwrist_r = parts0.get("left_wrist")
        rwrist_r = parts0.get("right_wrist")
        if (
            lelbow_r is not None
            and relbow_r is not None
            and lwrist_r is not None
            and rwrist_r is not None
            and float(np.linalg.norm(lwrist_r - lelbow_r)) > 0.05
        ):
            r_fore = 0.5 * (
                float(np.linalg.norm(lwrist_r - lelbow_r))
                + float(np.linalg.norm(rwrist_r - relbow_r))
            )
            h_fore = 0.5 * (
                float(np.linalg.norm(pts_rel[0, L_WRIST] - pts_rel[0, L_ELBOW]))
                + float(np.linalg.norm(pts_rel[0, R_WRIST] - pts_rel[0, R_ELBOW]))
            )
            arm_scale = clamp(r_fore / max(h_fore, 0.12), 0.55, 1.35)
        else:
            arm_scale = leg_scale

        # Aspect-corrected lateral & vertical root translation from image hip midpoint
        hip_image = (track.image[:, L_HIP, :] + track.image[:, R_HIP, :]) / 2.0
        scale_m = self._metres_per_unit(track)
        aspect = float(getattr(track, "aspect", 1.0) or 1.0)
        sway = (hip_image[:, 0] - hip_image[0, 0]) * scale_m * aspect
        bob = (hip_image[0, 1] - hip_image[:, 1]) * scale_m
        if track.n_frames >= 5:
            win = min(int(self.settings.smooth_window or 7), 9)
            sway = smooth_curve(sway[:, None], window=win, poly=min(self.settings.smooth_poly, 3)).reshape(-1)
            bob = smooth_curve(bob[:, None], window=win, poly=min(self.settings.smooth_poly, 3)).reshape(-1)
        sway = np.clip(sway, -1.5, 1.5)
        if not self.settings.keep_translation or not has_free:
            sway = sway * 0.0
            bob = bob * 0.0

        d0 = mujoco.MjData(model)
        d0.qpos[:] = model.qpos0
        mujoco.mj_forward(model, d0)
        pelvis_bid = solver._body_ids.get("pelvis")
        pelvis_rot0 = d0.xmat[pelvis_bid].reshape(3, 3).copy() if pelvis_bid is not None else np.eye(3)

        idx_map = {
            "head": NOSE,
            "left_knee": L_KNEE,
            "right_knee": R_KNEE,
            "left_foot": L_ANKLE,
            "right_foot": R_ANKLE,
            "left_elbow": L_ELBOW,
            "right_elbow": R_ELBOW,
            "left_wrist": L_WRIST,
            "right_wrist": R_WRIST,
        }
        scales = {
            "torso": torso_scale,
            "head": torso_scale,
            "left_knee": leg_scale,
            "right_knee": leg_scale,
            "left_foot": leg_scale,
            "right_foot": leg_scale,
            "left_elbow": arm_scale,
            "right_elbow": arm_scale,
            "left_wrist": arm_scale,
            "right_wrist": arm_scale,
        }

        def get_rel(ti: int, key: str) -> np.ndarray:
            if key == "torso":
                return sh_rel_all[ti]
            return pts_rel[ti, idx_map[key]]

        n_base = min(track.n_frames, 5)
        rel0_map = {k: np.median([get_rel(ti, k) for ti in range(n_base)], axis=0) for k in scales}

        def make_torso_rot(up_v: np.ndarray, lat_v: np.ndarray) -> np.ndarray:
            u = up_v / max(float(np.linalg.norm(up_v)), 1e-6)
            lat_p = lat_v - float(np.dot(lat_v, u)) * u
            ln = float(np.linalg.norm(lat_p))
            lat_p = lat_p / ln if ln > 1e-6 else np.array([0.0, 1.0, 0.0])
            # Bound monocular yaw noise while preserving genuine torso roll/pitch
            yaw = clamp(math.atan2(-float(lat_p[0]), max(abs(float(lat_p[1])), 1e-6)), -0.35, 0.35)
            lat_b = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=float)
            lat_b -= float(np.dot(lat_b, u)) * u
            lb = float(np.linalg.norm(lat_b))
            lat_p = lat_b / lb if lb > 1e-6 else np.array([0.0, 1.0, 0.0])
            fwd = np.cross(lat_p, u)
            fn = float(np.linalg.norm(fwd))
            fwd = fwd / fn if fn > 1e-6 else np.array([1.0, 0.0, 0.0])
            return np.column_stack([fwd, lat_p, u])

        lat0 = np.median(
            [pts_rel[ti, L_SHOULDER] - pts_rel[ti, R_SHOULDER] for ti in range(n_base)], axis=0
        )
        up0 = np.median([sh_rel_all[ti] for ti in range(n_base)], axis=0)
        r0_hum = make_torso_rot(up0, lat0)

        frame_targets: list[dict[str, np.ndarray]] = []
        for ti in range(track.n_frames):
            targets: dict[str, np.ndarray] = {}
            pelvis_pos = pelvis0_r + sway[ti] * left_ax + bob[ti] * up_ax if has_free else pelvis0_r.copy()
            r_hum = make_torso_rot(sh_rel_all[ti], pts_rel[ti, L_SHOULDER] - pts_rel[ti, R_SHOULDER])
            delta_rot = r_hum @ r0_hum.T
            rot_target = R_head @ delta_rot @ R_head.T @ pelvis_rot0
            se3 = np.eye(4, dtype=float)
            se3[:3, :3] = rot_target
            se3[:3, 3] = pelvis_pos
            targets["pelvis"] = se3
            for key, sc in scales.items():
                if key not in solver._body_ids:
                    continue
                delta = R_head @ (get_rel(ti, key) - rel0_map[key]) * sc
                targets[key] = pelvis_pos + (parts0[key] - pelvis0_r) + delta
            frame_targets.append(targets)

        ik_res = solver.solve_track(model.qpos0, frame_targets)
        qpos_ik = ik_res.qpos.copy()

        # Mild temporal smoothing (window=5, poly=2) preserves crisp snap stops while removing IK jitter
        if track.n_frames >= 5:
            if has_free:
                adr = self.layout.free_qpos_adr
                qpos_ik[:, adr : adr + 2] = smooth_curve(
                    qpos_ik[:, adr : adr + 2], window=5, poly=2
                )
            for name in self.layout.raw:
                j = self.layout.names[name]
                if int(model.jnt_type[j]) in (
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE),
                ):
                    qadr = self.layout.qpos_adr[j]
                    qpos_ik[:, qadr : qadr + 1] = smooth_curve(
                        qpos_ik[:, qadr : qadr + 1], window=5, poly=2
                    )

        for ti in range(track.n_frames):
            q_row = clip_qpos_to_limits(model, qpos_ik[ti])
            if has_free:
                q_row = ground_align_qpos(model, q_row, neutral_z_offset=0.0)
            qpos_ik[ti] = clip_qpos_to_limits(model, q_row)

        if has_free:
            adr = self.layout.free_qpos_adr
            for ti in range(1, track.n_frames):
                if float(np.dot(qpos_ik[ti, adr + 3 : adr + 7], qpos_ik[ti - 1, adr + 3 : adr + 7])) < 0:
                    qpos_ik[ti, adr + 3 : adr + 7] *= -1.0
            root_xyz = qpos_ik[:, adr : adr + 3].copy()
            root_quat = qpos_ik[:, adr + 3 : adr + 7].copy()
        else:
            root_xyz = np.zeros((track.n_frames, 3), dtype=float)
            root_quat = np.tile(self.neutral_root_quat, (track.n_frames, 1))

        joint_names = [
            n
            for n in self.layout.raw
            if int(model.jnt_type[self.layout.names[n]])
            in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        ]
        angles = np.zeros((track.n_frames, len(joint_names)), dtype=float)
        for c, name in enumerate(joint_names):
            angles[:, c] = qpos_ik[:, self.layout.qpos_adr[self.layout.names[name]]]
        if not np.all(np.isfinite(angles)):
            angles = np.nan_to_num(angles, nan=0.0, posinf=0.0, neginf=0.0)
            self.warnings.append("检测到 NaN 关节角，已置零")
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
        )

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
        ratio = torso_m / np.maximum(torso_i, 1e-6)
        finite = ratio[np.isfinite(ratio) & (ratio > 1e-4)]
        return float(np.median(finite)) if finite.size else 2.0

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


def build_trajectory(model_id: str, result: RetargetResult, layout: HumanoidLayout | None = None,
                     fps: float = 30.0) -> TrajectoryData:
    """Sample qpos at the model timestep and derive qvel + ctrl."""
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
    if layout.free_qpos_adr is not None:
        adr = layout.free_qpos_adr
        for k in range(1, n_steps):
            if float(np.dot(qpos[k, adr + 3:adr + 7], qpos[k - 1, adr + 3:adr + 7])) < 0:
                qpos[k, adr + 3:adr + 7] *= -1.0
        norms = np.linalg.norm(qpos[:, adr + 3:adr + 7], axis=1, keepdims=True)
        qpos[:, adr + 3:adr + 7] /= np.where(norms > 1e-9, norms, 1.0)
        # Re-ground using exact mesh/geom lowest vertex z across sampled keyframes
        probe_idx = np.unique(np.linspace(0, n_steps - 1, min(n_steps, 120)).round().astype(int))
        probe_dz = np.empty(len(probe_idx), dtype=float)
        probe_data = mujoco.MjData(model)
        for pi, k in enumerate(probe_idx):
            probe_data.qpos[:] = qpos[k]
            mujoco.mj_forward(model, probe_data)
            probe_dz[pi] = -lowest_vertex_z(model, probe_data)
        qpos[:, adr + 2] += np.interp(np.arange(n_steps), probe_idx, probe_dz)
    for k in range(n_steps):
        qpos[k] = clip_qpos_to_limits(model, qpos[k])
    qvel = np.gradient(qpos, timestep, axis=0) if n_steps > 1 else np.zeros_like(qpos)
    if layout.free_qpos_adr is not None:
        adr = layout.free_qpos_adr
        qvel[:, adr + 3:adr + 7] = 0.0
    ctrl = np.zeros((n_steps, model.nu))
    for name, act in layout.actuator_joint.items():
        j = layout.names.get(name)
        if j is None:
            continue
        adr = layout.qpos_adr[j]
        lo_c = float(model.actuator_ctrlrange[act, 0])
        hi_c = float(model.actuator_ctrlrange[act, 1])
        ctrl[:, act] = np.clip(qpos[:, adr], lo_c, hi_c)
    # ground clearance probe
    data = mujoco.MjData(model)
    probe_idx = np.unique(np.linspace(0, n_steps - 1, min(n_steps, 120)).round().astype(int))
    probe_clr = np.empty(len(probe_idx), dtype=float)
    for pi, k in enumerate(probe_idx):
        data.qpos[:] = qpos[k]
        mujoco.mj_forward(model, data)
        probe_clr[pi] = lowest_vertex_z(model, data)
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
