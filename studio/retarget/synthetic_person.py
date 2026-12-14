"""Render a synthetic human that MediaPipe Pose reliably sees.

Real photos of people are not available to this project, so the demo clip is a
drawn person. MediaPipe's pose detector keys on a *photographic-looking body*:
filled torso / head / limbs with shading and a clear silhouette. Flat
stick figures detect poorly, so this module draws a proper anthropomorphic
figure (head, neck, shaded torso, jointed arms and legs, shoes) with smooth
anti-aliased outlines and soft background gradient.

The animation is a large-amplitude lateral sidestep with arm swing: the body
translates left/right, the weight-bearing leg straightens while the other bends,
arms counter-swing. Detected landmark coverage is measured with the real
MediaPipe model after rendering (:func:`measure_detection`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FRAME_W, FRAME_H = 640, 640
GROUND_Y = 0.90  # normalised floor line


@dataclass
class BodyPose2D:
    """Normalised 2D skeleton of the drawn person (MediaPipe landmark order).

    ``points[i]`` follows the MediaPipe Pose indices exactly: 0 nose, 2/5 eyes,
    11/12 shoulders, 13/14 elbows, 15/16 wrists, 17..22 hand landmarks,
    23/24 hips, 25/26 knees, 27/28 ankles, 29/30 heels, 31/32 toe tips.

    (The previous revision wrote the shoulders into indices 5/6 -- MediaPipe's
    *eyes* -- and the hands into 17../18.., so the extracted pose had no
    shoulder line at all and the retargeted arms barely moved.)
    """

    points: np.ndarray  # (33, 2) with y down


#: segment lengths in frame-normalised units (~0.72 of the frame is the body)
THIGH_LEN = 0.150
SHIN_LEN = 0.140
UPPER_ARM = 0.120
FOREARM = 0.115
TORSO_LEN = 0.205


def body_pose(t: float, phase_scale: float = 1.0) -> BodyPose2D:
    """Large-amplitude lateral sidestep with deep knee bends and big arm swing.

    Everything is built from segment *lengths* and joint angles (never from
    independent offsets), so the silhouette stays a plausible human at every
    phase -- which is what MediaPipe Pose keys on -- while the motion itself is
    deliberately exaggerated:

    * the body centre travels ``+-0.16`` of the frame width;
    * the support leg keeps a knee flexion of at least 0.55 rad, the stepping
      leg lifts its knee (flexion up to 1.10 rad) and swings outward;
    * both arms swing with ~0.7 rad abduction change and bend at the elbow so
      the hands cross the body midline;
    * the torso leans away from the sway and the pelvis rotates with it.
    """
    w = 2.0 * math.pi * 0.5 * phase_scale
    sway = math.sin(w * t)                        # +1 = weight on the right foot
    left_lift = 0.5 * (1.0 + sway)                # left leg steps while sway > 0
    right_lift = 1.0 - left_lift

    # --- legs: angles in radians from vertical (positive = towards +x) ------
    def legs(side: float, lift: float) -> tuple[float, float, float, float]:
        """(thigh angle, knee flexion, shin angle, hip->ankle drop)."""
        thigh_angle = side * (0.08 + 1.12 * lift)
        knee_flex = 0.70 + 0.95 * lift
        # the shin folds back towards the body midline: in a frontal drawing
        # that is exactly what makes the knee's included angle readable
        shin_angle = thigh_angle - side * knee_flex * 0.85
        drop = THIGH_LEN * math.cos(thigh_angle) + SHIN_LEN * math.cos(shin_angle)
        return thigh_angle, knee_flex, shin_angle, drop

    left_thigh, left_flex, left_shin, left_drop = legs(-1.0, left_lift)
    right_thigh, right_flex, right_shin, right_drop = legs(1.0, right_lift)
    # the *support* leg (the straighter one, i.e. the larger hip->ankle drop)
    # decides the pelvis height so its ankle sits on the floor; the stepping leg
    # then visibly lifts off it instead of sliding along it
    hip_y = GROUND_Y - 0.022 - max(left_drop, right_drop)
    hip_x = 0.5 + 0.16 * sway
    shoulder_y = hip_y - TORSO_LEN
    shoulder_x = hip_x - 0.055 * sway             # torso leans away from the sway
    neck_y = shoulder_y - 0.030
    head_y = neck_y - 0.050
    head_x = shoulder_x + 0.030 * sway
    pts = np.zeros((33, 2))

    def put(i: int, x: float, y: float) -> None:
        pts[i] = (x, y)

    # --- head & face -------------------------------------------------------
    put(0, head_x, head_y + 0.010)                # nose
    put(1, head_x - 0.012, head_y - 0.008)        # left eye inner
    put(2, head_x - 0.019, head_y - 0.009)        # left eye
    put(3, head_x - 0.026, head_y - 0.008)        # left eye outer
    put(4, head_x + 0.012, head_y - 0.008)        # right eye inner
    put(5, head_x + 0.019, head_y - 0.009)        # right eye
    put(6, head_x + 0.026, head_y - 0.008)        # right eye outer
    put(7, head_x - 0.040, head_y + 0.004)        # left ear
    put(8, head_x + 0.040, head_y + 0.004)        # right ear
    put(9, head_x - 0.008, head_y + 0.022)        # mouth left
    put(10, head_x + 0.008, head_y + 0.022)       # mouth right
    # --- shoulders ---------------------------------------------------------
    put(11, shoulder_x - 0.068, shoulder_y)       # left shoulder
    put(12, shoulder_x + 0.068, shoulder_y)       # right shoulder
    # --- arms --------------------------------------------------------------
    for side, sh_i, el_i, wr_i, hand_i in (
        (-1.0, 11, 13, 15, (17, 19, 21)),         # left pinky / index / thumb
        (1.0, 12, 14, 16, (18, 20, 22)),          # right pinky / index / thumb
    ):
        lift = left_lift if side < 0 else right_lift
        abduct = 0.28 + 0.75 * lift               # arm raises with its own leg
        bend = 0.45 + 1.10 * lift                 # elbow flexion, hands cross in
        sx, sy = pts[sh_i]
        ua = side * abduct
        ex = sx + UPPER_ARM * math.sin(ua)
        ey = sy + UPPER_ARM * math.cos(ua)
        fa = side * (abduct - bend)               # forearm swings back inwards
        wx = ex + FOREARM * math.sin(fa)
        wy = ey + FOREARM * math.cos(fa)
        put(el_i, ex, ey)
        put(wr_i, wx, wy)
        for k, idx in enumerate(hand_i):
            put(idx, wx + side * (0.006 + 0.004 * k), wy + 0.018 + 0.006 * k)
    # --- hips --------------------------------------------------------------
    put(23, hip_x - 0.052 - 0.010 * sway, hip_y)  # left hip
    put(24, hip_x + 0.052 - 0.010 * sway, hip_y)  # right hip
    # --- legs: hip -> knee -> ankle -> heel / toe --------------------------
    for side, hip_i, knee_i, ankle_i, heel_i, toe_i, thigh_angle, shin_angle in (
        (-1.0, 23, 25, 27, 29, 31, left_thigh, left_shin),
        (1.0, 24, 26, 28, 30, 32, right_thigh, right_shin),
    ):
        hx, hy = pts[hip_i]
        knee_x = hx + THIGH_LEN * math.sin(thigh_angle)
        knee_y = hy + THIGH_LEN * math.cos(thigh_angle)
        ankle_x = knee_x + SHIN_LEN * math.sin(shin_angle)
        ankle_y = min(knee_y + SHIN_LEN * math.cos(shin_angle), GROUND_Y - 0.018)
        put(knee_i, knee_x, knee_y)
        put(ankle_i, ankle_x, ankle_y)
        put(heel_i, ankle_x - side * 0.024, min(ankle_y + 0.012, GROUND_Y - 0.004))
        put(toe_i, ankle_x + side * 0.028, min(ankle_y + 0.014, GROUND_Y - 0.002))
    pts[:, 0] = np.clip(pts[:, 0], 0.04, 0.96)
    pts[:, 1] = np.clip(pts[:, 1], 0.04, 0.96)
    return BodyPose2D(points=pts)


def _limb(canvas: np.ndarray, p0: np.ndarray, p1: np.ndarray, w0: float, w1: float,
          color: tuple[int, int, int], shade: float = 0.18) -> None:
    """Draw a tapered limb segment with a soft shading line."""
    import cv2

    h, w = canvas.shape[:2]
    a = (int(p0[0] * w), int(p0[1] * h))
    b = (int(p1[0] * w), int(p1[1] * h))
    thick = max(2, int(((w0 + w1) * 0.5) * w))
    cv2.line(canvas, a, b, color, thick, cv2.LINE_AA)
    cv2.circle(canvas, a, max(2, int(w0 * w * 0.5)), color, -1, cv2.LINE_AA)
    cv2.circle(canvas, b, max(2, int(w1 * w * 0.5)), color, -1, cv2.LINE_AA)
    # shading: an offset darker line gives the limb volume
    shade_color = tuple(int(c * (1.0 - shade)) for c in color)
    offset = max(1, thick // 4)
    cv2.line(canvas, (a[0] + offset, a[1]), (b[0] + offset, b[1]), shade_color,
             max(1, thick // 3), cv2.LINE_AA)


def draw_person(canvas: np.ndarray, pose: BodyPose2D) -> np.ndarray:
    """Paint the anthropomorphic figure for one pose (MediaPipe indices)."""
    import cv2

    h, w = canvas.shape[:2]
    p = pose.points
    skin = (156, 187, 222)       # BGR: warm skin tone
    shirt = (150, 96, 62)        # blue shirt
    pants = (78, 68, 60)         # dark trousers
    shoe = (52, 52, 60)

    def px(i: int) -> tuple[int, int]:
        return int(p[i][0] * w), int(p[i][1] * h)

    # legs first (behind the torso)
    for hip, knee, ankle, heel, toe in ((23, 25, 27, 29, 31), (24, 26, 28, 30, 32)):
        _limb(canvas, p[hip], p[knee], 0.034, 0.027, pants)
        _limb(canvas, p[knee], p[ankle], 0.026, 0.019, pants)
        a, b = px(heel), px(toe)
        cv2.ellipse(canvas, ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2 + int(0.006 * h)),
                    (max(6, int(0.032 * w)), max(4, int(0.013 * h))), 0, 0, 360, shoe, -1, cv2.LINE_AA)
    # torso: filled quad hips -> shoulders (MediaPipe 11/12 are the shoulders;
    # the old code used 5/6, which are the *eyes*)
    torso = np.array([p[23], p[24], p[12], p[11]], dtype=np.float64)
    torso_pts = np.stack([(torso[:, 0] * w).astype(np.int32), (torso[:, 1] * h).astype(np.int32)], axis=1)
    cv2.fillPoly(canvas, [torso_pts], shirt, cv2.LINE_AA)
    cv2.polylines(canvas, [torso_pts], True, tuple(int(c * 0.78) for c in shirt), 2, cv2.LINE_AA)
    # chest highlight + belly curve give the torso volume
    chest = ((px(11)[0] + px(12)[0]) // 2, (px(11)[1] + px(23)[1]) // 2)
    cv2.ellipse(canvas, chest, (int(0.042 * w), int(0.070 * h)), 0, 0, 360,
                tuple(int(c * 1.12) for c in shirt), -1, cv2.LINE_AA)
    cv2.line(canvas, px(11), px(23), tuple(int(c * 0.8) for c in shirt), 3, cv2.LINE_AA)
    cv2.line(canvas, px(12), px(24), tuple(int(c * 0.8) for c in shirt), 3, cv2.LINE_AA)
    # arms in front of the torso
    for sh, el, wr in ((11, 13, 15), (12, 14, 16)):
        _limb(canvas, p[sh], p[el], 0.030, 0.023, shirt)
        _limb(canvas, p[el], p[wr], 0.022, 0.016, skin)
        cv2.circle(canvas, px(wr), max(3, int(0.015 * w)), skin, -1, cv2.LINE_AA)
    # neck + head
    neck = ((px(11)[0] + px(12)[0]) // 2, px(11)[1])
    head_c = (neck[0], int(p[0][1] * h - 0.028 * h))
    cv2.line(canvas, neck, (head_c[0], head_c[1] + int(0.03 * h)), skin, max(3, int(0.024 * w)), cv2.LINE_AA)
    cv2.circle(canvas, head_c, int(0.050 * w), skin, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (head_c[0], head_c[1] - int(0.014 * h)), (int(0.050 * w), int(0.040 * h)),
                0, 180, 360, (70, 60, 55), -1, cv2.LINE_AA)
    eye_dx = int(0.016 * w)
    cv2.circle(canvas, (head_c[0] - eye_dx, head_c[1] - int(0.004 * h)), max(1, int(0.004 * w)), (40, 40, 45), -1)
    cv2.circle(canvas, (head_c[0] + eye_dx, head_c[1] - int(0.004 * h)), max(1, int(0.004 * w)), (40, 40, 45), -1)
    cv2.line(canvas, (head_c[0], head_c[1]), (head_c[0], head_c[1] + int(0.014 * h)),
             tuple(int(c * 0.85) for c in skin), max(1, int(0.004 * w)), cv2.LINE_AA)
    return canvas


def background(seed: int = 7) -> np.ndarray:
    """Static studio-like background the pose model can separate the body from."""
    import cv2

    h, w = FRAME_H, FRAME_W
    top = np.array([196, 190, 178], dtype=np.float32)
    bottom = np.array([118, 116, 110], dtype=np.float32)
    grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    img = (top[None, None, :] * (1 - grad) + bottom[None, None, :] * grad).astype(np.float32)
    img = np.broadcast_to(img, (h, w, 3)).astype(np.uint8).copy()
    cv2.line(img, (0, int(GROUND_Y * h)), (w, int(GROUND_Y * h)), (96, 94, 90), 3, cv2.LINE_AA)
    cv2.rectangle(img, (0, int(GROUND_Y * h) + 3), (w, h), (86, 84, 80), -1)
    return img


def render_frames(duration: float = 6.0, fps: float = 30.0) -> list[np.ndarray]:
    base = background()
    out = []
    for i in range(int(duration * fps)):
        frame = base.copy()
        draw_person(frame, body_pose(i / fps))
        out.append(frame)
    return out


def write_video(path: Path | str, duration: float = 6.0, fps: float = 30.0) -> Path:
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (FRAME_W, FRAME_H))
    for frame in render_frames(duration, fps):
        writer.write(frame)
    writer.release()
    return path


def measure_detection(video_path: Path | str, max_frames: int = 400) -> dict[str, Any]:
    """Run the real MediaPipe Pose model over the clip and report coverage."""
    import cv2

    from studio.core.config import require_solutions

    pose_mod = require_solutions("pose")
    cap = cv2.VideoCapture(str(video_path))
    total = detected = 0
    vis_sum = 0.0
    points_found = 0
    try:
        with pose_mod.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            while total < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                total += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)
                if result.pose_landmarks:
                    detected += 1
                    vis = np.array([lm.visibility for lm in result.pose_landmarks.landmark])
                    vis_sum += float(vis.mean())
                    points_found += int((vis >= 0.5).sum())
    finally:
        cap.release()
    return {
        "frames": total,
        "detected_frames": detected,
        "detection_rate": detected / max(total, 1),
        "mean_visibility": vis_sum / max(detected, 1),
        "avg_points_visible": points_found / max(detected, 1),
    }


if __name__ == "__main__":  # pragma: no cover - manual preview
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sidestep_demo.mp4")
    write_video(target)
    print(measure_detection(target))
