"""Pluggable 3D human pose estimation backends for video-to-motion retargeting.

Supports:
* ``mediapipe_heavy`` (default): MediaPipe BlazePose Heavy (``model_complexity=2``)
  with 33-point metric world landmarks + image coordinates + visibility scores.
* ``mediapipe_fast``: MediaPipe BlazePose Full (``model_complexity=1``) for rapid preview.
* ``rtmw3d``: OpenMMLab ``rtmlib`` RTMW3D ONNX 133-point whole-body 3D estimator
  (maps COCO-WholeBody 3D keypoints into the canonical 33-point layout with
  optional graceful fallback to ``mediapipe_heavy`` when offline/unavailable).

Also renders an annotated 6-frame ``skeleton_strip.png`` overlaid directly on the
source video so researchers can visually audit pose tracking fidelity before
running downstream IK or RL training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

POSE_BACKENDS: dict[str, dict[str, Any]] = {
    "mediapipe_heavy": {
        "id": "mediapipe_heavy",
        "label": "MediaPipe BlazePose Heavy (推荐 · 33点 3D)",
        "description": "高精度本地 3D 骨架提取（model_complexity=2），Apple Silicon 离线即用",
    },
    "rtmw3d": {
        "id": "rtmw3d",
        "label": "RTMW3D ONNX Whole-Body (SOTA · 133点 3D)",
        "description": "基于 OpenMMLab rtmlib + ONNX Runtime 的全身+手部 3D 识别（无权重时自动回退 Heavy）",
    },
    "mediapipe_fast": {
        "id": "mediapipe_fast",
        "label": "MediaPipe BlazePose Full (极速 · 33点)",
        "description": "轻量快速预览模式（model_complexity=1）",
    },
}

# Skeleton edges for diagnostic overlay on video frames (MediaPipe 33-landmark indices)
_POSE_EDGES: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    # Torso (teal)
    (11, 12, (200, 210, 40)),
    (11, 23, (200, 210, 40)),
    (12, 24, (200, 210, 40)),
    (23, 24, (200, 210, 40)),
    # Left arm (amber/gold BGR)
    (11, 13, (60, 185, 250)),
    (13, 15, (60, 185, 250)),
    (15, 19, (60, 185, 250)),
    # Right arm (cyan/blue BGR)
    (12, 14, (245, 175, 50)),
    (14, 16, (245, 175, 50)),
    (16, 20, (245, 175, 50)),
    # Left leg (emerald BGR)
    (23, 25, (110, 220, 95)),
    (25, 27, (110, 220, 95)),
    (27, 29, (110, 220, 95)),
    (27, 31, (110, 220, 95)),
    # Right leg (coral BGR)
    (24, 26, (95, 115, 245)),
    (26, 28, (95, 115, 245)),
    (28, 30, (95, 115, 245)),
    (28, 32, (95, 115, 245)),
)

# Plain [a, b] skeleton connectivity for 2D Sync Scrubber overlays
POSE_EDGES_2D: tuple[tuple[int, int], ...] = tuple((a, b) for a, b, _ in _POSE_EDGES)

# Canonical MediaPipe 33-landmark names
LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

# COCO-17/133 index -> MediaPipe 33 index mapping for RTMW3D bridge
_COCO_TO_MP33: tuple[tuple[int, int], ...] = (
    (0, 0),    # nose
    (1, 2),    # left_eye
    (2, 5),    # right_eye
    (3, 7),    # left_ear
    (4, 8),    # right_ear
    (5, 11),   # left_shoulder
    (6, 12),   # right_shoulder
    (7, 13),   # left_elbow
    (8, 14),   # right_elbow
    (9, 15),   # left_wrist
    (10, 16),  # right_wrist
    (11, 23),  # left_hip
    (12, 24),  # right_hip
    (13, 25),  # left_knee
    (14, 26),  # right_knee
    (15, 27),  # left_ankle
    (16, 28),  # right_ankle
    (17, 31),  # left_big_toe -> left_foot_index
    (19, 29),  # left_heel
    (20, 32),  # right_big_toe -> right_foot_index
    (22, 30),  # right_heel
)


def available_pose_backends() -> list[dict[str, Any]]:
    """Return metadata & availability of all pose estimation backends."""
    has_rtmlib = False
    try:
        import rtmlib  # noqa: F401

        has_rtmlib = True
    except Exception:
        has_rtmlib = False
    out = []
    for key, info in POSE_BACKENDS.items():
        item = dict(info)
        item["available"] = True if key != "rtmw3d" else has_rtmlib
        out.append(item)
    return out


def draw_pose_overlay(
    bgr: np.ndarray,
    image_landmarks: np.ndarray,
    visibility: np.ndarray,
    *,
    frame_idx: int = 0,
    timestamp: float = 0.0,
    backend_label: str = "MediaPipe Heavy",
) -> np.ndarray:
    """Draw a high-contrast scientific skeleton & confidence overlay on a video frame."""
    import cv2

    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    if image_landmarks is not None and np.isfinite(image_landmarks[:29, :2]).any():
        pts = np.zeros((33, 2), dtype=int)
        valid = np.zeros(33, dtype=bool)
        for i in range(min(33, len(image_landmarks))):
            x, y = float(image_landmarks[i, 0]), float(image_landmarks[i, 1])
            vis = float(visibility[i]) if i < len(visibility) else 1.0
            if np.isfinite(x) and np.isfinite(y) and vis > 0.2:
                pts[i] = (int(round(x * w)), int(round(y * h)))
                valid[i] = True
        thick = max(2, int(round(min(w, h) / 220)))
        for a, b, color in _POSE_EDGES:
            if valid[a] and valid[b]:
                cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), color, thick, cv2.LINE_AA)
        for i in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32):
            if valid[i]:
                vis = float(visibility[i]) if i < len(visibility) else 1.0
                col = (90, 230, 130) if vis >= 0.7 else (40, 190, 250)
                cv2.circle(canvas, tuple(pts[i]), thick + 2, (16, 18, 24), -1, cv2.LINE_AA)
                cv2.circle(canvas, tuple(pts[i]), thick + 1, col, -1, cv2.LINE_AA)

    # Clean dark header pill
    bar_h = max(24, int(h * 0.075))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (14, 17, 22), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
    mean_conf = float(np.nanmean(visibility[[11, 12, 23, 24, 25, 26, 27, 28]])) if visibility is not None else 0.0
    label = f"#{frame_idx:03d}  t={timestamp:.2f}s  conf={mean_conf*100:.0f}%  {backend_label}"
    font_scale = max(0.36, min(0.55, w / 680.0))
    cv2.putText(canvas, label, (8, int(bar_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (235, 240, 245), 1, cv2.LINE_AA)
    return canvas


def build_skeleton_strip(
    annotated_frames: list[np.ndarray],
    *,
    tile_width: int = 280,
    tile_height: int = 340,
) -> np.ndarray | None:
    """Compose up to 6 annotated source video frames into a horizontal diagnostic strip (RGB)."""
    import cv2

    if not annotated_frames:
        return None
    tiles: list[np.ndarray] = []
    for bgr in annotated_frames[:6]:
        h, w = bgr.shape[:2]
        if h <= 0 or w <= 0:
            continue
        scale = min(tile_width / w, tile_height / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        tile = np.full((tile_height, tile_width, 3), (14, 17, 22), dtype=np.uint8)
        y0 = (tile_height - nh) // 2
        x0 = (tile_width - nw) // 2
        tile[y0 : y0 + nh, x0 : x0 + nw] = resized
        tiles.append(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
    if not tiles:
        return None
    return np.hstack(tiles)


def save_skeleton_strip(strip_rgb: np.ndarray | None, out_path: Path) -> bool:
    """Write ``skeleton_strip.png`` if frames are available."""
    if strip_rgb is None or strip_rgb.size == 0:
        return False
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip_rgb).save(out_path)
    return True


def _person_bbox_and_centroid(
    pts: np.ndarray,
    sc: np.ndarray,
    min_conf: float = 0.15,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute ``[x1, y1, x2, y2]`` bbox and ``[cx, cy]`` centroid from confident 2D keypoints."""
    pts = np.asarray(pts, dtype=float)
    sc = np.asarray(sc, dtype=float)
    finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    if not np.any(finite):
        return None
    strong = finite & (sc >= min_conf) if sc.shape[0] == pts.shape[0] else finite
    use = strong if int(np.sum(strong)) >= 4 else finite
    sel = pts[use]
    x1, y1 = float(np.min(sel[:, 0])), float(np.min(sel[:, 1]))
    x2, y2 = float(np.max(sel[:, 0])), float(np.max(sel[:, 1]))
    # Guard zero-width/zero-height boxes so IoU remains meaningful
    if x2 - x1 < 1.0:
        x1 -= 0.5
        x2 += 0.5
    if y2 - y1 < 1.0:
        y1 -= 0.5
        y2 += 0.5
    bbox = np.array([x1, y1, x2, y2], dtype=float)
    weights = np.clip(sc[use], 0.05, 1.0) if sc.shape[0] == pts.shape[0] else np.ones(sel.shape[0], dtype=float)
    centroid = np.average(sel[:, :2], axis=0, weights=weights)
    return bbox, centroid


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-Union of two ``[x1, y1, x2, y2]`` boxes."""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def _pick_primary_person(
    kpts_2d: np.ndarray,
    scores: np.ndarray,
    w: int,
    h: int,
    prev_bbox: np.ndarray | None = None,
    prev_centroid: np.ndarray | None = None,
) -> int:
    """Lock onto the primary subject using size/center/confidence plus temporal IoU & centroid continuity."""
    kpts_2d = np.asarray(kpts_2d, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if kpts_2d.ndim == 2:
        return 0
    n_people = int(kpts_2d.shape[0])
    if n_people <= 1:
        return 0
    best_i = 0
    best_score = -1e9
    cx, cy = w * 0.5, h * 0.5
    diag_img = max(math.hypot(w, h), 1.0)
    prev_area = 0.0
    prev_diag = 0.15 * diag_img
    if prev_bbox is not None and len(prev_bbox) == 4 and np.all(np.isfinite(prev_bbox)):
        pw = max(0.0, float(prev_bbox[2] - prev_bbox[0]))
        ph = max(0.0, float(prev_bbox[3] - prev_bbox[1]))
        prev_area = pw * ph
        prev_diag = max(math.hypot(pw, ph), 0.15 * diag_img)
    has_prev_bbox = prev_bbox is not None and prev_area > 1e-6
    has_prev_centroid = prev_centroid is not None and len(prev_centroid) >= 2 and np.all(np.isfinite(prev_centroid[:2]))

    for i in range(n_people):
        n_k = min(17, kpts_2d.shape[1])
        pts = kpts_2d[i, :n_k]
        sc = scores[i, :n_k] if scores.ndim >= 2 else scores[:n_k]
        conf = float(np.nanmean(sc)) if sc.size else 0.0
        if not math.isfinite(conf) or conf < 0.15:
            continue
        bc = _person_bbox_and_centroid(pts, sc)
        if bc is None:
            continue
        bbox, centroid = bc
        bw = float(bbox[2] - bbox[0])
        bh = float(bbox[3] - bbox[1])
        span = (bw + bh) / max(w + h, 1)
        dist_center = math.hypot(float(centroid[0]) - cx, float(centroid[1]) - cy) / diag_img
        rank = conf * (0.4 + span * 2.2) - 0.35 * dist_center
        if has_prev_bbox:
            iou = _bbox_iou(bbox, prev_bbox)
            area = bw * bh
            area_ratio = min(area, prev_area) / max(area, prev_area, 1e-6)
            rank += 1.50 * iou + 0.25 * area_ratio
        if has_prev_centroid:
            c_dist = math.hypot(float(centroid[0] - prev_centroid[0]), float(centroid[1] - prev_centroid[1])) / prev_diag
            rank += 0.90 * math.exp(-1.5 * c_dist)
        if rank > best_score:
            best_score = rank
            best_i = i
    return best_i


def extract_rtmw3d_frames(
    video_path: Path,
    *,
    max_frames: int | None = None,
    progress: Any = None,
) -> tuple[list[dict[str, Any]], float, int, int, list[np.ndarray]]:
    """Run ``rtmlib`` RTMW3D (133-pt ONNX 3D Wholebody) and return canonical 33-pt frames."""
    import cv2
    from rtmlib import PoseTracker, Wholebody3d

    tracker = PoseTracker(
        Wholebody3d,
        det_frequency=4,
        to_openpose=False,
        backend="onnxruntime",
        device="cpu",
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    limit = min(total, max_frames) if (total and max_frames) else (max_frames or total)
    sample_set = set(np.linspace(0, max(limit - 1, 0), min(6, max(limit, 1))).round().astype(int).tolist()) if limit else {0}

    rows: list[dict[str, Any]] = []
    annotated: list[np.ndarray] = []
    prev_bbox: np.ndarray | None = None
    prev_centroid: np.ndarray | None = None
    missed_streak = 0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            kpts_3d, scores, _simcc, kpts_2d = tracker(frame)
            if kpts_3d is not None and len(kpts_3d) > 0 and kpts_2d is not None and len(kpts_2d) > 0:
                k2_arr = np.asarray(kpts_2d, dtype=float)
                sc_arr = np.asarray(scores, dtype=float)
                p_idx = _pick_primary_person(
                    k2_arr,
                    sc_arr,
                    width,
                    height,
                    prev_bbox=prev_bbox,
                    prev_centroid=prev_centroid,
                )
                p3 = np.asarray(kpts_3d[p_idx], dtype=float)
                p2 = k2_arr[p_idx] if k2_arr.ndim >= 3 else k2_arr
                sc = sc_arr[p_idx] if sc_arr.ndim >= 2 else sc_arr

                # Update temporal subject lock for next frame
                bc = _person_bbox_and_centroid(p2[: min(17, p2.shape[0])], sc[: min(17, sc.shape[0])])
                if bc is not None:
                    prev_bbox, prev_centroid = bc
                    missed_streak = 0

                world = np.full((33, 3), np.nan, dtype=float)
                image = np.full((33, 3), np.nan, dtype=float)
                vis = np.zeros(33, dtype=float)
                # RTMW3D is Z-up (x right, y depth, z up); convert to MediaPipe world
                # convention (x left-in-person / right-in-img, y down, z away) centered at hips
                for coco_i, mp_i in _COCO_TO_MP33:
                    if coco_i < p3.shape[0] and coco_i < p2.shape[0]:
                        w_pt = np.array([float(p3[coco_i, 0]), -float(p3[coco_i, 2]), float(p3[coco_i, 1])], dtype=float)
                        i_pt = np.array(
                            [
                                float(p2[coco_i, 0]) / max(width, 1),
                                float(p2[coco_i, 1]) / max(height, 1),
                                float(p3[coco_i, 1]),
                            ],
                            dtype=float,
                        )
                        if np.all(np.isfinite(w_pt)) and np.all(np.isfinite(i_pt[:2])):
                            world[mp_i] = w_pt
                            image[mp_i] = i_pt
                            raw_v = float(sc[coco_i]) if coco_i < sc.shape[0] else 0.8
                            vis[mp_i] = float(np.clip(raw_v, 0.0, 1.0)) if math.isfinite(raw_v) else 0.0
                # Fill missing secondary feet/hand markers from ankle/wrist
                for dst, src in ((17, 15), (19, 15), (18, 16), (20, 16), (29, 27), (31, 27), (30, 28), (32, 28)):
                    if not np.isfinite(world[dst]).all() and np.isfinite(world[src]).all():
                        world[dst] = world[src]
                        image[dst] = image[src]
                        vis[dst] = float(np.clip(vis[src] * 0.8, 0.0, 1.0))
                if np.isfinite(world[23]).all() and np.isfinite(world[24]).all():
                    hip_mid = 0.5 * (world[23] + world[24])
                    world = world - hip_mid[None, :]
                vis = np.where(np.isfinite(world).all(axis=1) & np.isfinite(image[:, :2]).all(axis=1), np.clip(vis, 0.0, 1.0), 0.0)
                present = bool(np.isfinite(world[[11, 12, 23, 24]]).all())
                rows.append({"t": t, "world": world, "image": image, "vis": vis, "present": present})
                if idx in sample_set and len(annotated) < 6:
                    annotated.append(
                        draw_pose_overlay(frame, image, vis, frame_idx=idx, timestamp=t, backend_label="RTMW3D-133")
                    )
            else:
                missed_streak += 1
                if missed_streak > 15:
                    prev_bbox = None
                    prev_centroid = None
                rows.append({
                    "t": t,
                    "world": np.full((33, 3), np.nan),
                    "image": np.full((33, 3), np.nan),
                    "vis": np.zeros(33),
                    "present": False,
                })
            idx += 1
            if progress is not None and total:
                progress(min(idx / total, 0.99), f"RTMW3D 3D 提姿 {idx}/{total}")
            if max_frames and idx >= max_frames:
                break
    finally:
        cap.release()
    return rows, fps, width, height, annotated
