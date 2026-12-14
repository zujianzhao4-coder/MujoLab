"""Synthetic MediaPipe-shaped hand streams.

Two jobs:

1. Unit tests need deterministic landmark sets for open / spread / half / fist
   / pinch poses.
2. When no camera (or camera permission) is available the demo still has to
   run: :func:`synthetic_hand_frame` produces one frame of a natural gesture
   program (open -> spread -> fist -> pinch -> wave) with correct kinematics,
   so the *same* retargeter drives the MuJoCo hand.

Landmark indices follow the MediaPipe Hands convention
``0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky``,
each finger ordered ``mcp, pip, dip, tip``.

Geometry convention used by the generator (matches MediaPipe world landmarks):

* wrist at the origin, fingers point +Y, palm plane is the XY plane;
* palm normal +Z points *away from* the palm: flexion bends a finger towards -Z;
* for a **right** hand the thumb root and the index finger sit on -X, mirror
  for the left hand;
* ``mcp1`` / ``pip`` / ``dip`` arguments are **flexion** angles in degrees
  (0 = straight, the knuckle-to-phalanx included angle is ``180 - flexion``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

FINGER_RANGES = {"thumb": (1, 4), "index": (5, 8), "mid": (9, 12), "ring": (13, 16), "pinky": (17, 20)}
FINGERS = ("index", "mid", "ring", "pinky")

# phalanx lengths (m) of an average adult hand
SEGMENT_LEN = {
    "thumb": (0.040, 0.031, 0.026),
    "index": (0.044, 0.027, 0.021),
    "mid": (0.048, 0.030, 0.022),
    "ring": (0.045, 0.028, 0.021),
    "pinky": (0.037, 0.021, 0.018),
}
MCP_BASE_Y = {"index": 0.092, "mid": 0.095, "ring": 0.088, "pinky": 0.076}
MCP_BASE_X = {"index": 0.026, "mid": 0.002, "ring": -0.022, "pinky": -0.046}
SPREAD_SIGN = -1.0


def _sign(side: str) -> float:
    return -1.0 if side == "right" else 1.0


@dataclass
class SyntheticPose:
    """Per-finger **flexion** / spread of one synthetic hand frame (degrees)."""

    mcp1: dict[str, float] = field(default_factory=dict)
    pip: dict[str, float] = field(default_factory=dict)
    dip: dict[str, float] = field(default_factory=dict)
    spread: dict[str, float] = field(default_factory=dict)  # + = towards thumb
    thumb_opposition: float = 0.0  # 0 = flat palm, 1 = fully opposed
    thumb_mcp1: float = 0.0
    thumb_pip: float = 0.0
    thumb_spread: float = 0.0  # + = towards index finger
    palm: float = 0.0
    wrist_yaw: float = 0.0

    def scaled(self, k: float) -> "SyntheticPose":
        return SyntheticPose(
            mcp1={f: v * k for f, v in self.mcp1.items()},
            pip={f: v * k for f, v in self.pip.items()},
            dip={f: v * k for f, v in self.dip.items()},
            spread={f: v * k for f, v in self.spread.items()},
            thumb_opposition=self.thumb_opposition * k,
            thumb_mcp1=self.thumb_mcp1 * k,
            thumb_pip=self.thumb_pip * k,
            thumb_spread=self.thumb_spread * k,
            palm=self.palm * k,
            wrist_yaw=self.wrist_yaw * k,
        )


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _bent_chain(start: np.ndarray, direction: np.ndarray, lengths: Iterable[float],
                flexions_deg: Iterable[float], side: str) -> list[np.ndarray]:
    """Finger FK: cumulative flexion about the *live* flexion axis.

    ``flexions_deg[i]`` is the flexion of phalanx *i+1* relative to phalanx *i*
    (0 = straight, the knuckle-to-phalanx included angle is ``180 - flexion``).
    The rotation axis is the finger's lateral axis, itself rotated with the
    phalanx, so a splayed finger bends exactly like a real one.
    """
    pts = [np.asarray(start, dtype=float)]
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    s = _sign(side)
    palm_normal_z = np.array([0.0, 0.0, 1.0])
    # (along, lateral, normal) frame of the phalanx; normal = (along x lateral)
    lateral = s * np.cross(d, palm_normal_z * s)
    lateral = lateral / (np.linalg.norm(lateral) + 1e-12)
    normal = np.cross(d, lateral)
    cumulative = 0.0
    dirs = []
    for flex in flexions_deg:
        cumulative += float(flex)
        dirs.append(_rotate_about(d, lateral, np.deg2rad(cumulative)))
    for seg_len, seg_dir in zip(lengths, dirs):
        pts.append(pts[-1] + seg_len * seg_dir)
    return pts


def _rotate_about(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation of ``vec`` about unit ``axis``."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return vec * c + np.cross(axis, vec) * s + axis * np.dot(axis, vec) * (1.0 - c)


def pose_to_landmarks(pose: SyntheticPose, side: str = "right", scale: float = 1.0) -> np.ndarray:
    """Build 21 (x, y, z) world landmarks (metres) for one synthetic pose."""
    pts = np.zeros((21, 3), dtype=float)
    s = _sign(side)
    pts[0] = np.array([0.0, 0.0, 0.0])

    for finger in FINGERS:
        base = np.array([s * MCP_BASE_X[finger], MCP_BASE_Y[finger], 0.0])
        spread_rad = np.deg2rad(pose.spread.get(finger, 0.0) * SPREAD_SIGN * s)
        direction = _rot_z(spread_rad) @ np.array([0.0, 1.0, 0.0])
        chain = _bent_chain(
            base, direction, SEGMENT_LEN[finger],
            [pose.mcp1.get(finger, 0.0), pose.pip.get(finger, 0.0), pose.dip.get(finger, 0.0)],
            side,
        )
        pts[FINGER_RANGES[finger][0]: FINGER_RANGES[finger][1] + 1] = np.asarray(chain)

    opp = float(np.clip(pose.thumb_opposition, 0.0, 1.0))
    th_base = np.array([s * 0.024, 0.020, -s * 0.010 * opp])
    opp_rad = np.deg2rad(6.0 + 14.0 * opp + pose.thumb_spread) * -s
    th_dir = _rot_z(opp_rad) @ np.array([0.0, 1.0, 0.0])
    th_chain = _bent_chain(
        th_base, th_dir, SEGMENT_LEN["thumb"],
        [pose.thumb_mcp1, pose.thumb_pip, 0.0], side,
    )
    pts[FINGER_RANGES["thumb"][0]: FINGER_RANGES["thumb"][1] + 1] = np.asarray(th_chain)

    if pose.wrist_yaw:
        rot = _rot_z(np.deg2rad(pose.wrist_yaw) * s)
        pts = pts @ rot.T
    return pts * scale


# --------------------------------------------------------------------------
# gesture primitives (flexion degrees)
# --------------------------------------------------------------------------
def open_pose() -> SyntheticPose:
    return SyntheticPose(
        mcp1={f: 6.0 for f in FINGERS},
        pip={f: 5.0 for f in FINGERS},
        dip={f: 4.0 for f in FINGERS},
        spread={f: 0.0 for f in FINGERS},
        thumb_opposition=0.20,
        thumb_mcp1=6.0,
        thumb_pip=4.0,
    )


def spread_pose() -> SyntheticPose:
    p = open_pose()
    p.spread = {"index": 26.0, "mid": 6.0, "ring": -18.0, "pinky": -38.0}
    p.mcp1 = {f: 3.0 for f in FINGERS}
    p.pip = {f: 3.0 for f in FINGERS}
    p.thumb_opposition = 0.30
    return p


def half_pose() -> SyntheticPose:
    return SyntheticPose(
        mcp1={"index": 40.0, "mid": 44.0, "ring": 46.0, "pinky": 48.0},
        pip={"index": 30.0, "mid": 32.0, "ring": 34.0, "pinky": 34.0},
        dip={"index": 22.0, "mid": 24.0, "ring": 24.0, "pinky": 24.0},
        spread={"index": 8.0, "mid": 0.0, "ring": -10.0, "pinky": -16.0},
        thumb_opposition=0.65,
        thumb_mcp1=26.0,
        thumb_pip=22.0,
    )


def fist_pose() -> SyntheticPose:
    return SyntheticPose(
        mcp1={f: 88.0 for f in FINGERS},
        pip={f: 68.0 for f in FINGERS},
        dip={f: 22.0 for f in FINGERS},
        spread={f: 0.0 for f in FINGERS},
        thumb_opposition=0.95,
        thumb_mcp1=40.0,
        thumb_pip=30.0,
        palm=1.0,
    )


def pinch_pose() -> SyntheticPose:
    p = open_pose()
    p.mcp1 = {"index": 34.0, "mid": 16.0, "ring": 18.0, "pinky": 20.0}
    p.pip = {"index": 46.0, "mid": 18.0, "ring": 18.0, "pinky": 20.0}
    p.dip = {"index": 12.0, "mid": 8.0, "ring": 8.0, "pinky": 8.0}
    p.spread = {"index": 10.0, "mid": 0.0, "ring": -10.0, "pinky": -16.0}
    p.thumb_spread = -18.0
    p.thumb_opposition = 1.0
    p.thumb_mcp1 = 30.0
    p.thumb_pip = 25.0
    p.palm = 0.3
    return p


def wave_pose(phase: float) -> SyntheticPose:
    p = open_pose()
    p.wrist_yaw = 26.0 * np.sin(phase)
    p.spread = {"index": 12.0 + 8.0 * np.sin(phase + 0.4), "mid": 2.0,
                "ring": -12.0, "pinky": -20.0}
    p.pip = {f: 6.0 + (5.0 if f == "index" else 3.0) * np.sin(phase * 2) for f in FINGERS}
    p.thumb_opposition = 0.25
    return p


def _mix(a: SyntheticPose, b: SyntheticPose, t: float) -> SyntheticPose:
    def blend(da: dict[str, float], db: dict[str, float]) -> dict[str, float]:
        return {k: (1 - t) * da.get(k, 0.0) + t * db.get(k, 0.0) for k in set(da) | set(db)}

    return SyntheticPose(
        mcp1=blend(a.mcp1, b.mcp1),
        pip=blend(a.pip, b.pip),
        dip=blend(a.dip, b.dip),
        spread=blend(a.spread, b.spread),
        thumb_opposition=(1 - t) * a.thumb_opposition + t * b.thumb_opposition,
        thumb_mcp1=(1 - t) * a.thumb_mcp1 + t * b.thumb_mcp1,
        thumb_pip=(1 - t) * a.thumb_pip + t * b.thumb_pip,
        thumb_spread=(1 - t) * a.thumb_spread + t * b.thumb_spread,
        palm=(1 - t) * a.palm + t * b.palm,
        wrist_yaw=(1 - t) * a.wrist_yaw + t * b.wrist_yaw,
    )


def ease(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 0.5 - 0.5 * np.cos(np.pi * t)


# (duration seconds, gesture) - loops seamlessly, ends where it starts
GESTURE_TIMELINE: tuple[tuple[float, str], ...] = (
    (1.4, "open"),
    (1.6, "spread"),
    (1.6, "fist"),
    (1.6, "pinch"),
    (2.4, "wave"),
    (1.2, "open"),
)


def timeline_duration() -> float:
    return sum(d for d, _ in GESTURE_TIMELINE)


def _pose_for(name: str, t: float) -> SyntheticPose:
    if name == "open":
        return open_pose()
    if name == "spread":
        return spread_pose()
    if name == "fist":
        return fist_pose()
    if name == "pinch":
        return pinch_pose()
    if name == "half":
        return half_pose()
    return wave_pose(2.0 * np.pi * 2.0 * float(t))


def pose_at_time(t: float) -> SyntheticPose:
    """Continuous gesture program: crossfades between named key poses."""
    total = timeline_duration()
    t = float(t % total)
    acc = 0.0
    prev_name = GESTURE_TIMELINE[-1][1]
    for dur, name in GESTURE_TIMELINE:
        if t <= acc + dur or (dur, name) == GESTURE_TIMELINE[-1]:
            local = float(np.clip((t - acc) / dur, 0.0, 1.0))
            return _mix(_pose_for(prev_name, local), _pose_for(name, local), ease(local))
        acc += dur
        prev_name = name
    return open_pose()  # pragma: no cover


def synthetic_hand_frame(t: float, side: str = "right", jitter: float = 0.0,
                         noise_seed: int | None = None, confidence: float = 0.97) -> dict:
    """One frame in MediaPipe-Hands shape (landmarks + world landmarks + handedness)."""
    pose = pose_at_time(t)
    world = pose_to_landmarks(pose, side=side, scale=1.0)
    if jitter > 0:
        rng = np.random.default_rng(noise_seed)
        world = world + rng.normal(scale=jitter, size=world.shape)
    # Image-space projection: a 3/4 camera looking at the palm. The world frame
    # is fingers +Y, palm normal +Z, thumb -X (right hand), so the camera basis
    # takes Y into the screen "up" and mixes X/Z for a natural slant instead of
    # flattening the hand into a strip.
    cam = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    img = world @ cam.T
    slant = np.array([[0.94, 0.0, 0.0], [0.0, -0.94, 0.34], [0.0, 0.0, 1.0]])
    img = img @ slant.T
    span = max(float(img[:, :2].ptp()), 1e-6)
    img[:, :2] = (img[:, :2] - img[:, :2].mean(axis=0)) / span * 0.72 + np.array([0.5, 0.5])
    img[:, 2] = world[:, 2]
    return {
        "source": "simulated",
        "timestamp": float(t),
        "handedness": "Right" if side == "right" else "Left",
        "confidence": confidence,
        "landmarks": img.astype(float).tolist(),
        "world_landmarks": world.astype(float).tolist(),
        "fps": 30.0,
    }


def synthetic_hand_stream(duration: float = 4.0, fps: float = 30.0, side: str = "right",
                          jitter: float = 0.0) -> list[dict]:
    n = max(1, int(round(duration * fps)))
    return [synthetic_hand_frame(i / fps, side=side, jitter=jitter, noise_seed=i) for i in range(n)]


def synthetic_landmarks(pose_name: str, side: str = "right") -> np.ndarray:
    """Convenience for tests: named pose -> 21x3 world landmarks."""
    name = pose_name.lower()
    mapping = {
        "open": open_pose,
        "flat": open_pose,
        "spread": spread_pose,
        "half": half_pose,
        "half_fist": half_pose,
        "fist": fist_pose,
        "closed": fist_pose,
        "pinch": pinch_pose,
    }
    if name == "wave":
        return pose_to_landmarks(wave_pose(0.8), side=side)
    if name not in mapping:
        raise KeyError(f"unknown synthetic pose: {pose_name}")
    return pose_to_landmarks(mapping[name](), side=side)
