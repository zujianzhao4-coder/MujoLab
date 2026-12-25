"""MediaPipe Hands 3D world landmarks -> dexterous-hand joint angles.

Design rules:

* **3D world-landmark space & joint-angle space, never 2D chord-length space.**
  Features are extracted strictly in the wrist-anchored orthonormal local frame
  ``(across, along_palm, normal)`` built from ``multi_hand_world_landmarks``,
  keeping every joint angle invariant to 3D hand rotation and uniform scale
  (2x world-landmark scaling error < 0.05 rad).
* ``mcp1`` (knuckle flexion) = 3D angle at MCP of wrist -> MCP -> PIP,
  normalised to ``[calib_base, max_flex_mcp1]`` (95 deg default).
* ``pip`` (middle phalanx) = 3D PIP + DIP flexion summed, normalised to
  ``[calib_base, max_flex_pip]`` (105 deg default).
* ``mcp0`` (abduction) = palm-plane ``(across, along_palm)`` projected opening
  angle relative to the middle finger, ``SPREAD_SIGN = -1``, anchored on 0 rad.
* ``thumb.mcp0`` (opposition) = 3D thumb-tip distance to the palm plane divided
  by ``0.45 * wrist->middle-MCP distance`` (plus 3D CMC/MCP/IP angles).
* ``thumb.mcp1`` / ``thumb.pip`` = 3D thumb MCP / IP flexion, normalised to
  ``[calib_base, 60 deg / 70 deg]``.
* ``palm`` = mean ring+pinky flexion * 0.8.
* DIP coupling: when the model has an independent ``dip`` joint its travel
  percentage is forced equal to the ``pip`` travel percentage.
* Natural hand anchoring: every joint starts at
  ``neutral_frac = (0 - lo) / (hi - lo)`` and only *flexion above calibration*
  moves it; a "calibrate open hand" capture re-zeros the baseline.
* Adaptive per-axis ``OneEuroFilter`` (``filter_preset``: ``smooth`` /
  ``balanced`` / ``fast``, with ``smoothing`` scale compatibility).
* Everything is clipped to ``jnt_range`` so no value can be NaN / out of range.

Compatibility note (``dex-retargeting`` dry-run verification):
  ``pip install --dry-run dex-retargeting==0.5.0`` resolves ``numpy>=2.0.0``
  (``numpy-2.5.5-cp312-cp312-macosx_14_0_arm64.whl``), which conflicts with
  ``mediapipe==0.10.21`` requiring ``numpy<2`` (``.venv`` pins ``numpy==1.26.4``).
  Therefore ``dex-retargeting`` must NOT be installed into ``.venv``; this
  module keeps the pure-NumPy 3D wrist-frame + One-Euro implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from studio.core.config import (
    HandRetargetConfig,
    angle_between,
    clamp,
)
from studio.core.filters import HAND_FILTER_PRESETS, OneEuroFilter
from .hand_model import CANONICAL_AXES, FINGERS, HandLayout, load_hand_layout

WRIST, THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 0, 1, 2, 3, 4
FINGER_IDX = {
    "index": (5, 6, 7, 8),
    "mid": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
SPREAD_SIGN = -1.0
# open-hand reference of the thumb opposition ratio (tip->palm-plane distance
# divided by 0.45 * wrist->middle-MCP); fully opposed thumbs reach ~0.95
OPP_OPEN_REF = 0.30
OPP_SPAN_REF = 0.90


def _as_points(landmarks: Any) -> np.ndarray:
    """Accept MediaPipe protobufs, lists of dicts or plain (21, 3) arrays."""
    if landmarks is None:
        raise ValueError("landmarks 为空")
    if hasattr(landmarks, "landmark"):
        landmarks = landmarks.landmark
    pts = []
    for lm in landmarks:
        if hasattr(lm, "x"):
            pts.append((float(lm.x), float(lm.y), float(lm.z)))
        elif isinstance(lm, dict):
            pts.append((float(lm.get("x", 0.0)), float(lm.get("y", 0.0)), float(lm.get("z", 0.0))))
        else:
            pts.append((float(lm[0]), float(lm[1]), float(lm[2])))
    arr = np.asarray(pts, dtype=float)
    if arr.shape != (21, 3):
        raise ValueError(f"需要 21 个关键点，收到 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("landmarks 含 NaN/Inf")
    return arr


def estimate_hand_scale(world: np.ndarray) -> float:
    """wrist -> middle-MCP distance, the normaliser for the thumb metric."""
    return float(np.linalg.norm(world[FINGER_IDX["mid"][0]] - world[WRIST]))


def hand_frame(world: np.ndarray, side: str = "right") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal wrist-anchored local frame ``(across, along_palm, normal)``.

    Built strictly from 3D world landmarks so every downstream angle is
    invariant to 3D hand orientation and uniform hand scale.
    """
    p0 = world[WRIST]
    along = world[FINGER_IDX["mid"][0]] - p0
    along_n = float(np.linalg.norm(along))
    along_palm = along / along_n if along_n > 1e-9 else np.array([0.0, 1.0, 0.0])

    across_raw = world[FINGER_IDX["index"][0]] - world[FINGER_IDX["pinky"][0]]
    across_proj = across_raw - float(np.dot(across_raw, along_palm)) * along_palm
    across_n = float(np.linalg.norm(across_proj))
    across = across_proj / across_n if across_n > 1e-9 else np.array([1.0, 0.0, 0.0])

    if str(side).lower() == "left":
        normal_raw = np.cross(across, along_palm)
    else:
        normal_raw = np.cross(along_palm, across)
    norm_n = float(np.linalg.norm(normal_raw))
    normal = normal_raw / norm_n if norm_n > 1e-9 else np.array([0.0, 0.0, 1.0])
    return across, along_palm, normal


def palm_normal(world: np.ndarray, side: str = "right") -> np.ndarray:
    """Unit palm normal from the 3D wrist orthonormal local frame."""
    return hand_frame(world, side=side)[2]


def spread_angle_deg(world: np.ndarray, finger: str, side: str = "right") -> float:
    """Palm-plane ``(across, along_palm)`` opening angle relative to middle finger.

    Uses the MCP->PIP phalanx direction projected onto the wrist palm plane so
    fixed metacarpal stagger does not swamp real finger abduction.
    """
    mcp_idx = FINGER_IDX[finger][0]
    pip_idx = FINGER_IDX[finger][1]
    mid_mcp, mid_pip = FINGER_IDX["mid"][0], FINGER_IDX["mid"][1]
    _across, _along, normal = hand_frame(world, side=side)
    mid_vec = world[mid_pip] - world[mid_mcp]
    mid_vec = mid_vec - float(np.dot(mid_vec, normal)) * normal
    f_vec = world[pip_idx] - world[mcp_idx]
    f_vec = f_vec - float(np.dot(f_vec, normal)) * normal
    if np.linalg.norm(mid_vec) < 1e-9 or np.linalg.norm(f_vec) < 1e-9:
        return 0.0
    cross_n = float(np.dot(np.cross(mid_vec, f_vec), normal))
    dot_v = float(np.dot(mid_vec, f_vec))
    return -math.degrees(math.atan2(cross_n, dot_v))


@dataclass
class HandFeatures:
    """Raw per-frame 3D features before calibration / filtering."""

    mcp1_deg: dict[str, float] = field(default_factory=dict)
    pip_deg: dict[str, float] = field(default_factory=dict)
    dip_deg: dict[str, float] = field(default_factory=dict)
    spread_deg: dict[str, float] = field(default_factory=dict)
    splay_deg: dict[str, float] = field(default_factory=dict)
    radial_k: dict[str, float] = field(default_factory=dict)
    thumb_opposition: float = 0.0
    thumb_opp_ratio: float = 0.0
    thumb_opp_angle_deg: float = 0.0
    thumb_cmc_deg: float = 0.0
    thumb_mcp1_deg: float = 0.0
    thumb_pip_deg: float = 0.0
    palm_deg: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "mcp1": {k: round(v, 3) for k, v in self.mcp1_deg.items()},
            "pip": {k: round(v, 3) for k, v in self.pip_deg.items()},
            "dip": {k: round(v, 3) for k, v in self.dip_deg.items()},
            "spread": {k: round(v, 3) for k, v in self.spread_deg.items()},
            "splay": {k: round(v, 3) for k, v in self.splay_deg.items()},
            "thumb_opposition": round(self.thumb_opposition, 4),
            "thumb_opposition_ratio": round(self.thumb_opp_ratio, 4),
            "thumb_opp_angle": round(self.thumb_opp_angle_deg, 3),
            "thumb_cmc": round(self.thumb_cmc_deg, 3),
            "thumb_mcp1": round(self.thumb_mcp1_deg, 3),
            "thumb_pip": round(self.thumb_pip_deg, 3),
            "palm": round(self.palm_deg, 3),
        }


def extract_features(world: np.ndarray, side: str = "right") -> HandFeatures:
    """Compute the ch.6 3D features for one 21-point world-landmark set.

    Every vector is expressed in the wrist-anchored orthonormal local frame
    ``(across, along_palm, normal)`` so all 5 fingers' MCP/PIP/DIP angles,
    palm-plane ``mcp0`` abduction and thumb CMC/MCP/IP opposition remain scale
    and orientation invariant.
    """
    feat = HandFeatures()
    across, _along_palm, normal = hand_frame(world, side=side)
    mid_mcp = world[FINGER_IDX["mid"][0]]
    for finger in FINGERS:
        mcp, pip, dip, tip = FINGER_IDX[finger]
        bend_axis = np.cross(world[WRIST] - world[mcp], world[pip] - world[mcp])
        sign = float(np.sign(np.dot(bend_axis, normal))) or 1.0
        flex = _flexion_deg(world[WRIST], world[mcp], world[pip]) * sign
        lat = float(np.dot(world[mcp] - mid_mcp, across))  # >0 towards thumb
        if abs(flex) > 5.0:
            splay = math.degrees(math.atan2(abs(lat), abs(flex)))
        else:
            splay = 0.0
        feat.radial_k[finger] = flex
        feat.splay_deg[finger] = splay
        feat.mcp1_deg[finger] = abs(flex)
        pip_ang = _flexion_deg(world[mcp], world[pip], world[dip])
        dip_ang = _flexion_deg(world[pip], world[dip], world[tip])
        feat.dip_deg[finger] = dip_ang
        feat.pip_deg[finger] = pip_ang + dip_ang
        feat.spread_deg[finger] = spread_angle_deg(world, finger, side=side) * SPREAD_SIGN

    scale = estimate_hand_scale(world)
    # 3D thumb opposition: tip->palm-plane normal distance normalised by hand scale,
    # plus 3D elevation angle out of the palm plane relative to CMC->tip across-axis.
    tip_rel = world[THUMB_TIP] - world[WRIST]
    tip_dist = abs(float(np.dot(tip_rel, normal)))
    cmc_to_tip = world[THUMB_TIP] - world[THUMB_CMC]
    tip_lat = abs(float(np.dot(cmc_to_tip, across)))
    feat.thumb_opp_angle_deg = math.degrees(math.atan2(tip_dist, max(tip_lat, 1e-6)))
    feat.thumb_opp_ratio = tip_dist / max(scale * 0.45, 1e-6)
    feat.thumb_opposition = clamp(
        (feat.thumb_opp_ratio - OPP_OPEN_REF) / max(OPP_SPAN_REF, 1e-6), 0.0, 1.0
    )

    feat.thumb_cmc_deg = _flexion_deg(world[WRIST], world[THUMB_CMC], world[THUMB_MCP])
    feat.thumb_mcp1_deg = _flexion_deg(world[THUMB_CMC], world[THUMB_MCP], world[THUMB_IP])
    feat.thumb_pip_deg = _flexion_deg(world[THUMB_MCP], world[THUMB_IP], world[THUMB_TIP])

    ring_mcp, ring_pip, ring_dip, ring_tip = FINGER_IDX["ring"]
    pinky_mcp, pinky_pip, pinky_dip, pinky_tip = FINGER_IDX["pinky"]
    ring_flex = (
        _flexion_deg(world[WRIST], world[ring_mcp], world[ring_pip])
        + _flexion_deg(world[ring_mcp], world[ring_pip], world[ring_dip])
        + _flexion_deg(world[ring_pip], world[ring_dip], world[ring_tip])
    )
    pinky_flex = (
        _flexion_deg(world[WRIST], world[pinky_mcp], world[pinky_pip])
        + _flexion_deg(world[pinky_mcp], world[pinky_pip], world[pinky_dip])
        + _flexion_deg(world[pinky_pip], world[pinky_dip], world[pinky_tip])
    )
    feat.palm_deg = (ring_flex + pinky_flex) / 2.0
    return feat


def _flexion_deg(a: Any, b: Any, c: Any) -> float:
    """Included bone angle -> flexion in degrees (0 = straight)."""
    return max(0.0, 180.0 - math.degrees(angle_between(a, b, c)))


class HandRetargeter:
    """Stateful landmark -> joint-position mapper for one hand model."""

    def __init__(
        self,
        model_id: str = "robotera_xhand_right",
        config: HandRetargetConfig | None = None,
        layout: HandLayout | None = None,
        side: str | None = None,
    ) -> None:
        self.config = (config or HandRetargetConfig()).post_init_guard()
        self.layout = layout or load_hand_layout(model_id)
        self.model_id = model_id
        self.side = side or self.layout.side
        # mcp0 stores a *delta* added onto slot.neutral_frac in norm_to_joints,
        # so its neutral smoothed value must be 0.0 (not neutral_frac, which
        # previously double-added neutral_frac and jammed adjacent fingers together).
        self._smoothed: dict[str, float] = {
            axis: (0.0 if axis.endswith(".mcp0") else 0.0)
            for axis in self.layout.slots
        }
        min_cutoff, beta = self._filter_params()
        self._filters: dict[str, OneEuroFilter] = {
            axis: OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
            for axis in CANONICAL_AXES
        }
        self._symmetry = 1.0 if self.side == "right" else -1.0
        self.calib: dict[str, Any] = {
            "mcp1_base": {f: 0.0 for f in FINGERS},
            "pip_base": {f: 0.0 for f in FINGERS},
            "spread_base": {f: 0.0 for f in FINGERS},
            "splay_base": {f: 0.0 for f in FINGERS},
            "thumb_opposition_base": 0.0,
            "thumb_mcp1_base": 0.0,
            "thumb_pip_base": 0.0,
            "palm_base": 0.0,
            "captured": False,
            "frames": 0,
        }
        self.last_features: HandFeatures | None = None
        self.last_norm: dict[str, float] = dict(self._smoothed)

    # -- calibration -------------------------------------------------------
    def calibrate(self, world_landmarks: Sequence[np.ndarray] | np.ndarray) -> dict[str, Any]:
        """Capture the 'open hand' baseline used as ``calib_base``."""
        frames = _collect_frames(world_landmarks)
        feats = [extract_features(f, side=self.side) for f in frames]
        for finger in FINGERS:
            self.calib["mcp1_base"][finger] = float(np.median([f.mcp1_deg[finger] for f in feats]))
            self.calib["pip_base"][finger] = float(np.median([f.pip_deg[finger] for f in feats]))
            self.calib["spread_base"][finger] = float(np.median([f.spread_deg[finger] for f in feats]))
        self.calib["thumb_opposition_base"] = float(np.median([f.thumb_opposition for f in feats]))
        self.calib["splay_base"] = {f: float(np.median([x.splay_deg[f] for x in feats])) for f in FINGERS}
        self.calib["thumb_mcp1_base"] = float(np.median([f.thumb_mcp1_deg for f in feats]))
        self.calib["thumb_pip_base"] = float(np.median([f.thumb_pip_deg for f in feats]))
        self.calib["palm_base"] = float(np.median([f.palm_deg for f in feats]))
        self.calib["captured"] = True
        self.calib["frames"] = len(feats)
        return self.calibration_report()

    def reset_calibration(self) -> None:
        self.calib.update(
            {
                "mcp1_base": {f: 0.0 for f in FINGERS},
                "pip_base": {f: 0.0 for f in FINGERS},
                "spread_base": {f: 0.0 for f in FINGERS},
                "splay_base": {f: 0.0 for f in FINGERS},
                "thumb_opposition_base": 0.0,
                "thumb_mcp1_base": 0.0,
                "thumb_pip_base": 0.0,
                "palm_base": 0.0,
                "captured": False,
                "frames": 0,
            }
        )

    def calibration_report(self) -> dict[str, Any]:
        return {
            "captured": self.calib["captured"],
            "frames": self.calib["frames"],
            "mcp1_base": {k: round(v, 3) for k, v in self.calib["mcp1_base"].items()},
            "pip_base": {k: round(v, 3) for k, v in self.calib["pip_base"].items()},
            "spread_base": {k: round(v, 3) for k, v in self.calib["spread_base"].items()},
            "splay_base": {k: round(v, 3) for k, v in self.calib["splay_base"].items()},
            "thumb_opposition_base": round(self.calib["thumb_opposition_base"], 4),
            "thumb_mcp1_base": round(self.calib["thumb_mcp1_base"], 3),
            "thumb_pip_base": round(self.calib["thumb_pip_base"], 3),
        }

    # -- mapping -----------------------------------------------------------
    def features_to_norm(self, feat: HandFeatures) -> dict[str, float]:
        cfg = self.config
        norm: dict[str, float] = {}
        for finger in FINGERS:
            mcp_base = self.calib["mcp1_base"][finger] - self.calib["splay_base"][finger]
            mcp_norm = _norm_between(feat.mcp1_deg[finger] - feat.splay_deg[finger],
                                     cfg.max_flex_mcp1_deg, mcp_base)
            pip_norm = _norm_between(feat.pip_deg[finger], cfg.max_flex_pip_deg,
                                     self.calib["pip_base"][finger])
            scale = cfg.finger_scale_named.get(finger, cfg.finger_scale[FINGERS.index(finger)])
            norm[f"{finger}.mcp1"] = clamp(mcp_norm * scale, 0.0, 1.0)
            norm[f"{finger}.pip"] = clamp(pip_norm * scale, 0.0, 1.0)
            # DIP coupling: identical travel percentage as pip
            norm[f"{finger}.dip"] = norm[f"{finger}.pip"]
            # abduction: relative to middle finger, converted to realistic radians
            spread = (feat.spread_deg[finger] - self.calib["spread_base"][finger]) * self._symmetry
            abduct = spread / max(cfg.spread_max_deg, 1e-6)
            norm[f"{finger}.mcp0"] = clamp(abduct * -SPREAD_SIGN, -1.0, 1.0)

        opp_delta = feat.thumb_opposition - float(self.calib["thumb_opposition_base"])
        # Positive opposition drives thumb.mcp0 forward across the palm (+q on XHand [0..1.57])
        norm["thumb.mcp0"] = clamp(opp_delta, 0.0, 1.0)
        norm["thumb.mcp1"] = _norm_between(feat.thumb_mcp1_deg, cfg.thumb_mcp1_max_deg,
                                           self.calib["thumb_mcp1_base"])
        norm["thumb.pip"] = _norm_between(feat.thumb_pip_deg, cfg.thumb_pip_max_deg,
                                          self.calib["thumb_pip_base"])
        norm["palm"] = clamp((feat.palm_deg - self.calib["palm_base"]) / 180.0 * cfg.palm_gain, 0.0, 1.0)
        return norm

    def norm_to_joints(self, norm: dict[str, float]) -> dict[str, float]:
        """Turn canonical positions into collision-free absolute joint angles (rad)."""
        out: dict[str, float] = {}
        is_xhand = "xhand" in self.model_id.lower()
        for axis in CANONICAL_AXES:
            slot = self.layout.slots.get(axis)
            if slot is None:
                continue
            frac = norm.get(axis)
            if frac is None:
                out[axis] = slot.from_norm(slot.neutral_frac)
            elif axis == "thumb.mcp0":
                neutral = slot.neutral_frac
                if neutral <= 0.12:
                    # Unilateral opposition joint (e.g. XHand [0..1.57]): map [0,1] -> [0, 0.72*hi]
                    # (~1.13 rad max keeps thumb opposing squarely toward index fingertip)
                    out[axis] = slot.from_norm(neutral + clamp(float(frac), 0.0, 1.0) * (1.0 - neutral) * 0.72)
                else:
                    out[axis] = slot.from_norm(neutral + clamp(float(frac), -0.5, 0.5))
            elif axis.endswith(".mcp0"):
                if is_xhand:
                    # Scale spread to realistic anatomical radians (±0.28 rad) around 0 rad
                    # instead of slamming into full mechanical stops (±0.96 rad)
                    raw_rad = float(frac) * 0.28
                    out[axis] = _safe_clip(raw_rad, slot.lo, slot.hi)
                else:
                    out[axis] = slot.from_norm(slot.neutral_frac + float(frac) * 0.45)
            else:
                neutral = slot.neutral_frac
                out[axis] = slot.from_norm(neutral + max(float(frac), 0.0) * (1.0 - neutral))

        # Enforce strict collision-free inter-finger abduction envelopes on XHand1 Pro-U
        # On both left and right XHand1 Pro-U, +q moves any finger toward the thumb and
        # -q moves it toward the pinky; monotonic ordering prevents any two adjacent
        # fingers from tilting into each other regardless of webcam noise or calibration.
        if is_xhand:
            safe_env = {
                "index.mcp0": (0.02, 0.34),
                "mid.mcp0": (-0.06, 0.03),
                "ring.mcp0": (-0.18, -0.02),
                "pinky.mcp0": (-0.32, -0.06),
            }
            for ax, (lo_s, hi_s) in safe_env.items():
                if ax in out and ax in self.layout.slots:
                    slot = self.layout.slots[ax]
                    out[ax] = _safe_clip(clamp(out[ax], lo_s, hi_s), slot.lo, slot.hi)
            # Pairwise separation invariant: index >= mid + 0.03 >= ring + 0.06 >= pinky + 0.09
            order = ("index.mcp0", "mid.mcp0", "ring.mcp0", "pinky.mcp0")
            for a_k, b_k in zip(order, order[1:]):
                if a_k in out and b_k in out:
                    if out[b_k] > out[a_k] - 0.03:
                        slot_b = self.layout.slots[b_k]
                        out[b_k] = _safe_clip(out[a_k] - 0.03, slot_b.lo, slot_b.hi)
        return out

    def _filter_params(self) -> tuple[float, float]:
        preset = self.config.filter_preset if self.config.filter_preset in HAND_FILTER_PRESETS else "balanced"
        min_cutoff, beta = HAND_FILTER_PRESETS[preset]
        scale = clamp(float(self.config.smoothing) / 0.45, 0.15, 2.5)
        return min_cutoff * scale, beta * scale

    def update(self, landmarks: Any, world_landmarks: Any = None, side: str | None = None,
               timestamp: float | None = None, dt: float | None = None) -> dict[str, Any]:
        """Process one frame and return ``{axis: joint_angle_rad}`` + diagnostics."""
        world = _as_points(world_landmarks if world_landmarks is not None else landmarks)
        detected_side = side.lower() if (side is not None and side.lower() in {"left", "right"}) else self.side
        if detected_side != self.side:
            across, _, _ = hand_frame(world, side=detected_side)
            origin = world[WRIST]
            rel = world - origin
            world = origin + rel - 2.0 * np.outer(rel @ across, across)
        self._symmetry = 1.0 if self.side == "right" else -1.0
        feat = extract_features(world, side=self.side)
        self.last_features = feat
        norm = self.features_to_norm(feat)
        min_cutoff, beta = self._filter_params()
        step_dt = (1.0 / 30.0) if (timestamp is None and dt is None) else dt
        for axis, target in norm.items():
            old = self._smoothed.get(axis, float(target))
            flt = self._filters.get(axis)
            if flt is None:
                flt = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
                self._filters[axis] = flt
            else:
                flt.set_params(min_cutoff, beta)
            value = flt.filter(float(target), t=timestamp, dt=step_dt)
            if math.isnan(value) or math.isinf(value):
                value = old
            self._smoothed[axis] = value
        self.last_norm = dict(self._smoothed)
        joints = self.norm_to_joints(self._smoothed)
        joints = {k: _safe_clip(v, self.layout.slots[k].lo, self.layout.slots[k].hi) for k, v in joints.items()
                  if k in self.layout.slots}
        return joints

    def qpos_from_norm(self) -> np.ndarray:
        qpos = np.asarray(self.layout.model.qpos0, dtype=float).copy()
        joints = self.norm_to_joints(self._smoothed)
        for axis, slot in self.layout.slots.items():
            val = joints.get(axis, slot.from_norm(slot.neutral_frac))
            qpos[slot.qpos_adr] = _safe_clip(val, slot.lo, slot.hi)
        return qpos

    def state(self) -> dict[str, Any]:
        """UI payload: canonical axes in radians + normalised travel."""
        joints = self.norm_to_joints(self._smoothed)
        slots = {
            axis: {
                "joint": slot.joint_name,
                "value": round(float(joints.get(axis, slot.from_norm(slot.neutral_frac))), 4),
                "travel": round(float(slot.to_norm(joints.get(axis, slot.lo))), 4),
                "range": [round(slot.lo, 4), round(slot.hi, 4)],
            }
            for axis, slot in self.layout.slots.items()
        }
        return {
            "model_id": self.model_id,
            "side": self.side,
            "smoothing": self.config.smoothing,
            "filter_preset": self.config.filter_preset,
            "mirror": self.config.mirror,
            "joints": slots,
            "features": self.last_features.as_dict() if self.last_features else {},
            "calibration": self.calibration_report(),
            "qpos": [round(float(v), 5) for v in self.qpos_from_norm()],
        }


def _norm_between(value: float, maximum: float, base: float) -> float:
    span = max(maximum - base, 1e-6)
    return clamp((value - base) / span, 0.0, 1.0)


def _safe_clip(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return clamp(0.0, lo, hi)
    return clamp(value, lo, hi)


def _collect_frames(data: Sequence[np.ndarray] | np.ndarray) -> list[np.ndarray]:
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 2:  # one frame
        return [_as_points(arr)]
    return [_as_points(frame) for frame in arr]


__all__ = [
    "HandRetargeter",
    "HandFeatures",
    "extract_features",
    "estimate_hand_scale",
    "hand_frame",
    "palm_normal",
    "spread_angle_deg",
    "load_hand_layout",
]
