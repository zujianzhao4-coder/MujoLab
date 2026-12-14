"""Read a MuJoCo hand model and expose a canonical joint layout.

The retargeter never hard-codes joint names per vendor: it inspects the real
``MjModel`` (``jnt_names`` / ``jnt_range``) and maps the canonical slider axes

    thumb.mcp0 / thumb.mcp1 / thumb.pip
    index|mid|ring|pinky . mcp0 / mcp1 / pip / dip
    palm

onto whatever joints the model actually has. Supported out of the box:

* ``robotera_xhand_right`` / ``robotera_xhand_left`` (XHAND1 Pro-U, 20 joints)
* ``shadow_hand`` (Shadow Dexterous Hand via MuJoCo Menagerie, 24 joints)
* ``robotera_star1`` is *not* a standalone hand, but its ``*_hand_*`` joints
  are picked up by the same prefix rules when it is used as a hand source.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from studio.core.config import MODELS_DIR, ROOT_DIR
from studio.core.registry import MODEL_BY_ID

FINGERS = ("index", "mid", "ring", "pinky")
CANONICAL_AXES = tuple(f"{f}.{seg}" for f in FINGERS for seg in ("mcp0", "mcp1", "pip", "dip")) + (
    "thumb.mcp0",
    "thumb.mcp1",
    "thumb.pip",
    "palm",
)

XHAND_RE = re.compile(
    r"^(?P<side>left|right)_hand_(?P<finger>thumb|index|mid|ring|pinky)"
    r"_(?P<seg>mcp0|mcp1|pip|dip)_joint$"
)
XHAND_PALM_RE = re.compile(r"^(?P<side>left|right)_hand_ltspalm_joint$")
SHADOW_RE = re.compile(r"^(?P<prefix>rh|lf)_(?P<finger>FF|MF|RF|LF|TH)(?P<j>J\d)$")
SHADOW_PALM_RE = re.compile(r"^(?P<prefix>rh|lf)_WRJ\d$")
STAR_RE = re.compile(
    r"^(?P<side>left|right)_hand_(?P<finger>thumb|index|mid|ring|pinky)_(?P<seg>[a-z0-9_]+)$"
)

SHADOW_FINGER = {"FF": "index", "MF": "mid", "RF": "ring", "LF": "pinky", "TH": "thumb"}
SHADOW_SEG = {
    "J1": "dip",  # distal
    "J2": "pip",  # middle
    "J3": "mcp1",  # proximal (knuckle flexion)
    "J4": "mcp0",  # knuckle ab/adduction
    "J5": "palm",  # little-finger metacarpal, grafted onto the palm axis
}


@dataclass
class JointSlot:
    """One canonical axis bound to a real joint of the model."""

    axis: str
    joint_name: str
    qpos_adr: int
    lo: float
    hi: float
    scale: float = 1.0

    @property
    def neutral_frac(self) -> float:
        """Neutral hand position: 0.0 rad pushed into this joint's own range."""
        return float(np.clip((0.0 - self.lo) / (self.hi - self.lo), 0.0, 1.0))

    def to_norm(self, q: float) -> float:
        return float(np.clip((q - self.lo) / (self.hi - self.lo), 0.0, 1.0))

    def from_norm(self, frac: float) -> float:
        return float(np.clip(self.lo + float(np.clip(frac, 0.0, 1.0)) * (self.hi - self.lo), self.lo, self.hi))


@dataclass
class HandLayout:
    """Canonical joint layout of a concrete MuJoCo hand model."""

    model_id: str
    path: Path
    model: Any
    side: str
    slots: dict[str, JointSlot] = field(default_factory=dict)
    unmapped: list[str] = field(default_factory=list)

    @property
    def nq(self) -> int:
        return int(self.model.nq)

    @property
    def joint_names(self) -> list[str]:
        return [self.slots[a].joint_name for a in CANONICAL_AXES if a in self.slots]

    def describe(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "side": self.side,
            "nq": self.nq,
            "joints": {
                axis: {
                    "joint": s.joint_name,
                    "range": [round(s.lo, 4), round(s.hi, 4)],
                    "neutral_frac": round(s.neutral_frac, 4),
                }
                for axis, s in self.slots.items()
            },
            "unmapped": self.unmapped,
        }

    def qpos_from_norm(self, norm: dict[str, float]) -> np.ndarray:
        """Convert canonical 0..1 positions into a full ``qpos`` vector."""
        qpos = np.zeros(self.nq, dtype=float)
        for axis, slot in self.slots.items():
            qpos[slot.qpos_adr] = slot.from_norm(norm.get(axis, slot.neutral_frac) * slot.scale)
        return qpos


def _joint_names(model: Any) -> list[str]:
    names = []
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        names.append(name or f"jnt_{j}")
    return names


def _joint_limits(model: Any, j: int) -> tuple[float, float]:
    if int(model.jnt_limited[j]) == 1:
        lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
        return lo, hi
    lo = float(model.jnt_range[j, 0])
    hi = float(model.jnt_range[j, 1])
    if hi <= lo:  # unlimited joint: invent a generous range so normalisation works
        lo, hi = -np.pi, np.pi
    return lo, hi


def resolve_hand_model_path(model_id: str, models_dir: Path | None = None) -> Path:
    """Look the hand model up through :mod:`studio.core.registry`."""
    spec = MODEL_BY_ID.get(model_id)
    if spec is None:
        raise KeyError(f"未知模型: {model_id}")
    return spec.path


SUPPORTED_HANDS = ("robotera_xhand_right", "robotera_xhand_left", "shadow_hand", "robotera_star1")


def detect_side(joint_names: list[str]) -> str:
    joined = " ".join(joint_names)
    if re.search(r"\bleft_", joined):
        return "left"
    if re.search(r"\bright_", joined):
        return "right"
    if re.search(r"\blf_", joined):
        return "left"
    if re.search(r"\brh_", joined):
        return "right"
    return "right"


def load_hand_layout(model_id: str, xml_path: Path | None = None) -> HandLayout:
    """Build the canonical layout for one of the supported hands."""
    path = Path(xml_path) if xml_path else resolve_hand_model_path(model_id)
    model = mujoco.MjModel.from_xml_path(str(path))
    names = _joint_names(model)
    side = detect_side(names)
    layout = HandLayout(model_id=model_id, path=path, model=model, side=side)

    def bind(axis: str, j: int, scale: float = 1.0) -> None:
        if axis in layout.slots:
            return
        lo, hi = _joint_limits(model, j)
        layout.slots[axis] = JointSlot(
            axis=axis,
            joint_name=names[j],
            qpos_adr=int(model.jnt_qposadr[j]),
            lo=lo,
            hi=hi,
            scale=scale,
        )

    matched: set[int] = set()

    # --- XHAND1 Pro-U -----------------------------------------------------
    for j, name in enumerate(names):
        m = XHAND_RE.match(name)
        if m:
            if m["side"] != side:
                continue
            reb = "middle" if m["finger"] == "mid" else m["finger"]
            axis = f"{'mid' if reb == 'middle' else reb}.{m['seg']}"
            bind(axis, j)
            matched.add(j)
            continue
        m = XHAND_PALM_RE.match(name)
        if m and m["side"] == side:
            bind("palm", j)
            matched.add(j)

    # --- Shadow Dexterous Hand -------------------------------------------
    lfj5_joint: int | None = None
    for j, name in enumerate(names):
        m = SHADOW_RE.match(name)
        if not m or m["prefix"] != side[:1] + "h":
            continue
        finger = SHADOW_FINGER[m["finger"]]
        seg = SHADOW_SEG.get(m["j"])
        if seg is None:
            continue
        if finger == "pinky" and m["j"] == "J5":
            lfj5_joint = j
            continue
        if seg == "dip" and finger == "thumb":
            axis = "thumb.pip"  # Shadow's thumb has no DIP: J1 is the IP joint
        else:
            axis = f"{finger}.{seg}"
        bind(axis, j)
        matched.add(j)

    for j, name in enumerate(names):
        if SHADOW_PALM_RE.match(name):
            # Wrist joints act as the palm anchor: neutral mid-travel.
            bind("palm", j)
            matched.add(j)
            break

    # --- STAR1 hand (integrated in the humanoid) -------------------------
    if not layout.slots:
        for j, name in enumerate(names):
            m = STAR_RE.match(name)
            if not m or m["side"] != side:
                continue
            finger, seg = m["finger"], m["seg"]
            if finger == "thumb":
                axis = {"bend": "thumb.pip", "rota_joint1": "thumb.mcp0", "rota_joint2": "thumb.mcp1"}.get(seg)
            elif seg == "bend":
                axis = f"{finger}.mcp0"
            elif seg == "joint1":
                axis = f"{finger}.mcp1"
            elif seg == "joint2":
                axis = f"{finger}.pip"
            else:
                axis = None
            if axis:
                bind(axis, j)
                matched.add(j)

    layout.unmapped = [n for j, n in enumerate(names) if j not in matched]
    return layout


def available_hand_models() -> list[dict[str, Any]]:
    out = []
    for mid in SUPPORTED_HANDS:
        try:
            layout = load_hand_layout(mid)
        except Exception as exc:  # pragma: no cover - missing asset
            out.append({"model_id": mid, "error": str(exc)})
            continue
        out.append(
            {
                "model_id": mid,
                "side": layout.side,
                "nq": layout.nq,
                "axes": sorted(layout.slots),
                "path": str(Path(layout.path).relative_to(ROOT_DIR)) if str(layout.path).startswith(str(ROOT_DIR)) else str(layout.path),
            }
        )
    return out


if __name__ == "__main__":  # pragma: no cover - manual inspection helper
    import json

    print(json.dumps(available_hand_models(), ensure_ascii=False, indent=2))
