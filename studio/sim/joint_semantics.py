"""Map wildly different joint naming styles onto one semantic vocabulary.

The same physical joint is written as ``right_shoulder_pitch_joint`` (Robotera
L7 / Unitree G1), ``shoulder_pitch_r``, ``r_shoulder_pitch``, ``j_r_shoulder_pitch``,
``Left_Shoulder_Pitch`` (Booster), ``FL_thigh_joint`` (Go2), ``LF_HFE``
(ANYmal), ``fl_hx`` (Spot), ``left/elbow`` (ALOHA) or ``right_hand_index_mcp1_joint``
(XHAND).  Presets, natural language parsing and the Chinese joint sliders all
need the same answer to "which joint is the right elbow", so the parsing lives
here once.

Nothing in this module imports MuJoCo: it is pure string work, which keeps it
cheap enough to call from the event loop and easy to unit test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# --------------------------------------------------------------------------
# vocabulary
# --------------------------------------------------------------------------
SIDES = ("left", "right")
SIDE_LABEL = {"left": "左", "right": "右", "": ""}

#: ``fl`` = front-left, ``rh`` = rear/hind-right, ``lf``/``rf`` likewise.
SIDE_TOKENS: dict[str, str] = {
    "l": "left", "left": "left", "lf": "left", "lh": "left", "fl": "left", "hl": "left", "rl": "left",
    "r": "right", "right": "right", "rf": "right", "rh": "right", "fr": "right", "hr": "right", "rr": "right",
}
PAIR_TOKENS: dict[str, str] = {
    "f": "front", "front": "front", "fl": "front", "fr": "front", "lf": "front", "rf": "front",
    "h": "rear", "rear": "rear", "back": "rear", "hl": "rear", "hr": "rear", "rl": "rear", "rr": "rear",
    "lh": "rear", "rh": "rear",
}

FINGER_TOKENS: dict[str, str] = {
    "thumb": "thumb", "th": "thumb", "pollex": "thumb",
    "index": "index", "if": "index", "ff": "index", "index_finger": "index",
    "mid": "middle", "middle": "middle", "mf": "middle",
    "ring": "ring", "rf": "ring",
    "pinky": "little", "little": "little", "pinkie": "little", "lf": "little",
}
#: spelled-out finger words are unambiguous even without a phalanx token
FINGER_WORDS = {"thumb", "index", "middle", "ring", "pinky", "little"}
FINGER_LABEL = {"thumb": "拇指", "index": "食指", "middle": "中指", "ring": "无名指", "little": "小指"}

PART_TOKENS = {
    "mcp0": "mcp0", "mcp1": "mcp1", "mcp": "mcp", "metacarpal": "mcp",
    "pip": "pip", "dip": "dip", "ip": "ip", "cmc": "cmc", "axl": "axl", "ipl": "ipl",
    "rot": "rot", "rota": "rot", "bend": "flex", "flex": "flex", "abduction": "spread",
    "ltspalm": "palm", "palm": "palm", "knuckle": "knuckle",
    "j0": "j0", "j1": "j1", "j2": "j2", "j3": "j3",
}
PART_LABEL = {
    "mcp0": "掌指外展", "mcp1": "掌指弯曲", "mcp": "掌指", "pip": "近节", "dip": "远节",
    "ip": "指间", "cmc": "腕掌", "axl": "对掌", "ipl": "指间", "rot": "旋转", "flex": "弯曲",
    "spread": "外展", "palm": "掌部", "knuckle": "指根", "j0": "根部", "j1": "近节",
    "j2": "中节", "j3": "指尖",
}

AXIS_TOKENS: dict[str, str] = {
    "pitch": "pitch", "roll": "roll", "yaw": "yaw",
    "x": "pitch", "y": "roll", "z": "yaw",
    "angle": "pitch", "rotate": "roll", "rotation": "roll", "twist": "roll",
}
AXIS_LABEL = {"pitch": "前后", "roll": "左右", "yaw": "旋转", "": "关节"}

BODY_ROLE_WORDS: dict[str, str] = {
    "shoulder": "shoulder", "scapula": "shoulder", "clavicle": "shoulder", "arm": "arm",
    "elbow": "elbow", "forearm": "elbow", "wrist": "wrist", "hand": "wrist",
    "hip": "hip", "thigh": "hip_pitch", "leg": "hip", "calf": "knee", "shin": "knee",
    "knee": "knee", "ankle": "ankle", "tarsus": "ankle", "foot": "foot",
    "waist": "waist", "torso": "waist", "spine": "waist",
    "neck": "head", "head": "head", "aahead": "head",
    "finger": "gripper", "gripper": "gripper", "claw": "gripper",
    # quadruped abbreviations
    "haa": "hip_roll", "hfe": "hip_pitch", "kfe": "knee",
    "hx": "hip_pitch", "hy": "hip_roll", "kn": "knee",
}
BODY_LABEL = {
    "shoulder": "肩", "elbow": "肘", "wrist": "腕", "hip": "髋", "knee": "膝",
    "ankle": "踝", "foot": "脚", "waist": "腰", "head": "头", "gripper": "夹爪",
    "arm": "臂", "leg": "腿",
}

#: franka_panda names its 7 arm joints ``joint1``..``joint7``.
FRANKA_ROLES = {
    "joint1": "shoulder_yaw", "joint2": "shoulder_pitch", "joint3": "shoulder_roll",
    "joint4": "elbow_pitch", "joint5": "wrist_yaw", "joint6": "wrist_pitch",
    "joint7": "wrist_roll",
}

#: mechanical parts without a semantic role of their own (Cassie, etc.)
EXTRA_LABEL = {
    "heel": "脚跟弹簧", "spring": "弹簧", "plantar": "足底连杆", "rod": "连杆",
    "crank": "曲柄", "achilles": "跟腱", "tendon": "腱", "prop": "螺旋桨",
}

GROUP_ORDER = ("head", "left_arm", "right_arm", "waist", "left_leg", "right_leg", "hand", "other")
GROUP_LABEL = {
    "head": "头部", "left_arm": "左臂", "right_arm": "右臂", "waist": "腰部躯干",
    "left_leg": "左腿", "right_leg": "右腿", "hand": "手指", "other": "其他关节",
}

_DASH_RE = re.compile(r"[-/\s]+")
_SUFFIX_RE = re.compile(r"_joints?$")
_ALLEGRO_RE = re.compile(r"^(ff|mf|rf|lf|th)j([0-3])$")
_SHADOW_RE = re.compile(r"^(?:rh?_|right_hand_)?(ff|mf|rf|lf|th)j([1-5])$")
_SHADOW_WRJ_RE = re.compile(r"^(?:rh?_|right_hand_)?(wr)j([12])$")
_PART_RE = re.compile(r"^(mcp|pip|dip|joint)([0-9])$")
_JOINTN_RE = re.compile(r"^joint([1-7])$")


@dataclass(frozen=True)
class JointSemantics:
    """Canonical meaning of one joint name."""

    raw: str
    side: str = ""            # left | right | ""
    pair: str = ""            # front | rear | "" (quadrupeds / multi-legged)
    role: str = ""            # shoulder_pitch | knee | waist_yaw | thumb_mcp1 | gripper ...
    axis: str = ""            # pitch | roll | yaw | ""
    finger: str = ""          # thumb | index | middle | ring | little | ""
    part: str = ""            # mcp0 | mcp1 | pip | dip | flex | rot | j0 ...
    chain: str = ""           # arm | leg | head | waist | hand | ""

    @property
    def body(self) -> str:
        """Body part prefix of :attr:`role` (``shoulder_pitch`` -> ``shoulder``)."""
        return self.role.split("_")[0] if self.role else ""

    @property
    def is_finger(self) -> bool:
        return bool(self.finger)

    def key(self) -> tuple[str, str]:
        """``(side, role)`` -- the lookup key presets and the NL engine use."""
        return self.side, self.role

    def as_dict(self) -> dict[str, str]:
        return {
            "name": self.raw, "side": self.side, "pair": self.pair, "role": self.role,
            "axis": self.axis, "finger": self.finger, "part": self.part, "chain": self.chain,
        }


def _split(name: str) -> list[str]:
    text = _DASH_RE.sub("_", str(name).strip().lower())
    text = _SUFFIX_RE.sub("", text)
    text = re.sub(r"^joint_", "", text)
    return [tok for tok in text.split("_") if tok]


def parse_joint(name: str) -> JointSemantics:
    """Parse one MuJoCo joint name into :class:`JointSemantics`."""
    raw = str(name or "")
    text = _DASH_RE.sub("_", raw.strip().lower())
    tokens = _split(raw)

    # 1) franka-style ``joint1``..``joint7``
    m = _JOINTN_RE.match(re.sub(r"_joint$", "", text))
    if m:
        role = FRANKA_ROLES[f"joint{m.group(1)}"]
        return JointSemantics(raw, role=role, axis=role.split("_")[-1], chain="arm")

    # 2) allegro / shadow style ``ffj0`` / ``rh_FFJ3`` / ``rh_WRJ1``
    m = _ALLEGRO_RE.match(text) or _SHADOW_RE.match(text)
    if m:
        finger = FINGER_TOKENS.get(m.group(1), "")
        return JointSemantics(raw, side=_detect_side(tokens), role=f"{finger}_j{m.group(2)}",
                              finger=finger, part=f"j{m.group(2)}", chain="hand")
    m = _SHADOW_WRJ_RE.match(text)
    if m:
        # shadow wrist: WRJ1 = flex, WRJ2 = deviation
        role = "wrist_pitch" if m.group(2) == "1" else "wrist_roll"
        return JointSemantics(raw, side=_detect_side(tokens), role=role,
                              axis=role.split("_")[-1], chain="hand")

    # 3) finger joints: a finger word next to a phalanx word
    finger = ""
    part = ""
    spelled = False
    for tok in tokens:
        if not finger and tok in FINGER_TOKENS:
            finger = FINGER_TOKENS[tok]
            spelled = tok in FINGER_WORDS
        if not part and tok in PART_TOKENS:
            part = PART_TOKENS[tok]
        if not part:
            mm = _PART_RE.match(tok)
            if mm:
                part = {"mcp": "mcp", "pip": "pip", "dip": "dip", "joint": "j"}[mm.group(1)] + mm.group(2)
    if finger and (part or spelled):
        side = _detect_side(tokens)
        part = part or "mcp"
        return JointSemantics(raw, side=side, role=f"{finger}_{part}", finger=finger,
                              part=part, chain="hand")
    if part in ("palm", "knuckle") and not finger:
        return JointSemantics(raw, side=_detect_side(tokens), role=f"palm_{part}",
                              part=part, chain="hand")

    # 4) body joints
    side = _detect_side(tokens)
    pair = _detect_pair(tokens)
    body = ""
    axis = ""
    for tok in tokens:
        if tok in SIDE_TOKENS or tok in PAIR_TOKENS:
            continue
        if tok in AXIS_TOKENS and not axis:
            axis = AXIS_TOKENS[tok]
        if not body and tok in BODY_ROLE_WORDS:
            body = BODY_ROLE_WORDS[tok]
    if not body and text in ("waist", "torso", "spine"):
        body = "waist"
    if not body and text in ("head", "neck"):
        body = "head"

    role = _role(body, axis, pair, tokens)
    if not axis and role:
        tail = role.split("_")[-1]
        axis = tail if tail in AXIS_LABEL else ""
    chain = ""
    if role:
        head = role.split("_")[0]
        chain = {"shoulder": "arm", "elbow": "arm", "wrist": "arm", "arm": "arm",
                 "hip": "leg", "knee": "leg", "ankle": "leg", "foot": "leg", "leg": "leg",
                 "waist": "waist", "head": "head", "gripper": "hand", "palm": "hand"}.get(head, "")
        if head == "waist" and side:  # ALOHA-style per-arm "waist" turret
            chain = "arm"
    return JointSemantics(raw, side=side, pair=pair, role=role, axis=axis, chain=chain)


def _detect_side(tokens: list[str]) -> str:
    for tok in tokens:
        if tok in SIDE_TOKENS:
            return SIDE_TOKENS[tok]
    return ""


def _detect_pair(tokens: list[str]) -> str:
    for tok in tokens:
        if tok in PAIR_TOKENS:
            return PAIR_TOKENS[tok]
    return ""


def _role(body: str, axis: str, pair: str, tokens: list[str]) -> str:
    if not body:
        # a bare ``pitch``/``yaw`` with no body part: nothing sensible to guess
        return ""
    if body in ("hip_pitch", "hip_roll", "knee", "foot", "gripper"):
        return body
    if body == "arm":
        # ``left_arm_yaw_joint`` is the shoulder yaw of the L7 / STAR1 arm
        return f"shoulder_{axis or 'yaw'}"
    if body == "waist":
        return f"waist_{axis or 'yaw'}"
    if body == "head":
        return f"head_{axis or 'pitch'}"
    if body in ("shoulder", "elbow", "wrist"):
        if body == "elbow" and not axis:
            return "elbow_pitch"
        if body == "shoulder" and not axis:
            return "shoulder_pitch"
        return f"{body}_{axis or 'pitch'}"
    if body == "ankle":
        return f"ankle_{axis or 'pitch'}"
    if body == "hip":
        # ``left_leg_roll_joint`` == hip roll; a bare ``hip`` is the pitch joint,
        # except on quadrupeds where it is the abduction (roll) joint.
        if axis:
            return f"hip_{axis}"
        return "hip_roll" if pair else "hip_pitch"
    return body


def group_for(sem: JointSemantics, robot_type: str = "") -> str:
    """Chinese slider group key for one joint."""
    if robot_type == "hand":
        return "hand"
    if sem.finger or sem.chain == "hand":
        return "hand"
    if sem.chain == "head":
        return "head"
    if sem.chain == "waist":
        return "waist"
    if sem.chain == "leg":
        return f"{sem.side}_leg" if sem.side else "other"
    if sem.chain == "arm":
        if sem.side:
            return f"{sem.side}_arm"
        return "right_arm" if robot_type in ("arm_drone",) else "other"
    return "other"


def label_zh(sem: JointSemantics) -> str:
    """Short, readable Chinese label (no model-specific jargon)."""
    side = SIDE_LABEL.get(sem.side, "")
    if sem.finger:
        finger = FINGER_LABEL.get(sem.finger, sem.finger)
        part = PART_LABEL.get(sem.part, sem.part)
        prefix = f"{side}手" if side else "手部"
        return f"{prefix} · {finger}{part}"
    if sem.role == "gripper":
        return f"{side}夹爪" if side else "夹爪"
    if sem.role.startswith("palm"):
        return f"{side}手掌" if side else "手掌"
    body = sem.body
    name = BODY_LABEL.get(body, body)
    if sem.role in ("hip_pitch", "hip_roll", "knee", "foot"):
        if sem.role == "knee":
            return f"{side}膝 · 弯曲"
        if sem.role == "foot":
            return f"{side}脚"
        axis = {"hip_pitch": "前后", "hip_roll": "左右"}.get(sem.role, "")
        return f"{side}{name} · {axis}"
    axis = AXIS_LABEL.get(sem.axis, "")
    if name:
        return f"{side}{name} · {axis}"
    lowered = sem.raw.lower()
    for needle, text in EXTRA_LABEL.items():
        if needle in lowered:
            return f"{side}{text}"
    return sem.raw


def is_finger_joint(name: str) -> bool:
    return bool(parse_joint(name).finger)


__all__ = [
    "AXIS_LABEL", "FINGER_LABEL", "GROUP_LABEL", "GROUP_ORDER", "JointSemantics",
    "PART_LABEL", "group_for", "is_finger_joint", "label_zh", "parse_joint",
]
