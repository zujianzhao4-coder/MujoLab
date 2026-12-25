"""Build a self-contained, MJX-accelerated primitive-collision XML for Robotera L7.

Reads all kinematic transforms, inertias, joint limits, actuators, and IMU sensors
directly from ``models/robotera/l7/l7_29dof_neck_fixed.xml`` so physical dynamics
match the original model 1:1 while replacing heavy STL mesh collisions with fast,
MJX-compatible primitive geoms (boxes, capsules, spheres).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_XML = ROOT_DIR / "models" / "robotera" / "l7" / "l7_29dof_neck_fixed.xml"
OUT_XML = ROOT_DIR / "rl_lab" / "assets" / "l7_mjx.xml"

# Collision bitmasks:
#   bit 0 (1): floor plane
#   bit 1 (2): left foot sole
#   bit 2 (4): right foot sole
#   bit 3 (8): body/limb primitives (collide with floor on fall; no internal spam)
BODY_PRIMITIVES: dict[str, list[dict[str, str]]] = {
    "pelvis": [
        {
            "name": "pelvis_col",
            "type": "box",
            "pos": "-0.032 0 -0.078",
            "size": "0.085 0.135 0.058",
            "contype": "8",
            "conaffinity": "1",
            "rgba": "0.86 0.88 0.92 1",
        },
    ],
    "left_hip_pitch_link": [
        {
            "name": "left_thigh_col",
            "type": "capsule",
            "fromto": "0 0 -0.04 0 0 -0.32",
            "size": "0.052",
            "contype": "8",
            "conaffinity": "1",
            "rgba": "0.35 0.39 0.46 1",
        },
    ],
    "left_knee_link": [
        {
            "name": "left_shin_col",
            "type": "capsule",
            "fromto": "0 0 -0.04 0 0 -0.32",
            "size": "0.044",
            "contype": "8",
            "conaffinity": "1",
            "rgba": "0.35 0.39 0.46 1",
        },
    ],
    "left_ankle_roll_link": [
        # Exact sole match measured from left_ankle_roll_link.STL:
        # body-frame x in [-0.0856, 0.1644], y in [-0.0504, 0.0505], z in [-0.0680, -0.0239]
        {
            "name": "left_foot",
            "type": "box",
            "pos": "0.0394 0 -0.0460",
            "size": "0.125 0.0505 0.0220",
            "contype": "2",
            "conaffinity": "5",  # collides with floor (1) + right foot (4)
            "condim": "3",
            "friction": "1.0 0.005 0.0001",
            "solref": "0.02 1.0",
            "solimp": "0.9 0.95 0.001",
            "rgba": "0.15 0.39 0.92 1",
        },
    ],
    "right_hip_pitch_link": [
        {
            "name": "right_thigh_col",
            "type": "capsule",
            "fromto": "0 0 -0.04 0 0 -0.32",
            "size": "0.052",
            "contype": "8",
            "conaffinity": "1",
            "rgba": "0.35 0.39 0.46 1",
        },
    ],
    "right_knee_link": [
        {
            "name": "right_shin_col",
            "type": "capsule",
            "fromto": "0 0 -0.04 0 0 -0.32",
            "size": "0.044",
            "contype": "8",
            "conaffinity": "1",
            "rgba": "0.35 0.39 0.46 1",
        },
    ],
    "right_ankle_roll_link": [
        {
            "name": "right_foot",
            "type": "box",
            "pos": "0.0394 0 -0.0460",
            "size": "0.125 0.0505 0.0220",
            "contype": "4",
            "conaffinity": "3",  # collides with floor (1) + left foot (2)
            "condim": "3",
            "friction": "1.0 0.005 0.0001",
            "solref": "0.02 1.0",
            "solimp": "0.9 0.95 0.001",
            "rgba": "0.05 0.58 0.53 1",
        },
    ],
    "torso_link": [
        {
            "name": "torso_col",
            "type": "box",
            "pos": "0.005 0 0.25",
            "size": "0.11 0.15 0.20",
            "contype": "8",
            "conaffinity": "1",
            "rgba": "0.92 0.94 0.97 1",
        },
        {
            "name": "head_vis",
            "type": "sphere",
            "pos": "0.03 0 0.59",
            "size": "0.095",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.92 0.94 0.97 1",
        },
    ],
    "left_shoulder_roll_link": [
        {
            "name": "left_upper_arm_vis",
            "type": "capsule",
            "fromto": "0 0 -0.02 0 0 -0.27",
            "size": "0.040",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.85 0.88 0.92 1",
        },
    ],
    "left_elbow_pitch_link": [
        {
            "name": "left_forearm_vis",
            "type": "capsule",
            "fromto": "0 0 -0.02 0 0 -0.24",
            "size": "0.033",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.85 0.88 0.92 1",
        },
    ],
    "right_shoulder_roll_link": [
        {
            "name": "right_upper_arm_vis",
            "type": "capsule",
            "fromto": "0 0 -0.02 0 0 -0.27",
            "size": "0.040",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.85 0.88 0.92 1",
        },
    ],
    "right_elbow_pitch_link": [
        {
            "name": "right_forearm_vis",
            "type": "capsule",
            "fromto": "0 0 -0.02 0 0 -0.24",
            "size": "0.033",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.85 0.88 0.92 1",
        },
    ],
}


def _strip_geoms_and_inject_primitives(body_elem: ET.Element) -> None:
    """Recursively replace all STL/original geoms with fast primitive geoms."""
    bname = body_elem.attrib.get("name", "")
    # Remove existing geoms in this body
    for child in list(body_elem):
        if child.tag == "geom":
            body_elem.remove(child)
        elif child.tag == "body":
            _strip_geoms_and_inject_primitives(child)

    # Inject clean primitives right after <inertial>/<joint>/<site>
    prims = BODY_PRIMITIVES.get(bname, [])
    insert_idx = 0
    for idx, child in enumerate(body_elem):
        if child.tag in ("inertial", "joint", "site"):
            insert_idx = idx + 1
    for offset, attrs in enumerate(prims):
        geom = ET.Element("geom", attrs)
        body_elem.insert(insert_idx + offset, geom)


def build_l7_mjx_xml(src: Path = SRC_XML, out: Path = OUT_XML) -> Path:
    raw = src.read_text(encoding="utf-8")
    # Fix missing space between attributes in original L7 XML (line 158: range="-0.31 0.31"class="ankle")
    raw = re.sub(r'(")(class=)', r'\1 \2', raw)
    root = ET.fromstring(raw)
    root.attrib["model"] = "l7_29dof_mjx"

    # Compiler: no external mesh files needed
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib["angle"] = "radian"
        compiler.attrib["autolimits"] = "true"

    # Option: MJX-optimized Newton solver at 500 Hz (dt=0.002)
    option = root.find("option")
    if option is not None:
        option.attrib.clear()
        option.attrib.update(
            {
                "timestep": "0.002",
                "iterations": "4",
                "ls_iterations": "8",
                "solver": "Newton",
                "gravity": "0 0 -9.81",
            }
        )
        for child in list(option):
            option.remove(child)
        ET.SubElement(option, "flag", {"eulerdamp": "disable"})

    # Remove mesh <asset> blocks (keep only groundplane texture/material)
    for asset in list(root.findall("asset")):
        if asset.find("mesh") is not None:
            root.remove(asset)

    # Merge multiple <worldbody> blocks and replace body geoms
    worldbodies = list(root.findall("worldbody"))
    main_wb = worldbodies[0]
    for extra_wb in worldbodies[1:]:
        for child in list(extra_wb):
            main_wb.append(child)
        root.remove(extra_wb)

    # Set floor collision explicitly
    for geom in main_wb.findall("geom"):
        if geom.attrib.get("name") == "floor":
            geom.attrib.update(
                {
                    "contype": "1",
                    "conaffinity": "15",
                    "condim": "3",
                    "friction": "1.0 0.005 0.0001",
                }
            )

    # Adjust pelvis spawn height so foot soles touch z=0.002m cleanly
    # Original pelvis z=0.977054 had foot sole min_z = 0.0625m -> standing z = 0.9165m
    pelvis = main_wb.find("body[@name='pelvis']")
    if pelvis is None:
        raise RuntimeError("Missing pelvis body in L7 XML")
    pelvis.attrib["pos"] = "0.0 0.0 0.9165"
    pelvis.attrib["quat"] = "1 0 0 0"  # Face +X cleanly (policy is yaw-invariant via projected gravity)
    _strip_geoms_and_inject_primitives(pelvis)

    # Keep only essential IMU + foot sensors (fast in MJX; avoids 87 redundant actuator sensors)
    sensor = root.find("sensor")
    if sensor is not None:
        keep_tags = {"framequat", "framepos", "gyro", "velocimeter", "accelerometer"}
        for child in list(sensor):
            if child.tag not in keep_tags:
                sensor.remove(child)

    # Add a home keyframe (36 qpos: 7 freejoint + 29 hinges)
    keyframe = ET.SubElement(root, "keyframe")
    qpos_home = "0 0 0.9165 1 0 0 0 " + " ".join(["0"] * 29)
    ET.SubElement(keyframe, "key", {"name": "home", "qpos": qpos_home})

    ET.indent(root, space="  ")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out


if __name__ == "__main__":
    out_path = build_l7_mjx_xml()
    print(f"Generated MJX XML: {out_path} ({out_path.stat().st_size} bytes)")
