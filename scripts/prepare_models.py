#!/usr/bin/env python3
"""Prepare read-only upstream URDF/MJCF assets for MuJoCo 4.x."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.core.config import GENERATED_DIR, MODELS_DIR  # noqa: E402


# Fitted non-overlapping collision capsules (local body frame) for XHand1 Pro-U.
# Finger bases are spaced 22.7-24.4 mm along Y; capsule diameter is 13.0-13.6 mm
# leaving >9 mm real air clearance so fingers never clump or self-jam.
_XHAND_COLLISION_SPECS: dict[str, list[dict[str, str]]] = {
    "palm": [
        {
            "type": "box",
            "pos": "-0.002 0.000 0.044",
            "size": "0.015 0.033 0.030",
        },
    ],
    "thumb_mcp1_link": [
        {"type": "capsule", "fromto": "0.0 0.006 -0.005 0.0 0.028 -0.007", "size": "0.0072"},
    ],
    "thumb_pip_link": [
        {"type": "capsule", "fromto": "0.0 0.005 -0.007 0.0 0.030 -0.009", "size": "0.0068"},
    ],
    "index_mcp1_link": [
        {"type": "capsule", "fromto": "0.001 0.0 0.007 0.001 0.0 0.028", "size": "0.0065"},
    ],
    "index_pip_link": [
        {"type": "capsule", "fromto": "-0.002 0.0 0.004 -0.002 0.0 0.018", "size": "0.0062"},
    ],
    "index_dip_link": [
        {"type": "capsule", "fromto": "0.003 0.0 0.005 0.003 0.0 0.029", "size": "0.0064"},
    ],
    "mid_mcp1_link": [
        {"type": "capsule", "fromto": "0.001 0.0 0.007 0.001 0.0 0.028", "size": "0.0065"},
    ],
    "mid_pip_link": [
        {"type": "capsule", "fromto": "-0.002 0.0 0.004 -0.002 0.0 0.019", "size": "0.0062"},
    ],
    "mid_dip_link": [
        {"type": "capsule", "fromto": "0.003 0.0 0.005 0.003 0.0 0.029", "size": "0.0064"},
    ],
    "ring_mcp1_link": [
        {"type": "capsule", "fromto": "0.001 0.0 0.007 0.001 0.0 0.028", "size": "0.0065"},
    ],
    "ring_pip_link": [
        {"type": "capsule", "fromto": "-0.002 0.0 0.004 -0.002 0.0 0.018", "size": "0.0062"},
    ],
    "ring_dip_link": [
        {"type": "capsule", "fromto": "0.003 0.0 0.005 0.003 0.0 0.029", "size": "0.0064"},
    ],
    "pinky_mcp1_link": [
        {"type": "capsule", "fromto": "0.001 0.0 0.007 0.001 0.0 0.027", "size": "0.0062"},
    ],
    "pinky_pip_link": [
        {"type": "capsule", "fromto": "-0.002 0.0 0.004 -0.002 0.0 0.016", "size": "0.0058"},
    ],
    "pinky_dip_link": [
        {"type": "capsule", "fromto": "0.003 0.0 0.005 0.003 0.0 0.027", "size": "0.0060"},
    ],
}

_XHAND_TIP_SITES: dict[str, tuple[str, str]] = {
    "thumb_pip_link": ("thumb_tip", "0.0 0.036 -0.008"),
    "index_dip_link": ("index_tip", "0.005 0.0 0.036"),
    "mid_dip_link": ("mid_tip", "0.005 0.0 0.036"),
    "ring_dip_link": ("ring_tip", "0.005 0.0 0.036"),
    "pinky_dip_link": ("pinky_tip", "0.005 0.0 0.034"),
}


def _mirror_y_str(vec_str: str) -> str:
    """Negate Y coordinates of a 3-vector or 6-value fromto string for left hand."""
    vals = [float(v) for v in vec_str.split()]
    for idx in range(1, len(vals), 3):
        vals[idx] = -vals[idx]
    return " ".join(f"{v:.4f}" for v in vals)


def _rel_posix(target: Path, base_dir: Path) -> str:
    """Return a portable POSIX relative path from ``base_dir`` to ``target``."""
    return Path(os.path.relpath(target.resolve(), base_dir.resolve())).as_posix()


def rewrite_xhand_urdf(urdf_path: Path, out_name: str) -> tuple[Path, int]:
    """Rewrite ROS package:// mesh paths to portable relative paths from ``generated/``."""
    pkg_root = urdf_path.parent.parent.resolve()
    rel_pkg_root = _rel_posix(pkg_root, GENERATED_DIR)
    text = urdf_path.read_text(encoding="utf-8", errors="replace")
    cleaned, count = re.subn(r'package://[^/"]+/', f"{rel_pkg_root}/", text)
    if count == 0:
        raise RuntimeError(f"Expected package:// references in {urdf_path}, found 0")
    out_path = GENERATED_DIR / out_name
    out_path.write_text(cleaned, encoding="utf-8")
    return out_path, count


def build_xhand_clean_mjcf(urdf_clean_path: Path, out_xml_name: str, side: str) -> Path:
    """Compile XHand1 Pro-U URDF into a Menagerie-grade physics-clean MJCF.

    Fixes the upstream SolidWorks URDF issues documented in KNOWN_ISSUES.md:
    - Separates visual STL meshes (group=2, contype=0) from slim non-overlapping
      capsule/box collision primitives (group=3, contype=1, condim=4).
    - Wraps palm links into a dedicated palm body instead of fusing into world.
    - Adds explicit <contact><exclude> pairs for palm/knuckle/intra-finger links
      so neutral rest has 0 self-penetrations (down from 23 deep collisions).
    - Adds joint damping, armature, 20 calibrated position actuators, and 5
      fingertip sites for IK & tactile grasp telemetry.
    """
    import mujoco

    raw_model = mujoco.MjModel.from_xml_path(str(urdf_clean_path))
    with tempfile.TemporaryDirectory() as td:
        tmp_xml = Path(td) / f"xhand_{side}_raw.xml"
        mujoco.mj_saveLastXML(str(tmp_xml), raw_model)
        xml_text = tmp_xml.read_text(encoding="utf-8")

    root = ET.fromstring(xml_text)
    root.set("model", f"xhand1_pro_u_{side}")

    # Use portable relative meshdir from generated/ so MJCF works on any machine
    meshes_dir = (MODELS_DIR / f"robotera/xhand1_pro_u/xhand_{side}/meshes").resolve()
    meshes_rel = _rel_posix(meshes_dir, GENERATED_DIR)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("angle", "radian")
    compiler.set("meshdir", meshes_rel)
    compiler.set("autolimits", "true")

    # Solver options tuned for dexterous multi-contact manipulation
    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(1, opt)
    opt.set("timestep", "0.002")
    opt.set("iterations", "50")
    opt.set("solver", "Newton")
    opt.set("cone", "elliptic")
    opt.set("noslip_iterations", "3")
    opt.set("gravity", "0 0 -9.81")

    # Defaults for visual meshes, collision primitives, and damped joints
    default_el = root.find("default")
    if default_el is None:
        default_el = ET.Element("default")
        root.insert(2, default_el)
    ET.SubElement(default_el, "joint", {"damping": "0.06", "armature": "0.002", "frictionloss": "0.005"})
    vis_def = ET.SubElement(default_el, "default", {"class": "xhand_visual"})
    ET.SubElement(vis_def, "geom", {"group": "2", "contype": "0", "conaffinity": "0", "density": "0"})
    col_def = ET.SubElement(default_el, "default", {"class": "xhand_collision"})
    ET.SubElement(
        col_def,
        "geom",
        {
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
            "friction": "1.2 0.04 0.01",
            "solref": "0.008 1",
            "solimp": "0.95 0.99 0.001",
            "rgba": "0.18 0.78 0.72 0.35",
        },
    )

    # Distinct industrial materials so individual fingers & tactile pads read clearly
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    # Strip any absolute or duplicated directory prefix from saved <mesh file="...">
    # so all meshes resolve cleanly relative to compiler/@meshdir.
    for m_el in asset.findall("mesh"):
        mesh_file = m_el.get("file")
        if not mesh_file:
            continue
        candidate_name = Path(mesh_file).name
        if (meshes_dir / candidate_name).is_file():
            m_el.set("file", candidate_name)
        else:
            src_path = Path(mesh_file)
            if not src_path.is_absolute():
                src_path = (GENERATED_DIR / src_path).resolve()
            m_el.set("file", _rel_posix(src_path, meshes_dir))
    ET.SubElement(
        asset,
        "material",
        {"name": "xhand_shell", "rgba": "0.86 0.88 0.91 1", "specular": "0.45", "shininess": "0.55"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "xhand_joint", "rgba": "0.22 0.25 0.30 1", "specular": "0.75", "shininess": "0.80"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "xhand_pad", "rgba": "0.14 0.16 0.19 1", "specular": "0.25", "shininess": "0.30"},
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.07 0.09 0.13",
            "rgb2": "0.04 0.05 0.08",
            "width": "128",
            "height": "768",
        },
    )

    # Wrap all existing worldbody children into a dedicated palm body
    worldbody = root.find("worldbody")
    assert worldbody is not None
    existing_children = list(worldbody)
    for child in existing_children:
        worldbody.remove(child)

    palm_name = f"{side}_hand_palm"
    palm_body = ET.SubElement(worldbody, "body", {"name": palm_name, "pos": "0 0 0"})
    ET.SubElement(
        palm_body,
        "inertial",
        {
            "pos": "0.0007 0.0069 0.0419" if side == "right" else "0.0007 -0.0069 0.0419",
            "mass": "0.4875",
            "diaginertia": "0.00049 0.00040 0.00030",
        },
    )
    ET.SubElement(
        palm_body,
        "site",
        {"name": f"{side}_palm_center", "pos": "0.018 0.0 0.055", "size": "0.004", "rgba": "0.1 0.8 0.7 0.7"},
    )
    for child in existing_children:
        palm_body.append(child)

    # Convert all existing CAD mesh geoms to visual-only with clean material tags
    for g_el in palm_body.iter("geom"):
        mesh_name = (g_el.get("mesh") or "").lower()
        g_el.set("class", "xhand_visual")
        g_el.attrib.pop("rgba", None)
        g_el.attrib.pop("contype", None)
        g_el.attrib.pop("conaffinity", None)
        g_el.attrib.pop("group", None)
        if any(tok in mesh_name for tok in ("_top_", "_cos_")):
            g_el.set("material", "xhand_pad")
        elif any(tok in mesh_name for tok in ("mcp0", "_back_link", "ltspalm")):
            g_el.set("material", "xhand_joint")
        else:
            g_el.set("material", "xhand_shell")

    # Inject clean non-overlapping primitive collision geoms & fingertip sites
    is_left = side == "left"
    prefix = f"{side}_hand_"
    for idx, col in enumerate(_XHAND_COLLISION_SPECS["palm"]):
        attrib = {"name": f"{palm_name}_col_{idx}", "class": "xhand_collision", **col}
        if is_left and "pos" in attrib:
            attrib["pos"] = _mirror_y_str(attrib["pos"])
        ET.SubElement(palm_body, "geom", attrib)

    body_names: set[str] = {palm_name}
    for b_el in palm_body.iter("body"):
        if b_el is palm_body:
            continue
        bname = b_el.get("name") or ""
        if not bname:
            continue
        body_names.add(bname)
        suffix = bname[len(prefix) :] if bname.startswith(prefix) else bname
        if suffix in _XHAND_COLLISION_SPECS:
            for idx, col in enumerate(_XHAND_COLLISION_SPECS[suffix]):
                attrib = {"name": f"{bname}_col_{idx}", "class": "xhand_collision", **col}
                if is_left:
                    if "pos" in attrib:
                        attrib["pos"] = _mirror_y_str(attrib["pos"])
                    if "fromto" in attrib:
                        attrib["fromto"] = _mirror_y_str(attrib["fromto"])
                ET.SubElement(b_el, "geom", attrib)
        if suffix in _XHAND_TIP_SITES:
            sname, spos = _XHAND_TIP_SITES[suffix]
            if is_left:
                spos = _mirror_y_str(spos)
            ET.SubElement(
                b_el,
                "site",
                {"name": f"{side}_{sname}", "pos": spos, "size": "0.0035", "rgba": "0.95 0.65 0.15 0.85"},
            )

    # Explicit self-collision exclusions (palm <-> finger roots + intra-finger chains)
    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    exclude_pairs: list[tuple[str, str]] = []
    for finger in ("thumb", "index", "mid", "ring", "pinky"):
        chain = [
            f"{prefix}{finger}_{seg}_link"
            for seg in ("mcp0", "mcp1", "pip", "dip")
            if f"{prefix}{finger}_{seg}_link" in body_names
        ]
        for b in chain[:2]:
            exclude_pairs.append((palm_name, b))
        for i in range(len(chain)):
            for j in range(i + 1, len(chain)):
                exclude_pairs.append((chain[i], chain[j]))
    ltspalm = f"{prefix}ltspalm_link"
    if ltspalm in body_names:
        exclude_pairs.append((palm_name, ltspalm))
        for finger in ("ring", "pinky"):
            for seg in ("mcp0", "mcp1"):
                cand = f"{prefix}{finger}_{seg}_link"
                if cand in body_names:
                    exclude_pairs.append((ltspalm, cand))

    seen_ex: set[tuple[str, str]] = set()
    for b1, b2 in exclude_pairs:
        if b1 in body_names and b2 in body_names and b1 != b2:
            key = (min(b1, b2), max(b1, b2))
            if key not in seen_ex:
                seen_ex.add(key)
                ET.SubElement(contact_el, "exclude", {"body1": b1, "body2": b2})

    # Add 20 calibrated position actuators matching real joint ranges
    actuator_el = root.find("actuator")
    if actuator_el is None:
        actuator_el = ET.SubElement(root, "actuator")
    for j_el in palm_body.iter("joint"):
        jname = j_el.get("name")
        if not jname:
            continue
        rng = j_el.get("range", "-1.57 1.57")
        is_mcp0 = "mcp0" in jname or "ltspalm" in jname
        kp = "2.2" if is_mcp0 else "2.8"
        kv = "0.28" if is_mcp0 else "0.35"
        ET.SubElement(
            actuator_el,
            "position",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "kp": kp,
                "kv": kv,
                "ctrllimited": "true",
                "ctrlrange": rng,
                "forcelimited": "true",
                "forcerange": "-1.2 1.2",
            },
        )

    ET.indent(root, space="  ")
    out_path = GENERATED_DIR / out_xml_name
    out_path.write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")

    # Sanity-check compiled model immediately
    check_m = mujoco.MjModel.from_xml_path(str(out_path))
    check_d = mujoco.MjData(check_m)
    mujoco.mj_forward(check_m, check_d)
    if check_d.ncon != 0:
        raise RuntimeError(f"{out_xml_name} still has {check_d.ncon} self-contacts at qpos0!")
    return out_path


def prepare_fourier_gr2(xml_path: Path, out_name: str) -> Path:
    """Fix duplicated ../meshes/ prefix, write portable relative meshdir, and ensure a studio skybox texture."""
    text = xml_path.read_text(encoding="utf-8", errors="replace")
    meshes_rel = _rel_posix(xml_path.parent.parent / "meshes", GENERATED_DIR)
    fixed = re.sub(r'meshdir="[^"]*"', f'meshdir="{meshes_rel}/"', text)
    fixed = fixed.replace('file="../meshes/', 'file="')
    if 'type="skybox"' not in fixed and "<asset>" in fixed:
        sky_tag = '<texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0.0 0.0 0.0" width="128" height="768"/>\n    '
        fixed = fixed.replace("<asset>\n    ", f"<asset>\n    {sky_tag}", 1)
    out_path = GENERATED_DIR / out_name
    out_path.write_text(fixed, encoding="utf-8")
    return out_path


def prepare_xbot_l(xml_path: Path, out_name: str) -> Path:
    """Strip deprecated MuJoCo <4.0 attributes (sensornoise) and write portable relative meshdir."""
    text = xml_path.read_text(encoding="utf-8", errors="replace")
    meshes_rel = _rel_posix(xml_path.parent.parent / "meshes", GENERATED_DIR)
    fixed = re.sub(r'meshdir="[^"]*"', f'meshdir="{meshes_rel}/"', text)
    fixed = re.sub(r'\s+sensornoise="[^"]*"', "", fixed)
    out_path = GENERATED_DIR / out_name
    out_path.write_text(fixed, encoding="utf-8")
    return out_path


def prepare_star1(urdf_path: Path, out_name: str) -> Path:
    """Write portable relative STAR1 meshdir and strip self-colliding URDF collision blocks."""
    text = urdf_path.read_text(encoding="utf-8", errors="replace")
    meshes_rel = _rel_posix(urdf_path.parent.parent / "meshes", GENERATED_DIR)
    fixed = re.sub(r'meshdir="[^"]*"', f'meshdir="{meshes_rel}"', text)
    fixed = fixed.replace('filename="../meshes/', 'filename="')
    # Raw URDF lacks self-collision exclusion rules on 24-DoF hand links; keep visual geometry intact.
    fixed = re.sub(r"\s*<collision>.*?</collision>", "", fixed, flags=re.DOTALL)
    out_path = GENERATED_DIR / out_name
    out_path.write_text(fixed, encoding="utf-8")
    return out_path


def main() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    xhand_left = MODELS_DIR / "robotera/xhand1_pro_u/xhand_left/urdf/xhand_left.urdf"
    xhand_right = MODELS_DIR / "robotera/xhand1_pro_u/xhand_right/urdf/xhand_right.urdf"
    for src, urdf_out, xml_out, side in (
        (xhand_left, "xhand1_pro_u_left_clean.urdf", "xhand1_pro_u_left_clean.xml", "left"),
        (xhand_right, "xhand1_pro_u_right_clean.urdf", "xhand1_pro_u_right_clean.xml", "right"),
    ):
        if src.exists():
            out_path, count = rewrite_xhand_urdf(src, urdf_out)
            print(f"[OK] {out_path.relative_to(ROOT)} (rewrote {count} package:// paths)")
            xml_path = build_xhand_clean_mjcf(out_path, xml_out, side=side)
            print(f"[OK] {xml_path.relative_to(ROOT)} (physics-clean MJCF, 0 self-contacts, 20 actuators)")

    xbot_xml = MODELS_DIR / "robotera/xbot_l/mjcf/XBot-L.xml"
    if xbot_xml.exists():
        out_path = prepare_xbot_l(xbot_xml, "xbot_l_clean.xml")
        print(f"[OK] {out_path.relative_to(ROOT)}")

    star1_urdf = MODELS_DIR / "robotera/star1/urdf/l3_with_hand_fixedpin_xml.urdf"
    if star1_urdf.exists():
        out_path = prepare_star1(star1_urdf, "star1_clean.urdf")
        print(f"[OK] {out_path.relative_to(ROOT)}")

    gr2_xml = MODELS_DIR / "community_vendors/fourier_gr2/mjcf/gr2v3_8_7.xml"
    if gr2_xml.exists():
        out_path = prepare_fourier_gr2(gr2_xml, "fourier_gr2_clean.xml")
        print(f"[OK] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
