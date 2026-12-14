#!/usr/bin/env python3
"""Prepare read-only upstream URDF/MJCF assets for MuJoCo 4.x."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.core.config import GENERATED_DIR, MODELS_DIR  # noqa: E402


def rewrite_xhand_urdf(urdf_path: Path, out_name: str) -> tuple[Path, int]:
    """Rewrite ROS package:// mesh paths to resolved local paths."""
    pkg_root = urdf_path.parent.parent.resolve()
    text = urdf_path.read_text(encoding="utf-8", errors="replace")
    cleaned, count = re.subn(r'package://[^/"]+/', f"{pkg_root}/", text)
    if count == 0:
        raise RuntimeError(f"Expected package:// references in {urdf_path}, found 0")
    out_path = GENERATED_DIR / out_name
    out_path.write_text(cleaned, encoding="utf-8")
    return out_path, count


def prepare_fourier_gr2(xml_path: Path, out_name: str) -> Path:
    """Fix duplicated ../meshes/ prefix, resolve meshdir, and ensure a studio skybox texture."""
    text = xml_path.read_text(encoding="utf-8", errors="replace")
    meshes_root = (xml_path.parent.parent / "meshes").resolve()
    fixed = re.sub(r'meshdir="[^"]*"', f'meshdir="{meshes_root}/"', text)
    fixed = fixed.replace('file="../meshes/', 'file="')
    if 'type="skybox"' not in fixed and "<asset>" in fixed:
        sky_tag = '<texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0.0 0.0 0.0" width="128" height="768"/>\n    '
        fixed = fixed.replace("<asset>\n    ", f"<asset>\n    {sky_tag}", 1)
    out_path = GENERATED_DIR / out_name
    out_path.write_text(fixed, encoding="utf-8")
    return out_path


def prepare_xbot_l(xml_path: Path, out_name: str) -> Path:
    """Strip deprecated MuJoCo <4.0 attributes (sensornoise) and resolve meshdir."""
    text = xml_path.read_text(encoding="utf-8", errors="replace")
    meshes_root = (xml_path.parent.parent / "meshes").resolve()
    fixed = re.sub(r'meshdir="[^"]*"', f'meshdir="{meshes_root}/"', text)
    fixed = re.sub(r'\s+sensornoise="[^"]*"', "", fixed)
    out_path = GENERATED_DIR / out_name
    out_path.write_text(fixed, encoding="utf-8")
    return out_path


def prepare_star1(urdf_path: Path, out_name: str) -> Path:
    """Resolve STAR1 meshdir and strip self-colliding URDF collision blocks for stable simulation."""
    text = urdf_path.read_text(encoding="utf-8", errors="replace")
    meshes_root = (urdf_path.parent.parent / "meshes").resolve()
    fixed = re.sub(r'meshdir="[^"]*"', f'meshdir="{meshes_root}"', text)
    fixed = fixed.replace('filename="../meshes/', f'filename="{meshes_root}/')
    # Raw URDF lacks self-collision exclusion rules on 24-DoF hand links; keep visual geometry intact.
    fixed = re.sub(r"\s*<collision>.*?</collision>", "", fixed, flags=re.DOTALL)
    out_path = GENERATED_DIR / out_name
    out_path.write_text(fixed, encoding="utf-8")
    return out_path


def main() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    xhand_left = MODELS_DIR / "robotera/xhand1_pro_u/xhand_left/urdf/xhand_left.urdf"
    xhand_right = MODELS_DIR / "robotera/xhand1_pro_u/xhand_right/urdf/xhand_right.urdf"
    for src, out_name in (
        (xhand_left, "xhand1_pro_u_left_clean.urdf"),
        (xhand_right, "xhand1_pro_u_right_clean.urdf"),
    ):
        if src.exists():
            out_path, count = rewrite_xhand_urdf(src, out_name)
            print(f"[OK] {out_path.relative_to(ROOT)} (rewrote {count} package:// paths)")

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
