#!/usr/bin/env python3
"""Generate the application icon for ``Robotera 仿真实验室``.

Draws a 1024x1024 dark "deep space" tile with a tech-cyan kinematic hand,
renders the standard macOS iconset sizes with Pillow and packs them into a real
``AppIcon.icns`` with ``iconutil``. Paths are resolved from this file, so the
script works from any checkout location.

    ./.venv/bin/python app/make_app_icon.py [--out-dir <dir>]
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT_DIR / "Robotera 仿真实验室.app" / "Contents" / "Resources"

SIZE = 1024
CYAN = (0, 212, 200)
CYAN_SOFT = (86, 234, 226)
CYAN_DEEP = (0, 138, 132)
BG_TOP = (20, 30, 40)
BG_BOTTOM = (5, 8, 12)
SQUIRCLE_SCALE = 0.84

ICONSET_PNG = {
    "icon_16x16.png": 16,
    "icon_16x16@2x.png": 32,
    "icon_32x32.png": 32,
    "icon_32x32@2x.png": 64,
    "icon_128x128.png": 128,
    "icon_128x128@2x.png": 256,
    "icon_256x256.png": 256,
    "icon_256x256@2x.png": 512,
    "icon_512x512.png": 512,
    "icon_512x512@2x.png": 1024,
}


def squircle_mask(size: int) -> Image.Image:
    """macOS-style rounded square (superellipse-ish) mask."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    inset = int(size * (1 - SQUIRCLE_SCALE) / 2)
    radius = int(size * 0.225)
    draw.rounded_rectangle((inset, inset, size - inset - 1, size - inset - 1),
                           radius=radius, fill=255)
    return mask


def background(size: int) -> Image.Image:
    """Vertical dark gradient with a cyan vignette glow at the centre."""
    base = Image.new("RGB", (size, size), BG_BOTTOM)
    px = base.load()
    for y in range(size):
        t = y / (size - 1)
        row = tuple(int(BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * (t ** 0.85)) for i in range(3))
        for x in range(size):
            px[x, y] = row
    glow = Image.new("RGB", (size, size), (0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    cx = cy = size / 2
    for r in range(int(size * 0.46), 0, -6):
        a = int(9 * (1 - r / (size * 0.46)) ** 1.6)
        gdraw.ellipse((cx - r, cy - r * 0.92, cx + r, cy + r * 0.92), fill=(0, a, a))
    glow = glow.filter(ImageFilter.GaussianBlur(size * 0.02))
    return Image.blend(base, Image.composite(glow, base, glow.convert("L")), 1.0)


def hexagon_outline(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float,
                    width: int, color: tuple[int, int, int, int]) -> None:
    pts = [(cx + r * math.cos(math.radians(60 * i)), cy + r * math.sin(math.radians(60 * i)))
           for i in range(6)]
    draw.line(pts + [pts[0]], fill=color, width=width, joint="curve")


def draw_hand(draw: ImageDraw.ImageDraw, cx: float, cy: float, scale: float) -> None:
    """Stylised kinematic hand: palm block, four fingers, opposed thumb.

    ``cx`` / ``cy`` are the centre of the drawn hand (palm plus fingers), so the
    glyph sits optically centred inside the squircle.
    """
    pivot = (cx + 0.04 * scale, cy + 0.34 * scale)

    def P(dx: float, dy: float) -> tuple[float, float]:
        return (pivot[0] + dx * scale, pivot[1] - dy * scale)

    palm = [P(-0.30, 0.00), P(0.30, 0.00), P(0.30, 0.44), P(-0.30, 0.44)]
    draw.line(palm + [palm[0]], fill=CYAN, width=9, joint="curve")

    # fingers: (base x, length, splay degrees)
    fingers = [(-0.22, 0.50, -7), (-0.07, 0.60, -2), (0.08, 0.57, 3), (0.23, 0.48, 8)]
    for base_x, length, splay in fingers:
        ang = math.radians(90 + splay)
        p0 = P(base_x, 0.44)
        p1 = (p0[0] + math.cos(ang) * length * 0.48 * scale,
              p0[1] - math.sin(ang) * length * 0.48 * scale)
        ang2 = math.radians(90 + splay * 1.9)
        p2 = (p1[0] + math.cos(ang2) * length * 0.52 * scale,
              p1[1] - math.sin(ang2) * length * 0.52 * scale)
        draw.line([p0, p1], fill=CYAN_SOFT, width=7)
        draw.line([p1, p2], fill=CYAN_SOFT, width=6)
        for pt in (p0, p1, p2):
            draw.ellipse((pt[0] - 9, pt[1] - 9, pt[0] + 9, pt[1] + 9), fill=CYAN_DEEP)
            draw.ellipse((pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5), fill=CYAN)

    thumb = [P(-0.30, 0.20), P(-0.44, 0.10), P(-0.52, -0.02)]
    draw.line(thumb, fill=CYAN_SOFT, width=8, joint="curve")
    for pt in thumb:
        draw.ellipse((pt[0] - 7, pt[1] - 7, pt[0] + 7, pt[1] + 7), fill=CYAN)

    for i in range(3):
        y = P(0, 0.10 + i * 0.13)[1]
        draw.line([(P(-0.20, 0)[0], y), (P(0.20, 0)[0], y)], fill=(0, 212, 200, 110), width=3)


def draw_arcs(draw: ImageDraw.ImageDraw, cx: float, cy: float, scale: float) -> None:
    """Three gyroscope rings around the palm: the motion-capture motif."""
    for i, ratio in enumerate((0.62, 0.72)):
        half = ratio * scale
        alpha = 120 - i * 55
        draw.arc((cx - half, cy - half * 0.62, cx + half, cy + half * 0.62),
                 start=-36 + i * 24, end=156 + i * 12,
                 fill=(0, 212, 200, alpha), width=max(2, 5 - i))


def build_icon(size: int = SIZE) -> Image.Image:
    canvas = background(size)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx = cy = size / 2
    scale = size * 0.46

    draw_arcs(draw, cx, cy, scale)
    hexagon_outline(draw, cx, cy, size * 0.395, 3, (0, 212, 200, 55))
    draw_hand(draw, cx, cy, scale)

    glow = layer.filter(ImageFilter.GaussianBlur(int(size * 0.012)))
    layer = Image.alpha_composite(glow, layer)

    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(canvas, (0, 0))
    out = Image.alpha_composite(out, layer)
    out.putalpha(squircle_mask(size))
    return out


def build_icns(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    icon = build_icon(SIZE)
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "AppIcon.iconset"
        iconset.mkdir()
        for name, px in ICONSET_PNG.items():
            icon.resize((px, px), Image.LANCZOS).save(iconset / name, "PNG")
        icns_path = out_dir / "AppIcon.icns"
        try:
            subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)],
                           check=True, capture_output=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            if shutil.which("iconutil") is None:
                raise SystemExit("iconutil 不可用：请在 macOS 上运行本脚本")
            raise
        png_path = out_dir / "AppIcon-1024.png"
        icon.save(png_path, "PNG")
        return icns_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 Robotera 仿真实验室 应用图标")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    icns = build_icns(Path(args.out_dir))
    size_kb = icns.stat().st_size / 1024
    print(f"已生成 {icns} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
