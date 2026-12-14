#!/usr/bin/env python3
"""Normalise incorrectly tagged macOS wheels inside this project's ``.venv``.

The ``mediapipe`` releases that still ship ``mp.solutions`` (0.10.15 through
0.10.21) publish two ``cp312`` macOS wheels on PyPI, ``macosx_11_0_universal2``
and ``macosx_11_0_x86_64``. Both mistakenly declare
``Tag: cp312-cp312-macosx_14_0_x86_64`` inside ``WHEEL`` even though the
binaries are universal (x86_64 + arm64), so ``pip check`` reports them as
unsupported on Apple Silicon.

This script rewrites only the ``WHEEL`` metadata of the installed distributions
to the tags their wheel filenames declare. No binary, ``RECORD`` entry or
requirement is touched, and the operation is idempotent.

    ./.venv/bin/python scripts/fix_wheel_tags.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# (dist-info directory, tag the published wheel filename declares, tag currently written)
PATCHES = [
    ("mediapipe-0.10.21.dist-info", "cp312-cp312-macosx_11_0_universal2",
     "cp312-cp312-macosx_14_0_x86_64"),
    ("sounddevice-0.5.6.dist-info", "py3-none-macosx_10_6_universal2",
     "py3-none-macosx_10_6_x86_64"),
]


def site_packages() -> Path:
    """Locate the project venv's site-packages without importing pip internals."""
    import sysconfig

    candidate = Path(sysconfig.get_paths()["purelib"])
    if candidate.exists():
        return candidate
    return ROOT_DIR / ".venv/lib/python3.12/site-packages"


def patch(dist_info: str, correct_tag: str, wrong_tag: str, base: Path) -> str:
    wheel = base / dist_info / "WHEEL"
    if not wheel.exists():
        return "skipped (未安装)"
    text = wheel.read_text(encoding="utf-8")
    if correct_tag in text:
        return "already ok"
    if wrong_tag not in text:
        return f"skipped (未找到 {wrong_tag})"
    wheel.write_text(text.replace(f"Tag: {wrong_tag}", f"Tag: {correct_tag}\nTag: {wrong_tag}"),
                     encoding="utf-8")
    return f"fixed -> {correct_tag}"


def main() -> int:
    base = site_packages()
    print(f"site-packages: {base}")
    for dist_info, correct, wrong in PATCHES:
        print(f"  {dist_info:<32} {patch(dist_info, correct, wrong, base)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
