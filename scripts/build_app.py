#!/usr/bin/env python3
"""Build and ad-hoc sign ``Robotera 仿真实验室.app`` on macOS.

Steps:
1. Create ``Contents/MacOS`` & ``Contents/Resources`` and sync ``Info.plist``.
2. Compile ``app/app_launcher.c`` as a universal arm64 + x86_64 Mach-O binary.
3. Generate ``AppIcon.icns`` via ``app/make_app_icon.py``.
4. Strip extended attributes (``xattr -cr``) and ad-hoc sign + strictly verify.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.make_app_icon import build_icns  # noqa: E402

BUNDLE_NAME = "Robotera 仿真实验室.app"
EXECUTABLE_NAME = "RoboteraMuJoCoStudio"

INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
\t<key>CFBundleName</key>
\t<string>Robotera 仿真实验室</string>
\t<key>CFBundleDisplayName</key>
\t<string>Robotera 仿真实验室</string>
\t<key>CFBundleIdentifier</key>
\t<string>com.robotera.mujoco-studio</string>
\t<key>CFBundleVersion</key>
\t<string>1.0.0</string>
\t<key>CFBundleShortVersionString</key>
\t<string>1.0.0</string>
\t<key>CFBundleExecutable</key>
\t<string>RoboteraMuJoCoStudio</string>
\t<key>CFBundleIconFile</key>
\t<string>AppIcon</string>
\t<key>CFBundleIconName</key>
\t<string>AppIcon</string>
\t<key>CFBundlePackageType</key>
\t<string>APPL</string>
\t<key>CFBundleSignature</key>
\t<string>????</string>
\t<key>CFBundleInfoDictionaryVersion</key>
\t<string>6.0</string>
\t<key>CFBundleDevelopmentRegion</key>
\t<string>zh_CN</string>
\t<key>LSMinimumSystemVersion</key>
\t<string>13.0</string>
\t<key>NSHighResolutionCapable</key>
\t<true/>
\t<key>NSSupportsAutomaticGraphicsSwitching</key>
\t<true/>
\t<key>LSApplicationCategoryType</key>
\t<string>public.app-category.developer-tools</string>
\t<key>LSMultipleInstancesProhibited</key>
\t<true/>
\t<key>NSCameraUsageDescription</key>
\t<string>Robotera 仿真实验室需要访问摄像头以实现实时手部追踪与灵巧手控制。</string>
</dict>
</plist>
"""


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_app(out_dir: Path | None = None, universal: bool = True) -> Path:
    if platform.system() != "Darwin":
        raise SystemExit("build_app.py 仅支持 macOS。")

    dest_parent = (out_dir or ROOT_DIR)
    dest_parent.mkdir(parents=True, exist_ok=True)
    bundle = dest_parent / BUNDLE_NAME

    launcher_c = ROOT_DIR / "app" / "app_launcher.c"
    if not launcher_c.is_file():
        raise FileNotFoundError(f"缺少启动器源码: {launcher_c}")

    # Stage & sign in /tmp so iCloud/FileProvider extended attributes on Desktop
    # never trip `codesign` ("resource fork, Finder information, or similar detritus").
    with tempfile.TemporaryDirectory(prefix="robotera-app-") as tmp:
        staged = Path(tmp) / BUNDLE_NAME
        contents = staged / "Contents"
        macos = contents / "MacOS"
        resources = contents / "Resources"
        macos.mkdir(parents=True, exist_ok=True)
        resources.mkdir(parents=True, exist_ok=True)

        (contents / "Info.plist").write_text(INFO_PLIST, encoding="utf-8")
        exe_out = macos / EXECUTABLE_NAME
        clang_cmd = [
            "clang",
            "-O2",
            "-Wall",
            "-Wextra",
            "-mmacosx-version-min=13.0",
        ]
        if universal:
            clang_cmd.extend(["-arch", "arm64", "-arch", "x86_64"])
        clang_cmd.extend(["-o", str(exe_out), str(launcher_c)])
        _run(clang_cmd)

        build_icns(resources)
        _run(["xattr", "-cr", str(staged)])
        _run(["codesign", "--force", "--deep", "--sign", "-", str(staged)])

        if bundle.exists():
            shutil.rmtree(bundle)
        _run(["ditto", "--norsrc", str(staged), str(bundle)])

    _run(["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(bundle)])
    print(f"[OK] 构建与签名完成: {bundle}")
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建并签名 Robotera 仿真实验室.app")
    parser.add_argument("--out-dir", default=str(ROOT_DIR), help="输出 .app 所在目录")
    parser.add_argument("--native-arch-only", action="store_true", help="仅编译本机架构")
    args = parser.parse_args(argv)
    build_app(Path(args.out_dir), universal=not args.native_arch_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
