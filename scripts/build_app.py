#!/usr/bin/env python3
"""Build and sign ``MujoLab.app`` on macOS.

Steps:
1. Resolve a stable code-signing identity (explicit > Developer ID > Apple Development > other > ad-hoc).
2. Stage ``Contents/MacOS``, ``Contents/Resources``, and ``Info.plist`` (monotonic integer ``CFBundleVersion``) in ``/tmp``.
3. Compile ``app/app_launcher.c`` as a universal arm64 + x86_64 Mach-O binary and generate ``AppIcon.icns``.
4. Strip extended attributes and verify an initial staged signature in ``/tmp``.
5. By default, sync ``Contents/`` in place so the ``.app`` root inode (and macOS TCC permissions) stay intact; pass ``--clean`` for a full rebuild.
"""

from __future__ import annotations

import argparse
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.make_app_icon import build_icns  # noqa: E402

BUNDLE_NAME = "MujoLab.app"
EXECUTABLE_NAME = "MujoLab"
BUNDLE_IDENTIFIER = "dev.mujolab.app"
LEGACY_BUNDLE_NAMES = ("Robotera 仿真实验室.app",)
DEFAULT_VERSION = "2.1.0"
DEFAULT_BUILD_NUMBER = 210
LSREGISTER = Path(
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
    "LaunchServices.framework/Support/lsregister"
)
_IDENTITY_LINE_RE = re.compile(r'^\s*\d+\)\s+([0-9A-Fa-f]{40})\s+"([^"]+)"\s*$')
_SUBJECT_OU_RE = re.compile(r"(?:^|,)\s*OU=([A-Za-z0-9]+)\s*(?:,|$)")
_SEMVER_PREFIX_RE = re.compile(r"^[vV]?(\d+)\.(\d+)(?:\.(\d+))?")
APPLE_DEV_DR_TEMPLATE = (
    'designated => identifier "{identifier}" and anchor apple generic '
    "and certificate 1[field.1.2.840.113635.100.6.2.1] /* exists */ "
    'and certificate leaf[subject.OU] = "{team_id}"'
)

INFO_PLIST_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
\t<key>CFBundleName</key>
\t<string>MujoLab</string>
\t<key>CFBundleDisplayName</key>
\t<string>MujoLab</string>
\t<key>CFBundleIdentifier</key>
\t<string>dev.mujolab.app</string>
\t<key>CFBundleVersion</key>
\t<string>{build_version}</string>
\t<key>CFBundleShortVersionString</key>
\t<string>{version}</string>
\t<key>CFBundleExecutable</key>
\t<string>MujoLab</string>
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
\t<string>MujoLab 需要访问摄像头以实现实时手部追踪与灵巧手控制。</string>
\t<key>NSDesktopFolderUsageDescription</key>
\t<string>MujoLab 需要读取桌面目录中的项目代码与仿真模型文件（若项目位于 ~/Desktop 下）。</string>
</dict>
</plist>
"""


def read_version(root_dir: Path = ROOT_DIR, fallback: str = DEFAULT_VERSION) -> str:
    """Read project version from ``VERSION`` with safe fallback."""
    version_file = root_dir / "VERSION"
    try:
        value = version_file.read_text(encoding="utf-8").strip()
    except OSError:
        return fallback
    return value or fallback


def _version_to_base_build_number(version: str) -> int:
    m = _SEMVER_PREFIX_RE.match((version or "").strip())
    if not m:
        return DEFAULT_BUILD_NUMBER
    major = int(m.group(1))
    minor = int(m.group(2))
    patch = int(m.group(3) or 0)
    return major * 100 + minor * 10 + patch


def compute_next_build_number(
    version: str,
    existing_plist: Path | None = None,
) -> int:
    """Return a monotonically increasing integer ``CFBundleVersion``."""
    base = _version_to_base_build_number(version)
    if existing_plist is None or not existing_plist.is_file():
        return base
    try:
        data = plistlib.loads(existing_plist.read_bytes())
    except Exception:
        return base
    raw = data.get("CFBundleVersion")
    if isinstance(raw, bool):
        return base
    if isinstance(raw, int):
        return max(raw + 1, base)
    if isinstance(raw, str) and raw.strip().isdigit():
        return max(int(raw.strip()) + 1, base)
    return base


def render_info_plist(
    version: str | None = None,
    build_number: int | str | None = None,
) -> str:
    resolved = xml_escape((version or read_version()).strip() or DEFAULT_VERSION)
    if build_number is None:
        resolved_build = xml_escape(str(_version_to_base_build_number(resolved)))
    else:
        resolved_build = xml_escape(str(build_number).strip())
    return INFO_PLIST_TEMPLATE.format(version=resolved, build_version=resolved_build)


def _list_codesign_identities() -> list[tuple[str, str]]:
    """Return ``(sha1, common_name)`` pairs from ``security find-identity -v -p codesigning``."""
    try:
        proc = subprocess.run(
            ["security", "find-identity", "-v", "-p", "codesigning"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if proc.returncode != 0:
        return []
    identities: list[tuple[str, str]] = []
    for line in (proc.stdout or "").splitlines():
        m = _IDENTITY_LINE_RE.match(line)
        if m:
            identities.append((m.group(1), m.group(2)))
    return identities


def _extract_cert_team_id(common_name: str) -> str | None:
    """Extract certificate ``OU`` (TeamIdentifier) via ``security`` + ``openssl``."""
    if not common_name or common_name == "-":
        return None
    try:
        cert_proc = subprocess.run(
            ["security", "find-certificate", "-c", common_name, "-p"],
            capture_output=True,
            text=True,
            check=False,
        )
        if cert_proc.returncode != 0 or not (cert_proc.stdout or "").strip():
            return None
        subj_proc = subprocess.run(
            ["openssl", "x509", "-noout", "-subject", "-nameopt", "RFC2253"],
            input=cert_proc.stdout,
            capture_output=True,
            text=True,
            check=False,
        )
        if subj_proc.returncode != 0:
            return None
    except OSError:
        return None

    subject = (subj_proc.stdout or "").strip()
    if subject.startswith("subject="):
        subject = subject[len("subject=") :].strip()
    m = _SUBJECT_OU_RE.search(subject)
    return m.group(1) if m else None


def resolve_codesign_identity(
    explicit_identity: str | None = None,
    *,
    adhoc: bool = False,
) -> tuple[str, str | None, str | None]:
    """Resolve ``(identity, team_id, designated_requirement)`` for ``codesign``.

    Priority:
    1. ``adhoc=True`` -> ``("-", None, None)``
    2. ``explicit_identity`` (CLI ``--sign-identity`` or env ``MACOS_SIGN_IDENTITY``)
    3. ``Developer ID Application:`` in login keychain
    4. ``Apple Development:`` in login keychain
    5. Any other valid code-signing certificate in keychain
    6. Fallback ``("-", None, None)`` for cert-free CI environments
    """
    if adhoc:
        return "-", None, None

    requested = (explicit_identity or os.environ.get("MACOS_SIGN_IDENTITY") or "").strip()
    if requested == "-":
        return "-", None, None

    identities = _list_codesign_identities()
    chosen_id: str | None = None
    chosen_cn: str | None = None

    if requested:
        chosen_id = requested
        for sha1, cn in identities:
            if requested == sha1 or requested == cn:
                chosen_cn = cn
                break
        if chosen_cn is None and not re.fullmatch(r"[0-9A-Fa-f]{40}", requested):
            chosen_cn = requested
    else:
        picked: tuple[str, str] | None = None
        for prefix in ("Developer ID Application:", "Apple Development:"):
            picked = next((item for item in identities if item[1].startswith(prefix)), None)
            if picked is not None:
                break
        if picked is None and identities:
            picked = identities[0]
        if picked is None:
            return "-", None, None
        sha1, cn = picked
        cn_count = sum(1 for _, other_cn in identities if other_cn == cn)
        chosen_id = sha1 if cn_count > 1 else cn
        chosen_cn = cn

    team_id = _extract_cert_team_id(chosen_cn) if chosen_cn else None
    designated_req: str | None = None
    if chosen_cn and chosen_cn.startswith("Apple Development:") and team_id:
        designated_req = APPLE_DEV_DR_TEMPLATE.format(
            identifier=BUNDLE_IDENTIFIER,
            team_id=team_id,
        )
    return chosen_id, team_id, designated_req


def _strip_extended_attributes(target: Path) -> None:
    for attr in ("com.apple.FinderInfo", "com.apple.quarantine"):
        subprocess.run(["xattr", "-dr", attr, str(target)], capture_output=True, text=True, check=False)
    subprocess.run(["xattr", "-cr", str(target)], capture_output=True, text=True, check=False)


def _codesign_bundle(
    target: Path,
    identity: str,
    designated_req: str | None = None,
) -> str | None:
    """Sign ``target``; fall back to default DR if explicit ``-r=`` fails."""
    if designated_req and identity != "-":
        cmd = ["codesign", "--force", "--deep", "--sign", identity, f"-r={designated_req}", str(target)]
        print("+", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return designated_req
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        print(
            f"[WARN] 显式 Designated Requirement 签名失败，回退默认 DR: {detail}",
            flush=True,
        )

    _run(["codesign", "--force", "--deep", "--sign", identity, str(target)])
    return None


def _sync_bundle_contents_in_place(staged: Path, bundle: Path) -> None:
    """Overwrite ``Contents/`` inside ``bundle`` while preserving ``bundle``'s root inode."""
    src_contents = staged / "Contents"
    dst_contents = bundle / "Contents"
    dst_contents.mkdir(parents=True, exist_ok=True)

    old_sig = dst_contents / "_CodeSignature"
    if old_sig.exists():
        shutil.rmtree(old_sig)

    for subdir_name in ("MacOS", "Resources"):
        src_sub = src_contents / subdir_name
        dst_sub = dst_contents / subdir_name
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        dst_sub.mkdir(parents=True, exist_ok=True)
        _run(["ditto", "--norsrc", str(src_sub), str(dst_sub)])

    (dst_contents / "Info.plist").write_bytes((src_contents / "Info.plist").read_bytes())


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True)


def resolve_install_dir() -> Path:
    """Return ``/Applications`` when writable, else ``~/Applications``."""
    system_apps = Path("/Applications")
    if system_apps.is_dir() and os.access(system_apps, os.W_OK):
        return system_apps
    user_apps = Path.home() / "Applications"
    user_apps.mkdir(parents=True, exist_ok=True)
    return user_apps


def write_project_root_config(root_dir: Path = ROOT_DIR) -> Path:
    """Persist ``root_dir`` to ``~/.config/mujolab/project_root`` (mode 0644)."""
    config_file = Path.home() / ".config" / "mujolab" / "project_root"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(f"{root_dir.resolve()}\n", encoding="utf-8")
    os.chmod(config_file, 0o644)
    print(f"[OK] 已写入项目路径指针: {config_file} -> {root_dir.resolve()}")
    return config_file


def unregister_bundle(bundle_path: Path) -> None:
    """Best-effort unregister of a bundle path from macOS LaunchServices."""
    if not LSREGISTER.is_file():
        return
    _run([str(LSREGISTER), "-u", str(bundle_path)], check=False)


def register_bundle(bundle_path: Path) -> None:
    """Register the single canonical bundle in macOS LaunchServices."""
    if not LSREGISTER.is_file():
        return
    _run([str(LSREGISTER), "-f", str(bundle_path)], check=True)


def cleanup_legacy_bundles(
    keep_bundle: Path,
    root_dir: Path = ROOT_DIR,
) -> list[Path]:
    """Unregister and remove legacy/duplicate bundles so Spotlight stays clean."""
    keep_resolved = keep_bundle.resolve()
    candidates: list[Path] = []
    search_dirs = [root_dir, Path("/Applications"), Path.home() / "Applications"]
    for directory in search_dirs:
        for name in LEGACY_BUNDLE_NAMES:
            candidates.append(directory / name)
        candidates.append(directory / BUNDLE_NAME)

    removed: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved == keep_resolved or resolved in seen:
            continue
        seen.add(resolved)
        if not candidate.exists():
            continue
        unregister_bundle(candidate)
        shutil.rmtree(candidate)
        removed.append(candidate)
        print(f"[OK] 已注销并移除旧版/重复应用包: {candidate}")
    return removed


def build_app(
    out_dir: Path | None = None,
    universal: bool = True,
    *,
    sign_identity: str | None = None,
    adhoc: bool = False,
    clean: bool = False,
) -> Path:
    if platform.system() != "Darwin":
        raise SystemExit("build_app.py 仅支持 macOS。")

    dest_parent = (out_dir or ROOT_DIR)
    dest_parent.mkdir(parents=True, exist_ok=True)
    bundle = dest_parent / BUNDLE_NAME

    launcher_c = ROOT_DIR / "app" / "app_launcher.c"
    if not launcher_c.is_file():
        raise FileNotFoundError(f"缺少启动器源码: {launcher_c}")

    version = read_version()
    existing_plist = bundle / "Contents" / "Info.plist"
    build_number = compute_next_build_number(version, existing_plist if bundle.exists() else None)
    identity, team_id, designated_req = resolve_codesign_identity(sign_identity, adhoc=adhoc)
    if identity == "-":
        print("[WARN] 未发现可用代码签名证书，将回退 ad-hoc 签名（-）", flush=True)
    else:
        print(
            f"[OK] 使用代码签名身份: {identity} (TeamIdentifier={team_id or 'unknown'})",
            flush=True,
        )

    # Stage & sign in /tmp so iCloud/FileProvider extended attributes on Desktop
    # never trip `codesign` ("resource fork, Finder information, or similar detritus").
    with tempfile.TemporaryDirectory(prefix="mujolab-app-") as tmp:
        staged = Path(tmp) / BUNDLE_NAME
        contents = staged / "Contents"
        macos = contents / "MacOS"
        resources = contents / "Resources"
        macos.mkdir(parents=True, exist_ok=True)
        resources.mkdir(parents=True, exist_ok=True)

        (contents / "Info.plist").write_text(
            render_info_plist(version, build_number=build_number),
            encoding="utf-8",
        )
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
        _strip_extended_attributes(staged)
        applied_dr = _codesign_bundle(staged, identity, designated_req)
        _run(["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(staged)])

        if bundle.exists() and not clean:
            print(f"[OK] 原地同步 Contents/ 以保留目录 inode: {bundle}", flush=True)
            _sync_bundle_contents_in_place(staged, bundle)
            _strip_extended_attributes(bundle)
            _codesign_bundle(bundle, identity, applied_dr if applied_dr is not None else designated_req)
        else:
            if bundle.exists() and clean:
                shutil.rmtree(bundle)
            _run(["ditto", "--norsrc", str(staged), str(bundle)])

    _run(["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(bundle)])
    print(f"[OK] 构建与签名完成: {bundle} (v{version}, build {build_number})")
    return bundle


def install_app(
    out_dir: Path | None = None,
    universal: bool = True,
    clean_legacy: bool = True,
    *,
    sign_identity: str | None = None,
    adhoc: bool = False,
    clean: bool = False,
) -> Path:
    """Build and install the single canonical ``MujoLab.app`` bundle."""
    dest_dir = out_dir or resolve_install_dir()
    bundle = build_app(
        dest_dir,
        universal=universal,
        sign_identity=sign_identity,
        adhoc=adhoc,
        clean=clean,
    )
    write_project_root_config(ROOT_DIR)
    if clean_legacy:
        cleanup_legacy_bundles(keep_bundle=bundle, root_dir=ROOT_DIR)
    register_bundle(bundle)
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建并签名 MujoLab.app")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="输出 .app 所在目录（默认：--install 时为 /Applications，否则为项目根目录）",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="安装单一正式版 MujoLab.app 到 /Applications（不可写时回退 ~/Applications），写入项目路径指针并刷新 LaunchServices",
    )
    parser.add_argument(
        "--clean-legacy",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="注销并清理旧版/重复应用包（--install 时默认开启，可用 --no-clean-legacy 关闭）",
    )
    parser.add_argument(
        "--sign-identity",
        default=None,
        help="显式指定代码签名证书名称或 SHA-1（优先级高于环境变量 MACOS_SIGN_IDENTITY）",
    )
    parser.add_argument(
        "--adhoc",
        action="store_true",
        help="强制使用 ad-hoc 签名（-），仅用于测试或无证书环境",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="删除并重建整个 .app 目录（默认原地同步 Contents/ 以保留目录 inode 与 TCC 授权）",
    )
    parser.add_argument("--native-arch-only", action="store_true", help="仅编译本机架构")
    args = parser.parse_args(argv)

    universal = not args.native_arch_only
    out_dir = Path(args.out_dir) if args.out_dir else None
    clean_legacy = args.install if args.clean_legacy is None else args.clean_legacy

    if args.install:
        install_app(
            out_dir=out_dir,
            universal=universal,
            clean_legacy=clean_legacy,
            sign_identity=args.sign_identity,
            adhoc=args.adhoc,
            clean=args.clean,
        )
    else:
        bundle = build_app(
            out_dir or ROOT_DIR,
            universal=universal,
            sign_identity=args.sign_identity,
            adhoc=args.adhoc,
            clean=args.clean,
        )
        if clean_legacy:
            cleanup_legacy_bundles(keep_bundle=bundle, root_dir=ROOT_DIR)
            register_bundle(bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
