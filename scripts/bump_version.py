#!/usr/bin/env python3
"""Atomically bump MujoLab's semantic version across VERSION, pyproject.toml, and frontend/package.json.

Usage:
    python scripts/bump_version.py <X.Y.Z>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SEMVER_STRICT_RE = re.compile(r"^\d+\.\d+\.\d+$")
PROJECT_VERSION_RE = re.compile(
    r"(^\[project\]\s*$.*?^version\s*=\s*\")([^\"]+)(\"\s*$)",
    re.MULTILINE | re.DOTALL,
)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        tmp_path.replace(path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def bump_version(new_version: str, *, root_dir: Path = ROOT_DIR, dry_run: bool = False) -> list[Path]:
    """Validate ``new_version`` (X.Y.Z) and update VERSION, pyproject.toml, and frontend/package.json."""
    cleaned = str(new_version or "").strip()
    if not SEMVER_STRICT_RE.match(cleaned):
        raise ValueError(f"Invalid semver {new_version!r}: expected strict X.Y.Z (e.g. 2.2.0)")

    root = Path(root_dir).resolve()
    version_path = root / "VERSION"
    pyproject_path = root / "pyproject.toml"
    pkg_json_path = root / "frontend" / "package.json"

    planned: list[tuple[Path, str]] = []

    # 1. VERSION
    planned.append((version_path, f"{cleaned}\n"))

    # 2. pyproject.toml
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"Missing pyproject.toml: {pyproject_path}")
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    new_pyproject, count = PROJECT_VERSION_RE.subn(rf"\g<1>{cleaned}\g<3>", pyproject_text, count=1)
    if count != 1:
        raise ValueError(f"Could not locate [project] version field in {pyproject_path}")
    planned.append((pyproject_path, new_pyproject))

    # 3. frontend/package.json
    if not pkg_json_path.is_file():
        raise FileNotFoundError(f"Missing frontend/package.json: {pkg_json_path}")
    pkg_data = json.loads(pkg_json_path.read_text(encoding="utf-8"))
    if not isinstance(pkg_data, dict):
        raise ValueError(f"Unexpected JSON structure in {pkg_json_path}")
    pkg_data["version"] = cleaned
    new_pkg_text = json.dumps(pkg_data, ensure_ascii=False, indent=2) + "\n"
    planned.append((pkg_json_path, new_pkg_text))

    updated: list[Path] = []
    for path, content in planned:
        if not dry_run:
            _atomic_write_text(path, content)
        updated.append(path)
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Atomically bump MujoLab semantic version across VERSION, pyproject.toml, and frontend/package.json.",
    )
    parser.add_argument("version", help="New semantic version in X.Y.Z format (e.g. 2.2.0)")
    parser.add_argument("--root", type=Path, default=ROOT_DIR, help="Repository root directory")
    parser.add_argument("--dry-run", action="store_true", help="Validate without modifying files")
    args = parser.parse_args(argv)

    try:
        updated = bump_version(args.version, root_dir=args.root, dry_run=args.dry_run)
    except Exception as exc:
        print(f"[bump_version] error: {exc}", file=sys.stderr)
        return 1

    tag = f"v{args.version.strip()}"
    prefix = "[dry-run] Would update" if args.dry_run else "Updated"
    for p in updated:
        try:
            rel = p.relative_to(args.root.resolve())
        except ValueError:
            rel = p
        print(f"{prefix}: {rel}")

    print("\nNext release commands:")
    print("  git add VERSION pyproject.toml frontend/package.json")
    print(f'  git commit -m "chore: release {tag}"')
    print(f"  git tag {tag} && git push --tags")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
