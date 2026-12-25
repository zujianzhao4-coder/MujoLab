#!/usr/bin/env python3
"""Model asset manifest, integrity check, and upstream fetch/download helper.

Checks that all registered robot models (and preprocessed ``generated/``
artifacts) exist on disk, and supports shallow ``git clone`` downloading for a
fresh GitHub checkout or in-app one-click deployment.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio.core.registry import (  # noqa: E402
    MODELS,
    has_mesh_assets,
    model_mesh_dir,
)


UPSTREAM_SOURCES: tuple[dict[str, str], ...] = (
    {
        "name": "mujoco_menagerie",
        "group": "menagerie",
        "repo": "https://github.com/google-deepmind/mujoco_menagerie.git",
        "target": "models/menagerie",
        "anchor": "unitree_g1/scene.xml",
    },
    {
        "name": "robotera_humanoid_lab",
        "group": "robotera",
        "repo": "https://github.com/roboterax/humanoid-lab.git",
        "target": "models/robotera/l7",
        "anchor": "l7_29dof_neck_fixed.xml",
    },
    {
        "name": "robotera_models",
        "group": "robotera",
        "repo": "https://github.com/roboterax/models.git",
        "target": "models/robotera/star1",
        "anchor": "urdf/l3_with_hand_fixedpin_xml.urdf",
    },
    {
        "name": "robotera_humanoid_gym",
        "group": "robotera",
        "repo": "https://github.com/roboterax/humanoid-gym.git",
        "target": "models/robotera/xbot_l",
        "anchor": "mjcf/XBot-L.xml",
    },
    {
        "name": "robotera_xhand1_pro_u",
        "group": "robotera",
        "repo": "https://github.com/roboterax/xhand1-pro-u.git",
        "target": "models/robotera/xhand1_pro_u",
        "anchor": "xhand_right/urdf/xhand_right.urdf",
    },
    {
        "name": "fourier_gr2",
        "group": "community",
        "repo": "https://github.com/FFTAI/Wiki-GRx-Models.git",
        "target": "models/community_vendors/fourier_gr2",
        "anchor": "mjcf/gr2v3_8_7.xml",
    },
    {
        "name": "agibot_x2",
        "group": "community",
        "repo": "https://github.com/AgibotTech/agibot_x2_urdf.git",
        "target": "models/community_vendors/agibot_x2",
        "anchor": "scene.xml",
    },
)

SOURCE_BY_NAME: dict[str, dict[str, str]] = {src["name"]: src for src in UPSTREAM_SOURCES}


def _apply_git_mirror(repo_url: str, git_mirror: str = "") -> str:
    prefix = git_mirror.strip()
    if not prefix:
        return repo_url
    if not (prefix.startswith("https://") or prefix.startswith("http://")):
        raise ValueError(f"非法 Git 镜像前缀: {prefix}")
    if not prefix.endswith("/"):
        prefix += "/"
    return f"{prefix}{repo_url}"


def _resolve_clone_root(clone_dir: Path, anchor: str) -> Path:
    """Locate the directory inside ``clone_dir`` matching ``anchor`` (relative path)."""
    clean_anchor = str(anchor or "").strip().strip("/")
    if not clean_anchor:
        return clone_dir
    if (clone_dir / clean_anchor).exists():
        return clone_dir
    anchor_parts = Path(clean_anchor).parts
    anchor_name = anchor_parts[-1]
    depth = len(anchor_parts) - 1
    for match in sorted(clone_dir.rglob(anchor_name)):
        if not match.is_file():
            continue
        if len(match.parts) >= len(anchor_parts) and match.parts[-len(anchor_parts) :] == anchor_parts:
            candidate = match.parent
            for _ in range(depth):
                candidate = candidate.parent
            return candidate
    return clone_dir


def _overlay_directory(src_dir: Path, dst_dir: Path) -> None:
    """Copy files from ``src_dir`` into ``dst_dir`` without leaving nested ``.git`` metadata."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name == ".git":
            continue
        dest = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(
                item,
                dest,
                ignore=shutil.ignore_patterns(".git"),
                dirs_exist_ok=True,
            )
        elif item.is_file():
            shutil.copy2(item, dest)


def inspect_assets(root_dir: Path | None = None) -> dict[str, Any]:
    root = Path(root_dir) if root_dir else ROOT_DIR
    entries = []
    present = 0
    missing = 0
    for spec in MODELS:
        target_path = (root / spec.rel_path) if root_dir else spec.path
        xml_ok = target_path.is_file()
        meshes_ok = has_mesh_assets(model_mesh_dir(spec, root))
        ok = xml_ok and meshes_ok
        if ok:
            present += 1
        else:
            missing += 1
        entries.append(
            {
                "model_id": spec.model_id,
                "name": spec.name,
                "rel_path": spec.rel_path,
                "source_repo": spec.source_repo,
                "source_url": spec.source_url,
                "license": spec.license_name,
                "xml_exists": xml_ok,
                "meshes_present": meshes_ok,
                "exists": ok,
            }
        )
    return {
        "total": len(MODELS),
        "present": present,
        "missing": missing,
        "models": entries,
        "upstreams": list(UPSTREAM_SOURCES),
    }


def select_sources(
    *,
    group: str | None = None,
    names: list[str] | None = None,
) -> list[dict[str, str]]:
    if names:
        out: list[dict[str, str]] = []
        for name in names:
            if name not in SOURCE_BY_NAME:
                raise KeyError(f"未知上游资产源: {name}")
            out.append(SOURCE_BY_NAME[name])
        return out
    if group and group != "all":
        selected = [src for src in UPSTREAM_SOURCES if src.get("group") == group]
        if not selected:
            raise ValueError(f"未知资产分组: {group}（可选: robotera, menagerie, community, all）")
        return selected
    return list(UPSTREAM_SOURCES)


def download_sources(
    *,
    group: str | None = None,
    names: list[str] | None = None,
    root_dir: Path | None = None,
    git_mirror: str = "",
    dry_run: bool = False,
    force: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Shallow-clone missing upstream model repositories into ``models/``."""
    emit = log_cb or (lambda msg: print(msg, flush=True))
    root = Path(root_dir) if root_dir else ROOT_DIR
    git_bin = shutil.which("git")
    if not git_bin and not dry_run:
        raise RuntimeError("未找到 git，请先安装 Git（macOS 可执行 xcode-select --install）。")

    sources = select_sources(group=group, names=names)
    downloaded: list[str] = []
    skipped: list[str] = []

    for src in sources:
        target = (root / src["target"]).resolve()
        try:
            target.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"非法目标目录: {src['target']}") from exc

        has_meshes = has_mesh_assets(target)
        if has_meshes and not force:
            skipped.append(src["name"])
            emit(f"[skip] {src['name']} 网格资产已就绪 -> {src['target']}")
            continue

        repo_url = _apply_git_mirror(src["repo"], git_mirror)
        if dry_run:
            cmd = [git_bin or "git", "clone", "--depth", "1", repo_url, str(target)]
            emit(f"[dry-run] {' '.join(cmd)}")
            downloaded.append(src["name"])
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        emit(f"[clone] 正在下载 {src['name']} -> {src['target']} ...")
        with tempfile.TemporaryDirectory(prefix=f"robotera-{src['name']}-") as tmpdir:
            clone_dir = Path(tmpdir) / "repo"
            cmd = [git_bin or "git", "clone", "--depth", "1", repo_url, str(clone_dir)]
            proc = subprocess.run(cmd, cwd=str(root), check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"拉取 {src['name']} 失败（git 退出码 {proc.returncode}）")
            src_root = _resolve_clone_root(clone_dir, src.get("anchor", ""))
            _overlay_directory(src_root, target)
        downloaded.append(src["name"])
        emit(f"[done] {src['name']} 下载完成")

    return {
        "ok": True,
        "downloaded": downloaded,
        "skipped": skipped,
        "dry_run": dry_run,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查模型资产完整性并按需从上游仓库拉取缺失模型")
    parser.add_argument("--json", action="store_true", help="输出 JSON 资产清单")
    parser.add_argument("--download", action="store_true", help="自动浅克隆缺失的上游模型仓库")
    parser.add_argument(
        "--group",
        default="all",
        choices=("all", "robotera", "menagerie", "community"),
        help="配合 --download 指定模型资产分组",
    )
    parser.add_argument("--source", action="append", default=None, help="指定单个或多个上游资产名称")
    parser.add_argument("--git-mirror", default="", help="可选 GitHub 镜像加速前缀（如 https://gh-proxy.com/）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印将要执行的下载命令，不写入磁盘")
    parser.add_argument("--prepare", action="store_true", help="检查/下载后运行 scripts/prepare_models.py")
    args = parser.parse_args(argv)

    if args.download:
        download_sources(
            group=args.group,
            names=args.source,
            git_mirror=args.git_mirror,
            dry_run=args.dry_run,
        )

    if args.prepare and not args.dry_run:
        subprocess.run([sys.executable, str(ROOT_DIR / "scripts" / "prepare_models.py")], check=True)

    report = inspect_assets()

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["missing"] == 0 else 1

    print(f"模型资产检查：{report['present']}/{report['total']} 就绪，缺失 {report['missing']} 个")
    for item in report["models"]:
        tag = "OK" if item["exists"] else "MISSING"
        print(f"  [{tag:7s}] {item['model_id']:<22s} -> {item['rel_path']} ({item['source_repo']})")
    if report["missing"] > 0:
        print("\n若从 GitHub 刚克隆仓库，可执行一键拉取：")
        print("  ./.venv/bin/python scripts/fetch_assets.py --download --prepare")
        for src in UPSTREAM_SOURCES:
            print(f"  - [{src['group']}] {src['name']}: {src['repo']} -> {src['target']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
