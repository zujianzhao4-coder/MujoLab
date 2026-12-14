#!/usr/bin/env python3
"""Model asset manifest, integrity check, and upstream fetch helper.

Checks that all 21 registered robot models (and preprocessed ``generated/``
artifacts) exist on disk, and prints or runs sparse upstream fetch instructions
for a fresh GitHub checkout.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio.core.registry import MODELS  # noqa: E402


UPSTREAM_SOURCES: tuple[dict[str, str], ...] = (
    {
        "name": "mujoco_menagerie",
        "repo": "https://github.com/google-deepmind/mujoco_menagerie.git",
        "target": "models/menagerie",
    },
    {
        "name": "robotera_humanoid_lab",
        "repo": "https://github.com/roboterax/humanoid-lab.git",
        "target": "models/robotera/l7",
    },
    {
        "name": "robotera_models",
        "repo": "https://github.com/roboterax/models.git",
        "target": "models/robotera/star1",
    },
    {
        "name": "robotera_humanoid_gym",
        "repo": "https://github.com/roboterax/humanoid-gym.git",
        "target": "models/robotera/xbot_l",
    },
    {
        "name": "robotera_xhand1_pro_u",
        "repo": "https://github.com/roboterax/xhand1-pro-u.git",
        "target": "models/robotera/xhand1_pro_u",
    },
    {
        "name": "fourier_gr2",
        "repo": "https://github.com/FFTAI/Wiki-GRx-Models.git",
        "target": "models/community_vendors/fourier_gr2",
    },
    {
        "name": "agibot_x2",
        "repo": "https://github.com/AgibotTech/agibot_x2_urdf.git",
        "target": "models/community_vendors/agibot_x2",
    },
)


def inspect_assets() -> dict[str, Any]:
    entries = []
    present = 0
    missing = 0
    for spec in MODELS:
        ok = spec.path.exists()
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查模型资产完整性并输出上游拉取指引")
    parser.add_argument("--json", action="store_true", help="输出 JSON 资产清单")
    parser.add_argument("--prepare", action="store_true", help="检查后运行 scripts/prepare_models.py")
    args = parser.parse_args(argv)

    report = inspect_assets()
    if args.prepare:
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
        print("\n若从 GitHub 刚克隆仓库，请先从上游仓库拉取缺失模型至 models/，然后执行：")
        print("  ./.venv/bin/python scripts/prepare_models.py")
        for src in UPSTREAM_SOURCES:
            print(f"  - {src['name']}: {src['repo']} -> {src['target']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
