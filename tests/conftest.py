"""Shared pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture()
def tmp_motions(tmp_path: Path) -> Path:
    d = tmp_path / "motions"
    d.mkdir()
    return d


@pytest.fixture(scope="session")
def demo_video() -> Path:
    path = ROOT / "examples" / "sidestep_demo.mp4"
    if not path.exists():
        pytest.skip(f"缺少演示视频 {path}")
    return path
