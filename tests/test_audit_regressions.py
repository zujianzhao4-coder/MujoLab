"""Regression tests for codebase audit fixes, API contracts, and open-source portability.

All tests in this module are 100% asset-independent so they run reliably both locally
and in headless GitHub Actions CI without binary 3D meshes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts import agent_cli, bootstrap, fetch_assets
from studio.agent.mcp_server import handle_jsonrpc_message
from studio.agent.research_tools import ResearchAgentExecutor
from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.config import ROOT_DIR
from studio.core.registry import MODEL_BY_ID


def test_fetch_assets_fresh_clone_detects_missing_meshes_and_overlays_local_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh GitHub clones contain tracked XMLs without gitignored mesh binaries."""
    # Simulate a fresh clone with tracked XML present but no .stl/.obj meshes
    l7_dir = tmp_path / "models" / "robotera" / "l7"
    l7_dir.mkdir(parents=True)
    (l7_dir / "l7_29dof_neck_fixed.xml").write_text("<mujoco/>", encoding="utf-8")

    before = fetch_assets.inspect_assets(root_dir=tmp_path)
    l7_entry = next(m for m in before["models"] if m["model_id"] == "robotera_l7")
    assert l7_entry["xml_exists"] is True
    assert l7_entry["meshes_present"] is False
    assert l7_entry["exists"] is False

    # bootstrap.py --check must also detect missing mesh assets
    boot_before = bootstrap.inspect_bootstrap(tmp_path)
    assert "models/robotera/l7/l7_29dof_neck_fixed.xml" in boot_before["missing_models"]

    # Create a real local upstream git repo with nested layout matching anchor resolution
    upstream_repo = tmp_path / "upstream_l7"
    nested = upstream_repo / "resources" / "robots" / "l7"
    (nested / "meshes").mkdir(parents=True)
    (nested / "l7_29dof_neck_fixed.xml").write_text("<mujoco model='l7'/>", encoding="utf-8")
    (nested / "meshes" / "pelvis.stl").write_bytes(b"solid pelvis\nendsolid pelvis\n")

    subprocess.run(["git", "init", "-q"], cwd=upstream_repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=upstream_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=upstream_repo, check=True)
    subprocess.run(["git", "add", "."], cwd=upstream_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=upstream_repo, check=True)

    patched_source = dict(fetch_assets.SOURCE_BY_NAME["robotera_humanoid_lab"])
    patched_source["repo"] = str(upstream_repo)
    monkeypatch.setitem(fetch_assets.SOURCE_BY_NAME, "robotera_humanoid_lab", patched_source)

    logs: list[str] = []
    res = fetch_assets.download_sources(
        names=["robotera_humanoid_lab"],
        root_dir=tmp_path,
        log_cb=logs.append,
    )
    assert res["ok"] is True
    assert res["downloaded"] == ["robotera_humanoid_lab"]
    assert res["skipped"] == []
    assert (l7_dir / "meshes" / "pelvis.stl").is_file()
    assert not (l7_dir / ".git").exists(), "Nested .git metadata must never be copied into models/"

    after = fetch_assets.inspect_assets(root_dir=tmp_path)
    l7_after = next(m for m in after["models"] if m["model_id"] == "robotera_l7")
    assert l7_after["xml_exists"] is True
    assert l7_after["meshes_present"] is True
    assert l7_after["exists"] is True

    # Running a second time skips because mesh assets are now present
    res_second = fetch_assets.download_sources(
        names=["robotera_humanoid_lab"],
        root_dir=tmp_path,
        log_cb=logs.append,
    )
    assert res_second["downloaded"] == []
    assert res_second["skipped"] == ["robotera_humanoid_lab"]


def test_mcp_start_rl_training_exposes_and_forwards_framework(tmp_path: Path) -> None:
    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    try:
        executor = ResearchAgentExecutor(st)
        list_resp = handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            executor,
        )
        assert list_resp is not None
        tools = {t["name"]: t for t in list_resp["result"]["tools"]}
        assert len(tools) == 42
        fw_prop = tools["start_rl_training"]["inputSchema"]["properties"]["framework"]
        assert fw_prop["enum"] == ["mjx", "pytorch_mjlab"]

        res_pt = executor.execute(
            "start_rl_training",
            {
                "task": "walk",
                "framework": "pytorch_mjlab",
                "compute_target": "local",
                "dry_run": True,
            },
        )
        assert res_pt["ok"] is True
        assert res_pt["framework"] == "pytorch_mjlab"
        assert res_pt["payload"]["framework"] == "pytorch_mjlab"

        res_bad = executor.execute(
            "start_rl_training",
            {
                "task": "walk",
                "framework": "unknown_backend_xyz",
                "compute_target": "local",
                "dry_run": True,
            },
        )
        assert res_bad["ok"] is False
    finally:
        st.close()


def test_hand_status_contract_and_strict_route_input_validation(tmp_path: Path) -> None:
    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    app = create_app(st, motions_dir=tmp_path / "motions")
    try:
        with TestClient(app) as client:
            # GET /api/hand/status must honor API_CONTRACT.md §6.3 fields
            st_resp = client.get("/api/hand/status")
            assert st_resp.status_code == 200
            body = st_resp.json()
            assert isinstance(body.get("finger_forces"), dict)
            assert isinstance(body.get("wrist_target"), list) and len(body["wrist_target"]) == 3

            # Malformed numeric inputs must yield HTTP 400 (never 500 or NaN injection)
            assert client.post("/api/hand/start", json={"mode": "simulated", "smoothing": "nan"}).status_code == 400
            assert client.post("/api/hand/start", json={"mode": "simulated", "smoothing": "bad"}).status_code == 400
            assert client.post("/api/hand/config", json={"finger_scale": "not_a_list"}).status_code == 400
            assert client.post("/api/hand/config", json={"finger_scale": ["nan", 1.0]}).status_code == 400
            assert client.post("/api/hand/export_mp4", json={"duration_sec": "nan"}).status_code == 400
            assert client.post("/api/policy/export_mp4", json={"duration_sec": None}).status_code == 400
            assert client.post("/api/policy/export_mp4", json={"fps": "inf"}).status_code == 400
            assert client.post("/api/arena/export_mp4", json={"duration_sec": "nan"}).status_code == 400
            assert client.post("/api/export/scene_bundle", json={"duration_sec": None}).status_code == 400
            assert (
                client.post(
                    "/api/sim/showdown/run",
                    json={"motion_id": "preset:squat", "kp": "nan"},
                ).status_code
                == 400
            )
    finally:
        st.close()


def test_agent_cli_rejects_non_loopback_studio_url(capsys: pytest.CaptureFixture[str]) -> None:
    rc = agent_cli.main(["--studio-url", "https://evil.example.com", "status"])
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False


def test_packaging_cross_platform_markers_and_registry_licenses() -> None:
    pyproject = (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    reqs = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")

    # macOS-only pyobjc packages must carry a darwin environment marker
    for pkg in ("pyobjc-framework-Cocoa", "pyobjc-framework-WebKit"):
        assert any(
            pkg in line and 'sys_platform == "darwin"' in line
            for line in pyproject.splitlines()
        ), f"{pkg} in pyproject.toml must be guarded by sys_platform == 'darwin'"
        assert any(
            pkg in line and 'sys_platform == "darwin"' in line
            for line in reqs.splitlines()
        ), f"{pkg} in requirements.txt must be guarded by sys_platform == 'darwin'"

    # License metadata aligned with actual bundled upstream LICENSE files
    assert MODEL_BY_ID["fourier_n1"].license_name == "Apache-2.0"
    assert MODEL_BY_ID["fourier_gr2"].license_name == "GPL-3.0"
    assert MODEL_BY_ID["agibot_x2"].license_name == "MulanPSL-2.0"

    # .gitignore hygiene: keep PROJECT_STORY.md ignored and .env.example trackable
    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    assert "PROJECT_STORY.md" in gitignore
    assert "!.env.example" in gitignore
    assert (ROOT_DIR / ".env.example").is_file()
