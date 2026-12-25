"""Tests for single-source versioning, self-updater, safe storage cleanup, and TTL caching."""

from __future__ import annotations

import io
import json
import subprocess
import time
import tomllib
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from scripts.bump_version import bump_version, main as bump_main
from studio.agent.acp_client import ACP_CLIENT_INFO
from studio.agent.cli_bridge import CLIAgentInfo, CLIAgentProvider, CLIAgentRegistry
from studio.agent.mcp_server import SERVER_INFO
from studio.api import routes_system
from studio.api.server import create_app
from studio.api.state import AppState
from studio.cli import _package_version
from studio.core import updater
from studio.core.config import ROOT_DIR
from studio.core.env_manager import EnvCheckOutcome, EnvComponentSpec, EnvContext, EnvManager
from studio.core.updater import (
    UpdateManager,
    check_for_updates,
    cleanup_workspace_storage,
    inspect_workspace_storage,
    invalidate_update_cache,
)
from studio.core.version import (
    APP_NAME,
    APP_VERSION,
    detect_install_mode,
    get_git_status_info,
    is_newer_version,
    parse_semver,
)


class _FakeHTTPResponse:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


@pytest.fixture()
def system_client(tmp_path: Path):
    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    app = create_app(state=st, motions_dir=tmp_path / "motions")
    with TestClient(app) as client:
        yield client, st, tmp_path
    st.close()


def _wait_update_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        res = client.get(f"/api/system/update/job/{job_id}")
        assert res.status_code == 200
        last = res.json()
        if last["status"] in ("done", "failed"):
            return last
        time.sleep(0.03)
    return last


def test_single_source_of_truth_version_consistency(system_client) -> None:
    client, _st, _tmp = system_client

    version_file = (ROOT_DIR / "VERSION").read_text(encoding="utf-8").strip()
    pyproject_data = tomllib.loads((ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    pyproject_ver = pyproject_data["project"]["version"]

    assert version_file == APP_VERSION
    assert pyproject_ver == APP_VERSION
    assert SERVER_INFO["version"] == APP_VERSION
    assert ACP_CLIENT_INFO["version"] == APP_VERSION
    assert _package_version() == APP_VERSION

    res = client.get("/api/system/version")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["app_name"] == APP_NAME
    assert body["version"] == APP_VERSION
    assert body["install_mode"] in ("git", "docker", "package")
    assert "git" in body
    assert "storage" in body
    assert set(body["storage"]["directories"].keys()) == {"logs", "work", "exports", "models", "policies"}


def test_semver_parsing_and_comparison_edge_cases() -> None:
    assert parse_semver("2.1.0") == (2, 1, 0)
    assert parse_semver("v2.1.1") == (2, 1, 1)
    assert parse_semver("V3.0.2-beta.1") == (3, 0, 2)
    assert parse_semver("2.1") == (2, 1, 0)

    assert is_newer_version("2.2.0", "2.1.0") is True
    assert is_newer_version("2.1.0", "2.1.0") is False
    assert is_newer_version("v2.1.1", "2.1.0") is True
    assert is_newer_version("2.0.9", "2.1.0") is False
    assert is_newer_version("not-a-version", "2.1.0") is False

    with pytest.raises(ValueError):
        parse_semver("abc")


def test_bump_version_script_atomic_update(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "VERSION").write_text("2.1.0\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "mujolab"\nversion = "2.1.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "package.json").write_text(
        json.dumps({"name": "mujolab-web", "version": "2.1.0"}, indent=2) + "\n",
        encoding="utf-8",
    )

    rc = bump_main(["2.2.0", "--root", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "git tag v2.2.0 && git push --tags" in out

    assert (tmp_path / "VERSION").read_text(encoding="utf-8") == "2.2.0\n"
    assert 'version = "2.2.0"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "frontend" / "package.json").read_text(encoding="utf-8"))["version"] == "2.2.0"

    with pytest.raises(ValueError):
        bump_version("v2.3.0", root_dir=tmp_path)


def test_update_check_mocked_releases_and_offline_fallback(
    system_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _st, _tmp = system_client
    invalidate_update_cache()
    monkeypatch.setenv("MUJOLAB_UPDATE_REPO", "example-org/mujolab-fork")

    # 1. Newer release v2.3.0 -> update_available = True
    def fake_urlopen_newer(req: Any, timeout: float = 6.0):
        assert "example-org/mujolab-fork/releases/latest" in req.full_url
        return _FakeHTTPResponse(
            {
                "tag_name": "v2.3.0",
                "html_url": "https://github.com/example-org/mujolab-fork/releases/tag/v2.3.0",
                "body": "## Highlights\n- New updater",
                "published_at": "2026-12-20T00:00:00Z",
            }
        )

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake_urlopen_newer)
    r_new = client.get("/api/system/update/check?force=true")
    assert r_new.status_code == 200
    d_new = r_new.json()
    assert d_new["ok"] is True
    assert d_new["repo"] == "example-org/mujolab-fork"
    assert d_new["current_version"] == APP_VERSION
    assert d_new["latest_version"] == "2.3.0"
    assert d_new["update_available"] is True
    assert d_new["network_ok"] is True
    assert "New updater" in d_new["release_notes"]

    # 2. Same version v2.1.0 -> update_available = False
    def fake_urlopen_same(_req: Any, timeout: float = 6.0):
        return _FakeHTTPResponse(
            {
                "tag_name": f"v{APP_VERSION}",
                "html_url": f"https://github.com/example-org/mujolab-fork/releases/tag/v{APP_VERSION}",
                "body": "",
                "published_at": "2026-12-01T00:00:00Z",
            }
        )

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake_urlopen_same)
    r_same = client.get("/api/system/update/check?force=true")
    assert r_same.status_code == 200
    d_same = r_same.json()
    assert d_same["ok"] is True
    assert d_same["latest_version"] == APP_VERSION
    assert d_same["update_available"] is False
    assert d_same["network_ok"] is True

    # 3. Graceful offline handling (never 500!)
    def fake_urlopen_offline(_req: Any, timeout: float = 6.0):
        raise urllib.error.URLError("Network is unreachable")

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake_urlopen_offline)
    monkeypatch.setattr(updater, "_probe_git_ls_remote_tags", lambda *_a, **_kw: (False, ""))
    r_off = client.get("/api/system/update/check?force=true")
    assert r_off.status_code == 200
    d_off = r_off.json()
    assert d_off["ok"] is True
    assert d_off["network_ok"] is False
    assert d_off["update_available"] is False
    assert d_off["note"]
    invalidate_update_cache()


def test_update_apply_dry_run_dirty_tree_and_non_git_guards(
    system_client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _st, _tmp = system_client

    # Build an isolated git repo with a clean commit + dirty file
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "VERSION").write_text("2.1.0\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "VERSION"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    # Introduce uncommitted dirty change
    (repo_dir / "dirty.txt").write_text("uncommitted", encoding="utf-8")

    iso_mgr = UpdateManager(root_dir=repo_dir)
    monkeypatch.setattr(routes_system, "UPDATE_MANAGER", iso_mgr)

    # 1. Dry-run succeeds without mutating anything even when tree is dirty
    r_dry = client.post(
        "/api/system/update/apply",
        json={"rebuild_frontend": False, "rebuild_app": False, "dry_run": True},
    )
    assert r_dry.status_code == 200
    dry_job = _wait_update_job(client, r_dry.json()["job_id"])
    assert dry_job["status"] == "done"
    assert dry_job["restart_required"] is False
    assert any("[dry-run]" in line and "git pull --ff-only" in line for line in dry_job["logs"])
    assert (repo_dir / "dirty.txt").read_text(encoding="utf-8") == "uncommitted"

    # 2. Non-dry-run refuses dirty working tree
    r_dirty = client.post(
        "/api/system/update/apply",
        json={"rebuild_frontend": False, "rebuild_app": False, "dry_run": False},
    )
    assert r_dirty.status_code == 200
    d_dirty = r_dirty.json()
    assert d_dirty["ok"] is False
    assert d_dirty["status"] == "failed"
    assert "未提交改动" in d_dirty["error"]
    assert "git stash" in d_dirty["error"]

    # 3. Non-git install mode (package / docker) refuses shell pull with clear upgrade_hint
    pkg_dir = tmp_path / "pkg_install"
    pkg_dir.mkdir()
    (pkg_dir / "VERSION").write_text("2.1.0\n", encoding="utf-8")
    assert detect_install_mode(pkg_dir) == "package"
    assert get_git_status_info(pkg_dir)["available"] is False

    pkg_mgr = UpdateManager(root_dir=pkg_dir)
    monkeypatch.setattr(routes_system, "UPDATE_MANAGER", pkg_mgr)
    r_pkg = client.post("/api/system/update/apply", json={"dry_run": False})
    assert r_pkg.status_code == 200
    d_pkg = r_pkg.json()
    assert d_pkg["status"] == "failed"
    assert "pip install -U mujolab" in d_pkg["upgrade_hint"]
    assert "github.com" in d_pkg["release_url"]

    # Docker mode hint
    monkeypatch.setenv("MUJOLAB_DOCKER", "1")
    assert detect_install_mode(pkg_dir) == "docker"
    d_docker = pkg_mgr.start_update(dry_run=False)
    assert d_docker["status"] == "failed"
    assert "docker compose pull" in d_docker["upgrade_hint"]

    # 404 on unknown job_id
    assert client.get("/api/system/update/job/upd-does-not-exist").status_code == 404


def test_workspace_storage_cleanup_protects_active_logs_and_exports(
    system_client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _st, _tmp = system_client
    ws = tmp_path / "ws"
    (ws / "logs" / "rotated_sub").mkdir(parents=True)
    (ws / "work" / "scratch_run").mkdir(parents=True)
    (ws / "exports").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "policies").mkdir(parents=True)

    # Protected active files
    active_log = ws / "logs" / "desktop_app.log"
    active_pid = ws / "logs" / "desktop_app.pid"
    active_log.write_text("active runtime log\n", encoding="utf-8")
    active_pid.write_text("12345\n", encoding="utf-8")

    # Cleanable rotated logs and work scratch files
    old_log = ws / "logs" / "desktop_app.log.1"
    old_sub_log = ws / "logs" / "rotated_sub" / "old.log"
    scratch_file = ws / "work" / "scratch_run" / "tmp.bin"
    work_top_file = ws / "work" / "temp.txt"
    old_log.write_bytes(b"x" * 2048)
    old_sub_log.write_bytes(b"y" * 1024)
    scratch_file.write_bytes(b"z" * 4096)
    work_top_file.write_bytes(b"w" * 512)

    # Read-only user asset directories (MUST NEVER be touched!)
    export_mp4 = ws / "exports" / "arena_demo.mp4"
    model_xml = ws / "models" / "robot.xml"
    policy_onnx = ws / "policies" / "walk.onnx"
    export_mp4.write_bytes(b"MP4" * 1000)
    model_xml.write_text("<mujoco/>", encoding="utf-8")
    policy_onnx.write_bytes(b"ONNX" * 500)

    before = inspect_workspace_storage(ws)
    assert before["directories"]["exports"]["cleanable"] is False
    assert before["directories"]["logs"]["cleanable"] is True
    assert before["directories"]["work"]["cleanable"] is True
    assert before["cleanable_bytes"] == 2048 + 1024 + 4096 + 512

    monkeypatch.setattr(updater, "ROOT_DIR", ws)
    res = client.post("/api/system/cleanup", json={"logs": True, "work": True})
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["freed_bytes"] == 2048 + 1024 + 4096 + 512
    assert body["removed_files"] == 4
    assert "logs/desktop_app.log" in body["protected_kept"]
    assert "logs/desktop_app.pid" in body["protected_kept"]

    # Cleanable items gone
    assert not old_log.exists()
    assert not old_sub_log.exists()
    assert not scratch_file.exists()
    assert not work_top_file.exists()

    # Protected & read-only user files completely intact
    assert active_log.read_text(encoding="utf-8") == "active runtime log\n"
    assert active_pid.read_text(encoding="utf-8") == "12345\n"
    assert export_mp4.read_bytes() == b"MP4" * 1000
    assert model_xml.read_text(encoding="utf-8") == "<mujoco/>"
    assert policy_onnx.read_bytes() == b"ONNX" * 500


def test_cli_agent_registry_parallel_and_cache_hit_speedup() -> None:
    calls = 0

    class _SlowMockProvider(CLIAgentProvider):
        def __init__(self, pid: str) -> None:
            self.id = pid
            self.name = f"Mock {pid}"
            self.binary = pid
            self.description = "Slow detect mock"

        def detect(self) -> CLIAgentInfo:
            nonlocal calls
            calls += 1
            time.sleep(0.04)
            return CLIAgentInfo(
                id=self.id,
                name=self.name,
                binary=self.binary,
                description=self.description,
                installed=True,
                binary_path=f"/usr/bin/{self.binary}",
                version="1.0.0",
                supports_mcp=True,
                supports_stream_json=True,
                install_hint="",
                mcp_setup_cmd="",
            )

        def build_command(self, binary_path: str, prompt: str, *, mcp_config_path: Path, model: str | None = None) -> list[str]:
            return [binary_path, prompt]

    reg = CLIAgentRegistry()
    reg._providers.clear()
    reg.invalidate_cache()
    for i in range(4):
        reg.register(_SlowMockProvider(f"mock_{i}"))

    # 1st call runs in parallel (~40ms instead of 160ms)
    t0 = time.perf_counter()
    first = reg.detect_all()
    elapsed_first = time.perf_counter() - t0
    assert [p["id"] for p in first] == ["mock_0", "mock_1", "mock_2", "mock_3"]
    assert calls == 4
    assert elapsed_first < 0.14

    # 2nd call hits 60s TTL cache (< 5ms)
    t1 = time.perf_counter()
    second = reg.detect_all()
    elapsed_second = time.perf_counter() - t1
    assert second == first
    assert calls == 4
    assert elapsed_second < 0.005

    # force=True refreshes cache
    reg.detect_all(force=True)
    assert calls == 8


def test_env_manager_inspect_ttl_cache_and_invalidation(tmp_path: Path) -> None:
    mgr = EnvManager(root_dir=tmp_path, register_defaults=False)
    check_calls = 0

    def counting_check(_ctx: EnvContext) -> EnvCheckOutcome:
        nonlocal check_calls
        check_calls += 1
        return EnvCheckOutcome(status="ok", installed_version="1.0.0", detail=f"run #{check_calls}")

    mgr.register(
        EnvComponentSpec(
            id="cached_comp",
            name="Cached Component",
            category="runtime",
            required=True,
            description="Test TTL cache",
            check_fn=counting_check,
        )
    )

    r1 = mgr.inspect()
    r2 = mgr.inspect()
    assert check_calls == 1
    assert r1["checked_at"] == r2["checked_at"]

    # Filtered inspect bypasses full cache
    mgr.inspect(categories=["runtime"])
    assert check_calls == 2

    # force=True bypasses cache
    r3 = mgr.inspect(force=True)
    assert check_calls == 3
    assert r3["components"][0]["detail"] == "run #3"

    # set_mirror invalidates cache
    mgr.set_mirror("pypi")
    mgr.inspect()
    assert check_calls == 4

    # Direct invalidate_cache() invalidates cache
    mgr.invalidate_cache()
    mgr.inspect()
    assert check_calls == 5


def test_build_app_resolve_codesign_identity_priority_and_dr(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import build_app

    # 1. Explicit adhoc bypasses keychain lookup
    assert build_app.resolve_codesign_identity("Apple Development: Test", adhoc=True) == ("-", None, None)

    sample_dev_id = '  1) ' + ('A' * 40) + ' "Developer ID Application: Example Corp (TEAMID1234)"\n'
    sample_apple_dev = '  2) ' + ('B' * 40) + ' "Apple Development: Example Dev (DEV0000001)"\n'
    sample_other = '  3) ' + ('C' * 40) + ' "Self-Signed Dev"\n'

    def make_fake_run(identities_out: str, subject_by_cn: dict[str, str]):
        def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            if cmd[:4] == ["security", "find-identity", "-v", "-p"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=identities_out, stderr="")
            if cmd[:3] == ["security", "find-certificate", "-c"]:
                cn = cmd[3]
                if cn in subject_by_cn:
                    return subprocess.CompletedProcess(cmd, 0, stdout=f"CERT:{cn}", stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not found")
            if cmd[:2] == ["openssl", "x509"]:
                inp = str(_kw.get("input") or "")
                cn = inp.removeprefix("CERT:")
                return subprocess.CompletedProcess(cmd, 0, stdout=subject_by_cn.get(cn, ""), stderr="")
            raise AssertionError(f"Unexpected command: {cmd}")

        return _fake_run

    subjects = {
        "Developer ID Application: Example Corp (TEAMID1234)": "subject=C=US,O=Example,OU=TEAMID1234,CN=Developer ID Application: Example Corp (TEAMID1234)\n",
        "Apple Development: Example Dev (DEV0000001)": "subject=C=US,O=Example Dev,OU=TEAM123456,CN=Apple Development: Example Dev (DEV0000001),UID=TESTUID001\n",
        "Self-Signed Dev": "subject=CN=Self-Signed Dev\n",
    }

    # 2. Developer ID Application wins over Apple Development
    monkeypatch.delenv("MACOS_SIGN_IDENTITY", raising=False)
    monkeypatch.setattr(build_app.subprocess, "run", make_fake_run(sample_dev_id + sample_apple_dev + sample_other, subjects))
    ident, team_id, req = build_app.resolve_codesign_identity()
    assert ident == "Developer ID Application: Example Corp (TEAMID1234)"
    assert team_id == "TEAMID1234"
    assert req is None

    # 3. Apple Development builds TeamID-anchored Designated Requirement
    monkeypatch.setattr(build_app.subprocess, "run", make_fake_run(sample_apple_dev + sample_other, subjects))
    ident, team_id, req = build_app.resolve_codesign_identity()
    assert ident == "Apple Development: Example Dev (DEV0000001)"
    assert team_id == "TEAM123456"
    assert req == (
        'designated => identifier "dev.mujolab.app" and anchor apple generic '
        "and certificate 1[field.1.2.840.113635.100.6.2.1] /* exists */ "
        'and certificate leaf[subject.OU] = "TEAM123456"'
    )

    # 4. Explicit identity / env overrides auto-discovery
    monkeypatch.setenv("MACOS_SIGN_IDENTITY", "Self-Signed Dev")
    ident, team_id, req = build_app.resolve_codesign_identity()
    assert ident == "Self-Signed Dev"
    assert team_id is None
    assert req is None

    ident, team_id, req = build_app.resolve_codesign_identity("Apple Development: Example Dev (DEV0000001)")
    assert ident == "Apple Development: Example Dev (DEV0000001)"
    assert team_id == "TEAM123456"
    assert req is not None and 'subject.OU] = "TEAM123456"' in req

    # 5. Other cert fallback, then ad-hoc when keychain is empty
    monkeypatch.delenv("MACOS_SIGN_IDENTITY", raising=False)
    monkeypatch.setattr(build_app.subprocess, "run", make_fake_run(sample_other, subjects))
    assert build_app.resolve_codesign_identity() == ("Self-Signed Dev", None, None)

    monkeypatch.setattr(build_app.subprocess, "run", make_fake_run("     0 valid identities found\n", subjects))
    assert build_app.resolve_codesign_identity() == ("-", None, None)


def test_build_app_monotonic_build_number_and_inplace_inode(tmp_path: Path) -> None:
    import plistlib
    from scripts import build_app

    bundle = tmp_path / "MujoLab.app"
    plist_path = bundle / "Contents" / "Info.plist"
    (bundle / "Contents" / "MacOS").mkdir(parents=True)
    (bundle / "Contents" / "Resources").mkdir(parents=True)
    (bundle / "Contents" / "_CodeSignature").mkdir(parents=True)
    (bundle / "Contents" / "_CodeSignature" / "CodeResources").write_text("old", encoding="utf-8")
    (bundle / "Contents" / "MacOS" / "MujoLab").write_bytes(b"old-bin")
    plist_path.write_text(
        build_app.render_info_plist("2.1.0", build_number="2.1.0"),
        encoding="utf-8",
    )

    # Non-numeric legacy CFBundleVersion resets cleanly to semver base integer (210)
    assert build_app.compute_next_build_number("2.1.0", plist_path) == 210
    plist_path.write_text(build_app.render_info_plist("2.1.0", build_number=210), encoding="utf-8")
    assert build_app.compute_next_build_number("2.1.0", plist_path) == 211

    staged = tmp_path / "staged" / "MujoLab.app"
    (staged / "Contents" / "MacOS").mkdir(parents=True)
    (staged / "Contents" / "Resources").mkdir(parents=True)
    (staged / "Contents" / "MacOS" / "MujoLab").write_bytes(b"new-bin")
    (staged / "Contents" / "Resources" / "AppIcon.icns").write_bytes(b"icns")
    (staged / "Contents" / "Info.plist").write_text(
        build_app.render_info_plist("2.1.0", build_number=211),
        encoding="utf-8",
    )

    inode_before = bundle.stat().st_ino
    build_app._sync_bundle_contents_in_place(staged, bundle)
    inode_after = bundle.stat().st_ino

    assert inode_after == inode_before
    assert not (bundle / "Contents" / "_CodeSignature").exists()
    assert (bundle / "Contents" / "MacOS" / "MujoLab").read_bytes() == b"new-bin"
    assert (bundle / "Contents" / "Resources" / "AppIcon.icns").read_bytes() == b"icns"
    parsed = plistlib.loads(plist_path.read_bytes())
    assert parsed["CFBundleShortVersionString"] == "2.1.0"
    assert parsed["CFBundleVersion"] == "211"


def test_should_refresh_macos_app_conditions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import build_app

    app = tmp_path / "MujoLab.app"
    (app / "Contents").mkdir(parents=True)
    plist_path = app / "Contents" / "Info.plist"
    plist_path.write_text(build_app.render_info_plist("2.1.0", build_number=210), encoding="utf-8")

    # Signed with TeamIdentifier + matching version + unrelated change -> skip rebuild
    monkeypatch.setattr(
        updater.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd,
            0,
            stdout="",
            stderr="Authority=Apple Development: Test\nTeamIdentifier=TEAM123456\n",
        ),
    )
    need, msg = updater.should_refresh_macos_app({"studio/core/sim.py"}, "2.1.0", app_path=app)
    assert need is False
    assert "最新状态" in msg

    # Trigger file changed -> refresh
    need, _ = updater.should_refresh_macos_app({"app/app_launcher.c"}, "2.1.0", app_path=app)
    assert need is True

    # Version mismatch -> refresh
    need, _ = updater.should_refresh_macos_app(set(), "2.2.0", app_path=app)
    assert need is True

    # Ad-hoc signature -> refresh
    monkeypatch.setattr(
        updater.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd,
            0,
            stdout="",
            stderr="Signature=adhoc\nTeamIdentifier=not set\n",
        ),
    )
    need, _ = updater.should_refresh_macos_app(set(), "2.1.0", app_path=app)
    assert need is True

    # TeamIdentifier present but Designated Requirement pinned to bare CDHash -> refresh
    captured_cmds: list[list[str]] = []

    def _fake_bare_cdhash(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout='designated => cdhash H"0123456789abcdef0123456789abcdef01234567"\n',
            stderr="Authority=Apple Development: Test\nTeamIdentifier=TEAM123456\n",
        )

    monkeypatch.setattr(updater.subprocess, "run", _fake_bare_cdhash)
    need, msg = updater.should_refresh_macos_app(set(), "2.1.0", app_path=app)
    assert need is True
    assert "CDHash" in msg
    assert captured_cmds and "-r-" in captured_cmds[0]


def test_relaunch_endpoint_desktop_and_web_modes(
    system_client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _st, _tmp = system_client
    spawned: list[tuple[list[str], dict[str, Any]]] = []
    scheduled_timers: list[float] = []

    class _FakeTimer:
        def __init__(self, interval: float, _fn: Any) -> None:
            self.interval = interval
            self.daemon = False

        def start(self) -> None:
            scheduled_timers.append(self.interval)

    monkeypatch.setattr(
        updater.subprocess,
        "Popen",
        lambda cmd, **kw: spawned.append((list(cmd), dict(kw))) or object(),
    )
    monkeypatch.setattr(updater.threading, "Timer", _FakeTimer)
    monkeypatch.setattr(updater.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(updater, "ROOT_DIR", tmp_path)
    monkeypatch.delenv("MUJOLAB_LOG_DIR", raising=False)
    fake_home = tmp_path / "fake_home"
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))

    # 1. Desktop app mode (/Applications/MujoLab.app)
    fake_app = tmp_path / "MujoLab.app"
    fake_app.mkdir()
    missing_user_app = tmp_path / "MissingUser.app"
    monkeypatch.setattr(updater, "_DEFAULT_MACOS_APP_PATH", fake_app)
    monkeypatch.setattr(updater, "_USER_MACOS_APP_PATH", missing_user_app)

    res = client.post("/api/system/update/relaunch")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["mode"] == "desktop_app"
    assert len(spawned) == 1
    cmd, kw = spawned[0]
    assert cmd[0] == "/bin/sh"
    assert "open -a" in cmd[2]
    assert str(fake_app) in cmd
    assert kw["start_new_session"] is True
    assert kw["stdin"] == subprocess.DEVNULL
    assert (fake_home / "Library" / "Logs" / "MujoLab" / "relaunch.log").exists()
    assert not (tmp_path / "logs" / "relaunch.log").exists()
    assert scheduled_timers and scheduled_timers[0] == pytest.approx(0.35)

    # 2. User-scoped desktop app fallback (~/Applications/MujoLab.app)
    spawned.clear()
    scheduled_timers.clear()
    user_app = tmp_path / "user_apps" / "MujoLab.app"
    user_app.mkdir(parents=True)
    monkeypatch.setattr(updater, "_DEFAULT_MACOS_APP_PATH", tmp_path / "MissingSystem.app")
    monkeypatch.setattr(updater, "_USER_MACOS_APP_PATH", user_app)
    assert updater.resolve_installed_macos_app() == user_app

    res_user = client.post("/api/system/update/relaunch")
    assert res_user.status_code == 200
    assert res_user.json()["mode"] == "desktop_app"
    assert len(spawned) == 1
    assert str(user_app) in spawned[0][0]

    # 3. Local web process mode (no .app installed in either location)
    spawned.clear()
    scheduled_timers.clear()
    monkeypatch.setattr(updater, "_DEFAULT_MACOS_APP_PATH", tmp_path / "Missing.app")
    monkeypatch.setattr(updater, "_USER_MACOS_APP_PATH", missing_user_app)
    assert updater.resolve_installed_macos_app() is None

    res2 = client.post("/api/system/update/relaunch")
    assert res2.status_code == 200
    body2 = res2.json()
    assert body2["ok"] is True
    assert body2["mode"] == "web_process"
    assert len(spawned) == 1
    assert 'exec "$@"' in spawned[0][0][2]
    assert spawned[0][1]["start_new_session"] is True

    # 4. MUJOLAB_LOG_DIR overrides relaunch.log location (avoids ~/Desktop writes)
    custom_logs = tmp_path / "external_logs"
    monkeypatch.setenv("MUJOLAB_LOG_DIR", str(custom_logs))
    res3 = client.post("/api/system/update/relaunch")
    assert res3.status_code == 200
    assert (custom_logs / "relaunch.log").exists()

    # 5. Non-macOS without MUJOLAB_LOG_DIR falls back to <root>/logs/relaunch.log
    monkeypatch.delenv("MUJOLAB_LOG_DIR", raising=False)
    monkeypatch.setattr("app.desktop_app.sys.platform", "linux")
    res4 = client.post("/api/system/update/relaunch")
    assert res4.status_code == 200
    assert (tmp_path / "logs" / "relaunch.log").exists()


def test_update_check_detects_commits_behind_without_new_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_dir = tmp_path / "git_repo"
    repo_dir.mkdir()
    (repo_dir / ".git").mkdir()
    (repo_dir / "VERSION").write_text("2.2.0\n", encoding="utf-8")

    invalidate_update_cache()
    monkeypatch.setattr(updater, "_git_fetch_origin", lambda *_a, **_kw: True)
    monkeypatch.setattr(updater, "_git_commits_behind", lambda *_a, **_kw: (3, "origin/main"))
    monkeypatch.setattr(
        updater,
        "_fetch_github_json",
        lambda *_a, **_kw: (None, 404, "未找到 GitHub Release"),
    )
    monkeypatch.setattr(updater, "_probe_git_ls_remote_tags", lambda *_a, **_kw: (False, ""))
    monkeypatch.setattr(updater, "resolve_installed_macos_app", lambda *_a, **_kw: None)

    res = check_for_updates(force=True, repo="example-org/mujolab", root_dir=repo_dir)
    assert res["ok"] is True
    assert res["commits_behind"] == 3
    assert res["behind_ref"] == "origin/main"
    assert res["update_available"] is True
    assert res["network_ok"] is True
    assert "3 次提交" in res["note"]
    invalidate_update_cache()


def test_desktop_app_is_under_desktop_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import desktop_app

    fake_home = tmp_path / "home"
    desktop_proj = fake_home / "Desktop" / "MujoLab"
    normal_proj = fake_home / "Projects" / "MujoLab"
    desktop_proj.mkdir(parents=True)
    normal_proj.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))

    assert desktop_app._is_under_desktop(desktop_proj) is True
    assert desktop_app._is_under_desktop(normal_proj) is False

