"""Tests for extensible local environment detection, in-app deployment, and zero-dep bootstrap."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts import bootstrap, fetch_assets
from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.env_manager import (
    DeployContext,
    EnvCheckOutcome,
    EnvComponentSpec,
    EnvContext,
    EnvManager,
)


@pytest.fixture()
def env_client(tmp_path: Path):
    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    app = create_app(state=st, motions_dir=tmp_path / "motions")
    with TestClient(app) as client:
        yield client, st, tmp_path
    st.close()


def _wait_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        res = client.get(f"/api/env/jobs/{job_id}")
        assert res.status_code == 200
        last = res.json()["job"]
        if last["status"] in ("done", "failed", "cancelled"):
            return last
        time.sleep(0.05)
    return last


def test_env_status_catalog_and_health_summary(env_client) -> None:
    client, _st, _tmp = env_client

    status_res = client.get("/api/env/status")
    assert status_res.status_code == 200
    rep = status_res.json()
    assert rep["ok"] is True
    assert rep["readiness"] in ("ready", "degraded", "missing_required")
    assert rep["summary"]["total"] >= 14
    assert rep["summary"]["missing_required"] == 0
    assert rep["system"]["python_version"]
    assert rep["system"]["venv_exists"] is True
    assert rep["mirror"]["key"] == "tsinghua"
    assert len(rep["mirrors"]) >= 4

    ids = {c["id"] for c in rep["components"]}
    for comp in rep["components"]:
        assert isinstance(comp["installed_version"], str)
        assert isinstance(comp["detail"], str)
        assert isinstance(comp["hint"], str)
    for expected_id in (
        "python_venv",
        "opengl_mujoco",
        "core_python_deps",
        "pip_integrity",
        "models_robotera",
        "generated_mjcf",
        "tool_git",
    ):
        assert expected_id in ids

    # Category filter
    cat_res = client.get("/api/env/status?categories=runtime,models")
    assert cat_res.status_code == 200
    assert {c["category"] for c in cat_res.json()["components"]}.issubset({"runtime", "models"})

    # Component catalog
    cat_list = client.get("/api/env/components")
    assert cat_list.status_code == 200
    assert cat_list.json()["count"] == rep["summary"]["total"]

    # Health endpoint carries compact env readiness summary
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert "env" in health
    assert health["env"]["missing_required"] == 0


def test_extensible_plugin_component_lifecycle_and_deploy_all(env_client) -> None:
    client, st, tmp_path = env_client
    mgr: EnvManager = st.ensure_env()
    marker_file = tmp_path / "custom_plugin_ready.flag"

    def check_plugin(_ctx: EnvContext) -> EnvCheckOutcome:
        if marker_file.is_file():
            return EnvCheckOutcome(status="ok", installed_version="1.0.0", detail="插件资产已部署")
        return EnvCheckOutcome(status="missing", detail="缺少自定义扩展组件", actions=["install"])

    def deploy_plugin(_ctx: EnvContext, dctx: DeployContext) -> None:
        dctx.set_step("写入自定义扩展组件标记", 0.5)
        dctx.log(f"使用镜像 {dctx.mirror_key} ({dctx.mirror_url})")
        if not dctx.dry_run:
            marker_file.write_text("installed", encoding="utf-8")

    mgr.register(
        EnvComponentSpec(
            id="plugin_custom_pack",
            name="自定义具身插件包",
            category="weights",
            required=True,
            description="用于验证可扩展注册与一键部署闭环的测试插件",
            expected_version="1.0.0",
            estimated_size_mb=12,
            can_auto_deploy=True,
            check_fn=check_plugin,
            deploy_fn=deploy_plugin,
        )
    )

    before = client.get("/api/env/status?component_ids=plugin_custom_pack").json()
    assert before["components"][0]["status"] == "missing"
    assert before["readiness"] == "missing_required"

    # Trigger deploy_all (required missing -> deploys our custom plugin)
    dep = client.post("/api/env/deploy_all", json={"include_optional": False, "mirror": "aliyun"})
    assert dep.status_code == 200
    body = dep.json()
    assert body["ok"] is True
    job_id = body["job"]["job_id"]
    assert "plugin_custom_pack" in body["job"]["component_ids"]

    finished = _wait_job(client, job_id)
    assert finished["status"] == "done"
    assert finished["progress"] == pytest.approx(1.0)
    assert marker_file.is_file()
    assert any("aliyun" in line for line in finished["logs"])
    assert finished["post_status"]["summary"]["missing_required"] == 0

    after = client.get("/api/env/status?component_ids=plugin_custom_pack").json()
    assert after["components"][0]["status"] == "ok"


def test_env_dry_run_mirror_validation_and_cancellation(env_client) -> None:
    client, st, _tmp = env_client
    mgr: EnvManager = st.ensure_env()

    # Valid mirror switching
    m1 = client.post("/api/env/mirror", json={"mirror": "pypi"})
    assert m1.status_code == 200
    assert m1.json()["mirror"]["index_url"] == "https://pypi.org/simple"

    m2 = client.post("/api/env/mirror", json={"mirror": "custom", "custom_url": "https://mirror.example.org/simple"})
    assert m2.status_code == 200
    assert m2.json()["mirror"]["key"] == "custom"

    # Reject invalid mirror URL / unknown preset
    assert client.post("/api/env/mirror", json={"mirror": "custom", "custom_url": "ftp://bad"}).status_code == 400
    assert client.post("/api/env/mirror", json={"mirror": "unknown_mirror"}).status_code == 400

    # Reject unknown or non-auto-deployable component IDs
    assert client.post("/api/env/deploy", json={"component_id": "nonexistent_xyz"}).status_code == 404
    assert client.post("/api/env/deploy", json={"component_id": "tool_git"}).status_code == 400
    assert client.post("/api/env/deploy", json={}).status_code == 400

    # Dry-run built-in core_python_deps & models_robotera without modifying disk
    dry = client.post(
        "/api/env/deploy",
        json={"component_ids": ["core_python_deps", "models_robotera"], "mirror": "tsinghua", "dry_run": True},
    )
    assert dry.status_code == 200
    dry_job = _wait_job(client, dry.json()["job"]["job_id"])
    assert dry_job["status"] == "done"
    assert any("[dry-run]" in line and "requirements.txt" in line for line in dry_job["logs"])
    assert any("[dry-run]" in line and "fetch_assets.py" in line for line in dry_job["logs"])

    # Cancellation of a long-running job
    started_evt = threading.Event()

    def slow_deploy(_ctx: EnvContext, dctx: DeployContext) -> None:
        started_evt.set()
        for _ in range(100):
            dctx.check_cancelled()
            time.sleep(0.02)

    mgr.register(
        EnvComponentSpec(
            id="plugin_slow_task",
            name="慢速测试任务",
            category="tools",
            required=False,
            description="用于验证取消信号",
            can_auto_deploy=True,
            check_fn=lambda _c: EnvCheckOutcome(status="missing"),
            deploy_fn=slow_deploy,
        )
    )
    slow_res = client.post("/api/env/deploy", json={"component_id": "plugin_slow_task"})
    assert slow_res.status_code == 200
    slow_id = slow_res.json()["job"]["job_id"]
    assert started_evt.wait(timeout=2.0)

    # Concurrent mutating deploy returns 409 Conflict
    conflict = client.post("/api/env/deploy", json={"component_id": "generated_mjcf"})
    assert conflict.status_code == 409

    cancel_res = client.post(f"/api/env/jobs/{slow_id}/cancel")
    assert cancel_res.status_code == 200
    cancelled_job = _wait_job(client, slow_id)
    assert cancelled_job["status"] == "cancelled"


def test_env_websocket_and_frontend_markers(env_client) -> None:
    client, _st, _tmp = env_client
    with client.websocket_connect("/ws/env") as ws:
        ws.send_text(json.dumps({"kind": "status"}))
        msg = json.loads(ws.receive_text())
        assert msg["type"] == "env_status"
        assert msg["status"]["ok"] is True

    html = client.get("/").text
    assert 'id="chip-env"' in html
    assert 'id="env-drawer"' in html


def test_fetch_assets_dry_run_and_bootstrap_stdlib(tmp_path: Path) -> None:
    # fetch_assets dry-run works on empty root without invoking git clone
    logs: list[str] = []
    res = fetch_assets.download_sources(
        group="robotera",
        root_dir=tmp_path,
        dry_run=True,
        log_cb=logs.append,
    )
    assert res["ok"] is True
    assert len(res["downloaded"]) == 4
    assert all("[dry-run]" in line for line in logs)

    # bootstrap.py inspect & dry-run on empty checkout
    (tmp_path / "requirements.txt").write_text("mujoco==4.0.1\n", encoding="utf-8")
    check = bootstrap.inspect_bootstrap(tmp_path)
    assert check["ready"] is False
    assert check["venv"]["exists"] is False

    runner = bootstrap.BootstrapRunner(tmp_path)
    snap = runner.execute_sync(mirror="tsinghua", fetch_models=False, dry_run=True)
    assert snap["status"] == "done"
    assert any("-m venv" in line for line in snap["logs"])
    assert any("requirements.txt" in line for line in snap["logs"])

    # Verify bootstrap.py runs strictly with stdlib (even under /usr/bin/python3 if present)
    sys_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
    proc = subprocess.run(
        [sys_py, str(Path(__file__).resolve().parent.parent / "scripts" / "bootstrap.py"), "--check", "--json"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["ok"] is True
    assert "system" in parsed
