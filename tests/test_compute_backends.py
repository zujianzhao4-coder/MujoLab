"""Tests for pluggable Compute & BYOGPU architecture (compute registry, runners, and API routes)."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.rl.compute import (
    ComputeProbeResult,
    ComputeProvider,
    ComputeRegistry,
    ComputeTargetConfig,
    ComputeTargetNotFoundError,
    LocalComputeProvider,
    SSHComputeProvider,
)


def _fake_colab_probe(force: bool = False) -> dict[str, Any]:
    return {
        "installed": True,
        "available": True,
        "cli_path": "/mock/bin/colab",
        "balance": 1200.5,
        "usage_rate": 4.05,
        "active_assignments": 1,
        "sessions": [{"name": "l7-rl-lab", "gpu": "L4", "raw": "[l7-rl-lab] Hardware: L4"}],
        "checked_at": time.time(),
        "cached": not force,
        "error": "",
    }


def _make_client(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AppState, TestClient, Path]:
    cfg_dir = tmp_path / "studio_config"
    monkeypatch.setenv("ROBOTERA_CONFIG_DIR", str(cfg_dir))

    m_dir = tmp_path / "motions"
    m_dir.mkdir(exist_ok=True)
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(exist_ok=True)
    pol_dir = tmp_path / "policies"
    pol_dir.mkdir(exist_ok=True)

    state = AppState(motions_dir=m_dir, exports_dir=exports_dir, policies_dir=pol_dir)
    mgr = state.ensure_rl()
    mgr.probe_colab = _fake_colab_probe  # type: ignore[method-assign]
    app = create_app(state, motions_dir=m_dir, examples_dir=project_root / "examples")
    return state, TestClient(app), cfg_dir / "compute_targets.json"


# ---------------------------------------------------------------------------
# 1. Built-in targets & local probe structure
# ---------------------------------------------------------------------------
def test_builtin_targets_and_local_probe_structure(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "compute_targets.json"
    reg = ComputeRegistry(
        config_path=cfg_path,
        root_dir=project_root,
        colab_prober=_fake_colab_probe,
    )
    # Read-only init must not eagerly create config file
    assert not cfg_path.exists()

    targets = reg.list_targets()
    ids = [t["id"] for t in targets]
    assert ids[:2] == ["local", "colab"]
    assert targets[0]["builtin"] is True
    assert targets[1]["builtin"] is True
    assert "本机算力" in targets[0]["name"]
    assert "Colab" in targets[1]["name"]

    providers = reg.list_providers()
    assert {p["kind"] for p in providers} >= {"local", "ssh", "colab"}

    # Real local probe structure
    local_probe = reg.probe_target("local")
    assert isinstance(local_probe, ComputeProbeResult)
    d = local_probe.as_dict()
    assert d["target_id"] == "local"
    assert d["kind"] == "local"
    assert isinstance(d["available"], bool) and d["available"] is True
    assert d["status"] in ("ready", "degraded", "unavailable")
    assert d["accelerator"] in ("cuda", "mps", "cpu", "colab", "unknown")
    assert isinstance(d["gpus"], list)
    assert isinstance(d["python_version"], str) and len(d["python_version"]) >= 3
    assert isinstance(d["jax_mjx_ready"], bool)
    assert isinstance(d["torch_ready"], bool)
    assert isinstance(d["detail"], str) and len(d["detail"]) > 0
    assert isinstance(d["checked_at"], float) and d["checked_at"] > 0

    # Mocked CUDA nvidia-smi local probe
    monkeypatch.setattr("studio.rl.compute.shutil.which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)

    def _fake_smi(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("shell", False) is False
        assert cmd[0] == "/usr/bin/nvidia-smi"
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="0, NVIDIA GeForce RTX 4090, 24564, 22010, 550.54.15\n",
            stderr="",
        )

    monkeypatch.setattr("studio.rl.compute.subprocess.run", _fake_smi)
    monkeypatch.setattr("studio.rl.compute._has_module", lambda mod: mod in ("jax", "mujoco", "mujoco.mjx", "optax", "torch"))
    cuda_probe = LocalComputeProvider(rl_dir=project_root / "rl_lab").probe(reg.get_target("local"))
    assert cuda_probe.available is True
    assert cuda_probe.status == "ready"
    assert cuda_probe.accelerator == "cuda"
    assert cuda_probe.jax_mjx_ready is True
    assert cuda_probe.torch_ready is True
    assert len(cuda_probe.gpus) == 1
    assert cuda_probe.gpus[0]["name"] == "NVIDIA GeForce RTX 4090"
    assert cuda_probe.gpus[0]["memory_total_mb"] == 24564.0


# ---------------------------------------------------------------------------
# 2. SSH target CRUD, persistence (0600), and strict injection guards
# ---------------------------------------------------------------------------
def test_ssh_target_crud_persistence_and_security_validation(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "cfg" / "compute_targets.json"
    reg = ComputeRegistry(config_path=cfg_path, root_dir=project_root)

    # Create SSH GPU target
    created = reg.upsert_target(
        {
            "id": "lab-rtx4090",
            "name": "Lab RTX 4090 Node",
            "kind": "ssh",
            "host": "10.20.30.40",
            "port": 2222,
            "user": "researcher",
            "identity_file": "~/.ssh/id_ed25519",
            "remote_workdir": "~/mujolab_rl_runs",
            "python_bin": "python3",
            "conda_env": "mjx_rl",
            "gpu_hint": "RTX 4090",
            "extra_env": {"CUDA_VISIBLE_DEVICES": "0"},
        }
    )
    assert created["id"] == "lab-rtx4090"
    assert created["builtin"] is False
    assert created["port"] == 2222
    assert cfg_path.is_file()
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600

    # Reload into a brand-new registry instance from disk
    reg2 = ComputeRegistry(config_path=cfg_path, root_dir=project_root)
    reloaded = reg2.get_target("lab-rtx4090")
    assert reloaded.host == "10.20.30.40"
    assert reloaded.user == "researcher"
    assert reloaded.conda_env == "mjx_rl"
    assert reloaded.extra_env == {"CUDA_VISIBLE_DEVICES": "0"}

    # Update preserves created_at
    orig_created_at = created["created_at"]
    updated = reg2.upsert_target(
        {
            "id": "lab-rtx4090",
            "name": "Lab 2x RTX 4090",
            "kind": "ssh",
            "host": "gpu01.lab.internal",
            "port": 22,
            "user": "researcher",
        }
    )
    assert updated["name"] == "Lab 2x RTX 4090"
    assert updated["host"] == "gpu01.lab.internal"
    assert updated["created_at"] == orig_created_at

    # Mocked SSH probe checks argv list & JSON parsing (never shell=True)
    captured_ssh_cmds: list[list[str]] = []

    def _fake_ssh_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("shell", False) is False
        captured_ssh_cmds.append(list(cmd))
        payload = {
            "python_version": "3.11.9",
            "system": "Linux",
            "machine": "x86_64",
            "gpus": [{"index": 0, "name": "NVIDIA A100-SXM4-80GB", "memory_total_mb": 81920.0, "memory_free_mb": 80000.0}],
            "jax_mjx_ready": True,
            "optax_ready": True,
            "torch_ready": True,
        }
        return subprocess.CompletedProcess(cmd, 0, stdout="Welcome banner\n" + json.dumps(payload) + "\n", stderr="")

    monkeypatch.setattr("studio.rl.compute.shutil.which", lambda name: "/usr/bin/ssh" if name == "ssh" else None)
    monkeypatch.setattr("studio.rl.compute.subprocess.run", _fake_ssh_run)
    probe_res = reg2.probe_target("lab-rtx4090")
    assert probe_res.available is True
    assert probe_res.status == "ready"
    assert probe_res.accelerator == "cuda"
    assert probe_res.jax_mjx_ready is True
    assert probe_res.gpus[0]["name"] == "NVIDIA A100-SXM4-80GB"
    assert captured_ssh_cmds
    ssh_argv = captured_ssh_cmds[0]
    assert "-o" in ssh_argv and "BatchMode=yes" in ssh_argv and "ConnectTimeout=6" in ssh_argv
    assert "--" in ssh_argv and "researcher@gpu01.lab.internal" in ssh_argv

    # Builtin delete and overwrite must fail with ValueError
    for builtin_id in ("local", "colab"):
        with pytest.raises(ValueError):
            reg2.delete_target(builtin_id)
        with pytest.raises(ValueError):
            reg2.upsert_target({"id": builtin_id, "name": "Hijack", "kind": "ssh", "host": "1.2.3.4", "user": "root"})

    # Reject injection / bad payloads / plaintext passwords
    bad_payloads = [
        {"id": "bad-host-opt", "name": "x", "kind": "ssh", "host": "-oProxyCommand=id", "user": "ubuntu"},
        {"id": "bad-host-cmd", "name": "x", "kind": "ssh", "host": "10.0.0.1;rm -rf /", "user": "ubuntu"},
        {"id": "bad-host-sub", "name": "x", "kind": "ssh", "host": "host$(whoami)", "user": "ubuntu"},
        {"id": "bad-user-opt", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "-oUser=root"},
        {"id": "bad-user-cmd", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "root;id"},
        {"id": "bad-port-hi", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu", "port": 70000},
        {"id": "bad-port-zero", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu", "port": 0},
        {"id": "bad-key-opt", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu", "identity_file": "-oFoo=bar"},
        {"id": "bad-workdir", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu", "remote_workdir": "~/runs;id"},
        {"id": "bad-pybin", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu", "python_bin": "python3 | cat"},
        {"id": "bad-pybin-nl", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu", "python_bin": "python3\nid"},
        {"id": "bad-pw", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu", "password": "secret123"},
        {"id": "-invalid-id", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu"},
        {"id": "UPPER_BAD", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu"},
        {"id": "a", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "ubuntu"},
    ]
    for payload in bad_payloads:
        with pytest.raises(ValueError, match=r".+"):
            reg2.upsert_target(payload)

    # Delete user target cleanly
    assert reg2.delete_target("lab-rtx4090") == "lab-rtx4090"
    with pytest.raises(ComputeTargetNotFoundError):
        reg2.get_target("lab-rtx4090")
    reg3 = ComputeRegistry(config_path=cfg_path, root_dir=project_root)
    assert [t["id"] for t in reg3.list_targets()] == ["local", "colab"]


# ---------------------------------------------------------------------------
# 3. Custom ComputeProvider plugin registration & command resolution
# ---------------------------------------------------------------------------
class _DummySlurmProvider(ComputeProvider):
    kind = "slurm"
    display_name = "University SLURM Cluster"
    description = "Example custom ComputeProvider plugin"

    def probe(self, target: ComputeTargetConfig) -> ComputeProbeResult:
        return ComputeProbeResult(
            target_id=target.id,
            kind=self.kind,
            available=True,
            status="ready",
            accelerator="cuda",
            gpus=[{"index": 0, "name": "H100-SXM5-80GB", "memory_total_mb": 81920.0}],
            python_version="3.12.0",
            jax_mjx_ready=True,
            torch_ready=True,
            detail="SLURM partition gpu_h100 ready",
        )

    def build_train_command(self, target: ComputeTargetConfig, job_spec: dict[str, Any]) -> list[str]:
        return [
            "srun",
            "--gres=gpu:1",
            "--job-name",
            str(job_spec.get("policy_id") or "l7_job"),
            target.python_bin,
            "rl_lab/local_runner.py",
            "--task",
            str(job_spec["task"]),
            "--iterations",
            str(job_spec["iterations"]),
        ]


def test_custom_compute_provider_plugin_registration(tmp_path: Path, project_root: Path) -> None:
    reg = ComputeRegistry(config_path=tmp_path / "compute_targets.json", root_dir=project_root)
    plugin = _DummySlurmProvider()
    reg.register_provider(plugin)

    # Duplicate registration without replace=True must raise
    with pytest.raises(ValueError):
        reg.register_provider(plugin)
    reg.register_provider(plugin, replace=True)

    assert any(p["kind"] == "slurm" and p["builtin"] is False for p in reg.list_providers())

    custom_target = ComputeTargetConfig(
        id="uni-slurm-h100",
        name="Campus H100 SLURM",
        kind="slurm",
        gpu_hint="H100",
        python_bin="python3",
    )
    reg.register_target(custom_target, persist=False)
    assert any(t["id"] == "uni-slurm-h100" for t in reg.list_targets())

    probe = reg.probe_target("uni-slurm-h100")
    assert probe.status == "ready"
    assert probe.accelerator == "cuda"
    assert probe.gpus[0]["name"] == "H100-SXM5-80GB"

    cmd = reg.resolve_train_command(
        "uni-slurm-h100",
        {"task": "walk", "iterations": 250, "num_envs": 4096, "policy_id": "l7_walk_slurm"},
    )
    assert cmd[:4] == ["srun", "--gres=gpu:1", "--job-name", "l7_walk_slurm"]
    assert "--task" in cmd and "walk" in cmd


# ---------------------------------------------------------------------------
# 4. Standalone CLI runners: local_runner.py & ssh_runner.py (--dry-run)
# ---------------------------------------------------------------------------
def test_local_runner_and_ssh_runner_dry_run(tmp_path: Path, project_root: Path) -> None:
    out_local = tmp_path / "out_local"
    p_local = subprocess.run(
        [
            sys.executable,
            str(project_root / "rl_lab" / "local_runner.py"),
            "--task",
            "stand",
            "--output-dir",
            str(out_local),
            "--iterations",
            "20",
            "--num-envs",
            "64",
            "--policy-id",
            "l7_local_dry",
            "--install-policy",
            "--dry-run",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert p_local.returncode == 0, p_local.stderr
    assert "[LocalRunner] DRY RUN" in p_local.stdout
    assert "train_l7_mjx.py" in p_local.stdout
    assert "--iterations 20" in p_local.stdout
    assert "--num-envs 64" in p_local.stdout

    # Mimic task routes to train_l7_mimic.py
    p_mimic = subprocess.run(
        [
            sys.executable,
            str(project_root / "rl_lab" / "local_runner.py"),
            "--task",
            "shanshenbu",
            "--output-dir",
            str(tmp_path / "out_mimic"),
            "--iterations",
            "15",
            "--num-envs",
            "32",
            "--dry-run",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert p_mimic.returncode == 0, p_mimic.stderr
    assert "train_l7_mimic.py" in p_mimic.stdout
    assert "--ref-npz" in p_mimic.stdout

    # Verify local_runner gives crisp actionable pip install hint when mujoco-mjx/optax is missing
    if importlib.util.find_spec("mujoco.mjx") is None:
        p_miss = subprocess.run(
            [
                sys.executable,
                str(project_root / "rl_lab" / "local_runner.py"),
                "--task",
                "stand",
                "--output-dir",
                str(tmp_path / "out_missing_deps"),
                "--iterations",
                "1",
                "--num-envs",
                "16",
            ],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        assert p_miss.returncode != 0
        assert "pip install jax[cuda12] mujoco-mjx optax onnx" in p_miss.stderr

    # SSH runner dry-run prints all 4 steps safely quoted
    out_ssh = tmp_path / "out_ssh"
    p_ssh = subprocess.run(
        [
            sys.executable,
            str(project_root / "rl_lab" / "ssh_runner.py"),
            "--host",
            "gpu.example.org",
            "--user",
            "ubuntu",
            "--port",
            "2222",
            "--identity-file",
            "~/.ssh/id_ed25519",
            "--remote-workdir",
            "~/mujolab_rl_runs",
            "--python-bin",
            "python3",
            "--conda-env",
            "mjx_env",
            "--env",
            "CUDA_VISIBLE_DEVICES=0",
            "--task",
            "walk",
            "--output-dir",
            str(out_ssh),
            "--iterations",
            "50",
            "--num-envs",
            "1024",
            "--policy-id",
            "l7_walk_ssh_dry",
            "--dry-run",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert p_ssh.returncode == 0, p_ssh.stderr
    assert "[SSHRunner] DRY RUN" in p_ssh.stdout
    json_blob = p_ssh.stdout[p_ssh.stdout.index("{") :]
    plan = json.loads(json_blob)
    assert plan["dest"] == "ubuntu@gpu.example.org"
    assert plan["port"] == 2222
    assert "mkdir -p" in plan["steps"]["1_mkdir"]
    assert any("config.py" in s for s in plan["steps"]["2_upload"])
    assert any("train_l7_mjx.py" in s for s in plan["steps"]["2_upload"])
    assert any("l7_mjx.xml" in s for s in plan["steps"]["2_upload"])
    assert "conda run --no-capture-output -n mjx_env" in plan["steps"]["3_train"]
    assert "CUDA_VISIBLE_DEVICES=0" in plan["steps"]["3_train"]
    assert any("policy.onnx" in s for s in plan["steps"]["4_download"])
    assert any("metrics_history.json" in s for s in plan["steps"]["4_download"])

    # SSH runner rejects command/option injection even in --dry-run!
    for bad_host in ("-oProxyCommand=id", "host;rm -rf /"):
        p_bad = subprocess.run(
            [
                sys.executable,
                str(project_root / "rl_lab" / "ssh_runner.py"),
                "--host",
                bad_host,
                "--user",
                "ubuntu",
                "--task",
                "stand",
                "--dry-run",
            ],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        assert p_bad.returncode != 0


# ---------------------------------------------------------------------------
# 5. FastAPI /api/rl/compute/* routes & manager integration
# ---------------------------------------------------------------------------
def test_compute_api_routes_and_local_dry_run_training(
    tmp_path: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client, cfg_path = _make_client(tmp_path, project_root, monkeypatch)
    mgr = state.ensure_rl()
    mgr.outputs_dir = tmp_path / "outputs"
    mgr.outputs_dir.mkdir(exist_ok=True)

    try:
        with client:
            # 1. GET /api/rl/overview exposes compute_targets & compute_providers
            r_ov = client.get("/api/rl/overview")
            assert r_ov.status_code == 200, r_ov.text
            ov = r_ov.json()
            assert ov["ok"] is True
            assert [t["id"] for t in ov["compute_targets"]][:2] == ["local", "colab"]
            assert {p["kind"] for p in ov["compute_providers"]} >= {"local", "ssh", "colab"}

            # 2. GET /api/rl/compute/targets
            r_list = client.get("/api/rl/compute/targets")
            assert r_list.status_code == 200, r_list.text
            body = r_list.json()
            assert body["ok"] is True
            assert body["default_target_id"] == "local"
            assert len(body["targets"]) == 2
            assert len(body["providers"]) >= 3

            # 3. POST /api/rl/compute/targets — upsert SSH target
            r_add = client.post(
                "/api/rl/compute/targets",
                json={
                    "id": "autodl-4090",
                    "name": "AutoDL RTX 4090",
                    "kind": "ssh",
                    "host": "connect.westc.gpuhub.com",
                    "port": 31245,
                    "user": "root",
                    "remote_workdir": "~/mujolab_rl_runs",
                    "python_bin": "python3",
                },
            )
            assert r_add.status_code == 200, r_add.text
            added = r_add.json()
            assert added["ok"] is True
            assert added["target"]["id"] == "autodl-4090"
            assert added["target"]["port"] == 31245
            assert cfg_path.is_file()

            # Update existing target
            r_upd = client.post(
                "/api/rl/compute/targets",
                json={
                    "id": "autodl-4090",
                    "name": "AutoDL RTX 4090 (Updated)",
                    "kind": "ssh",
                    "host": "connect.westc.gpuhub.com",
                    "port": 31246,
                    "user": "root",
                },
            )
            assert r_upd.status_code == 200, r_upd.text
            assert r_upd.json()["target"]["port"] == 31246

            # Injection & invalid inputs rejected with 400
            for bad in (
                {"id": "evil-1", "name": "x", "kind": "ssh", "host": "-oProxyCommand=touch /tmp/pwn", "user": "root"},
                {"id": "evil-2", "name": "x", "kind": "ssh", "host": "10.0.0.1;rm -rf /", "user": "root"},
                {"id": "evil-3", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "-oUser=root"},
                {"id": "evil-4", "name": "x", "kind": "ssh", "host": "10.0.0.1", "user": "root", "password": "pw"},
                {"id": "local", "name": "Overwrite Builtin", "kind": "local"},
            ):
                r_bad = client.post("/api/rl/compute/targets", json=bad)
                assert r_bad.status_code == 400, (bad, r_bad.status_code, r_bad.text)

            # 4. POST /api/rl/compute/probe
            r_probe_local = client.post("/api/rl/compute/probe", json={"target_id": "local"})
            assert r_probe_local.status_code == 200, r_probe_local.text
            p_local_res = r_probe_local.json()
            assert p_local_res["ok"] is True
            assert len(p_local_res["results"]) == 1
            assert p_local_res["results"][0]["target_id"] == "local"

            r_probe_colab = client.post("/api/rl/compute/probe", json={"target_id": "colab"})
            assert r_probe_colab.status_code == 200, r_probe_colab.text
            assert r_probe_colab.json()["results"][0]["status"] == "ready"

            r_probe_miss = client.post("/api/rl/compute/probe", json={"target_id": "does-not-exist"})
            assert r_probe_miss.status_code == 404

            # 5. DELETE /api/rl/compute/targets/{target_id}
            assert client.delete("/api/rl/compute/targets/local").status_code == 400
            assert client.delete("/api/rl/compute/targets/colab").status_code == 400
            assert client.delete("/api/rl/compute/targets/no-such-gpu").status_code == 404

            r_del = client.delete("/api/rl/compute/targets/autodl-4090")
            assert r_del.status_code == 200, r_del.text
            assert r_del.json() == {"ok": True, "deleted": "autodl-4090"}

            # Probe all remaining targets (local + colab)
            r_probe_all = client.post("/api/rl/compute/probe", json={})
            assert r_probe_all.status_code == 200, r_probe_all.text
            assert [r["target_id"] for r in r_probe_all.json()["results"]] == ["local", "colab"]

            # 6. POST /api/rl/train/start on SSH target with dry_run=True
            r_readd = client.post(
                "/api/rl/compute/targets",
                json={
                    "id": "lab-ssh-dry",
                    "name": "Lab SSH Dry",
                    "kind": "ssh",
                    "host": "10.1.2.3",
                    "port": 2222,
                    "user": "trainer",
                },
            )
            assert r_readd.status_code == 200, r_readd.text

            r_ssh_train = client.post(
                "/api/rl/train/start",
                json={
                    "compute_target": "lab-ssh-dry",
                    "dry_run": True,
                    "task": "walk",
                    "iterations": 12,
                    "num_envs": 64,
                    "policy_id": "l7_ssh_api_dry",
                },
            )
            assert r_ssh_train.status_code == 200, r_ssh_train.text
            sb = r_ssh_train.json()
            assert sb["active_job"]["compute_target"] == "lab-ssh-dry"
            assert "ssh_runner.py" in sb["cmd"][2]
            assert "--dry-run" in sb["cmd"]

            deadline = time.monotonic() + 5.0
            ssh_snap: dict[str, Any] = {}
            while time.monotonic() < deadline:
                ssh_snap = mgr.get_active_job() or {}
                if ssh_snap.get("status") in ("completed", "failed"):
                    break
                time.sleep(0.05)
            assert ssh_snap.get("status") == "completed", ssh_snap
            assert ssh_snap.get("exit_code") == 0
            assert any("SSHRunner" in ln and "DRY RUN" in ln for ln in ssh_snap.get("logs", []))

            # 7. POST /api/rl/train/start on local with dry_run=True
            r_train = client.post(
                "/api/rl/train/start",
                json={
                    "compute_target": "local",
                    "dry_run": True,
                    "task": "stand",
                    "iterations": 10,
                    "num_envs": 32,
                    "policy_id": "l7_local_api_dry",
                },
            )
            assert r_train.status_code == 200, r_train.text
            tb = r_train.json()
            assert tb["ok"] is True
            assert tb["active_job"]["compute_target"] == "local"
            assert "local_runner.py" in tb["cmd"][2]
            assert "--dry-run" in tb["cmd"]

            # Wait for fast dry-run subprocess to finish cleanly
            deadline = time.monotonic() + 5.0
            snap: dict[str, Any] = {}
            while time.monotonic() < deadline:
                snap = mgr.get_active_job() or {}
                if snap.get("status") in ("completed", "failed"):
                    break
                time.sleep(0.05)
            assert snap.get("status") == "completed", snap
            assert snap.get("exit_code") == 0
            assert snap.get("compute_target") == "local"
            assert any("DRY RUN" in ln for ln in snap.get("logs", []))
    finally:
        state.close()
