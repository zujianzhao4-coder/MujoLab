"""Tests for local policy lifecycle management: family versioning, single delete, and legacy pruning."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from studio.api import create_app
from studio.api.state import AppState
from studio.policy.runner import PolicyRunner, parse_policy_family


def _seed_fake_policy(base: Path, policy_id: str, *, payload_kb: int = 16, task: str = "walk") -> Path:
    d = base / policy_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "policy.onnx").write_bytes(b"ONNX" + b"\x00" * (payload_kb * 1024))
    (d / "policy_meta.json").write_text(
        json.dumps(
            {
                "policy_id": policy_id,
                "name": f"Test {policy_id}",
                "model_id": "robotera_l7",
                "train_task": task,
                "obs_dim": 141,
                "action_dim": 12,
                "control_hz": 50.0,
            }
        ),
        encoding="utf-8",
    )
    return d


def test_parse_policy_family() -> None:
    assert parse_policy_family("l7_shanshenbu_v5") == ("l7_shanshenbu", 5)
    assert parse_policy_family("l7_walk_v3") == ("l7_walk", 3)
    assert parse_policy_family("l7_kungfu_kick_v1") == ("l7_kungfu_kick", 1)
    assert parse_policy_family("baseline_pure_pd") == ("baseline_pure_pd", None)


def test_list_policies_marks_legacy_versions(tmp_path: Path) -> None:
    pol_dir = tmp_path / "policies"
    _seed_fake_policy(pol_dir, "l7_walk_v1")
    _seed_fake_policy(pol_dir, "l7_walk_v2")
    _seed_fake_policy(pol_dir, "l7_walk_v3")
    _seed_fake_policy(pol_dir, "l7_stand_v1", task="stand")

    runner = PolicyRunner(policies_dir=pol_dir)
    items = {p["policy_id"]: p for p in runner.list_policies()}
    assert items["l7_walk_v1"]["is_legacy"] is True
    assert items["l7_walk_v2"]["is_legacy"] is True
    assert items["l7_walk_v3"]["is_legacy"] is False
    assert items["l7_stand_v1"]["is_legacy"] is False
    assert items["l7_walk_v3"]["disk_bytes"] > 10_000


def test_prune_legacy_dry_run_and_execute_protects_active_and_baseline(tmp_path: Path) -> None:
    pol_dir = tmp_path / "policies"
    out_dir = tmp_path / "outputs"
    for pid in ("l7_walk_v1", "l7_walk_v2", "l7_walk_v3", "l7_shanshenbu_v1", "l7_shanshenbu_v5"):
        _seed_fake_policy(pol_dir, pid)
        _seed_fake_policy(out_dir, pid)
    _seed_fake_policy(out_dir, "baseline_pure_pd", task="baseline_pd")

    # Simulate an actively running training job that must NEVER be pruned
    live_dir = out_dir / "l7_walk_v0"
    live_dir.mkdir(parents=True)
    (live_dir / "live_status.json").write_text(json.dumps({"status": "running", "policy_id": "l7_walk_v0"}), encoding="utf-8")

    runner = PolicyRunner(policies_dir=pol_dir)

    preview = runner.prune_legacy_policies(dry_run=True, include_training_output=True, outputs_dir=out_dir)
    cand_ids = {c["policy_id"] for c in preview["candidates"]}
    assert preview["ok"] is True
    assert preview["dry_run"] is True
    assert cand_ids == {"l7_walk_v1", "l7_walk_v2", "l7_shanshenbu_v1"}
    assert "l7_walk_v3" in preview["kept_policies"]
    assert "l7_shanshenbu_v5" in preview["kept_policies"]
    assert "baseline_pure_pd" in preview["kept_policies"]
    assert (pol_dir / "l7_walk_v1").is_dir()  # dry run deletes nothing

    res = runner.prune_legacy_policies(dry_run=False, include_training_output=True, outputs_dir=out_dir)
    assert res["ok"] is True
    assert res["removed_count"] == 3
    assert res["freed_bytes"] > 0
    for gone in ("l7_walk_v1", "l7_walk_v2", "l7_shanshenbu_v1"):
        assert not (pol_dir / gone).exists()
        assert not (out_dir / gone).exists()
    assert (pol_dir / "l7_walk_v3").is_dir()
    assert (pol_dir / "l7_shanshenbu_v5").is_dir()
    assert (out_dir / "baseline_pure_pd").is_dir()
    assert (out_dir / "l7_walk_v0").is_dir()


def test_delete_policy_and_prune_http_routes(tmp_path: Path) -> None:
    pol_dir = tmp_path / "policies"
    out_dir = tmp_path / "outputs"
    _seed_fake_policy(pol_dir, "l7_demo_v1")
    _seed_fake_policy(pol_dir, "l7_demo_v2")
    _seed_fake_policy(out_dir, "l7_demo_v1")
    _seed_fake_policy(out_dir, "l7_demo_v2")

    st = AppState(
        policies_dir=pol_dir,
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
    )
    app = create_app(st)
    try:
        with TestClient(app) as client:
            # Path traversal must be rejected
            r_bad = client.delete("/api/policy/..evil")
            assert r_bad.status_code == 400

            # Missing policy -> 404
            r_miss = client.delete("/api/policy/nonexistent_v9")
            assert r_miss.status_code == 404

            # Dry-run prune detects l7_demo_v1
            r_dry = client.post("/api/policy/prune", json={"dry_run": True, "include_training_output": False})
            assert r_dry.status_code == 200
            assert r_dry.json()["legacy_count"] == 1
            assert r_dry.json()["candidates"][0]["policy_id"] == "l7_demo_v1"

            # Execute prune removes l7_demo_v1 and keeps l7_demo_v2
            r_prune = client.post("/api/policy/prune", json={"dry_run": False, "include_training_output": False})
            assert r_prune.status_code == 200
            assert r_prune.json()["removed_count"] == 1
            assert not (pol_dir / "l7_demo_v1").exists()
            assert (pol_dir / "l7_demo_v2").is_dir()

            # Direct delete of remaining l7_demo_v2
            r_del = client.delete("/api/policy/l7_demo_v2?include_training_output=false")
            assert r_del.status_code == 200
            assert r_del.json()["remaining_count"] == 0
            assert not (pol_dir / "l7_demo_v2").exists()
    finally:
        st.close()
