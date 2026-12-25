"""Tests for LeRobot v2.1 / v3.0 dataset exporter, quality checks, REST routes, and EnvManager PyArrow."""

from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.config import MOTIONS_DIR
from studio.core.lerobot_export import (
    LEROBOT_FORMAT_VERSIONS,
    check_trajectory_quality,
    export_lerobot_dataset,
    load_motion_arrays,
    pyarrow_available,
)


def _write_synthetic_motion(
    motions_root: Path,
    motion_id: str = "smooth_wave_robotera_l7",
    *,
    model_id: str = "robotera_l7",
    n_frames: int = 60,
    nq: int = 36,
    nu: int = 29,
    fps: float = 30.0,
    include_qvel: bool = True,
    include_ctrl: bool = True,
) -> Path:
    mdir = motions_root / motion_id
    mdir.mkdir(parents=True, exist_ok=True)

    t = np.arange(n_frames, dtype=np.float64) / fps
    qpos = np.zeros((n_frames, nq), dtype=np.float64)
    # Upright floating base quaternion w=1, z=0.98
    if nq >= 7:
        qpos[:, 2] = 0.98
        qpos[:, 3] = 1.0
    for j in range(min(7, nq), nq):
        qpos[:, j] = 0.05 * np.sin(2.0 * np.pi * 0.5 * t + (j - 7) * 0.15)

    save_kwargs: dict[str, np.ndarray] = {
        "qpos": qpos,
        "timestamps": t,
        "fps": np.array([fps], dtype=np.float64),
        "joint_names": np.array([f"joint_{i}" for i in range(nu)], dtype=object),
    }
    if include_qvel:
        save_kwargs["qvel"] = np.gradient(qpos, 1.0 / fps, axis=0)
    if include_ctrl and nu > 0:
        save_kwargs["ctrl"] = qpos[:, -nu:].copy()

    np.savez_compressed(mdir / "trajectory.npz", **save_kwargs)
    meta = {
        "motion_id": motion_id,
        "name": "平滑挥手测试",
        "model_id": model_id,
        "target_fps": fps,
        "frame_count": n_frames,
        "duration": float(t[-1]),
        "nq": nq,
        "nu": nu,
        "joint_names": [f"joint_{i}" for i in range(nu)],
    }
    (mdir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return mdir


def _verify_lerobot_zip(
    zip_bytes: bytes,
    *,
    expected_version: str,
    expected_frames: int,
    expected_model_id: str,
) -> dict:
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        for req in (
            "meta/info.json",
            "meta/episodes.jsonl",
            "meta/tasks.jsonl",
            "meta/stats.json",
            "meta/episodes_stats.jsonl",
            "quality_report.json",
            "README.md",
        ):
            assert req in names, f"Missing {req} in archive: {sorted(names)}"

        info = json.loads(zf.read("meta/info.json").decode("utf-8"))
        assert info["codebase_version"] == expected_version
        assert info["robot_type"] == expected_model_id
        assert info["total_episodes"] == 1
        assert info["total_frames"] == expected_frames
        assert info["total_tasks"] == 1
        assert info["chunks_size"] == 1000
        for feat in (
            "observation.state",
            "action",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ):
            assert feat in info["features"]

        episodes = [
            json.loads(line)
            for line in zf.read("meta/episodes.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        assert len(episodes) == 1
        assert episodes[0]["episode_index"] == 0
        assert episodes[0]["length"] == expected_frames
        assert len(episodes[0]["tasks"]) == 1

        tasks = [
            json.loads(line)
            for line in zf.read("meta/tasks.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        assert len(tasks) == 1
        assert tasks[0]["task_index"] == 0
        assert isinstance(tasks[0]["task"], str) and tasks[0]["task"]

        stats = json.loads(zf.read("meta/stats.json").decode("utf-8"))
        for key in ("observation.state", "action", "timestamp"):
            assert key in stats
            for stat_key in ("min", "max", "mean", "std", "count"):
                assert stat_key in stats[key]
            assert stats[key]["count"] == [expected_frames]

        ep_stats = [
            json.loads(line)
            for line in zf.read("meta/episodes_stats.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        assert len(ep_stats) == 1
        assert ep_stats[0]["episode_index"] == 0

        quality_doc = json.loads(zf.read("quality_report.json").decode("utf-8"))
        assert quality_doc["ok"] is True
        assert 0.0 <= quality_doc["score"] <= 100.0
        assert quality_doc["grade"] in ("A", "B", "C", "F")

        readme = zf.read("README.md").decode("utf-8")
        assert expected_version in readme
        assert expected_model_id in readme

        if info["data_format"] == "parquet":
            assert "data/chunk-000/episode_000000.parquet" in names
            import pyarrow.parquet as pq

            tbl = pq.read_table(io.BytesIO(zf.read("data/chunk-000/episode_000000.parquet")))
            assert tbl.num_rows == expected_frames
        else:
            assert info["data_format"] == "jsonl+npz"
            assert "data/chunk-000/episode_000000.jsonl" in names
            assert "data/chunk-000/episode_000000.npz" in names
            rows = [
                json.loads(line)
                for line in zf.read("data/chunk-000/episode_000000.jsonl").decode("utf-8").splitlines()
                if line.strip()
            ]
            assert len(rows) == expected_frames
            assert rows[0]["frame_index"] == 0
            assert rows[-1]["frame_index"] == expected_frames - 1

            with np.load(io.BytesIO(zf.read("data/chunk-000/episode_000000.npz"))) as npz:
                assert npz["observation_state"].shape[0] == expected_frames
                assert npz["action"].shape[0] == expected_frames
                assert npz["timestamp"].shape == (expected_frames,)

        return info


@pytest.fixture()
def dataset_client(tmp_path: Path):
    motions_dir = tmp_path / "motions"
    exports_dir = tmp_path / "exports"
    policies_dir = tmp_path / "policies"
    st = AppState(
        motions_dir=motions_dir,
        exports_dir=exports_dir,
        policies_dir=policies_dir,
    )
    app = create_app(state=st, motions_dir=motions_dir)
    with TestClient(app) as client:
        yield client, st, tmp_path
    st.close()


def test_quality_check_smooth_vs_jerky_saturated_and_nan() -> None:
    fps = 30.0
    t = np.arange(90, dtype=np.float64) / fps
    smooth_qpos = np.stack([0.45 * np.sin(2.0 * np.pi * 0.5 * t + k * 0.35) for k in range(6)], axis=1)
    limits = [(-1.2, 1.2)] * 6

    smooth = check_trajectory_quality(smooth_qpos, fps=fps, joint_limits=limits)
    assert smooth["ok"] is True
    assert smooth["passed"] is True
    assert smooth["score"] >= 90.0
    assert smooth["grade"] == "A"
    assert smooth["metrics"]["all_finite"] is True
    assert smooth["metrics"]["jerk_outlier_ratio"] == pytest.approx(0.0)
    assert smooth["metrics"]["limit_saturation_pct"] == pytest.approx(0.0)
    assert smooth["metrics"]["idle_frame_ratio"] == pytest.approx(0.0)
    assert smooth["issues"] == []
    assert smooth["flagged_frames"] == []

    # Jerky spikes
    jerky_qpos = smooth_qpos.copy()
    jerky_qpos[18] += 0.9
    jerky_qpos[42] -= 1.1
    jerky_qpos[68] += 0.95
    jerky = check_trajectory_quality(jerky_qpos, fps=fps, joint_limits=limits)
    assert jerky["ok"] is True
    assert jerky["passed"] is False
    assert jerky["score"] < smooth["score"] - 30.0
    assert jerky["metrics"]["jerk_outlier_ratio"] > 0.05
    assert len(jerky["issues"]) >= 1
    assert len(jerky["flagged_frames"]) >= 1
    assert len(jerky["flagged_frames"]) <= 50

    # Joint-limit saturated & out-of-bounds
    sat_qpos = np.full((80, 6), 1.25, dtype=np.float64) + 0.002 * np.sin(np.arange(80)[:, None])
    saturated = check_trajectory_quality(sat_qpos, fps=fps, joint_limits=limits)
    assert saturated["passed"] is False
    assert saturated["metrics"]["limit_saturation_pct"] > 90.0
    assert saturated["score"] < 60.0
    assert len(saturated["issues"]) >= 1
    assert len(saturated["flagged_frames"]) == 50  # capped at 50

    # NaN corruption
    nan_qpos = smooth_qpos.copy()
    nan_qpos[12, 2] = np.nan
    nan_rep = check_trajectory_quality(nan_qpos, fps=fps, joint_limits=limits)
    assert nan_rep["passed"] is False
    assert nan_rep["grade"] == "F"
    assert nan_rep["score"] <= 35.0
    assert nan_rep["metrics"]["all_finite"] is False
    assert 12 in nan_rep["flagged_frames"]
    assert any("NaN" in issue for issue in nan_rep["issues"])

    # Static / idle trajectory
    idle_qpos = np.zeros((60, 4), dtype=np.float64)
    idle_rep = check_trajectory_quality(idle_qpos, fps=fps)
    assert idle_rep["passed"] is False
    assert idle_rep["metrics"]["idle_frame_ratio"] == pytest.approx(1.0)
    assert idle_rep["metrics"]["limit_saturation_pct"] is None


def test_load_motion_arrays_validation_and_fallbacks(tmp_path: Path) -> None:
    motions_root = tmp_path / "motions"
    _write_synthetic_motion(
        motions_root,
        "minimal_motion_l7",
        model_id="robotera_l7",
        include_qvel=False,
        include_ctrl=False,
    )

    loaded = load_motion_arrays("minimal_motion_l7", motions_root)
    assert loaded["model_id"] == "robotera_l7"
    assert loaded["qpos"].shape == (60, 36)
    assert loaded["qvel"].shape == (60, 36)
    assert loaded["ctrl"].shape == (60, 36)  # fallback to qpos
    assert loaded["joint_limits"] is not None
    assert len(loaded["joint_limits"]) == 36

    with pytest.raises(ValueError):
        load_motion_arrays("../escape", motions_root)
    with pytest.raises(ValueError):
        load_motion_arrays("sub/dir", motions_root)
    with pytest.raises(FileNotFoundError):
        load_motion_arrays("nonexistent_motion_xyz", motions_root)


def test_lerobot_routes_motion_and_live_rollout_v21_v30(dataset_client) -> None:
    client, st, tmp_path = dataset_client
    _write_synthetic_motion(st.motions_dir, "demo_wave_robotera_l7")

    # 1. Formats endpoint
    fmt_res = client.get("/api/dataset/lerobot/formats")
    assert fmt_res.status_code == 200
    fmt_body = fmt_res.json()
    assert fmt_body["ok"] is True
    assert tuple(fmt_body["versions"]) == LEROBOT_FORMAT_VERSIONS
    assert fmt_body["pyarrow_available"] is pyarrow_available()
    assert isinstance(fmt_body["schema_notes"], str) and fmt_body["schema_notes"]

    # 2. Quality check endpoint (valid + invalid cases)
    chk = client.post("/api/dataset/lerobot/check", json={"motion_id": "demo_wave_robotera_l7"})
    assert chk.status_code == 200
    chk_body = chk.json()
    assert chk_body["ok"] is True
    assert chk_body["motion_id"] == "demo_wave_robotera_l7"
    assert chk_body["model_id"] == "robotera_l7"
    assert chk_body["quality"]["passed"] is True
    assert chk_body["quality"]["score"] >= 85.0
    assert chk_body["quality"]["metrics"]["limit_saturation_pct"] is not None

    assert client.post("/api/dataset/lerobot/check", json={"motion_id": "../bad"}).status_code == 400
    assert client.post("/api/dataset/lerobot/check", json={"motion_id": "missing_motion"}).status_code == 404
    assert client.post("/api/dataset/lerobot/check", json={"motion_id": ""}).status_code == 400

    # 3. Export saved motion in both v2.1 and v3.0
    for ver in LEROBOT_FORMAT_VERSIONS:
        res = client.post(
            "/api/dataset/lerobot/export",
            json={
                "motion_id": "demo_wave_robotera_l7",
                "dataset_name": f"wave_saved_{ver}",
                "format_version": ver,
                "task_description": f"星动 L7 挥手演示 ({ver})",
            },
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ok"] is True
        assert body["format_version"] == ver
        assert body["model_id"] == "robotera_l7"
        assert body["filename"].startswith("lerobot_") and body["filename"].endswith(".zip")
        assert body["download_url"] == f"/api/exports/{body['filename']}"
        assert body["frames"] == 60
        assert body["size_bytes"] > 0
        assert len(body["sha256"]) == 64
        assert body["quality"]["passed"] is True

        dl = client.get(body["download_url"])
        assert dl.status_code == 200
        assert hashlib.sha256(dl.content).hexdigest() == body["sha256"]
        _verify_lerobot_zip(
            dl.content,
            expected_version=ver,
            expected_frames=60,
            expected_model_id="robotera_l7",
        )

    # 4. Export live SimStudio rollout in both v2.1 and v3.0, verifying state restoration
    studio = st.ensure_studio()
    qpos_before = studio.data.qpos.copy()
    steps_before = int(studio.steps)

    for ver in LEROBOT_FORMAT_VERSIONS:
        res = client.post(
            "/api/dataset/lerobot/export",
            json={
                "action_id": "wave",
                "duration_sec": 0.5,
                "fps": 20.0,
                "dataset_name": f"l7_live_wave_{ver}",
                "format_version": ver,
                "task_description": f"仿真实时挥手采集 ({ver})",
            },
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ok"] is True
        assert body["format_version"] == ver
        assert body["model_id"] == studio.model_id
        assert body["frames"] == 10
        assert body["quality"]["metrics"]["all_finite"] is True

        dl = client.get(body["download_url"])
        assert dl.status_code == 200
        _verify_lerobot_zip(
            dl.content,
            expected_version=ver,
            expected_frames=10,
            expected_model_id=studio.model_id,
        )

    assert int(studio.steps) == steps_before
    assert np.allclose(studio.data.qpos, qpos_before)

    # 5. Reject invalid format version & unknown action_id
    bad_ver = client.post(
        "/api/dataset/lerobot/export",
        json={"motion_id": "demo_wave_robotera_l7", "format_version": "v1.0"},
    )
    assert bad_ver.status_code == 400

    bad_act = client.post(
        "/api/dataset/lerobot/export",
        json={"action_id": "nonexistent_action_xyz", "duration_sec": 0.5, "fps": 20.0},
    )
    assert bad_act.status_code == 400


def test_export_real_workspace_motion_if_present(tmp_path: Path) -> None:
    real_id = "smplx_sidestep_robotera_l7"
    if not (MOTIONS_DIR / real_id / "trajectory.npz").is_file():
        pytest.skip("Workspace sample motion not present")

    res = export_lerobot_dataset(
        motion_id=real_id,
        format_version="v2.1",
        motions_dir=MOTIONS_DIR,
        exports_dir=tmp_path,
    )
    assert res["ok"] is True
    assert res["model_id"] == "robotera_l7"
    assert res["frames"] > 100
    assert Path(res["path"]).is_file()
    _verify_lerobot_zip(
        Path(res["path"]).read_bytes(),
        expected_version="v2.1",
        expected_frames=res["frames"],
        expected_model_id="robotera_l7",
    )


def test_env_manager_dataset_pyarrow_component_and_dry_run(dataset_client) -> None:
    client, _st, _tmp = dataset_client

    res = client.get("/api/env/status?component_ids=dataset_pyarrow")
    assert res.status_code == 200
    body = res.json()
    assert len(body["components"]) == 1
    comp = body["components"][0]
    assert comp["id"] == "dataset_pyarrow"
    assert comp["name"] == "PyArrow (LeRobot Parquet 数据导出)"
    assert comp["category"] == "packages"
    assert comp["required"] is False
    assert comp["can_auto_deploy"] is True

    dry = client.post(
        "/api/env/deploy",
        json={"component_id": "dataset_pyarrow", "mirror": "tsinghua", "dry_run": True},
    )
    assert dry.status_code == 200
    job_id = dry.json()["job"]["job_id"]
    deadline = time.monotonic() + 5.0
    snap = {}
    while time.monotonic() < deadline:
        snap = client.get(f"/api/env/jobs/{job_id}").json()["job"]
        if snap["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(0.05)

    assert snap["status"] == "done"
    assert any("pyarrow" in line and "numpy==1.26.4" in line for line in snap["logs"])
    assert any("pip check" in line for line in snap["logs"])
