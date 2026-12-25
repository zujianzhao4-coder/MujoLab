"""Cross-embodiment closed-loop ONNX Sim2Sim tests (Go2, G1, L7) & PolicyRunner fixes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from studio.policy.runner import PolicyRunner

CASES = [
    ("go2_trot_v1", "unitree_go2", 0.6, 0.15, 0.35),
    ("g1_walk_v1", "unitree_g1", 0.45, 0.48, 0.90),
    ("l7_walk_v3", "robotera_l7", 0.5, 0.45, 1.05),
]


@pytest.mark.parametrize("policy_id,model_id,vx_cmd,min_z,max_z", CASES)
def test_cross_embodiment_policy_runs_250_steps_and_progresses(
    project_root: Path,
    policy_id: str,
    model_id: str,
    vx_cmd: float,
    min_z: float,
    max_z: float,
) -> None:
    pdir = project_root / "policies" / policy_id
    meta_path = pdir / "policy_meta.json"
    onnx_path = pdir / "policy.onnx"
    assert onnx_path.is_file(), f"Missing ONNX policy: {onnx_path}"
    assert meta_path.is_file(), f"Missing metadata: {meta_path}"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model_id"] == model_id

    runner = PolicyRunner(policies_dir=project_root / "policies")
    try:
        loaded = runner.load_uploaded(onnx_path, meta_path)
        assert loaded["policy_id"] == policy_id
        assert loaded["model_id"] == model_id
        assert loaded["finite"] is True
        assert min_z < loaded["base_z"] < max_z

        x0 = runner._data.qpos[:2].copy()
        runner.set_command(vx=vx_cmd, vy=0.0, yaw_rate=0.0)
        st = runner.step(250)

        assert st["step_count"] == 250
        assert st["finite"] is True
        assert st["fell"] is False
        assert min_z < st["base_z"] < max_z
        assert min(st["history"]["base_z"]) > min_z

        disp = float(np.linalg.norm(runner._data.qpos[:2] - x0))
        assert disp > 0.5, f"{policy_id} progressed only {disp:.3f} m in 250 steps (expected > 0.5 m)"
    finally:
        runner.close()


def test_runner_respects_fall_min_z_override_and_default(project_root: Path, tmp_path: Path) -> None:
    pdir = project_root / "policies" / "go2_trot_v1"
    meta = json.loads((pdir / "policy_meta.json").read_text(encoding="utf-8"))
    assert meta["fall_min_z"] < 0.30

    runner = PolicyRunner(policies_dir=project_root / "policies")
    try:
        # With fall_min_z < 0.30, standing Go2 (~0.27m) must NOT be flagged as fallen
        runner.load_uploaded(pdir / "policy.onnx", pdir / "policy_meta.json")
        st_go2 = runner.step(5)
        assert st_go2["base_z"] < 0.45
        assert st_go2["fell"] is False

        # When fall_min_z is omitted, PolicyRunner preserves default 0.45 threshold
        meta_default = dict(meta)
        meta_default.pop("fall_min_z", None)
        meta_no_fz = tmp_path / "policy_meta_default.json"
        meta_no_fz.write_text(json.dumps(meta_default), encoding="utf-8")
        runner.load_uploaded(pdir / "policy.onnx", meta_no_fz)
        st_def = runner.step(5)
        assert st_def["base_z"] < 0.45
        assert st_def["fell"] is True
    finally:
        runner.close()


def test_runner_upper_position_mode_holds_g1_upper_default(project_root: Path) -> None:
    pdir = project_root / "policies" / "g1_walk_v1"

    runner = PolicyRunner(policies_dir=project_root / "policies")
    try:
        runner.load_uploaded(pdir / "policy.onnx", pdir / "policy_meta.json")
        assert runner._upper_act_idx.size == 17
        assert bool(np.all(runner._upper_act_position_mode))

        upper_def = runner._upper_default.copy()
        runner.step(20)
        applied_ctrl = runner._data.ctrl[runner._upper_act_idx]
        assert np.allclose(applied_ctrl, upper_def, atol=1e-6)
        max_drift = float(np.max(np.abs(runner._data.qpos[runner._upper_qpos_idx] - upper_def)))
        assert max_drift < 0.08, f"G1 upper body drifted {max_drift:.4f} rad"
    finally:
        runner.close()
