"""Integrity & anti-fabrication tests for Track C ablation and SysID benchmark artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "benchmarks" / "ablation_checkpoints"
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
ABLATION_JSON = RESULTS_DIR / "track_c_contact_ablation_12runs.json"
SYSID_JSON = RESULTS_DIR / "track_c_sysid_15trials.json"

CONDITIONS = (
    "C0_condim3_baseline",
    "C1_condim4_only",
    "C2_condim4_4corner_nodr",
    "C3_full_mujolab_dr",
)
SEEDS = (0, 1, 2)


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    """Recursively assert that no NaN or Inf values appear anywhere in parsed JSON."""
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def _assert_no_hardcoded_user_paths(text: str, label: str) -> None:
    for banned in ("/Users/", "/home/zzj", "C:\\Users\\"):
        assert banned not in text, f"Found hardcoded user path '{banned}' in {label}"


def test_all_12_ablation_onnx_checkpoints_valid() -> None:
    rng = np.random.default_rng(12345)
    for cid in CONDITIONS:
        for seed in SEEDS:
            run_id = f"{cid}_seed{seed}"
            run_dir = CKPT_DIR / run_id
            onnx_path = run_dir / "policy.onnx"
            meta_path = run_dir / "policy_meta.json"
            assert onnx_path.is_file() and onnx_path.stat().st_size > 10_000, f"Missing/tiny ONNX: {onnx_path}"
            assert meta_path.is_file(), f"Missing metadata: {meta_path}"

            meta_text = meta_path.read_text(encoding="utf-8")
            _assert_no_hardcoded_user_paths(meta_text, str(meta_path))
            meta = json.loads(meta_text)
            assert meta["obs_dim"] == 163
            assert meta["action_dim"] == 29
            assert meta["obs_adapter"] == "mimic_tracking"

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            obs = rng.normal(0.0, 0.5, size=(4, 163)).astype(np.float32)
            out = sess.run(None, {in_name: obs})[0]
            assert out.shape == (4, 29), f"Unexpected action shape for {run_id}: {out.shape}"
            assert np.all(np.isfinite(out)), f"Non-finite ONNX output for {run_id}"
            assert float(np.std(out)) > 1e-4, f"Degenerate constant ONNX output for {run_id}"


def test_track_c_contact_ablation_json_schema_and_completeness() -> None:
    assert ABLATION_JSON.is_file(), f"Missing {ABLATION_JSON}"
    raw_text = ABLATION_JSON.read_text(encoding="utf-8")
    _assert_no_hardcoded_user_paths(raw_text, str(ABLATION_JSON))
    data = json.loads(raw_text)
    _assert_all_finite(data)

    assert data["n_total_runs"] == 12
    assert list(data["conditions"]) == list(CONDITIONS)
    assert list(data["seeds"]) == list(SEEDS)
    assert len(data["runs"]) == 12

    seen_ids = set()
    for run in data["runs"]:
        seen_ids.add(run["run_id"])
        assert run["train_total_steps"] > 0
        assert run["train_elapsed_sec"] > 0.0
        assert len(run["learning_curve"]) >= 10
        assert len(run["friction_payload_grid"]) == 24
        assert len(run["latency_sweep"]) == 5
        assert len(run["push_sweep"]) == 20
        for key in ("nominal_1cycle", "nominal_2cycle"):
            m = run[key]
            assert 0.0 <= m["completion_pct"] <= 100.0
            assert m["stance_slip_mm_s"] >= 0.0
            assert m["sole_yaw_twist_deg_s"] >= 0.0
            assert m["lower_joint_rmse_deg"] >= 0.0
            assert m["upper_joint_rmse_deg"] >= 0.0
            assert m["torque_rms_nm"] >= 0.0
            assert 0.0 <= m["torque_sat_pct"] <= 100.0

    expected_ids = {f"{c}_seed{s}" for c in CONDITIONS for s in SEEDS}
    assert seen_ids == expected_ids

    agg = data["aggregated_by_condition"]
    for cid in CONDITIONS:
        assert cid in agg
        assert agg[cid]["n_seeds"] == 3
        for stat_name in ("stance_slip_mm_s", "sole_yaw_twist_deg_s", "lower_joint_rmse_deg", "survival_rate_pct"):
            blk = agg[cid]["nominal_1cycle"][stat_name]
            assert blk["n"] == 3
            assert blk["ci95_lo"] <= blk["mean"] <= blk["ci95_hi"]
            assert blk["min"] <= blk["mean"] <= blk["max"]


def test_track_c_sysid_json_schema_and_completeness() -> None:
    assert SYSID_JSON.is_file(), f"Missing {SYSID_JSON}"
    raw_text = SYSID_JSON.read_text(encoding="utf-8")
    _assert_no_hardcoded_user_paths(raw_text, str(SYSID_JSON))
    data = json.loads(raw_text)
    _assert_all_finite(data)

    assert data["n_trials"] == 15
    assert len(data["trials"]) == 15
    seeds = [int(t["seed"]) for t in data["trials"]]
    assert sorted(seeds) == list(range(15))

    for t in data["trials"]:
        assert t["n_frames_cal"] > 0 and t["n_frames_val"] > 0
        assert t["runtime_sec"] > 0.0
        assert t["val_before_rmse_deg"] >= 0.0
        assert t["val_after_rmse_deg"] >= 0.0
        assert t["fitted_params"]["delay_steps"] in (0, 1, 2)
        for pk in ("damping_scale", "armature_scale", "frictionloss", "kp_scale"):
            assert t["param_rel_error"][pk] >= 0.0

    s = data["summary"]
    assert 0.0 <= s["delay_exact_match_pct"] <= 100.0
    assert s["val_after_rmse_deg"]["n"] == 15
    assert s["val_rmse_reduction_pct"]["iqr"] >= 0.0
    # Ensure primary SysID benchmark demonstrates strong held-out validation improvement
    assert s["val_rmse_reduction_pct"]["median"] > 50.0


@pytest.mark.parametrize(
    "script_rel",
    (
        "benchmarks/run_contact_ablation_colab.py",
        "benchmarks/eval_contact_ablation_local.py",
        "benchmarks/run_sysid_benchmark.py",
    ),
)
def test_benchmark_scripts_have_no_hardcoded_user_paths(script_rel: str) -> None:
    script_path = ROOT_DIR / script_rel
    assert script_path.is_file()
    _assert_no_hardcoded_user_paths(script_path.read_text(encoding="utf-8"), script_rel)
